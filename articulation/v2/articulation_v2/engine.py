from __future__ import annotations

from collections import defaultdict
import copy
import csv
import hashlib
import math
import os
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
import yaml

from .config import from_dict, resolve_path
from .data import ArticulationDataset, FDI_MAPS, augment_tooth_dropout, augment_upper_depth_shift, augment_upper_inplane, build_fdi_relations, channel_names, collate, collate_raw, decode_png, digest, empty_tooth_dropout_stats, load_prepared, preprocess, preprocess_batch, projection_contract, read_json, validate_fdi_maps, validate_fdi_relations, validate_projection, write_json
from .geometry import angular_error_deg, losses, normalize_quaternion, point_errors, quaternion_to_matrix, sample_lower_gap, transform_points
from .metrics import aggregate, constant_baseline, save_evaluation, compare_runs
from .model import ArticulationModel, single_channel_names


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(name='auto'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return device


def precision_for(cfg, device):
    if cfg.train.precision == 'fp32' or device.type != 'cuda':
        return 'fp32', None
    return ('bf16', torch.bfloat16) if torch.cuda.is_bf16_supported() else ('fp16', torch.float16)


def worker_init(_):
    cv2.setNumThreads(1)
    np.random.seed(torch.initial_seed() % (2**32))


def move(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def prepare_batch(batch, dataset, device, augment=False):
    """Move a batch to the device; with train.gpu_preprocessing the features are built there from raw uint16."""
    batch = move(batch, device)
    batch = preprocess_batch(batch, dataset.features, dataset.projection, dataset.maps, dataset.model) if dataset.raw else batch
    if dataset.model is not None and dataset.model.position_encoding.xy_enabled and batch['xy'].shape[1] == 0:
        raise RuntimeError('XY encoding requested but preprocessing did not construct coordinates')
    if augment:
        batch = augment_upper_inplane(batch, dataset.features, dataset.model, dataset.augmentation,
                                      dataset.seed, dataset.epoch, dataset.points)
        sample_ids = [dataset.records[index]['file_name'] for index in batch['record_index']]
        batch = augment_upper_depth_shift(batch, dataset.features, dataset.model, dataset.augmentation,
                                          dataset.seed, dataset.epoch, sample_ids)
        batch = augment_tooth_dropout(batch, dataset.features, dataset.model, dataset.augmentation,
                                      dataset.maps, dataset.seed, dataset.epoch, sample_ids)
    return batch


def loader(dataset, cfg, device, order=None):
    return DataLoader(dataset, batch_size=cfg.train.batch_size, sampler=order, shuffle=False, num_workers=cfg.train.num_workers, pin_memory=device.type == 'cuda', collate_fn=collate_raw if dataset.raw else collate, worker_init_fn=worker_init, generator=torch.Generator().manual_seed(cfg.experiment.seed), persistent_workers=False)


# Logging/performance-only settings: they never change the optimization trajectory, so resume ignores them.
RUNTIME_TRAIN_KEYS = ('log_every_steps', 'gpu_preprocessing')


def training_spec(cfg, overfit_samples):
    return {'train': {k: v for k, v in cfg.to_dict()['train'].items() if k not in RUNTIME_TRAIN_KEYS},
            'loss': cfg.to_dict()['loss'], 'augmentation': cfg.to_dict()['augmentation'],
            'seed': cfg.experiment.seed, 'overfit_samples': overfit_samples}


def comparable_spec(spec):
    # Older checkpoints used hardcoded /10 and beta=1 (physical threshold 10 mm).
    # Only fill missing historical fields; changed settings still reject resume.
    loss = dict(spec['loss'])
    loss.setdefault('translation_normalization_mm', 10.)
    loss.setdefault('translation_huber_delta_mm', 10.)
    loss.setdefault('penetration', {'enabled': False, 'weight': .1, 'tolerance_mm': .1, 'huber_delta_mm': 1.})
    augmentation = copy.deepcopy(spec.get('augmentation', {}))
    defaults = from_dict({}).to_dict()['augmentation']
    augmentation.setdefault('upper_inplane', defaults['upper_inplane'])
    augmentation.setdefault('upper_depth_shift', defaults['upper_depth_shift'])
    augmentation.setdefault('tooth_dropout', defaults['tooth_dropout'])
    return {**spec, 'loss': loss, 'augmentation': augmentation, 'train': {k: v for k, v in spec['train'].items() if k not in RUNTIME_TRAIN_KEYS}}


def contract(cfg, projection, fdi_maps=FDI_MAPS, format_version=6):
    if format_version not in (3, 4, 5, 6):
        raise ValueError(f'Unsupported current contract version: {format_version}')
    if format_version < 5 and cfg.model.tooth_tokens.enabled:
        raise ValueError('Tooth-token models require checkpoint contract version 5')
    if format_version < 6 and cfg.model.interaction.local_correlation.enabled:
        raise ValueError('Local-correlation models require checkpoint contract version 6')
    names = single_channel_names(cfg) if cfg.model.architecture == 'single_encoder' else ['upper_depth','lower_depth','upper_mask','lower_mask']
    model_config = cfg.to_dict()['model']
    active = {'architecture': cfg.model.architecture, 'input_gap': bool(cfg.features.gap),
              'cross_attention': cfg.model.architecture == 'dual_jaw' and cfg.model.interaction.mode == 'cross_attention',
              'relative_bias': cfg.model.architecture == 'dual_jaw' and cfg.model.interaction.mode == 'cross_attention' and cfg.model.position_encoding.relative_bias_enabled,
              'xy': cfg.model.position_encoding.xy_enabled,
              'jaw_embedding': cfg.model.architecture == 'dual_jaw' and cfg.model.position_encoding.jaw_embedding_enabled,
              'attention_displacement': cfg.model.architecture == 'dual_jaw' and cfg.model.interaction.mode == 'cross_attention' and cfg.model.position_encoding.attention_displacement_enabled,
              'pairwise_features': cfg.model.architecture == 'dual_jaw' and cfg.model.interaction.pairwise_features,
              'local_correlation': cfg.model.architecture == 'dual_jaw' and cfg.model.interaction.local_correlation.enabled,
              'tooth_tokens': cfg.model.architecture == 'dual_jaw' and cfg.model.tooth_tokens.enabled,
              'pooling': cfg.model.pooling.mode if cfg.model.architecture == 'dual_jaw' else f'adaptive_avg_{cfg.model.pool_size}x{cfg.model.pool_size}'}
    relations = build_fdi_relations(fdi_maps)
    if format_version in (3, 4):
        model_config.pop('tooth_tokens', None)
        active.pop('tooth_tokens', None)
    if format_version < 6:
        model_config['interaction'].pop('local_correlation', None)
        active.pop('local_correlation', None)
    if format_version == 3:
        # Keep existing v3 checkpoints verifiable after adding the opt-in field.
        model_config['position_encoding'].pop('attention_displacement_enabled')
        active.pop('attention_displacement')
    result = {'format_version': format_version, 'channel_contract': cfg.data.channel_contract, 'input_size': cfg.data.input_size, 'features': cfg.to_dict()['features'], 'model': model_config, 'active_components': active, 'channel_names': names, 'fdi_maps': fdi_maps, 'projection': projection_contract(projection), 'evaluation_precision': 'fp32'}
    if format_version >= 5:
        result['fdi_relations'] = relations
    return result


def check_contract(checkpoint, cfg=None, allow_legacy=False):
    c = checkpoint.get('contract')
    if not c or checkpoint.get('contract_fingerprint') != digest(c):
        raise ValueError('Checkpoint contract missing or corrupt')
    validate_fdi_maps(c['fdi_maps'])
    if c.get('format_version', 0) >= 5:
        validate_fdi_relations(c['fdi_maps'], c.get('fdi_relations'))
    stored_cfg = from_dict(checkpoint['config'])
    if c.get('format_version') == 1:
        if not allow_legacy:
            raise ValueError('Legacy checkpoint lacks a fixed projection/FP32 evaluation contract. Start a new run; --backbone-checkpoint can reuse compatible weights. Legacy resume/evaluate/predict are not supported.')
        expected = {'format_version': 1, 'channel_contract': stored_cfg.data.channel_contract, 'input_size': stored_cfg.data.input_size, 'features': stored_cfg.to_dict()['features'], 'model': stored_cfg.to_dict()['model'], 'channel_names': channel_names(stored_cfg.features), 'fdi_maps': c['fdi_maps']}
    elif c.get('format_version') in (3, 4, 5, 6) and c.get('projection') is not None:
        expected = contract(stored_cfg, c['projection'], c['fdi_maps'], c['format_version'])
    else:
        raise ValueError('Unsupported checkpoint contract version or missing projection')
    if c != expected:
        raise ValueError('Checkpoint configuration and contract disagree')
    if cfg and c.get('format_version', 0) < 5 and cfg.model.tooth_tokens.enabled:
        raise ValueError('Tooth-token models require checkpoint contract version 5')
    if cfg and c.get('format_version', 0) < 6 and cfg.model.interaction.local_correlation.enabled:
        raise ValueError('Local-correlation models require checkpoint contract version 6')
    if cfg and (c.get('format_version') not in (3, 4, 5, 6) or c != contract(cfg, c['projection'], c['fdi_maps'], c['format_version'])):
        raise ValueError('Incompatible checkpoint: features, head architecture, rotation representation or preprocessing changed')
    return stored_cfg


def load_checkpoint(path, allow_legacy=False):
    # Full training states contain RNG objects; only load your own trusted artifacts.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    check_contract(checkpoint, allow_legacy=allow_legacy)
    return checkpoint


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_save(path, state):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)


def load_backbone(model, path, fdi_maps=FDI_MAPS):
    ck = load_checkpoint(path)
    validate_fdi_maps(fdi_maps)
    if model.cfg.model.architecture != 'single_encoder' or ck['config']['model'].get('architecture') != 'single_encoder':
        raise ValueError('Backbone transfer is supported only between v2 single-encoder models')
    own = model.state_dict()
    prefix = 'encoder.backbone.'
    compatible = {k: v for k, v in ck['model_state'].items() if k.startswith(prefix) and k in own and own[k].shape == v.shape}
    stem_compatible = ck['contract']['channel_names'] == model.channel_names and prefix+'conv1.weight' in compatible
    if not stem_compatible:
        compatible = {k: v for k, v in compatible.items() if k != prefix+'conv1.weight'}
    if ck['config']['model']['backbone'] != model.cfg.model.backbone:
        raise ValueError('Backbone transfer requires the same ResNet variant')
    model.load_state_dict(compatible, strict=False)
    return sorted(compatible)


def deployment_forward(model, batch, device):
    """Shared FP32 forward for checkpoint selection, evaluation and prediction."""
    with torch.autocast(device_type=device.type, enabled=False):
        return model(batch)


def gap_sample_metrics(errors, gt_gap, gt_valid, predicted_gap, predicted_valid, point_mask, penetration_tolerance_mm=.1):
    """Compute GT-defined metrics without conditioning them on prediction validity."""
    gt_valid = gt_valid & point_mask
    predicted_valid = predicted_valid & point_mask
    joint = gt_valid & predicted_valid
    near_gt = gt_valid & (gt_gap.abs() < 1.0)
    near_joint = near_gt & predicted_valid
    gt_penetration = torch.relu(-gt_gap-penetration_tolerance_mm)
    predicted_penetration = torch.relu(-predicted_gap-penetration_tolerance_mm)
    gt_penetrating = gt_valid & (gt_penetration > 0)
    predicted_penetrating = predicted_valid & (predicted_penetration > 0)
    new_penetration = joint & (predicted_penetration > 0) & (gt_penetration == 0)
    penetration_excess = torch.relu(predicted_penetration-gt_penetration)
    metrics = {
        'gap_gt_valid_fraction': float(gt_valid.sum()/point_mask.sum().clamp_min(1)),
        'gap_pred_valid_fraction': float(joint.sum()/gt_valid.sum().clamp_min(1)) if gt_valid.any() else None,
        'near_contact_pred_valid_fraction': float(near_joint.sum()/near_gt.sum().clamp_min(1)) if near_gt.any() else None,
        'signed_gap_mae_mm': float((predicted_gap[joint]-gt_gap[joint]).abs().mean()) if joint.any() else None,
        'near_contact_position_error_mm': float(errors[near_gt].mean()) if near_gt.any() else None,
        'negative_gt_gap_fraction': float((gt_gap[gt_valid] < 0).float().mean()) if gt_valid.any() else None,
        'negative_pred_gap_fraction': float((predicted_gap[joint] < 0).float().mean()) if joint.any() else None,
        'gt_penetrating_fraction': float(gt_penetrating.sum()/gt_valid.sum().clamp_min(1)) if gt_valid.any() else None,
        'pred_penetrating_fraction': float(predicted_penetrating.sum()/predicted_valid.sum().clamp_min(1)) if predicted_valid.any() else None,
        'new_penetration_fraction': float(new_penetration.sum()/joint.sum().clamp_min(1)) if joint.any() else None,
        'penetration_excess_mean_mm': float(penetration_excess[joint].mean()) if joint.any() else None,
        'penetration_depth_mae_mm': float((predicted_penetration[joint]-gt_penetration[joint]).abs().mean()) if joint.any() else None,
    }
    return metrics, gt_valid, joint


def evaluation_protocol(dataset, cfg):
    """Describe settings that determine the primary evaluation point population."""
    return {
        'version': 2,
        'eval_points': int(dataset.points),
        'point_source': 'valid_upper_surface_pixels',
        'point_selection': {
            'algorithm': 'numpy_default_rng_choice_without_replacement',
            'seed': 'sha256(file_name)[:8]_little_endian',
            'version': 1,
        },
        'point_coordinates': 'label_frame_pixel_centers_y_inverted_v1',
        'precision': 'fp32',
        'aggregation': 'point_mean_then_sample_mean_then_case_mean_v1',
        'gap_sampling': 'bilinear_align_corners_false_all_contributors_valid_v1',
        'penetration': {
            'tolerance_mm': float(cfg.evaluation.penetration_tolerance_mm),
            'raw_predicted_denominator': 'predicted_valid_points',
            'paired_denominator': 'gt_and_predicted_joint_valid_points',
        },
    }


def evaluation_contract_fingerprint(checkpoint_contract):
    """Hash data/geometry semantics while allowing model architectures to differ."""
    compatible = {key: checkpoint_contract.get(key) for key in
                  ('channel_contract', 'input_size', 'projection', 'fdi_maps')}
    if any(value is None for value in compatible.values()):
        raise ValueError('Checkpoint contract lacks fields required by the evaluation protocol')
    return digest(compatible)


@torch.no_grad()
def evaluate_model(model, dataset, cfg, baseline, device, bootstrap=False, collect_points=False, partition='val', has_test=False, nearest_surface=False):
    model.eval()
    rows, point_chunks, gap_point_chunks = [], [], []
    gt_penetration_chunks, predicted_penetration_chunks = [], []
    penetration_excess_chunks, penetration_difference_chunks = [], []
    tooth_gap_errors = defaultdict(list)
    evaluated_point_sets = []
    tooth_diagnostics = defaultdict(int)
    local_correlation_diagnostics = defaultdict(float)
    constant_q = torch.tensor(baseline['quaternion'], dtype=torch.float32, device=device)
    constant_t = torch.tensor(baseline['translation'], dtype=torch.float32, device=device)
    constant_r = quaternion_to_matrix(constant_q)
    for batch in loader(dataset, cfg, device):
        batch = prepare_batch(batch, dataset, device)
        prediction = deployment_forward(model, batch, device)
        merge_tooth_token_diagnostics(tooth_diagnostics, prediction.get('tooth_token_diagnostics', {}))
        merge_local_correlation_diagnostics(
            local_correlation_diagnostics, prediction.get('local_correlation_diagnostics', {}))
        with torch.autocast(device_type=device.type, enabled=False):
            errors = point_errors(prediction, batch)
            gt_points = transform_points(batch['points'], quaternion_to_matrix(batch['quaternion']), batch['translation'])
            predicted_points = transform_points(batch['points'], prediction['rotation'], prediction['translation'])
            gt_gap, gt_gap_valid = sample_lower_gap(gt_points, batch['lower_depth_local'], batch['lower_mask'], batch['projection'])
            predicted_gap, predicted_gap_valid = sample_lower_gap(predicted_points, batch['lower_depth_local'], batch['lower_mask'], batch['projection'])
            identity_errors = torch.linalg.vector_norm(batch['points']-gt_points, dim=-1)
            constant_errors = torch.linalg.vector_norm(transform_points(batch['points'], constant_r, constant_t)-gt_points, dim=-1)
            angles = angular_error_deg(prediction['quaternion'], batch['quaternion'])
            delta_t = prediction['translation']-batch['translation']
        for j, index in enumerate(batch['record_index']):
            record = dataset.records[index]
            mask = batch['point_mask'][j]
            row = {k: record[k] for k in ['file_name', 'case_name', 'patient_id', 'stirred', 'edge_upper', 'edge_lower', 'clipped_pixels', 'upper_teeth', 'lower_teeth', 'target_angle_deg']}
            row['augmentation_profile'] = record.get(
                'augmentation_profile', 'legacy_stirred' if record['stirred'] else 'original')
            for side in ('upper', 'lower'):
                mapping = dataset.maps[side]['index_to_fdi']
                indices = torch.unique(batch[f'{side}_ids'][j]).cpu().tolist()
                row[f'visible_{side}_fdi'] = [int(mapping[index]) for index in indices if index]
            row.update(model_error_mm=float(errors[j][mask].mean()), identity_error_mm=float(identity_errors[j][mask].mean()), constant_error_mm=float(constant_errors[j][mask].mean()), angle_deg=float(angles[j]), translation_error_mm=float(torch.linalg.vector_norm(delta_t[j])), degenerate_rotation=bool(prediction['degenerate_rotation'][j]))
            qpred=prediction['quaternion'][j]; qgt=batch['quaternion'][j]
            row['quaternion_l2_sign_invariant']=float(torch.minimum(torch.linalg.vector_norm(qpred-qgt),torch.linalg.vector_norm(qpred+qgt)))
            gap_metrics, gv, joint = gap_sample_metrics(
                errors[j], gt_gap[j], gt_gap_valid[j], predicted_gap[j], predicted_gap_valid[j], mask,
                cfg.evaluation.penetration_tolerance_mm)
            row.update(gap_metrics)
            predicted_valid = predicted_gap_valid[j] & mask
            tolerance = cfg.evaluation.penetration_tolerance_mm
            gt_penetration = torch.relu(-gt_gap[j]-tolerance)
            predicted_penetration = torch.relu(-predicted_gap[j]-tolerance)
            gt_penetration_chunks.append(gt_penetration[gv & (gt_penetration > 0)].cpu().numpy())
            predicted_penetration_chunks.append(predicted_penetration[predicted_valid & (predicted_penetration > 0)].cpu().numpy())
            excess = torch.relu(predicted_penetration-gt_penetration)
            penetration_excess_chunks.append(excess[joint].cpu().numpy())
            penetration_difference_chunks.append((predicted_penetration[joint]-gt_penetration[joint]).abs().cpu().numpy())
            selected_points = np.ascontiguousarray(
                batch['points'][j, mask].detach().cpu().numpy(), dtype='<f4')
            evaluated_point_sets.append({
                'sample': record['file_name'],
                'count': int(mask.sum()),
                'sha256': hashlib.sha256(selected_points.tobytes()).hexdigest(),
            })
            if joint.any():
                absolute_gap=(predicted_gap[j]-gt_gap[j]).abs()
                gap_point_chunks.append(absolute_gap[joint].cpu().numpy())
                for tooth in torch.unique(batch['point_tooth'][j,joint]):
                    tooth_id=int(tooth); tooth_gap_errors[tooth_id].extend(absolute_gap[joint & (batch['point_tooth'][j]==tooth)].cpu().tolist())
            if nearest_surface:
                from scipy.spatial import cKDTree
                lower_mask = batch['lower_mask'][j,0].cpu().numpy().astype(bool)
                yy,xx = np.nonzero(lower_mask); mm,ox,oy = batch['projection'][j].cpu().numpy()
                lower_z = batch['lower_depth_local'][j,0].cpu().numpy()[yy,xx]
                lower_points = np.stack(((xx+.5)*mm-ox,(lower_mask.shape[0]-yy-.5)*mm-oy,lower_z),-1)
                tree=cKDTree(lower_points)
                pp=predicted_points[j,mask].cpu().numpy(); gp=gt_points[j,mask].cpu().numpy()
                row['nearest_surface_distance_mae_mm']=float(np.abs(tree.query(pp)[0]-tree.query(gp)[0]).mean())
            for k, axis in enumerate('xyz'):
                row[f'translation_d{axis}_mm'] = float(delta_t[j, k])
                row[f'translation_abs_d{axis}_mm'] = abs(float(delta_t[j, k]))
            rows.append(row)
            if collect_points:
                point_chunks.append(errors[j][mask].cpu().numpy())
    if not rows:
        raise ValueError(f'{partition} is empty; no evaluation performed')
    point_array = np.concatenate(point_chunks) if collect_points else None
    report, cases = aggregate(rows, point_array, cfg.evaluation.bootstrap if bootstrap else None, partition, has_test)
    def distribution(values):
        values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
        return {'count': int(len(values)), 'mean': float(values.mean()), 'median': float(np.median(values)), 'p95': float(np.percentile(values,95))} if len(values) else {'count': 0, 'mean': None, 'median': None, 'p95': None}
    gap_keys = ['signed_gap_mae_mm','near_contact_position_error_mm','gap_gt_valid_fraction',
                'gap_pred_valid_fraction','near_contact_pred_valid_fraction',
                'negative_gt_gap_fraction','negative_pred_gap_fraction']
    report['gap_metrics'] = {}
    for key in gap_keys:
        sample_dist = distribution([row.get(key) for row in rows])
        by_case = defaultdict(list)
        for row in rows:
            if row.get(key) is not None: by_case[row['case_name']].append(row[key])
        case_dist = distribution([sum(v)/len(v) for v in by_case.values()])
        report['gap_metrics'][key] = {'sample': sample_dist, 'case': case_dist}
    report['gap_metrics']['signed_gap_point_mae_mm'] = distribution(np.concatenate(gap_point_chunks) if gap_point_chunks else [])
    penetration_keys = ['gt_penetrating_fraction', 'pred_penetrating_fraction',
                        'new_penetration_fraction', 'penetration_excess_mean_mm',
                        'penetration_depth_mae_mm']
    report['penetration_metrics'] = {'tolerance_mm': float(cfg.evaluation.penetration_tolerance_mm)}
    for key in penetration_keys:
        sample_dist = distribution([row.get(key) for row in rows])
        by_case = defaultdict(list)
        for row in rows:
            if row.get(key) is not None:
                by_case[row['case_name']].append(row[key])
        case_dist = distribution([sum(values)/len(values) for values in by_case.values()])
        report['penetration_metrics'][key] = {'sample': sample_dist, 'case': case_dist}
    def concatenate(chunks):
        populated = [chunk for chunk in chunks if len(chunk)]
        return np.concatenate(populated) if populated else []
    report['penetration_metrics']['point_depth_mm'] = {
        'gt_penetrating_points': distribution(concatenate(gt_penetration_chunks)),
        'predicted_penetrating_points': distribution(concatenate(predicted_penetration_chunks)),
        'excess_over_gt_all_joint_points': distribution(concatenate(penetration_excess_chunks)),
        'absolute_difference_all_joint_points': distribution(concatenate(penetration_difference_chunks)),
    }
    mapping = dataset.maps['upper']['index_to_fdi']
    inverse = {int(k):int(v) for k,v in (mapping.items() if isinstance(mapping,dict) else enumerate(mapping))}
    report['gap_metrics']['by_upper_fdi'] = {str(inverse.get(k,k)):distribution(v) for k,v in sorted(tooth_gap_errors.items()) if k}
    if nearest_surface:
        report['nearest_surface_distance_mae_mm'] = distribution([r.get('nearest_surface_distance_mae_mm') for r in rows])
    report['evaluation_precision'] = 'fp32'
    report['evaluation_protocol'] = evaluation_protocol(dataset, cfg)
    report['evaluation_protocol_fingerprint'] = digest(report['evaluation_protocol'])
    report['evaluation_points_fingerprint'] = digest(
        sorted(evaluated_point_sets, key=lambda item: item['sample']))
    if tooth_diagnostics:
        report['tooth_token_diagnostics'] = summarize_tooth_token_diagnostics(tooth_diagnostics)
    if local_correlation_diagnostics:
        report['local_correlation_diagnostics'] = summarize_local_correlation_diagnostics(
            local_correlation_diagnostics)
    return report, rows, cases, point_array


def selected_records(manifest, split, partition):
    names = set(split['subsets'][partition]['samples'])
    records = [r for r in manifest['records'] if r['file_name'] in names]
    if not records:
        raise ValueError(f'{partition} split is empty (test=0 is supported; select val explicitly)')
    return records


def _format_duration(seconds):
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f'{hours} h {minutes:02d} min {secs:02d} s'
    if minutes:
        return f'{minutes} min {secs:02d} s'
    return f'{secs} s'


def merge_tooth_dropout_stats(total, update):
    """Merge JSON-safe counters produced by individual training batches."""
    for key in ('samples', 'requested', 'applied', 'skipped_no_candidates', 'dropped_teeth'):
        total[key] += int(update.get(key, 0))
    for section in ('modes',):
        for key, value in update.get(section, {}).items():
            total[section][key] = total[section].get(key, 0) + int(value)
    for section in ('dropped_by_fdi', 'remaining_teeth'):
        for side, values in update.get(section, {}).items():
            for key, value in values.items():
                total[section][side][str(key)] = total[section][side].get(str(key), 0) + int(value)
    return total


def summarize_tooth_dropout(stats):
    samples, requested, applied = stats['samples'], stats['requested'], stats['applied']
    return {
        'samples': samples,
        'requested': requested,
        'requested_fraction': requested / samples if samples else 0.,
        'applied': applied,
        'applied_fraction': applied / samples if samples else 0.,
        'skipped_no_candidates': stats['skipped_no_candidates'],
        'skipped_no_candidates_fraction': stats['skipped_no_candidates'] / requested if requested else 0.,
        'mean_dropped_teeth': stats['dropped_teeth'] / applied if applied else 0.,
        'modes': copy.deepcopy(stats['modes']),
        'dropped_by_fdi': copy.deepcopy(stats['dropped_by_fdi']),
        'remaining_teeth': copy.deepcopy(stats['remaining_teeth']),
    }


def save_tooth_dropout_epoch(run_dir, epoch, stats):
    path = run_dir/'tooth_dropout_history.json'
    history = read_json(path) if path.exists() else {}
    history[str(epoch)] = summarize_tooth_dropout(stats)
    write_json(path, history)
    return history[str(epoch)]


def merge_tooth_token_diagnostics(total, update):
    for key, value in update.items():
        value = value.detach() if torch.is_tensor(value) else value
        total[key] = total.get(key, 0) + value
    return total


def summarize_tooth_token_diagnostics(values):
    result = {key: int(value) for key, value in values.items()}
    for side in ('upper', 'lower'):
        visible = result.get(f'{side}_full_resolution_visible_teeth', 0)
        missing = result.get(f'{side}_coarse_missing_teeth', 0)
        counterpart = result.get(f'{side}_counterpart_valid', 0)
        result[f'{side}_coarse_missing_fraction'] = missing / visible if visible else 0.
        result[f'{side}_counterpart_valid_fraction'] = counterpart / visible if visible else 0.
    return result


def merge_local_correlation_diagnostics(total, update):
    for key, value in update.items():
        value = value.detach() if torch.is_tensor(value) else value
        total[key] = total.get(key, 0.) + value
    return total


def summarize_local_correlation_diagnostics(values):
    values = {key: float(value) for key, value in values.items()}
    result = {}
    for direction in ('upper_to_lower', 'lower_to_upper'):
        surface = values.get(f'{direction}_surface_queries', 0.)
        valid = values.get(f'{direction}_valid_queries', 0.)
        denominator = valid if valid else 1.
        result[direction] = {
            'surface_queries': int(surface),
            'valid_queries': int(valid),
            'valid_query_fraction': valid / surface if surface else 0.,
            'mean_valid_keys': values.get(f'{direction}_valid_keys', 0.) / denominator,
            'mean_valid_key_fraction': values.get(f'{direction}_valid_key_fraction_sum', 0.) / denominator,
            'mean_max_probability': values.get(f'{direction}_max_probability_sum', 0.) / denominator,
            'mean_max_probability_excess': values.get(f'{direction}_max_probability_excess_sum', 0.) / denominator,
            'mean_max_similarity': values.get(f'{direction}_max_similarity_sum', 0.) / denominator,
            'mean_corrected_offset_mm': values.get(f'{direction}_corrected_offset_mm_sum', 0.) / denominator,
            'boundary_argmax_fraction': values.get(f'{direction}_boundary_argmax', 0.) / denominator,
            'boundary_probability_excess': values.get(f'{direction}_boundary_probability_excess_sum', 0.) / denominator,
        }
    return result


def val_summary(report):
    """Rotation/translation view of a validation report; the same fields feed the epoch line, history.csv, TensorBoard and the final summary."""
    return {
        'val_angle_mean_deg': report['case_angle_deg']['mean'],
        'val_angle_p95_deg': report['case_angle_deg']['p95'],
        'val_translation_mean_mm': report['case_translation_error_mm']['mean'],
        'val_translation_p95_mm': report['case_translation_error_mm']['p95'],
        'val_abs_dx_mm': report['case_translation_abs_dx_mm']['mean'],
        'val_abs_dy_mm': report['case_translation_abs_dy_mm']['mean'],
        'val_abs_dz_mm': report['case_translation_abs_dz_mm']['mean'],
        'val_within_1mm': report['case_success_rates']['1.0'],
    }


def _format_val(v):
    return f"angle={v['val_angle_mean_deg']:.2f}deg |dt|={v['val_translation_mean_mm']:.3f}mm (x{v['val_abs_dx_mm']:.2f} y{v['val_abs_dy_mm']:.2f} z{v['val_abs_dz_mm']:.2f}) within1mm={100*v['val_within_1mm']:.0f}%"


def _append_history(path, row):
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train(cfg, resume=None, backbone_checkpoint=None, overfit_samples=0, max_steps=None):
    if resume and backbone_checkpoint:
        raise ValueError('Resume and backbone-only transfer are mutually exclusive')
    manifest, split = load_prepared(cfg)
    maps = manifest['fdi_maps']
    projection = manifest['projection']
    train_records = selected_records(manifest, split, 'train')
    baseline = constant_baseline(train_records)
    val_records = selected_records(manifest, split, 'val')
    smoke = overfit_samples > 0
    if smoke:
        if overfit_samples < 2 or overfit_samples % 2:
            raise ValueError('--overfit-samples must be a positive even number (complete case pairs)')
        cases = sorted({r['case_name'] for r in train_records})
        chosen = set(np.random.default_rng(42).permutation(cases)[:overfit_samples//2])
        train_records = [r for r in train_records if r['case_name'] in chosen]
        if len(train_records) != overfit_samples:
            raise ValueError('Not enough training cases for smoke subset')
        val_records = train_records
        cfg = copy.deepcopy(cfg)
        cfg.model.shared_dropout = cfg.model.rotation_head.dropout = cfg.model.translation_head.dropout = 0.
        cfg.model.interaction.dropout = 0.
        cfg.model.tooth_tokens.dropout = 0.
        cfg.augmentation.upper_inplane.enabled = False
        cfg.augmentation.upper_depth_shift.enabled = False
        cfg.augmentation.tooth_dropout.enabled = False
    seed_all(cfg.experiment.seed)
    device = device_for(cfg.train.device)
    precision, amp_dtype = precision_for(cfg, device)
    cv2.setNumThreads(1)
    # Avoid excessive CPU threading on workstations and in DataLoader workers.
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    run_dir = resolve_path(cfg.experiment.output_dir)/cfg.experiment.name
    if resume:
        checkpoint = load_checkpoint(resume)
        check_contract(checkpoint, cfg)
        validate_projection(projection, checkpoint['contract']['projection'], 'resume dataset')
        if checkpoint['contract']['fdi_maps'] != maps:
            raise ValueError('Resume FDI mapping differs from checkpoint')
        if checkpoint['dataset_fingerprint'] != manifest['dataset_fingerprint'] or checkpoint['split_fingerprint'] != split['fingerprint']:
            raise ValueError('Resume requires identical dataset and split fingerprints')
        if comparable_spec(checkpoint['training_spec']) != training_spec(cfg, overfit_samples):
            raise ValueError('Resume requires identical training schedule/loss/seed and overfit subset; max_steps may increase')
        if checkpoint['precision'] != precision:
            raise ValueError('Resume precision differs from checkpoint')
        run_dir = Path(resume).resolve().parent
    else:
        checkpoint = None
        if run_dir.exists():
            raise ValueError(f'Run already exists: {run_dir}; use --resume or another experiment.name')
        run_dir.mkdir(parents=True)
    model = ArticulationModel(cfg, pretrained=False if checkpoint or backbone_checkpoint else None, fdi_maps=maps).to(device)
    transferred = load_backbone(model, backbone_checkpoint, maps) if backbone_checkpoint else []
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay)
    batches_per_epoch = math.ceil(len(train_records)/cfg.train.batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch/cfg.train.gradient_accumulation_steps)
    total_steps = cfg.train.epochs*updates_per_epoch
    warmup_steps = cfg.train.warmup_epochs*updates_per_epoch
    minimum = cfg.train.min_learning_rate/cfg.train.learning_rate
    def factor(step):
        if step < warmup_steps:
            return max(1e-8, (step+1)/max(warmup_steps, 1))
        progress = min(1., (step-warmup_steps)/max(total_steps-warmup_steps, 1))
        return minimum + (1-minimum)*.5*(1+math.cos(math.pi*progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
    step, epoch_start, batch_start, best, stale = 0, 0, 0, float('inf'), 0
    best_epoch, trained_seconds, last_epoch, stop_reason = 0, 0., 0, 'completed'
    auxiliary_best = {}
    augmentation_progress = None
    if checkpoint:
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        scaler.load_state_dict(checkpoint['scaler_state'])
        step, epoch_start, batch_start = checkpoint['step'], checkpoint['next_epoch'], checkpoint['next_batch']
        best, stale = checkpoint['best_metric'], checkpoint['stale_epochs']
        best_epoch, trained_seconds, last_epoch = checkpoint.get('best_epoch', 0), checkpoint.get('training_seconds', 0.), epoch_start
        baseline = checkpoint['constant_baseline']
        restore_rng(checkpoint['rng_state'])
        auxiliary_best = copy.deepcopy(checkpoint.get('auxiliary_best', {}))
        augmentation_progress = copy.deepcopy(checkpoint.get('augmentation_progress'))
        for criterion, selection in auxiliary_best.items():
            path = run_dir/f'best_{criterion}.pt'
            if not path.exists() or load_checkpoint(path).get('selection') != selection:
                raise ValueError(f'Resume requires matching auxiliary checkpoint: {path}. Use last.pt from the same run.')
        if not auxiliary_best:
            print('Legacy resume: angle/translation selection starts with the next validation; historical best weights cannot be reconstructed.', flush=True)
    train_dataset = ArticulationDataset(train_records, resolve_path(cfg.data.root), cfg.features, cfg.loss.train_points, True, cfg.experiment.seed, maps, raw=cfg.train.gpu_preprocessing, projection=projection, model=cfg.model, augmentation=cfg.augmentation)
    val_dataset = ArticulationDataset(val_records, resolve_path(cfg.data.root), cfg.features, cfg.loss.eval_points, maps=maps, raw=cfg.train.gpu_preprocessing, projection=projection, model=cfg.model, augmentation=cfg.augmentation)
    environment = {'python': platform.python_version(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'opencv': cv2.__version__, 'numpy': np.__version__, 'device': str(device), 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None, 'precision': precision, 'training_seed': cfg.experiment.seed, 'split_seed': split.get('generation', {}).get('seed'), 'dataset_fingerprint': manifest['dataset_fingerprint'], 'split_fingerprint': split['fingerprint'], 'transferred_backbone_keys': transferred, 'overfit_samples': overfit_samples, 'gpu_preprocessing': cfg.train.gpu_preprocessing, 'batch_profile': {'microbatch': cfg.train.batch_size, 'gradient_accumulation_steps': cfg.train.gradient_accumulation_steps, 'effective_batch': cfg.train.batch_size*cfg.train.gradient_accumulation_steps}}
    environment.update(evaluation_precision='fp32', prediction_precision='fp32')
    if not checkpoint:
        (run_dir/'resolved.yaml').write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding='utf-8')
        write_json(run_dir/'environment.json', environment)
        write_json(run_dir/'contract.json', contract(cfg, projection, maps))
        write_json(run_dir/'constant_baseline.json', baseline)
        if smoke:
            write_json(run_dir/'overfit_samples.json', [r['file_name'] for r in train_records])
    writer = None
    if cfg.logging.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run_dir/'tensorboard'), purge_step=step if checkpoint else None)
    started = time.time()
    try:
        for epoch in range(epoch_start, cfg.train.epochs):
            if max_steps is not None and step >= max_steps:
                stop_reason = 'max_steps'
                break
            train_dataset.epoch = epoch
            order = torch.randperm(len(train_records), generator=torch.Generator().manual_seed(cfg.experiment.seed+epoch)).tolist()
            consumed = batch_start if epoch == epoch_start else 0
            order = order[consumed*cfg.train.batch_size:]
            model.train()
            epoch_started = time.time()
            totals, batches = defaultdict(float), 0
            tooth_token_diagnostics = defaultdict(int)
            local_correlation_diagnostics = defaultdict(float)
            if augmentation_progress and augmentation_progress.get('epoch') == epoch and batch_start:
                tooth_dropout_stats = augmentation_progress['tooth_dropout']
            else:
                tooth_dropout_stats = empty_tooth_dropout_stats()
            iterator = iter(loader(train_dataset, cfg, device, order))
            while True:
                window = []
                for _ in range(cfg.train.gradient_accumulation_steps):
                    try: window.append(next(iterator))
                    except StopIteration: break
                if not window: break
                window_samples = sum(int(raw['quaternion'].shape[0]) for raw in window)
                optimizer.zero_grad(set_to_none=True)
                update_components = defaultdict(float)
                degenerate_count = 0
                for raw in window:
                    batch = prepare_batch(raw, train_dataset, device, augment=True)
                    merge_tooth_dropout_stats(tooth_dropout_stats, batch.pop('_tooth_dropout_stats', {}))
                    batch_samples = int(batch['quaternion'].shape[0])
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        prediction = model(batch)
                    merge_tooth_token_diagnostics(tooth_token_diagnostics, prediction.get('tooth_token_diagnostics', {}))
                    merge_local_correlation_diagnostics(
                        local_correlation_diagnostics,
                        prediction.get('local_correlation_diagnostics', {}),
                    )
                    components = losses(prediction, batch, cfg.loss)
                    if not torch.isfinite(components['total']):
                        raise RuntimeError('Non-finite loss; stopping without overwriting the last valid checkpoint')
                    fraction = batch_samples/window_samples
                    scaler.scale(components['total']*fraction).backward()
                    for key,value in components.items(): update_components[key] += float(value.detach())*fraction
                    degenerate_count += int(prediction['degenerate_rotation'].sum())
                scaler.unscale_(optimizer)
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.gradient_clip_norm, error_if_nonfinite=not scaler.is_enabled())
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped = scaler.is_enabled() and scaler.get_scale() < old_scale
                if torch.isfinite(gradient_norm) and not skipped:
                    scheduler.step()
                step += 1
                consumed += len(window)
                batches += 1
                for key, value in update_components.items():
                    totals[key] += value
                    if writer:
                        writer.add_scalar('train/'+key, value, step)
                if writer:
                    writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], step)
                    writer.add_scalar('train/degenerate_rotation', degenerate_count, step)
                    writer.add_scalar('train/skipped_nonfinite_gradient', int(skipped or not torch.isfinite(gradient_norm)), step)
                if step % cfg.train.log_every_steps == 0:
                    print(f'epoch={epoch+1} step={step} loss={update_components["total"]:.5f} elapsed={time.time()-started:.0f}s', flush=True)
                if max_steps is not None and step >= max_steps:
                    break
            complete_epoch = consumed >= batches_per_epoch
            if smoke and step % 10 != 0 and epoch+1 < cfg.train.epochs and (max_steps is None or step < max_steps):
                continue
            val_started = time.time()
            epoch_seconds = val_started-epoch_started
            report, _, _, _ = evaluate_model(model, val_dataset, cfg, baseline, device, partition='overfit_train' if smoke else 'val', has_test=bool(split['subsets']['test']['samples']))
            val_seconds = time.time()-val_started
            score = report['case_mean_surface_error_mm']
            improved = score < best
            if improved:
                best, stale, best_epoch = score, 0, epoch+1
            elif complete_epoch:
                stale += 1
            last_epoch = epoch+1
            tooth_summary = summarize_tooth_token_diagnostics(tooth_token_diagnostics) if tooth_token_diagnostics else {}
            tooth_history = {f'train_tooth_{key}': value for key, value in tooth_summary.items() if key.endswith('_fraction')}
            val_tooth = report.get('tooth_token_diagnostics', {})
            tooth_history.update({f'val_tooth_{key}': value for key, value in val_tooth.items() if key.endswith('_fraction')})
            correlation_summary = summarize_local_correlation_diagnostics(local_correlation_diagnostics) if local_correlation_diagnostics else {}
            val_correlation = report.get('local_correlation_diagnostics', {})
            correlation_history = {}
            for partition_name, summary_values in (('train', correlation_summary), ('val', val_correlation)):
                for direction, metrics in summary_values.items():
                    for key, value in metrics.items():
                        correlation_history[f'corr_{partition_name}_{direction}_{key}'] = value
            history = {'epoch': epoch+1, 'step': step, **{f'train_{k}': v/max(batches, 1) for k, v in totals.items()}, **tooth_history, **correlation_history, 'val_case_mean_mm': score, 'val_case_median_mm': report['case_surface_error_mm']['median'], 'val_case_p95_mm': report['case_surface_error_mm']['p95'], **val_summary(report), 'lr': optimizer.param_groups[0]['lr'], 'epoch_seconds': round(epoch_seconds, 1), 'val_seconds': round(val_seconds, 1), 'stale_epochs': stale}
            _append_history(run_dir/'history.csv', history)
            if writer:
                for key in ['mean', 'median', 'p95']:
                    writer.add_scalar('val/case_'+key+'_mm', report['case_surface_error_mm'][key], step)
                for key, value in val_summary(report).items():
                    writer.add_scalar('val/'+key[4:], value, step)
                for key, value in tooth_summary.items():
                    if key.endswith('_fraction'):
                        writer.add_scalar('train/tooth_tokens/'+key, value, step)
                for key, value in val_tooth.items():
                    if key.endswith('_fraction'):
                        writer.add_scalar('val/tooth_tokens/'+key, value, step)
                for partition_name, summary_values in (('train', correlation_summary), ('val', val_correlation)):
                    for direction, metrics in summary_values.items():
                        for key, value in metrics.items():
                            if key not in ('surface_queries', 'valid_queries'):
                                writer.add_scalar(
                                    f'{partition_name}/local_correlation/{direction}/{key}', value, step)
                if cfg.augmentation.tooth_dropout.enabled:
                    dropout_summary = summarize_tooth_dropout(tooth_dropout_stats)
                    for key in ('requested_fraction', 'applied_fraction', 'skipped_no_candidates_fraction', 'mean_dropped_teeth'):
                        writer.add_scalar('augmentation/tooth_dropout/'+key, dropout_summary[key], step)
                    for mode, value in dropout_summary['modes'].items():
                        writer.add_scalar('augmentation/tooth_dropout/mode_'+mode, value, step)
                    for side, values in dropout_summary['dropped_by_fdi'].items():
                        for fdi, value in values.items():
                            writer.add_scalar(f'augmentation/tooth_dropout/{side}_fdi_{fdi}', value, step)
                writer.flush()
            dropout_summary = None
            if cfg.augmentation.tooth_dropout.enabled:
                dropout_summary = save_tooth_dropout_epoch(run_dir, epoch+1, tooth_dropout_stats)
            progress = None if complete_epoch else {'epoch': epoch, 'processed_samples': tooth_dropout_stats['samples'], 'tooth_dropout': copy.deepcopy(tooth_dropout_stats)}
            payload = {'format_version': 6, 'config': cfg.to_dict(), 'contract': contract(cfg, projection, maps), 'contract_fingerprint': digest(contract(cfg, projection, maps)), 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(), 'scaler_state': scaler.state_dict(), 'rng_state': rng_state(), 'step': step, 'next_epoch': epoch+1 if complete_epoch else epoch, 'next_batch': 0 if complete_epoch else consumed, 'best_metric': best, 'stale_epochs': stale, 'best_epoch': best_epoch, 'training_seconds': trained_seconds + time.time()-started, 'precision': precision, 'evaluation_precision': 'fp32', 'constant_baseline': baseline, 'dataset_fingerprint': manifest['dataset_fingerprint'], 'split_fingerprint': split['fingerprint'], 'training_spec': training_spec(cfg, overfit_samples), 'augmentation_progress': progress}
            auxiliary_improved = []
            for criterion, value in [('angle', report['case_angle_deg']['mean']), ('translation', report['case_translation_error_mm']['mean'])]:
                if value < auxiliary_best.get(criterion, {}).get('value', float('inf')):
                    auxiliary_best[criterion] = {'criterion': criterion, 'value': value, 'epoch': epoch+1, 'step': step}
                    auxiliary_improved.append(criterion)
            payload['auxiliary_best'] = copy.deepcopy(auxiliary_best)
            for criterion in auxiliary_improved:
                atomic_save(run_dir/f'best_{criterion}.pt', {**payload, 'selection': auxiliary_best[criterion]})
                print(f'best_{criterion}.pt: epoch={epoch+1} value={auxiliary_best[criterion]["value"]:.6f}', flush=True)
            atomic_save(run_dir/'last.pt', payload)
            if improved:
                atomic_save(run_dir/'best.pt', {**payload, 'selection': {'criterion': 'geometry', 'value': best, 'epoch': best_epoch, 'step': step}})
            train_summary = ' '.join(f'{k[6:]}={v:.5f}' for k, v in history.items() if k.startswith('train_'))
            print(f'epoch={epoch+1}/{cfg.train.epochs} step={step} | train {train_summary} | val mean={score:.4f}mm median={history["val_case_median_mm"]:.4f}mm p95={history["val_case_p95_mm"]:.4f}mm {_format_val(history)} best={best:.4f}mm stale={stale}/{cfg.train.early_stopping_patience} | epoch_time={epoch_seconds:.0f}s val_time={val_seconds:.0f}s lr={history["lr"]:.2e}', flush=True)
            if dropout_summary is not None:
                print('tooth_dropout: '
                      f'requested={dropout_summary["requested_fraction"]:.1%} '
                      f'applied={dropout_summary["applied_fraction"]:.1%} '
                      f'skipped_no_candidates={dropout_summary["skipped_no_candidates"]} '
                      f'mean_dropped={dropout_summary["mean_dropped_teeth"]:.2f} '
                      f'modes={dropout_summary["modes"]}', flush=True)
            if val_correlation:
                upper_corr = val_correlation['upper_to_lower']
                lower_corr = val_correlation['lower_to_upper']
                print('local_correlation val: '
                      f'max_similarity=({upper_corr["mean_max_similarity"]:.3f},'
                      f'{lower_corr["mean_max_similarity"]:.3f}) '
                      f'probability_excess=({upper_corr["mean_max_probability_excess"]:.3f},'
                      f'{lower_corr["mean_max_probability_excess"]:.3f}) '
                      f'boundary_excess=({upper_corr["boundary_probability_excess"]:.3f},'
                      f'{lower_corr["boundary_probability_excess"]:.3f})', flush=True)
            augmentation_progress = None
            if smoke and score < .5:
                stop_reason = 'overfit_threshold'
                break
            if max_steps is not None and step >= max_steps:
                stop_reason = 'max_steps'
                break
            if stale >= cfg.train.early_stopping_patience:
                stop_reason = 'early_stopping'
                print(f'early stopping: no val improvement for {stale} epochs (best {best:.4f}mm at epoch {best_epoch}); stopping after epoch {epoch+1}', flush=True)
                break
        total_seconds = trained_seconds + time.time()-started
        summary = f'training finished ({stop_reason}): epochs={last_epoch}/{cfg.train.epochs} steps={step} time={_format_duration(total_seconds)} ({total_seconds/60:.1f} min)'
        if best_epoch:
            summary += f' | best val mean={best:.4f}mm at epoch {best_epoch} -> best.pt'
        print(summary, flush=True)
        if not (run_dir/'best.pt').exists():
            raise ValueError('No training steps/checkpoint available')
        best_checkpoint = load_checkpoint(run_dir/'best.pt')
        model.load_state_dict(best_checkpoint['model_state'])
        report, rows, cases, points = evaluate_model(model, val_dataset, cfg, baseline, device, bootstrap=not smoke, collect_points=True, partition='overfit_train' if smoke else 'val', has_test=bool(split['subsets']['test']['samples']))
        report.update(dataset_fingerprint=manifest['dataset_fingerprint'], split_fingerprint=split['fingerprint'], checkpoint=str(run_dir/'best.pt'), training_seed=cfg.experiment.seed, overfit_smoke=smoke,
                      model_contract_fingerprint=best_checkpoint['contract_fingerprint'],
                      evaluation_contract_fingerprint=evaluation_contract_fingerprint(best_checkpoint['contract']))
        report['selection'] = best_checkpoint.get('selection', {'criterion': 'geometry', 'value': best_checkpoint['best_metric'], 'epoch': best_checkpoint.get('best_epoch'), 'step': best_checkpoint['step']})
        if smoke:
            report['overfit_acceptance'] = {'passed': report['case_mean_surface_error_mm'] < .5 and step <= 2000, 'steps': step, 'samples': len(train_records), 'threshold_mm': .5, 'independent_validation': False}
        save_evaluation(run_dir/('overfit_evaluation' if smoke else 'evaluation'), report, rows, cases, points)
        final = val_summary(report)
        print(f"final evaluation (best.pt, {'overfit_train' if smoke else 'val'}): mean={report['case_mean_surface_error_mm']:.4f}mm median={report['case_surface_error_mm']['median']:.4f}mm p95={report['case_surface_error_mm']['p95']:.4f}mm {_format_val(final)}", flush=True)
        comparison_paths = [run_dir/('overfit_evaluation' if smoke else 'evaluation')/'metrics.json']
        for criterion in auxiliary_best:
            path = run_dir/f'best_{criterion}.pt'
            auxiliary = load_checkpoint(path)
            model.load_state_dict(auxiliary['model_state'])
            extra, extra_rows, extra_cases, extra_points = evaluate_model(model, val_dataset, cfg, baseline, device, bootstrap=not smoke, collect_points=True, partition='overfit_train' if smoke else 'val', has_test=bool(split['subsets']['test']['samples']))
            extra.update(dataset_fingerprint=manifest['dataset_fingerprint'], split_fingerprint=split['fingerprint'], checkpoint=str(path), training_seed=cfg.experiment.seed, overfit_smoke=smoke, selection=auxiliary['selection'],
                         model_contract_fingerprint=auxiliary['contract_fingerprint'],
                         evaluation_contract_fingerprint=evaluation_contract_fingerprint(auxiliary['contract']))
            directory = run_dir/f'{"overfit_evaluation" if smoke else "evaluation"}_best_{criterion}'
            save_evaluation(directory, extra, extra_rows, extra_cases, extra_points)
            comparison_paths.append(directory/'metrics.json')
            print(f'final evaluation ({path.name}): mean={extra["case_mean_surface_error_mm"]:.4f}mm {_format_val(val_summary(extra))}', flush=True)
        compare_runs(comparison_paths, run_dir/'comparison_checkpoints.csv')
        return {'run_dir': str(run_dir), 'best_case_error_mm': report['case_mean_surface_error_mm'], **{k.replace('val_', 'best_', 1): v for k, v in final.items()}, 'best_epoch': best_epoch, 'epochs': last_epoch, 'steps': step, 'stop_reason': stop_reason, 'training_time': _format_duration(total_seconds), 'training_seconds': round(total_seconds, 1), 'overfit_acceptance': report.get('overfit_acceptance')}
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('CUDA out of memory. Reduce train.batch_size explicitly in YAML; no automatic batch change was made.') from error
    finally:
        if writer:
            writer.close()


def evaluate_checkpoint(cfg, checkpoint_path, partition=None, output=None, nearest_surface=False):
    checkpoint = load_checkpoint(checkpoint_path)
    stored_cfg = from_dict(checkpoint['config'])
    # Model/preprocessing come exclusively from checkpoint; CLI config sets dataset/eval runtime.
    stored_cfg.data = cfg.data
    stored_cfg.train.device = cfg.train.device
    stored_cfg.train.batch_size = cfg.train.batch_size
    stored_cfg.train.num_workers = cfg.train.num_workers
    stored_cfg.train.gpu_preprocessing = cfg.train.gpu_preprocessing
    stored_cfg.evaluation = cfg.evaluation
    manifest, split = load_prepared(stored_cfg)
    validate_projection(manifest['projection'], checkpoint['contract']['projection'], 'evaluation dataset')
    if checkpoint['dataset_fingerprint'] != manifest['dataset_fingerprint'] or checkpoint['split_fingerprint'] != split['fingerprint']:
        raise ValueError('Evaluation dataset/split differs from the training checkpoint')
    if checkpoint['contract']['fdi_maps'] != manifest['fdi_maps']:
        raise ValueError('Manifest/checkpoint FDI map mismatch')
    partition = partition or cfg.evaluation.split
    records = selected_records(manifest, split, partition)
    dataset = ArticulationDataset(records, resolve_path(cfg.data.root), stored_cfg.features, stored_cfg.loss.eval_points, maps=checkpoint['contract']['fdi_maps'], raw=cfg.train.gpu_preprocessing, projection=manifest['projection'], model=stored_cfg.model, augmentation=stored_cfg.augmentation)
    device = device_for(cfg.train.device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model = ArticulationModel(stored_cfg, pretrained=False, fdi_maps=checkpoint['contract']['fdi_maps']).to(device)
    model.load_state_dict(checkpoint['model_state'])
    report, rows, cases, points = evaluate_model(model, dataset, stored_cfg, checkpoint['constant_baseline'], device, True, True, partition, bool(split['subsets']['test']['samples']), nearest_surface)
    report.update(dataset_fingerprint=manifest['dataset_fingerprint'], split_fingerprint=split['fingerprint'], checkpoint=str(checkpoint_path), training_seed=stored_cfg.experiment.seed,
                  model_contract_fingerprint=checkpoint['contract_fingerprint'],
                  evaluation_contract_fingerprint=evaluation_contract_fingerprint(checkpoint['contract']))
    path = Path(output) if output else Path(checkpoint_path).resolve().parent/f'evaluation_{partition}'
    save_evaluation(path, report, rows, cases, points)
    return report


class Predictor:
    def __init__(self, checkpoint_path, device='auto'):
        checkpoint = load_checkpoint(checkpoint_path)
        self.cfg = from_dict(checkpoint['config'])
        self.maps = checkpoint['contract']['fdi_maps']
        self.projection = checkpoint['contract']['projection']
        self.device = device_for(device)
        self.model = ArticulationModel(self.cfg, pretrained=False, fdi_maps=self.maps).to(self.device).eval()
        self.model.load_state_dict(checkpoint['model_state'])

    @torch.no_grad()
    def predict(self, png, metadata):
        metadata = read_json(metadata) if isinstance(metadata, (str, Path)) else metadata
        # This whitelist excludes samples, target quaternions and every target diagnostic.
        projection = validate_projection(metadata, self.projection, 'prediction input')
        batch, _ = preprocess(decode_png(png), projection, self.cfg.features, self.maps, self.cfg.model)
        batch = {k: v.unsqueeze(0).to(self.device) for k, v in batch.items()}
        prediction = deployment_forward(self.model, batch, self.device)
        q = normalize_quaternion(prediction['quaternion'], canonical=True)[0][0].cpu().tolist()
        t = prediction['translation'][0].cpu().tolist()
        if not np.isfinite(q+t).all():
            raise RuntimeError('Model produced a non-finite transform')
        if prediction['degenerate_rotation'].any():
            import warnings
            warnings.warn('Degenerate rotation prediction replaced with a valid fallback', RuntimeWarning)
        return {'quaternion': dict(zip('wxyz', q)), 'translation': dict(zip('xyz', t)), 'translation_unit': 'mm', 'frame': 'label_frame', 'direction': 'input_to_gt'}
