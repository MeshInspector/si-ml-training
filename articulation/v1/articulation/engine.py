from __future__ import annotations

from collections import defaultdict
import copy
import csv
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
from .data import ArticulationDataset, FDI_MAPS, channel_names, collate, collate_raw, decode_png, digest, load_prepared, preprocess, preprocess_batch, projection_contract, read_json, validate_fdi_maps, validate_projection, write_json
from .geometry import angular_error_deg, losses, normalize_quaternion, point_errors, quaternion_to_matrix, transform_points
from .metrics import aggregate, constant_baseline, save_evaluation, compare_runs
from .model import ArticulationModel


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


def prepare_batch(batch, dataset, device):
    """Move a batch to the device; with train.gpu_preprocessing the features are built there from raw uint16."""
    batch = move(batch, device)
    return preprocess_batch(batch, dataset.features, dataset.projection, dataset.maps) if dataset.raw else batch


def loader(dataset, cfg, device, order=None):
    return DataLoader(dataset, batch_size=cfg.train.batch_size, sampler=order, shuffle=False, num_workers=cfg.train.num_workers, pin_memory=device.type == 'cuda', collate_fn=collate_raw if dataset.raw else collate, worker_init_fn=worker_init, generator=torch.Generator().manual_seed(cfg.experiment.seed), persistent_workers=False)


# Logging/performance-only settings: they never change the optimization trajectory, so resume ignores them.
RUNTIME_TRAIN_KEYS = ('log_every_steps', 'gpu_preprocessing')


def training_spec(cfg, overfit_samples):
    return {'train': {k: v for k, v in cfg.to_dict()['train'].items() if k not in RUNTIME_TRAIN_KEYS}, 'loss': cfg.to_dict()['loss'], 'seed': cfg.experiment.seed, 'overfit_samples': overfit_samples}


def comparable_spec(spec):
    # Older checkpoints used hardcoded /10 and beta=1 (physical threshold 10 mm).
    # Only fill missing historical fields; changed settings still reject resume.
    loss = dict(spec['loss'])
    loss.setdefault('translation_normalization_mm', 10.)
    loss.setdefault('translation_huber_delta_mm', 10.)
    return {**spec, 'loss': loss, 'train': {k: v for k, v in spec['train'].items() if k not in RUNTIME_TRAIN_KEYS}}


def contract(cfg, projection, fdi_maps=FDI_MAPS):
    return {'format_version': 2, 'channel_contract': cfg.data.channel_contract, 'input_size': cfg.data.input_size, 'features': cfg.to_dict()['features'], 'model': cfg.to_dict()['model'], 'channel_names': channel_names(cfg.features), 'fdi_maps': fdi_maps, 'projection': projection_contract(projection), 'evaluation_precision': 'fp32'}


def check_contract(checkpoint, cfg=None, allow_legacy=False):
    c = checkpoint.get('contract')
    if not c or checkpoint.get('contract_fingerprint') != digest(c):
        raise ValueError('Checkpoint contract missing or corrupt')
    validate_fdi_maps(c['fdi_maps'])
    stored_cfg = from_dict(checkpoint['config'])
    if c.get('format_version') == 1:
        if not allow_legacy:
            raise ValueError('Legacy checkpoint lacks a fixed projection/FP32 evaluation contract. Start a new run; --backbone-checkpoint can reuse compatible weights. Legacy resume/evaluate/predict are not supported.')
        expected = {'format_version': 1, 'channel_contract': stored_cfg.data.channel_contract, 'input_size': stored_cfg.data.input_size, 'features': stored_cfg.to_dict()['features'], 'model': stored_cfg.to_dict()['model'], 'channel_names': channel_names(stored_cfg.features), 'fdi_maps': c['fdi_maps']}
    elif c.get('format_version') == 2 and c.get('projection') is not None:
        expected = contract(stored_cfg, c['projection'], c['fdi_maps'])
    else:
        raise ValueError('Unsupported checkpoint contract version or missing projection')
    if c != expected:
        raise ValueError('Checkpoint configuration and contract disagree')
    if cfg and (c.get('format_version') != 2 or c != contract(cfg, c['projection'], c['fdi_maps'])):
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
    ck = load_checkpoint(path, allow_legacy=True)
    validate_fdi_maps(fdi_maps)
    own = model.state_dict()
    compatible = {k: v for k, v in ck['model_state'].items() if k.startswith('backbone.') and k in own and own[k].shape == v.shape}
    stem_compatible = ck['contract']['channel_names'] == model.channel_names and 'backbone.conv1.weight' in compatible
    embedding_keys = [f'embeddings.{side}.weight' for side in model.embeddings]
    if embedding_keys:
        # Learned FDI coordinates and conv1 are one transferable unit.
        stem_compatible = stem_compatible and ck['contract']['fdi_maps'] == fdi_maps and all(
            k in ck['model_state'] and ck['model_state'][k].shape == own[k].shape for k in embedding_keys)
    if not stem_compatible:
        compatible = {k: v for k, v in compatible.items() if not k.startswith('backbone.conv1.')}
    elif embedding_keys:
        for k in embedding_keys:
            weight = ck['model_state'][k]
            if not torch.isfinite(weight).all() or weight[0].ne(0).any():
                raise ValueError(f'Invalid learned FDI embedding: {k}; expected finite weights and zero padding')
            compatible[k] = weight
    if ck['config']['model']['backbone'] != model.cfg.model.backbone:
        raise ValueError('Backbone transfer requires the same ResNet variant')
    model.load_state_dict(compatible, strict=False)
    return sorted(compatible)


def deployment_forward(model, batch, device):
    """Shared FP32 forward for checkpoint selection, evaluation and prediction."""
    with torch.autocast(device_type=device.type, enabled=False):
        return model(batch)


@torch.no_grad()
def evaluate_model(model, dataset, cfg, baseline, device, bootstrap=False, collect_points=False, partition='val', has_test=False):
    model.eval()
    rows, point_chunks = [], []
    constant_q = torch.tensor(baseline['quaternion'], dtype=torch.float32, device=device)
    constant_t = torch.tensor(baseline['translation'], dtype=torch.float32, device=device)
    constant_r = quaternion_to_matrix(constant_q)
    for batch in loader(dataset, cfg, device):
        batch = prepare_batch(batch, dataset, device)
        prediction = deployment_forward(model, batch, device)
        with torch.autocast(device_type=device.type, enabled=False):
            errors = point_errors(prediction, batch)
            gt_points = transform_points(batch['points'], quaternion_to_matrix(batch['quaternion']), batch['translation'])
            identity_errors = torch.linalg.vector_norm(batch['points']-gt_points, dim=-1)
            constant_errors = torch.linalg.vector_norm(transform_points(batch['points'], constant_r, constant_t)-gt_points, dim=-1)
            angles = angular_error_deg(prediction['quaternion'], batch['quaternion'])
            delta_t = prediction['translation']-batch['translation']
        for j, index in enumerate(batch['record_index']):
            record = dataset.records[index]
            mask = batch['point_mask'][j]
            row = {k: record[k] for k in ['file_name', 'case_name', 'patient_id', 'stirred', 'edge_upper', 'edge_lower', 'clipped_pixels', 'upper_teeth', 'lower_teeth', 'target_angle_deg']}
            row.update(model_error_mm=float(errors[j][mask].mean()), identity_error_mm=float(identity_errors[j][mask].mean()), constant_error_mm=float(constant_errors[j][mask].mean()), angle_deg=float(angles[j]), translation_error_mm=float(torch.linalg.vector_norm(delta_t[j])), degenerate_rotation=bool(prediction['degenerate_rotation'][j]))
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
    report['evaluation_precision'] = 'fp32'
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
    model = ArticulationModel(cfg, pretrained=False if checkpoint or backbone_checkpoint else None).to(device)
    transferred = load_backbone(model, backbone_checkpoint, maps) if backbone_checkpoint else []
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay)
    batches_per_epoch = math.ceil(len(train_records)/cfg.train.batch_size)
    total_steps = cfg.train.epochs*batches_per_epoch
    warmup_steps = cfg.train.warmup_epochs*batches_per_epoch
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
        for criterion, selection in auxiliary_best.items():
            path = run_dir/f'best_{criterion}.pt'
            if not path.exists() or load_checkpoint(path).get('selection') != selection:
                raise ValueError(f'Resume requires matching auxiliary checkpoint: {path}. Use last.pt from the same run.')
        if not auxiliary_best:
            print('Legacy resume: angle/translation selection starts with the next validation; historical best weights cannot be reconstructed.', flush=True)
    train_dataset = ArticulationDataset(train_records, resolve_path(cfg.data.root), cfg.features, cfg.loss.train_points, True, cfg.experiment.seed, maps, raw=cfg.train.gpu_preprocessing, projection=projection)
    val_dataset = ArticulationDataset(val_records, resolve_path(cfg.data.root), cfg.features, cfg.loss.eval_points, maps=maps, raw=cfg.train.gpu_preprocessing, projection=projection)
    environment = {'python': platform.python_version(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'opencv': cv2.__version__, 'numpy': np.__version__, 'device': str(device), 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None, 'precision': precision, 'training_seed': cfg.experiment.seed, 'split_seed': split.get('generation', {}).get('seed'), 'dataset_fingerprint': manifest['dataset_fingerprint'], 'split_fingerprint': split['fingerprint'], 'transferred_backbone_keys': transferred, 'overfit_samples': overfit_samples, 'gpu_preprocessing': cfg.train.gpu_preprocessing}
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
            for batch in loader(train_dataset, cfg, device, order):
                batch = prepare_batch(batch, train_dataset, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    prediction = model(batch)
                components = losses(prediction, batch, cfg.loss)
                if not torch.isfinite(components['total']):
                    raise RuntimeError('Non-finite loss; stopping without overwriting the last valid checkpoint')
                scaler.scale(components['total']).backward()
                scaler.unscale_(optimizer)
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.gradient_clip_norm, error_if_nonfinite=not scaler.is_enabled())
                scaler.step(optimizer)
                scaler.update()
                # FP16 overflow is handled by GradScaler; do not advance LR for a skipped update.
                if torch.isfinite(gradient_norm):
                    scheduler.step()
                step += 1
                consumed += 1
                batches += 1
                for key, value in components.items():
                    totals[key] += float(value.detach())
                    if writer:
                        writer.add_scalar('train/'+key, float(value.detach()), step)
                if writer:
                    writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], step)
                    writer.add_scalar('train/degenerate_rotation', int(prediction['degenerate_rotation'].sum()), step)
                    writer.add_scalar('train/skipped_nonfinite_gradient', int(not torch.isfinite(gradient_norm)), step)
                if step % cfg.train.log_every_steps == 0:
                    print(f'epoch={epoch+1} step={step} loss={float(components["total"].detach()):.5f} elapsed={time.time()-started:.0f}s', flush=True)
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
            history = {'epoch': epoch+1, 'step': step, **{f'train_{k}': v/max(batches, 1) for k, v in totals.items()}, 'val_case_mean_mm': score, 'val_case_median_mm': report['case_surface_error_mm']['median'], 'val_case_p95_mm': report['case_surface_error_mm']['p95'], **val_summary(report), 'lr': optimizer.param_groups[0]['lr'], 'epoch_seconds': round(epoch_seconds, 1), 'val_seconds': round(val_seconds, 1), 'stale_epochs': stale}
            _append_history(run_dir/'history.csv', history)
            if writer:
                for key in ['mean', 'median', 'p95']:
                    writer.add_scalar('val/case_'+key+'_mm', report['case_surface_error_mm'][key], step)
                for key, value in val_summary(report).items():
                    writer.add_scalar('val/'+key[4:], value, step)
                writer.flush()
            payload = {'format_version': 2, 'config': cfg.to_dict(), 'contract': contract(cfg, projection, maps), 'contract_fingerprint': digest(contract(cfg, projection, maps)), 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(), 'scaler_state': scaler.state_dict(), 'rng_state': rng_state(), 'step': step, 'next_epoch': epoch+1 if complete_epoch else epoch, 'next_batch': 0 if complete_epoch else consumed, 'best_metric': best, 'stale_epochs': stale, 'best_epoch': best_epoch, 'training_seconds': trained_seconds + time.time()-started, 'precision': precision, 'evaluation_precision': 'fp32', 'constant_baseline': baseline, 'dataset_fingerprint': manifest['dataset_fingerprint'], 'split_fingerprint': split['fingerprint'], 'training_spec': training_spec(cfg, overfit_samples)}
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
        report.update(dataset_fingerprint=manifest['dataset_fingerprint'], split_fingerprint=split['fingerprint'], checkpoint=str(run_dir/'best.pt'), training_seed=cfg.experiment.seed, overfit_smoke=smoke)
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
            extra.update(dataset_fingerprint=manifest['dataset_fingerprint'], split_fingerprint=split['fingerprint'], checkpoint=str(path), training_seed=cfg.experiment.seed, overfit_smoke=smoke, selection=auxiliary['selection'])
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


def evaluate_checkpoint(cfg, checkpoint_path, partition=None, output=None):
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
    dataset = ArticulationDataset(records, resolve_path(cfg.data.root), stored_cfg.features, stored_cfg.loss.eval_points, maps=checkpoint['contract']['fdi_maps'], raw=cfg.train.gpu_preprocessing, projection=manifest['projection'])
    device = device_for(cfg.train.device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model = ArticulationModel(stored_cfg, pretrained=False).to(device)
    model.load_state_dict(checkpoint['model_state'])
    report, rows, cases, points = evaluate_model(model, dataset, stored_cfg, checkpoint['constant_baseline'], device, True, True, partition, bool(split['subsets']['test']['samples']))
    report.update(dataset_fingerprint=manifest['dataset_fingerprint'], split_fingerprint=split['fingerprint'], checkpoint=str(checkpoint_path), training_seed=stored_cfg.experiment.seed)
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
        self.model = ArticulationModel(self.cfg, pretrained=False).to(self.device).eval()
        self.model.load_state_dict(checkpoint['model_state'])

    @torch.no_grad()
    def predict(self, png, metadata):
        metadata = read_json(metadata) if isinstance(metadata, (str, Path)) else metadata
        # This whitelist excludes samples, target quaternions and every target diagnostic.
        projection = validate_projection(metadata, self.projection, 'prediction input')
        batch, _ = preprocess(decode_png(png), projection, self.cfg.features, self.maps)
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
