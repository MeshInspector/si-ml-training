from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
import yaml

from .config import resolve_path
from .data import (PROJECTION_KEYS, decode_png, decode_surfaces, digest, file_stat,
                   fixed_projection, read_json, validate_fdi_maps, validate_split, write_json)
from .geometry import matrix_to_quaternion, quaternion_to_matrix


PROFILE = 'mild_se2_6deg_3mm'


def _exact_mapping(value, allowed, context):
    if not isinstance(value, dict) or set(value) != set(allowed):
        raise ValueError(f'{context} fields must be exactly {sorted(allowed)}')
    return value


def load_generation_config(path):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    _exact_mapping(raw, ('source', 'output', 'generation'), 'generation config')
    source = _exact_mapping(raw['source'], ('root', 'split_file', 'manifest_file'), 'source')
    output = _exact_mapping(raw['output'], ('root', 'split_file', 'manifest_file'), 'output')
    generation = _exact_mapping(raw['generation'], (
        'seed', 'variants_per_train_case', 'max_rotation_deg', 'max_translation_mm',
        'min_retained_fraction', 'max_attempts', 'workers'), 'generation')
    for group, name in ((source, 'source'), (output, 'output')):
        if any(not isinstance(group[key], str) or not group[key].strip() for key in group):
            raise ValueError(f'{name} paths must be nonempty strings')
    integer_fields = ('seed', 'variants_per_train_case', 'max_attempts', 'workers')
    if any(type(generation[key]) is not int for key in integer_fields):
        raise ValueError('generation integer fields must be integers')
    if not 0 <= generation['seed'] < 2**32:
        raise ValueError('generation.seed must be in [0, 2**32)')
    if any(generation[key] <= 0 for key in ('variants_per_train_case', 'max_attempts', 'workers')):
        raise ValueError('variant, attempt and worker counts must be positive')
    for key in ('max_rotation_deg', 'max_translation_mm', 'min_retained_fraction'):
        if type(generation[key]) not in (int, float) or not math.isfinite(generation[key]):
            raise ValueError(f'generation.{key} must be finite')
        generation[key] = float(generation[key])
    if generation['max_rotation_deg'] <= 0 or generation['max_translation_mm'] <= 0:
        raise ValueError('SE(2) rotation and translation limits must be positive')
    if not 0 < generation['min_retained_fraction'] <= 1:
        raise ValueError('min_retained_fraction must be in (0, 1]')
    return {
        'source': {key: resolve_path(value) for key, value in source.items()},
        'output': {key: resolve_path(value) for key, value in output.items()},
        'generation': generation,
        'config_path': path,
    }


def _source(spec):
    source = spec['source']
    split = read_json(source['split_file'])
    manifest = read_json(source['manifest_file'])
    validate_fdi_maps(manifest['fdi_maps'])
    validate_split(split, manifest['records'], manifest['dataset_fingerprint'])
    fixed_projection(manifest['records'], manifest.get('projection'))
    root = source['root']
    if not root.is_dir():
        raise ValueError(f'Source dataset root does not exist: {root}')
    by_file = {record['file_name']: record for record in manifest['records']}
    case_part = {}
    for part in ('train', 'val', 'test'):
        for filename in split['subsets'][part]['samples']:
            case = by_file[filename]['case_name']
            previous = case_part.setdefault(case, part)
            if previous != part:
                raise ValueError(f'Case crosses split subsets: {case}')
    by_case = {}
    for record in manifest['records']:
        by_case.setdefault(record['case_name'], []).append(record)
    for case, records in by_case.items():
        originals = [record for record in records if not record['stirred']]
        if len(originals) != 1:
            raise ValueError(f'Expected exactly one original sample for {case}')
        if case_part[case] == 'train' and not any(record['stirred'] for record in records):
            raise ValueError(f'Train case has no legacy stirred sample: {case}')
    return manifest, split, by_case, case_part


def generation_preview(spec):
    manifest, split, by_case, case_part = _source(spec)
    variants = spec['generation']['variants_per_train_case']
    train_cases = sum(part == 'train' for part in case_part.values())
    source_train = len(split['subsets']['train']['samples'])
    generated = train_cases * variants
    return {
        'dry_run': True,
        'source_dataset_fingerprint': manifest['dataset_fingerprint'],
        'source_samples': len(manifest['records']),
        'train_cases': train_cases,
        'generated_train_samples': generated,
        'output_train_samples': source_train + generated,
        'output_val_samples': len(split['subsets']['val']['samples']),
        'output_total_samples': len(manifest['records']) + generated,
        'output_root': str(spec['output']['root']),
        'output_split': str(spec['output']['split_file']),
        'output_manifest': str(spec['output']['manifest_file']),
    }


def _seed(seed, case_name, variant_index):
    token = f'{seed}|{case_name}|{variant_index}'.encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], 'little')


def _grid(meta, angle_deg, tx, ty):
    height, width = meta['height'], meta['width']
    mm = float(meta['mm_per_pixel'])
    origin = meta['label_frame']['origin_canvas_mm']
    cols = np.arange(width, dtype=np.float32) + .5
    rows = np.arange(height, dtype=np.float32) + .5
    xo = cols[None, :] * mm - float(origin['x'])
    yo = (height - rows[:, None]) * mm - float(origin['y'])
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = xo - tx, yo - ty
    xi, yi = c * dx + s * dy, -s * dx + c * dy
    map_x = (xi + float(origin['x'])) / mm - .5
    map_y = height - (yi + float(origin['y'])) / mm - .5
    return np.broadcast_to(map_x, (height, width)).astype(np.float32), np.broadcast_to(map_y, (height, width)).astype(np.float32)


def warp_upper_se2(image, meta, angle_deg, tx, ty):
    """Warp only upper depth/FDI. Input/output arrays use OpenCV's BGR channel order."""
    surfaces = decode_surfaces(image, meta)
    old_mask = surfaces['upper_mask']
    red = image[..., 2]
    upper_fdi = red // 1000
    lower_fdi = red % 1000 // 10
    map_x, map_y = _grid(meta, angle_deg, tx, ty)
    support = cv2.remap(old_mask.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    new_mask = cv2.remap(old_mask.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    numerator = cv2.remap(surfaces['upper_depth'].astype(np.float32) * old_mask, map_x, map_y,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    depth = np.divide(numerator, np.maximum(support, 1e-6), out=np.zeros_like(numerator), where=support > 1e-6)
    warped_fdi = cv2.remap(upper_fdi.astype(np.uint16), map_x, map_y, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_fdi = np.where(new_mask, warped_fdi, 0).astype(np.uint16)
    level = np.rint(depth / float(meta['mm_per_level'])).astype(np.int64)
    encoded = int(meta['max_level']) - level * int(meta['level_stride'])
    if np.any((encoded[new_mask] <= 0) | (encoded[new_mask] > int(meta['max_level']))):
        raise ValueError('Warped upper depth is outside the PNG depth range')
    output = image.copy()
    output[..., 0] = np.where(new_mask, encoded, 0).astype(np.uint16)
    output[..., 1] = image[..., 1]
    output[..., 2] = (warped_fdi.astype(np.uint32) * 1000 + lower_fdi.astype(np.uint32) * 10).astype(np.uint16)
    retained = float(new_mask.sum()) / max(int(old_mask.sum()), 1)
    return output, retained, max(int(old_mask.sum()) - int(new_mask.sum()), 0)


def compose_target(sample, angle_deg, tx, ty):
    q = torch.tensor([[sample['quaternion'][axis] for axis in 'wxyz']], dtype=torch.float64)
    rotation = quaternion_to_matrix(q).double()
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    aug_rotation = torch.tensor([[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]], dtype=torch.float64)
    new_rotation = rotation @ aug_rotation.transpose(-1, -2)
    offset = torch.tensor([[tx, ty, 0.]], dtype=torch.float64)
    translation = torch.tensor([[sample['translation'][axis] for axis in 'xyz']], dtype=torch.float64)
    new_translation = translation - (new_rotation @ offset[..., None]).squeeze(-1)
    new_q = matrix_to_quaternion(new_rotation.float())[0].double().numpy()
    new_t = new_translation[0].numpy()
    return ({axis: float(value) for axis, value in zip('wxyz', new_q)},
            {axis: float(value) for axis, value in zip('xyz', new_t)})


def _atomic_bytes(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(payload)
    temporary.replace(path)


def _write_png(path, image):
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f'Failed to encode PNG: {path}')
    _atomic_bytes(path, encoded.tobytes())


def _copy(path, destination):
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    shutil.copy2(path, temporary)
    temporary.replace(destination)


def _depth_used(image, meta):
    surfaces = decode_surfaces(image, meta)
    values = np.r_[surfaces['upper_depth'][surfaces['upper_mask']],
                   surfaces['lower_depth'][surfaces['lower_mask']]]
    return {'from': float(values.min()), 'to': float(values.max())}


def _generate_case(case, records, part, spec, stage):
    source_root = spec['source']['root']
    json_names = {record['json_file'] for record in records}
    if len(json_names) != 1:
        raise ValueError(f'Case uses multiple JSON files: {case}')
    json_name = json_names.pop()
    if file_stat(source_root / json_name) != records[0]['json_stat']:
        raise ValueError(f'Source JSON changed since manifest creation: {json_name}')
    document = read_json(source_root / json_name)
    if {sample['file_name'] for sample in document['samples']} != {record['file_name'] for record in records}:
        raise ValueError(f'JSON/manifest sample mismatch for {case}')
    for record in records:
        _copy(source_root / record['file_name'], stage / record['file_name'])
        copied = (stage / record['file_name']).read_bytes()
        if hashlib.sha256(copied).hexdigest() != record['png_sha256']:
            raise ValueError(f'Source PNG changed since manifest creation: {record["file_name"]}')
    if part != 'train':
        _copy(source_root / json_name, stage / json_name)
        return case

    original_record = next(record for record in records if not record['stirred'])
    original_sample = next(sample for sample in document['samples'] if sample['file_name'] == original_record['file_name'])
    original_image = decode_png(source_root / original_record['file_name'])
    generation = spec['generation']
    generated = []
    for variant in range(1, generation['variants_per_train_case'] + 1):
        variant_seed = _seed(generation['seed'], case, variant)
        rng = np.random.default_rng(variant_seed)
        accepted = None
        for attempt in range(1, generation['max_attempts'] + 1):
            angle = float(rng.uniform(-generation['max_rotation_deg'], generation['max_rotation_deg']))
            tx, ty = (float(value) for value in rng.uniform(-generation['max_translation_mm'],
                                                            generation['max_translation_mm'], size=2))
            if abs(angle) < .5 and math.hypot(tx, ty) < .25:
                continue
            image, retained, frame_clipped = warp_upper_se2(original_image, document, angle, tx, ty)
            if retained >= generation['min_retained_fraction']:
                accepted = image, retained, frame_clipped, angle, tx, ty, attempt
                break
        if accepted is None:
            raise ValueError(f'Could not generate retained mild variant {variant} for {case}')
        image, retained, frame_clipped, angle, tx, ty, attempt = accepted
        stem = Path(original_record['file_name']).stem
        stem = stem[:-2] if stem.endswith('_0') else stem
        filename = f'{stem}_aug{variant:02d}.png'
        _write_png(stage / filename, image)
        quaternion, translation = compose_target(original_sample, angle, tx, ty)
        generated.append({
            'file_name': filename,
            'stirred': True,
            'quaternion': quaternion,
            'translation': translation,
            'clipped_pixels': int(original_sample['clipped_pixels']),
            'frame_clipped_pixels': int(frame_clipped),
            'depth_used_mm': _depth_used(image, document),
            'augmentation_profile': PROFILE,
            'augmentation': {
                'variant_index': variant,
                'seed': variant_seed,
                'attempts': attempt,
                'rotation_deg': angle,
                'translation_mm': {'x': tx, 'y': ty, 'z': 0.},
                'source_file': original_record['file_name'],
                'retained_fraction': retained,
            },
        })
    document = copy.deepcopy(document)
    document['samples'].extend(generated)
    document['generation_profiles'] = {
        PROFILE: {
            'type': 'upper_se2_from_original_depth_png',
            'variants_per_train_case': generation['variants_per_train_case'],
            'max_rotation_deg': generation['max_rotation_deg'],
            'max_translation_mm_per_axis': generation['max_translation_mm'],
            'tilt_deg': 0.,
            'z_translation_mm': 0.,
            'seed': generation['seed'],
        }
    }
    write_json(stage / json_name, document)
    return case


def _completed_case_is_valid(stage, records, part, variants):
    json_names = {record['json_file'] for record in records}
    if len(json_names) != 1 or not (stage / next(iter(json_names))).is_file():
        return False
    for record in records:
        path = stage / record['file_name']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['png_sha256']:
            return False
    try:
        document = read_json(stage / next(iter(json_names)))
    except (ValueError, OSError):
        return False
    generated = [sample for sample in document.get('samples', [])
                 if sample.get('augmentation_profile') == PROFILE]
    if part == 'train' and len(generated) != variants:
        return False
    if part != 'train' and generated:
        return False
    return all((stage / sample.get('file_name', '')).is_file() for sample in document.get('samples', []))


def _record(document, sample, json_name, json_stat, patient, root, maps):
    filename = sample['file_name']
    path = root / filename
    raw = path.read_bytes()
    image = decode_png(raw)
    surfaces = decode_surfaces(image, document, maps)
    upper_mask, lower_mask = surfaces['upper_mask'], surfaces['lower_mask']
    values = np.r_[surfaces['upper_depth'][upper_mask], surfaces['lower_depth'][lower_mask]]
    expected = sample['depth_used_mm']
    tolerance = float(document['mm_per_level']) * .51 + 1e-5
    if max(abs(float(values.min()) - float(expected['from'])),
           abs(float(values.max()) - float(expected['to']))) > tolerance:
        raise ValueError(f'Depth metadata mismatch: {filename}')
    quaternion = np.array([sample['quaternion'][axis] for axis in 'wxyz'], dtype=np.float64)
    translation = np.array([sample['translation'][axis] for axis in 'xyz'], dtype=np.float64)
    if not np.isfinite(np.r_[quaternion, translation]).all() or abs(np.linalg.norm(quaternion) - 1) > .001:
        raise ValueError(f'Invalid generated target: {filename}')
    quaternion /= np.linalg.norm(quaternion)
    edge = lambda mask: bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    profile = sample.get('augmentation_profile', 'legacy_stirred' if sample['stirred'] else 'original')
    return {
        'file_name': filename,
        'json_file': json_name,
        'json_stat': json_stat,
        'case_name': document['case_name'],
        'patient_id': patient,
        'stirred': sample['stirred'],
        'augmentation_profile': profile,
        'quaternion': quaternion.tolist(),
        'translation': translation.tolist(),
        'clipped_pixels': int(sample['clipped_pixels']),
        'frame_clipped_pixels': int(sample.get('frame_clipped_pixels', 0)),
        'target_angle_deg': float(np.degrees(2 * np.arccos(np.clip(abs(quaternion[0]), 0, 1)))),
        'metadata': {key: document[key] for key in PROJECTION_KEYS},
        'depth_used_mm': expected,
        'png_sha256': hashlib.sha256(raw).hexdigest(),
        'png_stat': file_stat(path),
        'upper_pixels': int(upper_mask.sum()),
        'lower_pixels': int(lower_mask.sum()),
        'overlap_pixels': int((upper_mask & lower_mask).sum()),
        'upper_teeth': int(len(np.unique(surfaces['upper_ids'][upper_mask]))),
        'lower_teeth': int(len(np.unique(surfaces['lower_ids'][lower_mask]))),
        'edge_upper': edge(upper_mask),
        'edge_lower': edge(lower_mask),
    }


def _distribution(values):
    values = np.asarray(values, dtype=np.float64)
    return {key: float(value) for key, value in zip(
        ('min', 'mean', 'median', 'p90', 'p95', 'max'),
        (values.min(), values.mean(), np.median(values), np.quantile(values, .9),
         np.quantile(values, .95), values.max()))}


def _artifacts(stage, source_manifest, source_split, case_part, spec):
    source_patient = {record['case_name']: record['patient_id'] for record in source_manifest['records']}
    records, json_hashes, diagnostics = [], {}, []
    case_json = {}
    for source_record in source_manifest['records']:
        case_json.setdefault(source_record['case_name'], source_record['json_file'])
    for case in sorted(case_json):
        json_name = case_json[case]
        path = stage / json_name
        document = read_json(path)
        json_hashes[json_name] = hashlib.sha256(path.read_bytes()).hexdigest()
        stat = file_stat(path)
        for sample in document['samples']:
            records.append(_record(document, sample, json_name, stat, source_patient[case], stage,
                                   source_manifest['fdi_maps']))
            if sample.get('augmentation_profile') == PROFILE:
                diagnostics.append(sample['augmentation'])
    records.sort(key=lambda record: record['file_name'])
    referenced = {record['file_name'] for record in records}
    actual = {path.name for path in stage.glob('*.png')}
    if referenced != actual:
        raise ValueError(f'Orphan/missing generated PNGs: referenced={len(referenced)}, actual={len(actual)}')
    fingerprint = digest({
        'json': json_hashes,
        'png': {record['file_name']: record['png_sha256'] for record in records},
        'patients': {record['case_name']: record['patient_id'] for record in records},
    })
    manifest = {
        'format_version': 1,
        'dataset_fingerprint': fingerprint,
        'json_sha256': json_hashes,
        'fdi_maps': source_manifest['fdi_maps'],
        'projection': fixed_projection(records, source_manifest.get('projection')),
        'generation_profiles': {
            PROFILE: {
                **spec['generation'],
                'type': 'upper_se2_from_original_depth_png',
                'tilt_deg': 0.,
                'z_translation_mm': 0.,
            }
        },
        'records': records,
    }
    subsets = {}
    for part in ('train', 'val', 'test'):
        part_records = [record for record in records if case_part[record['case_name']] == part]
        subsets[part] = {
            'patients': list(source_split['subsets'][part]['patients']),
            'cases': list(source_split['subsets'][part]['cases']),
            'samples': sorted(record['file_name'] for record in part_records),
        }
    split = {
        'format_version': 1,
        'dataset_fingerprint': fingerprint,
        'generation': {
            **source_split.get('generation', {}),
            'augmented_from_dataset_fingerprint': source_manifest['dataset_fingerprint'],
            'augmentation_profile': PROFILE,
        },
        'subsets': subsets,
    }
    split['fingerprint'] = digest(split)
    validate_split(split, records, fingerprint)
    summary = {
        'dataset_fingerprint': fingerprint,
        'cases': len(case_part),
        'samples': len(records),
        'patients': len({record['patient_id'] for record in records}),
        'subsets': {part: {field: len(subsets[part][field]) for field in ('patients', 'cases', 'samples')}
                    for part in ('train', 'val', 'test')},
        'profiles': {profile: sum(record['augmentation_profile'] == profile for record in records)
                     for profile in ('original', 'legacy_stirred', PROFILE)},
        'edge_upper': sum(record['edge_upper'] for record in records),
        'depth_clipped_samples': sum(record['clipped_pixels'] > 0 for record in records),
    }
    report = {
        'profile': PROFILE,
        'generated_samples': len(diagnostics),
        'rotation_deg': _distribution([item['rotation_deg'] for item in diagnostics]),
        'translation_x_mm': _distribution([item['translation_mm']['x'] for item in diagnostics]),
        'translation_y_mm': _distribution([item['translation_mm']['y'] for item in diagnostics]),
        'translation_norm_mm': _distribution([math.hypot(item['translation_mm']['x'], item['translation_mm']['y'])
                                               for item in diagnostics]),
        'retained_fraction': _distribution([item['retained_fraction'] for item in diagnostics]),
        'attempts': _distribution([item['attempts'] for item in diagnostics]),
        'frame_clipped_pixels': _distribution([
            record['frame_clipped_pixels'] for record in records if record['augmentation_profile'] == PROFILE]),
    }
    return manifest, split, summary, report


def generate_dataset(config_path, resume=False, dry_run=False):
    spec = load_generation_config(config_path)
    preview = generation_preview(spec)
    if dry_run:
        return preview
    source_manifest, source_split, by_case, case_part = _source(spec)
    output = spec['output']
    output_root = output['root']
    stage = Path(str(output_root) + '.partial')
    summary_path = output['split_file'].with_suffix('.summary.json')
    for path in (output_root, output['split_file'], output['manifest_file'], summary_path):
        if path.exists():
            raise ValueError(f'Refusing to overwrite existing output: {path}')
    progress_path = stage / 'generation_progress.json'
    generation_id = digest({
        'source_dataset_fingerprint': source_manifest['dataset_fingerprint'],
        'source_split_fingerprint': source_split['fingerprint'],
        'generation': spec['generation'],
    })
    if stage.exists():
        if not resume:
            raise ValueError(f'Partial output exists: {stage}; pass --resume or remove it explicitly')
        if not progress_path.is_file():
            raise ValueError(f'Partial output has no resume metadata: {progress_path}')
        progress = read_json(progress_path)
        if progress.get('generation_id') != generation_id:
            raise ValueError('Partial output belongs to another source/configuration')
        completed = set(progress.get('completed_cases', []))
    else:
        stage.mkdir(parents=True)
        completed = set()
        write_json(progress_path, {'generation_id': generation_id, 'completed_cases': [],
                                   'total_cases': len(by_case)})
    completed = {
        case for case in completed
        if case in by_case and _completed_case_is_valid(
            stage, by_case[case], case_part[case], spec['generation']['variants_per_train_case'])
    }
    pending = [(case, records, case_part[case]) for case, records in by_case.items() if case not in completed]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=spec['generation']['workers']) as pool:
        futures = {pool.submit(_generate_case, case, records, part, spec, stage): case
                   for case, records, part in pending}
        for index, future in enumerate(as_completed(futures), 1):
            case = future.result()
            completed.add(case)
            write_json(progress_path, {'generation_id': generation_id,
                                       'completed_cases': sorted(completed), 'total_cases': len(by_case)})
            if index % 100 == 0 or index == len(pending):
                print(f'Generated/copied {len(completed)}/{len(by_case)} cases', flush=True)
    manifest, split, summary, report = _artifacts(stage, source_manifest, source_split, case_part, spec)
    progress_path.unlink(missing_ok=True)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage.replace(output_root)
    write_json(output['manifest_file'], manifest)
    write_json(output['split_file'], split)
    write_json(summary_path, summary)
    write_json(output_root / 'generation_report.json', report)
    return {**preview, 'dry_run': False, 'dataset_fingerprint': manifest['dataset_fingerprint'],
            'summary': summary, 'generation_report': str(output_root / 'generation_report.json')}
