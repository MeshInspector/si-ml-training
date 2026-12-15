from __future__ import annotations

from collections import Counter, defaultdict
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import resolve_path

CHANNELS = {
    'blue': 'upper jaw, the faces the rays meet from behind',
    'green': 'lower jaw, the faces the rays meet head on',
    'red': 'upper tooth fdi * 1000 + lower tooth fdi * 10, 0 where no tooth',
    'zero': 'no surface',
}
FRAME_WHAT = "the lower jaw's own frame: x across the picture, y up it (the facial direction), z down the rays (against the occlusal direction); quaternion and translation of every sample are written in it, the rotation about its origin"
FRAME_PIXEL = 'rays start at pixel centers: column i is x = (i + 0.5) * mm_per_pixel, row j counted from the BOTTOM of the picture is y = (j + 0.5) * mm_per_pixel, the stored value is z (see depth); local = canvas - origin_canvas_mm'
FRAME_DEPTH = 'depth_mm = (max_level - value) / level_stride * mm_per_level; 0 is no surface'
PROJECTION_KEYS = ('bits_per_channel', 'channels', 'depth_range_mm', 'height', 'label_frame', 'level_stride', 'max_level', 'mm_per_level', 'mm_per_pixel', 'plane_headroom_mm', 'width')
FDI_MAPS = {
    side: {'index_to_fdi': ids, 'fdi_to_index': {str(fdi): i for i, fdi in enumerate(ids)}}
    for side, ids in [('upper', [0, *range(11, 19), *range(21, 29)]), ('lower', [0, *range(31, 39), *range(41, 49)])]
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _text(value):
    return ' '.join(str(value).split())


def validate_metadata(meta, expected_size=(640, 640)):
    missing = set(PROJECTION_KEYS) - meta.keys()
    if missing:
        raise ValueError(f'Missing v1 projection fields: {sorted(missing)}; v0 is not supported')
    for key, text in CHANNELS.items():
        if _text(meta['channels'].get(key)) != text:
            raise ValueError(f'Unsupported channels.{key}: {meta["channels"].get(key)!r}')
    frame = meta['label_frame']
    for key, text in [('what', FRAME_WHAT), ('pixel_to_canvas_mm', FRAME_PIXEL), ('depth', FRAME_DEPTH)]:
        if _text(frame.get(key)) != text:
            raise ValueError(f'Unsupported label_frame.{key}')
    for key in ['width', 'height', 'bits_per_channel', 'level_stride', 'max_level']:
        if type(meta[key]) is not int or meta[key] <= 0:
            raise ValueError(f'Invalid integer metadata: {key}')
    if (meta['height'], meta['width']) != tuple(expected_size):
        raise ValueError(f'Expected size {expected_size}, got {meta["height"]}x{meta["width"]}')
    if (meta['bits_per_channel'], meta['max_level'], meta['level_stride']) != (16, 65535, 32):
        raise ValueError('Unsupported v1 quantization; expected uint16, max=65535, stride=32')
    for key in ['depth_range_mm', 'mm_per_level', 'mm_per_pixel', 'plane_headroom_mm']:
        if type(meta[key]) not in (int, float) or not math.isfinite(meta[key]) or meta[key] <= 0:
            raise ValueError(f'Invalid metric metadata: {key}')
    if not math.isclose(meta['mm_per_level']*(meta['max_level']//meta['level_stride']), meta['depth_range_mm'], rel_tol=1e-6):
        raise ValueError('Inconsistent depth range/quantization')
    for key, axes in [('origin_canvas_mm', 'xyz'), ('origin_px', 'xy')]:
        origin = frame.get(key, {})
        if any(type(origin.get(axis)) not in (int, float) or not math.isfinite(origin[axis]) for axis in axes):
            raise ValueError(f'Invalid label_frame.{key}')
    origin = frame['origin_canvas_mm']
    for axis, size in [('x', meta['width']), ('y', meta['height'])]:
        if not math.isclose(frame['origin_px'][axis], size/2, abs_tol=1e-5) or not math.isclose(origin[axis], size*meta['mm_per_pixel']/2, abs_tol=1e-5):
            raise ValueError('Unsupported origin: v1 expects centered canvas coordinates')
    if not math.isclose(origin['z'], meta['plane_headroom_mm'], abs_tol=1e-5):
        raise ValueError('Inconsistent origin depth')
    return {key: meta[key] for key in PROJECTION_KEYS}


def decode_png(source):
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    if len(raw) < 33 or raw[:8] != b'\x89PNG\r\n\x1a\n' or raw[12:16] != b'IHDR':
        raise ValueError('Input is not a valid PNG')
    width, height, bits, color, _, _, _ = struct.unpack('>IIBBBBB', raw[16:29])
    if bits != 16 or color != 2:
        raise ValueError('Expected 16-bit RGB PNG (not uint8, palette or RGBA)')
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint16 or im.shape != (height, width, 3):
        raise ValueError('Cannot decode a 16-bit, three-channel PNG')
    return im


def projection_contract(meta):
    """Canonical, target-free fixed projection saved alongside model weights."""
    p = validate_metadata(meta)
    return {**p, 'channels': CHANNELS.copy(), 'label_frame': {
        'what': FRAME_WHAT, 'pixel_to_canvas_mm': FRAME_PIXEL, 'depth': FRAME_DEPTH,
        'origin_canvas_mm': dict(p['label_frame']['origin_canvas_mm']),
        'origin_px': dict(p['label_frame']['origin_px']),
    }}


def validate_projection(meta, expected, context='input'):
    actual = projection_contract(meta)
    expected = projection_contract(expected)

    def compare(a, b, path):
        if isinstance(b, dict):
            for key in b:
                compare(a[key], b[key], f'{path}.{key}')
        elif isinstance(b, (int, float)):
            # Accommodate float32/JSON rounding, not a different physical export.
            if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f'Incompatible projection for {context}: {path}={a}, expected {b}; variable projection scales are not supported')
        elif a != b:
            raise ValueError(f'Incompatible projection for {context}: {path}')

    compare(actual, expected, 'projection')
    return actual


def fixed_projection(records, expected=None):
    if not records:
        raise ValueError('Cannot establish projection from an empty dataset')
    reference = projection_contract(expected if expected is not None else records[0]['metadata'])
    for record in records:
        validate_projection(record['metadata'], reference, record['file_name'])
    return reference


def validate_fdi_maps(maps):
    if set(maps) != {'upper', 'lower'}:
        raise ValueError('Expected upper/lower FDI mappings')
    for side in maps:
        ids = maps[side].get('index_to_fdi')
        if not isinstance(ids, list) or len(ids) != 17 or ids[0] != 0 or set(ids) != set(FDI_MAPS[side]['index_to_fdi']):
            raise ValueError(f'Invalid {side} permanent-tooth mapping')
        if maps[side].get('fdi_to_index') != {str(fdi): i for i, fdi in enumerate(ids)}:
            raise ValueError(f'Inconsistent {side} reverse FDI mapping')


def decode_surfaces(im, meta, maps=FDI_MAPS):
    if im.shape != (meta['height'], meta['width'], 3):
        raise ValueError('PNG dimensions disagree with JSON')
    upper, lower, red = (im[..., i] for i in range(3))
    mu, ml = upper > 0, lower > 0
    U, L = red//1000, red%1000//10
    if np.any(red%10):
        raise ValueError('Packed FDI is not divisible by 10')
    indices = []
    for side, labels, mask, depth in [('upper', U, mu, upper), ('lower', L, ml, lower)]:
        lookup = np.full(100, -1, dtype=np.int64)
        for fdi, index in maps[side]['fdi_to_index'].items():
            lookup[int(fdi)] = index
        invalid = np.unique(labels[lookup[labels] < 0])
        if invalid.size:
            raise ValueError(f'Unsupported {side} FDI {invalid.tolist()}; only permanent teeth supported, deciduous teeth are intentionally rejected')
        if np.any((labels > 0) != mask):
            raise ValueError(f'{side} FDI/depth mask mismatch')
        if not mask.any():
            raise ValueError(f'Empty {side} surface')
        if np.any(depth[mask] % meta['level_stride'] != meta['max_level'] % meta['level_stride']):
            raise ValueError(f'Invalid quantization in {side} depth')
        indices.append(lookup[labels])
    factor = meta['mm_per_level']/meta['level_stride']
    du = (meta['max_level']-upper.astype(np.float32))*factor
    dl = (meta['max_level']-lower.astype(np.float32))*factor
    return {'upper_depth': du, 'lower_depth': dl, 'upper_mask': mu, 'lower_mask': ml, 'upper_ids': indices[0], 'lower_ids': indices[1]}


def continuous_channel_names(f):
    names = ['upper_depth', 'lower_depth']
    if f.masks:
        names += ['upper_mask', 'lower_mask']
    if f.gap:
        names += ['gap', 'gap_mask']
    if f.xy_coordinates:
        names += ['x', 'y']
    return names


def channel_names(f):
    names = continuous_channel_names(f)
    if f.fdi_embedding:
        names += [f'{side}_fdi_{i}' for side in ['upper', 'lower'] for i in range(f.fdi_embedding_dim)]
    return names


def preprocess(im, meta, features, maps=FDI_MAPS):
    s = decode_surfaces(im, meta, maps)
    mu, ml = s['upper_mask'], s['lower_mask']
    du, dl = s['upper_depth'], s['lower_depth']
    origin = meta['label_frame']['origin_canvas_mm']
    channels = [np.where(mu, (du-origin['z'])/features.depth_scale_mm, 0), np.where(ml, (dl-origin['z'])/features.depth_scale_mm, 0)]
    if features.masks:
        channels += [mu, ml]
    if features.gap:
        overlap = mu & ml
        channels += [np.where(overlap, (dl-du)/features.gap_scale_mm, 0), overlap]
    if features.xy_coordinates:
        xx = (np.arange(meta['width'], dtype=np.float32)+.5)*meta['mm_per_pixel']-origin['x']
        yy = (meta['height']-np.arange(meta['height'], dtype=np.float32)-.5)*meta['mm_per_pixel']-origin['y']
        X, Y = np.meshgrid(xx, yy)
        channels += [X/features.xy_scale_mm, Y/features.xy_scale_mm]
    return {
        'image': torch.from_numpy(np.stack(channels).astype(np.float32)),
        'upper_ids': torch.from_numpy(s['upper_ids'].copy()),
        'lower_ids': torch.from_numpy(s['lower_ids'].copy()),
    }, s


def select_upper_points(upper_mask, count, seed):
    """Deterministic upper-surface pixel choice shared by the CPU and batched (GPU) preprocessing paths."""
    yy, xx = np.nonzero(upper_mask)
    if not len(xx):
        raise ValueError('No upper points')
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(xx), size=min(count, len(xx)), replace=False)
    return yy[keep], xx[keep]


def sample_points(surfaces, meta, count, seed):
    yy, xx = select_upper_points(surfaces['upper_mask'], count, seed)
    origin = meta['label_frame']['origin_canvas_mm']
    p = np.stack([(xx+.5)*meta['mm_per_pixel']-origin['x'], (meta['height']-yy-.5)*meta['mm_per_pixel']-origin['y'], surfaces['upper_depth'][yy, xx]-origin['z']], -1).astype(np.float32)
    return torch.from_numpy(p)


def split_records(records, cfg, dataset_fingerprint):
    groups = sorted({r['patient_id'] for r in records})
    shuffled = np.random.default_rng(cfg.seed).permutation(groups).tolist()
    parts = ['train', 'val', 'test']
    proportions = np.array([getattr(cfg, p) for p in parts])
    exact = proportions*len(groups)
    counts = np.floor(exact).astype(int)
    priorities = sorted([i for i in range(3) if proportions[i] > 0], key=lambda i: (-(exact[i]-counts[i]), i))
    for i in priorities[:len(groups)-int(counts.sum())]:
        counts[i] += 1
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError('Not enough patient groups for nonempty train/validation')
    subsets = {}
    offset = 0
    for part, n in zip(parts, counts):
        selected = sorted(shuffled[offset:offset+int(n)])
        offset += int(n)
        selected_set = set(selected)
        subset = [r for r in records if r['patient_id'] in selected_set]
        subsets[part] = {'patients': selected, 'cases': sorted({r['case_name'] for r in subset}), 'samples': sorted(r['file_name'] for r in subset)}
    result = {'format_version': 1, 'dataset_fingerprint': dataset_fingerprint, 'generation': {'seed': cfg.seed, 'ratios': proportions.tolist(), 'group_by': cfg.group_by}, 'subsets': subsets}
    result['fingerprint'] = digest(result)
    return result


def validate_split(split, records, fingerprint):
    if split.get('dataset_fingerprint') != fingerprint:
        raise ValueError('Split dataset fingerprint mismatch; prepare a new split explicitly')
    body = {k: v for k, v in split.items() if k != 'fingerprint'}
    if split.get('fingerprint') != digest(body):
        raise ValueError('Invalid split fingerprint')
    subsets = split.get('subsets', {})
    if set(subsets) != {'train', 'val', 'test'}:
        raise ValueError('Split must explicitly include train, val and test')
    byfile = {r['file_name']: r for r in records}
    seen_samples, seen_patients = set(), set()
    for name in ['train', 'val', 'test']:
        subset = subsets[name]
        names = subset['samples']
        if len(names) != len(set(names)) or not set(names) <= byfile.keys() or seen_samples & set(names):
            raise ValueError('Unknown, duplicate or overlapping split samples')
        patients = {byfile[n]['patient_id'] for n in names}
        cases = {byfile[n]['case_name'] for n in names}
        if sorted(patients) != sorted(subset['patients']) or sorted(cases) != sorted(subset['cases']):
            raise ValueError('Split group/case lists disagree with sample lists')
        if seen_patients & patients:
            raise ValueError('Patient leakage between splits')
        if name in ('train', 'val') and not names:
            raise ValueError(f'Empty {name} split')
        seen_samples.update(names)
        seen_patients.update(patients)
    if seen_samples != byfile.keys():
        raise ValueError('Split does not cover the complete dataset')


def _record(d, s, json_name, json_stat, patient):
    filename = s['file_name']
    if Path(filename).name != filename or '/' in filename or '\\' in filename or not filename.endswith('.png'):
        raise ValueError(f'Unsafe/non-PNG file_name {filename}')
    q = np.array([s['quaternion'][k] for k in 'wxyz'], dtype=np.float64)
    t = np.array([s['translation'][k] for k in 'xyz'], dtype=np.float64)
    if not np.isfinite(np.r_[q, t]).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError(f'Invalid transform in {filename}')
    if abs(np.linalg.norm(q)-1) > .001:
        raise ValueError(f'Non-unit target quaternion in {filename}')
    if type(s['stirred']) is not bool or type(s['clipped_pixels']) is not int or s['clipped_pixels'] < 0:
        raise ValueError(f'Invalid sample flags in {filename}')
    q /= np.linalg.norm(q)
    return {'file_name': filename, 'json_file': json_name, 'json_stat': json_stat, 'case_name': d['case_name'], 'patient_id': patient, 'stirred': s['stirred'], 'quaternion': q.tolist(), 'translation': t.tolist(), 'clipped_pixels': s['clipped_pixels'], 'target_angle_deg': float(np.degrees(2*np.arccos(np.clip(abs(q[0]), 0, 1)))), 'metadata': {k: d[k] for k in PROJECTION_KEYS}, 'depth_used_mm': s['depth_used_mm']}


def file_stat(path):
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


def manifest_path(split_path):
    return Path(split_path).with_suffix('.manifest.json')


def prepare(cfg, external_split=None, originals_from=None):
    if originals_from is not None:
        if external_split is not None:
            raise ValueError('--originals-from and --external-split are mutually exclusive')
        return prepare_original_subset(cfg, originals_from)
    root = resolve_path(cfg.data.root)
    split_path = resolve_path(cfg.data.split_file)
    json_files = sorted(root.glob('*.json'))
    if not json_files:
        raise ValueError(f'No dataset JSON files in {root}')
    mapping = read_json(resolve_path(cfg.data.patient_mapping_file)) if cfg.data.patient_mapping_file else None
    records, json_hashes = [], {}
    cases = set()
    for path in json_files:
        d = read_json(path)
        validate_metadata(d, cfg.data.input_size)
        case = d['case_name']
        if not isinstance(case, str) or not case or case in cases:
            raise ValueError('Duplicate/invalid case_name')
        cases.add(case)
        if mapping is not None:
            if case not in mapping or not isinstance(mapping[case], str) or not mapping[case]:
                raise ValueError(f'Missing/invalid patient mapping for {case}')
            patient = mapping[case]
        else:
            if not re.fullmatch(r'.+_\d+', case):
                raise ValueError(f'Cannot derive patient prefix: {case}')
            patient = case.rsplit('_', 1)[0]
        samples = d['samples']
        if len(samples) != 2 or sorted(s['stirred'] for s in samples) != [False, True]:
            raise ValueError(f'Expected one original and one stirred sample for {case}')
        json_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        records.extend(_record(d, s, path.name, file_stat(path), patient) for s in samples)
    if mapping is not None and set(mapping) != cases:
        raise ValueError('Patient mapping must cover exactly the dataset cases')
    projection = fixed_projection(records)
    names = [r['file_name'] for r in records]
    if len(names) != len(set(names)) or set(names) != {p.name for p in root.glob('*.png')}:
        raise ValueError('Missing/orphan PNGs or duplicate sample references')

    def check(r):
        p = root/r['file_name']
        raw = p.read_bytes()
        im = decode_png(raw)
        s = decode_surfaces(im, r['metadata'])
        mu, ml = s['upper_mask'], s['lower_mask']
        v = np.r_[s['upper_depth'][mu], s['lower_depth'][ml]]
        expected = r['depth_used_mm']
        if any(type(expected.get(k)) not in (float, int) or not math.isfinite(expected[k]) for k in ['from', 'to']):
            raise ValueError('Invalid depth_used_mm')
        if max(abs(float(v.min())-expected['from']), abs(float(v.max())-expected['to'])) > r['metadata']['mm_per_level']*.51 + 1e-5:
            raise ValueError(f'Depth metadata mismatch: {p.name}')
        edge = lambda m: bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        r.update(png_sha256=hashlib.sha256(raw).hexdigest(), png_stat=file_stat(p), upper_pixels=int(mu.sum()), lower_pixels=int(ml.sum()), overlap_pixels=int((mu & ml).sum()), upper_teeth=int(len(np.unique(s['upper_ids'][mu]))), lower_teeth=int(len(np.unique(s['lower_ids'][ml]))), edge_upper=edge(mu), edge_lower=edge(ml))
        return r
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = []
        for i, r in enumerate(pool.map(check, records)):
            checked.append(r)
            if (i+1) % 1000 == 0:
                print(f'Validated {i+1}/{len(records)} PNGs', flush=True)
    checked.sort(key=lambda r: r['file_name'])
    fingerprint = digest({'json': json_hashes, 'png': {r['file_name']: r['png_sha256'] for r in checked}, 'patients': {r['case_name']: r['patient_id'] for r in checked}})
    manifest = {'format_version': 1, 'dataset_fingerprint': fingerprint, 'json_sha256': json_hashes, 'fdi_maps': FDI_MAPS, 'projection': projection, 'records': checked}
    proposed = read_json(external_split) if external_split else split_records(checked, cfg.split, fingerprint)
    validate_split(proposed, checked, fingerprint)
    if split_path.exists() and read_json(split_path) != proposed:
        raise ValueError(f'Refusing to overwrite existing split: {split_path}. Choose another split_file or explicitly import the existing split.')
    mp = manifest_path(split_path)
    if mp.exists() and read_json(mp)['dataset_fingerprint'] != fingerprint:
        raise ValueError('Existing manifest belongs to another dataset; choose a new split_file')
    write_json(mp, manifest)
    if not split_path.exists():
        write_json(split_path, proposed)
    summary = {'dataset_fingerprint': fingerprint, 'cases': len(cases), 'samples': len(checked), 'patients': len({r['patient_id'] for r in checked}), 'subsets': {k: {field: len(v[field]) for field in ['patients', 'cases', 'samples']} for k, v in proposed['subsets'].items()}, 'edge_upper': sum(r['edge_upper'] for r in checked), 'depth_clipped_samples': sum(r['clipped_pixels'] > 0 for r in checked)}
    write_json(split_path.with_suffix('.summary.json'), summary)
    return summary


def load_prepared(cfg, verify_files=True):
    sp = resolve_path(cfg.data.split_file)
    if not sp.exists() or not manifest_path(sp).exists():
        raise ValueError('Run prepare first: split/manifest missing')
    split, manifest = read_json(sp), read_json(manifest_path(sp))
    validate_split(split, manifest['records'], manifest['dataset_fingerprint'])
    validate_fdi_maps(manifest['fdi_maps'])
    # Old manifests already contain per-record metadata; no split rewrite needed.
    manifest['projection'] = fixed_projection(manifest['records'], manifest.get('projection'))
    if verify_files:
        root = resolve_path(cfg.data.root)
        seen = set()
        for r in manifest['records']:
            if file_stat(root/r['file_name']) != r['png_stat']:
                raise ValueError(f'Dataset file changed: {r["file_name"]}. Run prepare again.')
            if r['json_file'] not in seen:
                if file_stat(root/r['json_file']) != r['json_stat']:
                    raise ValueError(f'Dataset JSON changed: {r["json_file"]}. Run prepare again.')
                seen.add(r['json_file'])
    return manifest, split


def prepare_original_subset(cfg, source_split):
    """Derive an originals-only manifest and split, preserving source patient assignment.

    The source must already be prepared. Its normal file-stat/projection checks apply;
    PNG/JSON files and the source artifacts are never modified or copied.
    """
    destination = resolve_path(cfg.data.split_file).resolve()
    source = Path(source_split).expanduser().resolve()
    if destination == source:
        raise ValueError('Originals-only split must use a new split_file, not the source')
    source_cfg = copy.deepcopy(cfg)
    source_cfg.data.split_file = str(source)
    manifest, split = load_prepared(source_cfg)
    records = [r for r in manifest['records'] if r['stirred'] is False]
    original_cases = [r['case_name'] for r in records]
    if len(original_cases) != len(set(original_cases)) or set(original_cases) != {r['case_name'] for r in manifest['records']}:
        raise ValueError('Expected exactly one original sample for every source case')
    if any(not r['file_name'].endswith('_0.png') for r in records):
        raise ValueError('Original sample flag disagrees with _0.png filename')
    if len(records) == len(manifest['records']):
        raise ValueError('Source split is already originals-only')
    fingerprint = digest({'json': manifest['json_sha256'],
                          'png': {r['file_name']: r['png_sha256'] for r in records},
                          'patients': {r['case_name']: r['patient_id'] for r in records}})
    selected = {r['file_name'] for r in records}
    provenance = {'sample_filter': 'original_0', 'source_dataset_fingerprint': manifest['dataset_fingerprint'],
                  'source_split_fingerprint': split['fingerprint']}
    derived_manifest = {**manifest, 'dataset_fingerprint': fingerprint, 'records': records, 'derivation': provenance}
    derived_split = {k: copy.deepcopy(v) for k, v in split.items() if k != 'fingerprint'}
    derived_split['dataset_fingerprint'] = fingerprint
    derived_split['derivation'] = provenance
    for subset in derived_split['subsets'].values():
        subset['samples'] = [name for name in subset['samples'] if name in selected]
    derived_split['fingerprint'] = digest(derived_split)
    validate_split(derived_split, records, fingerprint)
    summary = {'dataset_fingerprint': fingerprint, 'derivation': provenance,
               'cases': len(original_cases), 'samples': len(records), 'patients': len({r['patient_id'] for r in records}),
               'subsets': {k: {field: len(v[field]) for field in ['patients', 'cases', 'samples']} for k, v in derived_split['subsets'].items()},
               'edge_upper': sum(r['edge_upper'] for r in records),
               'depth_clipped_samples': sum(r['clipped_pixels'] > 0 for r in records)}
    artifacts = [(destination, derived_split), (manifest_path(destination), derived_manifest),
                 (destination.with_suffix('.summary.json'), summary)]
    # Check every destination before any write; repeated identical preparation is a no-op.
    for path, value in artifacts:
        if path.exists() and read_json(path) != value:
            raise ValueError(f'Refusing to overwrite existing originals-only artifact: {path}')
    for path, value in artifacts:
        if not path.exists():
            write_json(path, value)
    return summary


class ArticulationDataset(Dataset):
    def __init__(self, records, root, features, points, training=False, seed=42, maps=FDI_MAPS, raw=False, projection=None):
        self.records, self.root, self.features = records, Path(root), features
        self.points, self.training, self.seed, self.maps = points, training, seed, maps
        self.epoch = 0
        # raw=True: workers only decode the PNG and choose point pixels; preprocess_batch() builds the
        # same features on the training device. Per-sample validation is skipped because prepare()
        # already validated every manifest file (predict keeps the validating CPU path).
        self.raw = raw
        self.projection = projection if projection is not None else (records[0]['metadata'] if records else None)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        im = decode_png(self.root/r['file_name'])
        identifier = r['file_name']
        if self.training:
            identifier += f'|train|{self.seed}|{self.epoch}'
        seed = int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:8], 'little')
        targets = dict(quaternion=torch.tensor(r['quaternion'], dtype=torch.float32), translation=torch.tensor(r['translation'], dtype=torch.float32), record_index=index)
        if self.raw:
            if im.shape != (r['metadata']['height'], r['metadata']['width'], 3):
                raise ValueError('PNG dimensions disagree with JSON')
            yy, xx = select_upper_points(im[..., 0] > 0, self.points, seed)
            # uint16 reinterpreted as int16: 2.4 MB per sample crosses the worker boundary instead of ~13 MB of features.
            return {'raw': torch.from_numpy(im.view(np.int16)), 'point_index': torch.from_numpy((yy*im.shape[1]+xx).astype(np.int64)), **targets}
        features, s = preprocess(im, r['metadata'], self.features, self.maps)
        features.update(points=sample_points(s, r['metadata'], self.points, seed), **targets)
        return features


def collate(items):
    maximum = max(len(x['points']) for x in items)
    points = torch.zeros(len(items), maximum, 3)
    mask = torch.zeros(len(items), maximum, dtype=torch.bool)
    for i, item in enumerate(items):
        count = len(item['points'])
        points[i, :count] = item['points']
        mask[i, :count] = True
    result = {k: torch.stack([item[k] for item in items]) for k in ['image', 'upper_ids', 'lower_ids', 'quaternion', 'translation']}
    result.update(points=points, point_mask=mask, record_index=[x['record_index'] for x in items])
    return result


def collate_raw(items):
    maximum = max(len(x['point_index']) for x in items)
    index = torch.zeros(len(items), maximum, dtype=torch.int64)
    mask = torch.zeros(len(items), maximum, dtype=torch.bool)
    for i, item in enumerate(items):
        count = len(item['point_index'])
        index[i, :count] = item['point_index']
        mask[i, :count] = True
    result = {k: torch.stack([item[k] for item in items]) for k in ['raw', 'quaternion', 'translation']}
    result.update(point_index=index, point_mask=mask, record_index=[x['record_index'] for x in items])
    return result


def preprocess_batch(batch, features, meta, maps=FDI_MAPS):
    """Batched twin of preprocess()+sample_points() for collate_raw() output already moved to the compute device.

    Produces the same batch keys and values as collate() (float32 rounding aside), so the model and losses
    cannot tell the two paths apart. Depth/normalization follow the same formulas and operation order as the CPU path.
    """
    raw, index, point_mask = batch['raw'], batch['point_index'], batch['point_mask']
    device = raw.device
    x = raw.to(torch.int32) & 0xFFFF  # undo the int16 reinterpretation of uint16
    upper, lower, red = x[..., 0], x[..., 1], x[..., 2]
    mu, ml = upper > 0, lower > 0
    B, H, W = mu.shape
    factor = meta['mm_per_level']/meta['level_stride']
    du = (meta['max_level']-upper.to(torch.float32))*factor
    dl = (meta['max_level']-lower.to(torch.float32))*factor
    origin = meta['label_frame']['origin_canvas_mm']
    zero = torch.zeros((), dtype=torch.float32, device=device)
    channels = [torch.where(mu, (du-origin['z'])/features.depth_scale_mm, zero), torch.where(ml, (dl-origin['z'])/features.depth_scale_mm, zero)]
    if features.masks:
        channels += [mu.to(torch.float32), ml.to(torch.float32)]
    if features.gap:
        overlap = mu & ml
        channels += [torch.where(overlap, (dl-du)/features.gap_scale_mm, zero), overlap.to(torch.float32)]
    if features.xy_coordinates:
        xx = (torch.arange(W, dtype=torch.float32, device=device)+.5)*meta['mm_per_pixel']-origin['x']
        yy = (H-torch.arange(H, dtype=torch.float32, device=device)-.5)*meta['mm_per_pixel']-origin['y']
        channels += [(xx/features.xy_scale_mm).expand(B, H, W), (yy/features.xy_scale_mm)[:, None].expand(B, H, W)]
    image = torch.stack(channels, 1)
    ids = {}
    for side, labels in [('upper', torch.div(red, 1000, rounding_mode='floor')), ('lower', torch.div(red % 1000, 10, rounding_mode='floor'))]:
        table = [-1]*100
        for fdi, i in maps[side]['fdi_to_index'].items():
            table[int(fdi)] = i
        ids[side] = torch.tensor(table, dtype=torch.int64, device=device)[labels.to(torch.int64)]
    # Point coordinates: the CPU path computes x/y in float64 from integer pixels and z in float32, then casts to float32.
    yy, xx = torch.div(index, W, rounding_mode='floor'), index % W
    z = torch.gather(du.reshape(B, -1), 1, index)-origin['z']
    px = (xx.to(torch.float64)+.5)*meta['mm_per_pixel']-origin['x']
    py = (H-yy.to(torch.float64)-.5)*meta['mm_per_pixel']-origin['y']
    points = torch.stack([px, py, z.to(torch.float64)], -1).to(torch.float32)
    points = torch.where(point_mask[..., None], points, zero)
    return {'image': image, 'upper_ids': ids['upper'], 'lower_ids': ids['lower'], 'points': points, 'point_mask': point_mask, 'quaternion': batch['quaternion'], 'translation': batch['translation'], 'record_index': batch['record_index']}
