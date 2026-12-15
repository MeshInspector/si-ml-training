from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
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
PRIMARY_COUNTERPART_FDI = {
    11: 41, 12: 42, 13: 43, 14: 44, 15: 45, 16: 46, 17: 47, 18: 48,
    21: 31, 22: 32, 23: 33, 24: 34, 25: 35, 26: 36, 27: 37, 28: 38,
    31: 21, 32: 22, 33: 23, 34: 24, 35: 25, 36: 26, 37: 27, 38: 28,
    41: 11, 42: 12, 43: 13, 44: 14, 45: 15, 46: 16, 47: 17, 48: 18,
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


def build_fdi_relations(maps):
    """Translate explicit FDI-domain relations into the checkpoint's internal indices."""
    validate_fdi_maps(maps)
    relations = {}
    for source, target, name in (
        ('upper', 'lower', 'upper_to_lower'),
        ('lower', 'upper', 'lower_to_upper'),
    ):
        indices = [0]
        for fdi in maps[source]['index_to_fdi'][1:]:
            counterpart = PRIMARY_COUNTERPART_FDI[int(fdi)]
            indices.append(int(maps[target]['fdi_to_index'][str(counterpart)]))
        relations[name] = indices
    return {'primary_counterpart_index': relations}


def validate_fdi_relations(maps, relations):
    if relations != build_fdi_relations(maps):
        raise ValueError('FDI primary-counterpart relations disagree with the saved mapping')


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


def continuous_channel_names(f, model=None):
    names = ['upper_depth', 'lower_depth']
    if f.masks:
        names += ['upper_mask', 'lower_mask']
    if f.gap:
        names += ['gap', 'gap_mask']
    if model is not None and model.position_encoding.xy_enabled and model.architecture == 'single_encoder':
        names += ['x', 'y']
    return names


def channel_names(f, model=None):
    names = continuous_channel_names(f, model)
    if f.fdi_embedding:
        names += [f'{side}_fdi_{i}' for side in ['upper', 'lower'] for i in range(f.fdi_embedding_dim)]
    return names


def preprocess(im, meta, features, maps=FDI_MAPS, model=None):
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
    xy_enabled = model is not None and model.position_encoding.xy_enabled
    if xy_enabled:
        xx = (np.arange(meta['width'], dtype=np.float32)+.5)*meta['mm_per_pixel']-origin['x']
        yy = (meta['height']-np.arange(meta['height'], dtype=np.float32)-.5)*meta['mm_per_pixel']-origin['y']
        X, Y = np.meshgrid(xx, yy)
        xy = np.stack([X/model.position_encoding.xy_scale_mm, Y/model.position_encoding.xy_scale_mm]).astype(np.float32)
        if model.architecture == 'single_encoder':
            channels += [xy[0], xy[1]]
    else:
        xy = np.empty((0, meta['height'], meta['width']), dtype=np.float32)
    return {
        'image': torch.from_numpy(np.stack(channels).astype(np.float32)),
        'upper_ids': torch.from_numpy(s['upper_ids'].copy()),
        'lower_ids': torch.from_numpy(s['lower_ids'].copy()),
        'upper_mask': torch.from_numpy(mu[None].copy()),
        'lower_mask': torch.from_numpy(ml[None].copy()),
        'upper_depth_local': torch.from_numpy(np.where(mu, du-origin['z'], 0)[None].astype(np.float32)),
        'lower_depth_local': torch.from_numpy(np.where(ml, dl-origin['z'], 0)[None].astype(np.float32)),
        'xy': torch.from_numpy(xy),
        'projection': torch.tensor([meta['mm_per_pixel'], origin['x'], origin['y']], dtype=torch.float32),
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
    """Return the conventional companion-manifest path for external artifacts."""
    return Path(split_path).with_suffix('.manifest.json')


def prepare(cfg):
    """Read-only validation of the external v1 artifacts and source files."""
    manifest, split = load_prepared(cfg, verify_files=True)
    root = resolve_path(cfg.data.root)
    def validate_record(record):
        path = root / record['file_name']
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['png_sha256']:
            raise ValueError(f'PNG content differs from manifest: {record["file_name"]}')
        image = decode_png(raw)
        surfaces = decode_surfaces(image, record['metadata'], manifest['fdi_maps'])
        if not surfaces['upper_mask'].any() or not surfaces['lower_mask'].any():
            raise ValueError(f'Empty jaw surface: {record["file_name"]}')
        return record['file_name']
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for i, _ in enumerate(pool.map(validate_record, manifest['records']), 1):
            if i % 1000 == 0: print(f'Validated {i}/{len(manifest["records"])} PNGs', flush=True)
    return {'mode': 'read_only_validation', 'dataset_fingerprint': manifest['dataset_fingerprint'],
            'samples': len(manifest['records']),
            'subsets': {k: len(v['samples']) for k, v in split['subsets'].items()}}


def load_prepared(cfg, verify_files=True):
    root = resolve_path(cfg.data.root)
    if verify_files and not root.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {root}. Set data.root to the prepared dataset.')
    sp = resolve_path(cfg.data.split_file)
    mp = resolve_path(cfg.data.manifest_file)
    if not sp.exists() or not mp.exists():
        raise ValueError('External split/manifest missing')
    split, manifest = read_json(sp), read_json(mp)
    validate_split(split, manifest['records'], manifest['dataset_fingerprint'])
    validate_fdi_maps(manifest['fdi_maps'])
    # Old manifests already contain per-record metadata; no split rewrite needed.
    manifest['projection'] = fixed_projection(manifest['records'], manifest.get('projection'))
    if verify_files:
        seen = set()
        for r in manifest['records']:
            png = root/r['file_name']
            if not png.is_file() or png.stat().st_size != r['png_stat'][0]:
                raise ValueError(f'Dataset file changed: {r["file_name"]}. Run prepare again.')
            if r['json_file'] not in seen:
                json_path = root/r['json_file']
                expected_hash = manifest.get('json_sha256', {}).get(r['json_file'])
                if not json_path.is_file() or (expected_hash and hashlib.sha256(json_path.read_bytes()).hexdigest() != expected_hash):
                    raise ValueError(f'Dataset JSON changed: {r["json_file"]}. Run prepare again.')
                seen.add(r['json_file'])
    return manifest, split


class ArticulationDataset(Dataset):
    def __init__(self, records, root, features, points, training=False, seed=42, maps=FDI_MAPS, raw=False, projection=None, model=None, augmentation=None):
        self.records, self.root, self.features = records, Path(root), features
        self.points, self.training, self.seed, self.maps = points, training, seed, maps
        self.epoch = 0
        # raw=True: workers only decode the PNG and choose point pixels; preprocess_batch() builds the
        # same features on the training device. Per-sample validation is skipped because prepare()
        # already validated every manifest file (predict keeps the validating CPU path).
        self.raw = raw
        self.projection = projection if projection is not None else (records[0]['metadata'] if records else None)
        self.model = model
        self.augmentation = augmentation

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
        features, s = preprocess(im, r['metadata'], self.features, self.maps, self.model)
        yy, xx = select_upper_points(s['upper_mask'], self.points, seed)
        features.update(points=sample_points(s, r['metadata'], self.points, seed),
                        point_tooth=torch.from_numpy(s['upper_ids'][yy,xx].copy()), **targets)
        return features


def collate(items):
    maximum = max(len(x['points']) for x in items)
    points = torch.zeros(len(items), maximum, 3)
    mask = torch.zeros(len(items), maximum, dtype=torch.bool)
    for i, item in enumerate(items):
        count = len(item['points'])
        points[i, :count] = item['points']
        mask[i, :count] = True
    point_tooth = torch.zeros(len(items), maximum, dtype=torch.int64)
    for i,item in enumerate(items): point_tooth[i,:len(item['point_tooth'])] = item['point_tooth']
    keys = ['image', 'upper_ids', 'lower_ids', 'upper_mask', 'lower_mask', 'upper_depth_local',
            'lower_depth_local', 'xy', 'projection', 'quaternion', 'translation']
    result = {k: torch.stack([item[k] for item in items]) for k in keys}
    result.update(points=points, point_mask=mask, point_tooth=point_tooth, record_index=[x['record_index'] for x in items])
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


def preprocess_batch(batch, features, meta, maps=FDI_MAPS, model=None):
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
    xy_enabled = model is not None and model.position_encoding.xy_enabled
    if xy_enabled:
        xx = (torch.arange(W, dtype=torch.float32, device=device)+.5)*meta['mm_per_pixel']-origin['x']
        yy = (H-torch.arange(H, dtype=torch.float32, device=device)-.5)*meta['mm_per_pixel']-origin['y']
        xy = torch.stack([(xx/model.position_encoding.xy_scale_mm).expand(B,H,W),
                          (yy/model.position_encoding.xy_scale_mm)[:,None].expand(B,H,W)], 1)
        if model.architecture == 'single_encoder': channels += [xy[:,0], xy[:,1]]
    else:
        xy = torch.empty((B,0,H,W), dtype=torch.float32, device=device)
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
    upper_local = torch.where(mu, du-origin['z'], zero)[:,None]
    lower_local = torch.where(ml, dl-origin['z'], zero)[:,None]
    projection = torch.tensor([meta['mm_per_pixel'], origin['x'], origin['y']], dtype=torch.float32, device=device).expand(B,3)
    point_tooth = torch.gather(ids['upper'].reshape(B,-1),1,index)
    point_tooth = torch.where(point_mask,point_tooth,torch.zeros_like(point_tooth))
    return {'image': image, 'upper_ids': ids['upper'], 'lower_ids': ids['lower'],
            'upper_mask': mu[:,None], 'lower_mask': ml[:,None],
            'upper_depth_local': upper_local, 'lower_depth_local': lower_local,
            'xy': xy, 'projection': projection,
            'points': points, 'point_mask': point_mask, 'point_tooth': point_tooth, 'quaternion': batch['quaternion'],
            'translation': batch['translation'], 'record_index': batch['record_index']}


def rebuild_features(batch, features, model):
    """Build model input from canonical metric depth/mask tensors."""
    mu, ml = batch['upper_mask'].bool(), batch['lower_mask'].bool()
    zero = torch.zeros((), device=mu.device, dtype=torch.float32)
    channels = [torch.where(mu, batch['upper_depth_local']/features.depth_scale_mm, zero),
                torch.where(ml, batch['lower_depth_local']/features.depth_scale_mm, zero),
                mu.float(), ml.float()]
    if features.gap:
        overlap = mu & ml
        channels += [torch.where(overlap, (batch['lower_depth_local']-batch['upper_depth_local'])/features.gap_scale_mm, zero), overlap.float()]
    if model.position_encoding.xy_enabled and model.architecture == 'single_encoder':
        channels += [batch['xy'][:,0:1], batch['xy'][:,1:2]]
    batch['image'] = torch.cat(channels, 1)
    return batch


def _xy_grid(batch, scale):
    b, _, h, w = batch['upper_mask'].shape
    device = batch['upper_mask'].device
    mm, ox, oy = (batch['projection'][:, i] for i in range(3))
    cols = torch.arange(w, device=device, dtype=torch.float32) + .5
    rows = torch.arange(h, device=device, dtype=torch.float32) + .5
    x = cols[None, None, :]*mm[:,None,None]-ox[:,None,None]
    y = (h-rows[None,:,None])*mm[:,None,None]-oy[:,None,None]
    return torch.stack((x.expand(b,h,w)/scale, y.expand(b,h,w)/scale), 1)


def augment_upper_inplane(batch, features, model, augmentation, seed, epoch, point_count):
    """Apply a deterministic upper-only SE(2) warp and compose targets with A^-1."""
    cfg = augmentation.upper_inplane
    if not cfg.enabled:
        return batch
    from .geometry import quaternion_to_matrix, matrix_to_quaternion
    b, _, h, w = batch['upper_mask'].shape
    device = batch['upper_mask'].device
    original = {k: batch[k].clone() for k in ('upper_mask','upper_depth_local','upper_ids','points','point_mask','point_tooth','quaternion','translation')}
    for i in range(b):
        token = f'{seed}|{epoch}|{batch["record_index"][i]}'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], 'little'))
        if rng.random() >= cfg.probability:
            continue
        accepted = False
        for _ in range(cfg.max_attempts):
            angle = float(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg)) * np.pi / 180
            tx, ty = rng.uniform(-cfg.max_translation_mm, cfg.max_translation_mm, size=2)
            c, s = math.cos(angle), math.sin(angle)
            mm, ox, oy = [float(x) for x in batch['projection'][i]]
            cols = torch.arange(w,device=device,dtype=torch.float32)+.5
            rows = torch.arange(h,device=device,dtype=torch.float32)+.5
            xo = cols[None,:]*mm-ox; yo = (h-rows[:,None])*mm-oy
            # Inverse A: source = Rz^T * (destination - translation).
            dx, dy = xo-tx, yo-ty
            xi, yi = c*dx+s*dy, -s*dx+c*dy
            u = 2*(xi+ox)/(w*mm)-1; v = 1-2*(yi+oy)/(h*mm)
            grid = torch.stack((u.expand(h,w),v.expand(h,w)),-1)[None]
            old_mask = original['upper_mask'][i:i+1].float()
            support = torch.nn.functional.grid_sample(old_mask,grid,mode='bilinear',padding_mode='zeros',align_corners=False)
            new_mask = torch.nn.functional.grid_sample(old_mask,grid,mode='nearest',padding_mode='zeros',align_corners=False)>.5
            retained = float(new_mask.sum())/max(float(old_mask.sum()),1)
            if retained < cfg.min_retained_fraction: continue
            numerator = torch.nn.functional.grid_sample(original['upper_depth_local'][i:i+1]*old_mask,grid,mode='bilinear',padding_mode='zeros',align_corners=False)
            depth = torch.where(support>1e-6,numerator/support.clamp_min(1e-6),torch.zeros_like(numerator))
            ids = torch.nn.functional.grid_sample(original['upper_ids'][i:i+1,None].float(),grid,mode='nearest',padding_mode='zeros',align_corners=False)[:,0].long()
            ids = torch.where(new_mask[:,0],ids,torch.zeros_like(ids))
            batch['upper_mask'][i:i+1]=new_mask; batch['upper_depth_local'][i:i+1]=torch.where(new_mask,depth,torch.zeros_like(depth)); batch['upper_ids'][i:i+1]=ids
            gt_r=quaternion_to_matrix(original['quaternion'][i:i+1]); ra=torch.tensor([[c,-s,0],[s,c,0],[0,0,1]],device=device,dtype=torch.float32)[None]
            rnew=gt_r@ra.transpose(-1,-2); ta=torch.tensor([tx,ty,0],device=device,dtype=torch.float32)[None]
            batch['quaternion'][i:i+1]=matrix_to_quaternion(rnew); batch['translation'][i:i+1]=original['translation'][i:i+1]-(rnew@ta[...,None]).squeeze(-1)
            valid=torch.nonzero(new_mask[0,0],as_tuple=False)
            generator=torch.Generator(device=device); generator.manual_seed(int(rng.integers(0,2**31-1)))
            choose=valid[torch.randperm(len(valid),generator=generator,device=device)[:min(point_count,len(valid))]]
            batch['point_mask'][i].zero_(); batch['points'][i].zero_(); n=len(choose); batch['point_mask'][i,:n]=True
            yy,xx=choose[:,0],choose[:,1]; z=batch['upper_depth_local'][i,0,yy,xx]
            batch['points'][i,:n]=torch.stack(((xx.float()+.5)*mm-ox,(h-yy.float()-.5)*mm-oy,z),-1)
            batch['point_tooth'][i].zero_(); batch['point_tooth'][i,:n]=batch['upper_ids'][i,yy,xx]
            accepted=True; break
        if not accepted:
            for key,value in original.items(): batch[key][i]=value[i]
    if model.position_encoding.xy_enabled:
        batch['xy']=_xy_grid(batch,model.position_encoding.xy_scale_mm)
    return rebuild_features(batch,features,model)


def augment_upper_depth_shift(batch, features, model, augmentation, seed, epoch, sample_ids):
    """Translate the observed upper surface along Z and compose the rigid target exactly."""
    cfg = augmentation.upper_depth_shift
    if not cfg.enabled:
        return batch
    if len(sample_ids) != len(batch['upper_depth_local']):
        raise ValueError('upper_depth_shift sample_ids disagree with batch size')
    from .geometry import quaternion_to_matrix
    rotation = quaternion_to_matrix(batch['quaternion'])
    applied = False
    for i, sample_id in enumerate(sample_ids):
        token = f'upper_depth_shift|{seed}|{epoch}|{sample_id}'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], 'little'))
        if rng.random() >= cfg.probability:
            continue
        dz = float(rng.uniform(-cfg.max_translation_mm, cfg.max_translation_mm))
        mask = batch['upper_mask'][i:i+1]
        shifted = batch['upper_depth_local'][i:i+1] + dz
        batch['upper_depth_local'][i:i+1] = torch.where(mask, shifted, torch.zeros_like(shifted))
        valid = batch['point_mask'][i]
        batch['points'][i, :, 2] = torch.where(valid, batch['points'][i, :, 2] + dz,
                                                batch['points'][i, :, 2])
        offset = torch.tensor([0., 0., dz], device=rotation.device, dtype=rotation.dtype)
        batch['translation'][i] = batch['translation'][i] - rotation[i] @ offset
        applied = True
    return rebuild_features(batch, features, model) if applied else batch


ARCH_ORDER = {
    'upper': [*range(18, 10, -1), *range(21, 29)],
    'lower': [*range(48, 40, -1), *range(31, 39)],
}


def tooth_counts(ids):
    """Count internal tooth indices 0..16 for every sample without a dense one-hot."""
    b = ids.shape[0]
    offsets = torch.arange(b, device=ids.device, dtype=ids.dtype)[:, None, None] * 17
    return torch.bincount((ids + offsets).reshape(-1), minlength=b * 17).reshape(b, 17)


def _tooth_type(fdi):
    number = fdi % 10
    if number <= 2:
        return 'incisor'
    if number == 3:
        return 'canine'
    if number <= 5:
        return 'premolar'
    return 'molar'


def _choice(rng, values, weights):
    weights = np.asarray(weights, dtype=np.float64)
    weights /= weights.sum()
    return values[int(rng.choice(len(values), p=weights))]


def _side_options(counts, index_to_fdi, cfg):
    """Return visible/candidate metadata and independently feasible drop counts."""
    visible_indices = [index for index in range(1, 17) if counts[index] > 0]
    type_weights = cfg.tooth_type_weights
    weights = {}
    fdi_to_index = {}
    for index in visible_indices:
        fdi = int(index_to_fdi[index])
        fdi_to_index[fdi] = index
        type_weight = float(getattr(type_weights, _tooth_type(fdi)))
        weights[fdi] = type_weight * cfg.fdi_weight_overrides.get(str(fdi), 1.)
    candidates = {
        int(index_to_fdi[index]) for index in visible_indices
        if counts[index] >= cfg.min_pixels_per_tooth and weights[int(index_to_fdi[index])] > 0
    }
    feasible_counts = [
        count for count, probability in enumerate(cfg.count_probabilities, 1)
        if probability > 0 and count <= len(candidates)
        and len(visible_indices) - count >= cfg.min_remaining_teeth
    ]
    return {
        'visible_count': len(visible_indices), 'candidates': candidates,
        'weights': weights, 'fdi_to_index': fdi_to_index,
        'feasible_counts': feasible_counts,
    }


def _select_side_teeth(options, side, cfg, rng):
    counts = options['feasible_counts']
    count = _choice(rng, counts, [cfg.count_probabilities[value - 1] for value in counts])
    candidates, weights = options['candidates'], options['weights']
    selected = None
    if rng.random() < cfg.contiguous_probability:
        windows = []
        order = ARCH_ORDER[side]
        for start in range(len(order) - count + 1):
            window = order[start:start + count]
            if all(fdi in candidates and weights[fdi] > 0 for fdi in window):
                windows.append(window)
        if windows:
            selected = _choice(rng, windows, [np.mean([weights[fdi] for fdi in window]) for window in windows])
    if selected is None:
        values = sorted(candidates)
        probabilities = np.asarray([weights[fdi] for fdi in values], dtype=np.float64)
        probabilities /= probabilities.sum()
        selected = [int(value) for value in rng.choice(values, size=count, replace=False, p=probabilities)]
    return selected


def empty_tooth_dropout_stats(samples=0):
    return {
        'samples': int(samples), 'requested': 0, 'applied': 0, 'skipped_no_candidates': 0,
        'dropped_teeth': 0, 'modes': {'upper': 0, 'lower': 0, 'both': 0},
        'dropped_by_fdi': {'upper': {}, 'lower': {}},
        'remaining_teeth': {'upper': {}, 'lower': {}},
    }


def augment_tooth_dropout(batch, features, model, augmentation, maps, seed, epoch, sample_ids):
    """Hide FDI-selected teeth from model inputs while retaining pre-dropout supervision."""
    cfg = augmentation.tooth_dropout
    if not cfg.enabled:
        return batch
    validate_fdi_maps(maps)
    b, h, w = batch['upper_ids'].shape
    if len(sample_ids) != b:
        raise ValueError('tooth_dropout requires one stable sample id per batch item')

    # These aliases remain safe because masked input tensors are assigned functionally below.
    batch['supervision_lower_depth_local'] = batch['lower_depth_local']
    batch['supervision_lower_mask'] = batch['lower_mask']

    counts = {
        'upper': tooth_counts(batch['upper_ids']).cpu().numpy(),
        'lower': tooth_counts(batch['lower_ids']).cpu().numpy(),
    }
    # Selection runs over the small CPU counts; transfer one Bx17 table per changed side afterward.
    drop_tables = {side: np.zeros((b, 17), dtype=np.bool_) for side in ('upper', 'lower')}
    stats = empty_tooth_dropout_stats(b)
    jaw_weights = {
        'upper': cfg.jaw_probabilities.upper,
        'lower': cfg.jaw_probabilities.lower,
        'both': cfg.jaw_probabilities.both,
    }
    changed = {'upper': False, 'lower': False}
    for i, sample_id in enumerate(sample_ids):
        token = f'tooth_dropout|{seed}|{epoch}|{sample_id}'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], 'little'))
        if rng.random() >= cfg.probability:
            continue
        stats['requested'] += 1
        options = {
            side: _side_options(counts[side][i], maps[side]['index_to_fdi'], cfg)
            for side in ('upper', 'lower')
        }
        upper_ok = bool(options['upper']['feasible_counts'])
        lower_ok = bool(options['lower']['feasible_counts'])
        feasible_modes = [
            mode for mode, possible in [('upper', upper_ok), ('lower', lower_ok), ('both', upper_ok and lower_ok)]
            if possible and jaw_weights[mode] > 0
        ]
        if not feasible_modes:
            stats['skipped_no_candidates'] += 1
            continue
        mode = _choice(rng, feasible_modes, [jaw_weights[value] for value in feasible_modes])
        selected_sides = ('upper', 'lower') if mode == 'both' else (mode,)
        dropped_total = 0
        for side in selected_sides:
            selected = _select_side_teeth(options[side], side, cfg, rng)
            indices = [options[side]['fdi_to_index'][fdi] for fdi in selected]
            drop_tables[side][i, indices] = True
            changed[side] = True
            dropped_total += len(selected)
            remaining = options[side]['visible_count'] - len(selected)
            remaining_key = str(remaining)
            stats['remaining_teeth'][side][remaining_key] = stats['remaining_teeth'][side].get(remaining_key, 0) + 1
            for fdi in selected:
                key = str(fdi)
                stats['dropped_by_fdi'][side][key] = stats['dropped_by_fdi'][side].get(key, 0) + 1
        stats['applied'] += 1
        stats['dropped_teeth'] += dropped_total
        stats['modes'][mode] += 1

    for side in ('upper', 'lower'):
        if not changed[side]:
            continue
        ids = batch[f'{side}_ids']
        drop_table = torch.from_numpy(drop_tables[side]).to(ids.device)
        drop_pixels = drop_table.gather(1, ids.reshape(b, -1)).reshape(b, h, w)
        new_mask = batch[f'{side}_mask'] & ~drop_pixels[:, None]
        batch[f'{side}_depth_local'] = torch.where(new_mask, batch[f'{side}_depth_local'], torch.zeros_like(batch[f'{side}_depth_local']))
        batch[f'{side}_mask'] = new_mask
        batch[f'{side}_ids'] = torch.where(drop_pixels, torch.zeros_like(ids), ids)
    if any(changed.values()):
        rebuild_features(batch, features, model)
    batch['_tooth_dropout_stats'] = stats
    return batch
