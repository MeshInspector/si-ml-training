from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

from .data import write_json


def distribution(values):
    v = np.asarray(values, dtype=np.float64)
    if not v.size:
        return {'count': 0, 'mean': None, 'median': None, 'p95': None, 'max': None}
    return {'count': int(v.size), 'mean': float(v.mean()), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max())}


def constant_baseline(train_records):
    if not train_records:
        raise ValueError('Constant baseline requires training records')
    q = np.array([r['quaternion'] for r in train_records], dtype=np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    _, eigenvectors = np.linalg.eigh(q.T@q)
    mean = eigenvectors[:, -1]
    if mean[0] < 0:
        mean = -mean
    return {'quaternion': mean.tolist(), 'translation': np.mean([r['translation'] for r in train_records], axis=0).tolist(), 'source': 'train_only', 'samples': len(train_records)}


def case_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['case_name']].append(row)
    results = []
    numeric = ['model_error_mm', 'identity_error_mm', 'constant_error_mm', 'angle_deg', 'translation_error_mm', 'translation_dx_mm', 'translation_dy_mm', 'translation_dz_mm', 'translation_abs_dx_mm', 'translation_abs_dy_mm', 'translation_abs_dz_mm']
    for case, values in sorted(grouped.items()):
        patients = {v['patient_id'] for v in values}
        if len(patients) != 1:
            raise ValueError('A case cannot belong to multiple patients')
        result = {'case_name': case, 'patient_id': patients.pop(), 'samples': len(values)}
        for key in numeric:
            result[key] = float(np.mean([v[key] for v in values]))
        for baseline in ['identity', 'constant']:
            result[f'delta_vs_{baseline}_mm'] = result['model_error_mm'] - result[f'{baseline}_error_mm']
        results.append(result)
    return results


def patient_bootstrap(cases, delta_key, cfg):
    grouped = defaultdict(list)
    for row in cases:
        grouped[row['patient_id']].append(row[delta_key])
    keys = sorted(grouped)
    if not keys:
        return None
    sums = np.array([sum(grouped[k]) for k in keys])
    counts = np.array([len(grouped[k]) for k in keys])
    rng = np.random.default_rng(cfg.seed)
    estimates = []
    for _ in range(cfg.repeats):
        draw = rng.integers(0, len(keys), len(keys))
        estimates.append(float(sums[draw].sum()/counts[draw].sum()))
    tail = (1-cfg.confidence)/2
    low, high = np.quantile(estimates, [tail, 1-tail])
    return {'unit': 'patient', 'patient_groups': len(keys), 'repeats': cfg.repeats, 'seed': cfg.seed, 'confidence': cfg.confidence, 'lower_mm': float(low), 'upper_mm': float(high), 'improvement_supported': bool(high < 0), 'includes_zero': bool(low <= 0 <= high)}


def aggregate(rows, point_errors=None, bootstrap=None, partition='val', has_test=False):
    cases = case_rows(rows)
    primary = distribution([r['model_error_mm'] for r in cases])
    report = {
        'partition': partition,
        'independent_test_present': has_test,
        'interpretation': 'Validation is used for model selection. Patient bootstrap does not replace independent testing or measure training-seed variability.' if partition == 'val' else 'Metrics describe the explicitly named partition.',
        'case_mean_surface_error_mm': primary['mean'],
        'case_surface_error_mm': primary,
        'case_angle_deg': distribution([r['angle_deg'] for r in cases]),
        'case_translation_error_mm': distribution([r['translation_error_mm'] for r in cases]),
        'case_success_rates': {str(th): float(np.mean([r['model_error_mm'] <= th for r in cases])) for th in [.5, 1., 2.]},
        'samples': len(rows), 'cases': len(cases), 'patient_groups': len({r['patient_id'] for r in cases}),
        'degenerate_predictions': sum(r.get('degenerate_rotation', False) for r in rows),
    }
    for key in ['translation_dx_mm', 'translation_dy_mm', 'translation_dz_mm', 'translation_abs_dx_mm', 'translation_abs_dy_mm', 'translation_abs_dz_mm']:
        report['case_'+key] = distribution([r[key] for r in cases])
    if point_errors is not None:
        report['sampled_point_error_mm'] = {'label': 'Pooled errors of sampled points, not case-level errors', **distribution(point_errors)}
    predicates = {
        'original_0': lambda r: not r['stirred'],
        'augmented_1': lambda r: r['stirred'],
        'frame_cropped': lambda r: r['edge_upper'] or r['edge_lower'],
        'depth_clipped': lambda r: r['clipped_pixels'] > 0,
        'incomplete_lt12': lambda r: min(r['upper_teeth'], r['lower_teeth']) < 12,
        'target_angle_gt30': lambda r: r['target_angle_deg'] > 30,
    }
    report['sample_level_subgroups'] = {}
    for name, predicate in predicates.items():
        subset = [r for r in rows if predicate(r)]
        report['sample_level_subgroups'][name] = {'samples': len(subset), 'cases': len({r['case_name'] for r in subset}), 'patients': len({r['patient_id'] for r in subset}), 'sample_surface_error_mm': distribution([r['model_error_mm'] for r in subset]), 'sample_angle_deg': distribution([r['angle_deg'] for r in subset]), 'sample_translation_error_mm': distribution([r['translation_error_mm'] for r in subset])}
    report['baseline_comparisons'] = {}
    for baseline in ['identity', 'constant']:
        key = f'delta_vs_{baseline}_mm'
        ordered = sorted(cases, key=lambda r: r[key])
        report['baseline_comparisons'][baseline] = {
            'baseline_case_error_mm': distribution([r[f'{baseline}_error_mm'] for r in cases]),
            'paired_case_delta_mm': distribution([r[key] for r in cases]),
            'fraction_cases_improved': float(np.mean([r[key] < 0 for r in cases])),
            'most_improved': [{k: r[k] for k in ['case_name', 'patient_id', key]} for r in ordered[:10]],
            'most_worsened': [{k: r[k] for k in ['case_name', 'patient_id', key]} for r in ordered[-10:][::-1]],
            'patient_bootstrap': patient_bootstrap(cases, key, bootstrap) if bootstrap and bootstrap.enabled else None,
        }
    return report, cases


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation(path, report, samples, cases, point_errors=None):
    path = Path(path)
    write_json(path/'metrics.json', report)
    write_csv(path/'samples.csv', samples)
    write_csv(path/'cases.csv', cases)
    if point_errors is not None:
        np.savez_compressed(path/'sampled_point_errors.npz', error_mm=np.asarray(point_errors, np.float32))


def compare_runs(paths, output):
    import json
    rows = []
    fingerprint = None
    for path in paths:
        metrics_path = Path(path)
        if metrics_path.is_dir():
            metrics_path /= 'metrics.json'
        report = json.loads(metrics_path.read_text(encoding='utf-8'))
        current = (report.get('dataset_fingerprint'), report.get('split_fingerprint'), report['partition'])
        if None in current or (fingerprint is not None and current != fingerprint):
            raise ValueError('Run comparison requires identical dataset/split fingerprints and partition')
        fingerprint = current
        rows.append({'path': str(metrics_path), 'mean_mm': report['case_surface_error_mm']['mean'], 'median_mm': report['case_surface_error_mm']['median'], 'p95_mm': report['case_surface_error_mm']['p95'], 'case_angle_mean_deg': report['case_angle_deg']['mean'], 'identity_delta_mm': report['baseline_comparisons']['identity']['paired_case_delta_mm']['mean'], 'constant_delta_mm': report['baseline_comparisons']['constant']['paired_case_delta_mm']['mean']})
        rows[-1].update(case_translation_mean_mm=report.get('case_translation_error_mm', {}).get('mean'), checkpoint=report.get('checkpoint'), selection_epoch=report.get('selection', {}).get('epoch'))
    rows.sort(key=lambda r: r['mean_mm'])
    write_csv(output, rows)
    return rows
