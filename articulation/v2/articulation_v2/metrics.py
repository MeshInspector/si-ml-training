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
        if all('quaternion_l2_sign_invariant' in v for v in values):
            result['quaternion_l2_sign_invariant'] = float(np.mean([v['quaternion_l2_sign_invariant'] for v in values]))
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


def patient_mean_bootstrap(cases, value_key, cfg):
    """Cluster bootstrap confidence interval for an absolute case-level mean."""
    grouped = defaultdict(list)
    for row in cases:
        grouped[row['patient_id']].append(row[value_key])
    patients = sorted(grouped)
    if not patients:
        return None
    sums = np.asarray([sum(grouped[patient]) for patient in patients], dtype=np.float64)
    counts = np.asarray([len(grouped[patient]) for patient in patients], dtype=np.int64)
    rng = np.random.default_rng(cfg.seed)
    estimates = []
    for _ in range(cfg.repeats):
        draw = rng.integers(0, len(patients), len(patients))
        estimates.append(float(sums[draw].sum()/counts[draw].sum()))
    tail = (1-cfg.confidence)/2
    low, high = np.quantile(estimates, [tail, 1-tail])
    return {'unit': 'patient', 'patient_groups': len(patients), 'repeats': cfg.repeats,
            'seed': cfg.seed, 'confidence': cfg.confidence,
            'lower_mm': float(low), 'upper_mm': float(high)}


def sample_subgroup_summary(rows):
    """Describe condition-matching samples without relabelling partial pairs as cases."""
    return {
        'samples': len(rows), 'cases': len({row['case_name'] for row in rows}),
        'patients': len({row['patient_id'] for row in rows}),
        'sample_surface_error_mm': distribution([row['model_error_mm'] for row in rows]),
        'sample_angle_deg': distribution([row['angle_deg'] for row in rows]),
        'sample_translation_error_mm': distribution([row['translation_error_mm'] for row in rows]),
    }


def case_subgroup_summary(selected_cases, selected_rows, membership_rule, bootstrap=None):
    """Describe complete pre-aggregated cases selected by an explicit membership rule."""
    result = {
        'membership_rule': membership_rule,
        'samples': len(selected_rows), 'cases': len(selected_cases),
        'patients': len({row['patient_id'] for row in selected_cases}),
        'case_surface_error_mm': distribution([row['model_error_mm'] for row in selected_cases]),
        'case_angle_deg': distribution([row['angle_deg'] for row in selected_cases]),
        'case_translation_error_mm': distribution([row['translation_error_mm'] for row in selected_cases]),
        'patient_bootstrap_case_mean_mm': None,
    }
    if bootstrap and bootstrap.enabled and selected_cases:
        result['patient_bootstrap_case_mean_mm'] = patient_mean_bootstrap(
            selected_cases, 'model_error_mm', bootstrap)
    return result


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
        'case_quaternion_l2_sign_invariant': distribution([r['quaternion_l2_sign_invariant'] for r in cases if 'quaternion_l2_sign_invariant' in r]),
        'case_translation_error_mm': distribution([r['translation_error_mm'] for r in cases]),
        'case_success_rates': {str(th): float(np.mean([r['model_error_mm'] <= th for r in cases])) for th in [.5, 1., 2.]},
        'samples': len(rows), 'cases': len(cases), 'patient_groups': len({r['patient_id'] for r in cases}),
        'degenerate_predictions': sum(r.get('degenerate_rotation', False) for r in rows),
    }
    for key in ['translation_dx_mm', 'translation_dy_mm', 'translation_dz_mm', 'translation_abs_dx_mm', 'translation_abs_dy_mm', 'translation_abs_dz_mm']:
        report['case_'+key] = distribution([r[key] for r in cases])
    if point_errors is not None:
        report['sampled_point_error_mm'] = {'label': 'Pooled errors of sampled points, not case-level errors', **distribution(point_errors)}
    sample_predicates = {
        'original_0': lambda r: not r['stirred'],
        'augmented_1': lambda r: r['stirred'],
        'frame_cropped': lambda r: r['edge_upper'] or r['edge_lower'],
        'depth_clipped': lambda r: r['clipped_pixels'] > 0,
        'incomplete_lt12': lambda r: min(r['upper_teeth'], r['lower_teeth']) < 12,
        'upper_lt12': lambda r: r['upper_teeth'] < 12,
        'lower_lt12': lambda r: r['lower_teeth'] < 12,
        'both_lt12': lambda r: r['upper_teeth'] < 12 and r['lower_teeth'] < 12,
        'min_visible_teeth_6_9': lambda r: 6 <= min(r['upper_teeth'], r['lower_teeth']) <= 9,
        'min_visible_teeth_10': lambda r: min(r['upper_teeth'], r['lower_teeth']) == 10,
        'min_visible_teeth_11': lambda r: min(r['upper_teeth'], r['lower_teeth']) == 11,
        'min_visible_teeth_12_plus': lambda r: min(r['upper_teeth'], r['lower_teeth']) >= 12,
        'incomplete_and_frame_cropped': lambda r: min(r['upper_teeth'], r['lower_teeth']) < 12 and (r['edge_upper'] or r['edge_lower']),
        'target_angle_gt30': lambda r: r['target_angle_deg'] > 30,
    }
    report['sample_level_subgroups'] = {}
    for name, predicate in sample_predicates.items():
        subset = [r for r in rows if predicate(r)]
        report['sample_level_subgroups'][name] = sample_subgroup_summary(subset)
    profiles = sorted({row.get('augmentation_profile',
                               'legacy_stirred' if row['stirred'] else 'original') for row in rows})
    report['augmentation_profile_subgroups'] = {
        profile: sample_subgroup_summary([
            row for row in rows
            if row.get('augmentation_profile',
                       'legacy_stirred' if row['stirred'] else 'original') == profile
        ])
        for profile in profiles
    }

    rows_by_case = defaultdict(list)
    for row in rows:
        rows_by_case[row['case_name']].append(row)
    cases_by_name = {row['case_name']: row for row in cases}
    def original(rows_for_case):
        return next((row for row in rows_for_case if not row['stirred']), None)
    def original_matches(rows_for_case, predicate):
        source = original(rows_for_case)
        return source is not None and predicate(source)
    anatomical = {
        'incomplete_lt12': lambda r: min(r['upper_teeth'], r['lower_teeth']) < 12,
        'upper_lt12': lambda r: r['upper_teeth'] < 12,
        'lower_lt12': lambda r: r['lower_teeth'] < 12,
        'both_lt12': lambda r: r['upper_teeth'] < 12 and r['lower_teeth'] < 12,
        'min_visible_teeth_6_9': lambda r: 6 <= min(r['upper_teeth'], r['lower_teeth']) <= 9,
        'min_visible_teeth_10': lambda r: min(r['upper_teeth'], r['lower_teeth']) == 10,
        'min_visible_teeth_11': lambda r: min(r['upper_teeth'], r['lower_teeth']) == 11,
        'min_visible_teeth_12_plus': lambda r: min(r['upper_teeth'], r['lower_teeth']) >= 12,
    }
    case_membership = {
        'frame_cropped': ('any_sample', lambda values: any(r['edge_upper'] or r['edge_lower'] for r in values)),
        'depth_clipped': ('any_sample', lambda values: any(r['clipped_pixels'] > 0 for r in values)),
        **{name: ('original_0', lambda values, predicate=predicate: original_matches(values, predicate))
           for name, predicate in anatomical.items()},
        'incomplete_and_frame_cropped': (
            'original_0_incomplete_and_any_sample_cropped',
            lambda values: original_matches(values, anatomical['incomplete_lt12'])
            and any(r['edge_upper'] or r['edge_lower'] for r in values)),
    }
    report['case_level_subgroups'] = {}
    for name, (rule, predicate) in case_membership.items():
        selected_names = {case for case, values in rows_by_case.items() if predicate(values)}
        selected_cases = [cases_by_name[name] for name in sorted(selected_names)]
        selected_rows = [row for row in rows if row['case_name'] in selected_names]
        report['case_level_subgroups'][name] = case_subgroup_summary(
            selected_cases, selected_rows, rule, bootstrap)

    permanent_fdi = {
        'upper': [*range(11, 19), *range(21, 29)],
        'lower': [*range(31, 39), *range(41, 49)],
    }
    third_molars = {18, 28, 38, 48}
    report['not_visible_fdi_subgroups'] = {
        'sample_level': {'non_third_molars': {}, 'third_molars': {}},
        'case_level_original_0': {'non_third_molars': {}, 'third_molars': {}},
    }
    for side, fdis in permanent_fdi.items():
        field = f'visible_{side}_fdi'
        for fdi in fdis:
            subset = [row for row in rows if field in row and fdi not in set(row[field])]
            name = f'not_visible_{side}_fdi_{fdi}'
            section = 'third_molars' if fdi in third_molars else 'non_third_molars'
            report['not_visible_fdi_subgroups']['sample_level'][section][name] = sample_subgroup_summary(subset)
            selected_names = {
                case for case, values in rows_by_case.items()
                if original(values) is not None and field in original(values)
                and fdi not in set(original(values)[field])
            }
            selected_cases = [cases_by_name[case] for case in sorted(selected_names)]
            selected_rows = [row for row in rows if row['case_name'] in selected_names]
            report['not_visible_fdi_subgroups']['case_level_original_0'][section][name] = case_subgroup_summary(
                selected_cases, selected_rows, 'not_visible_in_original_0', bootstrap)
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
    evaluation_fingerprint = None
    reference_cases_by_seed = {}
    def load_cases(metrics_path):
        with (metrics_path.parent/'cases.csv').open(encoding='utf-8-sig', newline='') as f:
            return {r['case_name']:(r['patient_id'],float(r['model_error_mm'])) for r in csv.DictReader(f)}
    def paired_bootstrap(reference, current, repeats=2000, seed=42):
        grouped=defaultdict(list)
        for case,(patient,error) in current.items(): grouped[patient].append(error-reference[case][1])
        patients=sorted(grouped); rng=np.random.default_rng(seed); values=[]
        for _ in range(repeats):
            draw=rng.integers(0,len(patients),len(patients)); selected=[v for idx in draw for v in grouped[patients[idx]]]
            values.append(np.mean(selected))
        lo,hi=np.percentile(values,[2.5,97.5]); return float(lo),float(hi)
    for path in paths:
        metrics_path = Path(path)
        if metrics_path.is_dir():
            metrics_path /= 'metrics.json'
        report = json.loads(metrics_path.read_text(encoding='utf-8'))
        current = (report.get('dataset_fingerprint'), report.get('split_fingerprint'), report['partition'])
        if None in current or (fingerprint is not None and current != fingerprint):
            raise ValueError('Run comparison requires identical dataset/split fingerprints and partition')
        fingerprint = current
        required_protocol = (
            report.get('evaluation_contract_fingerprint'),
            report.get('evaluation_protocol_fingerprint'),
            report.get('evaluation_points_fingerprint'),
        )
        if None in required_protocol:
            raise ValueError(
                'Run comparison requires evaluation contract, protocol and selected-point fingerprints; '
                're-evaluate legacy reports with the current code')
        if evaluation_fingerprint is not None and required_protocol != evaluation_fingerprint:
            raise ValueError(
                'Run comparison requires identical evaluation contract, protocol and selected points')
        evaluation_fingerprint = required_protocol
        current_cases=load_cases(metrics_path)
        training_seed=report.get('training_seed')
        reference_cases=reference_cases_by_seed.setdefault(training_seed,current_cases)
        if set(current_cases)!=set(reference_cases) or any(current_cases[k][0]!=reference_cases[k][0] for k in current_cases):
            raise ValueError('Run comparison requires identical case/patient membership')
        deltas=np.array([current_cases[k][1]-reference_cases[k][1] for k in sorted(current_cases)])
        lo,hi=paired_bootstrap(reference_cases,current_cases)
        rows.append({'path': str(metrics_path), 'mean_mm': report['case_surface_error_mm']['mean'], 'median_mm': report['case_surface_error_mm']['median'], 'p95_mm': report['case_surface_error_mm']['p95'], 'case_angle_mean_deg': report['case_angle_deg']['mean'], 'identity_delta_mm': report['baseline_comparisons']['identity']['paired_case_delta_mm']['mean'], 'constant_delta_mm': report['baseline_comparisons']['constant']['paired_case_delta_mm']['mean'], 'delta_vs_seed_control_mean_mm':float(deltas.mean()), 'delta_vs_seed_control_median_mm':float(np.median(deltas)), 'delta_vs_seed_control_ci95_low_mm':lo, 'delta_vs_seed_control_ci95_high_mm':hi, 'training_seed':training_seed})
        rows[-1].update(case_translation_mean_mm=report.get('case_translation_error_mm', {}).get('mean'), checkpoint=report.get('checkpoint'), selection_epoch=report.get('selection', {}).get('epoch'))
        penetration = report.get('penetration_metrics', {})
        point_depth = penetration.get('point_depth_mm', {})
        rows[-1].update(
            penetration_tolerance_mm=penetration.get('tolerance_mm'),
            gt_penetrating_fraction=penetration.get('gt_penetrating_fraction', {}).get('case', {}).get('mean'),
            pred_penetrating_fraction=penetration.get('pred_penetrating_fraction', {}).get('case', {}).get('mean'),
            new_penetration_fraction=penetration.get('new_penetration_fraction', {}).get('case', {}).get('mean'),
            penetration_excess_mean_mm=penetration.get('penetration_excess_mean_mm', {}).get('case', {}).get('mean'),
            pred_penetration_depth_mean_mm=point_depth.get('predicted_penetrating_points', {}).get('mean'),
            pred_penetration_depth_median_mm=point_depth.get('predicted_penetrating_points', {}).get('median'),
            pred_penetration_depth_p95_mm=point_depth.get('predicted_penetrating_points', {}).get('p95'),
        )
    rows.sort(key=lambda r: r['mean_mm'])
    write_csv(output, rows)
    return rows
