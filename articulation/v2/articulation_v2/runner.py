"""Validated, sequential experiment series; each training run has its own process."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from .config import PROJECT_ROOT, Config, from_dict, load_config, resolve_path


def apply_overrides(values, overrides, prefix=''):
    if not isinstance(overrides, dict):
        raise ValueError('Series overrides must be a mapping of dotted keys to values')
    for key, value in overrides.items():
        if not isinstance(key, str) or not key or any(not p for p in key.split('.')):
            raise ValueError(f'Invalid override key: {key!r}')
        full_key = prefix + key
        if full_key == 'experiment' or full_key.startswith('experiment.'):
            raise ValueError('Use series output_dir, experiment name and shared seed instead of experiment.* overrides')
        target = values
        parts = key.split('.')
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f'Unknown override field: {key}')
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f'Unknown override field: {key}')
        if full_key == 'augmentation.tooth_dropout.fdi_weight_overrides':
            if not isinstance(value, dict):
                raise ValueError('augmentation.tooth_dropout.fdi_weight_overrides must be a mapping')
            target[parts[-1]] = value
        elif isinstance(target[parts[-1]], dict) and isinstance(value, dict):
            apply_overrides(target[parts[-1]], value, full_key + '.')
        else:
            target[parts[-1]] = value


def load_series(path, only=(), overrides=()):
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(spec, dict) or set(spec) - {'base_config', '_common', 'output_dir', 'seed', 'seeds', 'experiments'}:
        raise ValueError('Invalid series fields')
    if not isinstance(spec.get('output_dir'), str) or not spec['output_dir'].strip():
        raise ValueError('Series requires a nonempty output_dir string')
    if 'base_config' in spec and (not isinstance(spec['base_config'], str) or not spec['base_config']):
        raise ValueError('base_config must be a nonempty path string')
    seeds = spec.get('seeds', [spec.get('seed', 42)])
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError('Series seeds must be unique integers in [0, 2**32)')
    base = load_config(path.parent / spec['base_config']) if 'base_config' in spec else Config()
    common = base.to_dict()
    apply_overrides(common, spec.get('_common', {}))
    from_dict(common)
    entries = spec.get('experiments')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Series requires a nonempty experiments list')
    cli = {}
    for item in overrides:
        key, sep, value = item.partition('=')
        if not sep:
            raise ValueError('--set requires dotted.key=value')
        cli[key] = yaml.safe_load(value)
    plans, names, destinations = [], set(), set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {'name', 'train_overrides'}:
            raise ValueError('Invalid experiment fields')
        name = entry.get('name')
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('Experiment names must be nonempty and unique')
        # Validate names before appending the seed suffix (including path traversal).
        from_dict({'experiment': {'name': name}})
        names.add(name)
        for seed in seeds:
            values = base.to_dict()
            apply_overrides(values, spec.get('_common', {}))
            apply_overrides(values, entry.get('train_overrides', {}))
            apply_overrides(values, cli)
            values['experiment'].update(name=f'{name}_seed{seed}', seed=seed, output_dir=spec['output_dir'])
            cfg = from_dict(values)
            destination = resolve_path(cfg.experiment.output_dir) / cfg.experiment.name
            if destination in destinations: raise ValueError(f'Duplicate run directory: {destination}')
            destinations.add(destination); plans.append((name, cfg))
    if set(only) - names:
        raise ValueError(f'Unknown experiments: {sorted(set(only) - names)}')
    selected = [cfg for name, cfg in plans if not only or name in only]
    reference = selected[0]
    for cfg in selected[1:]:
        if cfg.data != reference.data or cfg.split != reference.split or cfg.loss.eval_points != reference.loss.eval_points:
            raise ValueError('A series requires identical data, split and eval_points for comparable metrics')
    return selected


def run_series(path, only=(), overrides=(), dry_run=False):
    configs = load_series(path, only, overrides)
    runs = [{'name': c.experiment.name, 'directory': str(resolve_path(c.experiment.output_dir) / c.experiment.name), 'config': c.to_dict()} for c in configs]
    if dry_run:
        return {'dry_run': True, 'runs': runs}
    # Validate ALL destinations and the dataset before starting the first process.
    for run in runs:
        if Path(run['directory']).exists():
            raise ValueError(f'Run already exists: {run["directory"]}. Select remaining experiments with --only, or resume this run with train --resume and its resolved.yaml.')
    from .data import load_prepared
    load_prepared(configs[0])
    from .metrics import compare_runs
    reports = []
    comparison = resolve_path(configs[0].experiment.output_dir) / f'comparison_{Path(path).stem}.csv'
    with tempfile.TemporaryDirectory(prefix='articulation-series-') as temporary:
        for i, (cfg, run) in enumerate(zip(configs, runs), 1):
            resolved = Path(temporary) / 'run.yaml'
            resolved.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding='utf-8')
            print(f'[{i}/{len(runs)}] {run["name"]}', flush=True)
            result = subprocess.run([sys.executable, str(PROJECT_ROOT/'run.py'), 'train', '--config', str(resolved)], cwd=PROJECT_ROOT.parent)
            if result.returncode:
                raise ValueError(f'Experiment {run["name"]} failed (exit {result.returncode}); series stopped. Existing results are preserved.')
            report = Path(run['directory']) / 'evaluation' / 'metrics.json'
            if not report.is_file():
                raise ValueError(f'Experiment completed without evaluation report: {report}')
            reports.append(report)
            compare_runs(reports, comparison)
    return {'completed': [r['name'] for r in runs], 'comparison': str(comparison)}
