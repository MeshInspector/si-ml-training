from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog='articulation', description='Direct input-to-GT articulation from 16-bit depth PNGs')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['prepare', 'train', 'evaluate', 'predict', 'compare-runs', 'series']:
        p = commands.add_parser(name)
        p.add_argument('--config', help='Experiments YAML, or a saved resolved.yaml')
        p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='Strict dotted YAML override')
        if name == 'series':
            p.add_argument('--only', action='append', default=[], help='Experiment name; repeat to select several')
            p.add_argument('--dry-run', action='store_true', help='Validate and print resolved runs without writing or training')
        elif name == 'prepare':
            p.add_argument('--external-split', help='Import a complete split JSON; metadata/fingerprint/coverage are validated')
            p.add_argument('--originals-from', help='Derive an _0-only split from an existing split, preserving patient assignment (path relative to cwd)')
        elif name == 'train':
            p.add_argument('--resume')
            p.add_argument('--backbone-checkpoint')
            p.add_argument('--overfit-samples', type=int, default=0)
            p.add_argument('--max-steps', type=int)
        elif name == 'evaluate':
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--split', choices=['train', 'val', 'test'])
            p.add_argument('--output')
        elif name == 'predict':
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--png', required=True)
            p.add_argument('--metadata', required=True)
            p.add_argument('--output')
        else:
            p.add_argument('reports', nargs='+')
            p.add_argument('--output', required=True)
        if name != 'series':
            p.add_argument('--run', help='Select exact NAME_seedN from experiments YAML for this command')
    args = parser.parse_args(argv)
    try:
        if args.command == 'series':
            from .runner import run_series
            result = run_series(args.config or 'configs/experiments_v1.yaml', args.only, args.set, args.dry_run)
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        cfg = load_config(args.config, args.set, args.run)
        if args.command == 'prepare':
            from .data import prepare
            if args.originals_from:
                result = prepare(cfg, args.external_split, originals_from=args.originals_from)
            else:
                result = prepare(cfg, args.external_split)
        elif args.command == 'train':
            if args.max_steps is not None and args.max_steps <= 0:
                raise ValueError('--max-steps must be positive')
            from .engine import train
            result = train(cfg, args.resume, args.backbone_checkpoint, args.overfit_samples, args.max_steps)
        elif args.command == 'evaluate':
            from .engine import evaluate_checkpoint
            result = evaluate_checkpoint(cfg, args.checkpoint, args.split, args.output)
        elif args.command == 'predict':
            from .engine import Predictor
            from .data import write_json
            result = Predictor(args.checkpoint, cfg.train.device).predict(args.png, args.metadata)
            if args.output:
                write_json(args.output, result)
        else:
            from .metrics import compare_runs
            result = compare_runs(args.reports, args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(2, f'Error: {error}\n')


if __name__ == '__main__':
    main()
