from __future__ import annotations

import argparse

from tooth_yolo.checkpoint_evaluation import run_checkpoint_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoints across corrected occlusal validation suites."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--suite", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = run_checkpoint_evaluation(
        args.config,
        model_filter=args.model,
        suite_filter=args.suite,
        overwrite=args.overwrite,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
