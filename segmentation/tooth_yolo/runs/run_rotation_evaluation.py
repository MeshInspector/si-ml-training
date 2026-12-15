from __future__ import annotations

import argparse
import json

from tooth_yolo.rotation_evaluation import run_rotation_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage I checkpoints on fit and fixed rotation contracts."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = run_rotation_evaluation(
        args.config,
        model_filter=args.model,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
