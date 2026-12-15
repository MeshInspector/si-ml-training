from __future__ import annotations

import argparse
import json

from tooth_yolo.multiview_evaluation import run_multiview_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage I multiview ablation checkpoints on the shared angle grid."
    )
    parser.add_argument(
        "--config",
        default="tooth_yolo/configs/stage1_occlusal_multiview_ablation_evaluation_v1.yaml",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help="Optional model ID; repeat to evaluate multiple models. Defaults to all.",
    )
    parser.add_argument("--scope", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = run_multiview_evaluation(
        args.config,
        model_filter=args.model,
        scope=args.scope,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

