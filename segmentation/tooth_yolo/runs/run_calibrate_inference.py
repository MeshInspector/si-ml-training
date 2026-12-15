from __future__ import annotations

import argparse
import json

from tooth_yolo.inference_calibration import run_calibration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate Tooth YOLO production confidence and NMS thresholds on Reference validation data."
    )
    parser.add_argument(
        "--config",
        default="tooth_yolo/configs/inference_calibration_reference.yaml",
    )
    parser.add_argument(
        "--release",
        default="all",
        help="A model_id from the config, or 'all'.",
    )
    parser.add_argument(
        "--device", default=None, help="Override the configured Ultralytics device."
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore compatible partial sweep files.",
    )
    args = parser.parse_args()
    summary = run_calibration(
        args.config,
        release_filter=args.release,
        device_override=args.device,
        resume_override=False if args.no_resume else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
