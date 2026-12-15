from __future__ import annotations

import argparse

from tooth_yolo.evaluate import run


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO tooth segmentation model.")
    parser.add_argument("--config", default="tooth_yolo/configs/tooth_yolo.yaml")
    args = parser.parse_args()
    report = run(args.config)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
