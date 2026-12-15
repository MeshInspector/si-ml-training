from __future__ import annotations

import argparse

from tooth_yolo.predict import run


def main() -> int:
    parser = argparse.ArgumentParser(description="Run YOLO tooth segmentation inference.")
    parser.add_argument("--config", default="tooth_yolo/configs/tooth_yolo.yaml")
    args = parser.parse_args()
    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
