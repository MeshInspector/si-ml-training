from __future__ import annotations

import argparse

from tooth_yolo.assign_fdi import run


def main() -> int:
    parser = argparse.ArgumentParser(description="Assign FDI labels to tooth detections.")
    parser.add_argument("--config", default="tooth_yolo/configs/tooth_yolo.yaml")
    parser.parse_args()
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
