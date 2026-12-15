from __future__ import annotations

import argparse

from tooth_yolo.experiments import run


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a batch of Tooth YOLO experiments.")
    parser.add_argument("--config", default="tooth_yolo/configs/experiments_v1.yaml")
    args = parser.parse_args()
    summary = run(args.config)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
