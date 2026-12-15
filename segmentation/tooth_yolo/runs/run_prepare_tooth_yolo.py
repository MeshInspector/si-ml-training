from __future__ import annotations

import argparse

from tooth_yolo.prepare import run


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a YOLO-seg tooth dataset.")
    parser.add_argument("--config", default="tooth_yolo/configs/tooth_yolo.yaml")
    args = parser.parse_args()
    summary = run(args.config)
    print(
        "Prepare complete: "
        f"train_images={summary['train_images']}, "
        f"val_images={summary['val_images']}, "
        f"train_cases={summary['train_cases']}, "
        f"val_cases={summary['val_cases']}"
    )
    print(f"Dataset: {summary['out_dir']}")
    print(f"Summary: {summary['out_dir']}/prepare_summary.json")
    print(f"Split: {summary['split_path']}")
    print(f"Log: {summary['log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
