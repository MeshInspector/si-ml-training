from __future__ import annotations

import argparse
import json

from tooth_yolo.postprocessing_sweep import run_postprocessing_sweep


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep Stage I production postprocessing settings.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(run_postprocessing_sweep(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
