from __future__ import annotations

import argparse
import json

from tooth_yolo.hard_replay import prepare_hard_replay


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare matched control and hard-replay Stage I lists.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_hard_replay(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
