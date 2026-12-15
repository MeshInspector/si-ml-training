from __future__ import annotations

from pathlib import Path
from typing import Any

from .annotations import prepare_yolo_dataset
from .config import ensure_config


def run(config_path: str | Path | dict[str, Any]) -> dict:
    config = ensure_config(config_path)
    return prepare_yolo_dataset(config)
