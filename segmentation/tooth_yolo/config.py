from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": {
        "run_prepare": True,
        "run_train": True,
        "run_predict": False,
        "run_fdi_assignment": False,
        "run_evaluate": True,
    },
    "prepare": {
        "resume": False,
        "write_metadata": True,
        "workers": 1,
    },
    "input": {
        "expected_channels": 3,
        "grayscale_policy": "replicate",
        "rgba_policy": "drop_alpha",
        "normalize": {
            "enabled": "auto",
            "mode": "percentile",
            "output_dtype": "uint8",
            "percentile_low": 1,
            "percentile_high": 99,
            "fixed_min": None,
            "fixed_max": None,
            "background_value": 0,
        },
    },
    "data": {
        "cases_root": "data/tooth_yolo/cases",
        "case_json_name_pattern": "*.json",
        "input_image_field": "file_name_hm",
        "default_phi": None,
        "default_theta": None,
        "legend_path": "data/tooth_yolo/legend.json",
        "yolo_dataset_dir": "data/tooth_yolo/yolo_dataset",
        "split_group_mode": "case_name",
        "val_fraction": 0.15,
        "fixed_val_cases": None,
        "train_view_policy": "all_views",
        "train_angles": None,
        "val_view_policy": "all_views",
        "val_angles": None,
    },
    "classes": {
        "names": {
            0: "molar",
            1: "premolar",
            2: "canine",
            3: "central_upper_incisor",
            4: "other_incisor",
        },
        "fdi_map": {
            "molar": [16, 17, 18, 26, 27, 28, 36, 37, 38, 46, 47, 48],
            "premolar": [14, 15, 24, 25, 34, 35, 44, 45],
            "canine": [13, 23, 33, 43],
            "central_upper_incisor": [11, 21],
            "other_incisor": [12, 22, 31, 32, 41, 42],
        },
    },
    "train": {
        "model": "yolo26l-seg.pt",
        "data": "data/tooth_yolo/yolo_dataset/data.yaml",
        "imgsz": 1536,
        "rect": True,
        "epochs": 100,
        "batch": 4,
        "device": 0,
        "workers": 8,
        "seed": 42,
        "plots": True,
        "cache": False,
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "auto",
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "patience": 30,
        "amp": True,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "mask_ratio": 4,
        "overlap_mask": True,
    },
    "augment": {
        "degrees": 5,
        "translate": 0.03,
        "scale": 0.15,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.0,
    },
    "mask_to_polygon": {
        "epsilon_px": 1.0,
        "min_area_px": 20,
        "morph_close_kernel": 0,
        "multi_contour_policy": "largest",
        "unknown_color_policy": "error",
    },
    "artifacts": {"best_weights": None},
    "evaluate": {
        "enabled": True,
        "split": "val",
        "weights": None,
        "boundary_width_px": 3,
        "conf": 0.25,
        "iou": 0.7,
        "report_path": "runs/tooth_yolo/eval/report.json",
        "save_overlay_samples": True,
        "overlay_sample_count": 50,
        "overlay_dir": "runs/tooth_yolo/eval/overlays",
    },
    "predict": {
        "weights": None,
        "images": "data/tooth_yolo/inference_images",
        "out_dir": "runs/tooth_yolo/predict",
        "imgsz": 1536,
        "conf": 0.25,
        "iou": 0.7,
        "device": 0,
        "batch": 1,
        "instance_filter": {
            "enabled": True,
            "mask_nms_iou": 0.8,
            "min_visible_pixels": 32,
            "min_retained_fraction": 0.01,
        },
        "save_overlay": False,
        "overlay_sample_count": None,
    },
    "fdi_assignment": {
        "enabled": False,
        "method": "sequence_dp",
        "mask_nms_iou": 0.8,
        "min_mask_area": 50,
    },
}


REPLACE_ON_OVERRIDE = {
    ("classes", "names"),
    ("classes", "fdi_map"),
}


def deep_merge(base: dict[str, Any], override: dict[str, Any], path: tuple[str, ...] = ()) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        child_path = (*path, str(key))
        if child_path in REPLACE_ON_OVERRIDE:
            out[key] = deepcopy(value)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value, child_path)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return deep_merge(DEFAULT_CONFIG, raw)


def ensure_config(config_or_path: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(config_or_path, dict):
        return config_or_path
    return load_config(config_or_path)


def save_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def resolve_weights(config: dict[str, Any], section: str) -> Path:
    section_weights = config.get(section, {}).get("weights")
    artifact_weights = config.get("artifacts", {}).get("best_weights")
    if section_weights:
        return Path(section_weights).resolve()
    if artifact_weights:
        return Path(artifact_weights).resolve()
    latest = latest_ultralytics_segment_train_weights()
    if latest is not None:
        return latest
    return Path("runs/segment/train/weights/best.pt").resolve()


def train_args(config: dict[str, Any]) -> dict[str, Any]:
    args = dict(config.get("train", {}))
    args.update(dict(config.get("augment", {})))
    args.pop("model", None)
    # Local orchestration control consumed by tooth_yolo.train, not Ultralytics.
    args.pop("max_train_batches", None)
    args = {key: value for key, value in args.items() if value is not None}
    if args.get("data"):
        args["data"] = str(Path(str(args["data"])).resolve())
    return args


def latest_ultralytics_segment_train_weights() -> Path | None:
    candidates = sorted(
        Path("runs/segment").glob("train*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0].resolve() if candidates else None
