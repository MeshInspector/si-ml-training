from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

from .config import ensure_config, resolve_weights
from .annotations import normalize_class_names
from .predict import result_to_detections
from .visualize import draw_overlay, binary_boundary

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def run(config_path: str | Path | dict[str, Any]) -> dict[str, Any]:
    config = ensure_config(config_path)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Install ultralytics to evaluate YOLO models: pip install ultralytics"
        ) from exc
    weights = resolve_weights(config, "evaluate")
    if not weights.exists():
        raise FileNotFoundError(f"Evaluation weights not found: {weights}")
    eval_cfg = config["evaluate"]
    image_files, missing_images = _evaluation_image_selection(config)
    split = eval_cfg.get("split", "val")
    if not image_files:
        raise ValueError(
            f"Evaluation split {split!r} has no images available "
            f"({missing_images} missing). Check the dataset paths and split."
        )
    if missing_images:
        print(f"Evaluation split {split!r}: skipping {missing_images} missing images")
    model = YOLO(str(weights))
    val_args = {
        "data": str(Path(config["train"]["data"]).resolve()),
        "split": split,
        "imgsz": config["train"].get("imgsz", 1536),
        "batch": config["train"].get("batch", 16),
        "device": config["train"].get("device", 0),
        "plots": True,
    }
    train_project = config.get("train", {}).get("project")
    if train_project:
        val_args.update(
            {
                "project": str(Path(str(train_project)).resolve()),
                "name": "val",
                "exist_ok": True,
            }
        )
    metrics = model.val(**val_args)
    custom = compute_custom_segmentation_metrics(model, config, image_files=image_files)
    report = {
        "weights": str(weights),
        "split": split,
        "image_count": len(image_files),
        "missing_image_count": missing_images,
        "ultralytics_results": _metrics_to_dict(metrics),
        "per_class_iou": custom["per_class_iou"],
        "boundary_iou": custom["boundary_iou"],
        "saved_overlay_samples": custom["saved_overlay_samples"],
        "note": "FDI metrics are reserved for phase-2 evaluation.",
    }
    report_path = Path(eval_cfg["report_path"]).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluation_image_files(config: dict[str, Any]) -> list[Path]:
    image_files, _ = _evaluation_image_selection(config)
    return image_files


def _evaluation_image_selection(config: dict[str, Any]) -> tuple[list[Path], int]:
    eval_cfg = config["evaluate"]
    data_yaml = Path(config["train"]["data"]).resolve()
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    dataset_root = Path(payload.get("path", data_yaml.parent))
    split_key = eval_cfg.get("split", "val")
    split_rel = payload.get(split_key, f"images/{split_key}")
    source = Path(split_rel)
    if not source.is_absolute():
        source = dataset_root / source
    if not source.exists():
        return [], 0
    if source.is_file():
        image_files: list[Path] = []
        missing_images = 0
        for raw_line in source.read_text(encoding="utf-8").splitlines():
            value = raw_line.strip()
            if not value:
                continue
            image_path = Path(value)
            if value.startswith("./"):
                image_path = source.parent / value[2:]
            elif not image_path.is_absolute():
                image_path = Path.cwd() / image_path
            # Keep the image's dataset path so label lookup stays beside the list's images tree.
            image_path = Path(os.path.abspath(image_path))
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not image_path.is_file():
                missing_images += 1
                continue
            image_files.append(image_path)
        if len(image_files) != len(set(image_files)):
            raise ValueError(f"Evaluation image list contains duplicates: {source}")
        return sorted(image_files), missing_images

    images = [p for p in sorted(source.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]
    existing = [p for p in images if p.is_file()]
    return existing, len(images) - len(existing)


def compute_custom_segmentation_metrics(
    model: Any,
    config: dict[str, Any],
    *,
    image_files: list[Path] | None = None,
) -> dict[str, Any]:
    eval_cfg = config["evaluate"]
    if image_files is None:
        image_files = evaluation_image_files(config)
    if not image_files:
        return {"per_class_iou": {}, "boundary_iou": None, "saved_overlay_samples": 0}

    class_names = normalize_class_names(config["classes"]["names"])
    class_ids = sorted(class_names)
    intersections = {class_id: 0 for class_id in class_ids}
    unions = {class_id: 0 for class_id in class_ids}
    boundary_intersections = {class_id: 0 for class_id in class_ids}
    boundary_unions = {class_id: 0 for class_id in class_ids}
    overlay_dir = Path(eval_cfg["overlay_dir"])
    overlay_limit = eval_cfg.get("overlay_sample_count")
    if eval_cfg.get("save_overlay_samples", False):
        if overlay_dir.exists():
            shutil.rmtree(overlay_dir)
        overlay_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for image_path in image_files:
        results = model.predict(
            source=str(image_path),
            imgsz=config["train"].get("imgsz", 1536),
            conf=eval_cfg.get("conf", 0.25),
            iou=eval_cfg.get("iou", 0.7),
            device=config["train"].get("device", 0),
            save=False,
            verbose=False,
        )
        if not results:
            continue
        detections = result_to_detections(results[0], class_names)
        width, height = Image.open(image_path).size
        label_path = _label_path_for_image(image_path)
        gt_masks = _load_yolo_label_masks(label_path, width, height, class_ids)
        pred_masks = _detections_to_masks(detections, width, height, class_ids)

        for class_id in class_ids:
            gt = gt_masks[class_id]
            pred = pred_masks[class_id]
            intersections[class_id] += int(np.logical_and(gt, pred).sum())
            unions[class_id] += int(np.logical_or(gt, pred).sum())
            gt_b = binary_boundary(gt, int(eval_cfg.get("boundary_width_px", 3)))
            pred_b = binary_boundary(pred, int(eval_cfg.get("boundary_width_px", 3)))
            boundary_intersections[class_id] += int(np.logical_and(gt_b, pred_b).sum())
            boundary_unions[class_id] += int(np.logical_or(gt_b, pred_b).sum())

        if eval_cfg.get("save_overlay_samples", False) and _within_limit(
            saved, overlay_limit
        ):
            draw_overlay(
                image_path,
                detections,
                overlay_dir / f"{image_path.stem}_overlay.png",
                draw_boxes=False,
                draw_labels=True,
            )
            saved += 1

    per_class_iou = {
        class_names[class_id]: _safe_iou(intersections[class_id], unions[class_id])
        for class_id in class_ids
    }
    boundary_values = [
        _safe_iou(boundary_intersections[class_id], boundary_unions[class_id])
        for class_id in class_ids
        if boundary_unions[class_id] > 0
    ]
    boundary_iou = float(np.mean(boundary_values)) if boundary_values else None
    return {
        "per_class_iou": per_class_iou,
        "boundary_iou": boundary_iou,
        "saved_overlay_samples": saved,
    }


def _label_path_for_image(image_path: Path) -> Path:
    try:
        from ultralytics.data.utils import img2label_paths
    except ImportError as exc:
        raise RuntimeError(
            "Install ultralytics to resolve YOLO label paths: pip install ultralytics"
        ) from exc
    return Path(img2label_paths([str(image_path)])[0])


def _load_yolo_label_masks(
    label_path: Path, width: int, height: int, class_ids: list[int]
) -> dict[int, np.ndarray]:
    masks = {class_id: np.zeros((height, width), dtype=bool) for class_id in class_ids}
    if not label_path.exists():
        return masks
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        class_id = int(float(parts[0]))
        if class_id not in masks:
            continue
        coords = [float(x) for x in parts[1:]]
        points = [
            (coords[i] * width, coords[i + 1] * height)
            for i in range(0, len(coords) - 1, 2)
        ]
        masks[class_id] |= _polygon_to_mask(points, width, height)
    return masks


def _detections_to_masks(
    detections: list[dict[str, Any]], width: int, height: int, class_ids: list[int]
) -> dict[int, np.ndarray]:
    masks = {class_id: np.zeros((height, width), dtype=bool) for class_id in class_ids}
    for det in detections:
        class_id = int(det.get("class_id", -1))
        if class_id not in masks:
            continue
        polygons = det.get("mask_polygon") or []
        for poly in polygons:
            masks[class_id] |= _polygon_to_mask(poly, width, height)
    return masks


def _polygon_to_mask(points: list[Any], width: int, height: int) -> np.ndarray:
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon([(float(x), float(y)) for x, y in points], fill=1)
    return np.asarray(mask, dtype=bool)


def _safe_iou(intersection: int, union: int) -> float | None:
    if union <= 0:
        return None
    return float(intersection / union)


def _within_limit(count: int, limit: Any) -> bool:
    if limit is None:
        return True
    return int(limit) > 0 and count < int(limit)


def _metrics_to_dict(metrics: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr in ("box", "seg"):
        obj = getattr(metrics, attr, None)
        if obj is None:
            continue
        for key in ("map", "map50", "map75"):
            if hasattr(obj, key):
                value = getattr(obj, key)
                try:
                    out[f"{attr}_{key}"] = float(value)
                except (TypeError, ValueError):
                    out[f"{attr}_{key}"] = str(value)
    return out
