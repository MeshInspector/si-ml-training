from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .annotations import normalize_class_names
from .config import ensure_config, resolve_weights
from .image_io import convert_to_rgb
from .visualize import draw_overlay


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BACKGROUND_RGB = (0, 0, 0)
INSTANCE_PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (210, 245, 60), (250, 190, 190), (0, 128, 128), (230, 190, 255),
    (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
    (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
    (255, 99, 132), (54, 162, 235), (255, 206, 86), (75, 192, 192),
    (153, 102, 255), (255, 159, 64), (46, 204, 113), (231, 76, 60),
    (52, 152, 219), (241, 196, 15), (155, 89, 182), (26, 188, 156),
    (211, 84, 0), (44, 62, 80), (127, 140, 141), (39, 174, 96),
    (192, 57, 43), (41, 128, 185), (142, 68, 173), (22, 160, 133),
    (243, 156, 18), (149, 165, 166), (100, 30, 22), (21, 67, 96),
    (74, 35, 90), (14, 98, 81), (125, 102, 8), (81, 46, 95),
    (11, 83, 69), (120, 66, 18), (36, 113, 163), (125, 60, 152),
    (17, 122, 101), (183, 149, 11), (123, 36, 28), (40, 116, 166),
    (108, 52, 131), (19, 141, 117), (212, 172, 13), (146, 43, 33),
    (33, 97, 140), (91, 44, 111), (15, 120, 100), (186, 74, 0),
]
DEFAULT_INSTANCE_FILTER = {
    "enabled": True,
    "mask_nms_iou": 0.8,
    "min_visible_pixels": 32,
    "min_retained_fraction": 0.01,
}


def run(config_path: str | Path | dict[str, Any]) -> list[dict[str, Any]]:
    config = ensure_config(config_path)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to run prediction: pip install ultralytics") from exc

    weights = resolve_weights(config, "predict")
    if not weights.exists():
        raise FileNotFoundError(f"Prediction weights not found: {weights}")
    pred_cfg = config["predict"]
    instance_filter = validate_instance_filter(pred_cfg.get("instance_filter"))
    out_dir = Path(pred_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_predict_outputs(out_dir)
    model = YOLO(str(weights))
    class_names = normalize_class_names(config["classes"]["names"])
    outputs: list[dict[str, Any]] = []
    overlay_limit = pred_cfg.get("overlay_sample_count")
    overlay_count = 0
    batch = int(pred_cfg.get("batch", 1))
    if batch < 1:
        raise ValueError(f"predict.batch must be >= 1, got {batch}")

    with tempfile.TemporaryDirectory(prefix="tooth_yolo_predict_") as tmp:
        source, source_map = prepare_prediction_source(
            pred_cfg["images"],
            Path(tmp) / "input",
            config["input"],
        )
        results = model.predict(
            source=str(source),
            imgsz=pred_cfg.get("imgsz", 1024),
            conf=pred_cfg.get("conf", 0.25),
            iou=pred_cfg.get("iou", 0.7),
            device=pred_cfg.get("device", 0),
            batch=batch,
            stream=True,
            save=False,
            verbose=False,
        )

        for result in results:
            image_path = Path(result.path)
            original_path = source_map.get(image_path.resolve(), image_path)
            output_id = original_path.stem
            payload, retained_indices = save_production_prediction(
                result,
                class_names,
                out_dir=out_dir,
                output_id=output_id,
                file_name=original_path.name,
                instance_filter=instance_filter,
            )
            outputs.append(payload)
            (out_dir / "json").mkdir(parents=True, exist_ok=True)
            (out_dir / "json" / f"{output_id}.json").write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            if pred_cfg.get("save_overlay", True) and _within_limit(overlay_count, overlay_limit):
                all_detections = result_to_detections(result, class_names)
                detections = [all_detections[index] for index in retained_indices]
                draw_overlay(
                    image_path,
                    detections,
                    out_dir / "overlays" / f"{output_id}_overlay.png",
                    draw_boxes=False,
                    draw_labels=True,
                )
                overlay_count += 1
    return outputs


def prepare_prediction_source(
    source: str | Path,
    out_dir: str | Path,
    input_config: dict[str, Any],
) -> tuple[Path, dict[Path, Path]]:
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Prediction image source not found: {source_path}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    source_map: dict[Path, Path] = {}

    if source_path.is_file():
        if source_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported prediction image type: {source_path}")
        dst = out_path / source_path.name
        convert_to_rgb(source_path, dst, input_config)
        source_map[dst.resolve()] = source_path.resolve()
        return dst, source_map

    images = sorted(p for p in source_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No prediction images found in {source_path}")
    for image_path in images:
        dst = out_path / image_path.relative_to(source_path)
        convert_to_rgb(image_path, dst, input_config)
        source_map[dst.resolve()] = image_path.resolve()
    return out_path, source_map


def result_to_detections(result: Any, class_names: dict[int, str]) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    masks = result.masks
    if boxes is None:
        return detections
    xyxy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
    cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else []
    conf = boxes.conf.cpu().numpy() if boxes.conf is not None else []
    polygons = []
    if masks is not None and masks.xy is not None:
        polygons = masks.xy
    for i, box in enumerate(xyxy):
        class_id = int(cls[i]) if i < len(cls) else -1
        mask_poly = []
        if i < len(polygons):
            mask_poly = [[[float(x), float(y)] for x, y in polygons[i].tolist()]]
        detections.append(
            {
                "instance_id": i,
                "instance_value": i + 1,
                "class_id": class_id,
                "class_mask_value": class_id + 1 if class_id >= 0 else 0,
                "coarse_class": class_names.get(class_id, str(class_id)),
                "confidence": float(conf[i]) if i < len(conf) else None,
                "bbox": [float(x) for x in box.tolist()],
                "mask_polygon": mask_poly,
                "assigned_fdi": None,
                "status": "segmented",
            }
        )
    return detections


def save_production_prediction(
    result: Any,
    class_names: dict[int, str],
    *,
    out_dir: Path,
    output_id: str,
    file_name: str,
    instance_filter: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[int]]:
    height, width = result.orig_shape
    instance_mask = np.zeros((height, width, 3), dtype=np.uint8)
    candidates = result_to_production_candidates(result, class_names)
    scaled_masks = scaled_result_masks(result)

    visible_candidates: list[dict[str, Any]] = []
    if scaled_masks is not None and candidates:
        count = min(len(candidates), len(scaled_masks))
        candidates = candidates[:count]
        visible_candidates, winner_map = compose_instance_candidates(
            candidates,
            scaled_masks,
            (height, width),
            instance_filter,
        )
        for instance_id, candidate in enumerate(visible_candidates, start=1):
            candidate["instance_id"] = instance_id
            candidate["color"] = instance_color(instance_id)
            instance_mask[winner_map == int(candidate["index"])] = np.array(candidate["color"], dtype=np.uint8)

    instances = [
        {
            "instance_id": int(candidate["instance_id"]),
            "color": list(candidate["color"]),
            "class_id": int(candidate["class_id"]),
            "class_name": str(candidate["class_name"]),
            "confidence": float(candidate["confidence"]) if candidate["confidence"] is not None else None,
        }
        for candidate in sorted(candidates, key=lambda item: int(item.get("instance_id", 0)))
        if "instance_id" in candidate
    ]

    instance_mask_path = out_dir / "instance_masks" / f"{output_id}_instance_mask.png"
    instance_mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(instance_mask, mode="RGB").save(instance_mask_path)
    payload = {
        "file_name": file_name,
        "jaw": infer_jaw(file_name),
        "instance_mask": str(instance_mask_path.relative_to(out_dir)),
        "mask_encoding": {
            "background": list(BACKGROUND_RGB),
            "instance_pixel": "RGB color; see instances[].color",
        },
        "instances": instances,
    }
    return payload, [int(candidate["index"]) for candidate in visible_candidates]


def result_to_production_candidates(result: Any, class_names: dict[int, str]) -> list[dict[str, Any]]:
    boxes = result.boxes
    masks = result.masks
    if boxes is None or masks is None or masks.data is None:
        return []
    xyxy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
    cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else []
    conf = boxes.conf.cpu().numpy() if boxes.conf is not None else []
    candidates: list[dict[str, Any]] = []
    for index, box in enumerate(xyxy):
        class_id = int(cls[index]) if index < len(cls) else -1
        x1, _y1, x2, _y2 = [float(x) for x in box.tolist()]
        candidates.append(
            {
                "index": index,
                "center_x": (x1 + x2) / 2.0,
                "bbox": tuple(float(value) for value in box.tolist()),
                "class_id": class_id,
                "class_name": class_names.get(class_id, str(class_id)),
                "confidence": float(conf[index]) if index < len(conf) else None,
            }
        )
    ordered = sorted(candidates, key=lambda item: (item["center_x"], item["index"]))
    for left_rank, candidate in enumerate(ordered):
        candidate["left_rank"] = left_rank
    return candidates


def compose_instance_candidates(
    candidates: list[dict[str, Any]],
    masks: np.ndarray,
    shape: tuple[int, int],
    instance_filter: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Resolve duplicate/overlapping masks and return visible candidates in left-to-right order."""
    active = [candidate for candidate in candidates if masks[int(candidate["index"])].any()]
    filter_enabled = bool(instance_filter and instance_filter.get("enabled", False))

    if filter_enabled:
        active = _mask_nms(active, masks, float(instance_filter["mask_nms_iou"]))

    winner_map = _build_winner_map(active, masks, shape)
    retained: list[dict[str, Any]] = []
    for candidate in active:
        index = int(candidate["index"])
        visible_pixels = int(np.count_nonzero(winner_map == index))
        if visible_pixels == 0:
            continue
        if filter_enabled:
            original_pixels = int(np.count_nonzero(masks[index]))
            retained_fraction = visible_pixels / original_pixels
            if visible_pixels < int(instance_filter["min_visible_pixels"]):
                continue
            if retained_fraction < float(instance_filter["min_retained_fraction"]):
                continue
        retained.append(candidate)

    if len(retained) != len(active):
        winner_map = _build_winner_map(retained, masks, shape)
    retained.sort(key=lambda item: (int(item["left_rank"]), int(item["index"])))
    return retained, winner_map


def _mask_nms(
    candidates: list[dict[str, Any]],
    masks: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    ordered = sorted(
        candidates,
        key=lambda item: (-float(item["confidence"]), int(item["left_rank"]), int(item["index"])),
    )
    for candidate in ordered:
        duplicate = False
        for previous in kept:
            if not _bbox_intersects(candidate["bbox"], previous["bbox"]):
                continue
            if _mask_iou(
                masks[int(candidate["index"])],
                masks[int(previous["index"])],
            ) >= threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def _build_winner_map(
    candidates: list[dict[str, Any]],
    masks: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    winner_map = np.full(shape, -1, dtype=np.int32)
    ordered = sorted(
        candidates,
        key=lambda item: (float(item["confidence"]), int(item["left_rank"]), int(item["index"])),
    )
    for candidate in ordered:
        index = int(candidate["index"])
        winner_map[masks[index]] = index
    return winner_map


def _bbox_intersects(first: tuple[float, ...], second: tuple[float, ...]) -> bool:
    return max(first[0], second[0]) < min(first[2], second[2]) and max(first[1], second[1]) < min(
        first[3], second[3]
    )


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.count_nonzero(first & second))
    if intersection == 0:
        return 0.0
    union = int(np.count_nonzero(first | second))
    return intersection / union


def scaled_result_masks(result: Any) -> np.ndarray | None:
    masks = result.masks
    if masks is None or masks.data is None:
        return None
    height, width = result.orig_shape
    data = masks.data
    if data.ndim == 2:
        data = data[None, ...]
    if tuple(data.shape[-2:]) == (height, width):
        return data.detach().cpu().numpy() > 0.5

    from ultralytics.utils.ops import scale_masks

    scaled = scale_masks(data[:, None, :, :], (height, width), padding=True, mode="bilinear")
    return scaled[:, 0].detach().cpu().numpy() > 0.5


def instance_color(instance_id: int) -> tuple[int, int, int]:
    if instance_id <= len(INSTANCE_PALETTE):
        return INSTANCE_PALETTE[instance_id - 1]
    value = instance_id - len(INSTANCE_PALETTE)
    while True:
        color = (
            50 + (value * 73) % 206,
            50 + (value * 151) % 206,
            50 + (value * 199) % 206,
        )
        if color != BACKGROUND_RGB and color not in INSTANCE_PALETTE:
            return color
        value += 1


def infer_jaw(file_name: str) -> str | None:
    tokens = [token.lower() for token in Path(file_name).stem.replace("-", "_").split("_")]
    if "upper" in tokens:
        return "upper"
    if "lower" in tokens:
        return "lower"
    return None


def validate_instance_filter(value: Any) -> dict[str, Any]:
    settings = dict(DEFAULT_INSTANCE_FILTER)
    if value is not None:
        if not isinstance(value, dict):
            raise ValueError("predict.instance_filter must be a mapping")
        unknown = sorted(set(value) - set(settings))
        if unknown:
            raise ValueError(f"Unknown predict.instance_filter keys: {unknown}")
        settings.update(value)

    if not isinstance(settings["enabled"], bool):
        raise ValueError("predict.instance_filter.enabled must be true or false")
    mask_nms_iou = settings["mask_nms_iou"]
    if isinstance(mask_nms_iou, bool) or not isinstance(mask_nms_iou, (int, float)) or not 0 < mask_nms_iou <= 1:
        raise ValueError("predict.instance_filter.mask_nms_iou must be in (0, 1]")
    min_visible_pixels = settings["min_visible_pixels"]
    if isinstance(min_visible_pixels, bool) or not isinstance(min_visible_pixels, int) or min_visible_pixels < 1:
        raise ValueError("predict.instance_filter.min_visible_pixels must be >= 1")
    min_retained_fraction = settings["min_retained_fraction"]
    if (
        isinstance(min_retained_fraction, bool)
        or not isinstance(min_retained_fraction, (int, float))
        or not 0 <= min_retained_fraction <= 1
    ):
        raise ValueError("predict.instance_filter.min_retained_fraction must be in [0, 1]")
    return settings


def clean_predict_outputs(out_dir: Path) -> None:
    for name in ("json", "overlays", "class_masks", "instance_masks", "preprocessed_images"):
        path = out_dir / name
        if path.exists():
            shutil.rmtree(path)
    predictions = out_dir / "predictions.json"
    if predictions.exists():
        predictions.unlink()


def _within_limit(count: int, limit: Any) -> bool:
    if limit is None:
        return True
    return int(limit) > 0 and count < int(limit)
