from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont

from .visualize import COLORS


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def visualize_yolo_dataset(
    *,
    dataset: str | Path,
    split: str,
    out_dir: str | Path | None = None,
    limit: int | None = 50,
    alpha: float = 0.35,
    line_width: int = 2,
    show_labels: bool = True,
) -> dict[str, Any]:
    dataset_path = Path(dataset)
    images_dir = dataset_path / "images" / split
    labels_dir = dataset_path / "labels" / split
    if not images_dir.exists():
        raise FileNotFoundError(f"Images split folder does not exist: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels split folder does not exist: {labels_dir}")

    output_dir = Path(out_dir) if out_dir is not None else dataset_path / "visualized" / split
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names(dataset_path)
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    selected = image_paths if limit is None else image_paths[: max(0, int(limit))]

    saved = 0
    missing_labels: list[str] = []
    for image_path in selected:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(image_path.name)
        draw_yolo_label_overlay(
            image_path=image_path,
            label_path=label_path,
            out_path=output_dir / f"{image_path.stem}_labels.png",
            class_names=class_names,
            alpha=alpha,
            line_width=line_width,
            show_labels=show_labels,
        )
        saved += 1

    return {
        "dataset": str(dataset_path),
        "split": split,
        "images_found": len(image_paths),
        "saved": saved,
        "out_dir": str(output_dir),
        "missing_labels": missing_labels,
    }


def load_class_names(dataset_path: Path) -> dict[int, str]:
    data_yaml = dataset_path / "data.yaml"
    if not data_yaml.exists():
        return {}
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    raw_names = payload.get("names", {})
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    return {}


def draw_yolo_label_overlay(
    *,
    image_path: str | Path,
    label_path: str | Path,
    out_path: str | Path,
    class_names: dict[int, str],
    alpha: float = 0.35,
    line_width: int = 2,
    show_labels: bool = True,
) -> None:
    base = Image.open(image_path).convert("RGB")
    width, height = base.size
    polygons = read_yolo_polygons(label_path, width=width, height=height)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    for index, item in enumerate(polygons):
        class_id = int(item["class_id"])
        points = item["points"]
        if len(points) < 3:
            continue
        color = COLORS[class_id % len(COLORS)]
        draw.polygon(points, fill=(*color, int(255 * alpha)))
        draw.line(points + [points[0]], fill=(*color, 255), width=line_width)
        if show_labels:
            label = class_names.get(class_id, str(class_id))
            x, y = min(points, key=lambda p: (p[1], p[0]))
            draw_label(draw, label, x, y, color, font)

    result = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(out_path)


def read_yolo_polygons(label_path: str | Path, *, width: int, height: int) -> list[dict[str, Any]]:
    path = Path(label_path)
    if not path.exists():
        return []
    polygons: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            raise ValueError(f"{path}:{line_number}: YOLO-seg line must contain class_id and at least 3 points")
        if (len(parts) - 1) % 2 != 0:
            raise ValueError(f"{path}:{line_number}: polygon coordinate count must be even")
        class_id = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
        points = [
            (clamp01(coords[i]) * width, clamp01(coords[i + 1]) * height)
            for i in range(0, len(coords), 2)
        ]
        polygons.append({"class_id": class_id, "points": points})
    return polygons


def draw_label(
    draw: ImageDraw.ImageDraw,
    label: str,
    x: float,
    y: float,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    x = max(0.0, float(x))
    y = max(0.0, float(y) - 12.0)
    try:
        bbox = draw.textbbox((x, y), label, font=font)
    except AttributeError:
        text_w, text_h = draw.textsize(label, font=font)
        bbox = (x, y, x + text_w, y + text_h)
    pad = 2
    bg = (max(0, color[0] - 40), max(0, color[1] - 40), max(0, color[2] - 40), 220)
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=bg,
    )
    draw.text((x, y), label, fill=(255, 255, 255, 255), font=font)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
