from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = [
    (239, 83, 80),
    (66, 165, 245),
    (102, 187, 106),
    (255, 202, 40),
    (171, 71, 188),
    (38, 198, 218),
    (255, 112, 67),
]

DEFAULT_LABEL_FONT_SIZE = 22


def draw_overlay(
    image_path: str | Path,
    detections: list[dict[str, Any]],
    out_path: str | Path,
    *,
    alpha: float = 0.25,
    draw_boxes: bool = True,
    draw_labels: bool = True,
    label_font_size: int = DEFAULT_LABEL_FONT_SIZE,
) -> None:
    base = Image.open(image_path).convert("RGB")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_label_font(label_font_size)

    for idx, det in enumerate(detections):
        color = COLORS[idx % len(COLORS)]
        polygons = det.get("mask_polygon") or []
        if polygons and polygons and isinstance(polygons[0][0], (int, float)):
            polygons = [polygons]
        for poly in polygons:
            points = [(float(x), float(y)) for x, y in poly]
            if len(points) >= 3:
                fill = (*color, int(255 * alpha))
                draw.polygon(points, fill=fill)
                draw.line(points + [points[0]], fill=(*color, 255), width=2)
        bbox = det.get("bbox")
        if draw_boxes and bbox and len(bbox) == 4:
            draw.rectangle([float(x) for x in bbox], outline=(*color, 255), width=2)
        if draw_labels and bbox and len(bbox) == 4:
            label = det.get("coarse_class") or str(det.get("class_id", ""))
            if det.get("confidence") is not None:
                label = f"{label} {float(det['confidence']):.2f}"
            draw_label(draw, label, float(bbox[0]), float(bbox[1]), color, font)

    result = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(out_path)


def load_label_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_label(
    draw: ImageDraw.ImageDraw,
    label: str,
    x: float,
    y: float,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    x = max(0.0, x)
    y = max(0.0, y)
    try:
        bbox = draw.textbbox((x, y), label, font=font)
    except AttributeError:
        text_w, text_h = draw.textsize(label, font=font)
        bbox = (x, y, x + text_w, y + text_h)
    pad = 4
    bg = (max(0, color[0] - 50), max(0, color[1] - 50), max(0, color[2] - 50), 230)
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=bg,
    )
    draw.text((x, y), label, fill=(255, 255, 255, 255), font=font)


def binary_boundary(mask: np.ndarray, width: int) -> np.ndarray:
    mask = mask.astype(bool)
    if width <= 0:
        return mask
    padded = np.pad(mask, width, mode="constant", constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    h, w = mask.shape
    for dy in range(2 * width + 1):
        for dx in range(2 * width + 1):
            eroded &= padded[dy : dy + h, dx : dx + w]
    return mask & ~eroded
