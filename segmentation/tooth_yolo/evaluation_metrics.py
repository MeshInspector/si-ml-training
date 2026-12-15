from __future__ import annotations

from typing import Any


SEGMENTATION_METRIC_NAMES = (
    "box_precision",
    "box_recall",
    "box_map50",
    "box_map50_95",
    "mask_precision",
    "mask_recall",
    "mask_map50",
    "mask_map50_95",
)


def official_segmentation_metrics(
    metrics: Any, class_names: dict[int, str]
) -> dict[str, Any]:
    mean = _metric_values(metrics.mean_results())
    per_class = {
        class_name: {name: None for name in SEGMENTATION_METRIC_NAMES}
        for _, class_name in sorted(class_names.items())
    }
    raw_indices = getattr(metrics, "ap_class_index", None)
    if raw_indices is None:
        raise ValueError("Ultralytics metrics do not expose ap_class_index")

    indices = raw_indices.tolist() if hasattr(raw_indices, "tolist") else list(raw_indices)
    for position, raw_class_id in enumerate(indices):
        class_id = int(raw_class_id)
        if class_id not in class_names:
            raise ValueError(f"Ultralytics returned unknown class ID {class_id}")
        per_class[class_names[class_id]] = _metric_values(metrics.class_result(position))
    return {"overall": mean, "per_class": per_class}


def _metric_values(values: Any) -> dict[str, float]:
    converted = [float(value) for value in values]
    if len(converted) != len(SEGMENTATION_METRIC_NAMES):
        raise ValueError(
            f"Expected {len(SEGMENTATION_METRIC_NAMES)} segmentation metrics, "
            f"got {len(converted)}"
        )
    return dict(zip(SEGMENTATION_METRIC_NAMES, converted, strict=True))
