from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from .checkpoint_evaluation import (
    _expand_models,
    _expand_suites,
    _load_classes,
    _load_suite_records,
)
from .inference_calibration import (
    AggregateMetrics,
    SweepPoint,
    compose_predictions,
    evaluate_instances,
    load_yolo_instances,
)
from .multiview_evaluation import _chunks, _pair_results_with_records
from .predict import result_to_production_candidates, scaled_result_masks


def run_postprocessing_sweep(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    output = Path(config["output_root"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    evaluation = config.get("evaluation") or {}
    models = _expand_models(config.get("models") or [], set())
    suites = _expand_suites(config.get("suites") or [], set())
    points = _sweep_points(evaluation)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to run postprocessing sweep") from exc

    overall_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    for model_cfg in models:
        model_id = model_cfg["id"]
        print(f"[postprocess-sweep] loading {model_id}: {model_cfg['weights']}", flush=True)
        model = YOLO(model_cfg["weights"])
        combined: dict[tuple[float, int, float | None, str], AggregateMetrics] = {}
        for suite in suites:
            classes = _load_classes(Path(suite["data"]))
            records = _load_suite_records(suite["records"], Path(suite["data"]))
            metrics = _evaluate_suite(model, records, classes, points, evaluation)
            domain = ",".join(suite["domains"])
            for point, aggregate in metrics.items():
                common = _point_fields(model_id, suite["id"], domain, point)
                overall_rows.append({**common, **_summary(aggregate)})
                for class_id, class_name in sorted(classes.items()):
                    class_rows.append(
                        {**common, **aggregate.class_summary(class_id), "class_name": class_name}
                    )
                key = (*point, domain)
                combined.setdefault(key, AggregateMetrics())
                _merge_aggregate(combined[key], aggregate)
                combined_key = (*point, "combined")
                combined.setdefault(combined_key, AggregateMetrics())
                _merge_aggregate(combined[combined_key], aggregate)
            print(
                f"[postprocess-sweep] {model_id} / {suite['id']} complete "
                f"({len(records)} images, {len(points)} points)",
                flush=True,
            )

        for (*point_values, domain), aggregate in combined.items():
            point = tuple(point_values)
            overall_rows.append(
                {
                    **_point_fields(model_id, "physical_all", domain, point),
                    **_summary(aggregate),
                }
            )

    _write_csv(output / "postprocessing_sweep.csv", overall_rows)
    _write_csv(output / "postprocessing_per_class.csv", class_rows)
    ranking = _rank_physical(overall_rows, evaluation)
    _write_csv(output / "ranking.csv", ranking)
    recommendation = ranking[0] if ranking else None
    summary = {
        "config_path": str(config_path),
        "output_root": str(output),
        "models": [model["id"] for model in models],
        "suites": [suite["id"] for suite in suites],
        "sweep_points": len(points),
        "recommendation": recommendation,
    }
    (output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _sweep_points(evaluation: dict[str, Any]) -> list[tuple[float, int, float | None]]:
    confidences = [float(value) for value in evaluation["confidence_sweep"]]
    pixels = [int(value) for value in evaluation["min_visible_pixels_sweep"]]
    raw_molar = evaluation.get("molar_confidence_sweep", ["same"])
    points: set[tuple[float, int, float | None]] = set()
    for confidence in confidences:
        for min_pixels in pixels:
            for value in raw_molar:
                molar = None if str(value).lower() == "same" else float(value)
                points.add((confidence, min_pixels, molar))
    if any(not 0 < confidence < 1 for confidence, _, _ in points):
        raise ValueError("confidence values must be in (0, 1)")
    if any(min_pixels < 1 for _, min_pixels, _ in points):
        raise ValueError("min_visible_pixels values must be positive")
    if any(molar is not None and not 0 < molar < 1 for _, _, molar in points):
        raise ValueError("molar confidence values must be in (0, 1)")
    return sorted(points, key=lambda point: (point[0], point[1], -1 if point[2] is None else point[2]))


def _evaluate_suite(
    model: Any,
    records: list[dict[str, Any]],
    classes: dict[int, str],
    points: list[tuple[float, int, float | None]],
    evaluation: dict[str, Any],
) -> dict[tuple[float, int, float | None], AggregateMetrics]:
    metrics = {point: AggregateMetrics() for point in points}
    prediction_batch = int(evaluation.get("prediction_batch", 24))
    minimum_confidence = min(
        min(confidence, molar if molar is not None else confidence)
        for confidence, _pixels, molar in points
    )
    for record_batch in _chunks(records, prediction_batch):
        results = model.predict(
            source=[str(record["image_path"]) for record in record_batch],
            imgsz=int(evaluation.get("imgsz", 1024)),
            conf=minimum_confidence,
            iou=float(evaluation.get("bbox_nms_iou", 0.7)),
            device=evaluation.get("device", 0),
            batch=prediction_batch,
            rect=False,
            retina_masks=True,
            agnostic_nms=False,
            max_det=int(evaluation.get("max_det", 300)),
            stream=True,
            save=False,
            verbose=False,
        )
        for result, record in _pair_results_with_records(results, record_batch):
            height, width = (int(value) for value in result.orig_shape)
            candidates = result_to_production_candidates(result, classes)
            masks = scaled_result_masks(result)
            ground_truth = load_yolo_instances(Path(record["label_path"]), width, height)
            for point in points:
                confidence, min_pixels, molar_confidence = point
                active = [
                    candidate
                    for candidate in candidates
                    if float(candidate["confidence"])
                    >= (molar_confidence if candidate["class_id"] == 0 and molar_confidence is not None else confidence)
                ]
                predictions = compose_predictions(
                    active,
                    masks,
                    (height, width),
                    SweepPoint(
                        conf=0.0,
                        bbox_nms_iou=float(evaluation.get("bbox_nms_iou", 0.7)),
                        mask_nms_iou=float(evaluation.get("mask_nms_iou", 0.8)),
                    ),
                    {
                        "instance_filter": {
                            "min_visible_pixels": min_pixels,
                            "min_retained_fraction": float(evaluation.get("min_retained_fraction", 0.01)),
                        }
                    },
                )
                row = evaluate_instances(
                    predictions,
                    ground_truth,
                    patient_id=str(record["patient_id"]),
                    jaw=str(record["jaw"]),
                    file_name=Path(record["image_path"]).name,
                    match_iou=float(evaluation.get("match_iou", 0.5)),
                    localization_iou=float(evaluation.get("localization_iou", 0.1)),
                )
                aggregate = metrics[point]
                aggregate.add(row, keep_image=False)
                current = int(getattr(aggregate, "class_agnostic_exact_images", 0))
                if row.fn - row.wrong_class == 0 and row.fp - row.wrong_class == 0:
                    current += 1
                setattr(aggregate, "class_agnostic_exact_images", current)
    return metrics


def _summary(aggregate: AggregateMetrics) -> dict[str, Any]:
    summary = aggregate.summary()
    missing = aggregate.fn - aggregate.wrong_class
    extra = aggregate.fp - aggregate.wrong_class
    summary.update(
        {
            "missing_instances": missing,
            "extra_instances": extra,
            "misclassified_matches": aggregate.wrong_class,
            "class_agnostic_exact_rate": (
                int(getattr(aggregate, "class_agnostic_exact_images", 0)) / aggregate.images
                if aggregate.images
                else 1.0
            ),
        }
    )
    return summary


def _point_fields(
    model_id: str,
    suite_id: str,
    domain: str,
    point: tuple[float, int, float | None],
) -> dict[str, Any]:
    confidence, min_pixels, molar_confidence = point
    return {
        "model_id": model_id,
        "suite_id": suite_id,
        "domain": domain,
        "confidence": confidence,
        "min_visible_pixels": min_pixels,
        "molar_confidence": "same" if molar_confidence is None else molar_confidence,
    }


def _merge_aggregate(target: AggregateMetrics, source: AggregateMetrics) -> None:
    target.images += source.images
    target.tp += source.tp
    target.fp += source.fp
    target.fn += source.fn
    target.wrong_class += source.wrong_class
    target.exact_images += source.exact_images
    target.images_with_fp += source.images_with_fp
    target.images_with_fn += source.images_with_fn
    target.images_with_error += source.images_with_error
    target.max_fp = max(target.max_fp, source.max_fp)
    target.fp_values.extend(source.fp_values)
    target.matched_iou_sum += source.matched_iou_sum
    target.matched_iou_count += source.matched_iou_count
    target.per_class_tp.update(source.per_class_tp)
    target.per_class_fp.update(source.per_class_fp)
    target.per_class_fn.update(source.per_class_fn)
    target.error_reasons.update(source.error_reasons)
    setattr(
        target,
        "class_agnostic_exact_images",
        int(getattr(target, "class_agnostic_exact_images", 0))
        + int(getattr(source, "class_agnostic_exact_images", 0)),
    )


def _rank_physical(rows: list[dict[str, Any]], evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    physical = [row for row in rows if row["suite_id"] == "physical_all"]
    max_extra_growth = float(evaluation.get("max_extra_growth", 0.10))
    baseline_by_domain = {
        str(row["domain"]): row
        for row in physical
        if row["confidence"] == 0.25
        and row["min_visible_pixels"] == 32
        and row["molar_confidence"] == "same"
    }
    by_point = {
        (
            float(row["confidence"]),
            int(row["min_visible_pixels"]),
            str(row["molar_confidence"]),
            str(row["domain"]),
        ): row
        for row in physical
    }
    ranked = []
    for row in physical:
        if row["domain"] != "combined":
            continue
        point = (
            float(row["confidence"]),
            int(row["min_visible_pixels"]),
            str(row["molar_confidence"]),
        )
        detail: dict[str, Any] = {}
        passes = True
        for domain in ("reference", "secondary"):
            domain_row = by_point.get((*point, domain))
            reference = baseline_by_domain.get(domain)
            if domain_row is None or reference is None:
                raise ValueError(f"Missing {domain} physical aggregate for sweep point {point}")
            allowed = int(round(int(reference["extra_instances"]) * (1.0 + max_extra_growth)))
            domain_passes = int(domain_row["extra_instances"]) <= allowed
            passes &= domain_passes
            detail.update(
                {
                    f"{domain}_missing_instances": domain_row["missing_instances"],
                    f"{domain}_extra_instances": domain_row["extra_instances"],
                    f"{domain}_max_extra_allowed": allowed,
                    f"{domain}_passes_fp_guardrail": domain_passes,
                    f"{domain}_class_agnostic_exact_rate": domain_row["class_agnostic_exact_rate"],
                }
            )
        ranked.append({**row, **detail, "passes_fp_guardrail": passes})
    ranked.sort(
        key=lambda row: (
            not row["passes_fp_guardrail"],
            int(row["missing_instances"]),
            int(row["extra_instances"]),
            -float(row["class_agnostic_exact_rate"]),
            -float(row["matched_instance_iou"]),
            int(row["misclassified_matches"]),
        )
    )
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
