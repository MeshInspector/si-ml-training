from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from .predict import (
    _build_winner_map,
    _mask_nms,
    result_to_production_candidates,
    scaled_result_masks,
)

CLASS_NAMES = {
    0: "molar",
    1: "premolar",
    2: "canine",
    3: "upper_central_incisor",
    4: "upper_lateral_incisor",
    5: "lower_incisor",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SweepPoint:
    conf: float
    bbox_nms_iou: float
    mask_nms_iou: float | None
    phase: str = "coarse"

    @property
    def key(self) -> str:
        mask = (
            "disabled" if self.mask_nms_iou is None else format_float(self.mask_nms_iou)
        )
        return (
            f"{self.phase}:conf={format_float(self.conf)}:"
            f"bbox={format_float(self.bbox_nms_iou)}:mask={mask}"
        )


@dataclass(frozen=True)
class GroundTruthInstance:
    class_id: int
    mask: np.ndarray


@dataclass(frozen=True)
class PredictionInstance:
    class_id: int
    confidence: float
    mask: np.ndarray
    source_index: int


@dataclass
class ImageMetrics:
    patient_id: str
    jaw: str
    file_name: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    wrong_class: int = 0
    matched_iou_sum: float = 0.0
    matched_iou_count: int = 0
    per_class_tp: Counter[int] = field(default_factory=Counter)
    per_class_fp: Counter[int] = field(default_factory=Counter)
    per_class_fn: Counter[int] = field(default_factory=Counter)
    error_reasons: Counter[str] = field(default_factory=Counter)

    @property
    def exact(self) -> bool:
        return self.fp == 0 and self.fn == 0 and self.wrong_class == 0


@dataclass
class AggregateMetrics:
    images: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    wrong_class: int = 0
    exact_images: int = 0
    images_with_fp: int = 0
    images_with_fn: int = 0
    images_with_error: int = 0
    max_fp: int = 0
    fp_values: list[int] = field(default_factory=list)
    matched_iou_sum: float = 0.0
    matched_iou_count: int = 0
    per_class_tp: Counter[int] = field(default_factory=Counter)
    per_class_fp: Counter[int] = field(default_factory=Counter)
    per_class_fn: Counter[int] = field(default_factory=Counter)
    error_reasons: Counter[str] = field(default_factory=Counter)
    image_rows: list[ImageMetrics] = field(default_factory=list)

    def add(self, value: ImageMetrics, *, keep_image: bool = True) -> None:
        self.images += 1
        self.tp += value.tp
        self.fp += value.fp
        self.fn += value.fn
        self.wrong_class += value.wrong_class
        self.exact_images += int(value.exact)
        self.images_with_fp += int(value.fp > 0)
        self.images_with_fn += int(value.fn > 0)
        self.images_with_error += int(not value.exact)
        self.max_fp = max(self.max_fp, value.fp)
        self.fp_values.append(value.fp)
        self.matched_iou_sum += value.matched_iou_sum
        self.matched_iou_count += value.matched_iou_count
        self.per_class_tp.update(value.per_class_tp)
        self.per_class_fp.update(value.per_class_fp)
        self.per_class_fn.update(value.per_class_fn)
        self.error_reasons.update(value.error_reasons)
        if keep_image:
            self.image_rows.append(value)

    def summary(self) -> dict[str, Any]:
        precision = safe_ratio(self.tp, self.tp + self.fp)
        recall = safe_ratio(self.tp, self.tp + self.fn)
        return {
            "images": self.images,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "wrong_class": self.wrong_class,
            "precision": precision,
            "recall": recall,
            "f1": safe_ratio(2 * precision * recall, precision + recall),
            "fp_per_image": safe_ratio(self.fp, self.images),
            "fn_per_image": safe_ratio(self.fn, self.images),
            "exact_instance_set_rate": safe_ratio(self.exact_images, self.images),
            "images_with_any_fp_rate": safe_ratio(self.images_with_fp, self.images),
            "images_with_any_fn_rate": safe_ratio(self.images_with_fn, self.images),
            "images_with_any_error_rate": safe_ratio(
                self.images_with_error, self.images
            ),
            "p95_fp_per_image": percentile(self.fp_values, 95),
            "max_fp_one_image": self.max_fp,
            "matched_instance_iou": safe_ratio(
                self.matched_iou_sum, self.matched_iou_count
            ),
            "error_reasons": dict(sorted(self.error_reasons.items())),
        }

    def class_summary(self, class_id: int) -> dict[str, Any]:
        tp = self.per_class_tp[class_id]
        fp = self.per_class_fp[class_id]
        fn = self.per_class_fn[class_id]
        precision = safe_ratio(tp, tp + fp)
        recall = safe_ratio(tp, tp + fn)
        return {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt_instances": tp + fn,
            "precision": precision,
            "recall": recall,
            "f1": safe_ratio(2 * precision * recall, precision + recall),
        }


@dataclass(frozen=True)
class DatasetRecord:
    image_path: Path
    label_path: Path
    patient_id: str
    jaw: str


@dataclass(frozen=True)
class ReleaseFiles:
    checkpoint: Path
    inference_config: Path
    model_info: Path | None
    source_mode: str


def load_calibration_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Calibration config must be a mapping: {config_path}")
    payload["_config_path"] = str(config_path)
    validate_calibration_config(payload)
    return payload


def _require_reference_domain(dataset_domain: str | None) -> None:
    if dataset_domain != "reference":
        raise ValueError("Calibration requires dataset_domain: reference")


def validate_calibration_config(config: dict[str, Any]) -> None:
    releases = config.get("releases")
    if not isinstance(releases, list) or not releases:
        raise ValueError("releases must be a non-empty list")
    names: set[str] = set()
    for release in releases:
        if not isinstance(release, dict) or not release.get("model_id"):
            raise ValueError("Each release requires model_id")
        model_id = str(release["model_id"])
        if model_id in names:
            raise ValueError(f"Duplicate model_id: {model_id}")
        names.add(model_id)
        has_assets_dir = bool(release.get("assets_dir"))
        has_explicit_paths = bool(
            release.get("checkpoint") or release.get("inference_config")
        )
        if has_assets_dir and has_explicit_paths:
            raise ValueError(
                f"{model_id}: use either assets_dir or explicit model paths, not both"
            )
        if not has_assets_dir and not (
            release.get("checkpoint") and release.get("inference_config")
        ):
            raise ValueError(
                f"{model_id}: provide assets_dir or both checkpoint and inference_config"
            )
        data_yaml = str(release.get("data_yaml", ""))
        if not data_yaml:
            raise ValueError(f"{model_id}: data_yaml is required")
        _require_reference_domain(release.get("dataset_domain"))
        if float(release.get("boundary_width_px", 0)) <= 0:
            raise ValueError(f"{model_id}: boundary_width_px must be positive")

    sweep = config.get("sweep") or {}
    conf_values = float_list(sweep.get("conf"), "sweep.conf")
    bbox_values = float_list(sweep.get("bbox_nms_iou"), "sweep.bbox_nms_iou")
    mask_values = sweep.get("mask_nms_iou")
    if not isinstance(mask_values, list) or not mask_values:
        raise ValueError("sweep.mask_nms_iou must be a non-empty list")
    if any(not 0 < value < 1 for value in [*conf_values, *bbox_values]):
        raise ValueError("confidence and bbox IoU values must be in (0, 1)")
    for value in mask_values:
        if value is not None and not 0 < float(value) <= 1:
            raise ValueError("mask NMS IoU values must be null or in (0, 1]")
    cache_conf = float(config.get("cache", {}).get("conf", 0.15))
    if cache_conf >= min(conf_values):
        raise ValueError("cache.conf must be lower than the minimum swept confidence")
    objective = str(config.get("selection", {}).get("objective", "fp_reduction"))
    if objective not in {"fp_reduction", "recall_recovery"}:
        raise ValueError(
            "selection.objective must be 'fp_reduction' or 'recall_recovery'"
        )


def run_calibration(
    config_path: str | Path,
    *,
    release_filter: str = "all",
    device_override: str | int | None = None,
    resume_override: bool | None = None,
) -> dict[str, Any]:
    config = load_calibration_config(config_path)
    output_root = Path(
        config.get("output_root", "runs/tooth_yolo_inference_calibration")
    ).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for release in config["releases"]:
        if release_filter != "all" and release["model_id"] != release_filter:
            continue
        summaries.append(
            calibrate_release(
                config,
                release,
                output_root,
                device_override=device_override,
                resume_override=resume_override,
            )
        )
    if not summaries:
        raise ValueError(f"No release matched: {release_filter}")
    write_summary_csv(output_root / "summary.csv", summaries)
    summary = {"output_root": str(output_root), "releases": summaries}
    write_json(output_root / "summary.json", summary)
    return summary


def calibrate_release(
    config: dict[str, Any],
    release: dict[str, Any],
    output_root: Path,
    *,
    device_override: str | int | None,
    resume_override: bool | None,
) -> dict[str, Any]:
    model_id = str(release["model_id"])
    out_dir = output_root / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    release_files = resolve_release_files(release)
    checkpoint = release_files.checkpoint
    model_info = (
        read_json(release_files.model_info)
        if release_files.model_info is not None
        else None
    )
    inference_config = read_json(release_files.inference_config)
    checkpoint_sha256 = sha256_file(checkpoint)
    verify_release(
        checkpoint,
        model_info,
        inference_config,
        model_id,
        checkpoint_sha256=checkpoint_sha256,
    )
    records = load_dataset_records(
        release["data_yaml"],
        str(release.get("split", "val")),
        dataset_domain=release.get("dataset_domain"),
    )
    dataset_fingerprint = fingerprint_dataset(records, release["data_yaml"])
    run_fingerprint = fingerprint_payload(
        {
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_fingerprint": dataset_fingerprint,
            "sweep": config["sweep"],
            "cache": config.get("cache", {}),
            "matching": config.get("matching", {}),
        }
    )

    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    normalized_names = normalize_names(model.names)
    if normalized_names != CLASS_NAMES:
        raise ValueError(f"{model_id}: unexpected class names: {normalized_names}")

    device = (
        device_override
        if device_override is not None
        else release.get("device", config.get("device", 0))
    )
    resume = bool(
        config.get("resume", True) if resume_override is None else resume_override
    )
    coarse_points = build_coarse_points(config)
    parity = run_or_reuse_parity_checks(
        model=model,
        release=release,
        records=records,
        points=coarse_points,
        inference_config=inference_config,
        config=config,
        device=device,
        out_dir=out_dir,
        run_fingerprint=run_fingerprint,
        resume=resume,
    )
    coarse_metrics = execute_phase(
        model=model,
        release=release,
        records=records,
        points=coarse_points,
        phase="coarse",
        out_dir=out_dir,
        run_fingerprint=run_fingerprint,
        config=config,
        inference_config=inference_config,
        device=device,
        resume=resume,
    )
    baseline_point = baseline_sweep_point(inference_config)
    baseline_metrics = ensure_baseline(coarse_metrics, baseline_point)
    coarse_choice = select_recommendation(coarse_metrics, baseline_point, config)

    refined_points = build_refined_points(coarse_metrics, coarse_choice, config)
    refined_metrics: dict[str, AggregateMetrics] = {}
    if refined_points:
        refined_metrics = execute_phase(
            model=model,
            release=release,
            records=records,
            points=refined_points,
            phase="refined",
            out_dir=out_dir,
            run_fingerprint=run_fingerprint,
            config=config,
            inference_config=inference_config,
            device=device,
            resume=resume,
        )
    all_metrics = {**coarse_metrics, **refined_metrics}
    recommendation = select_recommendation(all_metrics, baseline_point, config)
    selected_point = point_from_key(
        recommendation["selected_key"], [*coarse_points, *refined_points]
    )
    selected_metrics = all_metrics[selected_point.key]

    write_sweep_csv(
        out_dir / "coarse_results.csv", coarse_points, coarse_metrics, baseline_metrics
    )
    write_sweep_csv(
        out_dir / "refined_results.csv",
        refined_points,
        refined_metrics,
        baseline_metrics,
    )
    write_per_class_csv(
        out_dir / "per_class_results.csv",
        [*coarse_points, *refined_points],
        all_metrics,
    )
    write_per_jaw_csv(
        out_dir / "per_jaw_results.csv", [baseline_point, selected_point], all_metrics
    )
    write_per_patient_csv(
        out_dir / "per_patient_results.csv",
        [baseline_point, selected_point],
        all_metrics,
    )
    write_per_image_csv(
        out_dir / "per_image_results.csv", [baseline_point, selected_point], all_metrics
    )
    write_json(out_dir / "bootstrap_results.json", recommendation["bootstrap"])
    write_bootstrap_csv(out_dir / "bootstrap_results.csv", recommendation["bootstrap"])

    final_details = run_final_diagnostics(
        model=model,
        release=release,
        records=records,
        points=[baseline_point, selected_point],
        out_dir=out_dir,
        inference_config=inference_config,
        config=config,
        device=device,
    )
    recommendation_payload = {
        "schema_version": 1,
        "model_id": model_id,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "source_mode": release_files.source_mode,
        "source_inference_config": str(release_files.inference_config),
        "source_model_info": (
            str(release_files.model_info)
            if release_files.model_info is not None
            else None
        ),
        "model_info_verified": model_info is not None,
        "dataset": str(Path(release["data_yaml"]).resolve()),
        "dataset_fingerprint": dataset_fingerprint,
        "calibration_scope": "reference_only",
        "independent_test": False,
        "baseline": point_to_dict(baseline_point),
        "recommended": point_to_dict(selected_point),
        "selection": recommendation,
        "baseline_metrics": baseline_metrics.summary(),
        "recommended_metrics": selected_metrics.summary(),
        "parity": parity,
        "final_diagnostics": final_details,
        "deployable_without_runtime_change": selected_point.mask_nms_iou is not None,
    }
    write_json(out_dir / "recommendation.json", recommendation_payload)
    recommended_config = json.loads(json.dumps(inference_config))
    recommended_config["inference"]["conf"] = selected_point.conf
    recommended_config["inference"]["iou"] = selected_point.bbox_nms_iou
    if selected_point.mask_nms_iou is not None:
        recommended_config["instance_filter"]["enabled"] = True
        recommended_config["instance_filter"][
            "mask_nms_iou"
        ] = selected_point.mask_nms_iou
        recommended_config_path = out_dir / "recommended_inference_config.json"
        write_json(recommended_config_path, recommended_config)
    else:
        recommended_config_path = None
        write_json(
            out_dir / "recommended_inference_config_requires_runtime_change.json",
            {
                "reason": "Current runtime couples mask NMS and visibility filtering under instance_filter.enabled.",
                "required_change": "Add an independent mask_nms_enabled setting before deploying this point.",
                "calibrated_point": point_to_dict(selected_point),
                "base_config": recommended_config,
            },
        )
    write_json(
        out_dir / "calibrated_release_manifest.json",
        {
            "schema_version": 1,
            "model_id": model_id,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "source_inference_config": str(release_files.inference_config),
            "calibrated_inference_config": (
                str(recommended_config_path)
                if recommended_config_path is not None
                else None
            ),
            "deployable_without_runtime_change": selected_point.mask_nms_iou
            is not None,
            "calibration_report": str(out_dir / "recommendation.json"),
            "calibration_dataset": str(Path(release["data_yaml"]).resolve()),
        },
    )
    write_report(out_dir / "report.md", recommendation_payload)
    return {
        "model_id": model_id,
        "status": "completed",
        "output_dir": str(out_dir),
        "baseline": point_to_dict(baseline_point),
        "recommended": point_to_dict(selected_point),
        "baseline_fp_per_image": baseline_metrics.summary()["fp_per_image"],
        "recommended_fp_per_image": selected_metrics.summary()["fp_per_image"],
        "baseline_recall": baseline_metrics.summary()["recall"],
        "recommended_recall": selected_metrics.summary()["recall"],
    }


def run_or_reuse_parity_checks(
    *,
    model: Any,
    release: dict[str, Any],
    records: list[DatasetRecord],
    points: list[SweepPoint],
    inference_config: dict[str, Any],
    config: dict[str, Any],
    device: str | int,
    out_dir: Path,
    run_fingerprint: str,
    resume: bool,
) -> dict[str, Any]:
    parity_path = out_dir / "parity_report.json"
    parity_cfg = config.get("parity", {})
    count = min(int(parity_cfg.get("images", 8)), len(records))
    selected_records = evenly_spaced_records(records, count)
    selected_points = parity_sweep_points(
        points, baseline_sweep_point(inference_config)
    )
    fingerprint = fingerprint_payload(
        {
            "run": run_fingerprint,
            "images": [record.image_path.name for record in selected_records],
            "points": [point_to_dict(point) for point in selected_points],
        }
    )
    if resume and parity_path.exists():
        previous = read_json(parity_path)
        if (
            previous.get("fingerprint") == fingerprint
            and previous.get("passed") is True
        ):
            print(
                f"[{release['model_id']}] reused cached/direct parity checks",
                flush=True,
            )
            return previous

    comparisons: list[dict[str, Any]] = []
    for record in selected_records:
        for point in selected_points:
            cached = predict_one_for_point(
                model=model,
                record=record,
                point=point,
                inference_config=inference_config,
                device=device,
                conf=float(config.get("cache", {}).get("conf", 0.15)),
                max_det=int(config.get("cache", {}).get("max_det", 1000)),
            )
            direct = predict_one_for_point(
                model=model,
                record=record,
                point=point,
                inference_config=inference_config,
                device=device,
                conf=point.conf,
                max_det=int(config.get("cache", {}).get("production_max_det", 300)),
            )
            comparison = compare_prediction_sets(cached, direct)
            comparison.update(
                {"file_name": record.image_path.name, **point_to_dict(point)}
            )
            comparisons.append(comparison)
    failures = [row for row in comparisons if not row["passed"]]
    payload = {
        "fingerprint": fingerprint,
        "passed": not failures,
        "images": len(selected_records),
        "points": len(selected_points),
        "comparisons": comparisons,
    }
    write_json(parity_path, payload)
    if failures:
        first = failures[0]
        raise RuntimeError(
            "Cached sweep is not equivalent to direct inference: "
            f"{first['file_name']} {first['key']} ({first['reason']})"
        )
    return payload


def evenly_spaced_records(
    records: list[DatasetRecord], count: int
) -> list[DatasetRecord]:
    if count <= 0:
        raise ValueError("parity.images must be positive")
    if count >= len(records):
        return records.copy()
    indices = np.linspace(0, len(records) - 1, count, dtype=int)
    return [records[int(index)] for index in indices]


def parity_sweep_points(
    points: list[SweepPoint], baseline: SweepPoint
) -> list[SweepPoint]:
    by_parameters = {
        (point.conf, point.bbox_nms_iou, point.mask_nms_iou): point for point in points
    }
    selected = [baseline]
    candidates = [
        min(
            points,
            key=lambda point: (point.conf, point.bbox_nms_iou, point_sort_key(point)),
        ),
        max(
            points,
            key=lambda point: (point.conf, point.bbox_nms_iou, point_sort_key(point)),
        ),
        min(
            points,
            key=lambda point: (
                abs(point.conf - 0.30),
                abs(point.bbox_nms_iou - 0.60),
                point_sort_key(point),
            ),
        ),
    ]
    selected.extend(candidates)
    unique: dict[tuple[float, float, float | None], SweepPoint] = {}
    for point in selected:
        key = (point.conf, point.bbox_nms_iou, point.mask_nms_iou)
        unique[key] = by_parameters.get(key, point)
    return list(unique.values())


def predict_one_for_point(
    *,
    model: Any,
    record: DatasetRecord,
    point: SweepPoint,
    inference_config: dict[str, Any],
    device: str | int,
    conf: float,
    max_det: int,
) -> list[PredictionInstance]:
    result = model.predict(
        source=str(record.image_path),
        imgsz=int(inference_config["inference"]["imgsz"]),
        conf=conf,
        iou=point.bbox_nms_iou,
        device=device,
        batch=1,
        rect=bool(inference_config["inference"]["rect"]),
        retina_masks=True,
        agnostic_nms=False,
        max_det=max_det,
        save=False,
        verbose=False,
    )[0]
    height, width = (int(value) for value in result.orig_shape)
    return compose_predictions(
        result_to_production_candidates(result, CLASS_NAMES),
        scaled_result_masks(result),
        (height, width),
        point,
        inference_config,
    )


def compare_prediction_sets(
    cached: list[PredictionInstance],
    direct: list[PredictionInstance],
    *,
    mask_iou: float = 0.999,
) -> dict[str, Any]:
    if len(cached) != len(direct):
        return {
            "passed": False,
            "reason": "instance_count_mismatch",
            "cached_instances": len(cached),
            "direct_instances": len(direct),
        }
    ious = pairwise_mask_iou(
        [item.mask for item in cached], [item.mask for item in direct]
    )
    matches = hungarian_mask_matching(ious, mask_iou)
    if len(matches) != len(cached):
        return {
            "passed": False,
            "reason": "mask_mismatch",
            "cached_instances": len(cached),
            "direct_instances": len(direct),
        }
    for cached_index, direct_index, _iou in matches:
        if cached[cached_index].class_id != direct[direct_index].class_id:
            return {
                "passed": False,
                "reason": "class_mismatch",
                "cached_instances": len(cached),
                "direct_instances": len(direct),
            }
        if not math.isclose(
            cached[cached_index].confidence,
            direct[direct_index].confidence,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            return {
                "passed": False,
                "reason": "confidence_mismatch",
                "cached_instances": len(cached),
                "direct_instances": len(direct),
            }
    return {
        "passed": True,
        "reason": "equivalent",
        "cached_instances": len(cached),
        "direct_instances": len(direct),
    }


def execute_phase(
    *,
    model: Any,
    release: dict[str, Any],
    records: list[DatasetRecord],
    points: list[SweepPoint],
    phase: str,
    out_dir: Path,
    run_fingerprint: str,
    config: dict[str, Any],
    inference_config: dict[str, Any],
    device: str | int,
    resume: bool,
) -> dict[str, AggregateMetrics]:
    metrics = {point.key: AggregateMetrics() for point in points}
    points_by_bbox: dict[float, list[SweepPoint]] = defaultdict(list)
    for point in points:
        points_by_bbox[point.bbox_nms_iou].append(point)

    for bbox_iou, bbox_points in sorted(points_by_bbox.items()):
        block_path = out_dir / "partial" / f"{phase}_bbox_{format_float(bbox_iou)}.json"
        block_fingerprint = fingerprint_payload(
            {
                "run": run_fingerprint,
                "phase": phase,
                "points": [point_to_dict(point) for point in bbox_points],
            }
        )
        if resume and block_path.exists():
            payload = read_json(block_path)
            if payload.get("fingerprint") == block_fingerprint:
                restored = aggregates_from_json(payload["metrics"])
                metrics.update(restored)
                print(
                    f"[{release['model_id']}] reused {phase} bbox_iou={bbox_iou}",
                    flush=True,
                )
                continue

        block_metrics = run_bbox_block_with_oom_retry(
            model=model,
            release=release,
            records=records,
            points=bbox_points,
            config=config,
            inference_config=inference_config,
            device=device,
        )
        metrics.update(block_metrics)
        block_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            block_path,
            {
                "fingerprint": block_fingerprint,
                "metrics": aggregates_to_json(block_metrics),
            },
        )
    return metrics


def run_bbox_block_with_oom_retry(
    *,
    model: Any,
    release: dict[str, Any],
    records: list[DatasetRecord],
    points: list[SweepPoint],
    config: dict[str, Any],
    inference_config: dict[str, Any],
    device: str | int,
) -> dict[str, AggregateMetrics]:
    batch = int(release.get("batch", 1))
    while True:
        try:
            return run_bbox_block(
                model=model,
                release=release,
                records=records,
                points=points,
                config=config,
                inference_config=inference_config,
                device=device,
                batch=batch,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).casefold() or batch <= 1:
                raise
            batch = max(1, batch // 2)
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            print(
                f"[{release['model_id']}] CUDA OOM, retrying with batch={batch}",
                flush=True,
            )


def run_bbox_block(
    *,
    model: Any,
    release: dict[str, Any],
    records: list[DatasetRecord],
    points: list[SweepPoint],
    config: dict[str, Any],
    inference_config: dict[str, Any],
    device: str | int,
    batch: int,
) -> dict[str, AggregateMetrics]:
    if not points:
        return {}
    bbox_iou = points[0].bbox_nms_iou
    cache_cfg = config.get("cache", {})
    cache_conf = float(cache_cfg.get("conf", 0.15))
    cache_max_det = int(cache_cfg.get("max_det", 1000))
    production_max_det = int(cache_cfg.get("production_max_det", 300))
    min_swept_conf = min(float(value) for value in config["sweep"]["conf"])
    metrics = {point.key: AggregateMetrics() for point in points}
    record_by_name = {record.image_path.name: record for record in records}
    source = sorted({str(record.image_path.parent) for record in records})
    if len(source) != 1:
        raise ValueError("Calibration split must resolve to one image directory")

    results = model.predict(
        source=source[0],
        imgsz=int(inference_config["inference"]["imgsz"]),
        conf=cache_conf,
        iou=bbox_iou,
        device=device,
        batch=batch,
        rect=bool(inference_config["inference"]["rect"]),
        retina_masks=True,
        agnostic_nms=False,
        max_det=cache_max_det,
        stream=True,
        save=False,
        verbose=False,
    )
    processed = 0
    for result in results:
        record = record_by_name.get(Path(result.path).name)
        if record is None:
            raise ValueError(f"Unexpected result path: {result.path}")
        candidates = result_to_production_candidates(result, CLASS_NAMES)
        if len(candidates) >= cache_max_det:
            raise RuntimeError(
                f"cache result reached max_det={cache_max_det}: {record.image_path.name}"
            )
        eligible = sum(
            float(item["confidence"]) >= min_swept_conf for item in candidates
        )
        if eligible > production_max_det:
            raise RuntimeError(
                f"{record.image_path.name}: {eligible} candidates at conf>={min_swept_conf} "
                f"exceed production max_det={production_max_det}"
            )
        masks = scaled_result_masks(result)
        height, width = (int(value) for value in result.orig_shape)
        gt = load_yolo_instances(record.label_path, width, height)
        for point in points:
            predictions = compose_predictions(
                candidates, masks, (height, width), point, inference_config
            )
            image_metrics = evaluate_instances(
                predictions,
                gt,
                patient_id=record.patient_id,
                jaw=record.jaw,
                file_name=record.image_path.name,
                match_iou=float(config.get("matching", {}).get("iou", 0.5)),
                localization_iou=float(
                    config.get("matching", {}).get("localization_iou", 0.1)
                ),
            )
            metrics[point.key].add(image_metrics)
        processed += 1
        if processed % 100 == 0 or processed == len(records):
            print(
                f"[{release['model_id']}] bbox={bbox_iou} {processed}/{len(records)} batch={batch}",
                flush=True,
            )
    if processed != len(records):
        raise RuntimeError(f"Expected {len(records)} results, received {processed}")
    return metrics


def compose_predictions(
    candidates: list[dict[str, Any]],
    masks: np.ndarray | None,
    shape: tuple[int, int],
    point: SweepPoint,
    inference_config: dict[str, Any],
) -> list[PredictionInstance]:
    if masks is None or not candidates:
        return []
    active = [
        item
        for item in candidates
        if float(item["confidence"]) >= point.conf and masks[int(item["index"])].any()
    ]
    if point.mask_nms_iou is not None:
        active = _mask_nms(active, masks, point.mask_nms_iou)
    winner_map = _build_winner_map(active, masks, shape)
    instance_filter = inference_config["instance_filter"]
    retained: list[dict[str, Any]] = []
    for item in active:
        index = int(item["index"])
        visible_pixels = int(np.count_nonzero(winner_map == index))
        if visible_pixels < int(instance_filter["min_visible_pixels"]):
            continue
        original_pixels = int(np.count_nonzero(masks[index]))
        if safe_ratio(visible_pixels, original_pixels) < float(
            instance_filter["min_retained_fraction"]
        ):
            continue
        retained.append(item)
    if len(retained) != len(active):
        winner_map = _build_winner_map(retained, masks, shape)
    return [
        PredictionInstance(
            class_id=int(item["class_id"]),
            confidence=float(item["confidence"]),
            mask=winner_map == int(item["index"]),
            source_index=int(item["index"]),
        )
        for item in retained
    ]


def evaluate_instances(
    predictions: list[PredictionInstance],
    ground_truth: list[GroundTruthInstance],
    *,
    patient_id: str,
    jaw: str,
    file_name: str,
    match_iou: float = 0.5,
    localization_iou: float = 0.1,
) -> ImageMetrics:
    metrics = ImageMetrics(patient_id=patient_id, jaw=jaw, file_name=file_name)
    ious = pairwise_mask_iou(
        [item.mask for item in predictions], [item.mask for item in ground_truth]
    )
    matches = hungarian_mask_matching(ious, match_iou)
    matched_predictions = {pred_index for pred_index, _gt_index, _iou in matches}
    matched_gt = {gt_index for _pred_index, gt_index, _iou in matches}

    for pred_index, gt_index, iou in matches:
        pred = predictions[pred_index]
        gt = ground_truth[gt_index]
        metrics.matched_iou_sum += iou
        metrics.matched_iou_count += 1
        if pred.class_id == gt.class_id:
            metrics.tp += 1
            metrics.per_class_tp[gt.class_id] += 1
        else:
            metrics.fp += 1
            metrics.fn += 1
            metrics.wrong_class += 1
            metrics.per_class_fp[pred.class_id] += 1
            metrics.per_class_fn[gt.class_id] += 1
            metrics.error_reasons["matched_wrong_class"] += 1

    for gt_index, gt in enumerate(ground_truth):
        if gt_index not in matched_gt:
            metrics.fn += 1
            metrics.per_class_fn[gt.class_id] += 1

    for pred_index, pred in enumerate(predictions):
        if pred_index in matched_predictions:
            continue
        metrics.fp += 1
        metrics.per_class_fp[pred.class_id] += 1
        reason = unmatched_prediction_reason(
            pred_index,
            pred,
            ground_truth,
            ious,
            matched_gt,
            match_iou=match_iou,
            localization_iou=localization_iou,
        )
        metrics.error_reasons[reason] += 1
    return metrics


def hungarian_mask_matching(
    ious: np.ndarray, threshold: float
) -> list[tuple[int, int, float]]:
    pred_count, gt_count = ious.shape
    if pred_count == 0 or gt_count == 0:
        return []
    size = pred_count + gt_count
    scores = np.full((size, size), -1e9, dtype=np.float64)
    allowed = ious >= threshold
    scores[:pred_count, :gt_count][allowed] = 1000.0 + ious[allowed]
    for pred_index in range(pred_count):
        scores[pred_index, gt_count + pred_index] = 0.0
    for gt_index in range(gt_count):
        scores[pred_count + gt_index, gt_index] = 0.0
    scores[pred_count:, gt_count:] = 0.0
    rows, columns = linear_sum_assignment(scores, maximize=True)
    matches: list[tuple[int, int, float]] = []
    for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
        if row < pred_count and column < gt_count and allowed[row, column]:
            matches.append((row, column, float(ious[row, column])))
    matches.sort()
    return matches


def unmatched_prediction_reason(
    pred_index: int,
    prediction: PredictionInstance,
    ground_truth: list[GroundTruthInstance],
    ious: np.ndarray,
    matched_gt: set[int],
    *,
    match_iou: float,
    localization_iou: float,
) -> str:
    if not ground_truth:
        return "background"
    for gt_index in matched_gt:
        if (
            ground_truth[gt_index].class_id == prediction.class_id
            and ious[pred_index, gt_index] >= match_iou
        ):
            return "duplicate_same_class"
    if any(
        gt.class_id != prediction.class_id and ious[pred_index, index] >= match_iou
        for index, gt in enumerate(ground_truth)
    ):
        return "wrong_class_overlap"
    if any(
        gt.class_id == prediction.class_id
        and localization_iou <= ious[pred_index, index] < match_iou
        for index, gt in enumerate(ground_truth)
    ):
        return "localization_same_class"
    if any(
        gt.class_id != prediction.class_id
        and localization_iou <= ious[pred_index, index] < match_iou
        for index, gt in enumerate(ground_truth)
    ):
        return "wrong_class_localization"
    return "background"


def pairwise_mask_iou(first: list[np.ndarray], second: list[np.ndarray]) -> np.ndarray:
    out = np.zeros((len(first), len(second)), dtype=np.float64)
    for i, first_mask in enumerate(first):
        for j, second_mask in enumerate(second):
            intersection = int(np.count_nonzero(first_mask & second_mask))
            if intersection:
                union = int(np.count_nonzero(first_mask | second_mask))
                out[i, j] = intersection / union
    return out


def load_yolo_instances(
    label_path: Path, width: int, height: int
) -> list[GroundTruthInstance]:
    if not label_path.is_file():
        raise FileNotFoundError(f"YOLO label not found: {label_path}")
    instances: list[GroundTruthInstance] = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        tokens = line.split()
        if len(tokens) < 7 or (len(tokens) - 1) % 2:
            raise ValueError(f"Malformed YOLO polygon: {label_path}:{line_number}")
        try:
            class_id = int(tokens[0])
            coordinates = [float(value) for value in tokens[1:]]
        except ValueError as exc:
            raise ValueError(
                f"Invalid YOLO values: {label_path}:{line_number}"
            ) from exc
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Unknown class id {class_id}: {label_path}:{line_number}")
        if any(
            not math.isfinite(value) or value < 0 or value > 1 for value in coordinates
        ):
            raise ValueError(
                f"YOLO coordinates must be finite and normalized: {label_path}:{line_number}"
            )
        points = [
            (coordinates[index] * width, coordinates[index + 1] * height)
            for index in range(0, len(coordinates), 2)
        ]
        canvas = Image.new("L", (width, height), 0)
        ImageDraw.Draw(canvas).polygon(points, fill=1)
        mask = np.asarray(canvas, dtype=bool)
        if not mask.any():
            raise ValueError(f"Empty YOLO polygon: {label_path}:{line_number}")
        instances.append(GroundTruthInstance(class_id=class_id, mask=mask))
    return instances


def load_dataset_records(
    data_yaml: str | Path, split: str, *, dataset_domain: str | None = None
) -> list[DatasetRecord]:
    _require_reference_domain(dataset_domain)
    data_path = Path(data_yaml).resolve()
    payload = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    raw_split = payload.get(split)
    if not isinstance(raw_split, str):
        raise ValueError(
            f"Only a single directory is supported for {split}: {data_path}"
        )
    root = Path(payload.get("path", data_path.parent))
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    image_dir = Path(raw_split)
    if not image_dir.is_absolute():
        image_dir = (root / image_dir).resolve()
    images = sorted(
        path for path in image_dir.iterdir() if path.suffix.casefold() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"No images found: {image_dir}")
    label_dir = image_dir.parent.parent / "labels" / image_dir.name
    metadata_dir = image_dir.parent.parent / "metadata" / image_dir.name
    metadata = load_metadata_index(metadata_dir)
    records: list[DatasetRecord] = []
    for image_path in images:
        item = metadata.get(image_path.name)
        if item is None:
            raise ValueError(
                f"Metadata missing for patient-level calibration: {image_path.name}"
            )
        records.append(
            DatasetRecord(
                image_path=image_path,
                label_path=label_dir / f"{image_path.stem}.txt",
                patient_id=str(item["split_group"]),
                jaw=str(item["jaw"]).lower(),
            )
        )
    return records


def load_metadata_index(metadata_dir: Path) -> dict[str, dict[str, Any]]:
    if not metadata_dir.is_dir():
        raise FileNotFoundError(f"Metadata directory not found: {metadata_dir}")
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(metadata_dir.glob("*.json")):
        payload = read_json(path)
        top_group = payload.get("split_group")
        for view in payload.get("views", []):
            file_name = str(view.get("file_name", ""))
            split_group = view.get("split_group", top_group)
            jaw = view.get("jaw")
            if not file_name or not split_group or not jaw:
                raise ValueError(f"Incomplete metadata view: {path}")
            if file_name in out:
                raise ValueError(f"Duplicate metadata view: {file_name}")
            out[file_name] = {"split_group": split_group, "jaw": jaw}
    return out


def build_coarse_points(config: dict[str, Any]) -> list[SweepPoint]:
    sweep = config["sweep"]
    return sorted(
        {
            SweepPoint(
                float(conf),
                float(bbox),
                None if mask is None else float(mask),
                "coarse",
            )
            for conf in sweep["conf"]
            for bbox in sweep["bbox_nms_iou"]
            for mask in sweep["mask_nms_iou"]
        },
        key=point_sort_key,
    )


def build_refined_points(
    metrics: dict[str, AggregateMetrics],
    coarse_choice: dict[str, Any],
    config: dict[str, Any],
) -> list[SweepPoint]:
    selected = point_from_key(
        coarse_choice["selected_key"], build_coarse_points(config)
    )
    refinement = config.get("refinement", {})
    offsets = [
        float(value)
        for value in refinement.get("offsets", [-0.05, -0.025, 0.025, 0.05])
    ]
    minimum = float(refinement.get("min_conf", 0.2))
    maximum = float(refinement.get("max_conf", 0.6))
    equivalent_keys = list(coarse_choice.get("equivalent_keys") or [selected.key])
    coarse_by_key = {point.key: point for point in build_coarse_points(config)}
    max_centers = int(refinement.get("max_centers", 12))
    pairs: list[tuple[float, float | None, float]] = []
    seen_pairs: set[tuple[float, float | None, float]] = set()
    for key in equivalent_keys:
        if key not in coarse_by_key:
            continue
        point = coarse_by_key[key]
        pair = (point.bbox_nms_iou, point.mask_nms_iou, point.conf)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            pairs.append(pair)
        if len(pairs) >= max_centers:
            break
    points: set[SweepPoint] = set()
    existing = {
        (point.conf, point.bbox_nms_iou, point.mask_nms_iou)
        for point in coarse_by_key.values()
    }
    for bbox, mask, center in pairs:
        for offset in offsets:
            conf = round(center + offset, 6)
            if minimum <= conf <= maximum and (conf, bbox, mask) not in existing:
                points.add(SweepPoint(conf, bbox, mask, "refined"))
    return sorted(points, key=point_sort_key)


def baseline_sweep_point(inference_config: dict[str, Any]) -> SweepPoint:
    mask_enabled = inference_config["instance_filter"].get("mask_nms_enabled", True)
    mask_iou = (
        float(inference_config["instance_filter"]["mask_nms_iou"])
        if mask_enabled
        else None
    )
    return SweepPoint(
        conf=float(inference_config["inference"]["conf"]),
        bbox_nms_iou=float(inference_config["inference"]["iou"]),
        mask_nms_iou=mask_iou,
        phase="coarse",
    )


def ensure_baseline(
    metrics: dict[str, AggregateMetrics], point: SweepPoint
) -> AggregateMetrics:
    if point.key not in metrics:
        raise ValueError(f"Baseline is absent from sweep: {point.key}")
    return metrics[point.key]


def select_recommendation(
    metrics: dict[str, AggregateMetrics],
    baseline_point: SweepPoint,
    config: dict[str, Any],
) -> dict[str, Any]:
    baseline = ensure_baseline(metrics, baseline_point)
    selection = config.get("selection", {})
    objective = str(selection.get("objective", "fp_reduction"))
    eligible = [
        key
        for key, value in metrics.items()
        if passes_point_guardrails(value, baseline, selection)
    ]
    if not eligible:
        eligible = [baseline_point.key]
    eligible.sort(
        key=lambda key: selection_sort_key(
            point_from_key(key, keys_to_points(metrics)),
            metrics[key],
            baseline_point,
            selection,
        )
    )
    deterministic_key = eligible[0]
    coarse_only = all(key.startswith("coarse:") for key in metrics)
    bootstrap = patient_bootstrap(
        metrics,
        baseline_point.key,
        config,
        iterations_override=(
            int(config.get("bootstrap", {}).get("coarse_iterations", 200))
            if coarse_only
            else None
        ),
    )
    bootstrap_row = bootstrap.get(deterministic_key, {})
    stable = deterministic_key != baseline_point.key and float(
        bootstrap_row.get("guardrail_pass_rate", 0.0)
    ) >= float(selection.get("bootstrap_guardrail_rate", 0.95))
    if objective == "recall_recovery":
        recovery_probability = max(
            float(bootstrap_row.get("exact_rate_improvement_probability", 0.0)),
            float(bootstrap_row.get("f1_improvement_probability", 0.0)),
        )
        stable = stable and recovery_probability >= float(
            selection.get("recovery_improvement_probability", 0.90)
        )
    else:
        stable = stable and float(
            bootstrap_row.get("fp_improvement_probability", 0.0)
        ) >= float(selection.get("fp_improvement_probability", 0.90))
    selected_key = deterministic_key if stable else baseline_point.key
    equivalent = equivalent_configuration_keys(
        eligible, metrics, bootstrap, deterministic_key, selection
    )
    equivalent_frequency = sum(
        float(bootstrap.get(key, {}).get("selection_frequency", 0.0))
        for key in equivalent
    )
    return {
        "objective": objective,
        "selected_key": selected_key,
        "deterministic_best_key": deterministic_key,
        "stable_improvement": stable,
        "fallback_to_baseline": selected_key == baseline_point.key
        and deterministic_key != baseline_point.key,
        "equivalent_keys": equivalent,
        "equivalent_selection_frequency": equivalent_frequency,
        "selection_frequency_is_advisory": True,
        "bootstrap": bootstrap,
    }


def passes_point_guardrails(
    value: AggregateMetrics, baseline: AggregateMetrics, selection: dict[str, Any]
) -> bool:
    current = value.summary()
    base = baseline.summary()
    objective = str(selection.get("objective", "fp_reduction"))
    if base["recall"] - current["recall"] > float(
        selection.get("max_recall_drop", 0.002)
    ):
        return False
    if base["exact_instance_set_rate"] - current["exact_instance_set_rate"] > float(
        selection.get("max_exact_rate_drop", 0.002)
    ):
        return False
    if objective == "recall_recovery":
        if current["fp_per_image"] - base["fp_per_image"] > float(
            selection.get("max_fp_per_image_increase", 0.02)
        ):
            return False
        if base["precision"] - current["precision"] > float(
            selection.get("max_precision_drop", 0.002)
        ):
            return False
        if current["p95_fp_per_image"] - base["p95_fp_per_image"] > float(
            selection.get("max_p95_fp_increase", 1.0)
        ):
            return False
    elif current["p95_fp_per_image"] > base["p95_fp_per_image"]:
        return False
    max_class_drop = float(selection.get("max_per_class_recall_drop", 0.005))
    max_class_precision_drop = float(
        selection.get("max_per_class_precision_drop", 0.005)
    )
    min_instances = int(selection.get("min_class_gt", 30))
    for class_id in CLASS_NAMES:
        base_class = baseline.class_summary(class_id)
        current_class = value.class_summary(class_id)
        if (
            base_class["gt_instances"] >= min_instances
            and base_class["recall"] - current_class["recall"] > max_class_drop
        ):
            return False
        if (
            objective == "recall_recovery"
            and base_class["gt_instances"] >= min_instances
            and base_class["precision"] - current_class["precision"]
            > max_class_precision_drop
        ):
            return False
    return True


def selection_sort_key(
    point: SweepPoint,
    metrics: AggregateMetrics,
    baseline: SweepPoint,
    selection: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    selection = selection or {}
    summary = metrics.summary()
    distance = (
        abs(point.conf - baseline.conf) / 0.025
        + abs(point.bbox_nms_iou - baseline.bbox_nms_iou) / 0.1
        + mask_distance(point.mask_nms_iou, baseline.mask_nms_iou)
    )
    mask_conservative = 2.0 if point.mask_nms_iou is None else point.mask_nms_iou
    if str(selection.get("objective", "fp_reduction")) == "recall_recovery":
        target_class_ids = [
            int(value) for value in selection.get("target_class_ids", [0, 1])
        ]
        target_fn = sum(metrics.per_class_fn[class_id] for class_id in target_class_ids)
        target_gt = sum(
            metrics.per_class_tp[class_id] + metrics.per_class_fn[class_id]
            for class_id in target_class_ids
        )
        return (
            -summary["exact_instance_set_rate"],
            -summary["f1"],
            summary["fn_per_image"],
            safe_ratio(target_fn, target_gt),
            summary["fp_per_image"],
            distance,
            -point.conf,
            point.key,
        )
    return (
        summary["fp_per_image"],
        distance,
        -mask_conservative,
        -point.bbox_nms_iou,
        -point.conf,
        -summary["f1"],
        point.key,
    )


def patient_bootstrap(
    metrics: dict[str, AggregateMetrics],
    baseline_key: str,
    config: dict[str, Any],
    *,
    iterations_override: int | None = None,
) -> dict[str, dict[str, Any]]:
    bootstrap_cfg = config.get("bootstrap", {})
    iterations = int(iterations_override or bootstrap_cfg.get("iterations", 1000))
    seed = int(bootstrap_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    rows_by_key = {
        key: group_rows_by_patient(value.image_rows) for key, value in metrics.items()
    }
    patient_ids = sorted(rows_by_key[baseline_key])
    if not patient_ids:
        raise ValueError("Bootstrap requires patient metadata")
    expected_patients = set(patient_ids)
    for key, rows in rows_by_key.items():
        if set(rows) != expected_patients:
            raise ValueError(f"Bootstrap patient coverage differs for {key}")
    fp_deltas = {key: [] for key in metrics}
    fn_deltas = {key: [] for key in metrics}
    f1_deltas = {key: [] for key in metrics}
    exact_deltas = {key: [] for key in metrics}
    recall_drops = {key: [] for key in metrics}
    exact_drops = {key: [] for key in metrics}
    guardrail_passes = Counter[str]()
    winner_counts = Counter[str]()
    selection_cfg = config.get("selection", {})
    for _ in range(iterations):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True).tolist()
        sampled_metrics = {
            key: aggregate_sampled_patients(rows, sampled)
            for key, rows in rows_by_key.items()
        }
        baseline = sampled_metrics[baseline_key]
        eligible: list[str] = []
        for key, value in sampled_metrics.items():
            fp_deltas[key].append(
                value.summary()["fp_per_image"] - baseline.summary()["fp_per_image"]
            )
            fn_deltas[key].append(
                value.summary()["fn_per_image"] - baseline.summary()["fn_per_image"]
            )
            f1_deltas[key].append(value.summary()["f1"] - baseline.summary()["f1"])
            exact_deltas[key].append(
                value.summary()["exact_instance_set_rate"]
                - baseline.summary()["exact_instance_set_rate"]
            )
            recall_drops[key].append(
                baseline.summary()["recall"] - value.summary()["recall"]
            )
            exact_drops[key].append(
                baseline.summary()["exact_instance_set_rate"]
                - value.summary()["exact_instance_set_rate"]
            )
            if passes_point_guardrails(value, baseline, selection_cfg):
                guardrail_passes[key] += 1
                eligible.append(key)
        if eligible:
            eligible.sort(
                key=lambda key: selection_sort_key(
                    point_from_key(key, keys_to_points(metrics)),
                    sampled_metrics[key],
                    point_from_key(baseline_key, keys_to_points(metrics)),
                    selection_cfg,
                )
            )
            winner_counts[eligible[0]] += 1
    out: dict[str, dict[str, Any]] = {}
    for key in metrics:
        delta = np.asarray(fp_deltas[key], dtype=np.float64)
        fn_delta = np.asarray(fn_deltas[key], dtype=np.float64)
        f1_delta = np.asarray(f1_deltas[key], dtype=np.float64)
        exact_delta = np.asarray(exact_deltas[key], dtype=np.float64)
        out[key] = {
            "fp_delta_ci95": [percentile(delta, 2.5), percentile(delta, 97.5)],
            "fn_delta_ci95": [
                percentile(fn_delta, 2.5),
                percentile(fn_delta, 97.5),
            ],
            "f1_delta_ci95": [
                percentile(f1_delta, 2.5),
                percentile(f1_delta, 97.5),
            ],
            "exact_rate_delta_ci95": [
                percentile(exact_delta, 2.5),
                percentile(exact_delta, 97.5),
            ],
            "recall_drop_ci95": [
                percentile(recall_drops[key], 2.5),
                percentile(recall_drops[key], 97.5),
            ],
            "exact_rate_drop_ci95": [
                percentile(exact_drops[key], 2.5),
                percentile(exact_drops[key], 97.5),
            ],
            "fp_improvement_probability": float(np.mean(delta < 0)),
            "fn_improvement_probability": float(np.mean(fn_delta < 0)),
            "f1_improvement_probability": float(np.mean(f1_delta > 0)),
            "exact_rate_improvement_probability": float(np.mean(exact_delta > 0)),
            "guardrail_pass_rate": guardrail_passes[key] / iterations,
            "selection_frequency": winner_counts[key] / iterations,
        }
    return out


def equivalent_configuration_keys(
    eligible: list[str],
    metrics: dict[str, AggregateMetrics],
    bootstrap: dict[str, dict[str, Any]],
    winner: str,
    selection: dict[str, Any] | None = None,
) -> list[str]:
    selection = selection or {}
    ci_field = (
        "exact_rate_delta_ci95"
        if str(selection.get("objective", "fp_reduction")) == "recall_recovery"
        else "fp_delta_ci95"
    )
    winner_ci = bootstrap.get(winner, {}).get(ci_field, [0.0, 0.0])
    equivalent = []
    for key in eligible:
        current_ci = bootstrap.get(key, {}).get(ci_field, [0.0, 0.0])
        if intervals_overlap(winner_ci, current_ci):
            equivalent.append(key)
    equivalent.sort(
        key=lambda key: selection_sort_key(
            point_from_key(key, keys_to_points(metrics)),
            metrics[key],
            point_from_key(winner, keys_to_points(metrics)),
            selection,
        )
    )
    return equivalent


def run_final_diagnostics(
    *,
    model: Any,
    release: dict[str, Any],
    records: list[DatasetRecord],
    points: list[SweepPoint],
    out_dir: Path,
    inference_config: dict[str, Any],
    config: dict[str, Any],
    device: str | int,
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    details_by_point: dict[str, dict[str, Any]] = {}
    for label, point in zip(("baseline", "recommended"), points, strict=True):
        point_dir = out_dir / "final" / label
        point_dir.mkdir(parents=True, exist_ok=True)
        if point.key in details_by_point:
            details[label] = details_by_point[point.key]
            continue

        aggregate, image_details = direct_evaluate_point(
            model=model,
            release=release,
            records=records,
            point=point,
            inference_config=inference_config,
            config=config,
            device=device,
        )
        primary_width = int(release["boundary_width_px"])
        configured_widths = config.get("diagnostics", {}).get(
            "boundary_widths_px", [primary_width]
        )
        widths = sorted({primary_width, *(int(value) for value in configured_widths)})
        boundary_diagnostics = {
            str(width): compute_pixel_diagnostics(image_details, width)
            for width in widths
        }
        point_details = {
            **aggregate.summary(),
            **boundary_diagnostics[str(primary_width)],
            "boundary_diagnostics": boundary_diagnostics,
        }
        details[label] = point_details
        details_by_point[point.key] = point_details
        save_error_cases(
            image_details,
            out_dir / "error_cases" / label,
            limit=int(config.get("error_cases", {}).get("per_kind", 25)),
        )
        del image_details, aggregate
        gc.collect()
    return details


def direct_evaluate_point(
    *,
    model: Any,
    release: dict[str, Any],
    records: list[DatasetRecord],
    point: SweepPoint,
    inference_config: dict[str, Any],
    config: dict[str, Any],
    device: str | int,
) -> tuple[AggregateMetrics, list[dict[str, Any]]]:
    record_by_name = {record.image_path.name: record for record in records}
    aggregate = AggregateMetrics()
    details: list[dict[str, Any]] = []
    results = model.predict(
        source=str(records[0].image_path.parent),
        imgsz=int(inference_config["inference"]["imgsz"]),
        conf=point.conf,
        iou=point.bbox_nms_iou,
        device=device,
        batch=int(release.get("batch", 1)),
        rect=bool(inference_config["inference"]["rect"]),
        retina_masks=True,
        agnostic_nms=False,
        max_det=int(config.get("cache", {}).get("production_max_det", 300)),
        stream=True,
        save=False,
        verbose=False,
    )
    for result in results:
        record = record_by_name[Path(result.path).name]
        height, width = (int(value) for value in result.orig_shape)
        gt = load_yolo_instances(record.label_path, width, height)
        predictions = compose_predictions(
            result_to_production_candidates(result, CLASS_NAMES),
            scaled_result_masks(result),
            (height, width),
            point,
            inference_config,
        )
        image_metrics = evaluate_instances(
            predictions,
            gt,
            patient_id=record.patient_id,
            jaw=record.jaw,
            file_name=record.image_path.name,
            match_iou=float(config.get("matching", {}).get("iou", 0.5)),
            localization_iou=float(
                config.get("matching", {}).get("localization_iou", 0.1)
            ),
        )
        aggregate.add(image_metrics)
        details.append(
            {
                "record": record,
                "metrics": image_metrics,
                "predictions": predictions,
                "gt": gt,
            }
        )
    return aggregate, details


def compute_pixel_diagnostics(
    rows: list[dict[str, Any]], boundary_width: int
) -> dict[str, Any]:
    semantic_intersections = Counter[int]()
    semantic_unions = Counter[int]()
    instance_boundary_values: list[float] = []
    compatibility_intersections = Counter[int]()
    compatibility_unions = Counter[int]()
    for row in rows:
        predictions: list[PredictionInstance] = row["predictions"]
        gt: list[GroundTruthInstance] = row["gt"]
        if gt:
            shape = gt[0].mask.shape
        elif predictions:
            shape = predictions[0].mask.shape
        else:
            continue
        pred_by_class = {
            class_id: np.zeros(shape, dtype=bool) for class_id in CLASS_NAMES
        }
        gt_by_class = {
            class_id: np.zeros(shape, dtype=bool) for class_id in CLASS_NAMES
        }
        for item in predictions:
            pred_by_class[item.class_id] |= item.mask
        for item in gt:
            gt_by_class[item.class_id] |= item.mask
        for class_id in CLASS_NAMES:
            pred_mask, gt_mask = pred_by_class[class_id], gt_by_class[class_id]
            semantic_intersections[class_id] += int(
                np.count_nonzero(pred_mask & gt_mask)
            )
            semantic_unions[class_id] += int(np.count_nonzero(pred_mask | gt_mask))
            pred_boundary = binary_boundary_exact(pred_mask, boundary_width)
            gt_boundary = binary_boundary_exact(gt_mask, boundary_width)
            compatibility_intersections[class_id] += int(
                np.count_nonzero(pred_boundary & gt_boundary)
            )
            compatibility_unions[class_id] += int(
                np.count_nonzero(pred_boundary | gt_boundary)
            )
        ious = pairwise_mask_iou(
            [item.mask for item in predictions], [item.mask for item in gt]
        )
        for pred_index, gt_index, _iou in hungarian_mask_matching(ious, 0.5):
            if predictions[pred_index].class_id != gt[gt_index].class_id:
                continue
            first = binary_boundary_exact(predictions[pred_index].mask, boundary_width)
            second = binary_boundary_exact(gt[gt_index].mask, boundary_width)
            instance_boundary_values.append(
                safe_ratio(
                    int(np.count_nonzero(first & second)),
                    int(np.count_nonzero(first | second)),
                )
            )
    semantic = {
        CLASS_NAMES[class_id]: safe_ratio(
            semantic_intersections[class_id], semantic_unions[class_id]
        )
        for class_id in CLASS_NAMES
    }
    compatibility = [
        safe_ratio(
            compatibility_intersections[class_id], compatibility_unions[class_id]
        )
        for class_id in CLASS_NAMES
        if compatibility_unions[class_id]
    ]
    return {
        "semantic_per_class_pixel_iou": semantic,
        "matched_instance_boundary_iou": (
            float(np.mean(instance_boundary_values))
            if instance_boundary_values
            else 0.0
        ),
        "compatibility_semantic_boundary_iou": (
            float(np.mean(compatibility)) if compatibility else 0.0
        ),
        "boundary_width_px": boundary_width,
        "boundary_kernel_size": 2 * boundary_width + 1,
    }


def binary_boundary_exact(mask: np.ndarray, width: int) -> np.ndarray:
    if width <= 0:
        return mask.astype(bool)
    kernel_size = 2 * width + 1
    eroded = (
        cv2.erode(
            mask.astype(np.uint8),
            np.ones((kernel_size, kernel_size), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    return mask.astype(bool) & ~eroded


def save_error_cases(rows: list[dict[str, Any]], out_dir: Path, *, limit: int) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fp_rows = sorted(
        [row for row in rows if row["metrics"].fp],
        key=lambda row: (
            -row["metrics"].fp,
            row["metrics"].matched_iou_sum,
            row["record"].image_path.stem,
        ),
    )[:limit]
    fn_rows = sorted(
        [row for row in rows if row["metrics"].fn],
        key=lambda row: (
            -row["metrics"].fn,
            row["metrics"].matched_iou_sum,
            row["record"].image_path.stem,
        ),
    )[:limit]
    for kind, selected in (("fp", fp_rows), ("fn", fn_rows)):
        for row in selected:
            save_error_case(row, out_dir / kind / row["record"].image_path.stem)


def save_error_case(row: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    record: DatasetRecord = row["record"]
    with Image.open(record.image_path) as image:
        input_image = image.convert("RGB")
    input_image.save(out_dir / "input.png")
    gt_image = render_instances(input_image.size, row["gt"])
    pred_image = render_instances(input_image.size, row["predictions"])
    gt_image.save(out_dir / "gt.png")
    pred_image.save(out_dir / "prediction.png")
    overlay = Image.blend(input_image, pred_image, 0.45)
    overlay.save(out_dir / "overlay.png")
    metrics: ImageMetrics = row["metrics"]
    write_json(
        out_dir / "details.json",
        {
            "file_name": record.image_path.name,
            "patient_id": record.patient_id,
            "jaw": record.jaw,
            "tp": metrics.tp,
            "fp": metrics.fp,
            "fn": metrics.fn,
            "wrong_class": metrics.wrong_class,
            "error_reasons": dict(metrics.error_reasons),
        },
    )


def render_instances(size: tuple[int, int], instances: Iterable[Any]) -> Image.Image:
    width, height = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    colors = [
        (230, 25, 75),
        (60, 180, 75),
        (255, 225, 25),
        (0, 130, 200),
        (245, 130, 48),
        (145, 30, 180),
    ]
    for index, item in enumerate(instances):
        canvas[item.mask] = colors[index % len(colors)]
    return Image.fromarray(canvas, mode="RGB")


def resolve_release_files(release: dict[str, Any]) -> ReleaseFiles:
    if release.get("assets_dir"):
        assets_dir = Path(release["assets_dir"]).resolve()
        return ReleaseFiles(
            checkpoint=assets_dir / "checkpoints" / "checkpoint.pt",
            inference_config=assets_dir / "config" / "inference_config.json",
            model_info=assets_dir / "model_info.json",
            source_mode="assets_dir",
        )
    model_info_value = release.get("model_info")
    return ReleaseFiles(
        checkpoint=Path(release["checkpoint"]).resolve(),
        inference_config=Path(release["inference_config"]).resolve(),
        model_info=Path(model_info_value).resolve() if model_info_value else None,
        source_mode="explicit_paths",
    )


def verify_release(
    checkpoint: Path,
    model_info: dict[str, Any] | None,
    config: dict[str, Any],
    model_id: str,
    *,
    checkpoint_sha256: str | None = None,
) -> None:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{model_id}: checkpoint missing: {checkpoint}")
    if model_info is not None:
        actual = (checkpoint_sha256 or sha256_file(checkpoint)).upper()
        expected = str(model_info.get("sha256", "")).upper()
        if actual != expected:
            raise ValueError(f"{model_id}: checkpoint SHA-256 mismatch")
        if model_info.get("class_names") != list(CLASS_NAMES.values()):
            raise ValueError(f"{model_id}: class metadata mismatch")
    if config.get("inference", {}).get("retina_masks") is not True:
        raise ValueError(f"{model_id}: retina_masks must be true")


def fingerprint_dataset(records: list[DatasetRecord], data_yaml: str | Path) -> str:
    digest = hashlib.sha256(Path(data_yaml).resolve().read_bytes())
    for record in records:
        stat = record.image_path.stat()
        digest.update(record.image_path.name.encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
        digest.update(record.label_path.read_bytes())
        digest.update(record.patient_id.encode())
        digest.update(record.jaw.encode())
    return digest.hexdigest()


def aggregates_to_json(values: dict[str, AggregateMetrics]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        out[key] = {
            "images": value.images,
            "tp": value.tp,
            "fp": value.fp,
            "fn": value.fn,
            "wrong_class": value.wrong_class,
            "exact_images": value.exact_images,
            "images_with_fp": value.images_with_fp,
            "images_with_fn": value.images_with_fn,
            "images_with_error": value.images_with_error,
            "max_fp": value.max_fp,
            "fp_values": value.fp_values,
            "matched_iou_sum": value.matched_iou_sum,
            "matched_iou_count": value.matched_iou_count,
            "per_class_tp": dict(value.per_class_tp),
            "per_class_fp": dict(value.per_class_fp),
            "per_class_fn": dict(value.per_class_fn),
            "error_reasons": dict(value.error_reasons),
            "image_rows": [image_metrics_to_json(row) for row in value.image_rows],
        }
    return out


def aggregates_from_json(values: dict[str, Any]) -> dict[str, AggregateMetrics]:
    out: dict[str, AggregateMetrics] = {}
    for key, raw in values.items():
        aggregate = AggregateMetrics(
            images=int(raw["images"]),
            tp=int(raw["tp"]),
            fp=int(raw["fp"]),
            fn=int(raw["fn"]),
            wrong_class=int(raw["wrong_class"]),
            exact_images=int(raw["exact_images"]),
            images_with_fp=int(raw["images_with_fp"]),
            images_with_fn=int(raw["images_with_fn"]),
            images_with_error=int(raw["images_with_error"]),
            max_fp=int(raw["max_fp"]),
            fp_values=[int(value) for value in raw["fp_values"]],
            matched_iou_sum=float(raw["matched_iou_sum"]),
            matched_iou_count=int(raw["matched_iou_count"]),
            per_class_tp=Counter(
                {int(k): int(v) for k, v in raw["per_class_tp"].items()}
            ),
            per_class_fp=Counter(
                {int(k): int(v) for k, v in raw["per_class_fp"].items()}
            ),
            per_class_fn=Counter(
                {int(k): int(v) for k, v in raw["per_class_fn"].items()}
            ),
            error_reasons=Counter(
                {str(k): int(v) for k, v in raw["error_reasons"].items()}
            ),
            image_rows=[image_metrics_from_json(row) for row in raw["image_rows"]],
        )
        out[key] = aggregate
    return out


def image_metrics_to_json(value: ImageMetrics) -> dict[str, Any]:
    return {
        "patient_id": value.patient_id,
        "jaw": value.jaw,
        "file_name": value.file_name,
        "tp": value.tp,
        "fp": value.fp,
        "fn": value.fn,
        "wrong_class": value.wrong_class,
        "matched_iou_sum": value.matched_iou_sum,
        "matched_iou_count": value.matched_iou_count,
        "per_class_tp": dict(value.per_class_tp),
        "per_class_fp": dict(value.per_class_fp),
        "per_class_fn": dict(value.per_class_fn),
        "error_reasons": dict(value.error_reasons),
    }


def image_metrics_from_json(raw: dict[str, Any]) -> ImageMetrics:
    return ImageMetrics(
        patient_id=str(raw["patient_id"]),
        jaw=str(raw["jaw"]),
        file_name=str(raw["file_name"]),
        tp=int(raw["tp"]),
        fp=int(raw["fp"]),
        fn=int(raw["fn"]),
        wrong_class=int(raw["wrong_class"]),
        matched_iou_sum=float(raw["matched_iou_sum"]),
        matched_iou_count=int(raw["matched_iou_count"]),
        per_class_tp=Counter({int(k): int(v) for k, v in raw["per_class_tp"].items()}),
        per_class_fp=Counter({int(k): int(v) for k, v in raw["per_class_fp"].items()}),
        per_class_fn=Counter({int(k): int(v) for k, v in raw["per_class_fn"].items()}),
        error_reasons=Counter(
            {str(k): int(v) for k, v in raw["error_reasons"].items()}
        ),
    )


def group_rows_by_patient(rows: list[ImageMetrics]) -> dict[str, list[ImageMetrics]]:
    out: dict[str, list[ImageMetrics]] = defaultdict(list)
    for row in rows:
        out[row.patient_id].append(row)
    return out


def aggregate_sampled_patients(
    rows_by_patient: dict[str, list[ImageMetrics]], sampled: list[str]
) -> AggregateMetrics:
    aggregate = AggregateMetrics()
    for patient_id in sampled:
        for row in rows_by_patient[patient_id]:
            aggregate.add(row, keep_image=False)
    return aggregate


def write_sweep_csv(
    path: Path,
    points: list[SweepPoint],
    metrics: dict[str, AggregateMetrics],
    baseline: AggregateMetrics,
) -> None:
    rows = []
    for point in points:
        if point.key not in metrics:
            continue
        summary = metrics[point.key].summary()
        rows.append(
            {
                **point_to_dict(point),
                **summary,
                "fp_per_image_delta": summary["fp_per_image"]
                - baseline.summary()["fp_per_image"],
                "recall_delta": summary["recall"] - baseline.summary()["recall"],
            }
        )
    write_csv(path, rows)


def write_per_class_csv(
    path: Path, points: list[SweepPoint], metrics: dict[str, AggregateMetrics]
) -> None:
    rows = []
    for point in points:
        if point.key not in metrics:
            continue
        for class_id in CLASS_NAMES:
            rows.append(
                {**point_to_dict(point), **metrics[point.key].class_summary(class_id)}
            )
    write_csv(path, rows)


def write_per_jaw_csv(
    path: Path, points: list[SweepPoint], metrics: dict[str, AggregateMetrics]
) -> None:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for point in points:
        if point.key in seen or point.key not in metrics:
            continue
        seen.add(point.key)
        grouped: dict[str, AggregateMetrics] = defaultdict(AggregateMetrics)
        for image in metrics[point.key].image_rows:
            grouped[image.jaw].add(image, keep_image=False)
        for jaw, aggregate in sorted(grouped.items()):
            rows.append({**point_to_dict(point), "jaw": jaw, **aggregate.summary()})
    write_csv(path, rows)


def write_per_patient_csv(
    path: Path, points: list[SweepPoint], metrics: dict[str, AggregateMetrics]
) -> None:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for point in points:
        if point.key in seen or point.key not in metrics:
            continue
        seen.add(point.key)
        for patient_id, image_rows in sorted(
            group_rows_by_patient(metrics[point.key].image_rows).items()
        ):
            aggregate = AggregateMetrics()
            jaws: set[str] = set()
            for image in image_rows:
                aggregate.add(image, keep_image=False)
                jaws.add(image.jaw)
            rows.append(
                {
                    **point_to_dict(point),
                    "patient_id": patient_id,
                    "jaws": ",".join(sorted(jaws)),
                    **aggregate.summary(),
                }
            )
    write_csv(path, rows)


def write_bootstrap_csv(path: Path, values: dict[str, dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for key, value in sorted(values.items()):
        point = point_from_key(key, keys_to_points({key: AggregateMetrics()}))
        rows.append(
            {
                **point_to_dict(point),
                **{
                    field: json.dumps(item) if isinstance(item, list) else item
                    for field, item in value.items()
                },
            }
        )
    write_csv(path, rows)


def write_per_image_csv(
    path: Path, points: list[SweepPoint], metrics: dict[str, AggregateMetrics]
) -> None:
    rows = []
    seen: set[str] = set()
    for point in points:
        if point.key in seen or point.key not in metrics:
            continue
        seen.add(point.key)
        for value in metrics[point.key].image_rows:
            rows.append(
                {
                    **point_to_dict(point),
                    "patient_id": value.patient_id,
                    "jaw": value.jaw,
                    "file_name": value.file_name,
                    "tp": value.tp,
                    "fp": value.fp,
                    "fn": value.fn,
                    "wrong_class": value.wrong_class,
                    "exact": value.exact,
                    "error_reasons": json.dumps(value.error_reasons, sort_keys=True),
                }
            )
    write_csv(path, rows)


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, rows)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload["baseline_metrics"]
    recommended = payload["recommended_metrics"]
    lines = [
        f"# Inference Calibration: {payload['model_id']}",
        "",
        "> Calibrated on the full Reference validation split; this is not an independent test estimate.",
        "",
        "| Metric | Baseline | Recommended |",
        "|---|---:|---:|",
        f"| FP/image | {baseline['fp_per_image']:.6f} | {recommended['fp_per_image']:.6f} |",
        f"| Recall | {baseline['recall']:.6f} | {recommended['recall']:.6f} |",
        f"| Exact instance-set rate | {baseline['exact_instance_set_rate']:.6f} | {recommended['exact_instance_set_rate']:.6f} |",
        "",
        f"Baseline: `{json.dumps(payload['baseline'], sort_keys=True)}`",
        "",
        f"Recommended: `{json.dumps(payload['recommended'], sort_keys=True)}`",
        "",
        f"Stable improvement: `{payload['selection']['stable_improvement']}`",
        "",
        f"Deployable without runtime change: `{payload['deployable_without_runtime_change']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def point_to_dict(point: SweepPoint) -> dict[str, Any]:
    return {
        "key": point.key,
        "phase": point.phase,
        "conf": point.conf,
        "bbox_nms_iou": point.bbox_nms_iou,
        "mask_nms_iou": point.mask_nms_iou,
        "mask_nms_enabled": point.mask_nms_iou is not None,
    }


def point_from_key(key: str, points: Iterable[SweepPoint]) -> SweepPoint:
    for point in points:
        if point.key == key:
            return point
    raise KeyError(key)


def keys_to_points(metrics: dict[str, AggregateMetrics]) -> list[SweepPoint]:
    points = []
    for key in metrics:
        phase, conf_raw, bbox_raw, mask_raw = key.split(":")
        mask_value = mask_raw.split("=", 1)[1]
        points.append(
            SweepPoint(
                conf=float(conf_raw.split("=", 1)[1]),
                bbox_nms_iou=float(bbox_raw.split("=", 1)[1]),
                mask_nms_iou=None if mask_value == "disabled" else float(mask_value),
                phase=phase,
            )
        )
    return points


def point_sort_key(point: SweepPoint) -> tuple[Any, ...]:
    mask = 2.0 if point.mask_nms_iou is None else point.mask_nms_iou
    return point.bbox_nms_iou, point.conf, mask, point.phase


def normalize_names(value: Any) -> dict[int, str]:
    if isinstance(value, list):
        return {index: str(name) for index, name in enumerate(value)}
    if isinstance(value, dict):
        return {int(index): str(name) for index, name in value.items()}
    raise ValueError(f"Invalid model names: {value!r}")


def mask_distance(first: float | None, second: float | None) -> float:
    if first is None and second is None:
        return 0.0
    if first is None or second is None:
        return 4.0
    return abs(first - second) / 0.1


def intervals_overlap(first: list[float], second: list[float]) -> bool:
    return max(float(first[0]), float(second[0])) <= min(
        float(first[1]), float(second[1])
    )


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def percentile(values: Iterable[float], value: float) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.percentile(array, value)) if array.size else 0.0


def format_float(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def float_list(value: Any, field: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    return [float(item) for item in value]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_payload(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({field for row in rows for field in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
