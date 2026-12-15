from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from .annotations import normalize_class_names
from .evaluation_metrics import SEGMENTATION_METRIC_NAMES, official_segmentation_metrics
from .inference_calibration import (
    AggregateMetrics,
    ImageMetrics,
    SweepPoint,
    compose_predictions,
    evaluate_instances,
    load_yolo_instances,
)
from .predict import result_to_production_candidates, scaled_result_masks


ANGLE_GROUPS = {
    "base": {(0, 0)},
    "phi5": {(5, theta) for theta in (0, 60, 120, 180, 240, 300)},
    "phi10": {(10, theta) for theta in (0, 60, 120, 180, 240, 300)},
    "phi15": {(15, theta) for theta in (0, 60, 120, 180, 240, 300)},
}
ANGLE_GROUPS["all"] = set().union(*ANGLE_GROUPS.values())


def run_multiview_evaluation(
    config_path: str | Path,
    *,
    model_filter: Iterable[str] | None = None,
    scope: str = "pilot",
    overwrite: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if scope not in {"pilot", "full"}:
        raise ValueError("scope must be 'pilot' or 'full'")
    dataset_dir = Path(config["dataset_dir"]).resolve()
    output_root = Path(config["output_root"]).resolve()
    if scope == "full":
        output_root = output_root.parent / f"{output_root.name}_full"
    output_root.mkdir(parents=True, exist_ok=True)

    requested = set(model_filter or [])
    models = []
    for raw in config.get("models") or []:
        if not raw.get("enabled", True):
            continue
        if requested and raw["id"] not in requested:
            continue
        model = dict(raw)
        model["weights"] = str(Path(model["weights"]).resolve())
        if not Path(model["weights"]).is_file():
            raise FileNotFoundError(f"Weights not found for {model['id']}: {model['weights']}")
        models.append(model)
    if requested - {model["id"] for model in models}:
        raise ValueError(f"Unknown/disabled model IDs: {sorted(requested - {model['id'] for model in models})}")
    if not models:
        raise ValueError("No models selected for evaluation")

    records_path = dataset_dir / (
        "validation_records_full.jsonl" if scope == "full" else "validation_records.jsonl"
    )
    records = _load_validation_records(records_path)
    records_by_angle: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_angle[(record["phi"], record["theta"])].append(record)
    expected_angles = sorted(ANGLE_GROUPS["all"])
    if set(records_by_angle) != set(expected_angles):
        raise ValueError(f"Validation angles differ from expected grid: {sorted(records_by_angle)}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to evaluate multiview models") from exc

    eval_cfg = config.get("evaluation") or {}
    class_names = normalize_class_names(config["classes"]["names"])
    official: dict[str, dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)
    custom: dict[str, dict[tuple[int, int], list[ImageMetrics]]] = defaultdict(dict)
    for model_cfg in models:
        model_id = model_cfg["id"]
        print(f"[multiview-eval] Loading {model_id}: {model_cfg['weights']}", flush=True)
        model = YOLO(model_cfg["weights"])
        for angle in expected_angles:
            angle_name = _angle_name(angle)
            model_dir = output_root / model_id
            official_path = model_dir / "official" / f"{angle_name}.json"
            custom_path = model_dir / "custom" / f"{angle_name}.jsonl"
            if official_path.exists() and not overwrite:
                official[model_id][angle] = json.loads(official_path.read_text(encoding="utf-8"))
            else:
                data_yaml = _validation_yaml(dataset_dir, angle, scope)
                metrics = model.val(
                    data=str(data_yaml),
                    split="val",
                    imgsz=int(eval_cfg.get("imgsz", 1024)),
                    batch=int(eval_cfg.get("batch", 14)),
                    device=eval_cfg.get("device", 0),
                    iou=float(eval_cfg.get("bbox_nms_iou", 0.7)),
                    plots=bool(eval_cfg.get("plots_base", True) and angle == (0, 0)),
                    project=str(model_dir / "ultralytics"),
                    name=f"val_{angle_name}",
                    exist_ok=True,
                    verbose=False,
                )
                payload = _official_metrics(metrics, class_names)
                official_path.parent.mkdir(parents=True, exist_ok=True)
                official_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                official[model_id][angle] = payload
                del metrics
            if custom_path.exists() and not overwrite:
                custom[model_id][angle] = _load_image_metrics(custom_path)
            else:
                rows = _evaluate_custom_angle(
                    model,
                    records_by_angle[angle],
                    eval_cfg=eval_cfg,
                    class_names=class_names,
                )
                custom_path.parent.mkdir(parents=True, exist_ok=True)
                _write_image_metrics(custom_path, rows, angle)
                custom[model_id][angle] = rows
            print(f"[multiview-eval] {model_id} {angle_name} complete", flush=True)

    per_angle_rows, per_class_rows = _per_angle_tables(models, official, custom, class_names)
    group_rows, group_class_rows = _group_tables(models, official, custom, class_names)
    bootstrap_rows = _bootstrap_comparisons(
        models,
        custom,
        iterations=int(eval_cfg.get("bootstrap_iterations", 1000)),
        seed=int(eval_cfg.get("bootstrap_seed", 42)),
    )
    _write_csv(output_root / "per_angle.csv", per_angle_rows)
    _write_csv(output_root / "per_class.csv", [*per_class_rows, *group_class_rows])
    _write_csv(output_root / "group_summary.csv", group_rows)
    _write_csv(output_root / "bootstrap.csv", bootstrap_rows)
    recommendation = _write_comparison(
        output_root / "comparison.md", models, group_rows, bootstrap_rows, scope
    )
    summary = {
        "scope": scope,
        "models": [model["id"] for model in models],
        "validation_records": len(records),
        "validation_patients": len({record["patient_id"] for record in records}),
        "output_root": str(output_root),
        "recommendation": recommendation,
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _evaluate_custom_angle(
    model: Any,
    records: list[dict[str, Any]],
    *,
    eval_cfg: dict[str, Any],
    class_names: dict[int, str],
) -> list[ImageMetrics]:
    point = SweepPoint(
        conf=float(eval_cfg.get("conf", 0.25)),
        bbox_nms_iou=float(eval_cfg.get("bbox_nms_iou", 0.7)),
        mask_nms_iou=float(eval_cfg.get("mask_nms_iou", 0.8)),
    )
    inference_config = {
        "instance_filter": {
            "min_visible_pixels": int(eval_cfg.get("min_visible_pixels", 32)),
            "min_retained_fraction": float(eval_cfg.get("min_retained_fraction", 0.01)),
        }
    }
    prediction_batch = int(eval_cfg.get("prediction_batch", eval_cfg.get("batch", 14)))
    if prediction_batch <= 0:
        raise ValueError("evaluation.prediction_batch must be positive")
    rows: list[ImageMetrics] = []
    for record_batch in _chunks(records, prediction_batch):
        # Ultralytics treats a Python list as one in-memory batch and ignores the
        # batch argument, so the list itself must be bounded explicitly.
        results = model.predict(
            source=[str(record["image_path"]) for record in record_batch],
            imgsz=int(eval_cfg.get("imgsz", 1024)),
            conf=point.conf,
            iou=point.bbox_nms_iou,
            device=eval_cfg.get("device", 0),
            batch=prediction_batch,
            rect=False,
            retina_masks=True,
            agnostic_nms=False,
            max_det=int(eval_cfg.get("max_det", 300)),
            stream=True,
            save=False,
            verbose=False,
        )
        for result, record in _pair_results_with_records(results, record_batch):
            height, width = (int(value) for value in result.orig_shape)
            predictions = compose_predictions(
                result_to_production_candidates(result, class_names),
                scaled_result_masks(result),
                (height, width),
                point,
                inference_config,
            )
            ground_truth = load_yolo_instances(Path(record["label_path"]), width, height)
            rows.append(
                evaluate_instances(
                    predictions,
                    ground_truth,
                    patient_id=record["patient_id"],
                    jaw=record["jaw"],
                    file_name=Path(record["image_path"]).name,
                    match_iou=float(eval_cfg.get("match_iou", 0.5)),
                    localization_iou=float(eval_cfg.get("localization_iou", 0.1)),
                )
            )
    if len(rows) != len(records):
        raise RuntimeError(f"Expected {len(records)} custom predictions, received {len(rows)}")
    return rows


def _chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _pair_results_with_records(results: Iterable[Any], records: list[dict[str, Any]]) -> Iterable[tuple[Any, dict[str, Any]]]:
    result_count = 0
    for result_count, result in enumerate(results, start=1):
        if result_count > len(records):
            raise RuntimeError(
                f"Prediction batch returned more results than inputs: expected {len(records)}"
            )
        # List inputs are converted to in-memory PIL images by Ultralytics, which
        # replaces their paths with image0.jpg, image1.jpg, etc. Ordering is kept.
        yield result, records[result_count - 1]
    if result_count != len(records):
        raise RuntimeError(
            f"Prediction batch returned {result_count} results for {len(records)} inputs"
        )


def _official_metrics(metrics: Any, class_names: dict[int, str]) -> dict[str, Any]:
    return official_segmentation_metrics(metrics, class_names)


def _metric_values(values: list[float]) -> dict[str, float]:
    return dict(zip(SEGMENTATION_METRIC_NAMES, values, strict=True))


def _per_angle_tables(
    models: list[dict[str, Any]],
    official: dict[str, dict[tuple[int, int], dict[str, Any]]],
    custom: dict[str, dict[tuple[int, int], list[ImageMetrics]]],
    class_names: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    for model in models:
        model_id = model["id"]
        for angle in sorted(official[model_id]):
            aggregate = _aggregate(custom[model_id][angle])
            row = {
                "model_id": model_id,
                "scope": "angle",
                "phi": angle[0],
                "theta": angle[1],
                **official[model_id][angle]["overall"],
                **_prefixed(aggregate.summary(), "instance_"),
            }
            rows.append(row)
            for class_id, class_name in sorted(class_names.items()):
                class_rows.append(
                    {
                        "model_id": model_id,
                        "scope": "angle",
                        "group": "",
                        "phi": angle[0],
                        "theta": angle[1],
                        "class_id": class_id,
                        "class_name": class_name,
                        **official[model_id][angle]["per_class"][class_name],
                        **_prefixed(aggregate.class_summary(class_id), "instance_"),
                    }
                )
    return rows, class_rows


def _group_tables(
    models: list[dict[str, Any]],
    official: dict[str, dict[tuple[int, int], dict[str, Any]]],
    custom: dict[str, dict[tuple[int, int], list[ImageMetrics]]],
    class_names: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    for model in models:
        model_id = model["id"]
        for group_name, angles in ANGLE_GROUPS.items():
            angle_payloads = [official[model_id][angle]["overall"] for angle in sorted(angles)]
            metric_keys = list(angle_payloads[0])
            macro = {key: float(np.mean([payload[key] for payload in angle_payloads])) for key in metric_keys}
            worst_angle = min(
                angles,
                key=lambda angle: official[model_id][angle]["overall"]["mask_map50_95"],
            )
            image_rows = [row for angle in angles for row in custom[model_id][angle]]
            aggregate = _aggregate(image_rows)
            rows.append(
                {
                    "model_id": model_id,
                    "group": group_name,
                    "angles": len(angles),
                    **macro,
                    "worst_phi": worst_angle[0],
                    "worst_theta": worst_angle[1],
                    "worst_mask_map50_95": official[model_id][worst_angle]["overall"]["mask_map50_95"],
                    **_prefixed(aggregate.summary(), "instance_"),
                }
            )
            for class_id, class_name in sorted(class_names.items()):
                class_payloads = [
                    official[model_id][angle]["per_class"][class_name] for angle in sorted(angles)
                ]
                class_macro = {
                    key: _optional_mean([payload[key] for payload in class_payloads])
                    for key in metric_keys
                }
                class_rows.append(
                    {
                        "model_id": model_id,
                        "scope": "group",
                        "group": group_name,
                        "phi": "",
                        "theta": "",
                        "class_id": class_id,
                        "class_name": class_name,
                        **class_macro,
                        **_prefixed(aggregate.class_summary(class_id), "instance_"),
                    }
                )
    return rows, class_rows


def _optional_mean(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _bootstrap_comparisons(
    models: list[dict[str, Any]],
    custom: dict[str, dict[tuple[int, int], list[ImageMetrics]]],
    *,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    model_ids = {model["id"] for model in models}
    pairs = [
        ("d_base", "e_production_v2"),
        ("a_phi15", "d_base"),
        ("b_phi10_phi15", "a_phi15"),
        ("c_all", "b_phi10_phi15"),
    ]
    rows: list[dict[str, Any]] = []
    for challenger, reference in pairs:
        if challenger not in model_ids or reference not in model_ids:
            continue
        for group_name, angles in ANGLE_GROUPS.items():
            challenger_rows = [row for angle in angles for row in custom[challenger][angle]]
            reference_rows = [row for angle in angles for row in custom[reference][angle]]
            rows.append(
                {
                    "challenger": challenger,
                    "reference": reference,
                    "group": group_name,
                    **_paired_bootstrap(challenger_rows, reference_rows, iterations, seed),
                }
            )
    return rows


def _paired_bootstrap(
    challenger: list[ImageMetrics],
    reference: list[ImageMetrics],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    challenger_by_patient = _rows_by_patient(challenger)
    reference_by_patient = _rows_by_patient(reference)
    patients = sorted(challenger_by_patient)
    if set(patients) != set(reference_by_patient):
        raise ValueError("Paired bootstrap model coverage differs")
    rng = np.random.default_rng(seed)
    f1_delta: list[float] = []
    fp_delta: list[float] = []
    fn_delta: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(patients, size=len(patients), replace=True).tolist()
        challenger_summary = _aggregate(
            [row for patient in sampled for row in challenger_by_patient[patient]]
        ).summary()
        reference_summary = _aggregate(
            [row for patient in sampled for row in reference_by_patient[patient]]
        ).summary()
        f1_delta.append(challenger_summary["f1"] - reference_summary["f1"])
        fp_delta.append(challenger_summary["fp_per_image"] - reference_summary["fp_per_image"])
        fn_delta.append(challenger_summary["fn_per_image"] - reference_summary["fn_per_image"])
    return {
        "iterations": iterations,
        "patients": len(patients),
        "f1_delta_mean": float(np.mean(f1_delta)),
        "f1_delta_ci95_low": float(np.percentile(f1_delta, 2.5)),
        "f1_delta_ci95_high": float(np.percentile(f1_delta, 97.5)),
        "fp_per_image_delta_mean": float(np.mean(fp_delta)),
        "fp_delta_ci95_low": float(np.percentile(fp_delta, 2.5)),
        "fp_delta_ci95_high": float(np.percentile(fp_delta, 97.5)),
        "fn_per_image_delta_mean": float(np.mean(fn_delta)),
        "fn_delta_ci95_low": float(np.percentile(fn_delta, 2.5)),
        "fn_delta_ci95_high": float(np.percentile(fn_delta, 97.5)),
    }


def _write_comparison(
    path: Path,
    models: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    scope: str,
) -> str | None:
    lookup = {(row["model_id"], row["group"]): row for row in group_rows}
    bootstrap = {
        (row["challenger"], row["reference"], row["group"]): row
        for row in bootstrap_rows
    }
    lines = [
        f"# Stage I Multiview Ablation ({scope})",
        "",
        "Ultralytics mask mAP50-95 is reported as the primary quality diagnostic. "
        "Automatic arm selection uses paired patient-bootstrap instance F1 so that its uncertainty is explicit.",
        "",
        "| Model | Base | Phi 5 | Phi 10 | Phi 15 | Worst angle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        model_id = model["id"]
        values = [lookup[(model_id, group)]["mask_map50_95"] for group in ("base", "phi5", "phi10", "phi15")]
        worst = lookup[(model_id, "all")]["worst_mask_map50_95"]
        lines.append(
            f"| {model_id} | {values[0]:.5f} | {values[1]:.5f} | {values[2]:.5f} | {values[3]:.5f} | {worst:.5f} |"
        )

    recommendation: str | None = None
    model_ids = {model["id"] for model in models}
    required = {"e_production_v2", "d_base", "a_phi15", "b_phi10_phi15", "c_all"}
    lines.extend(["", "## Decision", ""])
    if not required.issubset(model_ids):
        lines.append("Automatic arm selection requires all five pilot models.")
    else:
        current = "d_base"
        a_ok = _bootstrap_noninferior(
            bootstrap, "a_phi15", "d_base", "base"
        ) and _bootstrap_improves(bootstrap, "a_phi15", "d_base", "phi15")
        if a_ok:
            current = "a_phi15"
        b_improves = any(
            _bootstrap_improves(bootstrap, "b_phi10_phi15", "a_phi15", group)
            for group in ("phi5", "phi10")
        )
        b_ok = (
            a_ok
            and _bootstrap_noninferior(
                bootstrap, "b_phi10_phi15", "a_phi15", "base"
            )
            and b_improves
        )
        if b_ok:
            current = "b_phi10_phi15"
        c_improves_outside_phi5 = any(
            _bootstrap_improves(bootstrap, "c_all", "b_phi10_phi15", group)
            for group in ("phi10", "phi15")
        )
        c_ok = (
            b_ok
            and _bootstrap_noninferior(
                bootstrap, "c_all", "b_phi10_phi15", "base"
            )
            and c_improves_outside_phi5
        )
        if c_ok:
            current = "c_all"
        recommendation = current
        lines.extend(
            [
                f"Recommended pilot arm: **{current}**.",
                "",
                f"- A accepted over D: {a_ok}",
                f"- B accepted over A: {b_ok}",
                f"- C accepted over B outside its seen phi=5 ring: {c_ok}",
                "- Non-inferiority uses the lower 95% CI of base F1 delta with a -0.005 margin.",
                "- Improvement requires the lower 95% CI of the paired F1 delta to be above zero.",
                "- Confirm production v2 and the recommended arm on the full Reference validation scope.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return recommendation


def _bootstrap_noninferior(
    bootstrap: dict[tuple[str, str, str], dict[str, Any]],
    challenger: str,
    reference: str,
    group: str,
    margin: float = 0.005,
) -> bool:
    row = bootstrap[(challenger, reference, group)]
    return float(row["f1_delta_ci95_low"]) >= -margin


def _bootstrap_improves(
    bootstrap: dict[tuple[str, str, str], dict[str, Any]],
    challenger: str,
    reference: str,
    group: str,
) -> bool:
    row = bootstrap[(challenger, reference, group)]
    return float(row["f1_delta_ci95_low"]) > 0.0


def _aggregate(rows: Iterable[ImageMetrics]) -> AggregateMetrics:
    aggregate = AggregateMetrics()
    for row in rows:
        aggregate.add(row)
    return aggregate


def _rows_by_patient(rows: Iterable[ImageMetrics]) -> dict[str, list[ImageMetrics]]:
    grouped: dict[str, list[ImageMetrics]] = defaultdict(list)
    for row in rows:
        grouped[row.patient_id].append(row)
    return dict(grouped)


def _write_image_metrics(path: Path, rows: list[ImageMetrics], angle: tuple[int, int]) -> None:
    payloads = []
    for row in rows:
        payloads.append(
            json.dumps(
                {
                    "patient_id": row.patient_id,
                    "jaw": row.jaw,
                    "file_name": row.file_name,
                    "phi": angle[0],
                    "theta": angle[1],
                    "tp": row.tp,
                    "fp": row.fp,
                    "fn": row.fn,
                    "wrong_class": row.wrong_class,
                    "matched_iou_sum": row.matched_iou_sum,
                    "matched_iou_count": row.matched_iou_count,
                    "per_class_tp": dict(row.per_class_tp),
                    "per_class_fp": dict(row.per_class_fp),
                    "per_class_fn": dict(row.per_class_fn),
                    "error_reasons": dict(row.error_reasons),
                },
                sort_keys=True,
            )
        )
    path.write_text("\n".join(payloads) + ("\n" if payloads else ""), encoding="utf-8")


def _load_image_metrics(path: Path) -> list[ImageMetrics]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        row = ImageMetrics(raw["patient_id"], raw["jaw"], raw["file_name"])
        for key in ("tp", "fp", "fn", "wrong_class", "matched_iou_count"):
            setattr(row, key, int(raw[key]))
        row.matched_iou_sum = float(raw["matched_iou_sum"])
        row.per_class_tp = Counter({int(k): int(v) for k, v in raw["per_class_tp"].items()})
        row.per_class_fp = Counter({int(k): int(v) for k, v in raw["per_class_fp"].items()})
        row.per_class_fn = Counter({int(k): int(v) for k, v in raw["per_class_fn"].items()})
        row.error_reasons = Counter({str(k): int(v) for k, v in raw["error_reasons"].items()})
        rows.append(row)
    return rows


def _load_validation_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Validation records not found: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for record in records:
        record["phi"] = int(record["phi"])
        record["theta"] = int(record["theta"])
        if not Path(record["image_path"]).is_file() or not Path(record["label_path"]).is_file():
            raise FileNotFoundError(f"Missing validation image/label: {record}")
    return records


def _validation_yaml(dataset_dir: Path, angle: tuple[int, int], scope: str) -> Path:
    base = dataset_dir / "data"
    if scope == "full":
        base = base / "full"
    path = base / f"val_{_angle_name(angle)}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Validation data YAML not found: {path}")
    return path


def _angle_name(angle: tuple[int, int]) -> str:
    return f"phi_{angle[0]}_theta_{angle[1]}"


def _prefixed(values: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in values.items() if key != "error_reasons"}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
