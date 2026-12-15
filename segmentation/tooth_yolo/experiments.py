from __future__ import annotations

import csv
import json
import time
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .config import deep_merge, load_config, save_config
from .evaluate import run as run_evaluate
from .offline_rotations import verify_offline_rotation_output
from .predict import run as run_predict
from .resplit_dataset import resplit_yolo_dataset
from .train import best_weights_from_train_results, run as run_train


DEFAULT_EXPERIMENTS_CONFIG: dict[str, Any] = {
    "output_root": "runs/tooth_yolo_experiments",
    "base_config": "tooth_yolo/configs/tooth_yolo.yaml",
    "stop_on_error": False,
    "experiments": [],
}


def run(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    config = load_experiments_config(config_path)
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    stop_on_error = bool(config.get("stop_on_error", False))

    summaries: list[dict[str, Any]] = []
    for raw_experiment in config.get("experiments", []):
        experiment = normalize_experiment(raw_experiment)
        if not experiment.get("enabled", True):
            summaries.append(write_skipped_status(output_root, experiment))
            continue
        try:
            summaries.append(run_one_experiment(config, experiment, output_root))
        except Exception as exc:
            failed = write_failed_status(output_root, experiment, exc)
            summaries.append(failed)
            if stop_on_error:
                raise

    leaderboard = write_leaderboard(output_root)
    return {"experiments": summaries, "leaderboard": str(leaderboard)}


def load_experiments_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Experiments config must be a mapping: {path}")
    config = deep_merge(DEFAULT_EXPERIMENTS_CONFIG, raw)
    validate_experiment_names(config.get("experiments", []))
    return config


def normalize_experiment(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Each experiment must be a mapping")
    if not raw.get("name"):
        raise ValueError("Each experiment must have a name")
    name = str(raw["name"])
    if Path(name).name != name or any(ch in name for ch in '<>:"/\\|?*'):
        raise ValueError(f"Experiment name is not filesystem-safe: {name!r}")
    experiment = deepcopy(raw)
    experiment["name"] = name
    return experiment


def validate_experiment_names(experiments: list[dict[str, Any]]) -> None:
    names: set[str] = set()
    for raw in experiments:
        if not isinstance(raw, dict) or not raw.get("name"):
            continue
        name = str(raw["name"])
        if name in names:
            raise ValueError(f"Duplicate experiment name: {name}")
        names.add(name)


def run_one_experiment(
    global_config: dict[str, Any], experiment: dict[str, Any], output_root: Path
) -> dict[str, Any]:
    exp_dir = output_root / experiment["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    status: dict[str, Any] = {
        "experiment_name": experiment["name"],
        "status": "running",
        "experiment_dir": str(exp_dir),
        "started_at_unix": started_at,
    }
    write_status(exp_dir, status)

    base_config = load_config(global_config["base_config"])
    dataset_data_yaml = resolve_dataset(experiment, exp_dir)
    resolved = build_resolved_config(base_config, experiment, exp_dir, dataset_data_yaml)
    save_config(resolved, exp_dir / "resolved_config.yaml")

    train_results = None
    train_cfg = experiment.get("train", {})
    if train_cfg.get("enabled", True):
        train_results = run_train(resolved)
        update_status_with_train_outputs(status, train_results)
        if status.get("best_weights"):
            resolved.setdefault("artifacts", {})["best_weights"] = status["best_weights"]
            save_config(resolved, exp_dir / "resolved_config.yaml")
        write_status(exp_dir, status)

    custom_eval_report: dict[str, Any] | None = None
    custom_eval_cfg = experiment.get("custom_eval", {})
    if custom_eval_cfg.get("enabled", True):
        custom_eval_report = run_custom_eval(resolved, experiment, exp_dir, status)

    predict_cfg = experiment.get("predict", {})
    if predict_cfg.get("enabled", False):
        run_experiment_predict(resolved, experiment, exp_dir, status)

    status["status"] = "completed"
    status["finished_at_unix"] = time.time()
    status["runtime_sec"] = round(status["finished_at_unix"] - started_at, 3)
    if custom_eval_report is not None:
        status["custom_eval_report"] = str((exp_dir / "custom_eval" / "report.json").resolve())
    write_status(exp_dir, status)
    return status


def resolve_dataset(experiment: dict[str, Any], exp_dir: Path) -> Path:
    dataset_cfg = experiment.get("dataset", {})
    mode = str(dataset_cfg.get("mode", "existing")).lower()
    if mode == "existing":
        data_yaml = dataset_cfg.get("data_yaml") or dataset_cfg.get("existing_data_yaml")
        if not data_yaml:
            raise ValueError(f"{experiment['name']}: dataset.data_yaml is required when mode=existing")
        path = Path(data_yaml)
        if not path.exists():
            raise FileNotFoundError(f"{experiment['name']}: dataset data.yaml not found: {path}")
        expected_contract = dataset_cfg.get("rotation_contract_id")
        if expected_contract:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            actual_contract = payload.get("rotation_contract_id")
            if actual_contract != expected_contract:
                raise ValueError(
                    f"{experiment['name']}: rotation contract mismatch: "
                    f"expected {expected_contract!r}, found {actual_contract!r} in {path}"
                )
            dataset_root = path.resolve().parent.parent
            verify_offline_rotation_output(
                dataset_root,
                expected_contract=str(expected_contract),
                mode=str(dataset_cfg.get("verify_mode", "full")),
            )
        return path.resolve()

    if mode == "resplit":
        resplit_cfg = dict(dataset_cfg.get("resplit") or {})
        sources = resplit_cfg.get("sources") or dataset_cfg.get("sources")
        if not sources:
            raise ValueError(f"{experiment['name']}: dataset.resplit.sources must be non-empty")
        out_dir = Path(resplit_cfg.get("out_dir") or exp_dir / "dataset")
        summary = resplit_yolo_dataset(
            source_dataset=sources,
            out_dataset=out_dir,
            val_fraction=float(resplit_cfg.get("val_fraction", dataset_cfg.get("val_fraction", 0.15))),
            fixed_val_cases=resplit_cfg.get("fixed_val_cases", dataset_cfg.get("fixed_val_cases")),
            train_view_policy=str(resplit_cfg.get("train_view_policy", "all_views")),
            train_angles=resplit_cfg.get("train_angles"),
            val_view_policy=str(resplit_cfg.get("val_view_policy", "all_views")),
            val_angles=resplit_cfg.get("val_angles"),
            link_mode=str(resplit_cfg.get("link_mode", "hardlink")),
            seed=int(resplit_cfg.get("seed", 42)),
            overwrite=bool(resplit_cfg.get("overwrite", True)),
            reuse_source_split=bool(resplit_cfg.get("reuse_source_split", False)),
        )
        (exp_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return (out_dir / "data.yaml").resolve()

    raise ValueError(f"{experiment['name']}: unsupported dataset.mode: {mode}")


def build_resolved_config(
    base_config: dict[str, Any], experiment: dict[str, Any], exp_dir: Path, dataset_data_yaml: Path
) -> dict[str, Any]:
    resolved = deepcopy(base_config)
    config_overrides = dict(experiment.get("overrides") or {})
    if config_overrides:
        resolved = deep_merge(resolved, config_overrides)

    augment_overrides = dict(experiment.get("augment") or {})
    if augment_overrides:
        resolved["augment"] = deep_merge(resolved.get("augment", {}), augment_overrides)

    train_overrides = dict(experiment.get("train", {}).get("overrides") or {})
    if not train_overrides.get("data"):
        train_overrides["data"] = str(dataset_data_yaml)
    if not train_overrides.get("project"):
        train_overrides["project"] = str((exp_dir / "ultralytics").resolve())
    if not train_overrides.get("name"):
        train_overrides["name"] = "train"
    resolved["train"] = deep_merge(resolved.get("train", {}), train_overrides)

    custom_eval = dict(experiment.get("custom_eval") or {})
    eval_data = custom_eval.get("data") or resolved["train"]["data"]
    eval_section = {
        "enabled": custom_eval.get("enabled", True),
        "split": custom_eval.get("split", "val"),
        "weights": None,
        "boundary_width_px": custom_eval.get("boundary_width_px", resolved.get("evaluate", {}).get("boundary_width_px", 3)),
        "conf": custom_eval.get("conf", resolved.get("evaluate", {}).get("conf", 0.25)),
        "iou": custom_eval.get("iou", resolved.get("evaluate", {}).get("iou", 0.7)),
        "report_path": str((exp_dir / "custom_eval" / "report.json").resolve()),
        "save_overlay_samples": custom_eval.get("save_overlay_samples", True),
        "overlay_sample_count": custom_eval.get("overlay_sample_count", 50),
        "overlay_dir": str((exp_dir / "custom_eval" / "overlays").resolve()),
    }
    resolved["evaluate"] = deep_merge(resolved.get("evaluate", {}), eval_section)
    resolved.setdefault("experiment", {})
    resolved["experiment"]["train_data"] = str(Path(resolved["train"]["data"]).resolve())
    resolved["experiment"]["custom_eval_data"] = str(Path(str(eval_data)).resolve())
    return resolved


def update_status_with_train_outputs(status: dict[str, Any], train_results: Any) -> None:
    save_dir = get_train_save_dir(train_results)
    if save_dir is not None:
        status["train_save_dir"] = str(save_dir)
        best = save_dir / "weights" / "best.pt"
        last = save_dir / "weights" / "last.pt"
        if best.exists():
            status["best_weights"] = str(best.resolve())
        if last.exists():
            status["last_weights"] = str(last.resolve())
    best_from_helper = best_weights_from_train_results(train_results)
    if best_from_helper is not None:
        status["best_weights"] = str(best_from_helper)


def get_train_save_dir(train_results: Any) -> Path | None:
    save_dir = getattr(train_results, "save_dir", None)
    if save_dir is None and getattr(train_results, "trainer", None) is not None:
        save_dir = getattr(train_results.trainer, "save_dir", None)
    return Path(save_dir).resolve() if save_dir is not None else None


def run_custom_eval(
    resolved: dict[str, Any], experiment: dict[str, Any], exp_dir: Path, status: dict[str, Any]
) -> dict[str, Any]:
    eval_config = deepcopy(resolved)
    custom_eval = dict(experiment.get("custom_eval") or {})
    eval_data = custom_eval.get("data") or resolved["train"]["data"]
    eval_config["train"]["data"] = str(Path(str(eval_data)).resolve())
    eval_config["evaluate"]["weights"] = resolve_experiment_weights(custom_eval.get("weights", "best"), status)
    eval_config["evaluate"]["report_path"] = str((exp_dir / "custom_eval" / "report.json").resolve())
    eval_config["evaluate"]["overlay_dir"] = str((exp_dir / "custom_eval" / "overlays").resolve())
    eval_config["experiment"]["custom_eval_data"] = str(Path(str(eval_data)).resolve())
    report = run_evaluate(eval_config)
    status["custom_eval_data"] = eval_config["experiment"]["custom_eval_data"]
    status["custom_eval_report"] = eval_config["evaluate"]["report_path"]
    return report


def run_experiment_predict(
    resolved: dict[str, Any], experiment: dict[str, Any], exp_dir: Path, status: dict[str, Any]
) -> None:
    predict_cfg = dict(experiment.get("predict") or {})
    images = predict_cfg.get("images")
    if not images:
        raise ValueError(f"{experiment['name']}: predict.enabled=true but predict.images is empty")
    predict_config = deepcopy(resolved)
    predict_config["predict"] = deep_merge(predict_config.get("predict", {}), predict_cfg)
    predict_config["predict"]["images"] = images
    predict_config["predict"]["out_dir"] = str((exp_dir / "predict").resolve())
    predict_config["predict"]["weights"] = resolve_experiment_weights(predict_cfg.get("weights", "best"), status)
    run_predict(predict_config)
    status["predict_dir"] = predict_config["predict"]["out_dir"]


def resolve_experiment_weights(value: Any, status: dict[str, Any]) -> str:
    if value is None or value == "best":
        weights = status.get("best_weights")
        if not weights:
            raise FileNotFoundError("best weights are not available for this experiment")
        return str(weights)
    if value == "last":
        weights = status.get("last_weights")
        if not weights:
            raise FileNotFoundError("last weights are not available for this experiment")
        return str(weights)
    return str(Path(str(value)).resolve())


def write_failed_status(output_root: Path, experiment: dict[str, Any], exc: Exception) -> dict[str, Any]:
    exp_dir = output_root / str(experiment.get("name", "unknown_experiment"))
    exp_dir.mkdir(parents=True, exist_ok=True)
    existing = read_json_if_exists(exp_dir / "status.json") or {}
    status = {
        **existing,
        "experiment_name": experiment.get("name"),
        "status": "failed",
        "experiment_dir": str(exp_dir),
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "finished_at_unix": time.time(),
    }
    write_status(exp_dir, status)
    return status


def write_skipped_status(output_root: Path, experiment: dict[str, Any]) -> dict[str, Any]:
    exp_dir = output_root / str(experiment["name"])
    exp_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "experiment_name": experiment["name"],
        "status": "skipped",
        "experiment_dir": str(exp_dir),
        "reason": "enabled=false",
        "finished_at_unix": time.time(),
    }
    write_status(exp_dir, status)
    return status


def write_status(exp_dir: Path, status: dict[str, Any]) -> None:
    (exp_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def write_leaderboard(output_root: Path) -> Path:
    rows = collect_leaderboard_rows(output_root)
    json_path = output_root / "leaderboard.json"
    csv_path = output_root / "leaderboard.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if not rows:
        csv_path.write_text("experiment_name,status\n", encoding="utf-8")
        return csv_path
    fieldnames = sorted({key for row in rows for key in row})
    preferred = [
        "experiment_name",
        "status",
        "seg_map",
        "seg_map50",
        "seg_map75",
        "box_map",
        "boundary_iou",
        "custom_eval_data",
        "train_data",
        "best_weights",
        "runtime_sec",
    ]
    fieldnames = preferred + [key for key in fieldnames if key not in preferred]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_path


def collect_leaderboard_rows(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for status_path in sorted(output_root.glob("*/status.json")):
        status = json.loads(status_path.read_text(encoding="utf-8"))
        row: dict[str, Any] = {
            "experiment_name": status.get("experiment_name") or status_path.parent.name,
            "status": status.get("status"),
            "experiment_dir": str(status_path.parent),
            "best_weights": status.get("best_weights"),
            "last_weights": status.get("last_weights"),
            "train_save_dir": status.get("train_save_dir"),
            "custom_eval_data": status.get("custom_eval_data"),
            "runtime_sec": status.get("runtime_sec"),
        }
        resolved_path = status_path.parent / "resolved_config.yaml"
        if resolved_path.exists():
            resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
            row["train_data"] = resolved.get("train", {}).get("data")
            row.setdefault("custom_eval_data", resolved.get("experiment", {}).get("custom_eval_data"))
        report_path = status.get("custom_eval_report") or status_path.parent / "custom_eval" / "report.json"
        report = read_json_if_exists(report_path)
        if report:
            row.update(flatten_eval_report(report))
        rows.append(row)
    return rows


def flatten_eval_report(report: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, value in (report.get("ultralytics_results") or {}).items():
        row[key] = value
    if "boundary_iou" in report:
        row["boundary_iou"] = report["boundary_iou"]
    for class_name, value in (report.get("per_class_iou") or {}).items():
        row[f"iou_{class_name}"] = value
    row["eval_weights"] = report.get("weights")
    row["eval_split"] = report.get("split")
    return row


def read_json_if_exists(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    json_path = Path(path)
    if not json_path.exists():
        return None
    return json.loads(json_path.read_text(encoding="utf-8"))
