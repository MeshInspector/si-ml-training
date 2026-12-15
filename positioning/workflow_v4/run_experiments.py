from __future__ import annotations

import argparse
import copy
import importlib
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import yaml

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover

    def tqdm(x, **kwargs):  # type: ignore
        return x


TOP_LEVEL_REQUIRED = {"sweep_name", "post_train_defaults", "experiments"}
TOP_LEVEL_ALLOWED = {
    "sweep_name",
    "workspace_root",
    "python_executable",
    "runs_root",
    "continue_on_error",
    "post_train_defaults",
    "experiments",
}
POST_DEFAULTS_ALLOWED = {
    "run_evaluation",
    "checkpoint_kind",
    "compare_checkpoint_kinds",
    "eval_splits",
    "case_split_subset_for_artifacts",
    "inference_from_snapshot_dataset",
    "compute_collision_proxy",
    "collision_proxy_margin_mm",
    "collision_proxy_max_points_per_tooth",
    "cross_jaw_max_points_per_tooth",
    "cross_jaw_pair_top_k",
    "cross_jaw_collision_threshold_mm",
    "case_extrema_top_k",
    "export_revision_json",
    "export_target_revision_json",
    "output_space",
    "single_batch",
    "identity_shift_mm_threshold",
    "identity_rot_deg_threshold",
    "locked_eval_manifests",
}
EXPERIMENT_REQUIRED = {"id", "module_dir", "base_train_config", "train_overrides"}
EXPERIMENT_ALLOWED = {
    "id",
    "module_dir",
    "base_train_config",
    "train_overrides",
    "run_evaluation",
    "checkpoint_kind",
    "compare_checkpoint_kinds",
    "eval_splits",
    "case_split_subset_for_artifacts",
    "inference_from_snapshot_dataset",
    "compute_collision_proxy",
    "collision_proxy_margin_mm",
    "collision_proxy_max_points_per_tooth",
    "cross_jaw_max_points_per_tooth",
    "cross_jaw_pair_top_k",
    "cross_jaw_collision_threshold_mm",
    "case_extrema_top_k",
    "export_revision_json",
    "export_target_revision_json",
    "output_space",
    "single_batch",
    "identity_shift_mm_threshold",
    "identity_rot_deg_threshold",
    "locked_eval_manifests",
    "evaluation_overrides",
}
CASE_SPLIT_ALLOWED = {"train", "val", "all"}
EVAL_SPLIT_ALLOWED = {"train", "val", "test", "all"}
CHECKPOINT_KIND_ALLOWED = {"best", "last", "best_task", "best_task_2", "best_task_3"}
OUTPUT_SPACE_ALLOWED = {"world", "normalized"}
INFERENCE_RUNTIME_REQUIRED_FIELDS = {
    "use_train_snapshot",
    "train_run_id",
    "checkpoint_kind",
    "use_case_split",
    "case_split_subset",
    "case_split_run_id",
    "case_split_path",
}


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "run"


def _read_yaml(path: Path) -> Dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return dict(payload)


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(payload), f, sort_keys=False, allow_unicode=False)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _as_dict(value: Any, *, field_name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping, got {type(value)}")
    return dict(value)


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, Mapping) and isinstance(override, Mapping):
        out: Dict[str, Any] = dict(base)
        for key, val in override.items():
            out[key] = _deep_merge(out[key], val) if key in out else copy.deepcopy(val)
        return out
    return copy.deepcopy(override)


def _coerce_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be bool, got {type(value)}")


def _coerce_int(value: Any, *, field_name: str, min_value: Optional[int] = None) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be int-compatible, got: {value}") from None
    if (min_value is not None) and (out < min_value):
        raise ValueError(f"{field_name} must be >= {min_value}, got: {out}")
    return out


def _coerce_float(
    value: Any, *, field_name: str, min_value: Optional[float] = None
) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{field_name} must be float-compatible, got: {value}"
        ) from None
    if (min_value is not None) and (out < min_value):
        raise ValueError(f"{field_name} must be >= {min_value}, got: {out}")
    return out


def _ensure_enum(value: Any, allowed: Iterable[str], *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be string, got {type(value)}")
    lowered = value.strip().lower()
    if lowered not in set(allowed):
        raise ValueError(
            f"{field_name} must be one of {sorted(set(allowed))}, got: {value}"
        )
    return lowered


def _coerce_eval_splits(value: Any, *, field_name: str) -> list[str]:
    if isinstance(value, str):
        raw = [v.strip().lower() for v in value.split(",") if v.strip()]
    elif isinstance(value, list):
        raw = [str(v).strip().lower() for v in value if str(v).strip()]
    else:
        raise ValueError(f"{field_name} must be string or list, got: {type(value)}")
    if len(raw) == 0:
        raise ValueError(f"{field_name} must not be empty")
    for split in raw:
        if split not in EVAL_SPLIT_ALLOWED:
            raise ValueError(
                f"{field_name} contains unsupported split: {split}. Allowed={sorted(EVAL_SPLIT_ALLOWED)}"
            )
    out: list[str] = []
    seen: set[str] = set()
    for split in raw:
        if split in seen:
            continue
        seen.add(split)
        out.append(split)
    return out


def _coerce_checkpoint_kinds(
    value: Any, *, field_name: str, allow_empty: bool = True
) -> list[str]:
    if value is None:
        raw: list[str] = []
    elif isinstance(value, str):
        raw = [v.strip().lower() for v in value.split(",") if v.strip()]
    elif isinstance(value, list):
        raw = [str(v).strip().lower() for v in value if str(v).strip()]
    else:
        raise ValueError(f"{field_name} must be string/list/null, got: {type(value)}")

    if (not allow_empty) and (len(raw) == 0):
        raise ValueError(f"{field_name} must not be empty")

    out: list[str] = []
    seen: set[str] = set()
    for kind in raw:
        if kind not in CHECKPOINT_KIND_ALLOWED:
            raise ValueError(
                f"{field_name} contains unsupported checkpoint kind: {kind}. "
                f"Allowed={sorted(CHECKPOINT_KIND_ALLOWED)}"
            )
        if kind in seen:
            continue
        seen.add(kind)
        out.append(kind)
    return out


def _resolve_path(raw: str, *, root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = (root / path).resolve()
    return path


def _module_import_path(module_dir: Path, workspace_root: Path) -> str:
    try:
        rel = module_dir.resolve().relative_to(workspace_root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"module_dir must be inside workspace_root. module_dir={module_dir} workspace_root={workspace_root}"
        ) from exc
    return ".".join(rel.parts)


def _runtime_fields(
    module_dir: Path, workspace_root: Path, config_class: str = "RuntimeConfig"
) -> tuple[set[str], Optional[str]]:
    dotted = _module_import_path(module_dir, workspace_root)
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))
    try:
        mod = importlib.import_module(f"{dotted}.engine.config")
    except Exception as exc:  # pragma: no cover - import depends on local env
        return (
            set(),
            f"failed to import {dotted}.engine.config: {type(exc).__name__}: {exc}",
        )
    runtime_cfg = getattr(mod, config_class, None)
    fields = (
        getattr(runtime_cfg, "__dataclass_fields__", {})
        if runtime_cfg is not None
        else {}
    )
    return set(fields.keys()), None


def _check_unknown_keys(
    payload: Mapping[str, Any], allowed: set[str], *, where: str
) -> None:
    unknown = sorted(set(payload.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {where}: {unknown}")


def _build_stage_result_base(stage_name: str) -> Dict[str, Any]:
    return {
        "stage": stage_name,
        "status": "pending",
        "started_at": None,
        "finished_at": None,
        "duration_sec": None,
        "return_code": None,
        "command": None,
        "error": None,
    }


def _run_command(
    *,
    stage_name: str,
    command: list[str],
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    dry_run: bool,
) -> Dict[str, Any]:
    result = _build_stage_result_base(stage_name)
    result["command"] = command
    if dry_run:
        print(f"[dry-run] {shlex.join(command)}")
        result["status"] = "planned"
        result["started_at"] = _now_iso()
        result["finished_at"] = _now_iso()
        result["duration_sec"] = 0.0
        return result

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result["started_at"] = _now_iso()
    with stdout_path.open("w", encoding="utf-8") as out_f, stderr_path.open(
        "w", encoding="utf-8"
    ) as err_f:
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=out_f,
            stderr=err_f,
            text=True,
        )
        return_code = proc.wait()
    finished = time.time()
    result["finished_at"] = _now_iso()
    result["duration_sec"] = round(float(finished - started), 3)
    result["return_code"] = int(return_code)
    result["status"] = "success" if return_code == 0 else "failed"
    if return_code != 0:
        result["error"] = f"non-zero exit code: {return_code}"
    return result


def _detect_run_name(
    *,
    merged_train_cfg: Dict[str, Any],
    sweep_name: str,
    experiment_id: str,
    train_overrides: Mapping[str, Any],
) -> str:
    training = merged_train_cfg.setdefault("training", {})
    if not isinstance(training, MutableMapping):
        raise ValueError("training section must be a mapping after merge")
    explicit_run_name = False
    if isinstance(train_overrides.get("training"), Mapping):
        explicit_run_name = "run_name" in set(train_overrides["training"].keys())

    if not explicit_run_name:
        training["run_name"] = (
            f"{_sanitize_name(sweep_name)}__{_sanitize_name(experiment_id)}"
        )

    run_name_raw = str(training.get("run_name", "") or "").strip()
    if not run_name_raw:
        run_name_raw = f"{_sanitize_name(sweep_name)}__{_sanitize_name(experiment_id)}"
        training["run_name"] = run_name_raw
    return run_name_raw


def _resolve_train_artifacts(
    *,
    module_dir: Path,
    train_cfg: Mapping[str, Any],
    run_name: str,
    checkpoint_kind: str,
    dry_run: bool,
) -> Dict[str, Any]:
    training = _as_dict(train_cfg.get("training", {}), field_name="training")
    log_dir_raw = str(training.get("log_dir", "train_logs"))
    checkpoint_dir_raw = str(training.get("checkpoint_dir", "checkpoints"))
    log_root = _resolve_path(log_dir_raw, root=module_dir)
    ckpt_root = _resolve_path(checkpoint_dir_raw, root=module_dir)

    run_log_dir = log_root / run_name
    config_snapshot = run_log_dir / "config_snapshot.json"
    summary_json = run_log_dir / "summary.json"
    split_primary = run_log_dir / "training_case_split.json"
    split_fallback = run_log_dir / "case_split.json"
    split_path = (
        split_primary if (dry_run or split_primary.exists()) else split_fallback
    )

    checkpoint_path = (ckpt_root / run_name / f"{checkpoint_kind}.pt").resolve()
    if (not dry_run) and summary_json.exists():
        try:
            summary = json.loads(summary_json.read_text(encoding="utf-8"))
            summary_key_map = {
                "best": "best_checkpoint",
                "last": "last_checkpoint",
                "best_task": "best_task_checkpoint",
                "best_task_2": "best_task_2_checkpoint",
                "best_task_3": "best_task_3_checkpoint",
            }
            key = summary_key_map.get(checkpoint_kind, "best_checkpoint")
            raw = str(summary.get(key, "") or "").strip()
            if (checkpoint_kind in {"best_task", "best_task_2", "best_task_3"}) and (not raw):
                raise ValueError(
                    f"Requested checkpoint_kind={checkpoint_kind} but summary has no {key}. "
                    f"Either enable training.save_{checkpoint_kind}=true or set checkpoint_kind=best."
                )
            if raw:
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = (module_dir / candidate).resolve()
                if candidate.exists():
                    checkpoint_path = candidate
        except Exception as exc:
            raise ValueError(
                f"Failed to resolve checkpoint path for run={run_name}, checkpoint_kind={checkpoint_kind}: {exc}"
            ) from exc
    if (
        (not dry_run)
        and (checkpoint_kind in {"best_task", "best_task_2", "best_task_3"})
        and (not checkpoint_path.exists())
    ):
        raise ValueError(
            f"Requested checkpoint_kind={checkpoint_kind} but checkpoint file is missing: "
            f"{checkpoint_path}. Either enable training.save_{checkpoint_kind}=true or "
            "set checkpoint_kind=best."
        )

    return {
        "run_name": run_name,
        "run_log_dir": str(run_log_dir),
        "config_snapshot_json": str(config_snapshot),
        "train_summary_json": str(summary_json),
        "case_split_json": str(split_path),
        "checkpoint_path": str(checkpoint_path),
    }


def _resolve_optional_checkpoint_path(
    *,
    module_dir: Path,
    train_cfg: Mapping[str, Any],
    run_name: str,
    checkpoint_kind: str,
    dry_run: bool,
) -> tuple[Optional[Path], Optional[str]]:
    training = _as_dict(train_cfg.get("training", {}), field_name="training")
    log_dir_raw = str(training.get("log_dir", "train_logs"))
    checkpoint_dir_raw = str(training.get("checkpoint_dir", "checkpoints"))
    log_root = _resolve_path(log_dir_raw, root=module_dir)
    ckpt_root = _resolve_path(checkpoint_dir_raw, root=module_dir)

    run_log_dir = log_root / run_name
    summary_json = run_log_dir / "summary.json"
    checkpoint_path = (ckpt_root / run_name / f"{checkpoint_kind}.pt").resolve()

    if summary_json.exists():
        try:
            summary = json.loads(summary_json.read_text(encoding="utf-8"))
            summary_key_map = {
                "best": "best_checkpoint",
                "last": "last_checkpoint",
                "best_task": "best_task_checkpoint",
                "best_task_2": "best_task_2_checkpoint",
                "best_task_3": "best_task_3_checkpoint",
            }
            key = summary_key_map.get(checkpoint_kind, "best_checkpoint")
            raw = str(summary.get(key, "") or "").strip()
            if raw:
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = (module_dir / candidate).resolve()
                checkpoint_path = candidate
            elif checkpoint_kind in {"best_task", "best_task_2", "best_task_3"}:
                return (
                    None,
                    f"{checkpoint_kind} checkpoint is unavailable in summary "
                    f"(training.save_{checkpoint_kind} may be disabled)",
                )
        except Exception as exc:
            return (
                None,
                f"failed to parse train summary for {checkpoint_kind}: "
                f"{type(exc).__name__}: {exc}",
            )

    if dry_run:
        return checkpoint_path, None
    if checkpoint_path.exists():
        return checkpoint_path, None
    if checkpoint_kind in {"best_task", "best_task_2", "best_task_3"}:
        return (
            None,
            f"{checkpoint_kind} checkpoint file is missing: {checkpoint_path}",
        )
    return (
        None,
        f"{checkpoint_kind} checkpoint file is missing: {checkpoint_path}",
    )


def _validate_sweep(payload: Dict[str, Any]) -> Dict[str, Any]:
    helper_keys = {key for key in payload.keys() if str(key).startswith("_")}
    payload_main = {k: v for k, v in payload.items() if k not in helper_keys}

    missing = sorted(TOP_LEVEL_REQUIRED - set(payload_main.keys()))
    if missing:
        raise ValueError(f"Sweep YAML is missing required keys: {missing}")
    _check_unknown_keys(payload_main, TOP_LEVEL_ALLOWED, where="sweep root")

    if not isinstance(payload_main["sweep_name"], str) or not payload_main["sweep_name"].strip():
        raise ValueError("sweep_name must be non-empty string")

    post_defaults = _as_dict(
        payload_main.get("post_train_defaults", {}), field_name="post_train_defaults"
    )
    _check_unknown_keys(
        post_defaults, POST_DEFAULTS_ALLOWED, where="post_train_defaults"
    )
    post_defaults.setdefault("run_evaluation", False)
    post_defaults.setdefault("checkpoint_kind", "best_task")
    post_defaults.setdefault("compare_checkpoint_kinds", [])
    post_defaults.setdefault("eval_splits", ["val"])
    post_defaults.setdefault("case_split_subset_for_artifacts", "val")
    post_defaults.setdefault("inference_from_snapshot_dataset", False)
    post_defaults.setdefault("compute_collision_proxy", False)
    post_defaults.setdefault("collision_proxy_margin_mm", 0.2)
    post_defaults.setdefault("collision_proxy_max_points_per_tooth", 256)
    post_defaults.setdefault("cross_jaw_max_points_per_tooth", 256)
    post_defaults.setdefault("cross_jaw_pair_top_k", 3)
    post_defaults.setdefault("cross_jaw_collision_threshold_mm", 0.10)
    post_defaults.setdefault("case_extrema_top_k", 3)
    post_defaults.setdefault("export_revision_json", True)
    post_defaults.setdefault("export_target_revision_json", True)
    post_defaults.setdefault("output_space", "world")
    post_defaults.setdefault("single_batch", False)
    post_defaults.setdefault("identity_shift_mm_threshold", 0.5)
    post_defaults.setdefault("identity_rot_deg_threshold", 3.0)
    post_defaults.setdefault("locked_eval_manifests", {})
    post_defaults["run_evaluation"] = _coerce_bool(
        post_defaults["run_evaluation"], field_name="post_train_defaults.run_evaluation"
    )
    post_defaults["checkpoint_kind"] = _ensure_enum(
        post_defaults["checkpoint_kind"],
        CHECKPOINT_KIND_ALLOWED,
        field_name="post_train_defaults.checkpoint_kind",
    )
    post_defaults["compare_checkpoint_kinds"] = _coerce_checkpoint_kinds(
        post_defaults["compare_checkpoint_kinds"],
        field_name="post_train_defaults.compare_checkpoint_kinds",
        allow_empty=True,
    )
    post_defaults["eval_splits"] = _coerce_eval_splits(
        post_defaults["eval_splits"], field_name="post_train_defaults.eval_splits"
    )
    post_defaults["case_split_subset_for_artifacts"] = _ensure_enum(
        post_defaults["case_split_subset_for_artifacts"],
        CASE_SPLIT_ALLOWED,
        field_name="post_train_defaults.case_split_subset_for_artifacts",
    )
    post_defaults["inference_from_snapshot_dataset"] = _coerce_bool(
        post_defaults["inference_from_snapshot_dataset"],
        field_name="post_train_defaults.inference_from_snapshot_dataset",
    )
    post_defaults["compute_collision_proxy"] = _coerce_bool(
        post_defaults["compute_collision_proxy"],
        field_name="post_train_defaults.compute_collision_proxy",
    )
    post_defaults["collision_proxy_margin_mm"] = _coerce_float(
        post_defaults["collision_proxy_margin_mm"],
        field_name="post_train_defaults.collision_proxy_margin_mm",
        min_value=0.0,
    )
    post_defaults["collision_proxy_max_points_per_tooth"] = _coerce_int(
        post_defaults["collision_proxy_max_points_per_tooth"],
        field_name="post_train_defaults.collision_proxy_max_points_per_tooth",
        min_value=1,
    )
    post_defaults["cross_jaw_max_points_per_tooth"] = _coerce_int(
        post_defaults["cross_jaw_max_points_per_tooth"],
        field_name="post_train_defaults.cross_jaw_max_points_per_tooth",
        min_value=1,
    )
    post_defaults["cross_jaw_pair_top_k"] = _coerce_int(
        post_defaults["cross_jaw_pair_top_k"],
        field_name="post_train_defaults.cross_jaw_pair_top_k",
        min_value=1,
    )
    post_defaults["cross_jaw_collision_threshold_mm"] = _coerce_float(
        post_defaults["cross_jaw_collision_threshold_mm"],
        field_name="post_train_defaults.cross_jaw_collision_threshold_mm",
        min_value=0.0,
    )
    post_defaults["case_extrema_top_k"] = _coerce_int(
        post_defaults["case_extrema_top_k"],
        field_name="post_train_defaults.case_extrema_top_k",
        min_value=1,
    )
    post_defaults["export_revision_json"] = _coerce_bool(
        post_defaults["export_revision_json"],
        field_name="post_train_defaults.export_revision_json",
    )
    post_defaults["export_target_revision_json"] = _coerce_bool(
        post_defaults["export_target_revision_json"],
        field_name="post_train_defaults.export_target_revision_json",
    )
    post_defaults["output_space"] = _ensure_enum(
        post_defaults["output_space"],
        OUTPUT_SPACE_ALLOWED,
        field_name="post_train_defaults.output_space",
    )
    post_defaults["single_batch"] = _coerce_bool(
        post_defaults["single_batch"],
        field_name="post_train_defaults.single_batch",
    )
    post_defaults["identity_shift_mm_threshold"] = _coerce_float(
        post_defaults["identity_shift_mm_threshold"],
        field_name="post_train_defaults.identity_shift_mm_threshold",
        min_value=0.0,
    )
    post_defaults["identity_rot_deg_threshold"] = _coerce_float(
        post_defaults["identity_rot_deg_threshold"],
        field_name="post_train_defaults.identity_rot_deg_threshold",
        min_value=0.0,
    )
    post_defaults["locked_eval_manifests"] = _as_dict(
        post_defaults.get("locked_eval_manifests", {}),
        field_name="post_train_defaults.locked_eval_manifests",
    )

    experiments = payload_main.get("experiments")
    if not isinstance(experiments, list) or len(experiments) == 0:
        raise ValueError("experiments must be a non-empty list")

    seen_ids: set[str] = set()
    validated_experiments: list[Dict[str, Any]] = []
    for idx, item in enumerate(experiments):
        if not isinstance(item, Mapping):
            raise ValueError(f"experiments[{idx}] must be a mapping")
        exp = dict(item)
        missing_exp = sorted(EXPERIMENT_REQUIRED - set(exp.keys()))
        if missing_exp:
            raise ValueError(f"experiments[{idx}] missing required keys: {missing_exp}")
        _check_unknown_keys(exp, EXPERIMENT_ALLOWED, where=f"experiments[{idx}]")

        exp_id = str(exp["id"]).strip()
        if not exp_id:
            raise ValueError(f"experiments[{idx}].id must be non-empty string")
        if exp_id in seen_ids:
            raise ValueError(f"Duplicate experiment id: {exp_id}")
        seen_ids.add(exp_id)

        for req in ("module_dir", "base_train_config"):
            if not isinstance(exp[req], str) or not str(exp[req]).strip():
                raise ValueError(f"experiments[{idx}].{req} must be non-empty string")

        exp["train_overrides"] = _as_dict(
            exp.get("train_overrides", {}),
            field_name=f"experiments[{idx}].train_overrides",
        )
        exp["evaluation_overrides"] = _as_dict(
            exp.get("evaluation_overrides", {}),
            field_name=f"experiments[{idx}].evaluation_overrides",
        )
        validated_experiments.append(exp)

    out = dict(payload_main)
    out["post_train_defaults"] = post_defaults
    out["experiments"] = validated_experiments
    return out


@dataclass
class ExperimentContext:
    sweep_name: str
    experiment_id: str
    workspace_root: Path
    module_dir: Path
    run_dir: Path
    run_name: str
    checkpoint_kind: str
    compare_checkpoint_kinds: list[str]
    run_evaluation: bool
    eval_splits: list[str]
    case_split_subset_for_artifacts: str
    inference_from_snapshot_dataset: bool
    compute_collision_proxy: bool
    collision_proxy_margin_mm: float
    collision_proxy_max_points_per_tooth: int
    cross_jaw_max_points_per_tooth: int
    cross_jaw_pair_top_k: int
    cross_jaw_collision_threshold_mm: float
    case_extrema_top_k: int
    export_revision_json: bool
    export_target_revision_json: bool
    output_space: str
    single_batch: bool
    identity_shift_mm_threshold: float
    identity_rot_deg_threshold: float
    locked_eval_manifests: Dict[str, Any]
    train_cfg: Dict[str, Any]
    generated_train_yaml: Path
    generated_evaluation_yaml: Path


def _build_experiment_context(
    *,
    sweep_name: str,
    exp: Mapping[str, Any],
    post_defaults: Mapping[str, Any],
    workspace_root: Path,
    sweep_runs_dir: Path,
    dry_run: bool,
) -> ExperimentContext:
    experiment_id = str(exp["id"]).strip()
    module_dir = _resolve_path(str(exp["module_dir"]), root=workspace_root)
    base_train_config = _resolve_path(
        str(exp["base_train_config"]), root=workspace_root
    )
    if not module_dir.exists():
        raise FileNotFoundError(f"module_dir does not exist: {module_dir}")
    if not base_train_config.exists():
        raise FileNotFoundError(
            f"base_train_config does not exist: {base_train_config}"
        )

    train_cfg = _read_yaml(base_train_config)
    train_cfg = _deep_merge(train_cfg, exp.get("train_overrides", {}))
    run_name = _detect_run_name(
        merged_train_cfg=train_cfg,
        sweep_name=sweep_name,
        experiment_id=experiment_id,
        train_overrides=_as_dict(
            exp.get("train_overrides", {}), field_name="train_overrides"
        ),
    )

    checkpoint_kind = _ensure_enum(
        exp.get("checkpoint_kind", post_defaults["checkpoint_kind"]),
        CHECKPOINT_KIND_ALLOWED,
        field_name=f"experiments[{experiment_id}].checkpoint_kind",
    )
    compare_checkpoint_kinds = _coerce_checkpoint_kinds(
        exp.get("compare_checkpoint_kinds", post_defaults["compare_checkpoint_kinds"]),
        field_name=f"experiments[{experiment_id}].compare_checkpoint_kinds",
        allow_empty=True,
    )
    run_evaluation = _coerce_bool(
        exp.get("run_evaluation", post_defaults["run_evaluation"]),
        field_name=f"experiments[{experiment_id}].run_evaluation",
    )
    eval_splits = _coerce_eval_splits(
        exp.get("eval_splits", post_defaults["eval_splits"]),
        field_name=f"experiments[{experiment_id}].eval_splits",
    )
    case_split_subset_for_artifacts = _ensure_enum(
        exp.get(
            "case_split_subset_for_artifacts",
            post_defaults["case_split_subset_for_artifacts"],
        ),
        CASE_SPLIT_ALLOWED,
        field_name=f"experiments[{experiment_id}].case_split_subset_for_artifacts",
    )
    inference_from_snapshot_dataset = _coerce_bool(
        exp.get(
            "inference_from_snapshot_dataset",
            post_defaults["inference_from_snapshot_dataset"],
        ),
        field_name=f"experiments[{experiment_id}].inference_from_snapshot_dataset",
    )
    compute_collision_proxy = _coerce_bool(
        exp.get("compute_collision_proxy", post_defaults["compute_collision_proxy"]),
        field_name=f"experiments[{experiment_id}].compute_collision_proxy",
    )
    collision_proxy_margin_mm = _coerce_float(
        exp.get(
            "collision_proxy_margin_mm", post_defaults["collision_proxy_margin_mm"]
        ),
        field_name=f"experiments[{experiment_id}].collision_proxy_margin_mm",
        min_value=0.0,
    )
    collision_proxy_max_points_per_tooth = _coerce_int(
        exp.get(
            "collision_proxy_max_points_per_tooth",
            post_defaults["collision_proxy_max_points_per_tooth"],
        ),
        field_name=f"experiments[{experiment_id}].collision_proxy_max_points_per_tooth",
        min_value=1,
    )
    cross_jaw_max_points_per_tooth = _coerce_int(
        exp.get(
            "cross_jaw_max_points_per_tooth",
            post_defaults["cross_jaw_max_points_per_tooth"],
        ),
        field_name=f"experiments[{experiment_id}].cross_jaw_max_points_per_tooth",
        min_value=1,
    )
    cross_jaw_pair_top_k = _coerce_int(
        exp.get("cross_jaw_pair_top_k", post_defaults["cross_jaw_pair_top_k"]),
        field_name=f"experiments[{experiment_id}].cross_jaw_pair_top_k",
        min_value=1,
    )
    cross_jaw_collision_threshold_mm = _coerce_float(
        exp.get(
            "cross_jaw_collision_threshold_mm",
            post_defaults["cross_jaw_collision_threshold_mm"],
        ),
        field_name=f"experiments[{experiment_id}].cross_jaw_collision_threshold_mm",
        min_value=0.0,
    )
    case_extrema_top_k = _coerce_int(
        exp.get("case_extrema_top_k", post_defaults["case_extrema_top_k"]),
        field_name=f"experiments[{experiment_id}].case_extrema_top_k",
        min_value=1,
    )
    export_revision_json = _coerce_bool(
        exp.get("export_revision_json", post_defaults["export_revision_json"]),
        field_name=f"experiments[{experiment_id}].export_revision_json",
    )
    export_target_revision_json = _coerce_bool(
        exp.get(
            "export_target_revision_json", post_defaults["export_target_revision_json"]
        ),
        field_name=f"experiments[{experiment_id}].export_target_revision_json",
    )
    output_space = _ensure_enum(
        exp.get("output_space", post_defaults["output_space"]),
        OUTPUT_SPACE_ALLOWED,
        field_name=f"experiments[{experiment_id}].output_space",
    )
    single_batch = _coerce_bool(
        exp.get("single_batch", post_defaults["single_batch"]),
        field_name=f"experiments[{experiment_id}].single_batch",
    )
    identity_shift_mm_threshold = _coerce_float(
        exp.get(
            "identity_shift_mm_threshold", post_defaults["identity_shift_mm_threshold"]
        ),
        field_name=f"experiments[{experiment_id}].identity_shift_mm_threshold",
        min_value=0.0,
    )
    identity_rot_deg_threshold = _coerce_float(
        exp.get(
            "identity_rot_deg_threshold", post_defaults["identity_rot_deg_threshold"]
        ),
        field_name=f"experiments[{experiment_id}].identity_rot_deg_threshold",
        min_value=0.0,
    )
    locked_eval_manifests = _as_dict(
        exp.get("locked_eval_manifests", post_defaults.get("locked_eval_manifests", {})),
        field_name=f"experiments[{experiment_id}].locked_eval_manifests",
    )

    run_dir = sweep_runs_dir / experiment_id
    cfg_dir = run_dir / "configs"
    generated_train_yaml = cfg_dir / "generated_train.yaml"
    generated_evaluation_yaml = cfg_dir / "generated_evaluation.yaml"
    dotted = _module_import_path(module_dir, workspace_root)
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))
    config_module = importlib.import_module(f"{dotted}.engine.config")
    config_module.ModuleConfig.from_mapping(train_cfg)
    if not dry_run:
        _write_yaml(generated_train_yaml, train_cfg)

    return ExperimentContext(
        sweep_name=sweep_name,
        experiment_id=experiment_id,
        workspace_root=workspace_root,
        module_dir=module_dir,
        run_dir=run_dir,
        run_name=run_name,
        checkpoint_kind=checkpoint_kind,
        compare_checkpoint_kinds=compare_checkpoint_kinds,
        run_evaluation=run_evaluation,
        eval_splits=eval_splits,
        case_split_subset_for_artifacts=case_split_subset_for_artifacts,
        inference_from_snapshot_dataset=inference_from_snapshot_dataset,
        compute_collision_proxy=compute_collision_proxy,
        collision_proxy_margin_mm=collision_proxy_margin_mm,
        collision_proxy_max_points_per_tooth=collision_proxy_max_points_per_tooth,
        cross_jaw_max_points_per_tooth=cross_jaw_max_points_per_tooth,
        cross_jaw_pair_top_k=cross_jaw_pair_top_k,
        cross_jaw_collision_threshold_mm=cross_jaw_collision_threshold_mm,
        case_extrema_top_k=case_extrema_top_k,
        export_revision_json=export_revision_json,
        export_target_revision_json=export_target_revision_json,
        output_space=output_space,
        single_batch=single_batch,
        identity_shift_mm_threshold=identity_shift_mm_threshold,
        identity_rot_deg_threshold=identity_rot_deg_threshold,
        locked_eval_manifests=locked_eval_manifests,
        train_cfg=train_cfg,
        generated_train_yaml=generated_train_yaml,
        generated_evaluation_yaml=generated_evaluation_yaml,
    )


def _prepare_evaluation_config(
    *,
    ctx: ExperimentContext,
    exp: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    dry_run: bool,
) -> tuple[Optional[Path], Optional[str]]:
    default_eval_cfg = ctx.module_dir / "config" / "default_inference_with_gt.yaml"
    if not default_eval_cfg.exists():
        return None, f"default inference config not found: {default_eval_cfg}"

    runtime_fields, runtime_err = _runtime_fields(ctx.module_dir, ctx.workspace_root)
    if runtime_err is not None:
        return None, runtime_err
    missing_runtime = sorted(INFERENCE_RUNTIME_REQUIRED_FIELDS - runtime_fields)
    if missing_runtime:
        return None, (
            "unsupported runtime config for snapshot-driven evaluation. "
            f"Missing RuntimeConfig fields: {missing_runtime}"
        )

    cfg = _read_yaml(default_eval_cfg)
    train_dataset = ctx.train_cfg.get("dataset", {})
    cfg["dataset"] = _deep_merge(cfg.get("dataset", {}), train_dataset)
    cfg = _deep_merge(cfg, exp.get("evaluation_overrides", {}))
    runtime = cfg.setdefault("runtime", {})
    if not isinstance(runtime, MutableMapping):
        return None, "runtime section in evaluation config must be a mapping"

    split_path = Path(str(artifacts["case_split_json"]))
    if (not dry_run) and (not split_path.exists()):
        return None, f"split file not found for evaluation: {split_path}"

    runtime["use_train_snapshot"] = True
    runtime["train_run_id"] = ctx.run_name
    runtime["checkpoint_kind"] = ctx.checkpoint_kind
    runtime["use_case_split"] = False
    runtime["case_split_subset"] = ctx.case_split_subset_for_artifacts
    runtime["case_split_run_id"] = ctx.run_name
    runtime["case_split_path"] = str(split_path)
    runtime["config_snapshot_path"] = str(artifacts["config_snapshot_json"])
    runtime["checkpoint_path"] = str(artifacts["checkpoint_path"])
    runtime["output_space"] = ctx.output_space
    runtime["export_revision_json"] = ctx.export_revision_json
    runtime["export_target_revision_json"] = ctx.export_target_revision_json

    dataset = cfg.setdefault("dataset", {})
    if not isinstance(dataset, MutableMapping):
        return None, "dataset section in evaluation config must be a mapping"
    dataset["use_case_hardness_sampler"] = False
    dataset_fields, dataset_err = _runtime_fields(
        ctx.module_dir, ctx.workspace_root, "DatasetConfig"
    )
    if dataset_err is not None:
        return None, dataset_err
    # Staging support exists in newer modules, but pnnext_v15 rejects these keys.
    for key, value in {
        "use_staging_to_final": False,
        "staging_mix_probability": 0.0,
        "staging_composition_mode": "replace",
        "staging_additive_fraction": None,
        "staging_additive_fraction_basis": "base_train",
    }.items():
        if key in dataset_fields:
            dataset[key] = value
    dataset["case_ids"] = None
    dataset["max_cases"] = None
    dataset["use_mirror_augmentation"] = False
    dataset["mirror_probability"] = 0.0
    dataset["use_target_pose_augmentation"] = False
    dataset["target_aug_probability"] = 0.0
    dataset["use_locked_teeth_augmentation"] = False
    dataset["locked_aug_probability"] = 0.0

    training = cfg.setdefault("training", {})
    if not isinstance(training, MutableMapping):
        return None, "training section in evaluation config must be a mapping"
    training["use_aug_jitter"] = False
    training["use_center_jitter"] = False

    dotted = _module_import_path(ctx.module_dir, ctx.workspace_root)
    config_module = importlib.import_module(f"{dotted}.engine.config")
    config_module.ModuleConfig.from_mapping(cfg)
    if not dry_run:
        _write_yaml(ctx.generated_evaluation_yaml, cfg)
    return ctx.generated_evaluation_yaml, None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-experiment training sweeps with unified evaluation stage (v3)."
    )
    parser.add_argument("--sweep", type=str, required=True, help="Path to sweep YAML.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and print commands without writing files.",
    )
    args = parser.parse_args()
    if args.dry_run:
        sys.dont_write_bytecode = True

    sweep_path = Path(args.sweep).resolve()
    if not sweep_path.exists():
        raise FileNotFoundError(f"sweep file not found: {sweep_path}")
    raw = _read_yaml(sweep_path)
    sweep = _validate_sweep(raw)

    script_dir = Path(__file__).resolve().parent
    workspace_root = _resolve_path(
        str(sweep.get("workspace_root", script_dir.parent)),
        root=script_dir.parent,
    )
    python_exe = str(sweep.get("python_executable", sys.executable))
    continue_on_error = bool(sweep.get("continue_on_error", True))
    sweep_name = str(sweep["sweep_name"]).strip()
    post_defaults = dict(sweep["post_train_defaults"])

    runs_root = _resolve_path(
        str(sweep.get("runs_root", script_dir / "runs")), root=script_dir.parent
    )
    sweep_runs_dir = runs_root / sweep_name
    if not args.dry_run:
        # A fresh sweep avoids overwriting commands, logs and evaluation results.
        sweep_runs_dir.mkdir(parents=True, exist_ok=False)

    sweep_manifest: Dict[str, Any] = {
        "created_at": _now_iso(),
        "sweep_file": str(sweep_path),
        "sweep_name": sweep_name,
        "workspace_root": str(workspace_root),
        "python_executable": python_exe,
        "dry_run": bool(args.dry_run),
        "continue_on_error": continue_on_error,
        "post_train_defaults": post_defaults,
        "runs_root": str(sweep_runs_dir),
        "experiments": [],
    }

    experiments = list(sweep["experiments"])
    print(
        f"[workflow_v4] sweep={sweep_name} experiments={len(experiments)} dry_run={args.dry_run}"
    )
    progress_iter = tqdm(
        experiments,
        total=len(experiments),
        desc="workflow_v4 experiments",
        unit="exp",
        dynamic_ncols=True,
    )
    for exp in progress_iter:
        exp_id = str(exp["id"]).strip()
        if hasattr(progress_iter, "set_postfix"):
            progress_iter.set_postfix({"id": exp_id}, refresh=False)
        print(f"[workflow_v4] experiment={exp_id} starting")
        exp_manifest: Dict[str, Any] = {
            "id": exp_id,
            "status": "pending",
            "error": None,
            "created_at": _now_iso(),
            "module_dir": exp.get("module_dir"),
            "base_train_config": exp.get("base_train_config"),
            "artifacts": {},
            "stages": {},
        }
        try:
            ctx = _build_experiment_context(
                sweep_name=sweep_name,
                exp=exp,
                post_defaults=post_defaults,
                workspace_root=workspace_root,
                sweep_runs_dir=sweep_runs_dir,
                dry_run=args.dry_run,
            )
            exp_manifest["module_dir"] = str(ctx.module_dir)
            exp_manifest["run_name"] = ctx.run_name
            exp_manifest["run_dir"] = str(ctx.run_dir)
            exp_manifest["resolved_flags"] = {
                "run_evaluation": ctx.run_evaluation,
                "checkpoint_kind": ctx.checkpoint_kind,
                "compare_checkpoint_kinds": list(ctx.compare_checkpoint_kinds),
                "eval_splits": list(ctx.eval_splits),
                "case_split_subset_for_artifacts": ctx.case_split_subset_for_artifacts,
                "inference_from_snapshot_dataset": ctx.inference_from_snapshot_dataset,
                "compute_collision_proxy": ctx.compute_collision_proxy,
                "collision_proxy_margin_mm": ctx.collision_proxy_margin_mm,
                "collision_proxy_max_points_per_tooth": ctx.collision_proxy_max_points_per_tooth,
                "cross_jaw_max_points_per_tooth": ctx.cross_jaw_max_points_per_tooth,
                "cross_jaw_pair_top_k": ctx.cross_jaw_pair_top_k,
                "cross_jaw_collision_threshold_mm": ctx.cross_jaw_collision_threshold_mm,
                "case_extrema_top_k": ctx.case_extrema_top_k,
                "export_revision_json": ctx.export_revision_json,
                "export_target_revision_json": ctx.export_target_revision_json,
                "output_space": ctx.output_space,
                "single_batch": ctx.single_batch,
                "identity_shift_mm_threshold": ctx.identity_shift_mm_threshold,
                "identity_rot_deg_threshold": ctx.identity_rot_deg_threshold,
            }
            exp_manifest["artifacts"]["generated_train_yaml"] = str(
                ctx.generated_train_yaml
            )

            train_entry = ctx.module_dir / "cli" / "train_real.py"
            if not train_entry.exists():
                stage = _build_stage_result_base("train")
                stage["status"] = "failed"
                stage["error"] = f"unsupported/missing entrypoint: {train_entry}"
                exp_manifest["stages"]["train"] = stage
                exp_manifest["status"] = "failed"
                if not args.dry_run:
                    _write_json(ctx.run_dir / "run_manifest.json", exp_manifest)
                sweep_manifest["experiments"].append(exp_manifest)
                print(f"[workflow_v4] experiment={exp_id} failed: {stage['error']}")
                if hasattr(progress_iter, "set_postfix"):
                    progress_iter.set_postfix(
                        {"id": exp_id, "status": "failed"}, refresh=False
                    )
                if not continue_on_error:
                    break
                continue

            train_cmd = [
                python_exe,
                str(train_entry),
                "--config",
                str(ctx.generated_train_yaml),
            ]
            train_stage = _run_command(
                stage_name="train",
                command=train_cmd,
                cwd=workspace_root,
                stdout_path=ctx.run_dir / "train.stdout.log",
                stderr_path=ctx.run_dir / "train.stderr.log",
                dry_run=bool(args.dry_run),
            )
            exp_manifest["stages"]["train"] = train_stage

            artifacts = _resolve_train_artifacts(
                module_dir=ctx.module_dir,
                train_cfg=ctx.train_cfg,
                run_name=ctx.run_name,
                checkpoint_kind=ctx.checkpoint_kind,
                dry_run=bool(args.dry_run),
            )
            exp_manifest["artifacts"].update(artifacts)
            train_success_like = train_stage["status"] in {"success", "planned"}
            if not train_success_like:
                exp_manifest["status"] = "failed"
                if not args.dry_run:
                    _write_json(ctx.run_dir / "run_manifest.json", exp_manifest)
                sweep_manifest["experiments"].append(exp_manifest)
                print(f"[workflow_v4] experiment={exp_id} failed in train")
                if hasattr(progress_iter, "set_postfix"):
                    progress_iter.set_postfix(
                        {"id": exp_id, "status": "failed"}, refresh=False
                    )
                if not continue_on_error:
                    break
                continue

            if ctx.run_evaluation:
                eval_entry = script_dir / "evaluate_experiment.py"
                if not eval_entry.exists():
                    stage = _build_stage_result_base("evaluation")
                    stage["status"] = "failed"
                    stage["error"] = f"missing workflow entrypoint: {eval_entry}"
                    exp_manifest["stages"]["evaluation"] = stage
                else:
                    eval_cfg_path, eval_err = _prepare_evaluation_config(
                        ctx=ctx,
                        exp=exp,
                        artifacts=artifacts,
                        dry_run=bool(args.dry_run),
                    )
                    if eval_err is not None or eval_cfg_path is None:
                        stage = _build_stage_result_base("evaluation")
                        stage["status"] = "failed"
                        stage["error"] = eval_err
                        exp_manifest["stages"]["evaluation"] = stage
                    else:
                        split_path = Path(str(artifacts["case_split_json"]))
                        checkpoint_path = Path(str(artifacts["checkpoint_path"]))
                        snapshot_path = Path(str(artifacts["config_snapshot_json"]))
                        if not args.dry_run:
                            missing_inputs = [
                                str(p)
                                for p in (split_path, checkpoint_path, snapshot_path)
                                if not p.exists()
                            ]
                            if missing_inputs:
                                stage = _build_stage_result_base("evaluation")
                                stage["status"] = "failed"
                                stage["error"] = (
                                    f"artifact resolution failed, missing: {missing_inputs}"
                                )
                                exp_manifest["stages"]["evaluation"] = stage
                                _write_json(
                                    ctx.run_dir / "run_manifest.json", exp_manifest
                                )
                                sweep_manifest["experiments"].append(exp_manifest)
                                print(
                                    f"[workflow_v4] experiment={exp_id} failed: {stage['error']}"
                                )
                                if hasattr(progress_iter, "set_postfix"):
                                    progress_iter.set_postfix(
                                        {"id": exp_id, "status": "failed"},
                                        refresh=False,
                                    )
                                if not continue_on_error:
                                    break
                                continue

                        evaluation_output_dir = ctx.run_dir / "evaluation"
                        exp_manifest["artifacts"]["generated_evaluation_yaml"] = str(
                            eval_cfg_path
                        )
                        exp_manifest["artifacts"]["generated_evaluation_final_yaml"] = (
                            str(evaluation_output_dir / "generated_evaluation_final.yaml")
                        )
                        exp_manifest["artifacts"]["evaluation_output_dir"] = str(
                            evaluation_output_dir
                        )
                        exp_manifest["artifacts"]["evaluation_summary_json"] = str(
                            evaluation_output_dir / "evaluation_summary.json"
                        )
                        exp_manifest["artifacts"][
                            "evaluation_compare_checkpoint_kinds_requested"
                        ] = list(ctx.compare_checkpoint_kinds)
                        exp_manifest["artifacts"]["evaluation_by_checkpoint_kind"] = {}

                        eval_targets: list[Dict[str, Any]] = [
                            {
                                "kind": ctx.checkpoint_kind,
                                "checkpoint_path": checkpoint_path,
                                "output_dir": evaluation_output_dir,
                                "stdout_path": ctx.run_dir / "evaluation.stdout.log",
                                "stderr_path": ctx.run_dir / "evaluation.stderr.log",
                            }
                        ]
                        compare_kinds = [
                            kind
                            for kind in ctx.compare_checkpoint_kinds
                            if kind != ctx.checkpoint_kind
                        ]
                        for compare_kind in compare_kinds:
                            compare_output_dir = (
                                ctx.run_dir / "evaluation_checkpoints" / compare_kind
                            )
                            compare_summary_path = (
                                compare_output_dir / "evaluation_summary.json"
                            )
                            compare_ckpt, compare_err = _resolve_optional_checkpoint_path(
                                module_dir=ctx.module_dir,
                                train_cfg=ctx.train_cfg,
                                run_name=ctx.run_name,
                                checkpoint_kind=compare_kind,
                                dry_run=bool(args.dry_run),
                            )
                            if compare_ckpt is None:
                                exp_manifest["artifacts"]["evaluation_by_checkpoint_kind"][
                                    compare_kind
                                ] = {
                                    "status": "skipped",
                                    "error": compare_err,
                                    "checkpoint_path": None,
                                    "output_dir": str(compare_output_dir),
                                    "summary_json": str(compare_summary_path),
                                }
                                continue
                            eval_targets.append(
                                {
                                    "kind": compare_kind,
                                    "checkpoint_path": compare_ckpt,
                                    "output_dir": compare_output_dir,
                                    "stdout_path": (
                                        ctx.run_dir
                                        / f"evaluation.{compare_kind}.stdout.log"
                                    ),
                                    "stderr_path": (
                                        ctx.run_dir
                                        / f"evaluation.{compare_kind}.stderr.log"
                                    ),
                                }
                            )

                        exp_manifest["artifacts"][
                            "evaluation_checkpoint_kinds_evaluated"
                        ] = [str(target["kind"]) for target in eval_targets]

                        primary_eval_stage: Optional[Dict[str, Any]] = None
                        failed_eval_kinds: list[str] = []
                        planned_eval_kinds: list[str] = []

                        for target in eval_targets:
                            kind = str(target["kind"])
                            target_ckpt = Path(str(target["checkpoint_path"]))
                            target_output_dir = Path(str(target["output_dir"]))
                            target_summary = target_output_dir / "evaluation_summary.json"
                            target_stdout = Path(str(target["stdout_path"]))
                            target_stderr = Path(str(target["stderr_path"]))

                            eval_cmd = [
                                python_exe,
                                str(eval_entry),
                                "--workspace-root",
                                str(workspace_root),
                                "--module-dir",
                                str(ctx.module_dir),
                                "--config",
                                str(eval_cfg_path),
                                "--config-snapshot",
                                str(snapshot_path),
                                "--checkpoint",
                                str(target_ckpt),
                                "--case-split",
                                str(split_path),
                                "--splits",
                                ",".join(ctx.eval_splits),
                                "--output-dir",
                                str(target_output_dir),
                                "--case-extrema-top-k",
                                str(ctx.case_extrema_top_k),
                                "--identity-shift-mm-threshold",
                                str(ctx.identity_shift_mm_threshold),
                                "--identity-rot-deg-threshold",
                                str(ctx.identity_rot_deg_threshold),
                                "--collision-proxy-margin-mm",
                                str(ctx.collision_proxy_margin_mm),
                                "--collision-proxy-max-points-per-tooth",
                                str(ctx.collision_proxy_max_points_per_tooth),
                                "--cross-jaw-max-points-per-tooth",
                                str(ctx.cross_jaw_max_points_per_tooth),
                                "--cross-jaw-pair-top-k",
                                str(ctx.cross_jaw_pair_top_k),
                                "--cross-jaw-collision-threshold-mm",
                                str(ctx.cross_jaw_collision_threshold_mm),
                            ]
                            if ctx.locked_eval_manifests:
                                eval_cmd.extend(
                                    [
                                        "--locked-eval-manifests",
                                        json.dumps(ctx.locked_eval_manifests),
                                    ]
                                )
                            if ctx.inference_from_snapshot_dataset:
                                eval_cmd.append("--inference-from-snapshot-dataset")
                            if ctx.compute_collision_proxy:
                                eval_cmd.append("--compute-collision-proxy")
                            if ctx.single_batch:
                                eval_cmd.append("--single-batch")

                            stage_name = (
                                "evaluation"
                                if kind == ctx.checkpoint_kind
                                else f"evaluation_{kind}"
                            )
                            eval_stage = _run_command(
                                stage_name=stage_name,
                                command=eval_cmd,
                                cwd=workspace_root,
                                stdout_path=target_stdout,
                                stderr_path=target_stderr,
                                dry_run=bool(args.dry_run),
                            )
                            exp_manifest["artifacts"]["evaluation_by_checkpoint_kind"][
                                kind
                            ] = {
                                "status": eval_stage.get("status"),
                                "error": eval_stage.get("error"),
                                "checkpoint_path": str(target_ckpt),
                                "output_dir": str(target_output_dir),
                                "summary_json": str(target_summary),
                            }

                            if eval_stage.get("status") == "failed":
                                failed_eval_kinds.append(kind)
                            elif eval_stage.get("status") == "planned":
                                planned_eval_kinds.append(kind)
                            if kind == ctx.checkpoint_kind:
                                primary_eval_stage = eval_stage

                        if primary_eval_stage is None:
                            primary_eval_stage = _build_stage_result_base("evaluation")
                            primary_eval_stage["status"] = "failed"
                            primary_eval_stage["error"] = (
                                "primary evaluation stage was not executed"
                            )

                        if failed_eval_kinds:
                            base_error = str(primary_eval_stage.get("error", "") or "")
                            extra_error = (
                                "failed checkpoint evaluations: "
                                + ", ".join(sorted(failed_eval_kinds))
                            )
                            primary_eval_stage["status"] = "failed"
                            primary_eval_stage["error"] = (
                                f"{base_error}; {extra_error}".strip("; ").strip()
                            )
                        elif (
                            primary_eval_stage.get("status") == "success"
                            and planned_eval_kinds
                        ):
                            primary_eval_stage["status"] = "planned"

                        exp_manifest["stages"]["evaluation"] = primary_eval_stage
            else:
                stage = _build_stage_result_base("evaluation")
                stage["status"] = "skipped"
                stage["error"] = "disabled by flag run_evaluation=false"
                exp_manifest["stages"]["evaluation"] = stage

            stage_statuses = [v["status"] for v in exp_manifest["stages"].values()]
            if any(status == "failed" for status in stage_statuses):
                exp_manifest["status"] = "failed"
            elif any(status == "planned" for status in stage_statuses):
                exp_manifest["status"] = "planned"
            else:
                exp_manifest["status"] = "success"

            if not args.dry_run:
                _write_json(ctx.run_dir / "run_manifest.json", exp_manifest)
            sweep_manifest["experiments"].append(exp_manifest)
            print(
                f"[workflow_v4] experiment={exp_id} done status={exp_manifest['status']}"
            )
            if hasattr(progress_iter, "set_postfix"):
                progress_iter.set_postfix(
                    {"id": exp_id, "status": exp_manifest["status"]}, refresh=False
                )

            if exp_manifest["status"] == "failed" and (not continue_on_error):
                break
        except Exception as exc:
            exp_manifest["status"] = "failed"
            exp_manifest["error"] = f"{type(exc).__name__}: {exc}"
            if not args.dry_run and exp_manifest.get("run_dir"):
                _write_json(
                    Path(str(exp_manifest["run_dir"])) / "run_manifest.json",
                    exp_manifest,
                )
            sweep_manifest["experiments"].append(exp_manifest)
            print(f"[workflow_v4] experiment={exp_id} crashed: {exp_manifest['error']}")
            if hasattr(progress_iter, "set_postfix"):
                progress_iter.set_postfix(
                    {"id": exp_id, "status": "failed"}, refresh=False
                )
            if not continue_on_error:
                break

    sweep_manifest["finished_at"] = _now_iso()
    status_list = [
        str(exp.get("status", "failed")) for exp in sweep_manifest["experiments"]
    ]
    sweep_manifest["counts"] = {
        "total": len(status_list),
        "success": sum(1 for s in status_list if s == "success"),
        "planned": sum(1 for s in status_list if s == "planned"),
        "failed": sum(1 for s in status_list if s == "failed"),
    }
    sweep_manifest_path = sweep_runs_dir / "sweep_manifest.json"
    if not args.dry_run:
        _write_json(sweep_manifest_path, sweep_manifest)
        print(f"[workflow_v4] sweep manifest written: {sweep_manifest_path}")
    if "failed" in status_list:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

