from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Type, TypeVar

from .config import (
    LossConfig,
    ModelConfig,
    ModuleConfig,
    PreprocessingConfig,
    TrainingConfig,
)

SectionT = TypeVar("SectionT")


def _read_json(path: Path) -> Dict[str, Any]:
    """Read JSON file as dictionary."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}, got {type(payload)}")
    return payload


def resolve_optional_path(
    path_value: Optional[str], module_dir: Path
) -> Optional[Path]:
    """Resolve optional path value relative to module dir when not absolute."""
    if path_value is None:
        return None
    raw = str(path_value).strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = (module_dir / path).resolve()
    return path


def _resolve_root(path_value: str, module_dir: Path) -> Path:
    """Resolve root path from config, relative to module dir if needed."""
    path = Path(path_value)
    if not path.is_absolute():
        path = (module_dir / path).resolve()
    return path


def resolve_snapshot_path(cfg: ModuleConfig, module_dir: Path) -> Optional[Path]:
    """
    Resolve training `config_snapshot.json` path from runtime config.

    Priority:
    1) `runtime.config_snapshot_path`
    2) `<training.log_dir>/<runtime.train_run_id>/config_snapshot.json`
    """
    explicit = resolve_optional_path(cfg.runtime.config_snapshot_path, module_dir)
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(
                f"runtime.config_snapshot_path not found: {explicit}"
            )
        return explicit

    run_id = str(cfg.runtime.train_run_id or "").strip()
    if not run_id:
        return None
    log_root = _resolve_root(cfg.training.log_dir, module_dir)
    path = log_root / run_id / "config_snapshot.json"
    if not path.exists():
        raise FileNotFoundError(
            f"config_snapshot.json not found for run_id={run_id} at: {path}"
        )
    return path


def _section_from_snapshot(
    section_cls: Type[SectionT],
    base_section: SectionT,
    section_name: str,
    snapshot: Mapping[str, Any],
) -> Tuple[SectionT, list[str]]:
    """Merge one section from snapshot on top of base section and report ignored keys."""
    raw = snapshot.get(section_name, {})
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Snapshot section '{section_name}' must be a mapping, got: {type(raw)}"
        )

    data = dict(raw)
    if section_name == "model":
        for dims_key in (
            "rot_head_hidden_dims",
            "trans_head_hidden_dims",
            "pointnext_stage_dims",
            "pointnext_blocks_per_stage",
        ):
            if (
                dims_key in data
                and data[dims_key] is not None
                and not isinstance(data[dims_key], tuple)
            ):
                data[dims_key] = tuple(data[dims_key])
        # Legacy alias compatibility for older snapshots.
        if (
            "trans_head_zero_init" in data
            and data.get("trans_head_zero_init", None) is not None
            and "trans_head_output_init" not in data
        ):
            try:
                data["trans_head_output_init"] = (
                    "zero" if bool(data["trans_head_zero_init"]) else "default"
                )
            except Exception:
                data["trans_head_output_init"] = "default"
    if section_name == "loss" and "w_pointwise" in data and "use_pointwise" not in data:
        try:
            data["use_pointwise"] = float(data["w_pointwise"]) > 0.0
        except (TypeError, ValueError):
            data["use_pointwise"] = False

    valid = {f.name for f in fields(section_cls)}
    filtered = {k: v for k, v in data.items() if k in valid}
    unknown = sorted(k for k in data.keys() if k not in valid)
    merged = dict(base_section.__dict__)
    merged.update(filtered)
    return section_cls(**merged), unknown


def rebuild_cfg_from_snapshot(
    base_cfg: ModuleConfig,
    snapshot_path: Path,
) -> Tuple[ModuleConfig, Dict[str, Any]]:
    """
    Build effective inference config from train snapshot + inference YAML.

    This keeps `runtime`, `dataset`, `precompute` from inference YAML, replaces
    `preprocessing`, `model`, `loss` from training snapshot, and (when present in
    snapshot) applies loss target weights from `training` section for evaluation
    loss parity (`pointwise_target_weight`, `bite_tight_target_weight`).
    """
    payload = _read_json(snapshot_path)
    snap = payload.get("config_snapshot", payload)
    if not isinstance(snap, Mapping):
        raise ValueError(f"Snapshot root must be mapping: {snapshot_path}")

    preprocessing, unknown_pre = _section_from_snapshot(
        PreprocessingConfig, base_cfg.preprocessing, "preprocessing", snap
    )
    model, unknown_model = _section_from_snapshot(
        ModelConfig, base_cfg.model, "model", snap
    )
    loss, unknown_loss = _section_from_snapshot(LossConfig, base_cfg.loss, "loss", snap)
    training_raw = snap.get("training", {})
    if training_raw is None:
        training_raw = {}
    if not isinstance(training_raw, Mapping):
        raise ValueError(
            f"Snapshot section 'training' must be a mapping, got: {type(training_raw)}"
        )
    training_data = dict(training_raw)
    valid_training = {f.name for f in fields(TrainingConfig)}
    unknown_training = sorted(
        key
        for key in training_data.keys()
        if key not in valid_training and key not in {"w_pointwise", "w_bite_tight"}
    )

    training = base_cfg.training
    snapshot_has_pw = "pointwise_target_weight" in training_data
    snapshot_pw = training_data.get("pointwise_target_weight")
    if (not snapshot_has_pw) and ("w_pointwise" in training_data):
        snapshot_has_pw = True
        snapshot_pw = training_data.get("w_pointwise")
    if snapshot_has_pw:
        if snapshot_pw is None:
            training = replace(training, pointwise_target_weight=None)
        else:
            try:
                training = replace(
                    training,
                    pointwise_target_weight=float(snapshot_pw),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Snapshot training.pointwise_target_weight must be numeric or null, "
                    f"got: {snapshot_pw}"
                ) from exc

    snapshot_has_bite = "bite_tight_target_weight" in training_data
    snapshot_bite = training_data.get("bite_tight_target_weight")
    if (not snapshot_has_bite) and ("w_bite_tight" in training_data):
        snapshot_has_bite = True
        snapshot_bite = training_data.get("w_bite_tight")
    if snapshot_has_bite:
        if snapshot_bite is None:
            training = replace(training, bite_tight_target_weight=None)
        else:
            try:
                training = replace(
                    training,
                    bite_tight_target_weight=float(snapshot_bite),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Snapshot training.bite_tight_target_weight must be numeric or null, "
                    f"got: {snapshot_bite}"
                ) from exc

    cfg = ModuleConfig(
        preprocessing=preprocessing,
        model=model,
        loss=loss,
        runtime=base_cfg.runtime,
        dataset=replace(base_cfg.dataset, use_mirror_augmentation=False, mirror_probability=0.0),
        training=training,
        precompute=base_cfg.precompute,
    )
    meta = {
        "snapshot_path": str(snapshot_path),
        "ignored_snapshot_keys": {
            "preprocessing": unknown_pre,
            "model": unknown_model,
            "loss": unknown_loss,
            "training": unknown_training,
        },
    }
    return cfg, meta


def resolve_checkpoint_path(
    cfg: ModuleConfig,
    module_dir: Path,
    cli_checkpoint: Optional[str],
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """
    Resolve checkpoint path for inference.

    Priority:
    1) CLI `--checkpoint`
    2) `runtime.checkpoint_path`
    3) run-based resolution by `runtime.train_run_id` + `runtime.checkpoint_kind`
       using summary json and conventional checkpoint directory.
    """
    cli_path = resolve_optional_path(cli_checkpoint, module_dir)
    if cli_path is not None:
        if not cli_path.exists():
            raise FileNotFoundError(f"--checkpoint not found: {cli_path}")
        return cli_path, {"source": "cli", "path": str(cli_path)}

    cfg_path = resolve_optional_path(cfg.runtime.checkpoint_path, module_dir)
    if cfg_path is not None:
        if not cfg_path.exists():
            raise FileNotFoundError(f"runtime.checkpoint_path not found: {cfg_path}")
        return cfg_path, {"source": "runtime.checkpoint_path", "path": str(cfg_path)}

    run_id = str(cfg.runtime.train_run_id or "").strip()
    if not run_id:
        return None, {"source": "none", "path": None}

    kind = str(cfg.runtime.checkpoint_kind or "best").strip().lower()
    if kind not in {"best", "best_task", "best_task_2", "best_task_3", "last"}:
        raise ValueError(
            "runtime.checkpoint_kind must be one of best|best_task|best_task_2|best_task_3|last, "
            f"got: {cfg.runtime.checkpoint_kind}"
        )

    log_root = _resolve_root(cfg.training.log_dir, module_dir)
    ckpt_root = _resolve_root(cfg.training.checkpoint_dir, module_dir)
    run_log_dir = log_root / run_id
    summary_path = run_log_dir / "summary.json"

    candidates: list[Path] = []
    from_summary = None
    if summary_path.exists():
        summary = _read_json(summary_path)
        key_map = {
            "best": "best_checkpoint",
            "best_task": "best_task_checkpoint",
            "best_task_2": "best_task_2_checkpoint",
            "best_task_3": "best_task_3_checkpoint",
            "last": "last_checkpoint",
        }
        key = key_map[kind]
        maybe = summary.get(key, None)
        if isinstance(maybe, str) and maybe.strip():
            p = Path(maybe.strip())
            if not p.is_absolute():
                p = (module_dir / p).resolve()
            candidates.append(p)
            from_summary = str(p)
    candidates.append((ckpt_root / run_id / f"{kind}.pt").resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate, {
                "source": "run_id",
                "run_id": run_id,
                "checkpoint_kind": kind,
                "summary_path": str(summary_path),
                "summary_checkpoint": from_summary,
                "path": str(candidate),
            }

    raise FileNotFoundError(
        "Failed to resolve checkpoint for run_id="
        f"{run_id}, checkpoint_kind={kind}. Tried: {', '.join(str(c) for c in candidates)}"
    )


def resolve_case_split_path(cfg: ModuleConfig, module_dir: Path) -> Optional[Path]:
    """
    Resolve case-split file path from runtime config.

    Priority:
    1) `runtime.case_split_path`
    2) `<training.log_dir>/<runtime.case_split_run_id>/training_case_split.json`
    3) `<training.log_dir>/<runtime.case_split_run_id>/case_split.json`
    4) same pair for `runtime.train_run_id` fallback
    """
    explicit = resolve_optional_path(
        getattr(cfg.runtime, "case_split_path", None), module_dir
    )
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"runtime.case_split_path not found: {explicit}")
        return explicit

    run_id = str(getattr(cfg.runtime, "case_split_run_id", None) or "").strip()
    if not run_id:
        run_id = str(cfg.runtime.train_run_id or "").strip()
    if not run_id:
        return None

    log_root = _resolve_root(cfg.training.log_dir, module_dir)
    run_dir = log_root / run_id
    candidates = [
        run_dir / "training_case_split.json",
        run_dir / "case_split.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Split file not found for run_id={run_id}. Tried: {', '.join(str(p) for p in candidates)}"
    )


def _normalize_case_ids(values: Any) -> list[str]:
    """Convert arbitrary case id list payload into normalized string list."""
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for value in values:
        text = str(value).strip()
        if text:
            out.append(text)
    return out


def _dedup_keep_order(values: list[str]) -> list[str]:
    """Remove duplicates while preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def apply_case_split_selection(
    cfg: ModuleConfig,
    module_dir: Path,
) -> Tuple[ModuleConfig, Optional[Dict[str, Any]]]:
    """
    Optionally override dataset case_ids from `case_split.json`.

    When enabled (`runtime.use_case_split=true`):
    - selects cases by `runtime.case_split_subset` (`train|val|all`)
    - forces `dataset.val_fraction=0.0` to avoid second split in dataloader.
    """
    if not bool(getattr(cfg.runtime, "use_case_split", False)):
        return cfg, None

    path = resolve_case_split_path(cfg, module_dir)
    if path is None:
        raise ValueError(
            "runtime.use_case_split=true requires one of: "
            "runtime.case_split_path, runtime.case_split_run_id, or runtime.train_run_id."
        )
    payload = _read_json(path)
    train_case_ids = _normalize_case_ids(payload.get("train_case_ids", []))
    val_case_ids = _normalize_case_ids(payload.get("val_case_ids", []))

    subset = str(getattr(cfg.runtime, "case_split_subset", "all")).strip().lower()
    if subset not in {"train", "val", "all"}:
        raise ValueError(
            f"runtime.case_split_subset must be one of train|val|all, got: {subset}"
        )
    if subset == "train":
        selected = train_case_ids
    elif subset == "val":
        selected = val_case_ids
    else:
        selected = _dedup_keep_order(train_case_ids + val_case_ids)

    if len(selected) == 0:
        raise ValueError(
            f"Selected case_split subset is empty: subset={subset}, path={path}"
        )

    dataset = replace(
        cfg.dataset,
        case_ids=selected,
        val_fraction=0.0,
        use_case_hardness_sampler=False,
        use_target_pose_augmentation=False,
        target_aug_probability=0.0,
        use_locked_teeth_augmentation=False,
        locked_aug_probability=0.0,
    )
    out_cfg = replace(cfg, dataset=dataset)
    meta = {
        "case_split_path": str(path),
        "case_split_subset": subset,
        "train_case_count": len(train_case_ids),
        "val_case_count": len(val_case_ids),
        "selected_case_count": len(selected),
    }
    return out_cfg, meta
