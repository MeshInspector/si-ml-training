from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import random
import sys
from dataclasses import asdict, dataclass, is_dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
)

import torch
import torch.nn.functional as F
from pytorch3d.transforms import quaternion_apply
import yaml


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be a mapping: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _to_plain_obj(value: Any) -> Any:
    if is_dataclass(value):
        return _to_plain_obj(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _to_plain_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_plain_obj(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_to_plain_obj(payload), f, sort_keys=False, allow_unicode=False)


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


def _parse_splits(value: str) -> list[str]:
    allowed = {"train", "val", "test", "all"}
    splits = [v.strip().lower() for v in str(value or "").split(",") if v.strip()]
    if len(splits) == 0:
        raise ValueError("--splits must not be empty")
    out: list[str] = []
    seen: set[str] = set()
    for split in splits:
        if split not in allowed:
            raise ValueError(f"Unsupported split '{split}', allowed={sorted(allowed)}")
        if split in seen:
            continue
        seen.add(split)
        out.append(split)
    return out


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def _build_model_forward_kwargs(model: Any, batch: Mapping[str, Any]) -> Dict[str, Any]:
    """Pass only kwargs that the concrete model.forward supports."""
    candidate_kwargs: Dict[str, Any] = {
        "sampled_centered_pcds": batch["sampled_centered_pcds"],
        "centers": batch["centers"],
        "tooth_mask": batch["tooth_mask"],
        "tooth_ids": batch.get("tooth_ids", None),
        "jaw_ids": batch.get("jaw_ids", None),
        "occlusal_dirs": batch.get("occlusal_dirs", None),
        "buccal_dirs": batch.get("buccal_dirs", None),
        "locked_teeth_mask": batch.get("locked_teeth_mask", None),
        "normalization_scale_xyz": batch.get("normalization_scale_xyz", None),
        "normalization_shift": batch.get("normalization_shift", None),
    }
    if (
        "normalization_scale_xyz" in batch
        and "normalization_shift" in batch
        and "centers" in batch
    ):
        candidate_kwargs["centers_world"] = (
            batch["centers"] * batch["normalization_scale_xyz"].view(-1, 1, 3)
            + batch["normalization_shift"].view(-1, 1, 3)
        )

    sig = inspect.signature(model.forward)
    params = list(sig.parameters.items())
    accepts_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for _, p in params)

    if accepts_var_kwargs:
        return candidate_kwargs

    kwargs: Dict[str, Any] = {}
    missing_required: List[str] = []
    for name, param in params:
        if name == "self":
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in candidate_kwargs:
            kwargs[name] = candidate_kwargs[name]
        elif param.default is inspect._empty:
            missing_required.append(name)

    if len(missing_required) > 0:
        raise TypeError(
            "Unable to construct model.forward kwargs for required parameters: "
            + ", ".join(missing_required)
        )
    return kwargs


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _summary_stats(vals: torch.Tensor) -> Dict[str, float]:
    if vals.numel() == 0:
        nan = float("nan")
        return {"mean": nan, "median": nan, "p90": nan, "max": nan}
    return {
        "mean": float(vals.mean().item()),
        "median": float(vals.median().item()),
        "p90": float(torch.quantile(vals, 0.9).item()),
        "max": float(vals.max().item()),
    }


def _concat_or_empty(items: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(items) == 0:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(items, dim=0).float().cpu()


def _ratio_metric_stats(vals: torch.Tensor) -> Dict[str, float]:
    if vals.numel() == 0:
        nan = float("nan")
        return {"mean": nan, "p10": nan, "p50": nan, "p90": nan}
    vals = vals.float().cpu()
    return {
        "mean": float(vals.mean().item()),
        "p10": float(torch.quantile(vals, 0.10).item()),
        "p50": float(torch.quantile(vals, 0.50).item()),
        "p90": float(torch.quantile(vals, 0.90).item()),
    }


def _target_occlusal_normal_eval(
    *,
    target_q_case: torch.Tensor,
    occlusal_dirs_case: torch.Tensor | None,
    tooth_mask_case: torch.Tensor,
) -> torch.Tensor | None:
    if occlusal_dirs_case is None or occlusal_dirs_case.ndim != 2:
        return None
    valid = tooth_mask_case.bool()
    if not bool(valid.any()):
        return None
    q = F.normalize(target_q_case, dim=-1, eps=1e-6)
    dirs_target = quaternion_apply(q, occlusal_dirs_case.to(q.device, q.dtype))
    normal = dirs_target[valid].mean(dim=0)
    norm = torch.linalg.vector_norm(normal)
    if (not bool(torch.isfinite(norm).item())) or float(norm.detach().cpu()) < 1e-6:
        return None
    return normal / norm.clamp_min(1e-6)


def _tooth_group_masks_eval(
    *,
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None,
) -> Dict[str, torch.Tensor]:
    bsz, num_teeth = tooth_mask.shape
    device = tooth_mask.device
    if tooth_label_ids is not None and tooth_label_ids.shape == tooth_mask.shape:
        labels = tooth_label_ids.to(device=device)
    else:
        labels = (
            torch.arange(num_teeth, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(bsz, num_teeth)
            + 1
        )

    def _isin(ids: Sequence[int]) -> torch.Tensor:
        ref = torch.as_tensor(tuple(int(v) for v in ids), dtype=labels.dtype, device=device)
        return torch.isin(labels, ref)

    base = tooth_mask.bool()
    return {
        "anterior": base & _isin((6, 7, 8, 9, 10, 11, 22, 23, 24, 25, 26, 27)),
        "premolar": base & _isin((4, 5, 12, 13, 20, 21, 28, 29)),
        "molar": base & _isin((1, 2, 3, 14, 15, 16, 17, 18, 19, 30, 31, 32)),
    }


def _collect_motion_ratio_eval_values(
    *,
    pred_centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    input_centers_world: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    occlusal_dirs: torch.Tensor | None = None,
    tooth_label_ids: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    eps = pred_centers_world.new_tensor(1e-6)
    mask = tooth_mask.bool()
    pred_vec = pred_centers_world - input_centers_world
    target_vec = target_centers_world - input_centers_world
    pred_norm = torch.linalg.vector_norm(pred_vec, dim=-1)
    target_norm = torch.linalg.vector_norm(target_vec, dim=-1)
    ratio = pred_norm / target_norm.clamp_min(eps)

    out: Dict[str, torch.Tensor] = {}
    for threshold in (0.2, 0.5):
        suffix = f"shift_ge_0p{int(round(threshold * 10.0))}"
        sel = mask & (target_norm >= threshold)
        out[f"motion_magnitude_ratio_{suffix}"] = ratio[sel].detach().cpu()
        out[f"motion_undershoot_flag_0p85_{suffix}"] = (
            ratio[sel] < 0.85
        ).to(dtype=torch.float32).detach().cpu()

    h_ratio = torch.zeros_like(ratio)
    h_target_norm = torch.zeros_like(target_norm)
    has_h = torch.zeros_like(mask, dtype=torch.bool)
    if occlusal_dirs is not None:
        for b in range(int(pred_centers_world.shape[0])):
            normal = _target_occlusal_normal_eval(
                target_q_case=target_q[b],
                occlusal_dirs_case=occlusal_dirs[b],
                tooth_mask_case=mask[b],
            )
            if normal is None:
                continue
            pred_h = pred_vec[b] - torch.sum(
                pred_vec[b] * normal.view(1, 3), dim=-1, keepdim=True
            ) * normal.view(1, 3)
            target_h = target_vec[b] - torch.sum(
                target_vec[b] * normal.view(1, 3), dim=-1, keepdim=True
            ) * normal.view(1, 3)
            pred_h_norm = torch.linalg.vector_norm(pred_h, dim=-1)
            target_h_norm = torch.linalg.vector_norm(target_h, dim=-1)
            h_ratio[b] = pred_h_norm / target_h_norm.clamp_min(eps)
            h_target_norm[b] = target_h_norm
            has_h[b] = True
    for threshold in (0.2, 0.5):
        suffix = f"shift_ge_0p{int(round(threshold * 10.0))}"
        sel = mask & has_h & (h_target_norm >= threshold)
        out[f"horizontal_motion_ratio_{suffix}"] = h_ratio[sel].detach().cpu()

    groups = _tooth_group_masks_eval(tooth_mask=mask, tooth_label_ids=tooth_label_ids)
    for group_name, group_mask in groups.items():
        sel = mask & group_mask & (target_norm >= 0.5)
        out[f"motion_ratio_{group_name}"] = ratio[sel].detach().cpu()
        h_sel = mask & group_mask & has_h & (h_target_norm >= 0.5)
        out[f"horizontal_motion_ratio_{group_name}"] = h_ratio[h_sel].detach().cpu()
    return out


def _safe_improvement(model_mean: float, baseline_mean: float) -> Dict[str, float]:
    if (not math.isfinite(model_mean)) or (not math.isfinite(baseline_mean)):
        return {"absolute": float("nan"), "relative_pct": float("nan")}
    absolute = baseline_mean - model_mean
    rel = float("nan") if baseline_mean <= 0.0 else (100.0 * absolute / baseline_mean)
    return {"absolute": float(absolute), "relative_pct": float(rel)}


def _rotation_error_deg(pred_q: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
    pred_n = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_n = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.abs(torch.sum(pred_n * target_n, dim=-1)).clamp(0.0, 1.0)
    return 2.0 * torch.rad2deg(torch.acos(dot))


def _target_rotation_from_identity_deg(target_q: torch.Tensor) -> torch.Tensor:
    target_n = F.normalize(target_q, dim=-1, eps=1e-8)
    w_abs = torch.abs(target_n[..., 0]).clamp(0.0, 1.0)
    return 2.0 * torch.rad2deg(torch.acos(w_abs))


def _as_case_list(
    value: Any, batch_size: int, prefix: str, start_idx: int
) -> List[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [f"{prefix}_{start_idx + i:06d}" for i in range(batch_size)]


def _as_rev_list(value: Any, batch_size: int, fallback: str) -> List[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [fallback for _ in range(batch_size)]


def _sanitize_case_path(case_id: str) -> Path:
    parts = [p for p in case_id.replace("\\", "/").split("/") if p]
    cleaned = [p.replace(":", "_") for p in parts]
    if not cleaned:
        cleaned = ["unknown_case"]
    return Path(*cleaned).with_suffix(".json")


def _normalize_case_ids(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    out: List[str] = []
    for value in values:
        text = str(value).strip()
        if text:
            out.append(text)
    return out


def _dedup_keep_order(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _load_case_ids_from_split(
    case_split_payload: Mapping[str, Any], split_name: str
) -> Tuple[Optional[List[str]], Optional[str]]:
    train_ids = _normalize_case_ids(case_split_payload.get("train_case_ids", []))
    val_ids = _normalize_case_ids(case_split_payload.get("val_case_ids", []))
    test_ids = _normalize_case_ids(case_split_payload.get("test_case_ids", []))

    if split_name == "train":
        if len(train_ids) == 0:
            return None, "train_case_ids missing or empty"
        return _dedup_keep_order(train_ids), None
    if split_name == "val":
        if len(val_ids) == 0:
            return None, "val_case_ids missing or empty"
        return _dedup_keep_order(val_ids), None
    if split_name == "test":
        if len(test_ids) == 0:
            return None, "test_case_ids missing or empty"
        return _dedup_keep_order(test_ids), None
    if split_name == "all":
        merged = _dedup_keep_order(train_ids + val_ids + test_ids)
        if len(merged) == 0:
            return None, "all split empty (train/val/test ids not found)"
        return merged, None
    return None, f"unsupported split: {split_name}"


def _load_locked_eval_manifests(raw: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if raw is None or not str(raw).strip():
        return {}
    payload = json.loads(str(raw))
    if not isinstance(payload, Mapping):
        raise ValueError("--locked-eval-manifests must be a JSON object")
    out: Dict[str, Dict[str, Any]] = {}
    for split_name, path_value in payload.items():
        path = Path(str(path_value))
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            raise ValueError(f"Locked eval manifest must be a list: {path}")
        by_case: Dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            case_id = str(row.get("case_id", "")).strip()
            if not case_id:
                continue
            by_case.setdefault(case_id, []).append(dict(row))
        out[str(split_name)] = {
            "path": str(path),
            "rows": rows,
            "by_case": by_case,
            "case_ids": list(by_case.keys()),
        }
    return out


def _locked_tokens_to_mask(batch: Mapping[str, Any], case_rows: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    tooth_ids = batch.get("tooth_label_ids", None)
    if not torch.is_tensor(tooth_ids):
        tooth_ids = batch.get("tooth_ids", None)
    if not torch.is_tensor(tooth_ids):
        raise ValueError("locked eval requires tooth_label_ids or tooth_ids in batch")
    if tooth_ids.ndim == 1:
        tooth_ids = tooth_ids.unsqueeze(0)
    mask = torch.zeros_like(tooth_ids, dtype=torch.bool)
    for row in case_rows:
        locked = row.get("locked_teeth", [])
        if isinstance(locked, str):
            locked = [locked]
        tokens: set[int] = set()
        for value in locked:
            try:
                tokens.add(int(str(value).strip()))
            except Exception:
                continue
        if tokens:
            token_t = torch.as_tensor(sorted(tokens), dtype=tooth_ids.dtype, device=tooth_ids.device)
            mask = mask | torch.isin(tooth_ids, token_t)
    return mask.squeeze(0)


def _apply_locked_eval_manifest_to_batch(
    batch: MutableMapping[str, Any],
    *,
    case_rows_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    inconsistent: bool,
) -> None:
    case_ids = _as_case_list(
        value=batch.get("case_id", None),
        batch_size=int(batch["tooth_mask"].shape[0]),
        prefix="locked_eval_case",
        start_idx=0,
    )
    masks: list[torch.Tensor] = []
    for b_idx, case_id in enumerate(case_ids):
        rows = case_rows_by_id.get(str(case_id), [])
        single = {k: (v[b_idx : b_idx + 1] if torch.is_tensor(v) and v.shape[:1] == batch["tooth_mask"].shape[:1] else v) for k, v in batch.items()}
        masks.append(_locked_tokens_to_mask(single, rows))
    locked_mask = torch.stack(masks, dim=0).to(device=batch["tooth_mask"].device)
    locked_mask = locked_mask & batch["tooth_mask"].bool()
    batch["locked_teeth_mask"] = locked_mask
    if inconsistent or not bool(locked_mask.any().item()):
        return

    points = batch["sampled_centered_pcds"]
    centers = batch["centers"]
    target_q = F.normalize(batch["target_q"], dim=-1, eps=1.0e-8)
    target_t = batch["target_t"]
    final_local = quaternion_apply(target_q.unsqueeze(-2), points)
    final_centers = centers + target_t
    batch["sampled_centered_pcds"] = torch.where(
        locked_mask.view(*locked_mask.shape, 1, 1), final_local, points
    )
    batch["centers"] = torch.where(
        locked_mask.unsqueeze(-1), final_centers, centers
    )
    for dir_key in ("occlusal_dirs", "buccal_dirs"):
        dirs = batch.get(dir_key, None)
        if torch.is_tensor(dirs) and dirs.shape == centers.shape:
            final_dirs = quaternion_apply(target_q, dirs)
            batch[dir_key] = torch.where(locked_mask.unsqueeze(-1), final_dirs, dirs)
    identity_q = torch.zeros_like(target_q)
    identity_q[..., 0] = 1.0
    batch["target_q"] = torch.where(locked_mask.unsqueeze(-1), identity_q, target_q)
    batch["target_t"] = torch.where(
        locked_mask.unsqueeze(-1), torch.zeros_like(target_t), target_t
    )


@dataclass
class ModuleApi:
    ModuleConfig: Any
    DatasetConfig: Any
    build_training_dataloaders: Any
    PNPPToothTransformer: Any
    build_two_stage_model: Any
    resolve_stage1_bundle: Any
    reconstruct_final_centers_world: Any
    build_revision_payload_from_quaternions: Any
    save_revision_payload: Any
    rebuild_cfg_from_snapshot: Any
    resolve_snapshot_path: Any
    resolve_checkpoint_path: Any
    case_loss_fn: Any
    local_translation_metrics_fn: Any = None
    arch_form_metrics_fn: Any = None


def _import_module_api(*, module_dir: Path, workspace_root: Path) -> ModuleApi:
    dotted = _module_import_path(module_dir, workspace_root)
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    config_mod = importlib.import_module(f"{dotted}.engine.config")
    runtime_mod = importlib.import_module(f"{dotted}.engine.inference_runtime")
    data_mod = importlib.import_module(f"{dotted}.data.datasets")
    model_mod = importlib.import_module(f"{dotted}.modeling.model")
    prep_mod = importlib.import_module(f"{dotted}.data.preprocessing")
    rev_mod = importlib.import_module(f"{dotted}.data.revision_export")
    inf_mod = importlib.import_module(f"{dotted}.cli.inference_with_gt")
    try:
        stage1_bundle_mod = importlib.import_module(f"{dotted}.engine.stage1_bundle")
    except ModuleNotFoundError:
        stage1_bundle_mod = None
    try:
        local_metrics_mod = importlib.import_module(f"{dotted}.modeling.local_translation")
    except ModuleNotFoundError:
        local_metrics_mod = None

    return ModuleApi(
        ModuleConfig=getattr(config_mod, "ModuleConfig"),
        DatasetConfig=getattr(config_mod, "DatasetConfig"),
        build_training_dataloaders=getattr(data_mod, "build_training_dataloaders"),
        PNPPToothTransformer=getattr(model_mod, "PNPPToothTransformer", None),
        build_two_stage_model=(
            getattr(stage1_bundle_mod, "build_two_stage_model", None)
            if stage1_bundle_mod is not None
            else None
        ),
        resolve_stage1_bundle=(
            getattr(stage1_bundle_mod, "resolve_stage1_bundle", None)
            if stage1_bundle_mod is not None
            else None
        ),
        reconstruct_final_centers_world=getattr(
            prep_mod, "reconstruct_final_centers_world"
        ),
        build_revision_payload_from_quaternions=getattr(
            rev_mod, "build_revision_payload_from_quaternions"
        ),
        save_revision_payload=getattr(rev_mod, "save_revision_payload"),
        rebuild_cfg_from_snapshot=getattr(runtime_mod, "rebuild_cfg_from_snapshot"),
        resolve_snapshot_path=getattr(runtime_mod, "resolve_snapshot_path"),
        resolve_checkpoint_path=getattr(runtime_mod, "resolve_checkpoint_path"),
        case_loss_fn=getattr(inf_mod, "_case_loss"),
        local_translation_metrics_fn=(
            getattr(local_metrics_mod, "local_translation_metrics", None)
            if local_metrics_mod is not None
            else None
        ),
        arch_form_metrics_fn=(
            getattr(local_metrics_mod, "arch_form_metrics", None)
            if local_metrics_mod is not None
            else None
        ),
    )


def _build_dataset_from_snapshot(
    *, cfg: Any, snapshot_path: Path, dataset_cls: Any
) -> Any:
    payload = _read_json(snapshot_path)
    snapshot = payload.get("config_snapshot", payload)
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"Snapshot root must be mapping: {snapshot_path}")
    raw = snapshot.get("dataset", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Snapshot dataset section must be mapping, got: {type(raw)}")

    valid_keys = set(getattr(dataset_cls, "__dataclass_fields__", {}).keys())
    merged = dict(cfg.dataset.__dict__)
    for key, value in dict(raw).items():
        if key in valid_keys:
            merged[key] = value

    # Evaluation must never inherit train-only data augmentation from snapshots.
    # Snapshot dataset settings are still useful for layout/normalization, but
    # online target-pose augmentation would corrupt val/test and exported GT JSON.
    for field_name, value in (
        ("use_case_hardness_sampler", False),
        ("use_staging_to_final", False),
        ("staging_mix_probability", 0.0),
        ("staging_composition_mode", "replace"),
        ("staging_additive_fraction", None),
        ("staging_additive_fraction_basis", "base_train"),
        ("use_target_pose_augmentation", False),
        ("target_aug_probability", 0.0),
        ("use_locked_teeth_augmentation", False),
        ("locked_aug_probability", 0.0),
    ):
        if field_name in valid_keys:
            merged[field_name] = value

    # Tuple compatibility for alias-key fields.
    tuple_alias_fields = (
        "tooth_direction_tooth_key_aliases",
        "tooth_direction_occlusal_key_aliases",
        "tooth_direction_buccal_key_aliases",
    )
    for field_name in tuple_alias_fields:
        if field_name in merged and isinstance(merged[field_name], list):
            merged[field_name] = tuple(merged[field_name])

    return dataset_cls(**merged)


def _strip_train_aug_from_dataset_config(cfg: Any) -> Any:
    dataset = getattr(cfg, "dataset", None)
    local_transform_aug = getattr(cfg, "local_transform_aug", None)
    dataset_updates: Dict[str, Any] = {}
    if dataset is not None:
        dataset_fields = getattr(dataset, "__dataclass_fields__", {}) or {}
        for field_name, value in (
            ("use_case_hardness_sampler", False),
            ("use_staging_to_final", False),
            ("staging_mix_probability", 0.0),
            ("staging_composition_mode", "replace"),
            ("staging_additive_fraction", None),
            ("staging_additive_fraction_basis", "base_train"),
            ("use_target_pose_augmentation", False),
            ("target_aug_probability", 0.0),
            ("use_locked_teeth_augmentation", False),
            ("locked_aug_probability", 0.0),
        ):
            if field_name in dataset_fields or hasattr(dataset, field_name):
                dataset_updates[field_name] = value
    local_aug_updates: Dict[str, Any] = {}
    if local_transform_aug is not None:
        local_aug_fields = (
            getattr(local_transform_aug, "__dataclass_fields__", {}) or {}
        )
        for field_name, value in (
            ("enabled", False),
            ("probability", 0.0),
        ):
            if field_name in local_aug_fields or hasattr(local_transform_aug, field_name):
                local_aug_updates[field_name] = value
    if not dataset_updates and not local_aug_updates:
        return cfg
    try:
        replacements: Dict[str, Any] = {}
        if dataset_updates and dataset is not None:
            replacements["dataset"] = replace(dataset, **dataset_updates)
        if local_aug_updates and local_transform_aug is not None:
            replacements["local_transform_aug"] = replace(
                local_transform_aug, **local_aug_updates
            )
        return replace(cfg, **replacements)
    except TypeError:
        if dataset is not None:
            for field_name, value in dataset_updates.items():
                setattr(dataset, field_name, value)
        if local_transform_aug is not None:
            for field_name, value in local_aug_updates.items():
                setattr(local_transform_aug, field_name, value)
        return cfg


def _assert_eval_dataset_has_no_train_aug(cfg: Any) -> None:
    dataset = getattr(cfg, "dataset", None)
    if dataset is not None:
        if bool(getattr(dataset, "use_target_pose_augmentation", False)):
            raise RuntimeError(
                "Evaluation config has dataset.use_target_pose_augmentation=true. "
                "Target-pose augmentation is train-only and would corrupt val/test "
                "metrics and exported target revision JSON."
            )
        if bool(getattr(dataset, "use_staging_to_final", False)):
            raise RuntimeError(
                "Evaluation config has dataset.use_staging_to_final=true. "
                "Staging-to-final samples are train-only and would corrupt natural "
                "val/test metrics."
            )
        try:
            staging_mix_probability = float(
                getattr(dataset, "staging_mix_probability", 0.0) or 0.0
            )
        except Exception:
            staging_mix_probability = 0.0
        if staging_mix_probability > 0.0:
            raise RuntimeError(
                "Evaluation config has dataset.staging_mix_probability > 0. "
                "Staging-to-final sampling is train-only and must be disabled for eval."
            )
        try:
            target_aug_probability = float(
                getattr(dataset, "target_aug_probability", 0.0) or 0.0
            )
        except Exception:
            target_aug_probability = 0.0
        if target_aug_probability > 0.0:
            raise RuntimeError(
                "Evaluation config has dataset.target_aug_probability > 0. "
                "Target-pose augmentation is train-only and must be disabled for eval."
            )
        if bool(getattr(dataset, "use_locked_teeth_augmentation", False)):
            raise RuntimeError(
                "Evaluation config has dataset.use_locked_teeth_augmentation=true. "
                "Locked-teeth augmentation is train-only and would corrupt val/test "
                "metrics unless an explicit locked benchmark pre-snap manifest is used."
            )
        try:
            locked_aug_probability = float(
                getattr(dataset, "locked_aug_probability", 0.0) or 0.0
            )
        except Exception:
            locked_aug_probability = 0.0
        if locked_aug_probability > 0.0:
            raise RuntimeError(
                "Evaluation config has dataset.locked_aug_probability > 0. "
                "Locked-teeth augmentation is train-only and must be disabled for eval."
            )
    local_transform_aug = getattr(cfg, "local_transform_aug", None)
    if local_transform_aug is None:
        return
    if bool(getattr(local_transform_aug, "enabled", False)):
        raise RuntimeError(
            "Evaluation config has local_transform_aug.enabled=true. "
            "Local transform augmentation is train-only and must be disabled for eval."
        )
    try:
        local_aug_probability = float(
            getattr(local_transform_aug, "probability", 0.0) or 0.0
        )
    except Exception:
        local_aug_probability = 0.0
    if local_aug_probability > 0.0:
        raise RuntimeError(
            "Evaluation config has local_transform_aug.probability > 0. "
            "Local transform augmentation is train-only and must be disabled for eval."
        )


def _resolve_snapshot_cfg(
    *,
    cfg: Any,
    api: ModuleApi,
    module_dir: Path,
    config_snapshot_override: Optional[str],
    inference_from_snapshot_dataset: bool,
) -> Tuple[Any, Optional[Dict[str, Any]], Optional[Path]]:
    snapshot_meta: Optional[Dict[str, Any]] = None
    snapshot_path: Optional[Path] = None

    if bool(getattr(cfg.runtime, "use_train_snapshot", False)):
        if config_snapshot_override:
            runtime_fields = getattr(cfg.runtime, "__dataclass_fields__", {}) or {}
            if "config_snapshot_path" in runtime_fields:
                cfg = replace(
                    cfg,
                    runtime=replace(
                        cfg.runtime, config_snapshot_path=str(config_snapshot_override)
                    ),
                )
            elif hasattr(cfg.runtime, "config_snapshot_path"):
                # Backward-compat fallback for non-dataclass runtime objects.
                setattr(
                    cfg.runtime, "config_snapshot_path", str(config_snapshot_override)
                )
            else:
                raise ValueError(
                    "Config runtime does not expose config_snapshot_path, cannot apply --config-snapshot override."
                )
        snapshot_path = api.resolve_snapshot_path(cfg, module_dir=module_dir)
        if snapshot_path is None:
            raise ValueError(
                "runtime.use_train_snapshot=true requires runtime.train_run_id or runtime.config_snapshot_path"
            )
        cfg, snapshot_meta = api.rebuild_cfg_from_snapshot(
            cfg, snapshot_path=snapshot_path
        )
        cfg = _strip_train_aug_from_dataset_config(cfg)
        if inference_from_snapshot_dataset:
            dataset = _build_dataset_from_snapshot(
                cfg=cfg,
                snapshot_path=snapshot_path,
                dataset_cls=api.DatasetConfig,
            )
            cfg = replace(cfg, dataset=dataset)

    cfg = _strip_train_aug_from_dataset_config(cfg)
    return cfg, snapshot_meta, snapshot_path


def _load_checkpoint(model: Any, checkpoint_path: Path, device: torch.device) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device)
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            state = payload["model_state_dict"]
        elif "model_state" in payload:
            state = payload["model_state"]
        else:
            state = payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)


def _build_model_for_eval(
    *,
    cfg: Any,
    api: ModuleApi,
    module_dir: Path,
    device: torch.device,
) -> Tuple[Any, Dict[str, Any]]:
    model_meta: Dict[str, Any] = {}

    if api.PNPPToothTransformer is not None:
        model = api.PNPPToothTransformer(**cfg.model_kwargs()).to(device)
        model_meta["builder"] = "PNPPToothTransformer"
        model_meta["two_stage"] = False
        return model, model_meta

    if api.build_two_stage_model is not None and api.resolve_stage1_bundle is not None:
        stage1_bundle = api.resolve_stage1_bundle(cfg, module_dir)
        model, stage1_meta = api.build_two_stage_model(
            cfg, module_dir, bundle=stage1_bundle
        )
        model = model.to(device)
        model_meta["builder"] = "build_two_stage_model"
        model_meta["two_stage"] = True
        model_meta["stage1_meta"] = _to_plain_obj(stage1_meta)
        return model, model_meta

    raise AttributeError(
        "Module evaluator compatibility error: module exposes neither "
        "PNPPToothTransformer nor build_two_stage_model/resolve_stage1_bundle."
    )


def _reconstruct_final_centers_world(
    *,
    reconstruct_fn: Any,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    input_centers: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    normalization_shift: torch.Tensor,
) -> torch.Tensor:
    sig = inspect.signature(reconstruct_fn)
    names = set(sig.parameters.keys())
    if "delta_centers" in names:
        return reconstruct_fn(
            delta_centers=translations,
            input_centers=input_centers,
            normalization_scale_xyz=normalization_scale_xyz,
            normalization_shift=normalization_shift,
        )
    if "transform_translations" in names:
        return reconstruct_fn(
            rotations=rotations,
            transform_translations=translations,
            input_centers=input_centers,
            normalization_scale_xyz=normalization_scale_xyz,
            normalization_shift=normalization_shift,
        )
    raise ValueError(
        "Unsupported reconstruct_final_centers_world signature. "
        f"Expected delta_centers or transform_translations params, got: {sorted(names)}"
    )


def _reconstruct_final_centers_normalized(
    *,
    reconstruct_fn: Any,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    input_centers: torch.Tensor,
) -> torch.Tensor:
    sig = inspect.signature(reconstruct_fn)
    names = set(sig.parameters.keys())
    if "delta_centers" in names:
        return input_centers + translations
    q_norm = F.normalize(rotations, dim=-1, eps=1e-8)
    return quaternion_apply(q_norm, input_centers) + translations


def _collision_proxy_case_mm(
    *,
    pred_points_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    margin_mm: float,
    max_points_per_tooth: int,
) -> float:
    # pred_points_world: (T, P, 3), tooth_mask: (T,)
    num_teeth, num_points, _ = pred_points_world.shape
    if num_teeth < 2:
        return 0.0

    if num_points > max_points_per_tooth:
        step = max(1, int(math.ceil(float(num_points) / float(max_points_per_tooth))))
        idx = torch.arange(0, num_points, step, device=pred_points_world.device)[
            :max_points_per_tooth
        ]
        pts = pred_points_world[:, idx, :]
    else:
        pts = pred_points_world

    pair_vals: List[torch.Tensor] = []

    def _arch_range(start: int, end: int) -> None:
        nonlocal pair_vals
        if end - start < 2:
            return
        for j in range(start, end - 1):
            if not bool(tooth_mask[j]) or not bool(tooth_mask[j + 1]):
                continue
            a = pts[j]  # (P, 3)
            b = pts[j + 1]  # (P, 3)
            d = torch.cdist(a.unsqueeze(0), b.unsqueeze(0), p=2).squeeze(0)  # (P, P)
            d_ab = d.min(dim=-1).values
            d_ba = d.min(dim=0).values
            d_sym = 0.5 * (d_ab + d_ba)
            penetration = F.relu(float(margin_mm) - d_sym)
            pair_vals.append(penetration.mean())

    _arch_range(0, min(16, num_teeth))
    _arch_range(16, min(32, num_teeth))

    if len(pair_vals) == 0:
        return 0.0
    stacked = torch.stack(pair_vals)
    return float(stacked.mean().item())


def _resolve_cross_jaw_masks(
    *, tooth_mask: torch.Tensor, jaw_ids: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Resolve upper/lower masks for cross-jaw pairing.

    Priority:
    1) use `jaw_ids` if available and at least two jaw labels are present;
    2) fallback to slot convention: [0..15] upper, [16..31] lower.
    """
    mask = tooth_mask.bool()
    num_teeth = int(mask.numel())
    if num_teeth == 0:
        empty = torch.zeros_like(mask, dtype=torch.bool)
        return empty, empty

    if (jaw_ids is not None) and torch.is_tensor(jaw_ids) and jaw_ids.numel() == num_teeth:
        jaw_ids_i64 = jaw_ids.to(dtype=torch.int64)
        valid = mask
        labels = torch.unique(jaw_ids_i64[valid])
        if int(labels.numel()) >= 2:
            label_means: List[Tuple[float, int]] = []
            for label in labels.tolist():
                label_mask = valid & (jaw_ids_i64 == int(label))
                if bool(label_mask.any()):
                    idx = torch.nonzero(label_mask, as_tuple=False).squeeze(-1).float()
                    label_means.append((float(idx.mean().item()), int(label)))
            if len(label_means) >= 2:
                label_means.sort(key=lambda x: x[0])
                upper_label = int(label_means[0][1])
                lower_label = int(label_means[-1][1])
                upper_mask = valid & (jaw_ids_i64 == upper_label)
                lower_mask = valid & (jaw_ids_i64 == lower_label)
                if bool(upper_mask.any()) and bool(lower_mask.any()):
                    return upper_mask, lower_mask

    split = min(16, num_teeth)
    idx = torch.arange(num_teeth, device=mask.device)
    upper_mask = mask & (idx < split)
    lower_mask = mask & (idx >= split)
    return upper_mask, lower_mask


def _cross_jaw_clearance_proxy_case_mm(
    *,
    pred_points_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    jaw_ids: Optional[torch.Tensor],
    max_points_per_tooth: int,
    pair_top_k: int,
) -> Dict[str, Any]:
    """
    Compute cross-jaw clearance proxy (upper-vs-lower only) for one case.

    Returns:
    - `topk_mean_nn_mm`: mean of K tightest pairwise symmetric mean-NN distances.
    - `global_min_dist_mm`: minimal point-to-point distance over all upper-lower pairs.
    - `pair_count`: number of evaluated upper-lower tooth pairs.
    """
    num_teeth, num_points, _ = pred_points_world.shape
    if num_teeth < 2:
        return {
            "topk_mean_nn_mm": None,
            "global_min_dist_mm": None,
            "pair_count": 0,
        }

    if num_points > max_points_per_tooth:
        step = max(1, int(math.ceil(float(num_points) / float(max_points_per_tooth))))
        idx = torch.arange(0, num_points, step, device=pred_points_world.device)[
            :max_points_per_tooth
        ]
        pts = pred_points_world[:, idx, :]
    else:
        pts = pred_points_world

    upper_mask, lower_mask = _resolve_cross_jaw_masks(tooth_mask=tooth_mask, jaw_ids=jaw_ids)
    upper_idx = torch.nonzero(upper_mask, as_tuple=False).squeeze(-1)
    lower_idx = torch.nonzero(lower_mask, as_tuple=False).squeeze(-1)
    if (int(upper_idx.numel()) == 0) or (int(lower_idx.numel()) == 0):
        return {
            "topk_mean_nn_mm": None,
            "global_min_dist_mm": None,
            "pair_count": 0,
        }

    pair_mean_vals: List[float] = []
    global_min_dist: Optional[float] = None
    for up_i in upper_idx.tolist():
        a = pts[int(up_i)]
        for lo_i in lower_idx.tolist():
            b = pts[int(lo_i)]
            d = torch.cdist(a.unsqueeze(0), b.unsqueeze(0), p=2).squeeze(0)  # (P, P)
            d_ab = d.min(dim=-1).values
            d_ba = d.min(dim=0).values
            d_sym = 0.5 * (d_ab + d_ba)
            pair_mean_vals.append(float(d_sym.mean().item()))
            pair_min = float(d.min().item())
            if (global_min_dist is None) or (pair_min < global_min_dist):
                global_min_dist = pair_min

    if len(pair_mean_vals) == 0:
        return {
            "topk_mean_nn_mm": None,
            "global_min_dist_mm": None,
            "pair_count": 0,
        }

    k = max(1, int(pair_top_k))
    sorted_means = sorted(pair_mean_vals)
    topk_vals = sorted_means[:k]
    return {
        "topk_mean_nn_mm": float(sum(topk_vals) / float(len(topk_vals))),
        "global_min_dist_mm": float(global_min_dist) if global_min_dist is not None else None,
        "pair_count": int(len(pair_mean_vals)),
    }


def _build_case_top_k_lists(
    values: Sequence[Tuple[str, float]], top_k: int
) -> Dict[str, List[Dict[str, Any]]]:
    finite = [(cid, float(v)) for cid, v in values if math.isfinite(float(v))]
    sorted_asc = sorted(finite, key=lambda x: x[1])
    sorted_desc = list(reversed(sorted_asc))
    return {
        "tightest": [
            {"case_id": cid, "value": float(v)} for cid, v in sorted_asc[:top_k]
        ],
        "loosest": [
            {"case_id": cid, "value": float(v)} for cid, v in sorted_desc[:top_k]
        ],
    }


def _build_case_extrema(
    values: Sequence[Tuple[str, float]], top_k: int
) -> Dict[str, Any]:
    finite = [(cid, float(v)) for cid, v in values if math.isfinite(float(v))]
    if len(finite) == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "min": None,
            "max": None,
            "closest_to_mean": None,
            "top_k_best": [],
            "top_k_worst": [],
        }

    sorted_asc = sorted(finite, key=lambda x: x[1])
    sorted_desc = list(reversed(sorted_asc))
    vals = torch.tensor([v for _, v in finite], dtype=torch.float32)
    mean_val = float(vals.mean().item())
    closest = min(finite, key=lambda x: abs(float(x[1]) - mean_val))

    return {
        "count": len(finite),
        "mean": mean_val,
        "min": {"case_id": sorted_asc[0][0], "value": float(sorted_asc[0][1])},
        "max": {"case_id": sorted_desc[0][0], "value": float(sorted_desc[0][1])},
        "closest_to_mean": {"case_id": closest[0], "value": float(closest[1])},
        "top_k_best": [
            {"case_id": cid, "value": float(v)} for cid, v in sorted_asc[:top_k]
        ],
        "top_k_worst": [
            {"case_id": cid, "value": float(v)} for cid, v in sorted_desc[:top_k]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified evaluation stage for workflow_v4"
    )
    parser.add_argument("--workspace-root", type=str, required=True)
    parser.add_argument("--module-dir", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--config-snapshot", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--case-split", type=str, default=None)
    parser.add_argument("--splits", type=str, default="val")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--inference-from-snapshot-dataset", action="store_true")
    parser.add_argument("--compute-collision-proxy", action="store_true")
    parser.add_argument("--collision-proxy-margin-mm", type=float, default=0.2)
    parser.add_argument("--collision-proxy-max-points-per-tooth", type=int, default=256)
    parser.add_argument("--cross-jaw-max-points-per-tooth", type=int, default=256)
    parser.add_argument("--cross-jaw-pair-top-k", type=int, default=3)
    parser.add_argument("--cross-jaw-collision-threshold-mm", type=float, default=0.1)
    parser.add_argument("--case-extrema-top-k", type=int, default=3)
    parser.add_argument("--identity-shift-mm-threshold", type=float, default=1.0)
    parser.add_argument("--identity-rot-deg-threshold", type=float, default=5.0)
    parser.add_argument(
        "--locked-eval-manifests",
        type=str,
        default=None,
        help="Optional JSON object mapping eval split names to locked manifest paths.",
    )
    parser.add_argument("--single-batch", action="store_true")
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).resolve()
    module_dir = _resolve_path(args.module_dir, root=workspace_root)
    config_path = _resolve_path(args.config, root=workspace_root)
    output_dir = _resolve_path(args.output_dir, root=workspace_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    if int(args.cross_jaw_max_points_per_tooth) <= 0:
        raise ValueError("--cross-jaw-max-points-per-tooth must be > 0")
    if int(args.cross_jaw_pair_top_k) <= 0:
        raise ValueError("--cross-jaw-pair-top-k must be > 0")
    if float(args.cross_jaw_collision_threshold_mm) < 0.0:
        raise ValueError("--cross-jaw-collision-threshold-mm must be >= 0")

    api = _import_module_api(module_dir=module_dir, workspace_root=workspace_root)
    cfg = api.ModuleConfig.from_yaml(config_path)

    cfg, snapshot_meta, snapshot_path = _resolve_snapshot_cfg(
        cfg=cfg,
        api=api,
        module_dir=module_dir,
        config_snapshot_override=args.config_snapshot,
        inference_from_snapshot_dataset=bool(args.inference_from_snapshot_dataset),
    )
    _assert_eval_dataset_has_no_train_aug(cfg)
    final_cfg_path = output_dir / "generated_evaluation_final.yaml"
    _write_yaml(final_cfg_path, cfg)

    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    device = torch.device(cfg.training.device)
    model, model_build_meta = _build_model_for_eval(
        cfg=cfg,
        api=api,
        module_dir=module_dir,
        device=device,
    )

    checkpoint_cli = str(args.checkpoint).strip() if args.checkpoint else None
    ckpt_path, checkpoint_meta = api.resolve_checkpoint_path(
        cfg=cfg,
        module_dir=module_dir,
        cli_checkpoint=checkpoint_cli,
    )
    if ckpt_path is None:
        raise ValueError("Checkpoint could not be resolved")
    _load_checkpoint(model, ckpt_path, device)
    model.eval()

    case_split_payload: Dict[str, Any] = {}
    case_split_path: Optional[Path] = None
    if args.case_split:
        case_split_path = _resolve_path(args.case_split, root=workspace_root)
        if not case_split_path.exists():
            raise FileNotFoundError(f"Case split file not found: {case_split_path}")
        case_split_payload = _read_json(case_split_path)

    eval_splits = _parse_splits(args.splits)
    locked_eval_manifests = _load_locked_eval_manifests(args.locked_eval_manifests)
    for locked_split in locked_eval_manifests.keys():
        if locked_split not in eval_splits:
            eval_splits.append(locked_split)
    output_space = (
        str(getattr(cfg.runtime, "output_space", "world") or "world").strip().lower()
    )
    if output_space not in {"world", "normalized"}:
        raise ValueError(f"Unsupported runtime.output_space: {output_space}")

    export_revision_json = bool(getattr(cfg.runtime, "export_revision_json", True))
    export_target_revision_json = bool(
        getattr(cfg.runtime, "export_target_revision_json", True)
    )

    eval_loss_kwargs = cfg.loss_kwargs()
    if bool(eval_loss_kwargs.get("use_pointwise", False)):
        target_pw = cfg.training.pointwise_target_weight
        eval_loss_kwargs["w_pointwise"] = 0.0 if target_pw is None else float(target_pw)
    else:
        eval_loss_kwargs["w_pointwise"] = 0.0

    summary: Dict[str, Any] = {
        "created_at": _now_iso(),
        "workflow_version": "workflow_v4.evaluation.v1",
        "module_dir": str(module_dir),
        "workspace_root": str(workspace_root),
        "config_path": str(config_path),
        "final_config_path": str(final_cfg_path),
        "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
        "snapshot_meta": snapshot_meta,
        "checkpoint": str(ckpt_path),
        "checkpoint_meta": checkpoint_meta,
        "model_build_meta": model_build_meta,
        "case_split_path": (
            str(case_split_path) if case_split_path is not None else None
        ),
        "eval_splits_requested": list(eval_splits),
        "locked_eval_manifests": {
            name: data.get("path") for name, data in locked_eval_manifests.items()
        },
        "effective_dataset": {
            "batch_size": int(cfg.dataset.batch_size),
            "num_workers": int(cfg.dataset.num_workers),
        },
        "settings": {
            "inference_from_snapshot_dataset": bool(
                args.inference_from_snapshot_dataset
            ),
            "compute_collision_proxy": bool(args.compute_collision_proxy),
            "collision_proxy_margin_mm": float(args.collision_proxy_margin_mm),
            "collision_proxy_max_points_per_tooth": int(
                args.collision_proxy_max_points_per_tooth
            ),
            "cross_jaw_clearance_proxy_enabled": True,
            "cross_jaw_max_points_per_tooth": int(args.cross_jaw_max_points_per_tooth),
            "cross_jaw_pair_top_k": int(args.cross_jaw_pair_top_k),
            "cross_jaw_collision_threshold_mm": float(
                args.cross_jaw_collision_threshold_mm
            ),
            "case_extrema_top_k": int(args.case_extrema_top_k),
            "identity_shift_mm_threshold": float(args.identity_shift_mm_threshold),
            "identity_rot_deg_threshold": float(args.identity_rot_deg_threshold),
            "single_batch": bool(args.single_batch),
            "output_space": output_space,
            "export_revision_json": bool(export_revision_json),
            "export_target_revision_json": bool(export_target_revision_json),
        },
        "splits": {},
    }

    failed_splits: List[str] = []

    for split_name in eval_splits:
        selected_case_ids: Optional[List[str]] = None
        locked_manifest = locked_eval_manifests.get(split_name)
        if case_split_path is not None:
            if locked_manifest is not None:
                selected_case_ids = [str(v) for v in locked_manifest.get("case_ids", [])]
                split_reason = None
                if not selected_case_ids:
                    split_reason = f"locked eval manifest has no cases: {locked_manifest.get('path')}"
                    selected_case_ids = None
            else:
                selected_case_ids, split_reason = _load_case_ids_from_split(
                    case_split_payload, split_name
                )
            if selected_case_ids is None:
                summary["splits"][split_name] = {
                    "status": "skipped",
                    "reason": split_reason,
                    "selected_case_count": 0,
                }
                print(f"[evaluation] split={split_name} skipped: {split_reason}")
                continue
        else:
            split_reason = None
            if locked_manifest is not None:
                selected_case_ids = [str(v) for v in locked_manifest.get("case_ids", [])]

        try:
            dataset = replace(
                cfg.dataset,
                case_ids=selected_case_ids,
                val_fraction=0.0,
            )
            cfg_split = replace(cfg, dataset=dataset)
            loader, _, info = api.build_training_dataloaders(
                cfg_split, base_dir=module_dir
            )

            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            case_json_dir = split_dir / str(
                getattr(cfg.runtime, "case_json_subdir", "case_json")
            )
            case_json_dir.mkdir(parents=True, exist_ok=True)

            revision_name = str(cfg.dataset.revision_filename or "revision1.json")
            revision_name_stem = Path(revision_name).stem
            pred_revision_json_dir = (
                split_dir
                / str(
                    getattr(cfg.runtime, "revision_json_subdir", "revision_json_pred")
                )
                / revision_name_stem
            )
            target_revision_json_dir = (
                split_dir
                / str(
                    getattr(
                        cfg.runtime,
                        "target_revision_json_subdir",
                        "revision_json_target",
                    )
                )
                / revision_name_stem
            )
            if export_revision_json:
                pred_revision_json_dir.mkdir(parents=True, exist_ok=True)
            if export_target_revision_json:
                target_revision_json_dir.mkdir(parents=True, exist_ok=True)

            sum_metrics: MutableMapping[str, float] = {}
            sum_forward_metrics: MutableMapping[str, float] = {}
            count_forward_metrics: MutableMapping[str, int] = {}
            exported_cases = 0
            processed_batches = 0

            model_center_all: List[torch.Tensor] = []
            model_rot_all: List[torch.Tensor] = []
            base_center_all: List[torch.Tensor] = []
            base_rot_all: List[torch.Tensor] = []
            model_center_non: List[torch.Tensor] = []
            model_rot_non: List[torch.Tensor] = []
            base_center_non: List[torch.Tensor] = []
            base_rot_non: List[torch.Tensor] = []

            per_case_metric_values: Dict[str, List[Tuple[str, float]]] = {
                "loss_total": [],
                "loss_rot": [],
                "loss_trans": [],
                "all_center_err_mm_mean": [],
                "all_rot_err_deg_mean": [],
                "non_identity_center_err_mm_mean": [],
                "non_identity_rot_err_deg_mean": [],
                "cross_jaw_topk_mean_nn_mm": [],
                "cross_jaw_global_min_dist_mm": [],
                "cross_jaw_pair_count": [],
                "inter_arch_collision_flag": [],
            }
            motion_ratio_values: Dict[str, List[torch.Tensor]] = {
                "motion_magnitude_ratio_shift_ge_0p2": [],
                "motion_magnitude_ratio_shift_ge_0p5": [],
                "horizontal_motion_ratio_shift_ge_0p2": [],
                "horizontal_motion_ratio_shift_ge_0p5": [],
                "motion_undershoot_flag_0p85_shift_ge_0p2": [],
                "motion_undershoot_flag_0p85_shift_ge_0p5": [],
                "motion_ratio_anterior": [],
                "motion_ratio_premolar": [],
                "motion_ratio_molar": [],
                "horizontal_motion_ratio_anterior": [],
                "horizontal_motion_ratio_premolar": [],
                "horizontal_motion_ratio_molar": [],
            }
            extra_eval_metric_values: Dict[str, List[float]] = {}
            if bool(args.compute_collision_proxy):
                per_case_metric_values["collision_proxy_mm"] = []

            with torch.no_grad():
                for batch_idx, batch in enumerate(loader):
                    if args.single_batch and batch_idx > 0:
                        break
                    processed_batches += 1
                    batch = _to_device(batch, device)
                    if locked_manifest is not None:
                        split_lower = split_name.lower()
                        inconsistent = "inconsistent" in split_lower
                        _apply_locked_eval_manifest_to_batch(
                            batch,
                            case_rows_by_id=locked_manifest.get("by_case", {}),
                            inconsistent=bool(inconsistent),
                        )

                    model_forward_kwargs = _build_model_forward_kwargs(
                        model=model, batch=batch
                    )
                    out = model(**model_forward_kwargs)
                    bsz = int(out["rotations"].shape[0])
                    for forward_key in (
                        "cross_jaw_contribution",
                        "cross_jaw_normal_valid_rate",
                    ):
                        if forward_key not in out:
                            continue
                        raw_val = out[forward_key]
                        val = (
                            float(raw_val.detach().cpu())
                            if torch.is_tensor(raw_val)
                            else float(raw_val)
                        )
                        sum_forward_metrics[forward_key] = float(
                            sum_forward_metrics.get(forward_key, 0.0)
                            + val * float(bsz)
                        )
                        count_forward_metrics[forward_key] = int(
                            count_forward_metrics.get(forward_key, 0) + bsz
                        )

                    pred_t_world = _reconstruct_final_centers_world(
                        reconstruct_fn=api.reconstruct_final_centers_world,
                        rotations=out["rotations"],
                        translations=out["translations"],
                        input_centers=batch["centers"],
                        normalization_scale_xyz=batch["normalization_scale_xyz"],
                        normalization_shift=batch["normalization_shift"],
                    )
                    target_t_world = _reconstruct_final_centers_world(
                        reconstruct_fn=api.reconstruct_final_centers_world,
                        rotations=batch["target_q"],
                        translations=batch["target_t"],
                        input_centers=batch["centers"],
                        normalization_scale_xyz=batch["normalization_scale_xyz"],
                        normalization_shift=batch["normalization_shift"],
                    )

                    if output_space == "world":
                        pred_t_out = pred_t_world
                        target_t_out = target_t_world
                    else:
                        pred_t_out = _reconstruct_final_centers_normalized(
                            reconstruct_fn=api.reconstruct_final_centers_world,
                            rotations=out["rotations"],
                            translations=out["translations"],
                            input_centers=batch["centers"],
                        )
                        target_t_out = _reconstruct_final_centers_normalized(
                            reconstruct_fn=api.reconstruct_final_centers_world,
                            rotations=batch["target_q"],
                            translations=batch["target_t"],
                            input_centers=batch["centers"],
                        )

                    effective_mask = batch["tooth_mask"].bool()
                    if "target_tooth_mask" in batch:
                        effective_mask = (
                            effective_mask & batch["target_tooth_mask"].bool()
                        )

                    rot_err_deg = _rotation_error_deg(
                        out["rotations"], batch["target_q"]
                    )
                    center_err_mm = torch.linalg.vector_norm(
                        pred_t_world - target_t_world, dim=-1
                    )
                    center_in_world = batch["centers"] * batch[
                        "normalization_scale_xyz"
                    ].view(-1, 1, 3) + batch["normalization_shift"].view(-1, 1, 3)
                    target_shift_mm = torch.linalg.vector_norm(
                        target_t_world - center_in_world, dim=-1
                    )
                    motion_vals = _collect_motion_ratio_eval_values(
                        pred_centers_world=pred_t_world,
                        target_centers_world=target_t_world,
                        input_centers_world=center_in_world,
                        target_q=batch["target_q"],
                        tooth_mask=effective_mask,
                        occlusal_dirs=(
                            batch["occlusal_dirs"]
                            if "occlusal_dirs" in batch
                            and torch.is_tensor(batch["occlusal_dirs"])
                            else None
                        ),
                        tooth_label_ids=(
                            batch["tooth_label_ids"]
                            if "tooth_label_ids" in batch
                            and torch.is_tensor(batch["tooth_label_ids"])
                            else None
                        ),
                    )
                    for key, val in motion_vals.items():
                        if key in motion_ratio_values and int(val.numel()) > 0:
                            motion_ratio_values[key].append(val)
                    target_rot_from_identity_deg = _target_rotation_from_identity_deg(
                        batch["target_q"]
                    )
                    non_identity_mask = effective_mask & (
                        (target_shift_mm >= float(args.identity_shift_mm_threshold))
                        | (
                            target_rot_from_identity_deg
                            >= float(args.identity_rot_deg_threshold)
                        )
                    )
                    if (
                        bool(getattr(cfg.training, "compute_local_translation_metrics", False))
                        and api.local_translation_metrics_fn is not None
                    ):
                        local_vals = api.local_translation_metrics_fn(
                            pred_t=out["translations"].detach(),
                            target_t=batch["target_t"].detach(),
                            tooth_mask=effective_mask,
                            target_tooth_mask=None,
                            locked_teeth_mask=None,
                            normalization_scale_xyz=batch["normalization_scale_xyz"].detach(),
                            centers=batch["centers"].detach(),
                            jaw_ids=batch.get("jaw_ids", None),
                            occlusal_dirs=batch.get("occlusal_dirs", None),
                            buccal_dirs=batch.get("buccal_dirs", None),
                            tooth_label_ids=batch.get("tooth_label_ids", None),
                            bases=("tooth_dirs", "arch_curve"),
                            arch_fallback="skip",
                            min_valid_teeth_per_jaw=int(
                                getattr(cfg.training, "arch_curve_min_valid_teeth_per_jaw", 6)
                            ),
                        )
                        for key, value in local_vals.items():
                            if value is not None and math.isfinite(float(value)):
                                extra_eval_metric_values.setdefault(str(key), []).append(float(value))

                    if (
                        bool(getattr(cfg.training, "compute_arch_curve_metrics", False))
                        and api.arch_form_metrics_fn is not None
                    ):
                        arch_vals = api.arch_form_metrics_fn(
                            input_centers_world=center_in_world.detach(),
                            pred_centers_world=pred_t_world.detach(),
                            target_centers_world=target_t_world.detach(),
                            tooth_mask=effective_mask,
                            jaw_ids=batch.get("jaw_ids", None),
                            target_shift_mm=target_shift_mm.detach(),
                            tooth_label_ids=batch.get("tooth_label_ids", None),
                            sample_count=int(getattr(cfg.training, "arch_curve_sample_count", 100)),
                            min_valid_teeth_per_jaw=int(
                                getattr(cfg.training, "arch_curve_min_valid_teeth_per_jaw", 6)
                            ),
                            fit_mode=str(getattr(cfg.training, "arch_curve_fit_mode", "polyline")),
                            curvature_fit_mode=str(
                                getattr(cfg.training, "arch_curve_curvature_fit_mode", "catmull_rom")
                            ),
                            compute_frechet=bool(
                                getattr(cfg.training, "arch_curve_compute_frechet_metrics", False)
                            ),
                            non_id_shift_threshold_mm=float(args.identity_shift_mm_threshold),
                        )
                        for key, value in arch_vals.items():
                            if value is not None and math.isfinite(float(value)):
                                extra_eval_metric_values.setdefault(str(key), []).append(float(value))

                    baseline_center_err_mm = target_shift_mm
                    baseline_rot_err_deg = target_rot_from_identity_deg

                    model_center_all.append(
                        center_err_mm[effective_mask].detach().cpu()
                    )
                    model_rot_all.append(rot_err_deg[effective_mask].detach().cpu())
                    base_center_all.append(
                        baseline_center_err_mm[effective_mask].detach().cpu()
                    )
                    base_rot_all.append(
                        baseline_rot_err_deg[effective_mask].detach().cpu()
                    )

                    model_center_non.append(
                        center_err_mm[non_identity_mask].detach().cpu()
                    )
                    model_rot_non.append(rot_err_deg[non_identity_mask].detach().cpu())
                    base_center_non.append(
                        baseline_center_err_mm[non_identity_mask].detach().cpu()
                    )
                    base_rot_non.append(
                        baseline_rot_err_deg[non_identity_mask].detach().cpu()
                    )

                    bsz = int(out["rotations"].shape[0])
                    case_ids = _as_case_list(
                        value=batch.get("case_id", None),
                        batch_size=bsz,
                        prefix=f"{split_name}_case",
                        start_idx=exported_cases,
                    )
                    rev_names = _as_rev_list(
                        value=batch.get("revision_name", None),
                        batch_size=bsz,
                        fallback=str(
                            info.get("revision_filename", cfg.dataset.revision_filename)
                        ),
                    )

                    for i in range(bsz):
                        case_id = case_ids[i]
                        raw_rot = out.get("raw_rotations", out["rotations"])
                        raw_trans = out.get("raw_translations", out["translations"])
                        pred_q_i = raw_rot[i : i + 1]
                        pred_t_i = raw_trans[i : i + 1]
                        case_loss_kwargs = {
                            "batch": batch,
                            "index": i,
                            "pred_q": pred_q_i,
                            "pred_t": pred_t_i,
                            "loss_kwargs": eval_loss_kwargs,
                        }
                        sig = inspect.signature(api.case_loss_fn)
                        if "final_q" in sig.parameters:
                            case_loss_kwargs["final_q"] = out["rotations"][i : i + 1]
                        if "final_t" in sig.parameters:
                            case_loss_kwargs["final_t"] = out["translations"][i : i + 1]
                        case_losses = api.case_loss_fn(**case_loss_kwargs)
                        for key, val in case_losses.items():
                            sum_metrics[key] = float(
                                sum_metrics.get(key, 0.0) + float(val)
                            )

                        per_case_metric_values["loss_total"].append(
                            (
                                case_id,
                                float(case_losses.get("loss_total", float("nan"))),
                            )
                        )
                        per_case_metric_values["loss_rot"].append(
                            (case_id, float(case_losses.get("loss_rot", float("nan"))))
                        )
                        per_case_metric_values["loss_trans"].append(
                            (
                                case_id,
                                float(case_losses.get("loss_trans", float("nan"))),
                            )
                        )

                        em = effective_mask[i]
                        nim = non_identity_mask[i]
                        all_center_mean = (
                            float(center_err_mm[i][em].mean().item())
                            if bool(em.any())
                            else float("nan")
                        )
                        all_rot_mean = (
                            float(rot_err_deg[i][em].mean().item())
                            if bool(em.any())
                            else float("nan")
                        )
                        non_center_mean = (
                            float(center_err_mm[i][nim].mean().item())
                            if bool(nim.any())
                            else float("nan")
                        )
                        non_rot_mean = (
                            float(rot_err_deg[i][nim].mean().item())
                            if bool(nim.any())
                            else float("nan")
                        )
                        per_case_metric_values["all_center_err_mm_mean"].append(
                            (case_id, all_center_mean)
                        )
                        per_case_metric_values["all_rot_err_deg_mean"].append(
                            (case_id, all_rot_mean)
                        )
                        per_case_metric_values[
                            "non_identity_center_err_mm_mean"
                        ].append((case_id, non_center_mean))
                        per_case_metric_values["non_identity_rot_err_deg_mean"].append(
                            (case_id, non_rot_mean)
                        )

                        q_norm = F.normalize(out["rotations"][i], dim=-1, eps=1e-8)
                        centered = batch["sampled_centered_pcds"][i]
                        rotated_norm = quaternion_apply(q_norm.unsqueeze(-2), centered)
                        scale_xyz = batch["normalization_scale_xyz"][i].view(1, 1, 3)
                        points_world = (
                            rotated_norm * scale_xyz + pred_t_world[i].unsqueeze(-2)
                        )

                        collision_proxy_val = None
                        if bool(args.compute_collision_proxy):
                            collision_proxy_val = _collision_proxy_case_mm(
                                pred_points_world=points_world,
                                tooth_mask=batch["tooth_mask"][i].bool(),
                                margin_mm=float(args.collision_proxy_margin_mm),
                                max_points_per_tooth=int(
                                    args.collision_proxy_max_points_per_tooth
                                ),
                            )
                            per_case_metric_values["collision_proxy_mm"].append(
                                (case_id, float(collision_proxy_val))
                            )

                        cross_jaw_proxy = _cross_jaw_clearance_proxy_case_mm(
                            pred_points_world=points_world,
                            tooth_mask=batch["tooth_mask"][i].bool(),
                            jaw_ids=(
                                batch["jaw_ids"][i]
                                if ("jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]))
                                else None
                            ),
                            max_points_per_tooth=int(args.cross_jaw_max_points_per_tooth),
                            pair_top_k=int(args.cross_jaw_pair_top_k),
                        )
                        cross_jaw_topk_mean_nn_mm = cross_jaw_proxy["topk_mean_nn_mm"]
                        cross_jaw_global_min_dist_mm = cross_jaw_proxy[
                            "global_min_dist_mm"
                        ]
                        cross_jaw_pair_count = int(cross_jaw_proxy["pair_count"])
                        inter_arch_collision_flag = None
                        if cross_jaw_global_min_dist_mm is not None:
                            min_dist_val = float(cross_jaw_global_min_dist_mm)
                            if math.isfinite(min_dist_val):
                                inter_arch_collision_flag = (
                                    1.0
                                    if min_dist_val
                                    <= float(args.cross_jaw_collision_threshold_mm)
                                    else 0.0
                                )
                                per_case_metric_values["inter_arch_collision_flag"].append(
                                    (case_id, float(inter_arch_collision_flag))
                                )
                        if cross_jaw_topk_mean_nn_mm is not None:
                            per_case_metric_values["cross_jaw_topk_mean_nn_mm"].append(
                                (case_id, float(cross_jaw_topk_mean_nn_mm))
                            )
                        if cross_jaw_global_min_dist_mm is not None:
                            per_case_metric_values[
                                "cross_jaw_global_min_dist_mm"
                            ].append((case_id, float(cross_jaw_global_min_dist_mm)))
                        per_case_metric_values["cross_jaw_pair_count"].append(
                            (case_id, float(cross_jaw_pair_count))
                        )

                        payload = {
                            "case_id": case_id,
                            "revision_name": rev_names[i],
                            "split": split_name,
                            "output_space": output_space,
                            "rotations_wxyz_pred": out["rotations"][i]
                            .detach()
                            .cpu()
                            .tolist(),
                            "translations_pred": pred_t_out[i].detach().cpu().tolist(),
                            "rotations_wxyz_target": batch["target_q"][i]
                            .detach()
                            .cpu()
                            .tolist(),
                            "translations_target": target_t_out[i]
                            .detach()
                            .cpu()
                            .tolist(),
                            "tooth_mask": batch["tooth_mask"][i]
                            .detach()
                            .cpu()
                            .tolist(),
                            "target_tooth_mask": batch["target_tooth_mask"][i]
                            .detach()
                            .cpu()
                            .tolist(),
                            "tooth_ids": batch["tooth_ids"][i].detach().cpu().tolist(),
                            "normalization_scale_xyz": batch["normalization_scale_xyz"][
                                i
                            ]
                            .detach()
                            .cpu()
                            .tolist(),
                            "normalization_shift": batch["normalization_shift"][i]
                            .detach()
                            .cpu()
                            .tolist(),
                            "losses": {k: float(v) for k, v in case_losses.items()},
                            "all_center_err_mm_mean": all_center_mean,
                            "all_rot_err_deg_mean": all_rot_mean,
                            "non_identity_center_err_mm_mean": non_center_mean,
                            "non_identity_rot_err_deg_mean": non_rot_mean,
                            "collision_proxy_mm": collision_proxy_val,
                            "cross_jaw_topk_mean_nn_mm": cross_jaw_topk_mean_nn_mm,
                            "cross_jaw_global_min_dist_mm": cross_jaw_global_min_dist_mm,
                            "cross_jaw_pair_count": cross_jaw_pair_count,
                            "cross_jaw_collision_threshold_mm": float(
                                args.cross_jaw_collision_threshold_mm
                            ),
                            "inter_arch_collision_flag": inter_arch_collision_flag,
                        }
                        if "tooth_label_ids" in batch and torch.is_tensor(
                            batch["tooth_label_ids"]
                        ):
                            payload["tooth_label_ids"] = (
                                batch["tooth_label_ids"][i].detach().cpu().tolist()
                            )
                        if "jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]):
                            payload["jaw_ids"] = (
                                batch["jaw_ids"][i].detach().cpu().tolist()
                            )

                        _write_json(
                            case_json_dir / _sanitize_case_path(case_id), payload
                        )

                        tooth_label_ids_i = (
                            batch["tooth_label_ids"][i].detach().cpu()
                            if "tooth_label_ids" in batch
                            and torch.is_tensor(batch["tooth_label_ids"])
                            else batch["tooth_ids"][i].detach().cpu()
                        )
                        export_mask_i = batch["tooth_mask"][i].detach().cpu().bool()
                        if "target_tooth_mask" in batch and torch.is_tensor(
                            batch["target_tooth_mask"]
                        ):
                            export_mask_i = (
                                export_mask_i
                                & batch["target_tooth_mask"][i].detach().cpu().bool()
                            )

                        if export_revision_json:
                            pred_payload = api.build_revision_payload_from_quaternions(
                                rotations_wxyz=out["rotations"][i].detach().cpu(),
                                final_centers_world=pred_t_world[i].detach().cpu(),
                                input_centers=batch["centers"][i].detach().cpu(),
                                normalization_scale_xyz=batch[
                                    "normalization_scale_xyz"
                                ][i]
                                .detach()
                                .cpu(),
                                normalization_shift=batch["normalization_shift"][i]
                                .detach()
                                .cpu(),
                                tooth_mask=export_mask_i,
                                tooth_label_ids=tooth_label_ids_i,
                            )
                            api.save_revision_payload(
                                pred_revision_json_dir / _sanitize_case_path(case_id),
                                pred_payload,
                            )

                        if export_target_revision_json:
                            target_payload = (
                                api.build_revision_payload_from_quaternions(
                                    rotations_wxyz=batch["target_q"][i].detach().cpu(),
                                    final_centers_world=target_t_world[i]
                                    .detach()
                                    .cpu(),
                                    input_centers=batch["centers"][i].detach().cpu(),
                                    normalization_scale_xyz=batch[
                                        "normalization_scale_xyz"
                                    ][i]
                                    .detach()
                                    .cpu(),
                                    normalization_shift=batch["normalization_shift"][i]
                                    .detach()
                                    .cpu(),
                                    tooth_mask=export_mask_i,
                                    tooth_label_ids=tooth_label_ids_i,
                                )
                            )
                            api.save_revision_payload(
                                target_revision_json_dir / _sanitize_case_path(case_id),
                                target_payload,
                            )

                        exported_cases += 1

            mean_losses = (
                {k: float(v / float(exported_cases)) for k, v in sum_metrics.items()}
                if exported_cases > 0
                else {}
            )

            m_center_all = _concat_or_empty(model_center_all)
            m_rot_all = _concat_or_empty(model_rot_all)
            b_center_all = _concat_or_empty(base_center_all)
            b_rot_all = _concat_or_empty(base_rot_all)
            m_center_non = _concat_or_empty(model_center_non)
            m_rot_non = _concat_or_empty(model_rot_non)
            b_center_non = _concat_or_empty(base_center_non)
            b_rot_non = _concat_or_empty(base_rot_non)

            model_all = {
                "tooth_count": int(m_center_all.numel()),
                "center_err_mm": _summary_stats(m_center_all),
                "rot_err_deg": _summary_stats(m_rot_all),
            }
            baseline_all = {
                "tooth_count": int(b_center_all.numel()),
                "center_err_mm": _summary_stats(b_center_all),
                "rot_err_deg": _summary_stats(b_rot_all),
            }
            model_non = {
                "tooth_count": int(m_center_non.numel()),
                "center_err_mm": _summary_stats(m_center_non),
                "rot_err_deg": _summary_stats(m_rot_non),
            }
            baseline_non = {
                "tooth_count": int(b_center_non.numel()),
                "center_err_mm": _summary_stats(b_center_non),
                "rot_err_deg": _summary_stats(b_rot_non),
            }
            improvements = {
                "all": {
                    "center_err_mm_mean_vs_identity": _safe_improvement(
                        model_all["center_err_mm"]["mean"],
                        baseline_all["center_err_mm"]["mean"],
                    ),
                    "rot_err_deg_mean_vs_identity": _safe_improvement(
                        model_all["rot_err_deg"]["mean"],
                        baseline_all["rot_err_deg"]["mean"],
                    ),
                },
                "non_identity": {
                    "center_err_mm_mean_vs_identity": _safe_improvement(
                        model_non["center_err_mm"]["mean"],
                        baseline_non["center_err_mm"]["mean"],
                    ),
                    "rot_err_deg_mean_vs_identity": _safe_improvement(
                        model_non["rot_err_deg"]["mean"],
                        baseline_non["rot_err_deg"]["mean"],
                    ),
                },
            }

            case_extrema = {
                key: _build_case_extrema(values, top_k=int(args.case_extrema_top_k))
                for key, values in per_case_metric_values.items()
            }
            cross_jaw_top_k_cases = _build_case_top_k_lists(
                per_case_metric_values.get("cross_jaw_topk_mean_nn_mm", []),
                top_k=int(args.case_extrema_top_k),
            )
            inter_arch_collision_vals = [
                float(v)
                for _, v in per_case_metric_values.get("inter_arch_collision_flag", [])
                if math.isfinite(float(v))
            ]
            inter_arch_collision_case_count = int(
                sum(1 for v in inter_arch_collision_vals if float(v) >= 0.5)
            )
            inter_arch_collision_eval_count = int(len(inter_arch_collision_vals))
            inter_arch_collision_rate = (
                float(
                    inter_arch_collision_case_count
                    / float(inter_arch_collision_eval_count)
                )
                if inter_arch_collision_eval_count > 0
                else None
            )
            motion_ratio_summary: Dict[str, Any] = {}
            motion_ratio_scalars: Dict[str, float] = {}
            for key, tensors in motion_ratio_values.items():
                vals = _concat_or_empty(tensors)
                if key.startswith("motion_undershoot_flag_"):
                    metric_name = key.replace(
                        "motion_undershoot_flag_", "motion_undershoot_rate_"
                    )
                    value = (
                        float(vals.mean().item())
                        if int(vals.numel()) > 0
                        else float("nan")
                    )
                    motion_ratio_summary[metric_name] = {
                        "mean": value,
                        "count": int(vals.numel()),
                    }
                    motion_ratio_scalars[metric_name] = value
                    continue
                stats = _ratio_metric_stats(vals)
                motion_ratio_summary[key] = {
                    **stats,
                    "count": int(vals.numel()),
                }
                if key in {
                    "motion_magnitude_ratio_shift_ge_0p2",
                    "motion_magnitude_ratio_shift_ge_0p5",
                    "horizontal_motion_ratio_shift_ge_0p2",
                    "horizontal_motion_ratio_shift_ge_0p5",
                }:
                    for stat_name, stat_value in stats.items():
                        if "_shift_ge_" in key:
                            prefix, suffix = key.split("_shift_ge_", 1)
                            motion_ratio_scalars[
                                f"{prefix}_{stat_name}_shift_ge_{suffix}"
                            ] = stat_value
                        else:
                            motion_ratio_scalars[f"{key}_{stat_name}"] = stat_value
                elif key.startswith("motion_ratio_") or key.startswith(
                    "horizontal_motion_ratio_"
                ):
                    motion_ratio_scalars[f"{key}_p50"] = stats["p50"]

            extra_eval_metric_summary = {
                key: {
                    "mean": float(torch.tensor(vals, dtype=torch.float32).mean().item()),
                    "count": int(len(vals)),
                }
                for key, vals in extra_eval_metric_values.items()
                if len(vals) > 0
            }
            extra_eval_metric_flat = {
                key: float(payload["mean"])
                for key, payload in extra_eval_metric_summary.items()
            }

            split_summary = {
                "status": "success",
                "split": split_name,
                "reason": split_reason,
                "selected_case_count": (
                    int(len(selected_case_ids))
                    if selected_case_ids is not None
                    else None
                ),
                "processed_batches": int(processed_batches),
                "exported_cases": int(exported_cases),
                "mean_losses": mean_losses,
                "model_forward_metrics": {
                    key: (
                        float(total) / float(count_forward_metrics.get(key, 1))
                        if int(count_forward_metrics.get(key, 0)) > 0
                        else None
                    )
                    for key, total in sum_forward_metrics.items()
                },
                "model_metrics": {
                    "all_teeth": model_all,
                    "non_identity_teeth": model_non,
                },
                "identity_baseline_metrics": {
                    "all_teeth": baseline_all,
                    "non_identity_teeth": baseline_non,
                },
                "improvements_vs_identity": improvements,
                "collision_proxy_mm": (
                    case_extrema.get("collision_proxy_mm")
                    if bool(args.compute_collision_proxy)
                    else None
                ),
                "cross_jaw_clearance_proxy_mm": {
                    "topk_mean_nn": case_extrema.get("cross_jaw_topk_mean_nn_mm"),
                    "global_min_dist": case_extrema.get("cross_jaw_global_min_dist_mm"),
                    "pair_count": case_extrema.get("cross_jaw_pair_count"),
                },
                "cross_jaw_top_k_cases": {
                    "tightest_by_topk_mean_nn": cross_jaw_top_k_cases["tightest"],
                    "loosest_by_topk_mean_nn": cross_jaw_top_k_cases["loosest"],
                },
                "inter_arch_collision_rate": {
                    "collision_threshold_mm": float(
                        args.cross_jaw_collision_threshold_mm
                    ),
                    "collision_case_count": inter_arch_collision_case_count,
                    "evaluated_case_count": inter_arch_collision_eval_count,
                    "collision_rate": inter_arch_collision_rate,
                },
                "motion_undershoot_diagnostics": motion_ratio_summary,
                "motion_undershoot_diagnostics_flat": motion_ratio_scalars,
                "local_arch_metrics": extra_eval_metric_summary,
                "local_arch_metrics_flat": extra_eval_metric_flat,
                "case_extrema": case_extrema,
                "paths": {
                    "split_dir": str(split_dir),
                    "case_json_dir": str(case_json_dir),
                    "revision_json_pred_dir": (
                        str(pred_revision_json_dir) if export_revision_json else None
                    ),
                    "revision_json_target_dir": (
                        str(target_revision_json_dir)
                        if export_target_revision_json
                        else None
                    ),
                },
                "data": {
                    "data_root": str(info.get("data_root", "")),
                    "source": str(info.get("source", "raw")),
                    "revision_filename": str(
                        info.get("revision_filename", cfg.dataset.revision_filename)
                    ),
                },
            }
            _write_json(split_dir / "split_summary.json", split_summary)
            summary["splits"][split_name] = split_summary
            print(
                f"[evaluation] split={split_name} cases={split_summary['exported_cases']} "
                f"loss_total={_to_float(split_summary['mean_losses'].get('loss_total', None))}"
            )

        except Exception as exc:
            failed_splits.append(split_name)
            summary["splits"][split_name] = {
                "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"[evaluation] split={split_name} failed: {type(exc).__name__}: {exc}"
            )

    _write_json(output_dir / "evaluation_summary.json", summary)
    print(f"[evaluation] summary={output_dir / 'evaluation_summary.json'}")

    if len(failed_splits) > 0:
        raise RuntimeError(f"Evaluation failed for splits: {failed_splits}")


if __name__ == "__main__":
    main()
