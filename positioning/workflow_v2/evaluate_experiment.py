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
    }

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


@dataclass
class ModuleApi:
    ModuleConfig: Any
    DatasetConfig: Any
    build_training_dataloaders: Any
    PNPPToothTransformer: Any
    reconstruct_final_centers_world: Any
    build_revision_payload_from_quaternions: Any
    save_revision_payload: Any
    rebuild_cfg_from_snapshot: Any
    resolve_snapshot_path: Any
    resolve_checkpoint_path: Any
    case_loss_fn: Any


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

    return ModuleApi(
        ModuleConfig=getattr(config_mod, "ModuleConfig"),
        DatasetConfig=getattr(config_mod, "DatasetConfig"),
        build_training_dataloaders=getattr(data_mod, "build_training_dataloaders"),
        PNPPToothTransformer=getattr(model_mod, "PNPPToothTransformer"),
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
        if inference_from_snapshot_dataset:
            dataset = _build_dataset_from_snapshot(
                cfg=cfg,
                snapshot_path=snapshot_path,
                dataset_cls=api.DatasetConfig,
            )
            cfg = replace(cfg, dataset=dataset)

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
        description="Unified evaluation stage for workflow_v2"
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
    parser.add_argument("--case-extrema-top-k", type=int, default=3)
    parser.add_argument("--identity-shift-mm-threshold", type=float, default=1.0)
    parser.add_argument("--identity-rot-deg-threshold", type=float, default=5.0)
    parser.add_argument("--single-batch", action="store_true")
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).resolve()
    module_dir = _resolve_path(args.module_dir, root=workspace_root)
    config_path = _resolve_path(args.config, root=workspace_root)
    output_dir = _resolve_path(args.output_dir, root=workspace_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    api = _import_module_api(module_dir=module_dir, workspace_root=workspace_root)
    cfg = api.ModuleConfig.from_yaml(config_path)

    cfg, snapshot_meta, snapshot_path = _resolve_snapshot_cfg(
        cfg=cfg,
        api=api,
        module_dir=module_dir,
        config_snapshot_override=args.config_snapshot,
        inference_from_snapshot_dataset=bool(args.inference_from_snapshot_dataset),
    )
    final_cfg_path = output_dir / "generated_evaluation_final.yaml"
    _write_yaml(final_cfg_path, cfg)

    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    device = torch.device(cfg.training.device)
    model = api.PNPPToothTransformer(**cfg.model_kwargs()).to(device)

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
        "workflow_version": "workflow_v2.evaluation.v1",
        "module_dir": str(module_dir),
        "workspace_root": str(workspace_root),
        "config_path": str(config_path),
        "final_config_path": str(final_cfg_path),
        "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
        "snapshot_meta": snapshot_meta,
        "checkpoint": str(ckpt_path),
        "checkpoint_meta": checkpoint_meta,
        "case_split_path": (
            str(case_split_path) if case_split_path is not None else None
        ),
        "eval_splits_requested": list(eval_splits),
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
        if case_split_path is not None:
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
            }
            if bool(args.compute_collision_proxy):
                per_case_metric_values["collision_proxy_mm"] = []

            with torch.no_grad():
                for batch_idx, batch in enumerate(loader):
                    if args.single_batch and batch_idx > 0:
                        break
                    processed_batches += 1
                    batch = _to_device(batch, device)

                    model_forward_kwargs = _build_model_forward_kwargs(
                        model=model, batch=batch
                    )
                    out = model(**model_forward_kwargs)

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
                        pred_q_i = out["rotations"][i : i + 1]
                        pred_t_i = out["translations"][i : i + 1]
                        case_losses = api.case_loss_fn(
                            batch=batch,
                            index=i,
                            pred_q=pred_q_i,
                            pred_t=pred_t_i,
                            loss_kwargs=eval_loss_kwargs,
                        )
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

                        collision_proxy_val = None
                        if bool(args.compute_collision_proxy):
                            q_norm = F.normalize(out["rotations"][i], dim=-1, eps=1e-8)
                            centered = batch["sampled_centered_pcds"][i]
                            rotated_norm = quaternion_apply(
                                q_norm.unsqueeze(-2), centered
                            )
                            scale_xyz = batch["normalization_scale_xyz"][i].view(
                                1, 1, 3
                            )
                            points_world = rotated_norm * scale_xyz + pred_t_world[
                                i
                            ].unsqueeze(-2)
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
