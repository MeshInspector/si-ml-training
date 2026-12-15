from __future__ import annotations

from dataclasses import replace

import argparse
import itertools
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence

import torch
from pytorch3d.transforms import quaternion_apply

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is not installed

    def tqdm(iterable, *args, **kwargs):  # type: ignore[override]
        return iterable


if __package__ is None or __package__ == "":
    import sys

    # Allow direct execution:
    # `python pnnext_v15_v4/cli/inference_with_gt.py`
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v15_v4.engine.config import ModuleConfig
    from pnnext_v15_v4.engine.inference_runtime import (
        apply_case_split_selection,
        rebuild_cfg_from_snapshot,
        resolve_checkpoint_path,
        resolve_snapshot_path,
    )
    from pnnext_v15_v4.data.datasets import build_training_dataloaders
    from pnnext_v15_v4.modeling.losses import combined_qt_loss
    from pnnext_v15_v4.modeling.model import PNPPToothTransformer
    from pnnext_v15_v4.data.preprocessing import reconstruct_final_centers_world
    from pnnext_v15_v4.data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )
else:
    from ..engine.config import ModuleConfig
    from ..engine.inference_runtime import (
        apply_case_split_selection,
        rebuild_cfg_from_snapshot,
        resolve_checkpoint_path,
        resolve_snapshot_path,
    )
    from ..data.datasets import build_training_dataloaders
    from ..modeling.losses import combined_qt_loss
    from ..modeling.model import PNPPToothTransformer
    from ..data.preprocessing import reconstruct_final_centers_world
    from ..data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )

_LOSS_MATH_KEYS = {
    "w_rot",
    "w_trans",
    "w_collision",
    "w_bite_tight",
    "w_pointwise",
    "rot_mode",
    "trans_mode",
    "collision_margin",
    "collision_max_points_per_tooth",
    "use_locked_neighbor_collision",
    "w_locked_neighbor_collision",
    "locked_neighbor_collision_mode",
    "locked_neighbor_collision_margin_mm",
    "locked_neighbor_collision_eps_mm",
    "locked_neighbor_collision_c_min_mm",
    "locked_neighbor_collision_slot_radius",
    "locked_neighbor_collision_pair_nn_k",
    "locked_neighbor_collision_max_points_per_tooth",
    "locked_neighbor_collision_sampling_mode",
    "use_intra_arch_neighbor_contact",
    "w_intra_arch_neighbor_contact",
    "intra_arch_contact_mode",
    "intra_arch_contact_use_close_penalty",
    "intra_arch_contact_use_open_penalty",
    "intra_arch_contact_close_weight",
    "intra_arch_contact_open_weight",
    "intra_arch_contact_margin_mm",
    "intra_arch_contact_close_eps_mm",
    "intra_arch_contact_open_eps_mm",
    "intra_arch_contact_c_min_mm",
    "intra_arch_contact_slot_radius",
    "intra_arch_contact_pair_nn_k",
    "intra_arch_contact_max_points_per_tooth",
    "intra_arch_contact_sampling_mode",
    "intra_arch_contact_include_movable_movable",
    "intra_arch_contact_include_locked_movable",
    "intra_arch_contact_include_locked_locked_in_metrics",
    "use_bite_tight",
    "bite_eps_mm",
    "bite_c_min_mm",
    "bite_candidate_m",
    "bite_top_k_pairs",
    "bite_pair_nn_k",
    "bite_max_points_per_tooth",
    "use_bite_horizontal_vector",
    "w_bite_horizontal_vector",
    "bite_horizontal_norm_mm",
    "bite_horizontal_candidate_m",
    "bite_horizontal_target_pair_max_mm",
    "use_asymmetric_shift_progress",
    "w_asymmetric_shift_progress",
    "asymmetric_shift_under_weight",
    "asymmetric_shift_over_weight",
    "asymmetric_shift_norm_mm",
    "asymmetric_shift_min_target_mm",
    "use_asymmetric_rot_progress",
    "w_asymmetric_rot_progress",
    "asymmetric_rot_under_weight",
    "asymmetric_rot_over_weight",
    "asymmetric_rot_norm_deg",
    "asymmetric_rot_min_target_deg",
    "use_asymmetric_zone_multipliers",
    "asymm_zone_anterior_multiplier",
    "asymm_zone_premolar_multiplier",
    "asymm_zone_molar_multiplier",
    "locked_supervision_mode",
    "use_locked_identity_loss",
    "w_locked_identity",
    "locked_identity_trans_norm_mm",
    "locked_identity_rot_norm_deg",
    "locked_identity_trans_weight",
    "locked_identity_rot_weight",
    "use_social_six_weighting",
    "social_six_mul",
    "social_six_apply_to_rot",
    "social_six_apply_to_trans",
    "social_six_tooth_ids_upper",
    "social_six_tooth_ids_lower",
    "social_six_fallback_to_slots_if_no_labels",
    "normalize_effective_term_weights_mean_one",
    "use_occlusal_projection_overlap",
    "w_occlusal_projection_overlap",
    "use_occlusal_distance_uniformity",
    "w_occlusal_distance_uniformity",
    "occlusal_projection_tau_mm",
    "occlusal_candidate_m",
    "occlusal_pair_nn_k",
    "occlusal_max_points_per_tooth",
    "use_paper_l_uni",
    "w_paper_l_uni",
    "paper_l_uni_w_pior",
    "paper_l_ant_center_weight",
    "paper_l_ant_peak_weight",
    "paper_l_ant_axis_weight",
    "paper_l_ant_center_norm_mm",
    "paper_l_ant_peak_norm_mm",
    "paper_l_pior_var_norm_mm2",
    "paper_l_pior_projection_tau_mm",
    "paper_l_pior_distance_mode",
    "paper_l_pior_candidate_m",
    "paper_l_pior_max_points_per_tooth",
    "paper_l_ant_tooth_ids_upper",
    "paper_l_ant_tooth_ids_lower",
}


def _loss_math_kwargs(loss_kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Keep only mathematical kwargs accepted by `combined_qt_loss(...)`.
    """
    out: Dict[str, Any] = {}
    for key, value in loss_kwargs.items():
        if key in _LOSS_MATH_KEYS:
            out[key] = value
    return out


def _default_config_path() -> Path:
    """Resolve default YAML path: `config/default_inference_with_gt.yaml`."""
    return (
        Path(__file__).resolve().parent.parent
        / "config"
        / "default_inference_with_gt.yaml"
    )


def _default_output_dir(module_dir: Path, prefix: str) -> Path:
    """Build default output directory under `inference_outputs/` with timestamp."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return module_dir / "inference_outputs" / f"{prefix}_{stamp}"


def _load_checkpoint_if_any(
    model: PNPPToothTransformer, checkpoint_path: Optional[str], device: torch.device
) -> None:
    """
    Load model weights if checkpoint path is provided.

    Supports:
    - plain state_dict `.pt`
    - checkpoint dict with `model_state_dict` (train logger format)
    - checkpoint dict with legacy `model_state`

    Args:
        model: Model instance to load weights into.
        checkpoint_path: Optional checkpoint path. If `None`, loading is skipped.
        device: Target device for checkpoint deserialization.

    Raises:
        FileNotFoundError: If the provided checkpoint path does not exist.
    """
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            state = payload["model_state_dict"]
        elif "model_state" in payload:
            state = payload["model_state"]
        else:
            # Allow passing plain state_dict serialized as a dict of tensor params.
            state = payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)
    print(f"[ckpt] loaded: {path}")


def _transform_points(
    points: torch.Tensor, quat: torch.Tensor, centers_out: torch.Tensor
) -> torch.Tensor:
    """
    Apply per-tooth rigid transform to centered clouds.

    Args:
        points: Centered source clouds `(B, T, P, 3)` or `(B, P, 3)` depending
            on calling site after slicing.
        quat: Quaternions `(B, T, 4)` or `(B, 4)` in `(w, x, y, z)`.
        centers_out: Final tooth centers `(B, T, 3)` or `(B, 3)`.

    Returns:
        Transformed point tensor with the same batch/point structure as `points`.
    """
    q = torch.nn.functional.normalize(quat, dim=-1, eps=1e-8)
    return quaternion_apply(q.unsqueeze(-2), points) + centers_out.unsqueeze(-2)


def _deterministic_point_subsample(points: torch.Tensor, max_points: int) -> torch.Tensor:
    """
    Deterministically cap point count for locked collision diagnostics.
    """
    if int(points.shape[0]) <= int(max_points):
        return points
    idx = torch.linspace(
        0,
        int(points.shape[0]) - 1,
        steps=int(max_points),
        device=points.device,
    ).round().long()
    return points.index_select(0, idx)


def _locked_pair_collision_rate(
    *,
    pred_points_world: torch.Tensor | None,
    pred_centers_world: torch.Tensor,
    pair_mask: torch.Tensor,
    threshold_mm: float = 0.10,
    center_fallback_threshold_mm: float = 3.0,
    max_points_per_tooth: int = 64,
) -> torch.Tensor:
    """
    Compute case-level collision rate for selected locked-vs-movable pairs.

    Returns one scalar for the sliced case. If no valid pair exists, returns 0.
    This mirrors the training-side diagnostic and is intentionally conservative:
    any point NN distance below `threshold_mm` is counted as a collision.
    """
    flags: list[torch.Tensor] = []
    bsz, _num_teeth = pair_mask.shape[:2]
    threshold = pred_centers_world.new_tensor(float(threshold_mm))
    center_threshold = pred_centers_world.new_tensor(float(center_fallback_threshold_mm))
    for b_idx in range(bsz):
        pairs = torch.nonzero(pair_mask[b_idx], as_tuple=False)
        for pair in pairs:
            i = int(pair[0].item())
            j = int(pair[1].item())
            if pred_points_world is not None:
                pts_i = _deterministic_point_subsample(
                    pred_points_world[b_idx, i], int(max_points_per_tooth)
                )
                pts_j = _deterministic_point_subsample(
                    pred_points_world[b_idx, j], int(max_points_per_tooth)
                )
                if int(pts_i.numel()) == 0 or int(pts_j.numel()) == 0:
                    continue
                min_dist = torch.cdist(
                    pts_i.unsqueeze(0), pts_j.unsqueeze(0), p=2
                ).amin()
                flags.append((min_dist < threshold).to(dtype=torch.float32))
            else:
                center_dist = torch.linalg.vector_norm(
                    pred_centers_world[b_idx, i] - pred_centers_world[b_idx, j]
                )
                flags.append((center_dist < center_threshold).to(dtype=torch.float32))
    if not flags:
        return pred_centers_world.new_tensor(0.0)
    return torch.stack(flags).mean()


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """
    Move tensor values in batch to target device.

    Args:
        batch: Batch mapping with tensors and optional metadata fields.
        device: Target runtime device.

    Returns:
        New dictionary with tensors moved and metadata preserved as-is.
    """
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def _collect_model_cross_jaw_stats(model: torch.nn.Module) -> Dict[str, float]:
    """
    Collect scalar cross-jaw diagnostics exposed by model (if implemented).

    Expected keys:
    - `alpha_gate_*`
    - `bias_alpha_*`
    """
    getter = getattr(model, "get_cross_jaw_diagnostics", None)
    if not callable(getter):
        return {}
    try:
        raw = getter()
    except Exception:
        return {}
    out: Dict[str, float] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            try:
                out[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
    return out


def _as_case_list(
    value: Any, batch_size: int, prefix: str, start_idx: int
) -> List[str]:
    """
    Resolve per-sample case ids from collated batch metadata.

    If metadata is missing, fallback ids are generated.

    Args:
        value: Metadata field that may already contain case ids.
        batch_size: Number of samples in current batch.
        prefix: Prefix for synthetic fallback ids.
        start_idx: Running sample offset for deterministic fallback ids.

    Returns:
        List of `batch_size` case ids.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [f"{prefix}_{start_idx + i:06d}" for i in range(batch_size)]


def _as_rev_list(value: Any, batch_size: int, fallback: str) -> List[str]:
    """
    Resolve per-sample revision names from batch metadata.

    Args:
        value: Metadata field that may contain revision names.
        batch_size: Number of samples in current batch.
        fallback: Fallback revision name when metadata is missing.

    Returns:
        List of `batch_size` revision names.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [fallback for _ in range(batch_size)]


def _sanitize_case_path(case_id: str) -> Path:
    """
    Convert case id into safe relative path for output JSON.

    Keeps nested case ids like `synthetic_case_c/v2`.
    """
    parts = [p for p in case_id.replace("\\", "/").split("/") if p]
    cleaned = [p.replace(":", "_") for p in parts]
    if not cleaned:
        cleaned = ["unknown_case"]
    return Path(*cleaned).with_suffix(".json")


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    """
    Write JSON payload with stable UTF-8 formatting.

    Args:
        path: Destination JSON path.
        payload: Serializable mapping to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _parse_locked_teeth_csv(value: Optional[str]) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _load_locked_teeth_spec(args: argparse.Namespace) -> Any:
    csv_teeth = _parse_locked_teeth_csv(getattr(args, "locked_teeth", None))
    json_path = getattr(args, "locked_teeth_json", None)
    if not json_path:
        return csv_teeth
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"locked-teeth JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        if all(isinstance(row, dict) for row in payload):
            out: Dict[str, list[str]] = {}
            for row in payload:
                case_id = str(row.get("case_id", "")).strip()
                if not case_id:
                    continue
                teeth = row.get("locked_teeth", [])
                if isinstance(teeth, str):
                    teeth = _parse_locked_teeth_csv(teeth)
                out[case_id] = [str(v) for v in teeth]
            return out
        return [str(v) for v in payload]
    raise ValueError(
        "locked-teeth JSON must be a list, a case_id->teeth dict, or manifest rows."
    )


def _normalize_locked_token(value: Any) -> str:
    text = str(value).strip()
    try:
        as_float = float(text)
        if as_float.is_integer():
            return str(int(as_float))
    except Exception:
        pass
    return text


def _locked_teeth_for_case(spec: Any, case_id: str) -> set[str]:
    if not spec:
        return set()
    if isinstance(spec, Mapping):
        raw = spec.get(case_id, spec.get(Path(case_id).name, []))
    else:
        raw = spec
    if isinstance(raw, str):
        raw = _parse_locked_teeth_csv(raw)
    return {_normalize_locked_token(v) for v in (raw or [])}


def _build_locked_mask(
    batch: Mapping[str, Any],
    case_ids: Sequence[str],
    spec: Any,
    *,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not spec:
        return None
    tooth_ids = batch.get("tooth_label_ids", None)
    if not torch.is_tensor(tooth_ids):
        tooth_ids = batch.get("tooth_ids", None)
    if not torch.is_tensor(tooth_ids):
        raise ValueError("Locked teeth require tooth_label_ids or tooth_ids in batch.")
    mask = torch.zeros_like(tooth_ids, dtype=torch.bool, device=device)
    ids_cpu = tooth_ids.detach().cpu()
    for b_idx, case_id in enumerate(case_ids):
        locked = _locked_teeth_for_case(spec, str(case_id))
        if not locked:
            continue
        for slot in range(int(ids_cpu.shape[1])):
            token = _normalize_locked_token(ids_cpu[b_idx, slot].item())
            if token in locked:
                mask[b_idx, slot] = True
    return mask


def _snap_locked_teeth_in_batch(batch: MutableMapping[str, Any], locked_mask: torch.Tensor) -> None:
    """Pre-snap synthetic locked eval teeth to target and make their target identity."""
    if not bool(locked_mask.any().item()):
        batch["locked_teeth_mask"] = locked_mask
        return
    points = batch["sampled_centered_pcds"]
    centers = batch["centers"]
    target_q = torch.nn.functional.normalize(batch["target_q"], dim=-1, eps=1.0e-8)
    target_t = batch["target_t"]
    final_local = quaternion_apply(target_q.unsqueeze(-2), points)
    final_centers = centers + target_t
    lock_p = locked_mask.unsqueeze(-1).unsqueeze(-1)
    lock_v = locked_mask.unsqueeze(-1)
    batch["sampled_centered_pcds"] = torch.where(lock_p, final_local, points)
    batch["centers"] = torch.where(lock_v, final_centers, centers)
    for dir_key in ("occlusal_dirs", "buccal_dirs"):
        dirs = batch.get(dir_key, None)
        if torch.is_tensor(dirs) and dirs.shape == centers.shape:
            final_dirs = quaternion_apply(target_q, dirs)
            batch[dir_key] = torch.where(lock_v, final_dirs, dirs)
    identity_q = torch.zeros_like(target_q)
    identity_q[..., 0] = 1.0
    batch["target_q"] = torch.where(lock_v, identity_q, target_q)
    batch["target_t"] = torch.where(lock_v, torch.zeros_like(target_t), target_t)
    batch["locked_teeth_mask"] = locked_mask


def _force_locked_outputs(out: Dict[str, torch.Tensor], locked_mask: Optional[torch.Tensor]) -> None:
    if locked_mask is None or not bool(locked_mask.any().item()):
        return
    lock = locked_mask.unsqueeze(-1)
    identity_q = torch.zeros_like(out["rotations"])
    identity_q[..., 0] = 1.0
    out["rotations"] = torch.where(lock, identity_q, out["rotations"])
    out["translations"] = torch.where(
        lock, torch.zeros_like(out["translations"]), out["translations"]
    )


def _case_loss(
    batch: Mapping[str, Any],
    index: int,
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
    final_q: Optional[torch.Tensor],
    final_t: Optional[torch.Tensor],
    loss_kwargs: Mapping[str, Any],
) -> Dict[str, float]:
    """
    Compute loss metrics for a single case from a collated batch.

    Loss is mixed-space:
    - base rot/trans/pointwise/collision terms use normalized-space tensors;
    - bite_tight branch (when enabled) uses world-space geometry inputs.

    Args:
        batch: Collated batch mapping.
        index: Sample index inside batch.
        pred_q: Predicted quaternion tensor for one case `(1, T, 4)`.
        pred_t: Predicted delta-center tensor for one case `(1, T, 3)`.
        loss_kwargs: Arguments forwarded to `combined_qt_loss(...)`.

    Returns:
        Plain-Python dictionary of scalar losses for one case.
    """
    src = batch["sampled_centered_pcds"][index : index + 1]
    tgt_q = batch["target_q"][index : index + 1]
    tgt_t = batch["target_t"][index : index + 1]
    centers_in = batch["centers"][index : index + 1]
    pred_center_out = centers_in + pred_t
    final_q_eff = final_q if final_q is not None else pred_q
    final_t_eff = final_t if final_t is not None else pred_t
    tgt_center_out = centers_in + tgt_t
    pred_pts = _transform_points(src, pred_q, pred_center_out)
    tgt_pts = _transform_points(src, tgt_q, tgt_center_out)
    kwargs = _loss_math_kwargs(loss_kwargs)
    bite_active = bool(kwargs.get("use_bite_tight", False)) and (
        float(kwargs.get("w_bite_tight", 0.0)) > 0.0
    )
    occlusal_active = bool(kwargs.get("use_occlusal_projection_overlap", False)) or bool(
        kwargs.get("use_occlusal_distance_uniformity", False)
    )
    paper_l_uni_active = bool(kwargs.get("use_paper_l_uni", False))
    bite_horizontal_active = bool(kwargs.get("use_bite_horizontal_vector", False))
    asymmetric_shift_active = bool(kwargs.get("use_asymmetric_shift_progress", False))
    locked_neighbor_collision_active = bool(
        kwargs.get("use_locked_neighbor_collision", False)
    )
    intra_arch_contact_active = bool(kwargs.get("use_intra_arch_neighbor_contact", False))
    locked_active = (
        "locked_teeth_mask" in batch
        and torch.is_tensor(batch["locked_teeth_mask"])
    )
    pred_pts_world = None
    pred_pts_bite_collision = None
    pred_pts_world_bite_collision = None
    tgt_pts_world = None
    pred_centers_world = None
    pred_centers_world_bite_collision = None
    final_centers_world = None
    target_centers_world = None
    input_centers_world = None
    if (
        bite_active
        or occlusal_active
        or paper_l_uni_active
        or bite_horizontal_active
        or asymmetric_shift_active
        or locked_neighbor_collision_active
        or intra_arch_contact_active
        or locked_active
    ):
        scale_xyz = batch["normalization_scale_xyz"][index : index + 1]
        shift_xyz = batch["normalization_shift"][index : index + 1]
        input_centers_world = centers_in * scale_xyz.view(-1, 1, 3) + shift_xyz.view(
            -1, 1, 3
        )
        pred_centers_world = reconstruct_final_centers_world(
            delta_centers=pred_t,
            input_centers=centers_in,
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
        target_centers_world = reconstruct_final_centers_world(
            delta_centers=tgt_t,
            input_centers=centers_in,
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
        final_centers_world = reconstruct_final_centers_world(
            delta_centers=final_t_eff,
            input_centers=centers_in,
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
        if (
            bite_active
            or occlusal_active
            or paper_l_uni_active
            or locked_neighbor_collision_active
            or intra_arch_contact_active
            or locked_active
        ):
            scale = scale_xyz.view(-1, 1, 1, 3)
            shift = shift_xyz.view(-1, 1, 1, 3)
            pred_pts_world = pred_pts * scale + shift
            tgt_pts_world = tgt_pts * scale + shift
        locked_mask = (
            batch["locked_teeth_mask"][index : index + 1].bool()
            if locked_active
            else None
        )
        if (
            (
                bool(loss_kwargs.get("use_hard_locked_geometry_for_bite_collision", False))
                or locked_neighbor_collision_active
                or intra_arch_contact_active
            )
            and locked_mask is not None
            and bool(locked_mask.any().item())
            and (
                bite_active
                or float(kwargs.get("w_collision", 0.0)) > 0.0
                or locked_neighbor_collision_active
                or intra_arch_contact_active
            )
        ):
            identity_q = torch.zeros_like(pred_q)
            identity_q[..., 0] = 1.0
            geom_q = torch.where(locked_mask.unsqueeze(-1), identity_q, pred_q)
            geom_t = torch.where(locked_mask.unsqueeze(-1), torch.zeros_like(pred_t), pred_t)
            geom_center_out = centers_in + geom_t
            pred_pts_bite_collision = _transform_points(src, geom_q, geom_center_out)
            pred_centers_world_bite_collision = reconstruct_final_centers_world(
                delta_centers=geom_t,
                input_centers=centers_in,
                normalization_scale_xyz=scale_xyz,
                normalization_shift=shift_xyz,
            )
            pred_pts_world_bite_collision = (
                pred_pts_bite_collision * scale_xyz.view(-1, 1, 1, 3)
                + shift_xyz.view(-1, 1, 1, 3)
            )
    loss_dict = combined_qt_loss(
        pred_q=pred_q,
        pred_t=pred_t,
        target_q=tgt_q,
        target_t=tgt_t,
        pred_points=pred_pts,
        target_points=tgt_pts,
        pred_points_bite_collision=pred_pts_bite_collision,
        pred_points_world=pred_pts_world,
        target_points_world=tgt_pts_world,
        pred_points_world_bite_collision=pred_pts_world_bite_collision,
        pred_centers_world=pred_centers_world,
        target_centers_world=target_centers_world,
        pred_centers_world_bite_collision=pred_centers_world_bite_collision,
        input_centers_world=input_centers_world,
        jaw_ids=(
            batch["jaw_ids"][index : index + 1]
            if ("jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]))
            else None
        ),
        tooth_mask=batch["tooth_mask"][index : index + 1],
        target_tooth_mask=(
            batch["target_tooth_mask"][index : index + 1]
            if "target_tooth_mask" in batch
            else None
        ),
        tooth_label_ids=(
            batch["tooth_label_ids"][index : index + 1]
            if (
                "tooth_label_ids" in batch and torch.is_tensor(batch["tooth_label_ids"])
            )
            else None
        ),
        occlusal_dirs=(
            batch["occlusal_dirs"][index : index + 1]
            if ("occlusal_dirs" in batch and torch.is_tensor(batch["occlusal_dirs"]))
            else None
        ),
        locked_teeth_mask=locked_mask,
        anterior_peak_indices=(
            batch["anterior_peak_indices"][index : index + 1]
            if ("anterior_peak_indices" in batch and torch.is_tensor(batch["anterior_peak_indices"]))
            else None
        ),
        anterior_peak_mask=(
            batch["anterior_peak_mask"][index : index + 1]
            if ("anterior_peak_mask" in batch and torch.is_tensor(batch["anterior_peak_mask"]))
            else None
        ),
        **kwargs,
    )
    if locked_active and pred_centers_world is not None and target_centers_world is not None:
        locked = batch["locked_teeth_mask"][index : index + 1].bool()
        valid = batch["tooth_mask"][index : index + 1].bool()
        if "target_tooth_mask" in batch and torch.is_tensor(batch["target_tooth_mask"]):
            valid = valid & batch["target_tooth_mask"][index : index + 1].bool()
        locked = locked & valid
        movable = (~locked) & valid
        pred_q_n = torch.nn.functional.normalize(pred_q, dim=-1, eps=1.0e-8)
        final_q_n = torch.nn.functional.normalize(final_q_eff, dim=-1, eps=1.0e-8)
        tgt_q_n = torch.nn.functional.normalize(tgt_q, dim=-1, eps=1.0e-8)
        rot_err = 2.0 * torch.acos(
            torch.sum(pred_q_n * tgt_q_n, dim=-1).abs().clamp(max=1.0)
        ) * (180.0 / torch.pi)
        final_rot_err = 2.0 * torch.acos(
            torch.sum(final_q_n * tgt_q_n, dim=-1).abs().clamp(max=1.0)
        ) * (180.0 / torch.pi)
        center_err = torch.linalg.vector_norm(
            pred_centers_world - target_centers_world, dim=-1
        )
        final_center_err = (
            torch.linalg.vector_norm(final_centers_world - target_centers_world, dim=-1)
            if final_centers_world is not None
            else center_err
        )
        zero = pred_q.new_tensor(0.0)
        loss_dict["locked_tooth_count"] = locked.to(dtype=torch.float32).sum()
        locked_center = center_err[locked]
        locked_rot = rot_err[locked]
        movable_center = center_err[movable]
        movable_rot = rot_err[movable]
        final_locked_center = final_center_err[locked]
        final_locked_rot = final_rot_err[locked]
        loss_dict["raw_locked_identity_center_err_mm_mean"] = (
            locked_center.mean() if int(locked_center.numel()) > 0 else zero
        )
        loss_dict["raw_locked_identity_center_err_mm_p90"] = (
            torch.quantile(locked_center, 0.90)
            if int(locked_center.numel()) > 0
            else zero
        )
        loss_dict["raw_locked_identity_rot_err_deg_mean"] = (
            locked_rot.mean() if int(locked_rot.numel()) > 0 else zero
        )
        loss_dict["raw_locked_identity_rot_err_deg_p90"] = (
            torch.quantile(locked_rot, 0.90) if int(locked_rot.numel()) > 0 else zero
        )
        loss_dict["final_locked_identity_center_err_mm_mean"] = (
            final_locked_center.mean() if int(final_locked_center.numel()) > 0 else zero
        )
        loss_dict["final_locked_identity_center_err_mm_p90"] = (
            torch.quantile(final_locked_center, 0.90)
            if int(final_locked_center.numel()) > 0
            else zero
        )
        loss_dict["final_locked_identity_rot_err_deg_mean"] = (
            final_locked_rot.mean() if int(final_locked_rot.numel()) > 0 else zero
        )
        loss_dict["final_locked_identity_rot_err_deg_p90"] = (
            torch.quantile(final_locked_rot, 0.90)
            if int(final_locked_rot.numel()) > 0
            else zero
        )
        loss_dict["movable_center_err_mm_mean"] = (
            movable_center.mean() if int(movable_center.numel()) > 0 else zero
        )
        loss_dict["movable_center_err_mm_p90"] = (
            torch.quantile(movable_center, 0.90)
            if int(movable_center.numel()) > 0
            else zero
        )
        loss_dict["movable_rot_err_deg_mean"] = (
            movable_rot.mean() if int(movable_rot.numel()) > 0 else zero
        )
        loss_dict["movable_rot_err_deg_p90"] = (
            torch.quantile(movable_rot, 0.90) if int(movable_rot.numel()) > 0 else zero
        )
        bsz, num_teeth = locked.shape
        idx = torch.arange(num_teeth, device=locked.device).view(1, num_teeth)
        slot_dist = (idx.unsqueeze(-1) - idx.unsqueeze(-2)).abs()
        valid_pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        locked_pair = (
            locked.unsqueeze(-1)
            & movable.unsqueeze(-2)
            & valid_pair
            & (slot_dist > 0)
        )
        neighbor_pair = locked_pair & (slot_dist <= 2)
        pred_points_for_locked_collision = (
            pred_pts_world_bite_collision
            if pred_pts_world_bite_collision is not None
            else pred_pts_world
        )
        pred_centers_for_locked_collision = (
            pred_centers_world_bite_collision
            if pred_centers_world_bite_collision is not None
            else pred_centers_world
        )
        loss_dict["movable_vs_locked_collision_rate"] = _locked_pair_collision_rate(
            pred_points_world=pred_points_for_locked_collision,
            pred_centers_world=pred_centers_for_locked_collision,
            pair_mask=locked_pair,
        )
        loss_dict["locked_neighbor_collision_rate"] = _locked_pair_collision_rate(
            pred_points_world=pred_points_for_locked_collision,
            pred_centers_world=pred_centers_for_locked_collision,
            pair_mask=neighbor_pair,
        )
        has_locked_neighbor = (neighbor_pair | neighbor_pair.transpose(1, 2)).any(dim=-1)
        neighbor_center = center_err[movable & has_locked_neighbor]
        loss_dict["locked_neighbor_center_err_mm_mean"] = (
            neighbor_center.mean() if int(neighbor_center.numel()) > 0 else zero
        )
        loss_dict["locked_neighbor_center_err_mm_p90"] = (
            torch.quantile(neighbor_center, 0.90)
            if int(neighbor_center.numel()) > 0
            else zero
        )
        loss_dict["locked_neighbors_within_2_slots_c_p90"] = loss_dict[
            "locked_neighbor_center_err_mm_p90"
        ]
    return {k: float(v.detach().cpu()) for k, v in loss_dict.items()}


def _mean_metrics(
    sum_metrics: Mapping[str, float], count_metrics: Mapping[str, int]
) -> Dict[str, float]:
    """
    Convert accumulated metric sums into means.

    Args:
        sum_metrics: Mapping `metric_name -> accumulated sum`.
        count_metrics: Mapping `metric_name -> number of contributing cases`.

    Returns:
        Mapping `metric_name -> mean value`.
    """
    out: Dict[str, float] = {}
    for key, val in sum_metrics.items():
        denom = int(count_metrics.get(key, 0))
        if denom <= 0:
            continue
        out[key] = float(val / float(denom))
    return out


def main() -> None:
    """
    Inference + GT evaluation entrypoint.

    This script:
    1) loads real-data batches with revision targets,
    2) runs model forward for all batches (or one with `--single-batch`),
    3) computes and aggregates configured losses across processed cases,
    4) writes case-wise prediction/evaluation JSON files.

    Export contract:
    - predictions are written as final centers in selected `output_space`
    - targets are exported with the same final-center semantics
    - per-case losses are always computed in normalized model space
    """
    parser = argparse.ArgumentParser(
        description="PNPP inference with GT (loss evaluation)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path()),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Optional model checkpoint (.pt)"
    )
    parser.add_argument(
        "--single-batch",
        action="store_true",
        help="Process only first dataloader batch (debug/demo mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for case-wise evaluation export (default: auto timestamped folder).",
    )
    parser.add_argument(
        "--locked-teeth",
        type=str,
        default=None,
        help="Comma-separated tooth labels to mark locked for every evaluated case.",
    )
    parser.add_argument(
        "--locked-teeth-json",
        type=str,
        default=None,
        help="JSON list/dict/manifest with locked teeth per case.",
    )
    parser.add_argument(
        "--locked-eval-presnap",
        action="store_true",
        help=(
            "Before forward, apply GT delta to locked teeth and set their target "
            "to identity. Use this for synthetic locked benchmarks."
        ),
    )
    args = parser.parse_args()
    locked_teeth_spec = _load_locked_teeth_spec(args)

    module_dir = Path(__file__).resolve().parent.parent
    base_cfg = ModuleConfig.from_yaml(args.config)
    base_cfg = replace(base_cfg, dataset=replace(base_cfg.dataset, use_mirror_augmentation=False, mirror_probability=0.0))
    snapshot_meta: Optional[Dict[str, Any]] = None
    if bool(base_cfg.runtime.use_train_snapshot):
        snapshot_path = resolve_snapshot_path(base_cfg, module_dir=module_dir)
        if snapshot_path is None:
            raise ValueError(
                "runtime.use_train_snapshot=true requires either "
                "runtime.train_run_id or runtime.config_snapshot_path."
            )
        cfg, snapshot_meta = rebuild_cfg_from_snapshot(
            base_cfg, snapshot_path=snapshot_path
        )
        print(f"[cfg] using train snapshot: {snapshot_path}")
        ignored = (
            snapshot_meta.get("ignored_snapshot_keys", {}) if snapshot_meta else {}
        )
        ignored_flat = [f"{k}:{','.join(v)}" for k, v in ignored.items() if v]
        if ignored_flat:
            print(f"[cfg] ignored unknown snapshot keys -> {' | '.join(ignored_flat)}")
    else:
        cfg = base_cfg
        if base_cfg.runtime.config_snapshot_path or base_cfg.runtime.train_run_id:
            print(
                "[cfg] snapshot fields are set but runtime.use_train_snapshot=false -> ignored"
            )

    cfg, case_split_meta = apply_case_split_selection(cfg, module_dir=module_dir)
    if case_split_meta is not None:
        print(
            "[data] case_split enabled: "
            f"subset={case_split_meta['case_split_subset']} "
            f"selected={case_split_meta['selected_case_count']} "
            f"path={case_split_meta['case_split_path']}"
        )

    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    output_space = str(cfg.runtime.output_space).strip().lower()
    if output_space not in {"normalized", "world"}:
        raise ValueError(
            f"Unsupported runtime.output_space: {cfg.runtime.output_space}. Use normalized|world"
        )
    export_revision_json = bool(cfg.runtime.export_revision_json)
    export_target_revision_json = bool(cfg.runtime.export_target_revision_json)

    device = torch.device(cfg.training.device)
    model = PNPPToothTransformer(**cfg.model_kwargs()).to(device)
    checkpoint_path, checkpoint_meta = resolve_checkpoint_path(
        cfg=cfg,
        module_dir=module_dir,
        cli_checkpoint=args.checkpoint,
    )
    _load_checkpoint_if_any(
        model,
        str(checkpoint_path) if checkpoint_path is not None else None,
        device=device,
    )
    if checkpoint_path is None:
        print(
            "[ckpt] no checkpoint provided/resolved -> using randomly initialized weights"
        )
    model.eval()
    model_cross_jaw_stats = _collect_model_cross_jaw_stats(model)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else _default_output_dir(module_dir, "inference_with_gt")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    case_json_dir = output_dir / str(cfg.runtime.case_json_subdir)
    case_json_dir.mkdir(parents=True, exist_ok=True)
    pred_revision_json_base_dir = output_dir / str(cfg.runtime.revision_json_subdir)
    target_revision_json_base_dir = output_dir / str(
        cfg.runtime.target_revision_json_subdir
    )

    eval_loss_kwargs = cfg.loss_kwargs()
    if bool(eval_loss_kwargs.get("use_pointwise", False)):
        target_pw = cfg.training.pointwise_target_weight
        eval_loss_kwargs["w_pointwise"] = 0.0 if target_pw is None else float(target_pw)
    else:
        eval_loss_kwargs["w_pointwise"] = 0.0
    if bool(eval_loss_kwargs.get("use_bite_tight", False)):
        target_bite = cfg.training.bite_tight_target_weight
        if target_bite is None or float(target_bite) <= 0.0:
            raise ValueError(
                "loss.use_bite_tight=true requires training.bite_tight_target_weight > 0 "
                "after config/snapshot resolution."
            )
        eval_loss_kwargs["w_bite_tight"] = float(target_bite)
    else:
        eval_loss_kwargs["w_bite_tight"] = 0.0

    train_loader, _, info = build_training_dataloaders(
        module_cfg=cfg, base_dir=module_dir
    )
    print("[data] mode=real_with_gt")
    print(f"[data] root={info['data_root']}")
    print(f"[data] source={info.get('source', 'raw')}")
    if info.get("source", "raw") == "precomputed":
        print(f"[data] preprocess_hash={info.get('preprocess_hash')}")
    print(f"[data] revision={info['revision_filename']}")
    print(f"[data] total_cases={info['total_cases']}")
    print(
        "[data] directions "
        f"enabled={info.get('use_tooth_directions', False)} "
        f"file={info.get('tooth_directions_filename', '')}"
    )
    if info.get("use_tooth_directions", False):
        aliases = info.get("direction_aliases", {})
        print(
            "[data] direction aliases "
            f"tooth={aliases.get('tooth', [])} "
            f"occlusal={aliases.get('occlusal', [])} "
            f"buccal={aliases.get('buccal', [])}"
        )

    revision_filename_for_export = str(info.get("revision_filename", "")).strip()
    if not revision_filename_for_export:
        revision_filename_for_export = str(cfg.dataset.revision_filename or "").strip()
    if not revision_filename_for_export:
        revision_filename_for_export = "revision1.json"
    revision_stem = Path(revision_filename_for_export).stem
    pred_revision_json_dir = pred_revision_json_base_dir / revision_stem
    target_revision_json_dir = target_revision_json_base_dir / revision_stem
    if export_revision_json:
        pred_revision_json_dir.mkdir(parents=True, exist_ok=True)
    if export_target_revision_json:
        target_revision_json_dir.mkdir(parents=True, exist_ok=True)

    print(f"[infer] output_space={output_space}")
    print(f"[infer] output_dir={output_dir}")
    print(f"[infer] case_json_dir={case_json_dir}")
    if export_revision_json:
        print(f"[infer] export_revision_json=true -> {pred_revision_json_dir}")
    if export_target_revision_json:
        print(f"[infer] export_target_revision_json=true -> {target_revision_json_dir}")
    if args.single_batch:
        print("[infer] single_batch=true")

    sum_metrics: MutableMapping[str, float] = {}
    count_metrics: MutableMapping[str, int] = {}
    sum_forward_metrics: MutableMapping[str, float] = {}
    count_forward_metrics: MutableMapping[str, int] = {}
    exported_cases = 0
    processed_batches = 0
    batch_iter = (
        itertools.islice(train_loader, 1) if args.single_batch else train_loader
    )
    progress_total = (
        1
        if args.single_batch
        else (len(train_loader) if hasattr(train_loader, "__len__") else None)
    )
    with torch.no_grad():
        for batch_idx, batch in enumerate(
            tqdm(batch_iter, total=progress_total, desc="infer_with_gt", unit="batch")
        ):
            processed_batches += 1

            batch = _to_device(batch, device)
            bsz_pre = int(batch["sampled_centered_pcds"].shape[0])
            case_ids_for_mask = _as_case_list(
                value=batch.get("case_id", None),
                batch_size=bsz_pre,
                prefix="case",
                start_idx=exported_cases,
            )
            locked_mask = _build_locked_mask(
                batch,
                case_ids_for_mask,
                locked_teeth_spec,
                device=device,
            )
            if locked_mask is not None:
                if bool(args.locked_eval_presnap):
                    _snap_locked_teeth_in_batch(batch, locked_mask)
                else:
                    batch["locked_teeth_mask"] = locked_mask
            centers_world_in = (
                batch["centers"] * batch["normalization_scale_xyz"].view(-1, 1, 3)
                + batch["normalization_shift"].view(-1, 1, 3)
            )
            out = model(
                sampled_centered_pcds=batch["sampled_centered_pcds"],
                centers=batch["centers"],
                tooth_mask=batch["tooth_mask"],
                centers_world=centers_world_in,
                tooth_ids=batch["tooth_ids"],
                jaw_ids=batch["jaw_ids"],
                occlusal_dirs=batch.get("occlusal_dirs", None),
                buccal_dirs=batch.get("buccal_dirs", None),
                locked_teeth_mask=batch.get("locked_teeth_mask", None),
            )
            _force_locked_outputs(out, batch.get("locked_teeth_mask", None))

            pred_t_world = None
            target_t_world = None
            if (
                output_space == "world"
                or export_revision_json
                or export_target_revision_json
            ):
                pred_t_world = reconstruct_final_centers_world(
                    delta_centers=out["translations"],
                    input_centers=batch["centers"],
                    normalization_scale_xyz=batch["normalization_scale_xyz"],
                    normalization_shift=batch["normalization_shift"],
                )
                target_t_world = reconstruct_final_centers_world(
                    delta_centers=batch["target_t"],
                    input_centers=batch["centers"],
                    normalization_scale_xyz=batch["normalization_scale_xyz"],
                    normalization_shift=batch["normalization_shift"],
                )
            if output_space == "world":
                pred_t_out = pred_t_world
                target_t_out = target_t_world
            else:
                pred_t_out = batch["centers"] + out["translations"]
                target_t_out = batch["centers"] + batch["target_t"]

            bsz = int(out["rotations"].shape[0])
            if "cross_jaw_contribution" in out:
                cj = out["cross_jaw_contribution"]
                cj_val = (
                    float(cj.detach().cpu()) if torch.is_tensor(cj) else float(cj)
                )
                # Weight by batch size for case-level comparable averaging.
                sum_forward_metrics["cross_jaw_contribution"] = float(
                    sum_forward_metrics.get("cross_jaw_contribution", 0.0)
                    + cj_val * float(bsz)
                )
                count_forward_metrics["cross_jaw_contribution"] = int(
                    count_forward_metrics.get("cross_jaw_contribution", 0) + int(bsz)
                )
            if "cross_jaw_normal_valid_rate" in out:
                rate = out["cross_jaw_normal_valid_rate"]
                rate_val = (
                    float(rate.detach().cpu())
                    if torch.is_tensor(rate)
                    else float(rate)
                )
                sum_forward_metrics["cross_jaw_normal_valid_rate"] = float(
                    sum_forward_metrics.get("cross_jaw_normal_valid_rate", 0.0)
                    + rate_val * float(bsz)
                )
                count_forward_metrics["cross_jaw_normal_valid_rate"] = int(
                    count_forward_metrics.get("cross_jaw_normal_valid_rate", 0)
                    + int(bsz)
                )
            case_ids = case_ids_for_mask
            rev_names = _as_rev_list(
                value=batch.get("revision_name", None),
                batch_size=bsz,
                fallback=str(info["revision_filename"]),
            )

            for i in range(bsz):
                case_id = case_ids[i]
                raw_rot = out.get("raw_rotations", out["rotations"])
                raw_trans = out.get("raw_translations", out["translations"])
                pred_q_i = raw_rot[i : i + 1]
                pred_t_i = raw_trans[i : i + 1]
                case_losses = _case_loss(
                    batch=batch,
                    index=i,
                    pred_q=pred_q_i,
                    pred_t=pred_t_i,
                    final_q=out["rotations"][i : i + 1],
                    final_t=out["translations"][i : i + 1],
                    loss_kwargs=eval_loss_kwargs,
                )
                for key, val in case_losses.items():
                    sum_metrics[key] = float(sum_metrics.get(key, 0.0) + val)
                    count_metrics[key] = int(count_metrics.get(key, 0) + 1)

                payload: Dict[str, Any] = {
                    "case_id": case_id,
                    "revision_name": rev_names[i],
                    "output_space": output_space,
                    "rotations_wxyz_pred": out["rotations"][i].detach().cpu().tolist(),
                    "translations_pred": pred_t_out[i].detach().cpu().tolist(),
                    "rotations_wxyz_target": batch["target_q"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "translations_target": target_t_out[i].detach().cpu().tolist(),
                    "tooth_mask": batch["tooth_mask"][i].detach().cpu().tolist(),
                    "target_tooth_mask": batch["target_tooth_mask"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "tooth_ids": batch["tooth_ids"][i].detach().cpu().tolist(),
                    "normalization_scale_xyz": batch["normalization_scale_xyz"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "normalization_shift": batch["normalization_shift"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "losses": case_losses,
                }
                if "tooth_label_ids" in batch and torch.is_tensor(
                    batch["tooth_label_ids"]
                ):
                    payload["tooth_label_ids"] = (
                        batch["tooth_label_ids"][i].detach().cpu().tolist()
                    )
                if "jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]):
                    payload["jaw_ids"] = batch["jaw_ids"][i].detach().cpu().tolist()
                if "locked_teeth_mask" in batch and torch.is_tensor(
                    batch["locked_teeth_mask"]
                ):
                    payload["locked_teeth_mask"] = (
                        batch["locked_teeth_mask"][i].detach().cpu().tolist()
                    )

                out_path = case_json_dir / _sanitize_case_path(case_id)
                _save_json(out_path, payload)
                if export_revision_json or export_target_revision_json:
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
                        pred_revision_payload = build_revision_payload_from_quaternions(
                            rotations_wxyz=out["rotations"][i].detach().cpu(),
                            final_centers_world=pred_t_world[i].detach().cpu(),
                            input_centers=batch["centers"][i].detach().cpu(),
                            normalization_scale_xyz=batch["normalization_scale_xyz"][i]
                            .detach()
                            .cpu(),
                            normalization_shift=batch["normalization_shift"][i]
                            .detach()
                            .cpu(),
                            tooth_mask=export_mask_i,
                            tooth_label_ids=tooth_label_ids_i,
                        )
                        save_revision_payload(
                            pred_revision_json_dir / _sanitize_case_path(case_id),
                            pred_revision_payload,
                        )
                    if export_target_revision_json:
                        target_revision_payload = (
                            build_revision_payload_from_quaternions(
                                rotations_wxyz=batch["target_q"][i].detach().cpu(),
                                final_centers_world=target_t_world[i].detach().cpu(),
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
                        save_revision_payload(
                            target_revision_json_dir / _sanitize_case_path(case_id),
                            target_revision_payload,
                        )
                exported_cases += 1

    mean_losses = _mean_metrics(sum_metrics, count_metrics)
    mean_forward_metrics = _mean_metrics(sum_forward_metrics, count_forward_metrics)
    bite_cpred_cases = int(count_metrics.get("bite_c_pred_mean", 0))
    if bool(eval_loss_kwargs.get("use_bite_tight", False)):
        mean_losses["bite_c_pred_mean_coverage"] = float(
            bite_cpred_cases / max(int(exported_cases), 1)
        )
    print(
        f"[done] processed_batches={processed_batches} exported_cases={exported_cases}"
    )
    print(f"[done] mean_losses={mean_losses}")
    if len(mean_forward_metrics) > 0:
        print(f"[done] mean_model_forward_metrics={mean_forward_metrics}")
    if len(model_cross_jaw_stats) > 0:
        print(f"[done] model_cross_jaw_diagnostics={model_cross_jaw_stats}")

    summary = {
        "mode": "real_with_gt",
        "output_space": output_space,
        "export_revision_json": bool(export_revision_json),
        "revision_json_dir": (
            str(pred_revision_json_dir) if export_revision_json else None
        ),
        "export_target_revision_json": bool(export_target_revision_json),
        "target_revision_json_dir": (
            str(target_revision_json_dir) if export_target_revision_json else None
        ),
        "single_batch": bool(args.single_batch),
        "processed_batches": int(processed_batches),
        "exported_cases": int(exported_cases),
        "output_dir": str(output_dir),
        "case_json_dir": str(case_json_dir),
        "mean_losses": mean_losses,
        "mean_model_forward_metrics": mean_forward_metrics,
        "model_cross_jaw_diagnostics": model_cross_jaw_stats,
        "bite_c_pred_mean_cases": int(bite_cpred_cases),
        "bite_c_pred_mean_case_coverage": (
            float(bite_cpred_cases / max(int(exported_cases), 1))
            if bool(eval_loss_kwargs.get("use_bite_tight", False))
            else None
        ),
        "use_train_snapshot": bool(cfg.runtime.use_train_snapshot),
        "snapshot_meta": snapshot_meta,
        "checkpoint_meta": checkpoint_meta,
        "case_split_meta": case_split_meta,
    }
    _save_json(output_dir / "summary.json", summary)
    print(f"[done] summary={output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
