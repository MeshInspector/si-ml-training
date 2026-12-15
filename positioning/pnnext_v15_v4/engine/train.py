from __future__ import annotations

import time
import warnings
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import torch
from torch import nn
from torch.nn import functional as F
from pytorch3d.transforms import quaternion_apply

from .config import TrainingConfig
from .logger import RunLogger
from .resume import CheckpointJournal, load_resume, restore_training, restore_rng
from .initialization import load_warm_start
from ..data.preprocessing import reconstruct_final_centers_world
from ..modeling.losses import combined_qt_loss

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


def _split_loss_kwargs_for_math(loss_kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Keep only mathematical keys accepted by `combined_qt_loss(...)`.

    Args:
        loss_kwargs: Full loss dictionary that may include policy/control keys.

    Returns:
        Filtered dictionary with only mathematical loss parameters.
    """
    out: Dict[str, Any] = {}
    for key, value in loss_kwargs.items():
        if key in _LOSS_MATH_KEYS:
            out[key] = value
    return out


def _build_tooth_difficulty_weights(
    batch: Mapping[str, torch.Tensor],
    loss_kwargs: Mapping[str, Any],
    *,
    use_shift: bool | None = None,
    use_angle: bool | None = None,
    effective_mask_override: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """
    Build GT-driven per-tooth difficulty weights `(B, T)` for anti-collapse.

    Difficulty signals:
    - shift in mm from target center delta
    - rotation angle in degrees from target quaternion

    Smooth-ramp per signal:
    - score = clamp((value - threshold) / ramp, 0, 1)
    - final weight = 1 + gain_shift * score_shift + gain_angle * score_angle
    - clamped to `[weight_min, weight_max]`
    - optionally normalized to masked mean 1.0

    Args:
        batch: Mini-batch with `target_q`, `target_t`, normalization fields and masks.
        loss_kwargs: Full loss/policy configuration mapping.
        use_shift: Optional override for shift-based difficulty signal.
            If `None`, uses `loss_kwargs["difficulty_use_shift"]`.
        use_angle: Optional override for angle-based difficulty signal.
            If `None`, uses `loss_kwargs["difficulty_use_angle"]`.

    Returns:
        Tensor `(B, T)` if weighting is enabled, else `None`.
    """
    if not bool(loss_kwargs.get("use_difficulty_weighting", False)):
        return None

    if use_shift is None:
        use_shift = bool(loss_kwargs.get("difficulty_use_shift", True))
    if use_angle is None:
        use_angle = bool(loss_kwargs.get("difficulty_use_angle", True))
    if (not use_shift) and (not use_angle):
        return None

    effective_mask = (
        effective_mask_override.bool()
        if effective_mask_override is not None
        else _resolve_metric_mask(batch)
    )
    device = batch["target_q"].device
    dtype = batch["target_q"].dtype
    weights = torch.ones_like(effective_mask, dtype=dtype, device=device)

    if use_shift:
        shift_threshold_mm = float(
            loss_kwargs.get("difficulty_shift_threshold_mm", 0.5)
        )
        shift_ramp_mm = max(
            float(loss_kwargs.get("difficulty_shift_ramp_mm", 0.5)), 1e-8
        )
        shift_gain = float(loss_kwargs.get("difficulty_shift_gain", 1.0))

        scale_xyz = batch.get("normalization_scale_xyz", None)
        if scale_xyz is None:
            raise KeyError(
                "Difficulty weighting requires `normalization_scale_xyz` in batch."
            )
        scale = scale_xyz.view(-1, 1, 3).to(dtype=batch["target_t"].dtype)
        delta_world = batch["target_t"] * scale
        shift_mm = torch.linalg.vector_norm(delta_world, dim=-1)
        shift_score = torch.clamp(
            (shift_mm - shift_threshold_mm) / shift_ramp_mm, min=0.0, max=1.0
        )
        weights = weights + shift_gain * shift_score.to(dtype=dtype)

    if use_angle:
        angle_threshold_deg = float(
            loss_kwargs.get("difficulty_angle_threshold_deg", 5.0)
        )
        angle_ramp_deg = max(
            float(loss_kwargs.get("difficulty_angle_ramp_deg", 5.0)), 1e-8
        )
        angle_gain = float(loss_kwargs.get("difficulty_angle_gain", 1.0))

        target_q = torch.nn.functional.normalize(batch["target_q"], dim=-1, eps=1e-8)
        dot_id = target_q[..., 0].abs().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        angle_deg = 2.0 * torch.acos(dot_id) * (180.0 / torch.pi)
        angle_score = torch.clamp(
            (angle_deg - angle_threshold_deg) / angle_ramp_deg, min=0.0, max=1.0
        )
        weights = weights + angle_gain * angle_score.to(dtype=dtype)

    w_min = float(loss_kwargs.get("difficulty_weight_min", 1.0))
    w_max = float(loss_kwargs.get("difficulty_weight_max", 3.0))
    weights = torch.clamp(weights, min=w_min, max=w_max)

    if bool(loss_kwargs.get("difficulty_normalize_mean_one", True)):
        mask_f = effective_mask.to(dtype=weights.dtype)
        denom = torch.clamp(mask_f.sum(), min=1.0)
        mean_w = torch.clamp((weights * mask_f).sum() / denom, min=1e-8)
        weights = weights / mean_w

    # Keep neutral weights outside effective supervision mask.
    weights = torch.where(effective_mask, weights, torch.ones_like(weights))
    return weights


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """
    Move tensor fields of a batch mapping to a target device.

    This helper keeps non-tensor fields unchanged (for example `case_id`,
    `revision_name`, python numbers, lists), which allows dataloader metadata to
    pass through training/evaluation loops without extra filtering logic.

    Args:
        batch: Batch dictionary from dataloader/collate. Values may be tensors
            or arbitrary python objects.
        device: Target device where tensor values should be moved.

    Returns:
        New dictionary with the same keys as `batch`:
        - tensor values moved via `value.to(device)`
        - non-tensor values copied as-is (same object reference).
    """
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def _apply_aug_jitter(
    batch: Dict[str, Any],
    use_aug_jitter: bool,
    sigma: float,
    clip: float,
    p_apply: float,
) -> None:
    """
    Apply train-time Gaussian jitter to `sampled_centered_pcds` in-place.

    Jitter policy:
    - active only when `use_aug_jitter=True`;
    - affects only input points (`sampled_centered_pcds`);
    - noise per coordinate: `N(0, sigma)`, then clamp to `[-clip, clip]`;
    - per-sample Bernoulli gate with probability `p_apply`.
    - if `tooth_mask` is present, jitter is applied only to valid teeth.

    Args:
        batch: Device-mapped mutable batch dictionary.
        use_aug_jitter: Global switch from training config.
        sigma: Gaussian std in normalized coordinates.
        clip: Per-coordinate clamp in normalized coordinates.
        p_apply: Per-sample probability to enable jitter.
    """
    if not bool(use_aug_jitter):
        return
    if float(p_apply) <= 0.0:
        return

    x = batch.get("sampled_centered_pcds", None)
    if x is None or (not torch.is_tensor(x)):
        return
    if x.ndim != 4:
        return

    noise = torch.randn_like(x) * float(sigma)
    noise = torch.clamp(noise, min=-float(clip), max=float(clip))

    bsz = int(x.shape[0])
    if float(p_apply) >= 1.0:
        sample_gate = torch.ones((bsz, 1, 1, 1), dtype=x.dtype, device=x.device)
    else:
        sample_gate = (torch.rand((bsz, 1, 1, 1), device=x.device) < float(p_apply)).to(
            dtype=x.dtype
        )

    tooth_gate = torch.ones(
        (bsz, int(x.shape[1]), 1, 1), dtype=x.dtype, device=x.device
    )
    tooth_mask = batch.get("tooth_mask", None)
    if tooth_mask is not None and torch.is_tensor(tooth_mask):
        if (
            tooth_mask.ndim == 2
            and tooth_mask.shape[0] == bsz
            and tooth_mask.shape[1] == int(x.shape[1])
        ):
            tooth_gate = (
                tooth_mask.to(device=x.device, dtype=x.dtype)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )

    batch["sampled_centered_pcds"] = x + noise * sample_gate * tooth_gate


def _apply_center_jitter(
    batch: Dict[str, Any],
    use_center_jitter: bool,
    sigma_mm: float,
    clip_mm: float,
    p_apply: float,
    exclude_locked: bool = False,
) -> None:
    """
    Apply train-time Gaussian jitter to `centers` in mm-first semantics.

    Policy:
    - active only when `use_center_jitter=True`;
    - noise is sampled in world-space millimeters, then converted to normalized
      space via `eps_norm = eps_mm / normalization_scale_xyz`;
    - per-sample Bernoulli gate with probability `p_apply`;
    - applied only to valid teeth by `tooth_mask`; optionally excludes locked teeth.

    Delta-center supervision consistency:
    - centers are shifted: `centers <- centers + eps_norm`
    - target deltas are corrected: `target_t <- target_t - eps_norm`
    so `center_out = centers + target_t` stays unchanged for valid teeth.

    Args:
        batch: Device-mapped mutable batch dictionary.
        use_center_jitter: Global center-jitter switch.
        sigma_mm: Gaussian std in mm.
        clip_mm: Per-coordinate clamp in mm.
        p_apply: Per-sample probability to enable center jitter.
        exclude_locked: Preserve locked centers and their target deltas.
    """
    if not bool(use_center_jitter):
        return
    if float(p_apply) <= 0.0:
        return

    centers = batch.get("centers", None)
    target_t = batch.get("target_t", None)
    scale_xyz = batch.get("normalization_scale_xyz", None)
    if centers is None or target_t is None or scale_xyz is None:
        return
    if (
        (not torch.is_tensor(centers))
        or (not torch.is_tensor(target_t))
        or (not torch.is_tensor(scale_xyz))
    ):
        return
    if centers.ndim != 3 or target_t.ndim != 3 or centers.shape != target_t.shape:
        return

    bsz, num_teeth, _ = centers.shape
    noise_mm = torch.randn_like(centers) * float(sigma_mm)
    noise_mm = torch.clamp(noise_mm, min=-float(clip_mm), max=float(clip_mm))

    if float(p_apply) >= 1.0:
        sample_gate = torch.ones(
            (bsz, 1, 1), dtype=centers.dtype, device=centers.device
        )
    else:
        sample_gate = (
            torch.rand((bsz, 1, 1), device=centers.device) < float(p_apply)
        ).to(dtype=centers.dtype)

    tooth_gate = torch.ones(
        (bsz, num_teeth, 1), dtype=centers.dtype, device=centers.device
    )
    tooth_mask = batch.get("tooth_mask", None)
    if tooth_mask is not None and torch.is_tensor(tooth_mask):
        if (
            tooth_mask.ndim == 2
            and tooth_mask.shape[0] == bsz
            and tooth_mask.shape[1] == num_teeth
        ):
            tooth_gate = tooth_mask.to(
                device=centers.device, dtype=centers.dtype
            ).unsqueeze(-1)

    if bool(exclude_locked):
        locked_mask = batch.get("locked_teeth_mask", None)
        if locked_mask is not None:
            if not torch.is_tensor(locked_mask) or locked_mask.shape != (bsz, num_teeth):
                raise ValueError("center jitter requires locked_teeth_mask with shape (B, T)")
            movable_gate = (~locked_mask.to(device=centers.device, dtype=torch.bool)).unsqueeze(-1)
            tooth_gate = tooth_gate * movable_gate.to(dtype=centers.dtype)

    scale = scale_xyz.to(device=centers.device, dtype=centers.dtype)
    if scale.ndim == 1 and scale.shape[0] == 3:
        scale = scale.view(1, 1, 3).expand(bsz, num_teeth, 3)
    elif scale.ndim == 2 and scale.shape[0] == bsz and scale.shape[1] == 3:
        scale = scale.unsqueeze(1).expand(bsz, num_teeth, 3)
    elif scale.ndim == 3 and scale.shape[0] == bsz and scale.shape[-1] == 3:
        if scale.shape[1] == 1:
            scale = scale.expand(bsz, num_teeth, 3)
        elif scale.shape[1] != num_teeth:
            return
    else:
        return
    scale = torch.clamp(scale, min=1e-8)

    eps_norm = (noise_mm * sample_gate * tooth_gate) / scale
    batch["centers"] = centers + eps_norm
    batch["target_t"] = target_t - eps_norm


def _build_runtime_metrics(
    device: torch.device, epoch_wall_time_sec: float, epoch_cpu_time_sec: float
) -> Dict[str, float]:
    """
    Build runtime/system metrics dictionary for one epoch log row.

    Always reports wall-clock and process CPU time.
    On CUDA device, also attempts to collect memory counters (current + peak).
    CUDA metric collection is intentionally best-effort: failures are ignored.

    Args:
        device: Active runtime device used by training loop.
        epoch_wall_time_sec: Wall-clock epoch duration in seconds.
        epoch_cpu_time_sec: Process CPU time consumed by epoch in seconds.

    Returns:
        Dictionary of scalar floats. Possible keys:
        - always: `epoch_wall_time_sec`, `epoch_cpu_time_sec`
        - CUDA only (if available): `cuda_mem_allocated_mb`,
          `cuda_mem_reserved_mb`, `cuda_max_mem_allocated_mb`,
          `cuda_max_mem_reserved_mb`
    """
    metrics: Dict[str, float] = {
        "epoch_wall_time_sec": float(epoch_wall_time_sec),
        "epoch_cpu_time_sec": float(epoch_cpu_time_sec),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            metrics["cuda_mem_allocated_mb"] = float(
                torch.cuda.memory_allocated(device) / (1024**2)
            )
            metrics["cuda_mem_reserved_mb"] = float(
                torch.cuda.memory_reserved(device) / (1024**2)
            )
            metrics["cuda_max_mem_allocated_mb"] = float(
                torch.cuda.max_memory_allocated(device) / (1024**2)
            )
            metrics["cuda_max_mem_reserved_mb"] = float(
                torch.cuda.max_memory_reserved(device) / (1024**2)
            )
        except Exception:
            pass
    return metrics


def _collect_model_cross_jaw_stats(model: nn.Module) -> Dict[str, float]:
    """
    Collect static per-epoch cross-jaw diagnostics from model parameters.
    """
    getter = getattr(model, "get_cross_jaw_diagnostics", None)
    if getter is None or not callable(getter):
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
            except Exception:
                continue
    return out


def _transform_points(
    points: torch.Tensor, quat: torch.Tensor, trans: torch.Tensor
) -> torch.Tensor:
    """
    Apply per-tooth rigid transforms to batched point clouds.

    Mathematical form per point:
    `p_out = R(q) * p_in + t`
    where quaternion `q` is normalized inside this function.

    Args:
        points: Source point clouds with shape `(B, T, P, 3)`.
        quat: Per-tooth quaternions with shape `(B, T, 4)` in `(w, x, y, z)`.
            May be non-unit; function normalizes before applying.
        trans: Per-tooth output centers with shape `(B, T, 3)`.

    Returns:
        Transformed clouds with the same shape `(B, T, P, 3)`.
    """
    # Use PyTorch3D quaternion primitive instead of custom matrix conversion.
    # quaternion_apply expects quaternions in (w, x, y, z) and broadcasts over points.
    q = torch.nn.functional.normalize(quat, dim=-1, eps=1e-8)
    rotated = quaternion_apply(q.unsqueeze(-2), points)
    return rotated + trans.unsqueeze(-2)


def _build_point_cloud_targets(
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """
    Build point-cloud tensors for geometric loss terms (collision/pointwise/bite_tight).

    Strategy:
    - Source points are taken from `sampled_centered_pcds`.
    - Model translation head predicts center deltas.
    - Final centers are reconstructed as:
      `center_out = center_in + delta`.
    - `pred_points`/`target_points` are built via `R*x + center_out`.
    - If `target_points` exists in batch, use it.
      Otherwise synthesize target clouds by applying target `(q, t)` to source points.

    Args:
        batch: Batch mapping from dataloader/collate.
            Expected optional keys:
            - `sampled_centered_pcds` `(B, T, P, 3)` (required for this helper)
            - optional precomputed `target_points` `(B, T, P, 3)`
            - optional `centers` `(B, T, 3)` input centers in normalized space
            - optional `target_q` `(B, T, 4)` and `target_t` `(B, T, 3)` for
              synthesized target clouds.
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted center deltas `(B, T, 3)`.

    Returns:
        Tuple `(pred_points, target_points)` each with shape `(B, T, P, 3)`,
        or `(None, None)` when source point clouds are unavailable.

        Notes:
        - `pred_points` is always built when source points exist.
        - `target_points` may be `None` if neither direct `target_points` nor
          `(target_q,target_t)` are available.
    """
    source_points = batch.get("sampled_centered_pcds", None)
    centers = batch.get("centers", None)
    if source_points is None or centers is None:
        return None, None

    pred_center_out = centers + pred_t
    pred_points = _transform_points(source_points, pred_q, pred_center_out)
    target_points = batch.get("target_points", None)
    if target_points is None:
        target_q = batch.get("target_q", None)
        target_t = batch.get("target_t", None)
        if target_q is not None and target_t is not None:
            target_center_out = centers + target_t
            target_points = _transform_points(
                source_points, target_q, target_center_out
            )

    return pred_points, target_points


def _deterministic_point_subsample(
    points: torch.Tensor, max_points_per_tooth: int
) -> torch.Tensor:
    """
    Deterministically cap the point axis for train-time validation proxies.
    """
    max_points = int(max_points_per_tooth)
    if max_points <= 0:
        return points
    num_points = int(points.shape[-2])
    if num_points <= max_points:
        return points
    step = max(1, int((num_points + max_points - 1) // max_points))
    idx = torch.arange(0, num_points, step, device=points.device)[:max_points]
    return points.index_select(-2, idx)


def _resolve_cross_jaw_masks_case(
    *,
    tooth_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Resolve upper/lower masks for one case using jaw ids when possible.
    """
    mask = tooth_mask.bool()
    num_teeth = int(mask.numel())
    if num_teeth <= 0:
        empty = torch.zeros_like(mask, dtype=torch.bool)
        return empty, empty

    if jaw_ids is not None and torch.is_tensor(jaw_ids) and jaw_ids.numel() == num_teeth:
        jaw_ids_i64 = jaw_ids.to(dtype=torch.int64)
        labels = torch.unique(jaw_ids_i64[mask])
        if int(labels.numel()) >= 2:
            label_means: list[tuple[float, int]] = []
            for label in labels.tolist():
                label_mask = mask & (jaw_ids_i64 == int(label))
                if bool(label_mask.any()):
                    idx = torch.nonzero(label_mask, as_tuple=False).squeeze(-1).float()
                    label_means.append((float(idx.mean().item()), int(label)))
            if len(label_means) >= 2:
                label_means.sort(key=lambda x: x[0])
                upper_label = int(label_means[0][1])
                lower_label = int(label_means[-1][1])
                upper_mask = mask & (jaw_ids_i64 == upper_label)
                lower_mask = mask & (jaw_ids_i64 == lower_label)
                if bool(upper_mask.any()) and bool(lower_mask.any()):
                    return upper_mask, lower_mask

    split = min(16, num_teeth)
    idx = torch.arange(num_teeth, device=mask.device)
    return mask & (idx < split), mask & (idx >= split)


def _pair_clearance_proxy(points_a: torch.Tensor, points_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return `(pair_min_dist, symmetric_mean_nn_dist)` for one cross-jaw pair.
    """
    d = torch.cdist(points_a.unsqueeze(0), points_b.unsqueeze(0), p=2).squeeze(0)
    d_ab = d.min(dim=-1).values
    d_ba = d.min(dim=0).values
    return d.min(), 0.5 * (d_ab.mean() + d_ba.mean())


def _collect_cross_jaw_validation_values(
    *,
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
    train_cfg: TrainingConfig,
) -> Dict[str, Any]:
    """
    Collect case-level cross-jaw clearance proxies for task_score_2.
    """
    pred_points, _ = _build_point_cloud_targets(batch, pred_q, pred_t)
    scale_xyz = batch.get("normalization_scale_xyz", None)
    shift_xyz = batch.get("normalization_shift", None)
    tooth_mask = batch.get("tooth_mask", None)
    if pred_points is None or scale_xyz is None or shift_xyz is None or tooth_mask is None:
        return {
            "global_min_vals": [],
            "topk_mean_vals": [],
            "collision_flags": [],
        }

    pred_points_world = _denormalize_points_world(
        _deterministic_point_subsample(
            pred_points,
            max_points_per_tooth=int(train_cfg.task_score_2_cross_jaw_max_points_per_tooth),
        ),
        scale_xyz,
        shift_xyz,
    )
    bsz = int(pred_points_world.shape[0])
    pair_top_k = 3
    threshold = float(train_cfg.task_score_2_cross_jaw_collision_threshold_mm)
    global_min_vals: list[float] = []
    topk_mean_vals: list[float] = []
    collision_flags: list[float] = []
    jaw_ids_batch = batch.get("jaw_ids", None)

    for b in range(bsz):
        jaw_ids = (
            jaw_ids_batch[b]
            if jaw_ids_batch is not None and torch.is_tensor(jaw_ids_batch)
            else None
        )
        upper_mask, lower_mask = _resolve_cross_jaw_masks_case(
            tooth_mask=tooth_mask[b],
            jaw_ids=jaw_ids,
        )
        upper_idx = torch.nonzero(upper_mask, as_tuple=False).squeeze(-1)
        lower_idx = torch.nonzero(lower_mask, as_tuple=False).squeeze(-1)
        if int(upper_idx.numel()) == 0 or int(lower_idx.numel()) == 0:
            continue

        pair_mins: list[torch.Tensor] = []
        pair_means: list[torch.Tensor] = []
        for up in upper_idx.tolist():
            for lo in lower_idx.tolist():
                pair_min, pair_mean = _pair_clearance_proxy(
                    pred_points_world[b, int(up)],
                    pred_points_world[b, int(lo)],
                )
                pair_mins.append(pair_min)
                pair_means.append(pair_mean)
        if not pair_mins:
            continue

        pair_mins_t = torch.stack(pair_mins)
        pair_means_t = torch.stack(pair_means)
        global_min = float(pair_mins_t.min().detach().cpu())
        k = min(pair_top_k, int(pair_means_t.numel()))
        topk_mean = float(
            torch.topk(pair_means_t, k=k, largest=False).values.mean().detach().cpu()
        )
        global_min_vals.append(global_min)
        topk_mean_vals.append(topk_mean)
        collision_flags.append(1.0 if global_min <= threshold else 0.0)

    return {
        "global_min_vals": global_min_vals,
        "topk_mean_vals": topk_mean_vals,
        "collision_flags": collision_flags,
    }


def _denormalize_points_world(
    points_norm: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    normalization_shift: torch.Tensor,
) -> torch.Tensor:
    """
    Convert normalized-space point clouds `(B, T, P, 3)` to world-space mm.
    """
    scale = normalization_scale_xyz.view(-1, 1, 1, 3)
    shift = normalization_shift.view(-1, 1, 1, 3)
    return points_norm * scale + shift


def _input_centers_world_from_batch(
    batch: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """
    Reconstruct input tooth centers in world-space mm from normalized batch tensors.
    """
    centers = batch.get("centers", None)
    scale_xyz = batch.get("normalization_scale_xyz", None)
    shift_xyz = batch.get("normalization_shift", None)
    if centers is None or scale_xyz is None or shift_xyz is None:
        raise ValueError(
            "centers_world reconstruction requires centers, normalization_scale_xyz, "
            "and normalization_shift in batch."
        )
    return centers * scale_xyz.view(-1, 1, 3) + shift_xyz.view(-1, 1, 3)


def _safe_metric_mean(values: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    return values.mean() if int(values.numel()) > 0 else fallback


def _safe_metric_p90(values: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    if int(values.numel()) == 0:
        return fallback
    return torch.quantile(values, 0.90)


_LOCKED_ZONE_IDS: dict[str, tuple[int, ...]] = {
    "anterior": (6, 7, 8, 9, 10, 11, 22, 23, 24, 25, 26, 27),
    "premolar": (4, 5, 12, 13, 20, 21, 28, 29),
    "molar": (0, 1, 2, 3, 14, 15, 16, 17, 18, 19, 30, 31),
}


_LOCKED_METRIC_KEYS: tuple[str, ...] = (
    "locked_tooth_count",
    "raw_locked_identity_center_err_mm_mean",
    "raw_locked_identity_center_err_mm_p90",
    "raw_locked_identity_rot_err_deg_mean",
    "raw_locked_identity_rot_err_deg_p90",
    "final_locked_identity_center_err_mm_mean",
    "final_locked_identity_center_err_mm_p90",
    "final_locked_identity_rot_err_deg_mean",
    "final_locked_identity_rot_err_deg_p90",
    "movable_center_err_mm_mean",
    "movable_center_err_mm_p90",
    "movable_rot_err_deg_mean",
    "movable_rot_err_deg_p90",
    "movable_vs_locked_collision_rate",
    "locked_neighbor_center_err_mm_mean",
    "locked_neighbor_center_err_mm_p90",
    "locked_neighbor_collision_rate",
    "locked_neighbors_within_2_slots_c_p90",
    "movable_c_p90_when_locked_present_anterior",
    "movable_c_p90_when_locked_present_premolar",
    "movable_c_p90_when_locked_present_molar",
    "locked_embedding_norm",
    "loss_locked_identity",
    "locked_identity_center_err_mm_mean",
    "locked_identity_center_err_mm_p90",
    "locked_identity_rot_err_deg_mean",
    "locked_identity_rot_err_deg_p90",
    "movable_valid_tooth_count",
    "locked_valid_tooth_count",
    "effective_w_locked_identity",
    "effective_w_asymmetric_shift_progress",
    "effective_w_asymmetric_rot_progress",
    "loss_locked_neighbor_collision",
    "effective_w_locked_neighbor_collision",
    "locked_neighbor_collision_pair_count",
    "locked_neighbor_clearance_mm_mean",
    "locked_neighbor_clearance_mm_p10",
    "locked_neighbor_clearance_mm_min",
    "locked_neighbor_target_clearance_mm_mean",
    "locked_neighbor_target_clearance_mm_p10",
    "locked_neighbor_target_clearance_mm_min",
    "locked_neighbor_clearance_delta_mm_mean",
    "loss_intra_arch_neighbor_contact",
    "loss_intra_arch_contact_close",
    "loss_intra_arch_contact_open",
    "effective_w_intra_arch_neighbor_contact",
    "intra_arch_contact_pair_count",
    "intra_arch_contact_metric_pair_count",
    "intra_arch_contact_movable_movable_pair_count",
    "intra_arch_contact_locked_movable_pair_count",
    "intra_arch_contact_locked_locked_metric_pair_count",
    "intra_arch_contact_clearance_topk_mm_mean",
    "intra_arch_contact_clearance_topk_mm_p10",
    "intra_arch_contact_clearance_topk_mm_p05",
    "intra_arch_contact_clearance_topk_mm_p01",
    "intra_arch_contact_clearance_topk_mm_min",
    "intra_arch_contact_clearance_min_mm_mean",
    "intra_arch_contact_clearance_min_mm_p10",
    "intra_arch_contact_clearance_min_mm_p05",
    "intra_arch_contact_clearance_min_mm_p01",
    "intra_arch_contact_clearance_min_mm_min",
    "intra_arch_contact_target_clearance_topk_mm_mean",
    "intra_arch_contact_target_clearance_topk_mm_p10",
    "intra_arch_contact_target_clearance_topk_mm_p05",
    "intra_arch_contact_target_clearance_topk_mm_p01",
    "intra_arch_contact_target_clearance_topk_mm_min",
    "intra_arch_contact_target_clearance_min_mm_mean",
    "intra_arch_contact_target_clearance_min_mm_p10",
    "intra_arch_contact_target_clearance_min_mm_p05",
    "intra_arch_contact_target_clearance_min_mm_p01",
    "intra_arch_contact_target_clearance_min_mm_min",
    "intra_arch_contact_delta_topk_mm_mean",
    "intra_arch_contact_too_close_rate",
    "intra_arch_contact_too_open_rate",
    "intra_arch_contact_too_close_pair_rate",
    "intra_arch_contact_too_open_pair_rate",
    "intra_arch_all_neighbor_pair_count",
    "intra_arch_all_neighbor_clearance_topk_mm_mean",
    "intra_arch_all_neighbor_clearance_topk_mm_p10",
    "intra_arch_all_neighbor_clearance_topk_mm_p05",
    "intra_arch_all_neighbor_clearance_topk_mm_p01",
    "intra_arch_all_neighbor_clearance_topk_mm_min",
    "intra_arch_all_neighbor_clearance_min_mm_mean",
    "intra_arch_all_neighbor_clearance_min_mm_p10",
    "intra_arch_all_neighbor_clearance_min_mm_p05",
    "intra_arch_all_neighbor_clearance_min_mm_p01",
    "intra_arch_all_neighbor_clearance_min_mm_min",
    "intra_arch_all_neighbor_target_clearance_topk_mm_mean",
    "intra_arch_all_neighbor_target_clearance_topk_mm_p10",
    "intra_arch_all_neighbor_target_clearance_topk_mm_min",
    "intra_arch_all_neighbor_delta_topk_mm_mean",
    "intra_arch_all_neighbor_too_close_rate",
    "intra_arch_all_neighbor_too_open_rate",
    "intra_arch_all_neighbor_too_close_pair_rate",
    "intra_arch_all_neighbor_too_open_pair_rate",
    "intra_arch_contact_movable_movable_clearance_topk_mm_mean",
    "intra_arch_contact_movable_movable_clearance_topk_mm_p10",
    "intra_arch_contact_movable_movable_clearance_topk_mm_min",
    "intra_arch_contact_movable_movable_clearance_min_mm_mean",
    "intra_arch_contact_movable_movable_clearance_min_mm_p10",
    "intra_arch_contact_movable_movable_clearance_min_mm_min",
    "intra_arch_contact_locked_movable_clearance_topk_mm_mean",
    "intra_arch_contact_locked_movable_clearance_topk_mm_p10",
    "intra_arch_contact_locked_movable_clearance_topk_mm_min",
    "intra_arch_contact_locked_movable_clearance_min_mm_mean",
    "intra_arch_contact_locked_movable_clearance_min_mm_p10",
    "intra_arch_contact_locked_movable_clearance_min_mm_min",
    "intra_arch_contact_locked_locked_clearance_topk_mm_mean",
    "intra_arch_contact_locked_locked_clearance_topk_mm_p10",
    "intra_arch_contact_locked_locked_clearance_topk_mm_min",
    "intra_arch_contact_locked_locked_clearance_min_mm_mean",
    "intra_arch_contact_locked_locked_clearance_min_mm_p10",
    "intra_arch_contact_locked_locked_clearance_min_mm_min",
)


def _locked_zone_mask(
    *,
    batch: Mapping[str, torch.Tensor],
    zone: str,
    fallback_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    labels = batch.get("tooth_label_ids", None)
    ids = _LOCKED_ZONE_IDS[zone]
    if torch.is_tensor(labels) and labels.shape == fallback_shape:
        ids_t = torch.as_tensor(ids, dtype=labels.dtype, device=labels.device)
        return torch.isin(labels, ids_t).to(device=device)
    # Fallback to slot ids. This keeps diagnostics available for older datasets
    # that do not expose anatomical labels.
    slots = torch.arange(fallback_shape[-1], device=device).view(1, -1)
    slots = slots.expand(fallback_shape[0], -1)
    ids_t = torch.as_tensor(ids, dtype=slots.dtype, device=device)
    return torch.isin(slots, ids_t)


def _locked_pair_collision_rate(
    *,
    pred_points_world: torch.Tensor | None,
    pred_centers_world: torch.Tensor,
    pair_mask: torch.Tensor,
    threshold_mm: float = 0.10,
    center_fallback_threshold_mm: float = 3.0,
    max_points_per_tooth: int = 64,
) -> torch.Tensor:
    flags: list[torch.Tensor] = []
    bsz, num_teeth = pair_mask.shape[:2]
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
                # Fallback is intentionally coarse; normal v12 runs have
                # bite_tight enabled, so point clouds are usually available.
                center_dist = torch.linalg.vector_norm(
                    pred_centers_world[b_idx, i] - pred_centers_world[b_idx, j]
                )
                flags.append((center_dist < center_threshold).to(dtype=torch.float32))
    if not flags:
        return pred_centers_world.new_tensor(0.0)
    return torch.stack(flags).mean()


def _add_locked_teeth_metrics(
    *,
    losses: Dict[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    final_q: torch.Tensor,
    target_q: torch.Tensor,
    pred_centers_world: torch.Tensor,
    final_centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    pred_points_world: torch.Tensor | None = None,
) -> None:
    """Add scalar locked-teeth diagnostics to the loss/metric dict."""
    locked = batch["locked_teeth_mask"].bool() & batch["tooth_mask"].bool()
    effective = locked
    target_mask = batch.get("target_tooth_mask", None)
    if target_mask is not None and torch.is_tensor(target_mask):
        effective = effective & target_mask.bool()
    movable = (~locked) & batch["tooth_mask"].bool()
    if target_mask is not None and torch.is_tensor(target_mask):
        movable = movable & target_mask.bool()

    zero = pred_q.new_tensor(0.0)
    pred_q_n = F.normalize(pred_q, dim=-1, eps=1.0e-8)
    final_q_n = F.normalize(final_q, dim=-1, eps=1.0e-8)
    target_q_n = F.normalize(target_q, dim=-1, eps=1.0e-8)
    raw_rot_err = 2.0 * torch.acos(
        torch.sum(pred_q_n * target_q_n, dim=-1).abs().clamp(max=1.0)
    ) * (180.0 / torch.pi)
    final_rot_err = 2.0 * torch.acos(
        torch.sum(final_q_n * target_q_n, dim=-1).abs().clamp(max=1.0)
    ) * (180.0 / torch.pi)
    center_err = torch.linalg.vector_norm(pred_centers_world - target_centers_world, dim=-1)
    final_center_err = torch.linalg.vector_norm(
        final_centers_world - target_centers_world, dim=-1
    )

    locked_center = center_err[effective]
    locked_rot = raw_rot_err[effective]
    final_locked_center = final_center_err[effective]
    final_locked_rot = final_rot_err[effective]
    movable_center = center_err[movable]
    movable_rot = raw_rot_err[movable]
    bsz, num_teeth = locked.shape
    losses["locked_tooth_count"] = effective.to(dtype=torch.float32).sum()
    losses["raw_locked_identity_center_err_mm_mean"] = _safe_metric_mean(locked_center, zero)
    losses["raw_locked_identity_center_err_mm_p90"] = _safe_metric_p90(locked_center, zero)
    losses["raw_locked_identity_rot_err_deg_mean"] = _safe_metric_mean(locked_rot, zero)
    losses["raw_locked_identity_rot_err_deg_p90"] = _safe_metric_p90(locked_rot, zero)
    losses["final_locked_identity_center_err_mm_mean"] = _safe_metric_mean(
        final_locked_center, zero
    )
    losses["final_locked_identity_center_err_mm_p90"] = _safe_metric_p90(
        final_locked_center, zero
    )
    losses["final_locked_identity_rot_err_deg_mean"] = _safe_metric_mean(
        final_locked_rot, zero
    )
    losses["final_locked_identity_rot_err_deg_p90"] = _safe_metric_p90(
        final_locked_rot, zero
    )
    losses["movable_center_err_mm_mean"] = _safe_metric_mean(movable_center, zero)
    losses["movable_center_err_mm_p90"] = _safe_metric_p90(movable_center, zero)
    losses["movable_rot_err_deg_mean"] = _safe_metric_mean(movable_rot, zero)
    losses["movable_rot_err_deg_p90"] = _safe_metric_p90(movable_rot, zero)

    idx = torch.arange(num_teeth, device=locked.device).view(1, num_teeth)
    slot_dist = (idx.unsqueeze(-1) - idx.unsqueeze(-2)).abs()
    tooth_valid_pair = batch["tooth_mask"].bool().unsqueeze(-1) & batch[
        "tooth_mask"
    ].bool().unsqueeze(-2)
    if target_mask is not None and torch.is_tensor(target_mask):
        tooth_valid_pair = tooth_valid_pair & target_mask.bool().unsqueeze(-1)
        tooth_valid_pair = tooth_valid_pair & target_mask.bool().unsqueeze(-2)
    locked_pair = (
        locked.unsqueeze(-1)
        & movable.unsqueeze(-2)
        & tooth_valid_pair
        & (slot_dist > 0)
    )
    neighbor_pair = locked_pair & (slot_dist <= 2)
    losses["movable_vs_locked_collision_rate"] = _locked_pair_collision_rate(
        pred_points_world=pred_points_world,
        pred_centers_world=pred_centers_world,
        pair_mask=locked_pair,
    )
    losses["locked_neighbor_collision_rate"] = _locked_pair_collision_rate(
        pred_points_world=pred_points_world,
        pred_centers_world=pred_centers_world,
        pair_mask=neighbor_pair,
    )

    has_locked_neighbor = (neighbor_pair | neighbor_pair.transpose(1, 2)).any(dim=-1)
    neighbor_center = center_err[movable & has_locked_neighbor]
    losses["locked_neighbor_center_err_mm_mean"] = _safe_metric_mean(
        neighbor_center, zero
    )
    losses["locked_neighbor_center_err_mm_p90"] = _safe_metric_p90(
        neighbor_center, zero
    )
    losses["locked_neighbors_within_2_slots_c_p90"] = losses[
        "locked_neighbor_center_err_mm_p90"
    ]

    for zone in ("anterior", "premolar", "molar"):
        zone_mask = _locked_zone_mask(
            batch=batch,
            zone=zone,
            fallback_shape=locked.shape,
            device=locked.device,
        )
        case_has_zone_lock = (locked & zone_mask).any(dim=1)
        zone_movable = movable & case_has_zone_lock.view(bsz, 1)
        losses[f"movable_c_p90_when_locked_present_{zone}"] = _safe_metric_p90(
            center_err[zone_movable], zero
        )


def _multiply_locked_term_weights(
    weights: torch.Tensor | None,
    *,
    locked_mask: torch.Tensor | None,
    multiplier: float,
) -> torch.Tensor | None:
    if locked_mask is None or float(multiplier) == 1.0:
        return weights
    factor = torch.where(
        locked_mask.bool(),
        torch.as_tensor(float(multiplier), dtype=torch.float32, device=locked_mask.device),
        torch.ones((), dtype=torch.float32, device=locked_mask.device),
    )
    if weights is None:
        return factor
    return torch.broadcast_to(weights, factor.shape) * factor


def compute_loss_dict(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    loss_kwargs: Mapping[str, Any],
) -> Dict[str, torch.Tensor]:
    """
    Run model forward and compute all configured loss components for one batch.

    Required batch keys:
    - `sampled_centered_pcds`: `(B, T, P, 3)`
    - `centers`: `(B, T, 3)`
    - `tooth_mask`: `(B, T)` input-side presence mask for model forward
    - `target_q`: `(B, T, 4)`
    - `target_t`: `(B, T, 3)` center delta targets in normalized space

    Optional batch keys:
    - `tooth_ids`: `(B, T)`
    - `jaw_ids`: `(B, T)`
    - `target_tooth_mask`: `(B, T)` target-side supervision mask.
      If provided, teeth missing in revision targets are excluded from loss,
      while still allowed to remain in model input context.
    - `target_points`: `(B, T, P, 3)` for pointwise supervision

    Args:
        model: Pose-regression model that returns dictionary with:
            - `rotations` `(B, T, 4)`
            - `translations` `(B, T, 3)`
        batch: Mini-batch tensor mapping from dataloader.
        loss_kwargs: Keyword args forwarded to `combined_qt_loss`, including
            scalar weights and mode flags.

    Returns:
        Dictionary containing:
        - all keys from `combined_qt_loss`
        - `pred_q`
        - `pred_t`

        Typical scalar keys from loss function:
        `loss_total`, `loss_rot`, `loss_trans`.
        Optional keys appear only when enabled and computable:
        `loss_collision`, `loss_bite_tight`, `loss_pointwise`.
    """
    decoder = getattr(model, "tooth_decoder", None)
    use_cross_jaw_attention = bool(
        getattr(decoder, "use_cross_jaw_attention", False)
    )
    use_cross_jaw_distance_bias = bool(
        getattr(decoder, "cross_jaw_use_distance_bias", False)
    )
    tooth_graph_mode = str(
        getattr(decoder, "tooth_graph_integration_mode", "none")
    ).strip().lower()
    model_centers_world = None
    if (use_cross_jaw_attention and use_cross_jaw_distance_bias) or (
        tooth_graph_mode != "none"
    ):
        model_centers_world = _input_centers_world_from_batch(batch)

    out = model(
        sampled_centered_pcds=batch["sampled_centered_pcds"],
        centers=batch["centers"],
        tooth_mask=batch["tooth_mask"],
        centers_world=model_centers_world,
        tooth_ids=batch.get("tooth_ids", None),
        jaw_ids=batch.get("jaw_ids", None),
        occlusal_dirs=batch.get("occlusal_dirs", None),
        buccal_dirs=batch.get("buccal_dirs", None),
        locked_teeth_mask=batch.get("locked_teeth_mask", None),
    )

    pred_q = out.get("raw_rotations", out["rotations"])
    pred_t = out.get("raw_translations", out["translations"])
    final_q = out["rotations"]
    final_t = out["translations"]
    target_q = batch["target_q"]
    target_t = batch["target_t"]
    target_tooth_mask = batch.get("target_tooth_mask", None)

    use_bite_tight = bool(loss_kwargs.get("use_bite_tight", False))
    w_bite_tight = float(loss_kwargs.get("w_bite_tight", 0.0))
    bite_active = use_bite_tight and (w_bite_tight > 0.0)
    occlusal_active = bool(loss_kwargs.get("use_occlusal_projection_overlap", False)) or bool(
        loss_kwargs.get("use_occlusal_distance_uniformity", False)
    )
    paper_l_uni_active = bool(loss_kwargs.get("use_paper_l_uni", False))
    bite_horizontal_active = bool(loss_kwargs.get("use_bite_horizontal_vector", False))
    asymmetric_shift_active = bool(
        loss_kwargs.get("use_asymmetric_shift_progress", False)
    )
    locked_neighbor_collision_active = bool(
        loss_kwargs.get("use_locked_neighbor_collision", False)
    )
    intra_arch_contact_active = bool(
        loss_kwargs.get("use_intra_arch_neighbor_contact", False)
    )
    locked_supervision_mode = str(
        loss_kwargs.get("locked_supervision_mode", "regular")
    ).strip().lower()
    locked_identity_active = bool(loss_kwargs.get("use_locked_identity_loss", False)) or (
        locked_supervision_mode == "replace_identity"
    )
    locked_metrics_active = (
        "locked_teeth_mask" in batch and torch.is_tensor(batch["locked_teeth_mask"])
    )

    pred_points = None
    target_points = None
    pred_points_bite_collision = None
    if (loss_kwargs.get("w_collision", 0.0) > 0.0) or (
        loss_kwargs.get("w_pointwise", 0.0) > 0.0
    ) or bite_active or occlusal_active or paper_l_uni_active or locked_metrics_active or locked_neighbor_collision_active or intra_arch_contact_active:
        pred_points, target_points = _build_point_cloud_targets(batch, pred_q, pred_t)

    pred_points_world = None
    pred_points_world_bite_collision = None
    target_points_world = None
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
        or locked_identity_active
        or locked_metrics_active
        or locked_neighbor_collision_active
        or intra_arch_contact_active
        or bool(loss_kwargs.get("use_hard_locked_geometry_for_bite_collision", False))
    ):
        scale_xyz = batch.get("normalization_scale_xyz", None)
        shift_xyz = batch.get("normalization_shift", None)
        if scale_xyz is None or shift_xyz is None:
            raise ValueError(
                "world-space geometry losses require normalization_scale_xyz and normalization_shift in batch."
            )
        pred_centers_world = reconstruct_final_centers_world(
            delta_centers=pred_t,
            input_centers=batch["centers"],
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
        target_centers_world = reconstruct_final_centers_world(
            delta_centers=target_t,
            input_centers=batch["centers"],
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
        final_centers_world = reconstruct_final_centers_world(
            delta_centers=final_t,
            input_centers=batch["centers"],
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
        input_centers_world = _input_centers_world_from_batch(batch)
        if pred_points is not None:
            pred_points_world = _denormalize_points_world(pred_points, scale_xyz, shift_xyz)
        if target_points is not None:
            target_points_world = _denormalize_points_world(
                target_points, scale_xyz, shift_xyz
            )
        locked_mask = batch.get("locked_teeth_mask", None)
        if (
            (
                bool(loss_kwargs.get("use_hard_locked_geometry_for_bite_collision", False))
                or locked_neighbor_collision_active
                or intra_arch_contact_active
            )
            and locked_mask is not None
            and torch.is_tensor(locked_mask)
            and bool(locked_mask.any().item())
            and (
                bite_active
                or float(loss_kwargs.get("w_collision", 0.0)) > 0.0
                or locked_neighbor_collision_active
                or intra_arch_contact_active
            )
        ):
            identity_q = torch.zeros_like(pred_q)
            identity_q[..., 0] = 1.0
            geom_q = torch.where(locked_mask.unsqueeze(-1).bool(), identity_q, pred_q)
            geom_t = torch.where(
                locked_mask.unsqueeze(-1).bool(), torch.zeros_like(pred_t), pred_t
            )
            pred_points_bite_collision, _ = _build_point_cloud_targets(
                batch, geom_q, geom_t
            )
            pred_centers_world_bite_collision = reconstruct_final_centers_world(
                delta_centers=geom_t,
                input_centers=batch["centers"],
                normalization_scale_xyz=scale_xyz,
                normalization_shift=shift_xyz,
            )
            pred_points_world_bite_collision = _denormalize_points_world(
                pred_points_bite_collision, scale_xyz, shift_xyz
            )

    apply_to_rot = bool(loss_kwargs.get("difficulty_apply_to_rot", True))
    apply_to_trans = bool(loss_kwargs.get("difficulty_apply_to_trans", True))
    difficulty_weighting_mode = str(
        loss_kwargs.get("difficulty_weighting_mode", "shared")
    ).strip().lower()
    locked_mask_for_weight = batch.get("locked_teeth_mask", None)
    difficulty_mask_override = None
    if (
        locked_supervision_mode == "replace_identity"
        and locked_mask_for_weight is not None
        and torch.is_tensor(locked_mask_for_weight)
    ):
        base_mask = _resolve_metric_mask(batch).to(device=locked_mask_for_weight.device)
        difficulty_mask_override = base_mask & (~locked_mask_for_weight.bool())

    if difficulty_weighting_mode == "shared":
        difficulty_weights = _build_tooth_difficulty_weights(
            batch=batch,
            loss_kwargs=loss_kwargs,
            effective_mask_override=difficulty_mask_override,
        )
        rot_term_weights = (
            difficulty_weights
            if (difficulty_weights is not None and apply_to_rot)
            else None
        )
        trans_term_weights = (
            difficulty_weights
            if (difficulty_weights is not None and apply_to_trans)
            else None
        )
    elif difficulty_weighting_mode == "split_terms":
        rot_term_weights = (
            _build_tooth_difficulty_weights(
                batch=batch,
                loss_kwargs=loss_kwargs,
                use_shift=False,
                use_angle=bool(loss_kwargs.get("difficulty_use_angle", True)),
                effective_mask_override=difficulty_mask_override,
            )
            if apply_to_rot
            else None
        )
        trans_term_weights = (
            _build_tooth_difficulty_weights(
                batch=batch,
                loss_kwargs=loss_kwargs,
                use_shift=bool(loss_kwargs.get("difficulty_use_shift", True)),
                use_angle=False,
                effective_mask_override=difficulty_mask_override,
            )
            if apply_to_trans
            else None
        )
    else:
        raise ValueError(
            "loss.difficulty_weighting_mode must be one of shared|split_terms, "
            f"got {difficulty_weighting_mode!r}"
        )

    if (
        locked_supervision_mode == "regular"
        and locked_mask_for_weight is not None
        and torch.is_tensor(locked_mask_for_weight)
    ):
        locked_multiplier = float(loss_kwargs.get("locked_tooth_loss_multiplier", 1.0))
        rot_term_weights = _multiply_locked_term_weights(
            rot_term_weights,
            locked_mask=locked_mask_for_weight,
            multiplier=locked_multiplier,
        )
        trans_term_weights = _multiply_locked_term_weights(
            trans_term_weights,
            locked_mask=locked_mask_for_weight,
            multiplier=locked_multiplier,
        )

    loss_call_kwargs = _split_loss_kwargs_for_math(loss_kwargs)
    losses = combined_qt_loss(
        pred_q=pred_q,
        pred_t=pred_t,
        target_q=target_q,
        target_t=target_t,
        tooth_mask=batch["tooth_mask"],
        target_tooth_mask=target_tooth_mask,
        pred_points=pred_points,
        target_points=target_points,
        pred_points_bite_collision=pred_points_bite_collision,
        pred_points_world=pred_points_world,
        target_points_world=target_points_world,
        pred_points_world_bite_collision=pred_points_world_bite_collision,
        pred_centers_world=pred_centers_world,
        target_centers_world=target_centers_world,
        pred_centers_world_bite_collision=pred_centers_world_bite_collision,
        input_centers_world=input_centers_world,
        jaw_ids=batch.get("jaw_ids", None),
        occlusal_dirs=batch.get("occlusal_dirs", None),
        locked_teeth_mask=batch.get("locked_teeth_mask", None),
        anterior_peak_indices=batch.get("anterior_peak_indices", None),
        anterior_peak_mask=batch.get("anterior_peak_mask", None),
        tooth_label_ids=batch.get("tooth_label_ids", None),
        tooth_weights_rot=rot_term_weights,
        tooth_weights_trans=trans_term_weights,
        **loss_call_kwargs,
    )
    losses["pred_q"] = pred_q
    losses["pred_t"] = pred_t
    if "cross_jaw_contribution" in out:
        losses["cross_jaw_contribution"] = out["cross_jaw_contribution"]
    for key in (
        "jaw_upper_hidden_norm",
        "jaw_lower_hidden_norm",
        "jaw_token_hidden_norm_mean",
        "jaw_token_hidden_norm_ratio_to_tooth",
    ):
        if key in out:
            losses[key] = out[key]
    if "cross_jaw_normal_valid_rate" in out:
        losses["cross_jaw_normal_valid_rate"] = out["cross_jaw_normal_valid_rate"]
    if "locked_embedding_norm" in out:
        losses["locked_embedding_norm"] = out["locked_embedding_norm"]
    locked_mask = batch.get("locked_teeth_mask", None)
    if (
        locked_mask is not None
        and torch.is_tensor(locked_mask)
        and pred_centers_world is not None
        and final_centers_world is not None
        and target_centers_world is not None
    ):
        _add_locked_teeth_metrics(
            losses=losses,
            batch=batch,
            pred_q=pred_q,
            final_q=final_q,
            target_q=target_q,
            pred_centers_world=pred_centers_world,
            final_centers_world=final_centers_world,
            target_centers_world=target_centers_world,
            pred_points_world=(
                pred_points_world_bite_collision
                if pred_points_world_bite_collision is not None
                else pred_points_world
            ),
        )
    return losses


def _aggregate_metrics(step_metrics: list[Mapping[str, float]]) -> Dict[str, float]:
    """
    Average scalar step metrics across an epoch.

    Args:
        step_metrics: List of per-step scalar dictionaries.
            Assumes comparable metric names across steps.

    Returns:
        Dictionary of per-key means.
        Empty dict if `step_metrics` is empty.

    Notes:
        Keys are taken from the first element. Missing keys in later steps are
        skipped for that key's mean.
    """
    if not step_metrics:
        return {}

    keys: list[str] = []
    seen: set[str] = set()
    for row in step_metrics:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)

    out: Dict[str, float] = {}
    for key in keys:
        vals = [m[key] for m in step_metrics if key in m]
        out[key] = float(sum(vals) / max(len(vals), 1))

    # `bite_c_pred_mean` is conditional (exists only on positive-violation steps).
    # Log explicit coverage so epoch-to-epoch comparisons stay interpretable.
    if any("loss_bite_tight" in m for m in step_metrics):
        bite_count = sum(1 for m in step_metrics if "bite_c_pred_mean" in m)
        out["bite_c_pred_mean_coverage"] = float(
            bite_count / max(len(step_metrics), 1)
        )
    return out


def _resolve_metric_mask(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """
    Build the effective supervision mask used for derived epoch metrics.

    The metric mask mirrors training loss semantics:
    - `tooth_mask` says which teeth are present on the model input side
    - `target_tooth_mask` optionally says which teeth have valid GT supervision

    Args:
        batch: Mini-batch tensor mapping. Must contain `tooth_mask` and may
            contain `target_tooth_mask`.

    Returns:
        Boolean tensor `(B, T)` selecting teeth that should contribute to
        rotation/translation evaluation metrics.
    """
    mask = batch["tooth_mask"].bool()
    target_mask = batch.get("target_tooth_mask", None)
    if target_mask is not None:
        mask = mask & target_mask.bool()
    return mask


def _masked_mean_metric(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Average per-tooth metric values over a boolean supervision mask.

    Args:
        values: Per-tooth metric tensor `(B, T)`.
        mask: Boolean mask `(B, T)` of valid teeth.

    Returns:
        Scalar tensor. If there are no valid teeth, returns `0.0`.
    """
    mask_f = mask.to(dtype=values.dtype)
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return (values * mask_f).sum() / denom


def _metric_quantile(values: torch.Tensor, q: float) -> float:
    """Return a CPU float quantile for a non-empty 1D tensor."""
    return float(torch.quantile(values.detach().float(), q).cpu())


def _add_ratio_distribution_metrics(
    metrics: Dict[str, float],
    *,
    prefix: str,
    suffix: str,
    values: torch.Tensor,
) -> None:
    """Add mean/p10/p50/p90 distribution metrics for flattened tooth ratios."""
    if int(values.numel()) == 0:
        return
    vals = values.detach().float()
    metrics[f"{prefix}_mean_{suffix}"] = float(vals.mean().cpu())
    metrics[f"{prefix}_p10_{suffix}"] = _metric_quantile(vals, 0.10)
    metrics[f"{prefix}_p50_{suffix}"] = _metric_quantile(vals, 0.50)
    metrics[f"{prefix}_p90_{suffix}"] = _metric_quantile(vals, 0.90)


def _resolve_tooth_group_masks(
    *,
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None,
) -> Dict[str, torch.Tensor]:
    """Resolve anterior/premolar/molar masks from labels, falling back to slots."""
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

    def _isin(ids: tuple[int, ...]) -> torch.Tensor:
        ref = torch.as_tensor(ids, dtype=labels.dtype, device=device)
        return torch.isin(labels, ref)

    # Project slot/tooth-id convention: upper social-six 6..11, lower 22..27.
    anterior = _isin((6, 7, 8, 9, 10, 11, 22, 23, 24, 25, 26, 27))
    premolar = _isin((4, 5, 12, 13, 20, 21, 28, 29))
    molar = _isin((1, 2, 3, 14, 15, 16, 17, 18, 19, 30, 31, 32))
    base = tooth_mask.bool()
    return {
        "anterior": base & anterior,
        "premolar": base & premolar,
        "molar": base & molar,
    }


def _target_occlusal_normal_for_metrics(
    *,
    target_q_case: torch.Tensor,
    occlusal_dirs_case: torch.Tensor | None,
    tooth_mask_case: torch.Tensor,
) -> torch.Tensor | None:
    """Resolve target-frame normal for horizontal motion diagnostics."""
    if occlusal_dirs_case is None or occlusal_dirs_case.ndim != 2:
        return None
    valid = tooth_mask_case.bool()
    if not bool(valid.any().item()):
        return None
    dirs = occlusal_dirs_case.to(
        device=target_q_case.device, dtype=target_q_case.dtype
    )
    q = F.normalize(target_q_case, dim=-1, eps=1e-6)
    dirs_target = quaternion_apply(q, dirs)
    normal = dirs_target[valid].mean(dim=0)
    norm = torch.linalg.vector_norm(normal)
    if (not bool(torch.isfinite(norm).item())) or float(norm.detach().cpu()) < 1e-6:
        return None
    return normal / norm.clamp_min(1e-6)


def _project_motion_to_plane(vec: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Project per-tooth motion vectors into the target occlusal plane."""
    return vec - torch.sum(vec * normal.view(1, 3), dim=-1, keepdim=True) * normal.view(
        1, 3
    )


def _compute_motion_ratio_diagnostics(
    *,
    batch: Mapping[str, torch.Tensor],
    pred_center_world: torch.Tensor,
    target_center_world: torch.Tensor,
    input_center_world: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    """Compute flattened per-tooth undershoot diagnostics."""
    metrics: Dict[str, float] = {}
    eps = pred_center_world.new_tensor(1e-6)
    pred_vec = pred_center_world - input_center_world
    target_vec = target_center_world - input_center_world
    pred_norm = torch.linalg.vector_norm(pred_vec, dim=-1)
    target_norm = torch.linalg.vector_norm(target_vec, dim=-1)
    ratio = pred_norm / target_norm.clamp_min(eps)

    for threshold in (0.2, 0.5):
        suffix = f"shift_ge_0p{int(round(threshold * 10.0))}"
        sel = mask & (target_norm >= float(threshold))
        vals = ratio[sel]
        _add_ratio_distribution_metrics(
            metrics,
            prefix="motion_magnitude_ratio",
            suffix=suffix,
            values=vals,
        )
        if int(vals.numel()) > 0:
            metrics[f"motion_undershoot_rate_0p85_{suffix}"] = float(
                (vals < 0.85).to(dtype=torch.float32).mean().detach().cpu()
            )

    h_ratio = torch.zeros_like(ratio)
    h_target_norm = torch.zeros_like(target_norm)
    has_h = torch.zeros_like(mask, dtype=torch.bool)
    occ_dirs = batch.get("occlusal_dirs", None)
    target_q = batch.get("target_q", None)
    if occ_dirs is not None and target_q is not None:
        for b in range(int(pred_center_world.shape[0])):
            normal = _target_occlusal_normal_for_metrics(
                target_q_case=target_q[b].detach(),
                occlusal_dirs_case=occ_dirs[b].detach(),
                tooth_mask_case=mask[b],
            )
            if normal is None:
                continue
            pred_h = _project_motion_to_plane(pred_vec[b], normal)
            target_h = _project_motion_to_plane(target_vec[b], normal)
            pred_h_norm = torch.linalg.vector_norm(pred_h, dim=-1)
            target_h_norm = torch.linalg.vector_norm(target_h, dim=-1)
            h_ratio[b] = pred_h_norm / target_h_norm.clamp_min(eps)
            h_target_norm[b] = target_h_norm
            has_h[b] = True

    for threshold in (0.2, 0.5):
        suffix = f"shift_ge_0p{int(round(threshold * 10.0))}"
        sel = mask & has_h & (h_target_norm >= float(threshold))
        _add_ratio_distribution_metrics(
            metrics,
            prefix="horizontal_motion_ratio",
            suffix=suffix,
            values=h_ratio[sel],
        )

    groups = _resolve_tooth_group_masks(
        tooth_mask=mask,
        tooth_label_ids=(
            batch["tooth_label_ids"]
            if "tooth_label_ids" in batch and torch.is_tensor(batch["tooth_label_ids"])
            else None
        ),
    )
    for group_name, group_mask in groups.items():
        sel = mask & group_mask & (target_norm >= 0.5)
        vals = ratio[sel]
        if int(vals.numel()) > 0:
            metrics[f"motion_ratio_{group_name}_p50"] = _metric_quantile(vals, 0.50)
        h_sel = mask & group_mask & has_h & (h_target_norm >= 0.5)
        h_vals = h_ratio[h_sel]
        if int(h_vals.numel()) > 0:
            metrics[f"horizontal_motion_ratio_{group_name}_p50"] = _metric_quantile(
                h_vals, 0.50
            )

    return metrics


def _compute_epoch_eval_metrics(
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute human-readable evaluation metrics for one batch.

    These metrics are not used for optimization. They are derived from the same
    predictions/targets already used by the loss and are logged for easier run
    comparison in physical units:
    - rotation error in degrees
    - center translation error in millimeters/world coordinates

    Args:
        batch: Mini-batch tensor mapping. Must contain `target_q`, `target_t`,
            `centers`, `normalization_scale_xyz`, `normalization_shift`,
            `tooth_mask`, and optionally `target_tooth_mask`.
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted center deltas `(B, T, 3)` in normalized space.

    Returns:
        Dictionary with scalar float metrics:
        - `rot_err_deg_mean`
        - `center_err_mm_mean`
    """
    mask = _resolve_metric_mask(batch)
    metrics: Dict[str, float] = {}

    pred_q_norm = torch.nn.functional.normalize(pred_q.detach(), dim=-1, eps=1e-8)
    target_q_norm = torch.nn.functional.normalize(
        batch["target_q"].detach(), dim=-1, eps=1e-8
    )
    dot = torch.sum(pred_q_norm * target_q_norm, dim=-1).abs().clamp(max=1.0)
    rot_err_deg = 2.0 * torch.acos(dot) * (180.0 / torch.pi)
    metrics["rot_err_deg_mean"] = float(
        _masked_mean_metric(rot_err_deg, mask).detach().cpu()
    )

    scale_xyz = batch.get("normalization_scale_xyz", None)
    shift_xyz = batch.get("normalization_shift", None)
    centers = batch.get("centers", None)
    target_t = batch.get("target_t", None)
    if (
        scale_xyz is not None
        and shift_xyz is not None
        and centers is not None
        and target_t is not None
    ):
        scale = scale_xyz.detach().view(-1, 1, 3)
        shift = shift_xyz.detach().view(-1, 1, 3)
        centers_norm = centers.detach()
        pred_center_world = (centers_norm + pred_t.detach()) * scale + shift
        target_center_world = (centers_norm + target_t.detach()) * scale + shift
        input_center_world = centers_norm * scale + shift
        center_err_mm = torch.linalg.vector_norm(
            pred_center_world - target_center_world, dim=-1
        )
        metrics["center_err_mm_mean"] = float(
            _masked_mean_metric(center_err_mm, mask).detach().cpu()
        )
        metrics.update(
            _compute_motion_ratio_diagnostics(
                batch=batch,
                pred_center_world=pred_center_world,
                target_center_world=target_center_world,
                input_center_world=input_center_world,
                mask=mask,
            )
        )

    return metrics


def _target_rotation_from_identity_deg(target_q: torch.Tensor) -> torch.Tensor:
    """
    Compute rotation-from-identity angle (deg) from target quaternions.

    Args:
        target_q: Target quaternions `(B, T, 4)`.

    Returns:
        Tensor `(B, T)` with absolute angle-to-identity in degrees.
    """
    target_n = F.normalize(target_q, dim=-1, eps=1e-8)
    w_abs = torch.abs(target_n[..., 0]).clamp(0.0, 1.0)
    return 2.0 * torch.rad2deg(torch.acos(w_abs))


def _collect_non_identity_batch_values(
    *,
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
    shift_threshold_mm: float,
    rot_threshold_deg: float,
) -> Dict[str, Any]:
    """
    Collect per-tooth non-identity validation errors for one batch.

    Non-identity rule:
    - target shift >= `shift_threshold_mm` OR
    - target rot-from-identity >= `rot_threshold_deg`

    Args:
        batch: Validation batch mapping.
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted normalized translations `(B, T, 3)`.
        shift_threshold_mm: Target shift threshold in millimeters.
        rot_threshold_deg: Target identity-rotation threshold in degrees.

    Returns:
        Dictionary with:
        - `total_valid_count`: valid supervised teeth in batch
        - `non_id_count`: non-identity teeth count in batch
        - `center_vals`: 1D tensor of center errors for non-identity teeth (CPU)
        - `rot_vals`: 1D tensor of rotation errors for non-identity teeth (CPU)
    """
    effective_mask = _resolve_metric_mask(batch)
    total_valid_count = int(effective_mask.sum().item())
    empty = torch.empty((0,), dtype=torch.float32)
    if total_valid_count <= 0:
        return {
            "total_valid_count": 0,
            "non_id_count": 0,
            "center_vals": empty,
            "rot_vals": empty,
        }

    target_q = batch["target_q"].detach()
    pred_q_norm = F.normalize(pred_q.detach(), dim=-1, eps=1e-8)
    target_q_norm = F.normalize(target_q, dim=-1, eps=1e-8)
    rot_dot = torch.sum(pred_q_norm * target_q_norm, dim=-1).abs().clamp(max=1.0)
    rot_err_deg = 2.0 * torch.acos(rot_dot) * (180.0 / torch.pi)
    target_rot_from_identity_deg = _target_rotation_from_identity_deg(target_q)

    scale_xyz = batch.get("normalization_scale_xyz", None)
    shift_xyz = batch.get("normalization_shift", None)
    centers = batch.get("centers", None)
    target_t = batch.get("target_t", None)
    if (
        scale_xyz is None
        or shift_xyz is None
        or centers is None
        or target_t is None
    ):
        return {
            "total_valid_count": total_valid_count,
            "non_id_count": 0,
            "center_vals": empty,
            "rot_vals": empty,
        }

    scale = scale_xyz.detach().view(-1, 1, 3)
    shift = shift_xyz.detach().view(-1, 1, 3)
    centers_norm = centers.detach()
    target_t_detached = target_t.detach()
    target_shift_mm = torch.linalg.vector_norm(target_t_detached * scale, dim=-1)
    non_id_mask = effective_mask & (
        (target_shift_mm >= float(shift_threshold_mm))
        | (target_rot_from_identity_deg >= float(rot_threshold_deg))
    )
    non_id_count = int(non_id_mask.sum().item())
    if non_id_count <= 0:
        return {
            "total_valid_count": total_valid_count,
            "non_id_count": 0,
            "center_vals": empty,
            "rot_vals": empty,
        }

    pred_center_world = (centers_norm + pred_t.detach()) * scale + shift
    target_center_world = (centers_norm + target_t_detached) * scale + shift
    center_err_mm = torch.linalg.vector_norm(
        pred_center_world - target_center_world, dim=-1
    )
    return {
        "total_valid_count": total_valid_count,
        "non_id_count": non_id_count,
        "center_vals": center_err_mm[non_id_mask].detach().cpu(),
        "rot_vals": rot_err_deg[non_id_mask].detach().cpu(),
    }


def _compute_task_score_from_metrics(
    *, metrics: Mapping[str, float], train_cfg: TrainingConfig
) -> Optional[float]:
    """
    Compute configurable task score from non-identity validation metrics.

    Score is minimized. Returns `None` when required metrics are missing.
    """
    required = (
        "non_id_rot_err_deg_mean",
        "non_id_center_err_mm_mean",
        "non_id_rot_err_deg_p90",
        "non_id_center_err_mm_p90",
    )
    if any(k not in metrics for k in required):
        return None

    w = train_cfg.task_score_weights
    n = train_cfg.task_score_normalizers
    return float(
        float(w["rot_mean"]) * (float(metrics["non_id_rot_err_deg_mean"]) / float(n["rot_mean_deg"]))
        + float(w["center_mean"])
        * (float(metrics["non_id_center_err_mm_mean"]) / float(n["center_mean_mm"]))
        + float(w["rot_p90"]) * (float(metrics["non_id_rot_err_deg_p90"]) / float(n["rot_p90_deg"]))
        + float(w["center_p90"])
        * (float(metrics["non_id_center_err_mm_p90"]) / float(n["center_p90_mm"]))
    )


def _compute_task_score_2_from_metrics(
    *, metrics: Mapping[str, float], train_cfg: TrainingConfig
) -> Optional[float]:
    """
    Compute cross-jaw-aware task score. Score is minimized.
    """
    required_geometry = (
        "non_id_rot_err_deg_mean",
        "non_id_center_err_mm_mean",
        "non_id_rot_err_deg_p90",
        "non_id_center_err_mm_p90",
    )
    if any(k not in metrics for k in required_geometry):
        return None

    w = train_cfg.task_score_2_weights
    n = train_cfg.task_score_2_normalizers
    if float(w["cross_jaw_min_dist_p10"]) > 0.0 and (
        "cross_jaw_global_min_dist_mm_p10" not in metrics
    ):
        return None
    if float(w["collision_rate"]) > 0.0 and (
        "inter_arch_collision_rate" not in metrics
    ):
        return None

    score = (
        float(w["rot_mean"])
        * (float(metrics["non_id_rot_err_deg_mean"]) / float(n["rot_mean_deg"]))
        + float(w["center_mean"])
        * (float(metrics["non_id_center_err_mm_mean"]) / float(n["center_mean_mm"]))
        + float(w["rot_p90"])
        * (float(metrics["non_id_rot_err_deg_p90"]) / float(n["rot_p90_deg"]))
        + float(w["center_p90"])
        * (float(metrics["non_id_center_err_mm_p90"]) / float(n["center_p90_mm"]))
    )

    if "cross_jaw_global_min_dist_mm_p10" in metrics:
        observed = float(metrics["cross_jaw_global_min_dist_mm_p10"])
        target = float(train_cfg.task_score_2_cross_jaw_target_min_dist_p10_mm)
        penalty = max(0.0, target - observed) / float(
            n["cross_jaw_min_dist_p10_mm"]
        )
        score += float(w["cross_jaw_min_dist_p10"]) * penalty

    if "inter_arch_collision_rate" in metrics:
        score += float(w["collision_rate"]) * (
            float(metrics["inter_arch_collision_rate"]) / float(n["collision_rate"])
        )

    return float(score)


def _compute_task_score_3_from_metrics(
    *, metrics: Mapping[str, float], train_cfg: TrainingConfig
) -> Optional[float]:
    """
    Compute v10 occlusal/paper-geometry-aware task score. Score is minimized.
    """
    required_geometry = (
        "non_id_rot_err_deg_mean",
        "non_id_center_err_mm_mean",
        "non_id_rot_err_deg_p90",
        "non_id_center_err_mm_p90",
    )
    if any(k not in metrics for k in required_geometry):
        return None

    w = train_cfg.task_score_3_weights
    n = train_cfg.task_score_3_normalizers
    optional_required = (
        ("cross_jaw_min_dist_p10", "cross_jaw_global_min_dist_mm_p10"),
        ("collision_rate", "inter_arch_collision_rate"),
        ("occlusal_overlap_diff", "occlusal_overlap_diff"),
        ("occlusal_uniformity_diff", "occlusal_uniformity_diff_mm"),
        ("paper_l_uni_metric", "loss_paper_l_uni"),
    )
    for weight_key, metric_key in optional_required:
        if float(w[weight_key]) > 0.0 and metric_key not in metrics:
            return None

    score = (
        float(w["rot_mean"])
        * (float(metrics["non_id_rot_err_deg_mean"]) / float(n["rot_mean_deg"]))
        + float(w["center_mean"])
        * (float(metrics["non_id_center_err_mm_mean"]) / float(n["center_mean_mm"]))
        + float(w["rot_p90"])
        * (float(metrics["non_id_rot_err_deg_p90"]) / float(n["rot_p90_deg"]))
        + float(w["center_p90"])
        * (float(metrics["non_id_center_err_mm_p90"]) / float(n["center_p90_mm"]))
    )
    if "cross_jaw_global_min_dist_mm_p10" in metrics:
        observed = float(metrics["cross_jaw_global_min_dist_mm_p10"])
        target = float(train_cfg.task_score_2_cross_jaw_target_min_dist_p10_mm)
        penalty = max(0.0, target - observed) / float(
            n["cross_jaw_min_dist_p10_mm"]
        )
        score += float(w["cross_jaw_min_dist_p10"]) * penalty
    if "inter_arch_collision_rate" in metrics:
        score += float(w["collision_rate"]) * (
            float(metrics["inter_arch_collision_rate"]) / float(n["collision_rate"])
        )
    if "occlusal_overlap_diff" in metrics:
        score += float(w["occlusal_overlap_diff"]) * (
            float(metrics["occlusal_overlap_diff"])
            / float(n["occlusal_overlap_diff"])
        )
    if "occlusal_uniformity_diff_mm" in metrics:
        score += float(w["occlusal_uniformity_diff"]) * (
            float(metrics["occlusal_uniformity_diff_mm"])
            / float(n["occlusal_uniformity_diff_mm"])
        )
    if "loss_paper_l_uni" in metrics:
        score += float(w["paper_l_uni_metric"]) * (
            float(metrics["loss_paper_l_uni"])
            / float(n["paper_l_uni_metric"])
        )
    return float(score)


def _empty_direction_epoch_summary() -> Dict[str, int]:
    """
    Zero-valued epoch accumulator for direction sanitation stats.
    """
    return {
        "direction_cases_sanitized": 0,
        "direction_cases_normalized": 0,
        "direction_cases_repaired": 0,
        "direction_cases_zeroed": 0,
        "direction_teeth_sanitized": 0,
        "direction_teeth_normalized": 0,
        "direction_teeth_repaired": 0,
        "direction_teeth_zeroed": 0,
    }


def _empty_target_aug_epoch_summary() -> Dict[str, int]:
    return {
        "target_aug_attempted": 0,
        "target_aug_succeeded": 0,
        "target_aug_failed_collision": 0,
        "target_aug_failed_arch": 0,
        "target_aug_arch_clamped": 0,
        "target_aug_gap_repaired_count": 0,
        "target_aug_collision_repaired_count": 0,
        "target_aug_fallback_to_original": 0,
        "target_aug_retry_count": 0,
        "target_aug_fallback_count": 0,
        "target_aug_locked_excluded_count": 0,
        "target_aug_rejected_by_locked_obstacle_count": 0,
        "target_aug_gap_mean_before_mm": 0,
        "target_aug_gap_mean_after_mm": 0,
        "target_aug_gap_max_before_mm": 0,
        "target_aug_gap_max_after_mm": 0,
        "target_aug_arch_deviation_mean_before_mm": 0,
        "target_aug_arch_deviation_mean_after_mm": 0,
        "target_aug_arch_deviation_max_before_mm": 0,
        "target_aug_arch_deviation_max_after_mm": 0,
    }


def _accumulate_target_aug_epoch_summary(
    summary: Dict[str, int],
    batch: Mapping[str, Any],
) -> None:
    for key in tuple(summary.keys()):
        value = batch.get(key, None)
        if value is None:
            continue
        if torch.is_tensor(value):
            if "_max_" in key:
                summary[key] = max(float(summary[key]), float(value.detach().max().item()))
            else:
                summary[key] += float(value.detach().sum().item())
        else:
            if "_max_" in key:
                summary[key] = max(float(summary[key]), float(value))
            else:
                summary[key] += float(value)


def _target_aug_epoch_summary_to_metrics(summary: Mapping[str, int]) -> Dict[str, float]:
    out = {key: float(val) for key, val in summary.items()}
    attempted = max(float(summary.get("target_aug_attempted", 0)), 1.0)
    out["target_aug_effective_rate"] = float(
        summary.get("target_aug_succeeded", 0) / attempted
    )
    for key in (
        "target_aug_gap_mean_before_mm",
        "target_aug_gap_mean_after_mm",
        "target_aug_arch_deviation_mean_before_mm",
        "target_aug_arch_deviation_mean_after_mm",
    ):
        out[key] = float(summary.get(key, 0.0)) / attempted
    return out


def _empty_locked_aug_epoch_summary() -> Dict[str, int]:
    return {
        "locked_aug_requested_count": 0,
        "locked_aug_applied_count": 0,
        "locked_aug_skipped_count": 0,
        "locked_aug_snap_to_target_count": 0,
        "locked_aug_bridge_count": 0,
        "locked_aug_anterior_count": 0,
        "locked_aug_premolar_count": 0,
        "locked_aug_molar_count": 0,
        "locked_aug_upper_count": 0,
        "locked_aug_lower_count": 0,
        "locked_aug_preselected_count": 0,
        "locked_aug_order_preselect_count": 0,
        "locked_aug_candidate_shortage_count": 0,
        "locked_aug_bridge_exact_span_found_count": 0,
        "locked_aug_bridge_attempt_count": 0,
        "locked_aug_bridge_fallback_count": 0,
        "locked_aug_jaw_fallback_count": 0,
        "locked_aug_zone_fallback_to_slots_count": 0,
        "locked_aug_requested_count_1": 0,
        "locked_aug_requested_count_2": 0,
        "locked_aug_requested_count_3": 0,
        "locked_aug_requested_count_4": 0,
        "locked_aug_actual_count_1": 0,
        "locked_aug_actual_count_2": 0,
        "locked_aug_actual_count_3": 0,
        "locked_aug_actual_count_4": 0,
        "locked_aug_motion_bucket_low_attempt_count": 0,
        "locked_aug_motion_bucket_medium_minus_low_attempt_count": 0,
        "locked_aug_motion_bucket_strong_minus_medium_attempt_count": 0,
        "locked_aug_motion_bucket_fallback_attempt_count": 0,
        "locked_aug_motion_bucket_skip_count": 0,
        "locked_aug_motion_bucket_low_tooth_count": 0,
        "locked_aug_motion_bucket_medium_minus_low_tooth_count": 0,
        "locked_aug_motion_bucket_strong_minus_medium_tooth_count": 0,
        "locked_aug_motion_bucket_fallback_tooth_count": 0,
        "locked_aug_low_candidate_count_sum": 0,
        "locked_aug_medium_minus_low_candidate_count_sum": 0,
        "locked_aug_strong_minus_medium_candidate_count_sum": 0,
        "locked_aug_medium_candidate_count_sum": 0,
        "locked_aug_strong_candidate_count_sum": 0,
        "locked_aug_motion_bucket_attempt_count": 0,
    }


def _accumulate_locked_aug_epoch_summary(
    summary: Dict[str, int],
    batch: Mapping[str, Any],
) -> None:
    for key in tuple(summary.keys()):
        value = batch.get(key, None)
        if value is None:
            continue
        if torch.is_tensor(value):
            summary[key] += int(value.detach().sum().item())
        else:
            summary[key] += int(value)


def _locked_aug_epoch_summary_to_metrics(summary: Mapping[str, int]) -> Dict[str, float]:
    out = {key: float(val) for key, val in summary.items()}
    requested = float(summary.get("locked_aug_requested_count", 0))
    denom = max(requested, 1.0)
    out["locked_aug_skip_rate"] = float(summary.get("locked_aug_skipped_count", 0)) / denom
    out["locked_aug_effective_rate"] = float(summary.get("locked_aug_applied_count", 0)) / denom
    applied = max(float(summary.get("locked_aug_applied_count", 0)), 1.0)
    out["locked_aug_actual_count_mean"] = (
        float(summary.get("locked_aug_snap_to_target_count", 0)) / applied
    )
    upper_lower = max(
        float(summary.get("locked_aug_upper_count", 0))
        + float(summary.get("locked_aug_lower_count", 0)),
        1.0,
    )
    out["locked_aug_upper_rate"] = float(summary.get("locked_aug_upper_count", 0)) / upper_lower
    out["locked_aug_lower_rate"] = float(summary.get("locked_aug_lower_count", 0)) / upper_lower
    zone_total = max(
        float(summary.get("locked_aug_anterior_count", 0))
        + float(summary.get("locked_aug_premolar_count", 0))
        + float(summary.get("locked_aug_molar_count", 0)),
        1.0,
    )
    out["locked_aug_anterior_rate"] = float(summary.get("locked_aug_anterior_count", 0)) / zone_total
    out["locked_aug_premolar_rate"] = float(summary.get("locked_aug_premolar_count", 0)) / zone_total
    out["locked_aug_molar_rate"] = float(summary.get("locked_aug_molar_count", 0)) / zone_total
    bridge_attempts = max(float(summary.get("locked_aug_bridge_attempt_count", 0)), 1.0)
    out["locked_aug_bridge_exact_span_found_rate"] = (
        float(summary.get("locked_aug_bridge_exact_span_found_count", 0)) / bridge_attempts
    )
    motion_attempts = max(
        float(summary.get("locked_aug_motion_bucket_attempt_count", 0)), 1.0
    )
    out["locked_aug_motion_bucket_low_rate"] = (
        float(summary.get("locked_aug_motion_bucket_low_attempt_count", 0))
        / motion_attempts
    )
    out["locked_aug_motion_bucket_medium_minus_low_rate"] = (
        float(summary.get("locked_aug_motion_bucket_medium_minus_low_attempt_count", 0))
        / motion_attempts
    )
    out["locked_aug_motion_bucket_strong_minus_medium_rate"] = (
        float(summary.get("locked_aug_motion_bucket_strong_minus_medium_attempt_count", 0))
        / motion_attempts
    )
    out["locked_aug_motion_bucket_fallback_rate"] = (
        float(summary.get("locked_aug_motion_bucket_fallback_attempt_count", 0))
        / motion_attempts
    )
    out["locked_aug_motion_bucket_skip_rate"] = (
        float(summary.get("locked_aug_motion_bucket_skip_count", 0)) / motion_attempts
    )
    out["locked_aug_low_candidate_count_mean"] = (
        float(summary.get("locked_aug_low_candidate_count_sum", 0)) / motion_attempts
    )
    out["locked_aug_medium_minus_low_candidate_count_mean"] = (
        float(summary.get("locked_aug_medium_minus_low_candidate_count_sum", 0))
        / motion_attempts
    )
    out["locked_aug_medium_candidate_count_mean"] = (
        float(summary.get("locked_aug_medium_candidate_count_sum", 0)) / motion_attempts
    )
    out["locked_aug_strong_minus_medium_candidate_count_mean"] = (
        float(summary.get("locked_aug_strong_minus_medium_candidate_count_sum", 0))
        / motion_attempts
    )
    out["locked_aug_strong_candidate_count_mean"] = (
        float(summary.get("locked_aug_strong_candidate_count_sum", 0)) / motion_attempts
    )
    return out


def _accumulate_direction_epoch_summary(
    summary: Dict[str, int],
    batch: Mapping[str, Any],
) -> None:
    """
    Add one batch of per-sample direction sanitation counters into an epoch sum.
    """
    key_map = {
        "direction_case_sanitized": "direction_cases_sanitized",
        "direction_case_normalized": "direction_cases_normalized",
        "direction_case_repaired": "direction_cases_repaired",
        "direction_case_zeroed": "direction_cases_zeroed",
        "direction_teeth_sanitized": "direction_teeth_sanitized",
        "direction_teeth_normalized": "direction_teeth_normalized",
        "direction_teeth_repaired": "direction_teeth_repaired",
        "direction_teeth_zeroed": "direction_teeth_zeroed",
    }
    for batch_key, summary_key in key_map.items():
        value = batch.get(batch_key, None)
        if value is None:
            continue
        if torch.is_tensor(value):
            summary[summary_key] += int(value.detach().sum().item())
        else:
            summary[summary_key] += int(value)


def _direction_epoch_summary_to_metrics(summary: Mapping[str, int]) -> Dict[str, float]:
    """
    Convert integer direction summary counters into float metrics for history/csv.
    """
    return {key: float(val) for key, val in summary.items()}


def _format_direction_epoch_summary(
    metrics: Mapping[str, float],
    *,
    prefix: str,
) -> Optional[str]:
    """
    Build a compact epoch-end direction sanitation log line.
    """
    cases_norm = int(metrics.get("direction_cases_normalized", 0.0))
    cases_repair = int(metrics.get("direction_cases_repaired", 0.0))
    cases_zero = int(metrics.get("direction_cases_zeroed", 0.0))
    teeth_norm = int(metrics.get("direction_teeth_normalized", 0.0))
    teeth_repair = int(metrics.get("direction_teeth_repaired", 0.0))
    teeth_zero = int(metrics.get("direction_teeth_zeroed", 0.0))
    if (
        cases_norm <= 0
        and cases_repair <= 0
        and cases_zero <= 0
        and teeth_norm <= 0
        and teeth_repair <= 0
        and teeth_zero <= 0
    ):
        return None
    return (
        f"{prefix} dirs "
        f"norm_cases={cases_norm} norm_teeth={teeth_norm} "
        f"repair_cases={cases_repair} repair_teeth={teeth_repair} "
        f"zero_cases={cases_zero} zero_teeth={teeth_zero}"
    )


def _build_optimizer(
    model: nn.Module, train_cfg: TrainingConfig
) -> torch.optim.Optimizer:
    """
    Build optimizer instance from training config.

    Supported optimizers:
    - `adamw`
    - `adam`
    - `sgd`

    Args:
        model: Model whose parameters will be optimized.
        train_cfg: Training configuration with optimizer hyperparameters.

    Returns:
        Constructed `torch.optim.Optimizer`.

    Raises:
        ValueError: If optimizer name/hyperparameters are invalid.
    """
    name = str(train_cfg.optimizer_name).strip().lower()
    lr = float(train_cfg.learning_rate)
    weight_decay = float(train_cfg.weight_decay)
    if lr <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {lr}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

    momentum = float(train_cfg.optimizer_momentum)
    if momentum < 0.0:
        raise ValueError(f"optimizer_momentum must be >= 0, got {momentum}")
    nesterov = bool(train_cfg.optimizer_nesterov)

    params = model.parameters()
    if name == "adamw":
        return torch.optim.AdamW(
            params=params,
            lr=lr,
            weight_decay=weight_decay,
        )
    if name == "adam":
        return torch.optim.Adam(
            params=params,
            lr=lr,
            weight_decay=weight_decay,
        )
    if name == "sgd":
        if nesterov and momentum <= 0.0:
            raise ValueError(
                "optimizer_nesterov requires optimizer_momentum > 0 for SGD"
            )
        return torch.optim.SGD(
            params=params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
        )
    raise ValueError(f"Unknown optimizer_name: {name}. Supported: adamw|adam|sgd")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, train_cfg: TrainingConfig
) -> Optional[Any]:
    """
    Build optional LR scheduler from training config.

    Supported schedulers:
    - `none`: disabled
    - `plateau`: ReduceLROnPlateau on validation total loss
    - `cosine`: CosineAnnealingLR stepped every epoch
    - `step`: StepLR stepped every epoch
    """
    name = str(train_cfg.scheduler_name).strip().lower()
    if name == "none":
        return None

    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode="min",
            factor=float(train_cfg.scheduler_factor),
            patience=int(train_cfg.scheduler_patience),
            min_lr=float(train_cfg.scheduler_min_lr),
        )

    if name == "cosine":
        t_max = (
            int(train_cfg.scheduler_t_max)
            if train_cfg.scheduler_t_max is not None
            else int(train_cfg.epochs)
        )
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=t_max,
            eta_min=float(train_cfg.scheduler_min_lr),
        )

    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer=optimizer,
            step_size=int(train_cfg.scheduler_step_size),
            gamma=float(train_cfg.scheduler_gamma),
        )

    raise ValueError(
        f"Unknown training.scheduler_name: {name}. Supported: none|plateau|cosine|step"
    )


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_kwargs: Mapping[str, Any],
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = False,
    grad_clip_norm: Optional[float] = None,
    log_every_n_steps: int = 10,
    use_aug_jitter: bool = False,
    aug_jitter_sigma: float = 0.0025,
    aug_jitter_clip: float = 0.06,
    aug_jitter_p_apply: float = 0.8,
    use_center_jitter: bool = False,
    center_jitter_sigma_mm: float = 0.25,
    center_jitter_clip_mm: float = 0.75,
    center_jitter_p_apply: float = 0.5,
    center_jitter_exclude_locked: bool = False,
) -> Dict[str, float]:
    """
    Execute one full training epoch (forward, backward, optimizer step).

    Args:
        model: Trainable model.
        dataloader: Iterable over batch dictionaries.
        optimizer: Torch optimizer.
        device: Target training device.
        loss_kwargs: Arguments for `combined_qt_loss`.
        scaler: Optional gradient scaler for AMP.
        use_amp: Enable autocast for CUDA.
        grad_clip_norm: Optional max grad norm clipping.
        log_every_n_steps: Progress print frequency in optimizer steps.
            Set `<=0` to disable per-step prints.
        use_aug_jitter: Enable train-only point jitter on `sampled_centered_pcds`.
        aug_jitter_sigma: Point-jitter Gaussian std in normalized units.
        aug_jitter_clip: Point-jitter clamp per coordinate in normalized units.
        aug_jitter_p_apply: Per-sample probability for point jitter.
        use_center_jitter: Enable train-only center jitter (mm-first).
        center_jitter_sigma_mm: Center-jitter Gaussian std in mm.
        center_jitter_clip_mm: Center-jitter clamp per coordinate in mm.
        center_jitter_p_apply: Per-sample probability for center jitter.
        center_jitter_exclude_locked: Exclude fixed anchors from center jitter.

    Returns:
        Mean epoch metrics as plain floats.
        Base keys: `loss_total`, `loss_rot`, `loss_trans`.
        Additional human-readable diagnostics:
        - `rot_err_deg_mean`
        - `center_err_mm_mean`
        Optional keys (`loss_collision`, `loss_bite_tight`, `loss_pointwise`) are present only
        when the corresponding branches were computed.

    Notes:
        - AMP is used only on CUDA (`use_amp and device.type == "cuda"`).
        - Gradient clipping is applied after unscale when AMP is active.
    """
    model.train()
    step_metrics: list[Dict[str, float]] = []
    direction_summary = _empty_direction_epoch_summary()
    target_aug_summary = _empty_target_aug_epoch_summary()
    locked_aug_summary = _empty_locked_aug_epoch_summary()
    mirror_count = mirror_total = 0

    for step, batch in enumerate(dataloader, start=1):
        batch = _to_device(batch, device)
        if "mirror_applied" in batch:
            mirror_count += int(batch["mirror_applied"].sum().item())
            mirror_total += int(batch["mirror_applied"].numel())
        _accumulate_direction_epoch_summary(direction_summary, batch)
        _accumulate_target_aug_epoch_summary(target_aug_summary, batch)
        _accumulate_locked_aug_epoch_summary(locked_aug_summary, batch)
        _apply_center_jitter(
            batch=batch,
            use_center_jitter=use_center_jitter,
            sigma_mm=center_jitter_sigma_mm,
            clip_mm=center_jitter_clip_mm,
            p_apply=center_jitter_p_apply,
            exclude_locked=center_jitter_exclude_locked,
        )
        _apply_aug_jitter(
            batch=batch,
            use_aug_jitter=use_aug_jitter,
            sigma=aug_jitter_sigma,
            clip=aug_jitter_clip,
            p_apply=aug_jitter_p_apply,
        )
        optimizer.zero_grad(set_to_none=True)

        # AMP (Automatic Mixed Precision) is enabled only on CUDA.
        # In AMP mode, many ops run in float16/bfloat16 for speed/memory,
        # while numerically sensitive ops stay in float32 automatically.
        use_cuda_amp = use_amp and device.type == "cuda"
        if use_cuda_amp:
            try:
                # Newer API (PyTorch 2.x): device-specific autocast context.
                autocast_ctx = torch.amp.autocast(device_type="cuda", enabled=True)
            except Exception:
                # Fallback for older torch versions.
                autocast_ctx = torch.cuda.amp.autocast(enabled=True)
        else:
            # No-op context: keeps one unified "with autocast_ctx:" code path
            # even when AMP is disabled (pure float32 execution).
            autocast_ctx = nullcontext()

        with autocast_ctx:
            loss_dict = compute_loss_dict(model, batch, loss_kwargs)
            loss = loss_dict["loss_total"]

        if scaler is not None and use_cuda_amp:
            # AMP path:
            # 1) scale(loss) prevents gradient underflow in float16
            # 2) backward on scaled loss accumulates scaled gradients
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                # Grad clipping must be applied to real (unscaled) gradients.
                # unscale_ converts grads in optimizer params back to true scale.
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip_norm
                )
            # step/update are GradScaler-aware equivalents of optimizer.step().
            # If inf/NaN grads are detected, scaler can skip step and reduce scale.
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard float32 path (no AMP/GradScaler).
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip_norm
                )
            optimizer.step()

        metric = {
            "loss_total": float(loss_dict["loss_total"].detach().cpu()),
            "loss_rot": float(loss_dict["loss_rot"].detach().cpu()),
            "loss_trans": float(loss_dict["loss_trans"].detach().cpu()),
        }
        metric.update(
            _compute_epoch_eval_metrics(
                batch=batch,
                pred_q=loss_dict["pred_q"],
                pred_t=loss_dict["pred_t"],
            )
        )
        if "loss_collision" in loss_dict:
            metric["loss_collision"] = float(loss_dict["loss_collision"].detach().cpu())
        if "loss_bite_tight" in loss_dict:
            metric["loss_bite_tight"] = float(loss_dict["loss_bite_tight"].detach().cpu())
        if "bite_c_pred_mean" in loss_dict:
            metric["bite_c_pred_mean"] = float(loss_dict["bite_c_pred_mean"].detach().cpu())
        if "cross_jaw_contribution" in loss_dict:
            metric["cross_jaw_contribution"] = float(
                loss_dict["cross_jaw_contribution"].detach().cpu()
            )
        for key in (
            "jaw_upper_hidden_norm",
            "jaw_lower_hidden_norm",
            "jaw_token_hidden_norm_mean",
            "jaw_token_hidden_norm_ratio_to_tooth",
        ):
            if key in loss_dict:
                metric[key] = float(loss_dict[key].detach().cpu())
        if "cross_jaw_normal_valid_rate" in loss_dict:
            metric["cross_jaw_normal_valid_rate"] = float(
                loss_dict["cross_jaw_normal_valid_rate"].detach().cpu()
            )
        if "loss_pointwise" in loss_dict:
            metric["loss_pointwise"] = float(loss_dict["loss_pointwise"].detach().cpu())
        for key in (
            "loss_occlusal_projection_overlap",
            "loss_occlusal_distance_uniformity",
            "occlusal_overlap_diff",
            "occlusal_uniformity_diff_mm",
            "loss_paper_l_uni",
            "paper_l_ant",
            "paper_l_ant_center",
            "paper_l_ant_peak",
            "paper_l_ant_axis",
            "paper_l_ant_axis_error_deg",
            "paper_l_pior_var",
            "paper_l_pior_pair_count",
            "paper_l_pior_mask_point_count",
            "paper_l_pior_distance_mean_pred_mm",
            "paper_l_pior_distance_mean_gt_mm",
            "paper_l_pior_distance_mean_abs_diff_mm",
            "paper_l_pior_distance_p90_pred_mm",
            "paper_l_uni_effective_weight",
            "loss_bite_horizontal_vector",
            "bite_horizontal_vector_err_mm_mean",
            "bite_horizontal_vector_err_mm_p90",
            "bite_horizontal_dist_err_mm_mean",
            "bite_horizontal_dist_err_mm_p90",
            "bite_horizontal_pair_count",
            "bite_horizontal_skipped_case_count",
            "loss_asymmetric_shift_progress",
            "asym_shift_progress_err_mm_mean",
            "asym_shift_progress_err_mm_p10",
            "asym_shift_progress_err_mm_p50",
            "asym_shift_progress_err_mm_p90",
            "asym_shift_progress_abs_err_mm_mean",
            "asym_shift_progress_abs_err_mm_p90",
            "asym_shift_under_rate",
            "asym_shift_over_rate",
            "asym_shift_valid_tooth_count",
            "loss_asymmetric_rot_progress",
            "asym_rot_progress_err_deg_mean",
            "asym_rot_progress_err_deg_p10",
            "asym_rot_progress_err_deg_p50",
            "asym_rot_progress_err_deg_p90",
            "asym_rot_progress_abs_err_deg_mean",
            "asym_rot_progress_abs_err_deg_p90",
            "asym_rot_under_rate",
            "asym_rot_over_rate",
            "asym_rot_valid_tooth_count",
        ) + _LOCKED_METRIC_KEYS:
            if key in loss_dict:
                metric[key] = float(loss_dict[key].detach().cpu())
        step_metrics.append(metric)

        if log_every_n_steps > 0 and (step % log_every_n_steps == 0):
            msg = (
                f"[train] step={step} "
                f"loss={metric['loss_total']:.6f} "
                f"rot={metric['loss_rot']:.6f} "
                f"trans={metric['loss_trans']:.6f}"
            )
            if "loss_collision" in metric:
                msg += f" col={metric['loss_collision']:.6f}"
            if "loss_bite_tight" in metric:
                msg += f" bite={metric['loss_bite_tight']:.6f}"
            if "bite_c_pred_mean" in metric:
                msg += f" bite_cpred={metric['bite_c_pred_mean']:.4f}"
            if "cross_jaw_contribution" in metric:
                msg += f" cj_contrib={metric['cross_jaw_contribution']:.4f}"
            if "loss_pointwise" in metric:
                msg += f" pw={metric['loss_pointwise']:.6f}"
            print(msg)

    out = _aggregate_metrics(step_metrics)
    out.update(_direction_epoch_summary_to_metrics(direction_summary))
    out.update(_target_aug_epoch_summary_to_metrics(target_aug_summary))
    out.update(_locked_aug_epoch_summary_to_metrics(locked_aug_summary))
    out["mirror_applied_fraction"] = mirror_count / max(1, mirror_total)
    return out


def _resolve_pointwise_weight(
    epoch: int,
    warmup_start: int,
    warmup_epochs: int,
    target_weight: Optional[float],
) -> float:
    """
    Resolve effective pointwise-loss weight for the current epoch.

    Behavior:
    - Before `warmup_start`: weight is 0.
    - From `warmup_start`: linearly ramps to target across `warmup_epochs`.
    - After warmup: stays at target.
    - If `warmup_epochs <= 0`, target is applied immediately at `warmup_start`.

    Args:
        epoch: 1-based epoch index.
        warmup_start: First epoch when pointwise can become non-zero.
        warmup_epochs: Number of ramp epochs.
        target_weight: Optional explicit final pointwise weight.
            If `None`, pointwise loss is disabled.

    Returns:
        Effective `w_pointwise` for this epoch.

    Notes:
        Output is always non-negative and clamped by linear ramp progress.
    """
    start = max(1, int(warmup_start))
    ramp_epochs = max(0, int(warmup_epochs))
    target = 0.0 if target_weight is None else float(target_weight)

    if target <= 0.0:
        return 0.0
    if epoch < start:
        return 0.0
    if ramp_epochs <= 0:
        # `warmup_epochs <= 0` means "no warmup":
        # enable full target weight immediately at `warmup_start`.
        # Also acts as a safe fallback for invalid negative config values.
        return target

    progress = (epoch - start + 1) / float(ramp_epochs)
    progress = max(0.0, min(1.0, progress))
    return target * progress


def _resolve_asymm_progress_schedule_scale(
    epoch: int,
    loss_kwargs: Mapping[str, Any],
) -> float:
    """
    Resolve epoch multiplier for asymmetric shift/rotation progress weights.

    Modes:
    - `constant`: always returns 1.0, preserving historical behavior.
    - `warmup_hold_decay`: 0 before `asymm_progress_start_epoch`, then optional
      linear warmup to 1.0, optional hold, and optional linear decay to
      `asymm_progress_final_scale`.

    The returned value multiplies both configured outer weights:
    `w_asymmetric_shift_progress` and `w_asymmetric_rot_progress`.
    """
    mode = str(loss_kwargs.get("asymm_progress_schedule", "constant")).strip().lower()
    if mode == "constant":
        return 1.0
    if mode != "warmup_hold_decay":
        raise ValueError(
            "loss.asymm_progress_schedule must be one of constant|warmup_hold_decay, "
            f"got {mode!r}"
        )

    start = max(1, int(loss_kwargs.get("asymm_progress_start_epoch", 1)))
    warmup_epochs = max(0, int(loss_kwargs.get("asymm_progress_warmup_epochs", 0)))
    decay_start = max(0, int(loss_kwargs.get("asymm_progress_decay_start_epoch", 0)))
    decay_epochs = max(0, int(loss_kwargs.get("asymm_progress_decay_epochs", 0)))
    final_scale = max(0.0, float(loss_kwargs.get("asymm_progress_final_scale", 1.0)))

    if epoch < start:
        return 0.0

    if warmup_epochs > 0:
        warmup_progress = (epoch - start + 1) / float(warmup_epochs)
        if warmup_progress < 1.0:
            return max(0.0, min(1.0, warmup_progress))

    if decay_start <= 0 or epoch < decay_start:
        return 1.0

    if decay_epochs <= 0:
        return final_scale

    decay_progress = (epoch - decay_start + 1) / float(decay_epochs)
    decay_progress = max(0.0, min(1.0, decay_progress))
    return 1.0 + (final_scale - 1.0) * decay_progress


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    device: torch.device,
    loss_kwargs: Mapping[str, Any],
    train_cfg: TrainingConfig,
) -> Dict[str, float]:
    """
    Run one full validation epoch without gradient updates.

    Args:
        model: Model to evaluate (`model.eval()` is applied internally).
        dataloader: Iterable over batch dictionaries.
        device: Target device.
        loss_kwargs: Arguments for `combined_qt_loss`.
        train_cfg: Training configuration with task-score controls.

    Returns:
        Mean validation metrics as floats.
        Base keys: `loss_total`, `loss_rot`, `loss_trans`.
        Additional human-readable diagnostics:
        - `rot_err_deg_mean`
        - `center_err_mm_mean`
        Non-identity validation diagnostics (when at least one non-identity tooth exists):
        - `val_non_id_rot_err_deg_mean`
        - `val_non_id_center_err_mm_mean`
        - `val_non_id_rot_err_deg_p90`
        - `val_non_id_center_err_mm_p90`
        - `val_task_score`
        Always present:
        - `val_non_id_tooth_count`
        - `val_non_id_tooth_fraction`
        Optional keys (`loss_collision`, `loss_bite_tight`, `loss_pointwise`) are present only
        when the corresponding branches were computed.

    Notes:
        Decorated with `@torch.no_grad()` to avoid autograd graph creation.
    """
    model.eval()
    step_metrics: list[Dict[str, float]] = []
    direction_summary = _empty_direction_epoch_summary()
    target_aug_summary = _empty_target_aug_epoch_summary()
    locked_aug_summary = _empty_locked_aug_epoch_summary()
    non_id_rot_vals: list[torch.Tensor] = []
    non_id_center_vals: list[torch.Tensor] = []
    cross_jaw_global_min_vals: list[float] = []
    cross_jaw_topk_mean_vals: list[float] = []
    cross_jaw_collision_flags: list[float] = []
    non_id_count_total = 0
    valid_count_total = 0

    for batch in dataloader:
        batch = _to_device(batch, device)
        _accumulate_direction_epoch_summary(direction_summary, batch)
        _accumulate_target_aug_epoch_summary(target_aug_summary, batch)
        _accumulate_locked_aug_epoch_summary(locked_aug_summary, batch)
        loss_dict = compute_loss_dict(model, batch, loss_kwargs)
        metric = {
            "loss_total": float(loss_dict["loss_total"].detach().cpu()),
            "loss_rot": float(loss_dict["loss_rot"].detach().cpu()),
            "loss_trans": float(loss_dict["loss_trans"].detach().cpu()),
        }
        metric.update(
            _compute_epoch_eval_metrics(
                batch=batch,
                pred_q=loss_dict["pred_q"],
                pred_t=loss_dict["pred_t"],
            )
        )
        if "loss_collision" in loss_dict:
            metric["loss_collision"] = float(loss_dict["loss_collision"].detach().cpu())
        if "loss_bite_tight" in loss_dict:
            metric["loss_bite_tight"] = float(loss_dict["loss_bite_tight"].detach().cpu())
        if "bite_c_pred_mean" in loss_dict:
            metric["bite_c_pred_mean"] = float(loss_dict["bite_c_pred_mean"].detach().cpu())
        if "cross_jaw_contribution" in loss_dict:
            metric["cross_jaw_contribution"] = float(
                loss_dict["cross_jaw_contribution"].detach().cpu()
            )
        for key in (
            "jaw_upper_hidden_norm",
            "jaw_lower_hidden_norm",
            "jaw_token_hidden_norm_mean",
            "jaw_token_hidden_norm_ratio_to_tooth",
        ):
            if key in loss_dict:
                metric[key] = float(loss_dict[key].detach().cpu())
        if "cross_jaw_normal_valid_rate" in loss_dict:
            metric["cross_jaw_normal_valid_rate"] = float(
                loss_dict["cross_jaw_normal_valid_rate"].detach().cpu()
            )
        if "loss_pointwise" in loss_dict:
            metric["loss_pointwise"] = float(loss_dict["loss_pointwise"].detach().cpu())
        for key in (
            "loss_occlusal_projection_overlap",
            "loss_occlusal_distance_uniformity",
            "occlusal_overlap_diff",
            "occlusal_uniformity_diff_mm",
            "loss_paper_l_uni",
            "paper_l_ant",
            "paper_l_ant_center",
            "paper_l_ant_peak",
            "paper_l_ant_axis",
            "paper_l_ant_axis_error_deg",
            "paper_l_pior_var",
            "paper_l_pior_pair_count",
            "paper_l_pior_mask_point_count",
            "paper_l_pior_distance_mean_pred_mm",
            "paper_l_pior_distance_mean_gt_mm",
            "paper_l_pior_distance_mean_abs_diff_mm",
            "paper_l_pior_distance_p90_pred_mm",
            "paper_l_uni_effective_weight",
            "loss_bite_horizontal_vector",
            "bite_horizontal_vector_err_mm_mean",
            "bite_horizontal_vector_err_mm_p90",
            "bite_horizontal_dist_err_mm_mean",
            "bite_horizontal_dist_err_mm_p90",
            "bite_horizontal_pair_count",
            "bite_horizontal_skipped_case_count",
            "loss_asymmetric_shift_progress",
            "asym_shift_progress_err_mm_mean",
            "asym_shift_progress_err_mm_p10",
            "asym_shift_progress_err_mm_p50",
            "asym_shift_progress_err_mm_p90",
            "asym_shift_progress_abs_err_mm_mean",
            "asym_shift_progress_abs_err_mm_p90",
            "asym_shift_under_rate",
            "asym_shift_over_rate",
            "asym_shift_valid_tooth_count",
            "loss_asymmetric_rot_progress",
            "asym_rot_progress_err_deg_mean",
            "asym_rot_progress_err_deg_p10",
            "asym_rot_progress_err_deg_p50",
            "asym_rot_progress_err_deg_p90",
            "asym_rot_progress_abs_err_deg_mean",
            "asym_rot_progress_abs_err_deg_p90",
            "asym_rot_under_rate",
            "asym_rot_over_rate",
            "asym_rot_valid_tooth_count",
        ) + _LOCKED_METRIC_KEYS:
            if key in loss_dict:
                metric[key] = float(loss_dict[key].detach().cpu())
        step_metrics.append(metric)

        non_id_vals = _collect_non_identity_batch_values(
            batch=batch,
            pred_q=loss_dict["pred_q"],
            pred_t=loss_dict["pred_t"],
            shift_threshold_mm=float(train_cfg.task_score_identity_shift_mm_threshold),
            rot_threshold_deg=float(train_cfg.task_score_identity_rot_deg_threshold),
        )
        valid_count_total += int(non_id_vals["total_valid_count"])
        non_id_count_total += int(non_id_vals["non_id_count"])
        if int(non_id_vals["non_id_count"]) > 0:
            non_id_rot_vals.append(non_id_vals["rot_vals"])
            non_id_center_vals.append(non_id_vals["center_vals"])
        cross_jaw_vals = _collect_cross_jaw_validation_values(
            batch=batch,
            pred_q=loss_dict["pred_q"],
            pred_t=loss_dict["pred_t"],
            train_cfg=train_cfg,
        )
        cross_jaw_global_min_vals.extend(cross_jaw_vals["global_min_vals"])
        cross_jaw_topk_mean_vals.extend(cross_jaw_vals["topk_mean_vals"])
        cross_jaw_collision_flags.extend(cross_jaw_vals["collision_flags"])

    out = _aggregate_metrics(step_metrics)
    out.update(_direction_epoch_summary_to_metrics(direction_summary))
    out.update(_target_aug_epoch_summary_to_metrics(target_aug_summary))
    out.update(_locked_aug_epoch_summary_to_metrics(locked_aug_summary))
    if cross_jaw_global_min_vals:
        global_min_t = torch.tensor(cross_jaw_global_min_vals, dtype=torch.float32)
        out["val_cross_jaw_global_min_dist_mm_p10"] = float(
            torch.quantile(global_min_t, 0.10).item()
        )
        out["val_cross_jaw_global_min_dist_mm_mean"] = float(
            global_min_t.mean().item()
        )
    if cross_jaw_topk_mean_vals:
        topk_t = torch.tensor(cross_jaw_topk_mean_vals, dtype=torch.float32)
        out["val_cross_jaw_topk_mean_nn_mm_mean"] = float(topk_t.mean().item())
    if cross_jaw_collision_flags:
        collision_t = torch.tensor(cross_jaw_collision_flags, dtype=torch.float32)
        out["val_inter_arch_collision_rate"] = float(collision_t.mean().item())
        out["val_inter_arch_collision_case_count"] = float(collision_t.sum().item())
        out["val_inter_arch_collision_eval_count"] = float(collision_t.numel())
    out["val_non_id_tooth_count"] = float(non_id_count_total)
    out["val_non_id_tooth_fraction"] = float(
        non_id_count_total / max(valid_count_total, 1)
    )
    if non_id_count_total <= 0:
        return out

    rot_all = torch.cat(non_id_rot_vals, dim=0)
    center_all = torch.cat(non_id_center_vals, dim=0)
    out["val_non_id_rot_err_deg_mean"] = float(rot_all.mean().item())
    out["val_non_id_center_err_mm_mean"] = float(center_all.mean().item())
    out["val_non_id_rot_err_deg_p90"] = float(torch.quantile(rot_all, 0.9).item())
    out["val_non_id_center_err_mm_p90"] = float(
        torch.quantile(center_all, 0.9).item()
    )
    task_score = _compute_task_score_from_metrics(
        metrics={
            "non_id_rot_err_deg_mean": out["val_non_id_rot_err_deg_mean"],
            "non_id_center_err_mm_mean": out["val_non_id_center_err_mm_mean"],
            "non_id_rot_err_deg_p90": out["val_non_id_rot_err_deg_p90"],
            "non_id_center_err_mm_p90": out["val_non_id_center_err_mm_p90"],
        },
        train_cfg=train_cfg,
    )
    if task_score is not None:
        out["val_task_score"] = float(task_score)
    score_2_metrics = {
        "non_id_rot_err_deg_mean": out["val_non_id_rot_err_deg_mean"],
        "non_id_center_err_mm_mean": out["val_non_id_center_err_mm_mean"],
        "non_id_rot_err_deg_p90": out["val_non_id_rot_err_deg_p90"],
        "non_id_center_err_mm_p90": out["val_non_id_center_err_mm_p90"],
    }
    if "val_cross_jaw_global_min_dist_mm_p10" in out:
        score_2_metrics["cross_jaw_global_min_dist_mm_p10"] = out[
            "val_cross_jaw_global_min_dist_mm_p10"
        ]
    if "val_inter_arch_collision_rate" in out:
        score_2_metrics["inter_arch_collision_rate"] = out[
            "val_inter_arch_collision_rate"
        ]
    task_score_2 = _compute_task_score_2_from_metrics(
        metrics=score_2_metrics,
        train_cfg=train_cfg,
    )
    if task_score_2 is not None:
        out["val_task_score_2"] = float(task_score_2)
    score_3_metrics = dict(score_2_metrics)
    for key in (
        "occlusal_overlap_diff",
        "occlusal_uniformity_diff_mm",
        "loss_paper_l_uni",
        "paper_l_ant",
        "paper_l_ant_center",
        "paper_l_ant_peak",
        "paper_l_ant_axis",
        "paper_l_ant_axis_error_deg",
        "paper_l_pior_var",
        "paper_l_pior_pair_count",
        "paper_l_pior_mask_point_count",
        "paper_l_pior_distance_mean_pred_mm",
        "paper_l_pior_distance_mean_gt_mm",
        "paper_l_pior_distance_mean_abs_diff_mm",
        "paper_l_pior_distance_p90_pred_mm",
        "paper_l_uni_effective_weight",
    ):
        if key in out:
            score_3_metrics[key] = out[key]
    task_score_3 = _compute_task_score_3_from_metrics(
        metrics=score_3_metrics,
        train_cfg=train_cfg,
    )
    if task_score_3 is not None:
        out["val_task_score_3"] = float(task_score_3)
    return out


def fit(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, torch.Tensor]],
    val_loader: Optional[Iterable[Mapping[str, torch.Tensor]]],
    train_cfg: TrainingConfig,
    loss_kwargs: Mapping[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    config_snapshot: Optional[Mapping[str, Any]] = None,
    split_case_ids: Optional[Mapping[str, Iterable[str]]] = None,
) -> Dict[str, Any]:
    """
    End-to-end multi-epoch training driver with validation, scheduling and logging.

    Args:
        model: Model instance.
        train_loader: Train dataloader/iterable.
        val_loader: Optional validation dataloader/iterable.
        train_cfg: Training-loop config.
        loss_kwargs: Arguments for `combined_qt_loss`.
        optimizer: Optional externally constructed optimizer.
            If omitted, optimizer is auto-created from `train_cfg`
            (`optimizer_name`, lr, weight decay, and optimizer-specific params).
        scheduler: Optional scheduler. If provided:
            - `ReduceLROnPlateau`: stepped by validation loss
            - otherwise stepped once per epoch
        config_snapshot: Optional full startup config dictionary to persist in run logs.
        split_case_ids: Optional explicit split mapping with keys:
            - `train_case_ids`: iterable of case ids in train split
            - `val_case_ids`: iterable of case ids in validation split
            If provided, values are saved into dedicated `case_split.json`.

    Returns:
        Dictionary with:
        - `history`: epoch-wise metrics
        - `best_val_loss`
        - `best_val_epoch`: epoch where best validation was achieved
        - `best_checkpoint` (path or None)
        - `best_task_score`
        - `best_task_epoch`
        - `best_task_checkpoint` (path or None)
        - `best_task_metrics` (or None)
        - `last_checkpoint` (path or None)
        - `stop_reason`: one of `completed|early_stopping|keyboard_interrupt|exception`
        - `stopped_epoch`: last fully completed epoch
        - `run_dir` (path to file logs)
        - `epoch_metrics_jsonl`
        - `epoch_metrics_csv`
        - `config_snapshot_json`
        - `summary_json`

    Training flow per epoch:
    1. Resolve effective pointwise/bite_tight loss weights (warmup schedule).
    2. Train one epoch (`train_one_epoch`).
    3. Optionally validate (`validate_one_epoch`) by configured period.
    4. Step scheduler (plateau-aware handling).
    5. Save `last` and/or `best` checkpoints according to config.
    6. Log epoch metrics and runtime/system stats through `RunLogger`.

    Notes:
        - `history["val"]` keeps epoch alignment; when validation is skipped for
          an epoch and `val_loader` exists, an empty dict is appended.
        - `best_val_loss` remains `inf` if no validation was ever executed.
    """
    device = torch.device(train_cfg.device)
    if train_cfg.warm_start_from_checkpoint and (optimizer is not None or scheduler is not None):
        raise ValueError("Warm start requires a fresh optimizer and scheduler built by fit")
    warm_start = load_warm_start(train_cfg, model, config_snapshot)
    if warm_start is not None:
        config_snapshot = {**(config_snapshot or {}), "warm_start": warm_start}
    model = model.to(device)
    prepared_resume = load_resume(train_cfg, model, config_snapshot, split_case_ids)
    if optimizer is None:
        optimizer = _build_optimizer(model, train_cfg)
    if scheduler is None:
        scheduler = _build_scheduler(optimizer, train_cfg)
    use_cuda_amp = train_cfg.use_amp and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda_amp)
    if prepared_resume is not None:
        restore_training(prepared_resume, model, optimizer, scheduler, scaler, train_cfg)
    logger = RunLogger(
        train_cfg=train_cfg,
        model=model,
        device=device,
        loss_kwargs=loss_kwargs,
        config_snapshot=config_snapshot,
    )
    if split_case_ids is not None:
        train_case_ids = [str(v) for v in split_case_ids.get("train_case_ids", [])]
        val_case_ids = [str(v) for v in split_case_ids.get("val_case_ids", [])]
        logger.write_case_split(
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            split_source=str(split_case_ids.get("split_source", "internal")),
            data_root=(
                str(split_case_ids.get("data_root"))
                if split_case_ids.get("data_root", None) is not None
                else None
            ),
            case_id_base=str(
                split_case_ids.get("case_id_base", "relative_to_data_root")
            ),
        )

    if optimizer is None:
        optimizer = _build_optimizer(model, train_cfg)
    if scheduler is None:
        scheduler = _build_scheduler(optimizer, train_cfg)
    if scheduler is None:
        print("[train] scheduler=none")
    else:
        print(f"[train] scheduler={scheduler.__class__.__name__}")

    history: MutableMapping[str, list[Dict[str, float]]] = {"train": [], "val": []}
    best_val_loss = float("inf")
    best_val_epoch: Optional[int] = None
    best_ckpt_path: Optional[Path] = None
    best_task_score = float("inf")
    best_task_epoch: Optional[int] = None
    best_task_ckpt_path: Optional[Path] = None
    best_task_metrics: Optional[Dict[str, float]] = None
    best_task_2_score = float("inf")
    best_task_2_epoch: Optional[int] = None
    best_task_2_ckpt_path: Optional[Path] = None
    best_task_2_metrics: Optional[Dict[str, float]] = None
    best_task_3_score = float("inf")
    best_task_3_epoch: Optional[int] = None
    best_task_3_ckpt_path: Optional[Path] = None
    best_task_3_metrics: Optional[Dict[str, float]] = None
    last_ckpt_path: Optional[Path] = None
    use_pointwise = bool(loss_kwargs.get("use_pointwise", False))
    use_bite_tight = bool(loss_kwargs.get("use_bite_tight", False))
    use_paper_l_uni = bool(loss_kwargs.get("use_paper_l_uni", False))
    use_locked_neighbor_collision = bool(
        loss_kwargs.get("use_locked_neighbor_collision", False)
    )
    use_intra_arch_neighbor_contact = bool(
        loss_kwargs.get("use_intra_arch_neighbor_contact", False)
    )
    fit_t0 = time.perf_counter()
    epoch_wall_times_sec: list[float] = []
    early_stopping_wait = 0
    stop_reason = "completed"
    error_message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    unexpected_exc: Optional[Exception] = None
    warned_zero_non_id_task_score = False
    warned_missing_task_score_2 = False
    warned_missing_task_score_3 = False
    warned_locked_embedding_dead = False
    locked_aug_probability_config = 0.0
    if isinstance(config_snapshot, Mapping):
        try:
            locked_aug_probability_config = float(
                ((config_snapshot.get("dataset", {}) or {})).get(
                    "locked_aug_probability", 0.0
                )
            )
        except Exception:
            locked_aug_probability_config = 0.0

    if train_cfg.early_stopping_patience < 1:
        raise ValueError(
            f"early_stopping_patience must be >= 1, got {train_cfg.early_stopping_patience}"
        )
    if use_pointwise and (
        train_cfg.pointwise_target_weight is None
        or float(train_cfg.pointwise_target_weight) <= 0.0
    ):
        raise ValueError(
            "loss.use_pointwise=true requires training.pointwise_target_weight > 0."
        )
    if (not use_pointwise) and (
        train_cfg.pointwise_target_weight is not None
        and float(train_cfg.pointwise_target_weight) > 0.0
    ):
        print(
            "[train] loss.use_pointwise=false -> ignoring training.pointwise_* settings "
            "(effective w_pointwise will stay 0)"
        )
    if use_bite_tight and (
        train_cfg.bite_tight_target_weight is None
        or float(train_cfg.bite_tight_target_weight) <= 0.0
    ):
        raise ValueError(
            "loss.use_bite_tight=true requires training.bite_tight_target_weight > 0."
        )
    if use_paper_l_uni and isinstance(config_snapshot, Mapping):
        dataset_cfg = config_snapshot.get("dataset", {}) or {}
        preprocessing_cfg = config_snapshot.get("preprocessing", {}) or {}
        if (
            str(dataset_cfg.get("source", "raw")).strip().lower() != "precomputed"
            and bool(preprocessing_cfg.get("use_fps", True))
            and bool(preprocessing_cfg.get("random_start_fps", True))
        ):
            warnings.warn(
                "loss.use_paper_l_uni=true with raw stochastic FPS "
                "(preprocessing.random_start_fps=true). The anterior peak index is "
                "consistent inside each forward pass but may refer to slightly different "
                "physical points across epochs. Prefer dataset.source=precomputed or "
                "random_start_fps=false for the most stable L_ant peak term.",
                RuntimeWarning,
                stacklevel=2,
            )
    print(
        "[train] center_jitter: "
        f"enabled={bool(train_cfg.use_center_jitter)} "
        f"sigma_mm={float(train_cfg.center_jitter_sigma_mm):.4f} "
        f"clip_mm={float(train_cfg.center_jitter_clip_mm):.4f} "
        f"p_apply={float(train_cfg.center_jitter_p_apply):.3f} "
        f"exclude_locked={bool(train_cfg.center_jitter_exclude_locked)} "
        "(delta-target correction: target_t <- target_t - eps_norm)"
    )

    journal = CheckpointJournal(logger, config_snapshot, split_case_ids) if train_cfg.save_last else None
    logger.checkpoint_journal = journal
    last_committed_epoch = 0
    if journal is not None:
        if prepared_resume is not None and prepared_resume["legacy"]:
            import numpy as np
            seed = int((config_snapshot or {}).get("runtime", {}).get("seed", 42))
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        journal.initialize(prepared_resume, model, optimizer, scheduler, scaler)
    if prepared_resume is not None:
        committed = journal.latest
        history = committed["history"]
        last_committed_epoch = committed["epoch"]
        early_stopping_wait = committed["early_stopping_wait"]
        best = committed["best_state"]
        best_val_loss, best_val_epoch = best["best"]["score"], best["best"]["epoch"]
        best_task_score, best_task_epoch, best_task_metrics = (best["best_task"][k] for k in ("score", "epoch", "metrics"))
        best_task_2_score, best_task_2_epoch, best_task_2_metrics = (best["best_task_2"][k] for k in ("score", "epoch", "metrics"))
        best_task_3_score, best_task_3_epoch, best_task_3_metrics = (best["best_task_3"][k] for k in ("score", "epoch", "metrics"))
        refs = committed["best_refs"]
        best_ckpt_path = logger.ckpt_dir / "best.pt" if "best" in refs else None
        best_task_ckpt_path = logger.ckpt_dir / "best_task.pt" if "best_task" in refs else None
        best_task_2_ckpt_path = logger.ckpt_dir / "best_task_2.pt" if "best_task_2" in refs else None
        best_task_3_ckpt_path = logger.ckpt_dir / "best_task_3.pt" if "best_task_3" in refs else None
        last_ckpt_path = logger.ckpt_dir / "last.pt"
        restore_rng(committed["rng_state"])
        print(f"[resume] committed_epoch={last_committed_epoch} next_epoch={last_committed_epoch + 1} lr={optimizer.param_groups[0]['lr']:.12g}")

    try:
        for epoch in range(last_committed_epoch + 1, train_cfg.epochs + 1):
            epoch_dataset = getattr(train_loader, "dataset", None)
            if hasattr(epoch_dataset, "set_epoch"):
                epoch_dataset.set_epoch(epoch)
            if train_cfg.early_stopping_enabled and early_stopping_wait >= train_cfg.early_stopping_patience:
                stop_reason = "early_stopping"
                break
            epoch_loss_kwargs = dict(loss_kwargs)
            if use_pointwise:
                epoch_w_pointwise = _resolve_pointwise_weight(
                    epoch=epoch,
                    warmup_start=train_cfg.pointwise_warmup_start,
                    warmup_epochs=train_cfg.pointwise_warmup_epochs,
                    target_weight=train_cfg.pointwise_target_weight,
                )
            else:
                epoch_w_pointwise = 0.0
            epoch_loss_kwargs["w_pointwise"] = epoch_w_pointwise
            if use_bite_tight:
                epoch_w_bite_tight = _resolve_pointwise_weight(
                    epoch=epoch,
                    warmup_start=train_cfg.bite_tight_warmup_start,
                    warmup_epochs=train_cfg.bite_tight_warmup_epochs,
                    target_weight=train_cfg.bite_tight_target_weight,
                )
            else:
                epoch_w_bite_tight = 0.0
            epoch_loss_kwargs["w_bite_tight"] = epoch_w_bite_tight
            if use_locked_neighbor_collision:
                epoch_w_locked_neighbor_collision = _resolve_pointwise_weight(
                    epoch=epoch,
                    warmup_start=train_cfg.locked_neighbor_collision_warmup_start,
                    warmup_epochs=train_cfg.locked_neighbor_collision_warmup_epochs,
                    target_weight=float(
                        loss_kwargs.get("w_locked_neighbor_collision", 0.0)
                    ),
                )
            else:
                epoch_w_locked_neighbor_collision = 0.0
            epoch_loss_kwargs["w_locked_neighbor_collision"] = (
                epoch_w_locked_neighbor_collision
            )
            if use_intra_arch_neighbor_contact:
                epoch_w_intra_arch_neighbor_contact = _resolve_pointwise_weight(
                    epoch=epoch,
                    warmup_start=train_cfg.intra_arch_contact_warmup_start,
                    warmup_epochs=train_cfg.intra_arch_contact_warmup_epochs,
                    target_weight=float(
                        loss_kwargs.get("w_intra_arch_neighbor_contact", 0.0)
                    ),
                )
            else:
                epoch_w_intra_arch_neighbor_contact = 0.0
            epoch_loss_kwargs["w_intra_arch_neighbor_contact"] = (
                epoch_w_intra_arch_neighbor_contact
            )
            if use_paper_l_uni:
                epoch_w_paper_l_uni = _resolve_pointwise_weight(
                    epoch=epoch,
                    warmup_start=int(loss_kwargs.get("paper_l_uni_start_epoch", 20)),
                    warmup_epochs=int(loss_kwargs.get("paper_l_uni_warmup_epochs", 20)),
                    target_weight=float(loss_kwargs.get("w_paper_l_uni", 0.0)),
                )
            else:
                epoch_w_paper_l_uni = 0.0
            epoch_loss_kwargs["w_paper_l_uni"] = epoch_w_paper_l_uni
            asymm_progress_scale = _resolve_asymm_progress_schedule_scale(
                epoch=epoch,
                loss_kwargs=loss_kwargs,
            )
            epoch_loss_kwargs["w_asymmetric_shift_progress"] = (
                float(loss_kwargs.get("w_asymmetric_shift_progress", 0.0))
                * asymm_progress_scale
            )
            epoch_loss_kwargs["w_asymmetric_rot_progress"] = (
                float(loss_kwargs.get("w_asymmetric_rot_progress", 0.0))
                * asymm_progress_scale
            )

            epoch_t0 = time.perf_counter()
            epoch_cpu_t0 = time.process_time()
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    torch.cuda.reset_peak_memory_stats(device)
                except Exception:
                    pass

            train_metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                loss_kwargs=epoch_loss_kwargs,
                scaler=scaler,
                use_amp=train_cfg.use_amp,
                grad_clip_norm=train_cfg.grad_clip_norm,
                log_every_n_steps=train_cfg.log_every_n_steps,
                use_aug_jitter=train_cfg.use_aug_jitter,
                aug_jitter_sigma=train_cfg.aug_jitter_sigma,
                aug_jitter_clip=train_cfg.aug_jitter_clip,
                aug_jitter_p_apply=train_cfg.aug_jitter_p_apply,
                use_center_jitter=train_cfg.use_center_jitter,
                center_jitter_sigma_mm=train_cfg.center_jitter_sigma_mm,
                center_jitter_clip_mm=train_cfg.center_jitter_clip_mm,
                center_jitter_p_apply=train_cfg.center_jitter_p_apply,
                center_jitter_exclude_locked=train_cfg.center_jitter_exclude_locked,
            )
            train_metrics["w_pointwise_effective"] = float(epoch_w_pointwise)
            train_metrics["w_bite_tight_effective"] = float(epoch_w_bite_tight)
            train_metrics["asymm_progress_schedule_scale"] = float(
                asymm_progress_scale
            )
            cross_jaw_stats = _collect_model_cross_jaw_stats(model)
            train_metrics.update(cross_jaw_stats)
            history["train"].append(train_metrics)

            train_msg = (
                f"[epoch {epoch:03d}] train "
                f"loss={train_metrics.get('loss_total', float('nan')):.6f} "
                f"rot={train_metrics.get('loss_rot', float('nan')):.6f} "
                f"trans={train_metrics.get('loss_trans', float('nan')):.6f}"
            )
            if "rot_err_deg_mean" in train_metrics:
                train_msg += f" rot_deg={train_metrics['rot_err_deg_mean']:.2f}"
            if "center_err_mm_mean" in train_metrics:
                train_msg += f" center_mm={train_metrics['center_err_mm_mean']:.3f}"
            if "loss_collision" in train_metrics:
                train_msg += f" col={train_metrics['loss_collision']:.6f}"
            if "loss_bite_tight" in train_metrics:
                train_msg += f" bite={train_metrics['loss_bite_tight']:.6f}"
            if "bite_c_pred_mean" in train_metrics:
                train_msg += f" bite_cpred={train_metrics['bite_c_pred_mean']:.4f}"
            if "bite_c_pred_mean_coverage" in train_metrics:
                train_msg += (
                    f" bite_cov={train_metrics['bite_c_pred_mean_coverage']:.2%}"
                )
            if "loss_pointwise" in train_metrics:
                train_msg += f" pw={train_metrics['loss_pointwise']:.6f}"
            if "cross_jaw_contribution" in train_metrics:
                train_msg += f" cj_contrib={train_metrics['cross_jaw_contribution']:.4f}"
            for key in sorted(cross_jaw_stats.keys()):
                if key.startswith("alpha_gate_"):
                    train_msg += f" {key}={train_metrics[key]:.4f}"
            for key in sorted(cross_jaw_stats.keys()):
                if key.startswith("bias_alpha_"):
                    train_msg += f" {key}={train_metrics[key]:.4f}"
            train_msg += f" w_pointwise={epoch_w_pointwise:.6f}"
            train_msg += f" w_bite={epoch_w_bite_tight:.6f}"
            train_msg += f" mirror={train_metrics.get('mirror_applied_fraction', 0.0):.3f}"
            asymm_schedule_mode = str(
                loss_kwargs.get("asymm_progress_schedule", "constant")
            ).strip().lower()
            if asymm_schedule_mode != "constant":
                train_msg += f" asymm_scale={asymm_progress_scale:.4f}"
            print(train_msg)
            if (
                not warned_locked_embedding_dead
                and epoch >= 30
                and locked_aug_probability_config >= 0.3
                and float(train_metrics.get("locked_embedding_norm", 1.0)) < 0.01
            ):
                print(
                    "[warn] locked_embedding_norm < 0.01 after epoch 30 while "
                    "locked_aug_probability >= 0.3; lock conditioning may not be learning."
                )
                warned_locked_embedding_dead = True
            train_dir_msg = _format_direction_epoch_summary(
                train_metrics, prefix=f"[epoch {epoch:03d}] train"
            )
            if train_dir_msg is not None:
                print(train_dir_msg)

            val_metrics: Optional[Dict[str, float]] = None
            if (
                (val_loader is not None)
                and (train_cfg.validate_every_n_epochs > 0)
                and (epoch % train_cfg.validate_every_n_epochs == 0)
            ):
                val_metrics = validate_one_epoch(
                    model=model,
                    dataloader=val_loader,
                    device=device,
                    loss_kwargs=epoch_loss_kwargs,
                    train_cfg=train_cfg,
                )
                val_metrics["w_pointwise_effective"] = float(epoch_w_pointwise)
                val_metrics["w_bite_tight_effective"] = float(epoch_w_bite_tight)
                val_metrics["asymm_progress_schedule_scale"] = float(
                    asymm_progress_scale
                )
                val_metrics.update(cross_jaw_stats)
                history["val"].append(val_metrics)
                val_msg = (
                    f"[epoch {epoch:03d}] valid "
                    f"loss={val_metrics.get('loss_total', float('nan')):.6f} "
                    f"rot={val_metrics.get('loss_rot', float('nan')):.6f} "
                    f"trans={val_metrics.get('loss_trans', float('nan')):.6f}"
                )
                if "rot_err_deg_mean" in val_metrics:
                    val_msg += f" rot_deg={val_metrics['rot_err_deg_mean']:.2f}"
                if "center_err_mm_mean" in val_metrics:
                    val_msg += f" center_mm={val_metrics['center_err_mm_mean']:.3f}"
                if "loss_collision" in val_metrics:
                    val_msg += f" col={val_metrics['loss_collision']:.6f}"
                if "loss_bite_tight" in val_metrics:
                    val_msg += f" bite={val_metrics['loss_bite_tight']:.6f}"
                if "bite_c_pred_mean" in val_metrics:
                    val_msg += f" bite_cpred={val_metrics['bite_c_pred_mean']:.4f}"
                if "bite_c_pred_mean_coverage" in val_metrics:
                    val_msg += (
                        f" bite_cov={val_metrics['bite_c_pred_mean_coverage']:.2%}"
                    )
                if "loss_pointwise" in val_metrics:
                    val_msg += f" pw={val_metrics['loss_pointwise']:.6f}"
                if "cross_jaw_contribution" in val_metrics:
                    val_msg += f" cj_contrib={val_metrics['cross_jaw_contribution']:.4f}"
                for key in sorted(cross_jaw_stats.keys()):
                    if key.startswith("alpha_gate_"):
                        val_msg += f" {key}={val_metrics[key]:.4f}"
                for key in sorted(cross_jaw_stats.keys()):
                    if key.startswith("bias_alpha_"):
                        val_msg += f" {key}={val_metrics[key]:.4f}"
                if "val_non_id_center_err_mm_mean" in val_metrics:
                    val_msg += (
                        f" non_id_center_mm={val_metrics['val_non_id_center_err_mm_mean']:.3f}"
                    )
                if "val_non_id_rot_err_deg_mean" in val_metrics:
                    val_msg += (
                        f" non_id_rot_deg={val_metrics['val_non_id_rot_err_deg_mean']:.2f}"
                    )
                if "val_non_id_center_err_mm_p90" in val_metrics:
                    val_msg += (
                        f" non_id_center_p90={val_metrics['val_non_id_center_err_mm_p90']:.3f}"
                    )
                if "val_non_id_rot_err_deg_p90" in val_metrics:
                    val_msg += (
                        f" non_id_rot_p90={val_metrics['val_non_id_rot_err_deg_p90']:.2f}"
                    )
                if "val_non_id_tooth_count" in val_metrics:
                    val_msg += (
                        " non_id_count="
                        f"{int(val_metrics['val_non_id_tooth_count'])}"
                    )
                if "val_non_id_tooth_fraction" in val_metrics:
                    val_msg += (
                        f" non_id_frac={val_metrics['val_non_id_tooth_fraction']:.2%}"
                    )
                if "val_task_score" in val_metrics:
                    val_msg += f" task_score={val_metrics['val_task_score']:.6f}"
                if "val_task_score_2" in val_metrics:
                    val_msg += f" task_score_2={val_metrics['val_task_score_2']:.6f}"
                if "val_task_score_3" in val_metrics:
                    val_msg += f" task_score_3={val_metrics['val_task_score_3']:.6f}"
                if "val_cross_jaw_global_min_dist_mm_p10" in val_metrics:
                    val_msg += (
                        " cj_gmin_p10="
                        f"{val_metrics['val_cross_jaw_global_min_dist_mm_p10']:.4f}"
                    )
                if "val_inter_arch_collision_rate" in val_metrics:
                    val_msg += (
                        " inter_coll_rate="
                        f"{val_metrics['val_inter_arch_collision_rate']:.4f}"
                )
                val_msg += f" w_bite={epoch_w_bite_tight:.6f}"
                if asymm_schedule_mode != "constant":
                    val_msg += f" asymm_scale={asymm_progress_scale:.4f}"
                print(val_msg)
                val_dir_msg = _format_direction_epoch_summary(
                    val_metrics, prefix=f"[epoch {epoch:03d}] valid"
                )
                if val_dir_msg is not None:
                    print(val_dir_msg)
            elif val_loader is not None:
                # Keep list lengths aligned with epochs.
                history["val"].append({})

            if scheduler is not None:
                if val_metrics is not None and hasattr(scheduler, "step"):
                    if scheduler.__class__.__name__.lower().startswith(
                        "reducelronplateau"
                    ):
                        scheduler.step(val_metrics["loss_total"])
                    else:
                        scheduler.step()
                elif hasattr(scheduler, "step"):
                    scheduler.step()

            if val_metrics is not None:
                val_loss = val_metrics["loss_total"]
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_epoch = epoch
                    early_stopping_wait = 0
                    if train_cfg.save_best:
                        best_ckpt_path = logger.save_checkpoint(
                            name="best",
                            model=model,
                            optimizer=optimizer,
                            epoch=epoch,
                            best_val_loss=best_val_loss,
                            history=history,
                        )
                else:
                    early_stopping_wait += 1
                    if train_cfg.early_stopping_enabled:
                        print(
                            f"[train] no val_loss_total improvement for "
                            f"{early_stopping_wait}/{train_cfg.early_stopping_patience} validation checks"
                        )

                if bool(train_cfg.save_best_task):
                    val_task_score = val_metrics.get("val_task_score", None)
                    if val_task_score is None:
                        non_id_count = int(
                            float(val_metrics.get("val_non_id_tooth_count", 0.0))
                        )
                        if (non_id_count <= 0) and (not warned_zero_non_id_task_score):
                            warnings.warn(
                                "Validation has zero non-identity teeth for task score. "
                                "best_task checkpoint is skipped for such epochs.",
                                RuntimeWarning,
                            )
                            warned_zero_non_id_task_score = True
                    else:
                        val_task_score_f = float(val_task_score)
                        if val_task_score_f < best_task_score:
                            best_task_score = val_task_score_f
                            best_task_epoch = epoch
                            def _safe_float_metric(key: str) -> float:
                                raw = val_metrics.get(key, float("nan"))
                                try:
                                    return float(raw)
                                except Exception:
                                    return float("nan")

                            best_task_metrics = {
                                "non_id_rot_err_deg_mean": _safe_float_metric(
                                    "val_non_id_rot_err_deg_mean"
                                ),
                                "non_id_center_err_mm_mean": _safe_float_metric(
                                    "val_non_id_center_err_mm_mean"
                                ),
                                "non_id_rot_err_deg_p90": _safe_float_metric(
                                    "val_non_id_rot_err_deg_p90"
                                ),
                                "non_id_center_err_mm_p90": _safe_float_metric(
                                    "val_non_id_center_err_mm_p90"
                                ),
                                "non_id_tooth_count": _safe_float_metric(
                                    "val_non_id_tooth_count"
                                ),
                                "non_id_tooth_fraction": _safe_float_metric(
                                    "val_non_id_tooth_fraction"
                                ),
                            }
                            best_task_ckpt_path = logger.save_checkpoint(
                                name="best_task",
                                model=model,
                                optimizer=optimizer,
                                epoch=epoch,
                                best_val_loss=best_val_loss,
                                history=history,
                            )

                if bool(train_cfg.save_best_task_2):
                    val_task_score_2 = val_metrics.get("val_task_score_2", None)
                    if val_task_score_2 is None:
                        if not warned_missing_task_score_2:
                            warnings.warn(
                                "Validation task_score_2 is unavailable. "
                                "best_task_2 checkpoint is skipped for such epochs.",
                                RuntimeWarning,
                            )
                            warned_missing_task_score_2 = True
                    else:
                        val_task_score_2_f = float(val_task_score_2)
                        if val_task_score_2_f < best_task_2_score:
                            best_task_2_score = val_task_score_2_f
                            best_task_2_epoch = epoch

                            def _safe_float_metric_2(key: str) -> float:
                                raw = val_metrics.get(key, float("nan"))
                                try:
                                    return float(raw)
                                except Exception:
                                    return float("nan")

                            best_task_2_metrics = {
                                "non_id_rot_err_deg_mean": _safe_float_metric_2(
                                    "val_non_id_rot_err_deg_mean"
                                ),
                                "non_id_center_err_mm_mean": _safe_float_metric_2(
                                    "val_non_id_center_err_mm_mean"
                                ),
                                "non_id_rot_err_deg_p90": _safe_float_metric_2(
                                    "val_non_id_rot_err_deg_p90"
                                ),
                                "non_id_center_err_mm_p90": _safe_float_metric_2(
                                    "val_non_id_center_err_mm_p90"
                                ),
                                "cross_jaw_global_min_dist_mm_p10": _safe_float_metric_2(
                                    "val_cross_jaw_global_min_dist_mm_p10"
                                ),
                                "cross_jaw_global_min_dist_mm_mean": _safe_float_metric_2(
                                    "val_cross_jaw_global_min_dist_mm_mean"
                                ),
                                "cross_jaw_topk_mean_nn_mm_mean": _safe_float_metric_2(
                                    "val_cross_jaw_topk_mean_nn_mm_mean"
                                ),
                                "inter_arch_collision_rate": _safe_float_metric_2(
                                    "val_inter_arch_collision_rate"
                                ),
                                "inter_arch_collision_case_count": _safe_float_metric_2(
                                    "val_inter_arch_collision_case_count"
                                ),
                                "inter_arch_collision_eval_count": _safe_float_metric_2(
                                    "val_inter_arch_collision_eval_count"
                                ),
                            }
                            best_task_2_ckpt_path = logger.save_checkpoint(
                                name="best_task_2",
                                model=model,
                                optimizer=optimizer,
                                epoch=epoch,
                                best_val_loss=best_val_loss,
                                history=history,
                            )

                if bool(getattr(train_cfg, "save_best_task_3", False)):
                    val_task_score_3 = val_metrics.get("val_task_score_3", None)
                    if val_task_score_3 is None:
                        if not warned_missing_task_score_3:
                            warnings.warn(
                                "Validation task_score_3 is unavailable. "
                                "best_task_3 checkpoint is skipped for such epochs.",
                                RuntimeWarning,
                            )
                            warned_missing_task_score_3 = True
                    else:
                        val_task_score_3_f = float(val_task_score_3)
                        if val_task_score_3_f < best_task_3_score:
                            best_task_3_score = val_task_score_3_f
                            best_task_3_epoch = epoch

                            def _safe_float_metric_3(key: str) -> float:
                                raw = val_metrics.get(key, float("nan"))
                                try:
                                    return float(raw)
                                except Exception:
                                    return float("nan")

                            best_task_3_metrics = {
                                "non_id_rot_err_deg_mean": _safe_float_metric_3(
                                    "val_non_id_rot_err_deg_mean"
                                ),
                                "non_id_center_err_mm_mean": _safe_float_metric_3(
                                    "val_non_id_center_err_mm_mean"
                                ),
                                "non_id_rot_err_deg_p90": _safe_float_metric_3(
                                    "val_non_id_rot_err_deg_p90"
                                ),
                                "non_id_center_err_mm_p90": _safe_float_metric_3(
                                    "val_non_id_center_err_mm_p90"
                                ),
                                "cross_jaw_global_min_dist_mm_p10": _safe_float_metric_3(
                                    "val_cross_jaw_global_min_dist_mm_p10"
                                ),
                                "inter_arch_collision_rate": _safe_float_metric_3(
                                    "val_inter_arch_collision_rate"
                                ),
                                "occlusal_overlap_diff": _safe_float_metric_3(
                                    "occlusal_overlap_diff"
                                ),
                                "occlusal_uniformity_diff_mm": _safe_float_metric_3(
                                    "occlusal_uniformity_diff_mm"
                                ),
                                "loss_paper_l_uni": _safe_float_metric_3(
                                    "loss_paper_l_uni"
                                ),
                            }
                            best_task_3_ckpt_path = logger.save_checkpoint(
                                name="best_task_3",
                                model=model,
                                optimizer=optimizer,
                                epoch=epoch,
                                best_val_loss=best_val_loss,
                                history=history,
                            )

            epoch_wall_time_sec = time.perf_counter() - epoch_t0
            epoch_wall_times_sec.append(epoch_wall_time_sec)
            epoch_cpu_time_sec = time.process_time() - epoch_cpu_t0
            system_metrics = _build_runtime_metrics(
                device, epoch_wall_time_sec, epoch_cpu_time_sec
            )
            system_metrics["w_pointwise_effective"] = float(epoch_w_pointwise)
            system_metrics["w_bite_tight_effective"] = float(epoch_w_bite_tight)
            system_metrics.update(cross_jaw_stats)
            lr = (
                float(optimizer.param_groups[0]["lr"])
                if len(optimizer.param_groups) > 0
                else float("nan")
            )
            epoch_time_human = logger._format_duration_human(epoch_wall_time_sec)
            print(f"[epoch {epoch:03d}] time={epoch_time_human}")
            if journal is not None:
                journal.commit_epoch(
                    {"epoch": epoch, "timestamp": logger._now_str(), "train": train_metrics,
                     "val": val_metrics or {}, "learning_rate": lr, "system": system_metrics,
                     "time_human": {"epoch_wall_time": epoch_time_human,
                                    "epoch_cpu_time": logger._format_duration_human(epoch_cpu_time_sec)}},
                    model, optimizer, scheduler, scaler,
                )
                last_ckpt_path = logger.ckpt_dir / "last.pt"
            else:
                logger.log_epoch(epoch, train_metrics, val_metrics, lr, system_metrics)
            last_committed_epoch = epoch

            if (
                train_cfg.early_stopping_enabled
                and val_metrics is not None
                and early_stopping_wait >= train_cfg.early_stopping_patience
            ):
                stop_reason = "early_stopping"
                print(
                    f"[train] early stopping triggered at epoch {epoch:03d}: "
                    f"no val_loss_total improvement for {early_stopping_wait} validation checks"
                )
                break
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        print(
            "[train] interrupted by user (KeyboardInterrupt). Writing partial summary..."
        )
    except Exception as exc:
        stop_reason = "exception"
        error_message = repr(exc)
        unexpected_exc = exc
        print(
            f"[train] exception occurred: {error_message}. Writing summary before re-raise..."
        )
    finally:
        if journal is not None:
            # Re-read disk even when a signal arrived immediately after os.replace.
            committed = journal.reload()
            history = committed["history"] if committed else {"train": [], "val": []}
            last_committed_epoch = committed["epoch"] if committed else 0
            if committed:
                best = committed["best_state"]
                best_val_loss, best_val_epoch = best["best"]["score"], best["best"]["epoch"]
                best_task_score, best_task_epoch, best_task_metrics = (best["best_task"][k] for k in ("score", "epoch", "metrics"))
                best_task_2_score, best_task_2_epoch, best_task_2_metrics = (best["best_task_2"][k] for k in ("score", "epoch", "metrics"))
                best_task_3_score, best_task_3_epoch, best_task_3_metrics = (best["best_task_3"][k] for k in ("score", "epoch", "metrics"))
                refs = committed["best_refs"]
                best_ckpt_path = logger.ckpt_dir / "best.pt" if "best" in refs else None
                best_task_ckpt_path = logger.ckpt_dir / "best_task.pt" if "best_task" in refs else None
                best_task_2_ckpt_path = logger.ckpt_dir / "best_task_2.pt" if "best_task_2" in refs else None
                best_task_3_ckpt_path = logger.ckpt_dir / "best_task_3.pt" if "best_task_3" in refs else None
                last_ckpt_path = logger.ckpt_dir / "last.pt"
            else:
                best_val_loss, best_val_epoch = float("inf"), None
                best_task_score = best_task_2_score = best_task_3_score = float("inf")
                best_ckpt_path = best_task_ckpt_path = best_task_2_ckpt_path = best_task_3_ckpt_path = None
                best_task_epoch = best_task_2_epoch = best_task_3_epoch = None
                best_task_metrics = best_task_2_metrics = best_task_3_metrics = None
        total_training_time_sec = time.perf_counter() - fit_t0
        if journal is not None:
            initial_epoch = prepared_resume["payload"]["epoch"] if prepared_resume else 0
            epoch_wall_times_sec = [r.get("system", {}).get("epoch_wall_time_sec", 0.)
                                    for r in (committed or {}).get("epoch_records", [])
                                    if r["epoch"] > initial_epoch]
            logger.resume_metadata = {**getattr(logger, "resume_metadata", {}),
                                      "session_wall_time_sec": total_training_time_sec,
                                      "last_committed_epoch": last_committed_epoch}
        avg_epoch_time_sec = (
            float(sum(epoch_wall_times_sec) / len(epoch_wall_times_sec))
            if len(epoch_wall_times_sec) > 0
            else 0.0
        )
        total_training_time_human = logger._format_duration_human(
            total_training_time_sec
        )
        avg_epoch_time_human = logger._format_duration_human(avg_epoch_time_sec)
        stopped_epoch = last_committed_epoch
        print(
            f"[train] total_time={total_training_time_human} avg_epoch_time={avg_epoch_time_human}"
        )

        logger.write_summary(
            best_val_loss=best_val_loss,
            best_val_epoch=best_val_epoch,
            best_checkpoint=best_ckpt_path,
            best_task_score=best_task_score,
            best_task_epoch=best_task_epoch,
            best_task_checkpoint=best_task_ckpt_path,
            best_task_metrics=best_task_metrics,
            best_task_2_score=best_task_2_score,
            best_task_2_epoch=best_task_2_epoch,
            best_task_2_checkpoint=best_task_2_ckpt_path,
            best_task_2_metrics=best_task_2_metrics,
            best_task_3_score=best_task_3_score,
            best_task_3_epoch=best_task_3_epoch,
            best_task_3_checkpoint=best_task_3_ckpt_path,
            best_task_3_metrics=best_task_3_metrics,
            last_checkpoint=last_ckpt_path,
            history=history,
            start_at=logger.started_at,
            total_training_time_sec=total_training_time_sec,
            avg_epoch_time_sec=avg_epoch_time_sec,
            stop_reason=stop_reason,
            stopped_epoch=stopped_epoch,
            error_message=error_message,
        )
        result = logger.build_result(
            history=history,
            best_val_loss=best_val_loss,
            best_val_epoch=best_val_epoch,
            best_checkpoint=best_ckpt_path,
            best_task_score=best_task_score,
            best_task_epoch=best_task_epoch,
            best_task_checkpoint=best_task_ckpt_path,
            best_task_metrics=best_task_metrics,
            best_task_2_score=best_task_2_score,
            best_task_2_epoch=best_task_2_epoch,
            best_task_2_checkpoint=best_task_2_ckpt_path,
            best_task_2_metrics=best_task_2_metrics,
            best_task_3_score=best_task_3_score,
            best_task_3_epoch=best_task_3_epoch,
            best_task_3_checkpoint=best_task_3_ckpt_path,
            best_task_3_metrics=best_task_3_metrics,
            last_checkpoint=last_ckpt_path,
            start_at=logger.started_at,
            total_training_time_sec=total_training_time_sec,
            avg_epoch_time_sec=avg_epoch_time_sec,
            stop_reason=stop_reason,
            stopped_epoch=stopped_epoch,
            error_message=error_message,
        )

    if unexpected_exc is not None:
        raise unexpected_exc
    if result is None:
        raise RuntimeError("Internal error: missing training result after fit().")
    return result
