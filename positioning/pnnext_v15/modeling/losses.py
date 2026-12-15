from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


def _masked_mean(
    values: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Compute scalar mean of `values` over valid mask positions.

    Args:
        values: Tensor broadcastable to mask shape, typically `(B, T)`.
        mask: Boolean or numeric mask with valid entries marked as 1/True.
        weights: Optional per-element positive weights, broadcastable to
            `values` shape.

    Returns:
        Scalar tensor with average over valid elements.
        If no valid elements exist, denominator is clamped to 1 to avoid NaN.

    Notes:
        This helper is used by all loss terms so missing teeth are handled
        consistently across rotation, translation and pointwise objectives.
    """
    mask_f = mask.to(dtype=values.dtype)
    if weights is not None:
        weights_f = torch.broadcast_to(weights.to(dtype=values.dtype), values.shape)
        mask_f = mask_f * weights_f
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return (values * mask_f).sum() / denom


def _quaternion_apply_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) `v` by normalized WXYZ quaternion(s) `q`."""
    q = F.normalize(q, dim=-1, eps=1e-6)
    q_w = q[..., :1]
    q_xyz = q[..., 1:]
    t = 2.0 * torch.cross(q_xyz, v, dim=-1)
    return v + q_w * t + torch.cross(q_xyz, t, dim=-1)


def _resolve_loss_mask(
    tooth_mask: torch.Tensor, target_tooth_mask: torch.Tensor | None
) -> torch.Tensor:
    """
    Build the final supervision mask used by all loss terms.

    Why this function exists:
    - `tooth_mask` describes teeth available on model input side.
    - `target_tooth_mask` describes teeth that have valid supervision in revision/target.
    - For training stability we supervise only teeth that are valid in BOTH masks.

    This enables the common case:
    - tooth exists in input cloud
    - but is missing in one revision target
    In that case the tooth can still be present in model context, but its loss is excluded.

    Args:
        tooth_mask: Input-side presence mask `(B, T)`.
        target_tooth_mask: Optional target-side supervision mask `(B, T)`.

    Returns:
        Boolean mask `(B, T)` used for loss averaging.
    """
    input_mask = tooth_mask.bool()
    if target_tooth_mask is None:
        return input_mask
    return input_mask & target_tooth_mask.bool()


def quaternion_geodesic_loss(
    pred_q: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Geodesic quaternion loss with missing-tooth masking.

    Per-tooth loss is angular distance in radians:
    `angle = 2 * acos(|<q_pred, q_target>|)`.
    Args:
        pred_q: Predicted quaternions `(B, T, 4)`.
        target_q: Target quaternions `(B, T, 4)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean geodesic loss (scalar).

    Notes:
        Absolute dot product is used because `q` and `-q` represent the same
        rotation and should therefore produce zero angular error.
    """
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1).abs().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle = 2.0 * torch.acos(dot)
    return _masked_mean(angle, tooth_mask, tooth_weights)


def quaternion_cosine_square_loss(
    pred_q: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Cosine-square quaternion loss:
    `loss = 1 - <q_pred, q_tgt>^2`.

    Args:
        pred_q: Predicted quaternions `(B, T, 4)`.
        target_q: Target quaternions `(B, T, 4)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean cosine-square loss (scalar).
    """
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1)
    per_tooth = 1.0 - dot**2
    return _masked_mean(per_tooth, tooth_mask, tooth_weights)


def translation_l1_loss(
    pred_t: torch.Tensor,
    target_t: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    L1 translation loss per tooth with missing-tooth masking.

    Args:
        pred_t: Predicted center deltas `(B, T, 3)`.
        target_t: Target center deltas `(B, T, 3)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean L1 loss over teeth (scalar).
    """
    per_tooth = torch.abs(pred_t - target_t).mean(dim=-1)
    return _masked_mean(per_tooth, tooth_mask, tooth_weights)


def translation_l2_loss(
    pred_t: torch.Tensor,
    target_t: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    L2 translation loss per tooth with missing-tooth masking.

    Args:
        pred_t: Predicted center deltas `(B, T, 3)`.
        target_t: Target center deltas `(B, T, 3)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean Euclidean translation loss over teeth (scalar).

    Notes:
        This is Euclidean norm per tooth, not squared L2.
    """
    per_tooth = torch.sqrt(torch.sum((pred_t - target_t) ** 2, dim=-1) + 1e-8)
    return _masked_mean(per_tooth, tooth_mask, tooth_weights)


def _resolve_social_six_weights(
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None = None,
    social_six_mul: float = 3.0,
    social_six_tooth_ids_upper: Sequence[int] = (6, 7, 8, 9, 10, 11),
    social_six_tooth_ids_lower: Sequence[int] = (22, 23, 24, 25, 26, 27),
    social_six_fallback_to_slots_if_no_labels: bool = True,
) -> torch.Tensor | None:
    """
    Build per-tooth social-six weights tensor `(B, T)`.

    Preferred mode:
    - map by `tooth_label_ids` (anatomical ids).
    Fallback mode:
    - fixed slot ranges `[5:11]` and `[21:27]` (0-based), matching Zadora.
    """
    if float(social_six_mul) <= 1.0:
        return None

    bsz, num_teeth = tooth_mask.shape
    device = tooth_mask.device
    weights = tooth_mask.new_ones((bsz, num_teeth), dtype=torch.float32)
    social_mask = tooth_mask.new_zeros((bsz, num_teeth), dtype=torch.bool)

    used_label_ids = False
    if tooth_label_ids is not None and torch.is_tensor(tooth_label_ids):
        if tooth_label_ids.ndim == 2 and tooth_label_ids.shape == tooth_mask.shape:
            all_ids = list(social_six_tooth_ids_upper) + list(
                social_six_tooth_ids_lower
            )
            if len(all_ids) > 0:
                labels = tooth_label_ids.to(device=device)
                id_tensor = torch.as_tensor(all_ids, dtype=labels.dtype, device=device)
                social_mask = torch.isin(labels, id_tensor)
                used_label_ids = True

    if (not used_label_ids) and bool(social_six_fallback_to_slots_if_no_labels):
        if num_teeth > 5:
            social_mask[:, 5 : min(11, num_teeth)] = True
        if num_teeth > 21:
            social_mask[:, 21 : min(27, num_teeth)] = True

    if not bool(social_mask.any()):
        return None
    weights[social_mask] = float(social_six_mul)
    return weights


def _normalize_weights_mean_one(
    weights: torch.Tensor | None,
    mask: torch.Tensor,
) -> torch.Tensor | None:
    """
    Normalize per-tooth weights so masked mean equals ~1.0.

    Args:
        weights: Optional per-tooth weights `(B, T)`.
        mask: Effective supervision mask `(B, T)`.

    Returns:
        Normalized weights tensor `(B, T)` or `None`.
    """
    if weights is None:
        return None
    w = torch.broadcast_to(weights.to(dtype=torch.float32), mask.shape)
    mask_f = mask.to(dtype=w.dtype)
    denom = torch.clamp(mask_f.sum(), min=1.0)
    mean_w = torch.clamp((w * mask_f).sum() / denom, min=1e-8)
    w = w / mean_w
    # Keep neutral weights outside supervised mask for safety.
    return torch.where(mask.bool(), w, torch.ones_like(w))


def _canonicalize_quaternion_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Normalize WXYZ quaternions and pick the canonical hemisphere (`w >= 0`)."""
    q = F.normalize(q, dim=-1, eps=1e-8)
    sign = torch.where(q[..., :1] < 0.0, -torch.ones_like(q[..., :1]), torch.ones_like(q[..., :1]))
    return q * sign


def _quaternion_log_map_deg(q: torch.Tensor) -> torch.Tensor:
    """
    Stable SO(3) log-map for WXYZ quaternions, returned in degrees.

    The quaternion is canonicalized before the map, so `q` and `-q` produce
    the same rotation vector. For tiny rotations, `rotvec ~= 2 * xyz`.
    """
    q = _canonicalize_quaternion_wxyz(q)
    w = q[..., :1].clamp(min=0.0, max=1.0)
    xyz = q[..., 1:]
    xyz_norm = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(xyz_norm, w)
    scale = torch.where(
        xyz_norm > 1.0e-8,
        angle / xyz_norm.clamp_min(1.0e-8),
        torch.full_like(xyz_norm, 2.0),
    )
    return xyz * scale * (180.0 / math.pi)


def _resolve_asymm_zone_multipliers(
    *,
    mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None,
    anterior_multiplier: float,
    premolar_multiplier: float,
    molar_multiplier: float,
) -> torch.Tensor:
    """
    Build optional anterior/premolar/molar multipliers for asymmetric branches.

    Prefer Reference tooth label ids when available; otherwise fallback to the
    standard upper-then-lower slot groups.
    """
    multipliers = mask.new_ones(mask.shape, dtype=torch.float32)
    if tooth_label_ids is not None and torch.is_tensor(tooth_label_ids) and tooth_label_ids.shape == mask.shape:
        labels = tooth_label_ids.to(device=mask.device)
        zone_ids = {
            "anterior": (7, 8, 9, 10, 11, 12, 23, 24, 25, 26, 27, 28),
            "premolar": (5, 6, 13, 14, 21, 22, 29, 30),
            "molar": (1, 2, 3, 4, 15, 16, 17, 18, 19, 20, 31, 32),
        }
        for ids, value in (
            (zone_ids["anterior"], anterior_multiplier),
            (zone_ids["premolar"], premolar_multiplier),
            (zone_ids["molar"], molar_multiplier),
        ):
            ids_t = torch.as_tensor(ids, dtype=labels.dtype, device=labels.device)
            multipliers = torch.where(
                torch.isin(labels, ids_t),
                multipliers.new_tensor(float(value)),
                multipliers,
            )
        return multipliers

    num_teeth = mask.shape[1]
    if num_teeth > 0:
        # Upper slots: 0..15, lower slots: 16..31 in default slot order.
        for start, end, value in (
            (0, min(4, num_teeth), molar_multiplier),
            (4, min(6, num_teeth), premolar_multiplier),
            (6, min(12, num_teeth), anterior_multiplier),
            (12, min(16, num_teeth), premolar_multiplier),
            (16, min(20, num_teeth), molar_multiplier),
            (20, min(22, num_teeth), premolar_multiplier),
            (22, min(28, num_teeth), anterior_multiplier),
            (28, min(30, num_teeth), premolar_multiplier),
            (30, min(32, num_teeth), molar_multiplier),
        ):
            if start < end:
                multipliers[:, start:end] = float(value)
    return multipliers


def pointwise_mse_loss(
    pred_points: torch.Tensor, target_points: torch.Tensor, tooth_mask: torch.Tensor
) -> torch.Tensor:
    """
    Point-wise MSE loss for per-tooth clouds.

    Args:
        pred_points: Predicted tooth clouds `(B, T, P, 3)`.
        target_points: Target tooth clouds `(B, T, P, 3)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean pointwise MSE over teeth (scalar).

    Notes:
        Points are compared index-wise, so this term is meaningful only when
        source/target clouds share the same point ordering or are synthesized
        from the same input cloud via rigid transforms.
    """
    per_tooth = torch.mean((pred_points - target_points) ** 2, dim=(2, 3))  # (B, T)
    return _masked_mean(per_tooth, tooth_mask)


def _nearest_neighbor_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute one-way nearest-neighbor distances from `a` to `b`.

    Args:
        a: Source point clouds `(B, P, 3)`.
        b: Target point clouds `(B, P, 3)`.
    Returns:
        Distances tensor `(B, P)` where each source point has distance
        to its nearest target point.

    Notes:
        This is a one-way nearest-neighbor distance used by the collision term.
        The collision penalty makes it symmetric by evaluating `a -> b` and
        `b -> a` and averaging the results.
    """
    d = torch.cdist(a, b, p=2)  # (B, P, P)
    return d.min(dim=-1).values


def collision_loss(
    pred_points: torch.Tensor,
    tooth_mask: torch.Tensor,
    margin: float = 0.2,
    max_points_per_tooth: int = 256,
) -> torch.Tensor:
    """
    Intra-arch collision penalty based on nearest-neighbor point distances.

    Assumed tooth slots:
    - 0..15   : upper arch
    - 16..31  : lower arch

    Args:
        pred_points: Predicted final tooth clouds `(B, T, P, 3)`.
        tooth_mask: Tooth presence mask `(B, T)`.
        margin: Safety distance threshold; values below margin are penalized.
        max_points_per_tooth: Optional point cap for faster pairwise distances.

    Returns:
        Scalar collision penalty averaged over valid neighboring tooth pairs.

    Notes:
        The current implementation assumes fixed slot ordering:
        - upper arch slots first
        - lower arch slots second
        and penalizes only adjacent pairs inside each arch.
    """
    bsz, num_teeth, n_points, _ = pred_points.shape
    if num_teeth < 2:
        return pred_points.new_tensor(0.0)

    if (
        max_points_per_tooth is not None
        and max_points_per_tooth > 0
        and n_points > max_points_per_tooth
    ):
        idx = torch.randperm(n_points, device=pred_points.device)[:max_points_per_tooth]
        pts = pred_points[:, :, idx, :]
    else:
        pts = pred_points

    def _arch_loss(start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        arch = pts[:, start:end, :, :]  # (B, A, P, 3)
        arch_mask = tooth_mask[:, start:end]  # (B, A)

        total = pts.new_tensor(0.0)
        pair_count = pts.new_tensor(0.0)

        # Neighbor pairs only: i, i+1 in each arch.
        for i in range((end - start) - 1):
            valid_pair = arch_mask[:, i] & arch_mask[:, i + 1]  # (B,)
            if not valid_pair.any():
                continue

            a = arch[:, i, :, :]  # (B, P, 3)
            c = arch[:, i + 1, :, :]  # (B, P, 3)

            # Symmetric nearest-neighbor distance.
            d_ab = _nearest_neighbor_dist(a, c)
            d_ba = _nearest_neighbor_dist(c, a)
            d_sym = 0.5 * (d_ab + d_ba)  # (B, P)

            pen = F.relu(margin - d_sym) ** 2  # (B, P)
            per_batch = pen.mean(dim=1)  # (B,)
            total = total + per_batch[valid_pair].sum()
            pair_count = pair_count + valid_pair.float().sum()

        return total, pair_count

    upper_total, upper_pairs = _arch_loss(0, min(16, num_teeth))
    lower_total, lower_pairs = _arch_loss(16, min(32, num_teeth))

    total = upper_total + lower_total
    denom = torch.clamp(upper_pairs + lower_pairs, min=1.0)
    return total / denom


def _subsample_pair_clouds(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    max_points_per_tooth: int,
    sampling_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Subsample two aligned point clouds along point axis using shared indices.
    """
    max_points = int(max_points_per_tooth)
    if max_points <= 0:
        return a, b
    num_points = int(a.shape[-2])
    if num_points <= max_points:
        return a, b

    mode = str(sampling_mode).strip().lower()
    if mode == "deterministic_stride":
        step = max(1, int(math.ceil(float(num_points) / float(max_points))))
        idx = torch.arange(0, num_points, step, device=a.device)[:max_points]
    elif mode == "random":
        idx = torch.randperm(num_points, device=a.device)[:max_points]
    else:
        raise ValueError(
            "contact sampling_mode must be one of "
            "deterministic_stride|random, "
            f"got {sampling_mode!r}"
        )
    return a.index_select(-2, idx), b.index_select(-2, idx)


def locked_neighbor_collision_loss(
    *,
    pred_points_world: torch.Tensor,
    target_points_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    locked_teeth_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None = None,
    mode: str = "target_aware",
    margin_mm: float = 0.20,
    eps_mm: float = 0.03,
    c_min_mm: float = 0.02,
    slot_radius: int = 2,
    pair_nn_k: int = 8,
    max_points_per_tooth: int = 128,
    sampling_mode: str = "deterministic_stride",
) -> Dict[str, torch.Tensor]:
    """
    Target-aware same-jaw clearance loss for locked tooth neighbors.

    Valid pairs are unordered, same-jaw pairs where exactly one tooth is locked
    and the other is movable/present. The predicted geometry should already be
    hard-mixed by the caller: locked teeth at identity/fixed-anchor pose and
    movable teeth at raw predicted pose.
    """
    mode_l = str(mode).strip().lower()
    if mode_l not in {"target_aware", "fixed_margin"}:
        raise ValueError(
            "locked_neighbor_collision_mode must be one of "
            "target_aware|fixed_margin, "
            f"got {mode!r}"
        )
    if int(slot_radius) < 1:
        raise ValueError("locked_neighbor_collision_slot_radius must be >= 1")
    if int(pair_nn_k) <= 0:
        raise ValueError("locked_neighbor_collision_pair_nn_k must be > 0")

    zero = pred_points_world.new_tensor(0.0)
    pred_pts, tgt_pts = _subsample_pair_clouds(
        pred_points_world,
        target_points_world,
        max_points_per_tooth=int(max_points_per_tooth),
        sampling_mode=sampling_mode,
    )
    mask = tooth_mask.bool().to(device=pred_pts.device)
    locked = locked_teeth_mask.bool().to(device=pred_pts.device) & mask

    loss_terms: List[torch.Tensor] = []
    clearances: List[torch.Tensor] = []
    target_clearances: List[torch.Tensor] = []
    deltas: List[torch.Tensor] = []

    bsz, num_teeth = int(pred_pts.shape[0]), int(pred_pts.shape[1])
    for b in range(bsz):
        mask_b = mask[b]
        locked_b = locked[b]
        jaw_b = (
            jaw_ids[b].to(device=mask_b.device)
            if jaw_ids is not None and torch.is_tensor(jaw_ids) and jaw_ids.ndim == 2
            else None
        )
        upper_mask, lower_mask = _resolve_cross_jaw_masks(
            tooth_mask=mask_b, jaw_ids=jaw_b
        )
        for arch_mask in (upper_mask, lower_mask):
            slots = torch.nonzero(arch_mask, as_tuple=False).squeeze(-1)
            if int(slots.numel()) < 2:
                continue
            slot_list = [int(v) for v in slots.detach().cpu().tolist()]
            for pos_i, slot_i in enumerate(slot_list):
                for slot_j in slot_list[pos_i + 1 :]:
                    if abs(int(slot_i) - int(slot_j)) > int(slot_radius):
                        continue
                    li = bool(locked_b[slot_i].item())
                    lj = bool(locked_b[slot_j].item())
                    if li == lj:
                        continue
                    locked_slot = slot_i if li else slot_j
                    movable_slot = slot_j if li else slot_i

                    c_pred = _pair_clearance_proxy(
                        pred_pts[b, locked_slot],
                        pred_pts[b, movable_slot],
                        pair_nn_k=int(pair_nn_k),
                    )
                    c_gt = _pair_clearance_proxy(
                        tgt_pts[b, locked_slot],
                        tgt_pts[b, movable_slot],
                        pair_nn_k=int(pair_nn_k),
                    )
                    if mode_l == "target_aware":
                        target_clearance = torch.maximum(
                            c_gt - pred_pts.new_tensor(float(eps_mm)),
                            pred_pts.new_tensor(float(c_min_mm)),
                        )
                    else:
                        target_clearance = pred_pts.new_tensor(float(margin_mm))
                    loss_terms.append(F.relu(target_clearance - c_pred) ** 2)
                    clearances.append(c_pred.detach())
                    target_clearances.append(target_clearance.detach())
                    deltas.append((c_pred - target_clearance).detach())

    if not loss_terms:
        return {
            "loss_locked_neighbor_collision": zero,
            "locked_neighbor_collision_pair_count": zero,
            "locked_neighbor_clearance_mm_mean": zero,
            "locked_neighbor_clearance_mm_p10": zero,
            "locked_neighbor_clearance_mm_min": zero,
            "locked_neighbor_target_clearance_mm_mean": zero,
            "locked_neighbor_target_clearance_mm_p10": zero,
            "locked_neighbor_target_clearance_mm_min": zero,
            "locked_neighbor_clearance_delta_mm_mean": zero,
        }

    clearance_t = torch.stack(clearances)
    target_t = torch.stack(target_clearances)
    delta_t = torch.stack(deltas)
    return {
        "loss_locked_neighbor_collision": torch.stack(loss_terms).mean(),
        "locked_neighbor_collision_pair_count": pred_pts.new_tensor(float(len(loss_terms))),
        "locked_neighbor_clearance_mm_mean": clearance_t.mean(),
        "locked_neighbor_clearance_mm_p10": torch.quantile(clearance_t, 0.10),
        "locked_neighbor_clearance_mm_min": clearance_t.min(),
        "locked_neighbor_target_clearance_mm_mean": target_t.mean(),
        "locked_neighbor_target_clearance_mm_p10": torch.quantile(target_t, 0.10),
        "locked_neighbor_target_clearance_mm_min": target_t.min(),
        "locked_neighbor_clearance_delta_mm_mean": delta_t.mean(),
    }


def _resolve_cross_jaw_masks(
    *, tooth_mask: torch.Tensor, jaw_ids: torch.Tensor | None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Resolve upper/lower masks for cross-jaw pairing.

    Priority:
    1) use `jaw_ids` when available and at least two labels are present;
    2) fallback to slot convention: [0..15] upper, [16..31] lower.
    """
    mask = tooth_mask.bool()
    num_teeth = int(mask.numel())
    if num_teeth == 0:
        empty = torch.zeros_like(mask, dtype=torch.bool)
        return empty, empty

    if (
        jaw_ids is not None
        and torch.is_tensor(jaw_ids)
        and jaw_ids.numel() == num_teeth
    ):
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


def _deterministic_point_subsample(
    points: torch.Tensor, max_points_per_tooth: int
) -> torch.Tensor:
    """
    Deterministically subsample point axis to at most `max_points_per_tooth`.
    """
    if int(max_points_per_tooth) <= 0:
        return points
    num_points = int(points.shape[-2])
    if num_points <= int(max_points_per_tooth):
        return points
    step = max(1, int(math.ceil(float(num_points) / float(max_points_per_tooth))))
    idx = torch.arange(0, num_points, step, device=points.device)[:max_points_per_tooth]
    return points.index_select(-2, idx)


def _pair_clearance_proxy(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    pair_nn_k: int,
) -> torch.Tensor:
    """
    Symmetric nearest-neighbor clearance proxy for one tooth pair.
    """
    d = torch.cdist(a.unsqueeze(0), b.unsqueeze(0), p=2).squeeze(0)  # (P, P)
    d_ab = d.min(dim=-1).values
    d_ba = d.min(dim=0).values
    k = max(1, int(pair_nn_k))
    k = min(k, int(d_ab.numel()), int(d_ba.numel()))
    d_ab_k = torch.topk(d_ab, k=k, largest=False).values
    d_ba_k = torch.topk(d_ba, k=k, largest=False).values
    return 0.5 * (d_ab_k.mean() + d_ba_k.mean())


def _pair_clearance_topk_and_min(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    pair_nn_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return smooth top-k symmetric clearance and strict minimum clearance.

    The smooth value is used for gradients; the strict minimum is kept as a
    more clinically interpretable contact/penetration diagnostic.
    """
    d = torch.cdist(a.unsqueeze(0), b.unsqueeze(0), p=2).squeeze(0)  # (P, P)
    d_ab = d.min(dim=-1).values
    d_ba = d.min(dim=0).values
    k = max(1, int(pair_nn_k))
    k = min(k, int(d_ab.numel()), int(d_ba.numel()))
    d_ab_k = torch.topk(d_ab, k=k, largest=False).values
    d_ba_k = torch.topk(d_ba, k=k, largest=False).values
    return 0.5 * (d_ab_k.mean() + d_ba_k.mean()), d.min()


def _metric_quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    if int(values.numel()) == 0:
        return values.new_tensor(0.0)
    return torch.quantile(values, float(q))


def intra_arch_neighbor_contact_loss(
    *,
    pred_points_world: torch.Tensor,
    target_points_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    locked_teeth_mask: torch.Tensor | None = None,
    jaw_ids: torch.Tensor | None = None,
    mode: str = "target_aware",
    use_close_penalty: bool = True,
    use_open_penalty: bool = False,
    close_weight: float = 1.0,
    open_weight: float = 0.25,
    margin_mm: float = 0.10,
    close_eps_mm: float = 0.03,
    open_eps_mm: float = 0.10,
    c_min_mm: float = 0.02,
    slot_radius: int = 1,
    pair_nn_k: int = 8,
    max_points_per_tooth: int = 128,
    sampling_mode: str = "deterministic_stride",
    include_movable_movable: bool = True,
    include_locked_movable: bool = False,
    include_locked_locked_in_metrics: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Target-aware same-jaw neighbor contact regularizer.

    By default this branch owns movable-movable same-jaw neighbor pairs. The
    existing locked-neighbor collision branch keeps owning locked-movable pairs,
    avoiding double-counted gradients around locked anchors.
    """
    mode_l = str(mode).strip().lower()
    if mode_l not in {"target_aware", "fixed_margin"}:
        raise ValueError(
            "intra_arch_contact_mode must be one of target_aware|fixed_margin, "
            f"got {mode!r}"
        )
    if int(slot_radius) < 1:
        raise ValueError("intra_arch_contact_slot_radius must be >= 1")
    if int(pair_nn_k) <= 0:
        raise ValueError("intra_arch_contact_pair_nn_k must be > 0")

    zero = pred_points_world.new_tensor(0.0)

    def _zero_out() -> Dict[str, torch.Tensor]:
        return {
            "loss_intra_arch_neighbor_contact": zero,
            "loss_intra_arch_contact_close": zero,
            "loss_intra_arch_contact_open": zero,
            "intra_arch_contact_pair_count": zero,
            "intra_arch_contact_metric_pair_count": zero,
            "intra_arch_contact_movable_movable_pair_count": zero,
            "intra_arch_contact_locked_movable_pair_count": zero,
            "intra_arch_contact_locked_locked_metric_pair_count": zero,
            "intra_arch_contact_clearance_topk_mm_mean": zero,
            "intra_arch_contact_clearance_topk_mm_p10": zero,
            "intra_arch_contact_clearance_topk_mm_p05": zero,
            "intra_arch_contact_clearance_topk_mm_p01": zero,
            "intra_arch_contact_clearance_topk_mm_min": zero,
            "intra_arch_contact_clearance_min_mm_mean": zero,
            "intra_arch_contact_clearance_min_mm_p10": zero,
            "intra_arch_contact_clearance_min_mm_p05": zero,
            "intra_arch_contact_clearance_min_mm_p01": zero,
            "intra_arch_contact_clearance_min_mm_min": zero,
            "intra_arch_contact_target_clearance_topk_mm_mean": zero,
            "intra_arch_contact_target_clearance_topk_mm_p10": zero,
            "intra_arch_contact_target_clearance_topk_mm_p05": zero,
            "intra_arch_contact_target_clearance_topk_mm_p01": zero,
            "intra_arch_contact_target_clearance_topk_mm_min": zero,
            "intra_arch_contact_target_clearance_min_mm_mean": zero,
            "intra_arch_contact_target_clearance_min_mm_p10": zero,
            "intra_arch_contact_target_clearance_min_mm_p05": zero,
            "intra_arch_contact_target_clearance_min_mm_p01": zero,
            "intra_arch_contact_target_clearance_min_mm_min": zero,
            "intra_arch_contact_delta_topk_mm_mean": zero,
            "intra_arch_contact_too_close_rate": zero,
            "intra_arch_contact_too_open_rate": zero,
            "intra_arch_contact_too_close_pair_rate": zero,
            "intra_arch_contact_too_open_pair_rate": zero,
            "intra_arch_all_neighbor_pair_count": zero,
            "intra_arch_all_neighbor_clearance_topk_mm_mean": zero,
            "intra_arch_all_neighbor_clearance_topk_mm_p10": zero,
            "intra_arch_all_neighbor_clearance_topk_mm_p05": zero,
            "intra_arch_all_neighbor_clearance_topk_mm_p01": zero,
            "intra_arch_all_neighbor_clearance_topk_mm_min": zero,
            "intra_arch_all_neighbor_clearance_min_mm_mean": zero,
            "intra_arch_all_neighbor_clearance_min_mm_p10": zero,
            "intra_arch_all_neighbor_clearance_min_mm_p05": zero,
            "intra_arch_all_neighbor_clearance_min_mm_p01": zero,
            "intra_arch_all_neighbor_clearance_min_mm_min": zero,
            "intra_arch_all_neighbor_target_clearance_topk_mm_mean": zero,
            "intra_arch_all_neighbor_target_clearance_topk_mm_p10": zero,
            "intra_arch_all_neighbor_target_clearance_topk_mm_min": zero,
            "intra_arch_all_neighbor_delta_topk_mm_mean": zero,
            "intra_arch_all_neighbor_too_close_rate": zero,
            "intra_arch_all_neighbor_too_open_rate": zero,
            "intra_arch_all_neighbor_too_close_pair_rate": zero,
            "intra_arch_all_neighbor_too_open_pair_rate": zero,
            "intra_arch_contact_movable_movable_clearance_topk_mm_mean": zero,
            "intra_arch_contact_movable_movable_clearance_topk_mm_p10": zero,
            "intra_arch_contact_movable_movable_clearance_topk_mm_min": zero,
            "intra_arch_contact_movable_movable_clearance_min_mm_mean": zero,
            "intra_arch_contact_movable_movable_clearance_min_mm_p10": zero,
            "intra_arch_contact_movable_movable_clearance_min_mm_min": zero,
            "intra_arch_contact_locked_movable_clearance_topk_mm_mean": zero,
            "intra_arch_contact_locked_movable_clearance_topk_mm_p10": zero,
            "intra_arch_contact_locked_movable_clearance_topk_mm_min": zero,
            "intra_arch_contact_locked_movable_clearance_min_mm_mean": zero,
            "intra_arch_contact_locked_movable_clearance_min_mm_p10": zero,
            "intra_arch_contact_locked_movable_clearance_min_mm_min": zero,
            "intra_arch_contact_locked_locked_clearance_topk_mm_mean": zero,
            "intra_arch_contact_locked_locked_clearance_topk_mm_p10": zero,
            "intra_arch_contact_locked_locked_clearance_topk_mm_min": zero,
            "intra_arch_contact_locked_locked_clearance_min_mm_mean": zero,
            "intra_arch_contact_locked_locked_clearance_min_mm_p10": zero,
            "intra_arch_contact_locked_locked_clearance_min_mm_min": zero,
        }

    pred_pts, tgt_pts = _subsample_pair_clouds(
        pred_points_world,
        target_points_world,
        max_points_per_tooth=int(max_points_per_tooth),
        sampling_mode=sampling_mode,
    )
    mask = tooth_mask.bool().to(device=pred_pts.device)
    if locked_teeth_mask is None:
        locked = torch.zeros_like(mask, dtype=torch.bool)
    else:
        locked = locked_teeth_mask.bool().to(device=pred_pts.device) & mask

    total_terms: List[torch.Tensor] = []
    close_terms: List[torch.Tensor] = []
    open_terms: List[torch.Tensor] = []
    clearance_topk: List[torch.Tensor] = []
    clearance_min: List[torch.Tensor] = []
    target_topk: List[torch.Tensor] = []
    target_min: List[torch.Tensor] = []
    delta_topk: List[torch.Tensor] = []
    too_close_flags: List[torch.Tensor] = []
    too_open_flags: List[torch.Tensor] = []
    all_clearance_topk: List[torch.Tensor] = []
    all_clearance_min: List[torch.Tensor] = []
    all_target_topk: List[torch.Tensor] = []
    all_target_min: List[torch.Tensor] = []
    all_delta_topk: List[torch.Tensor] = []
    all_too_close_flags: List[torch.Tensor] = []
    all_too_open_flags: List[torch.Tensor] = []
    mm_topk: List[torch.Tensor] = []
    mm_min: List[torch.Tensor] = []
    lm_topk: List[torch.Tensor] = []
    lm_min: List[torch.Tensor] = []
    ll_topk: List[torch.Tensor] = []
    ll_min: List[torch.Tensor] = []
    movable_movable_count = 0
    locked_movable_count = 0
    locked_locked_metric_count = 0

    bsz, _num_teeth = int(pred_pts.shape[0]), int(pred_pts.shape[1])
    case_has_metric_pair = [False for _ in range(bsz)]
    case_has_too_close = [False for _ in range(bsz)]
    case_has_too_open = [False for _ in range(bsz)]
    case_has_all_pair = [False for _ in range(bsz)]
    case_has_all_too_close = [False for _ in range(bsz)]
    case_has_all_too_open = [False for _ in range(bsz)]
    for b in range(bsz):
        mask_b = mask[b]
        locked_b = locked[b]
        jaw_b = (
            jaw_ids[b].to(device=mask_b.device)
            if jaw_ids is not None and torch.is_tensor(jaw_ids) and jaw_ids.ndim == 2
            else None
        )
        upper_mask, lower_mask = _resolve_cross_jaw_masks(
            tooth_mask=mask_b, jaw_ids=jaw_b
        )
        for arch_mask in (upper_mask, lower_mask):
            slots = torch.nonzero(arch_mask, as_tuple=False).squeeze(-1)
            if int(slots.numel()) < 2:
                continue
            slot_list = [int(v) for v in slots.detach().cpu().tolist()]
            for pos_i, slot_i in enumerate(slot_list):
                for slot_j in slot_list[pos_i + 1 :]:
                    if abs(int(slot_i) - int(slot_j)) > int(slot_radius):
                        continue
                    li = bool(locked_b[slot_i].item())
                    lj = bool(locked_b[slot_j].item())
                    is_locked_locked = li and lj
                    is_locked_movable = li != lj
                    is_movable_movable = (not li) and (not lj)

                    if is_locked_locked and not bool(include_locked_locked_in_metrics):
                        continue

                    c_pred_topk, c_pred_min = _pair_clearance_topk_and_min(
                        pred_pts[b, slot_i],
                        pred_pts[b, slot_j],
                        pair_nn_k=int(pair_nn_k),
                    )
                    c_gt_topk, c_gt_min = _pair_clearance_topk_and_min(
                        tgt_pts[b, slot_i],
                        tgt_pts[b, slot_j],
                        pair_nn_k=int(pair_nn_k),
                    )
                    if mode_l == "target_aware":
                        close_target = torch.maximum(
                            c_gt_topk - pred_pts.new_tensor(float(close_eps_mm)),
                            pred_pts.new_tensor(float(c_min_mm)),
                        )
                        close_target_min = torch.maximum(
                            c_gt_min - pred_pts.new_tensor(float(close_eps_mm)),
                            pred_pts.new_tensor(float(c_min_mm)),
                        )
                        open_target = c_gt_topk + pred_pts.new_tensor(float(open_eps_mm))
                    else:
                        close_target = pred_pts.new_tensor(float(margin_mm))
                        close_target_min = pred_pts.new_tensor(float(margin_mm))
                        open_target = c_gt_topk + pred_pts.new_tensor(float(open_eps_mm))

                    too_close = (c_pred_topk < close_target).detach()
                    too_open = (c_pred_topk > open_target).detach()
                    all_clearance_topk.append(c_pred_topk.detach())
                    all_clearance_min.append(c_pred_min.detach())
                    all_target_topk.append(close_target.detach())
                    all_target_min.append(close_target_min.detach())
                    all_delta_topk.append((c_pred_topk - close_target).detach())
                    all_too_close_flags.append(too_close)
                    all_too_open_flags.append(too_open)
                    case_has_all_pair[b] = True
                    if bool(too_close.item()):
                        case_has_all_too_close[b] = True
                    if bool(too_open.item()):
                        case_has_all_too_open[b] = True

                    if is_locked_locked:
                        locked_locked_metric_count += 1
                        ll_topk.append(c_pred_topk.detach())
                        ll_min.append(c_pred_min.detach())
                        continue
                    if is_locked_movable:
                        locked_movable_count += 1
                        lm_topk.append(c_pred_topk.detach())
                        lm_min.append(c_pred_min.detach())
                    if is_movable_movable:
                        movable_movable_count += 1
                        mm_topk.append(c_pred_topk.detach())
                        mm_min.append(c_pred_min.detach())

                    loss_owned = (
                        (is_movable_movable and bool(include_movable_movable))
                        or (is_locked_movable and bool(include_locked_movable))
                    )
                    if not loss_owned:
                        continue

                    clearance_topk.append(c_pred_topk.detach())
                    clearance_min.append(c_pred_min.detach())
                    target_topk.append(close_target.detach())
                    target_min.append(close_target_min.detach())
                    delta_topk.append((c_pred_topk - close_target).detach())
                    too_close_flags.append(too_close)
                    too_open_flags.append(too_open)
                    case_has_metric_pair[b] = True
                    if bool(too_close.item()):
                        case_has_too_close[b] = True
                    if bool(too_open.item()):
                        case_has_too_open[b] = True

                    close_loss = (
                        F.relu(close_target - c_pred_topk) ** 2
                        if bool(use_close_penalty)
                        else zero
                    )
                    open_loss = (
                        F.relu(c_pred_topk - open_target) ** 2
                        if bool(use_open_penalty)
                        else zero
                    )
                    close_terms.append(close_loss)
                    open_terms.append(open_loss)
                    total_terms.append(
                        float(close_weight) * close_loss + float(open_weight) * open_loss
                    )

    def _typed_stats(
        prefix: str,
        topk_values: List[torch.Tensor],
        min_values: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not topk_values:
            return {
                f"{prefix}_clearance_topk_mm_mean": zero,
                f"{prefix}_clearance_topk_mm_p10": zero,
                f"{prefix}_clearance_topk_mm_min": zero,
                f"{prefix}_clearance_min_mm_mean": zero,
                f"{prefix}_clearance_min_mm_p10": zero,
                f"{prefix}_clearance_min_mm_min": zero,
            }
        topk_t = torch.stack(topk_values)
        min_t = torch.stack(min_values)
        return {
            f"{prefix}_clearance_topk_mm_mean": topk_t.mean(),
            f"{prefix}_clearance_topk_mm_p10": _metric_quantile(topk_t, 0.10),
            f"{prefix}_clearance_topk_mm_min": topk_t.min(),
            f"{prefix}_clearance_min_mm_mean": min_t.mean(),
            f"{prefix}_clearance_min_mm_p10": _metric_quantile(min_t, 0.10),
            f"{prefix}_clearance_min_mm_min": min_t.min(),
        }

    type_stats: Dict[str, torch.Tensor] = {}
    type_stats.update(
        _typed_stats("intra_arch_contact_movable_movable", mm_topk, mm_min)
    )
    type_stats.update(
        _typed_stats("intra_arch_contact_locked_movable", lm_topk, lm_min)
    )
    type_stats.update(
        _typed_stats("intra_arch_contact_locked_locked", ll_topk, ll_min)
    )

    all_stats: Dict[str, torch.Tensor] = {}
    if all_clearance_topk:
        all_topk_t = torch.stack(all_clearance_topk)
        all_min_t = torch.stack(all_clearance_min)
        all_target_topk_t = torch.stack(all_target_topk)
        all_delta_topk_t = torch.stack(all_delta_topk)
        all_close_t = torch.stack(all_too_close_flags).to(dtype=all_topk_t.dtype)
        all_open_t = torch.stack(all_too_open_flags).to(dtype=all_topk_t.dtype)
        all_case_seen_count = max(1, sum(1 for v in case_has_all_pair if v))
        all_stats.update(
            {
                "intra_arch_all_neighbor_pair_count": pred_pts.new_tensor(
                    float(all_topk_t.numel())
                ),
                "intra_arch_all_neighbor_clearance_topk_mm_mean": all_topk_t.mean(),
                "intra_arch_all_neighbor_clearance_topk_mm_p10": _metric_quantile(
                    all_topk_t, 0.10
                ),
                "intra_arch_all_neighbor_clearance_topk_mm_p05": _metric_quantile(
                    all_topk_t, 0.05
                ),
                "intra_arch_all_neighbor_clearance_topk_mm_p01": _metric_quantile(
                    all_topk_t, 0.01
                ),
                "intra_arch_all_neighbor_clearance_topk_mm_min": all_topk_t.min(),
                "intra_arch_all_neighbor_clearance_min_mm_mean": all_min_t.mean(),
                "intra_arch_all_neighbor_clearance_min_mm_p10": _metric_quantile(
                    all_min_t, 0.10
                ),
                "intra_arch_all_neighbor_clearance_min_mm_p05": _metric_quantile(
                    all_min_t, 0.05
                ),
                "intra_arch_all_neighbor_clearance_min_mm_p01": _metric_quantile(
                    all_min_t, 0.01
                ),
                "intra_arch_all_neighbor_clearance_min_mm_min": all_min_t.min(),
                "intra_arch_all_neighbor_target_clearance_topk_mm_mean": (
                    all_target_topk_t.mean()
                ),
                "intra_arch_all_neighbor_target_clearance_topk_mm_p10": (
                    _metric_quantile(all_target_topk_t, 0.10)
                ),
                "intra_arch_all_neighbor_target_clearance_topk_mm_min": (
                    all_target_topk_t.min()
                ),
                "intra_arch_all_neighbor_delta_topk_mm_mean": all_delta_topk_t.mean(),
                "intra_arch_all_neighbor_too_close_rate": all_topk_t.new_tensor(
                    float(sum(1 for v in case_has_all_too_close if v))
                    / float(all_case_seen_count)
                ),
                "intra_arch_all_neighbor_too_open_rate": all_topk_t.new_tensor(
                    float(sum(1 for v in case_has_all_too_open if v))
                    / float(all_case_seen_count)
                ),
                "intra_arch_all_neighbor_too_close_pair_rate": all_close_t.mean(),
                "intra_arch_all_neighbor_too_open_pair_rate": all_open_t.mean(),
            }
        )

    if not clearance_topk:
        out_zero = _zero_out()
        out_zero.update(type_stats)
        out_zero.update(all_stats)
        out_zero["intra_arch_contact_locked_locked_metric_pair_count"] = (
            pred_pts.new_tensor(float(locked_locked_metric_count))
        )
        return out_zero

    clear_topk_t = torch.stack(clearance_topk)
    clear_min_t = torch.stack(clearance_min)
    target_topk_t = torch.stack(target_topk)
    target_min_t = torch.stack(target_min)
    delta_topk_t = torch.stack(delta_topk)
    too_close_t = torch.stack(too_close_flags).to(dtype=clear_topk_t.dtype)
    too_open_t = torch.stack(too_open_flags).to(dtype=clear_topk_t.dtype)
    case_seen_count = max(1, sum(1 for v in case_has_metric_pair if v))
    too_close_case_rate = clear_topk_t.new_tensor(
        float(sum(1 for v in case_has_too_close if v)) / float(case_seen_count)
    )
    too_open_case_rate = clear_topk_t.new_tensor(
        float(sum(1 for v in case_has_too_open if v)) / float(case_seen_count)
    )
    if total_terms:
        loss_total = torch.stack(total_terms).mean()
        loss_close = torch.stack(close_terms).mean() if close_terms else zero
        loss_open = torch.stack(open_terms).mean() if open_terms else zero
    else:
        loss_total = zero
        loss_close = zero
        loss_open = zero

    out = {
        "loss_intra_arch_neighbor_contact": loss_total,
        "loss_intra_arch_contact_close": loss_close,
        "loss_intra_arch_contact_open": loss_open,
        "intra_arch_contact_pair_count": pred_pts.new_tensor(float(len(total_terms))),
        "intra_arch_contact_metric_pair_count": pred_pts.new_tensor(
            float(clear_topk_t.numel())
        ),
        "intra_arch_contact_movable_movable_pair_count": pred_pts.new_tensor(
            float(movable_movable_count)
        ),
        "intra_arch_contact_locked_movable_pair_count": pred_pts.new_tensor(
            float(locked_movable_count)
        ),
        "intra_arch_contact_locked_locked_metric_pair_count": pred_pts.new_tensor(
            float(locked_locked_metric_count)
        ),
        "intra_arch_contact_clearance_topk_mm_mean": clear_topk_t.mean(),
        "intra_arch_contact_clearance_topk_mm_p10": _metric_quantile(clear_topk_t, 0.10),
        "intra_arch_contact_clearance_topk_mm_p05": _metric_quantile(clear_topk_t, 0.05),
        "intra_arch_contact_clearance_topk_mm_p01": _metric_quantile(clear_topk_t, 0.01),
        "intra_arch_contact_clearance_topk_mm_min": clear_topk_t.min(),
        "intra_arch_contact_clearance_min_mm_mean": clear_min_t.mean(),
        "intra_arch_contact_clearance_min_mm_p10": _metric_quantile(clear_min_t, 0.10),
        "intra_arch_contact_clearance_min_mm_p05": _metric_quantile(clear_min_t, 0.05),
        "intra_arch_contact_clearance_min_mm_p01": _metric_quantile(clear_min_t, 0.01),
        "intra_arch_contact_clearance_min_mm_min": clear_min_t.min(),
        "intra_arch_contact_target_clearance_topk_mm_mean": target_topk_t.mean(),
        "intra_arch_contact_target_clearance_topk_mm_p10": _metric_quantile(
            target_topk_t, 0.10
        ),
        "intra_arch_contact_target_clearance_topk_mm_p05": _metric_quantile(
            target_topk_t, 0.05
        ),
        "intra_arch_contact_target_clearance_topk_mm_p01": _metric_quantile(
            target_topk_t, 0.01
        ),
        "intra_arch_contact_target_clearance_topk_mm_min": target_topk_t.min(),
        "intra_arch_contact_target_clearance_min_mm_mean": target_min_t.mean(),
        "intra_arch_contact_target_clearance_min_mm_p10": _metric_quantile(
            target_min_t, 0.10
        ),
        "intra_arch_contact_target_clearance_min_mm_p05": _metric_quantile(
            target_min_t, 0.05
        ),
        "intra_arch_contact_target_clearance_min_mm_p01": _metric_quantile(
            target_min_t, 0.01
        ),
        "intra_arch_contact_target_clearance_min_mm_min": target_min_t.min(),
        "intra_arch_contact_delta_topk_mm_mean": delta_topk_t.mean(),
        "intra_arch_contact_too_close_rate": too_close_case_rate,
        "intra_arch_contact_too_open_rate": too_open_case_rate,
        "intra_arch_contact_too_close_pair_rate": too_close_t.mean(),
        "intra_arch_contact_too_open_pair_rate": too_open_t.mean(),
    }
    out.update(type_stats)
    out.update(all_stats)
    return out


def _build_cross_jaw_candidate_pairs(
    *,
    centers_world: torch.Tensor,
    upper_idx: torch.Tensor,
    lower_idx: torch.Tensor,
    candidate_m: int,
    candidate_mode: str = "nearest_gt",
) -> List[Tuple[int, int]]:
    """
    Build candidate cross-jaw tooth pairs.

    Modes:
    - nearest_gt: symmetric nearest-neighbor candidate union (production mode).
    - all_pairs: full upper-lower Cartesian product (test-only sanity mode).
    """
    mode = str(candidate_mode).strip().lower()
    if mode not in {"nearest_gt", "all_pairs"}:
        raise ValueError(
            f"Unknown candidate_mode: {candidate_mode!r}. Supported: nearest_gt|all_pairs"
        )
    if (int(upper_idx.numel()) == 0) or (int(lower_idx.numel()) == 0):
        return []

    upper_list = [int(v) for v in upper_idx.tolist()]
    lower_list = [int(v) for v in lower_idx.tolist()]
    if mode == "all_pairs":
        return [(u, l) for u in upper_list for l in lower_list]

    m = max(1, int(candidate_m))
    up_centers = centers_world[upper_idx]  # (U, 3)
    lo_centers = centers_world[lower_idx]  # (L, 3)
    d = torch.cdist(up_centers.unsqueeze(0), lo_centers.unsqueeze(0), p=2).squeeze(
        0
    )  # (U, L)
    num_upper, num_lower = d.shape
    pairs: set[Tuple[int, int]] = set()

    take_lower = min(m, int(num_lower))
    for iu in range(int(num_upper)):
        nearest_l = torch.topk(d[iu], k=take_lower, largest=False).indices.tolist()
        for il in nearest_l:
            pairs.add((upper_list[iu], lower_list[int(il)]))

    take_upper = min(m, int(num_upper))
    d_t = d.transpose(0, 1)  # (L, U)
    for il in range(int(num_lower)):
        nearest_u = torch.topk(d_t[il], k=take_upper, largest=False).indices.tolist()
        for iu in nearest_u:
            pairs.add((upper_list[int(iu)], lower_list[il]))

    return sorted(pairs)


def bite_tight_loss(
    *,
    pred_points_world: torch.Tensor,
    target_points_world: torch.Tensor,
    pred_centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None = None,
    bite_eps_mm: float = 0.10,
    bite_c_min_mm: float = 0.10,
    bite_candidate_m: int = 2,
    bite_top_k_pairs: int = 4,
    bite_pair_nn_k: int = 8,
    bite_max_points_per_tooth: int = 128,
    candidate_mode: str = "nearest_gt",
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """
    Cross-jaw bite-tight penalty with GT-fixed candidate pairs.

    Returns:
        Tuple `(loss_bite_tight, bite_c_pred_mean_or_none)`.
        `bite_c_pred_mean_or_none` is present only when positive-violation
        top-k set is non-empty.
    """
    pred_pts = _deterministic_point_subsample(
        pred_points_world, max_points_per_tooth=int(bite_max_points_per_tooth)
    )
    tgt_pts = _deterministic_point_subsample(
        target_points_world, max_points_per_tooth=int(bite_max_points_per_tooth)
    )
    bsz = int(pred_pts.shape[0])
    eps_mm = pred_pts.new_tensor(float(bite_eps_mm))
    c_min_mm = pred_pts.new_tensor(float(bite_c_min_mm))
    top_k_pairs = max(1, int(bite_top_k_pairs))

    selected_penalties: List[torch.Tensor] = []
    selected_c_pred: List[torch.Tensor] = []
    for b in range(bsz):
        mask_i = tooth_mask[b].bool()
        jaw_i = None
        if (
            jaw_ids is not None
            and torch.is_tensor(jaw_ids)
            and jaw_ids.ndim == 2
            and jaw_ids.shape[0] == bsz
        ):
            jaw_i = jaw_ids[b]
        upper_mask, lower_mask = _resolve_cross_jaw_masks(tooth_mask=mask_i, jaw_ids=jaw_i)
        upper_idx = torch.nonzero(upper_mask, as_tuple=False).squeeze(-1)
        lower_idx = torch.nonzero(lower_mask, as_tuple=False).squeeze(-1)
        if int(upper_idx.numel()) == 0 or int(lower_idx.numel()) == 0:
            continue

        pairs = _build_cross_jaw_candidate_pairs(
            centers_world=target_centers_world[b],
            upper_idx=upper_idx,
            lower_idx=lower_idx,
            candidate_m=int(bite_candidate_m),
            candidate_mode=candidate_mode,
        )
        if len(pairs) == 0:
            continue

        case_penalties: List[torch.Tensor] = []
        case_c_pred: List[torch.Tensor] = []
        for up_slot, lo_slot in pairs:
            c_gt = _pair_clearance_proxy(
                tgt_pts[b, up_slot], tgt_pts[b, lo_slot], pair_nn_k=int(bite_pair_nn_k)
            )
            c_pred = _pair_clearance_proxy(
                pred_pts[b, up_slot], pred_pts[b, lo_slot], pair_nn_k=int(bite_pair_nn_k)
            )
            c_target = torch.maximum(c_gt - eps_mm, c_min_mm)
            violation = c_target - c_pred
            if bool((violation > 0.0).item()):
                case_penalties.append(violation * violation)
                case_c_pred.append(c_pred)

        if len(case_penalties) == 0:
            continue
        case_pen = torch.stack(case_penalties)
        case_c = torch.stack(case_c_pred)
        k = min(top_k_pairs, int(case_pen.shape[0]))
        top_idx = torch.topk(case_pen, k=k, largest=True).indices
        selected_penalties.append(case_pen.index_select(0, top_idx))
        selected_c_pred.append(case_c.index_select(0, top_idx))

    if len(selected_penalties) == 0:
        return pred_pts.new_tensor(0.0), None
    penalties_all = torch.cat(selected_penalties, dim=0)
    c_pred_all = torch.cat(selected_c_pred, dim=0)
    return penalties_all.mean(), c_pred_all.mean()


def _target_occlusal_normal(
    *,
    target_q_case: torch.Tensor,
    occlusal_dirs_case: torch.Tensor | None,
    tooth_mask_case: torch.Tensor,
) -> torch.Tensor | None:
    """Resolve a case-level target-frame occlusal normal, or `None` if invalid."""
    if occlusal_dirs_case is None or occlusal_dirs_case.ndim != 2:
        return None
    valid = tooth_mask_case.bool()
    if not bool(valid.any().item()):
        return None
    dirs = occlusal_dirs_case.to(device=target_q_case.device, dtype=target_q_case.dtype)
    q_target = target_q_case.to(device=target_q_case.device, dtype=target_q_case.dtype)
    dirs_target = _quaternion_apply_wxyz(q_target, dirs)
    normal = dirs_target[valid].mean(dim=0)
    norm = torch.linalg.vector_norm(normal)
    if (not bool(torch.isfinite(norm).item())) or float(norm.detach().cpu()) < 1e-6:
        return None
    return normal / norm.clamp_min(1e-6)


def _project_vectors_to_plane(vec: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Remove the component of vector(s) along `normal`."""
    return vec - torch.sum(vec * normal.view(*((1,) * (vec.ndim - 1)), 3), dim=-1, keepdim=True) * normal.view(
        *((1,) * (vec.ndim - 1)), 3
    )


def bite_horizontal_vector_loss(
    *,
    pred_centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None = None,
    occlusal_dirs: torch.Tensor | None = None,
    bite_horizontal_norm_mm: float = 1.0,
    bite_horizontal_candidate_m: int = 2,
    bite_horizontal_target_pair_max_mm: float = 15.0,
) -> Dict[str, torch.Tensor]:
    """
    Relative horizontal bite-registration objective.

    This intentionally compares upper/lower relative vectors, so a common-mode
    shift of both jaws remains invisible to this loss. Common-mode undershoot is
    tracked separately by motion-ratio diagnostics.
    """
    device = pred_centers_world.device
    dtype = pred_centers_world.dtype
    pred_centers = pred_centers_world.to(device=device, dtype=dtype)
    target_centers = target_centers_world.to(device=device, dtype=dtype)
    target_q = target_q.to(device=device, dtype=dtype)
    mask = tooth_mask.bool().to(device=device)
    eps = pred_centers.new_tensor(1e-6)
    norm_mm = max(float(bite_horizontal_norm_mm), 1e-6)
    max_pair_mm = float(bite_horizontal_target_pair_max_mm)

    loss_terms: List[torch.Tensor] = []
    vector_errs: List[torch.Tensor] = []
    dist_errs: List[torch.Tensor] = []
    skipped_cases = 0

    for b in range(int(pred_centers.shape[0])):
        jaw_i = jaw_ids[b] if jaw_ids is not None and jaw_ids.ndim == 2 else None
        upper_mask, lower_mask = _resolve_cross_jaw_masks(tooth_mask=mask[b], jaw_ids=jaw_i)
        upper_idx = torch.nonzero(upper_mask, as_tuple=False).squeeze(-1)
        lower_idx = torch.nonzero(lower_mask, as_tuple=False).squeeze(-1)
        if int(upper_idx.numel()) == 0 or int(lower_idx.numel()) == 0:
            continue

        occ_case = (
            occlusal_dirs[b].to(device=device, dtype=dtype)
            if occlusal_dirs is not None and occlusal_dirs.ndim == 3
            else None
        )
        normal = _target_occlusal_normal(
            target_q_case=target_q[b],
            occlusal_dirs_case=occ_case,
            tooth_mask_case=mask[b],
        )
        if normal is None:
            skipped_cases += 1
            continue

        pairs = _build_cross_jaw_candidate_pairs(
            centers_world=target_centers[b],
            upper_idx=upper_idx,
            lower_idx=lower_idx,
            candidate_m=int(bite_horizontal_candidate_m),
        )
        if len(pairs) == 0:
            continue

        for up_slot, lo_slot in pairs:
            up_slot = int(up_slot)
            lo_slot = int(lo_slot)
            delta_target = target_centers[b, lo_slot] - target_centers[b, up_slot]
            delta_pred = pred_centers[b, lo_slot] - pred_centers[b, up_slot]
            delta_target_h = _project_vectors_to_plane(delta_target, normal)
            delta_pred_h = _project_vectors_to_plane(delta_pred, normal)
            target_dist_h = torch.linalg.vector_norm(delta_target_h)
            if bool((target_dist_h > max_pair_mm).item()):
                continue
            err_vec = delta_pred_h - delta_target_h
            loss_terms.append(
                F.smooth_l1_loss(
                    err_vec / norm_mm,
                    torch.zeros_like(err_vec),
                    reduction="mean",
                )
            )
            vector_errs.append(torch.linalg.vector_norm(err_vec))
            dist_errs.append(
                torch.abs(torch.linalg.vector_norm(delta_pred_h) - target_dist_h)
            )

    zero = pred_centers.new_tensor(0.0)
    if len(loss_terms) == 0:
        return {
            "loss_bite_horizontal_vector": zero,
            "bite_horizontal_vector_err_mm_mean": zero,
            "bite_horizontal_vector_err_mm_p90": zero,
            "bite_horizontal_dist_err_mm_mean": zero,
            "bite_horizontal_dist_err_mm_p90": zero,
            "bite_horizontal_pair_count": pred_centers.new_tensor(0.0),
            "bite_horizontal_skipped_case_count": pred_centers.new_tensor(float(skipped_cases)),
        }

    vec_all = torch.stack(vector_errs)
    dist_all = torch.stack(dist_errs)
    return {
        "loss_bite_horizontal_vector": torch.stack(loss_terms).mean(),
        "bite_horizontal_vector_err_mm_mean": vec_all.detach().mean(),
        "bite_horizontal_vector_err_mm_p90": torch.quantile(vec_all.detach(), 0.90),
        "bite_horizontal_dist_err_mm_mean": dist_all.detach().mean(),
        "bite_horizontal_dist_err_mm_p90": torch.quantile(dist_all.detach(), 0.90),
        "bite_horizontal_pair_count": pred_centers.new_tensor(float(len(loss_terms))),
        "bite_horizontal_skipped_case_count": pred_centers.new_tensor(float(skipped_cases)),
    }


def occlusal_projection_losses(
    *,
    pred_points_world: torch.Tensor,
    target_points_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None = None,
    occlusal_dirs: torch.Tensor | None = None,
    tau_mm: float = 0.07,
    candidate_m: int = 2,
    pair_nn_k: int = 8,
    max_points_per_tooth: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    OCC/STTAlign-inspired occlusal proxy losses.

    Returns `(overlap_loss, uniformity_loss, overlap_abs_diff, uniformity_abs_diff)`.
    The first two are Smooth-L1 reductions suitable for training; the last two
    are detached metric means for logging/task selection.
    """
    pred_pts = _deterministic_point_subsample(
        pred_points_world, max_points_per_tooth=int(max_points_per_tooth)
    )
    tgt_pts = _deterministic_point_subsample(
        target_points_world, max_points_per_tooth=int(max_points_per_tooth)
    )
    tau = pred_pts.new_tensor(float(tau_mm))
    overlap_terms: List[torch.Tensor] = []
    uniformity_terms: List[torch.Tensor] = []
    overlap_abs: List[torch.Tensor] = []
    uniformity_abs: List[torch.Tensor] = []

    for b in range(int(pred_pts.shape[0])):
        mask_i = tooth_mask[b].bool()
        jaw_i = jaw_ids[b] if jaw_ids is not None and jaw_ids.ndim == 2 else None
        upper_mask, lower_mask = _resolve_cross_jaw_masks(tooth_mask=mask_i, jaw_ids=jaw_i)
        upper_idx = torch.nonzero(upper_mask, as_tuple=False).squeeze(-1)
        lower_idx = torch.nonzero(lower_mask, as_tuple=False).squeeze(-1)
        if int(upper_idx.numel()) == 0 or int(lower_idx.numel()) == 0:
            continue
        pairs = _build_cross_jaw_candidate_pairs(
            centers_world=target_centers_world[b],
            upper_idx=upper_idx,
            lower_idx=lower_idx,
            candidate_m=int(candidate_m),
        )
        if len(pairs) == 0:
            continue

        if occlusal_dirs is not None and occlusal_dirs.ndim == 3:
            occ = occlusal_dirs[b][mask_i].to(device=pred_pts.device, dtype=pred_pts.dtype)
            if int(occ.numel()) > 0:
                normal = torch.nn.functional.normalize(occ.mean(dim=0), dim=0, eps=1e-6)
            else:
                normal = pred_pts.new_tensor([0.0, 0.0, 1.0])
        else:
            normal = pred_pts.new_tensor([0.0, 0.0, 1.0])

        def _project(points: torch.Tensor) -> torch.Tensor:
            return points - (points @ normal).unsqueeze(-1) * normal.view(1, 3)

        for up_slot, lo_slot in pairs:
            pred_u = _project(pred_pts[b, int(up_slot)])
            pred_l = _project(pred_pts[b, int(lo_slot)])
            tgt_u = _project(tgt_pts[b, int(up_slot)])
            tgt_l = _project(tgt_pts[b, int(lo_slot)])

            d_pred = torch.cdist(pred_u.unsqueeze(0), pred_l.unsqueeze(0), p=2).squeeze(0)
            d_tgt = torch.cdist(tgt_u.unsqueeze(0), tgt_l.unsqueeze(0), p=2).squeeze(0)
            pred_nn_ul = d_pred.min(dim=-1).values
            pred_nn_lu = d_pred.min(dim=0).values
            tgt_nn_ul = d_tgt.min(dim=-1).values
            tgt_nn_lu = d_tgt.min(dim=0).values

            pred_overlap = 0.5 * (
                (pred_nn_ul <= tau).to(dtype=pred_pts.dtype).mean()
                + (pred_nn_lu <= tau).to(dtype=pred_pts.dtype).mean()
            )
            tgt_overlap = 0.5 * (
                (tgt_nn_ul <= tau).to(dtype=pred_pts.dtype).mean()
                + (tgt_nn_lu <= tau).to(dtype=pred_pts.dtype).mean()
            )
            overlap_delta = pred_overlap - tgt_overlap
            overlap_terms.append(torch.nn.functional.smooth_l1_loss(pred_overlap, tgt_overlap))
            overlap_abs.append(overlap_delta.detach().abs())

            k_ul = max(
                1,
                min(int(pair_nn_k), int(pred_nn_ul.numel()), int(tgt_nn_ul.numel())),
            )
            k_lu = max(
                1,
                min(int(pair_nn_k), int(pred_nn_lu.numel()), int(tgt_nn_lu.numel())),
            )
            pred_uni = 0.5 * (
                torch.topk(pred_nn_ul, k=k_ul, largest=False).values.mean()
                + torch.topk(pred_nn_lu, k=k_lu, largest=False).values.mean()
            )
            tgt_uni = 0.5 * (
                torch.topk(tgt_nn_ul, k=k_ul, largest=False).values.mean()
                + torch.topk(tgt_nn_lu, k=k_lu, largest=False).values.mean()
            )
            uniformity_terms.append(torch.nn.functional.smooth_l1_loss(pred_uni, tgt_uni))
            uniformity_abs.append((pred_uni - tgt_uni).detach().abs())

    zero = pred_pts.new_tensor(0.0)
    if len(overlap_terms) == 0:
        return zero, zero, zero, zero
    return (
        torch.stack(overlap_terms).mean(),
        torch.stack(uniformity_terms).mean(),
        torch.stack(overlap_abs).mean(),
        torch.stack(uniformity_abs).mean(),
    )


def _resolve_label_mask(
    *,
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None,
    selected_ids: Sequence[int],
) -> torch.Tensor:
    labels = tooth_label_ids
    if labels is None or labels.shape != tooth_mask.shape:
        labels = (
            torch.arange(int(tooth_mask.shape[1]), device=tooth_mask.device)
            .unsqueeze(0)
            .expand_as(tooth_mask)
            + 1
        )
    else:
        labels = labels.to(device=tooth_mask.device)
    if len(tuple(selected_ids)) == 0:
        return torch.zeros_like(tooth_mask, dtype=torch.bool)
    id_tensor = torch.as_tensor(
        [int(v) for v in selected_ids], dtype=labels.dtype, device=labels.device
    )
    return tooth_mask.bool() & torch.isin(labels, id_tensor.to(device=tooth_mask.device))


def paper_l_uni_loss(
    *,
    pred_points_world: torch.Tensor,
    target_points_world: torch.Tensor,
    pred_centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None = None,
    tooth_label_ids: torch.Tensor | None = None,
    occlusal_dirs: torch.Tensor | None = None,
    anterior_peak_indices: torch.Tensor | None = None,
    anterior_peak_mask: torch.Tensor | None = None,
    paper_l_uni_w_pior: float = 2.0,
    paper_l_ant_center_weight: float = 1.0,
    paper_l_ant_peak_weight: float = 1.0,
    paper_l_ant_axis_weight: float = 1.0,
    paper_l_ant_center_norm_mm: float = 1.0,
    paper_l_ant_peak_norm_mm: float = 1.0,
    paper_l_pior_var_norm_mm2: float = 0.10,
    paper_l_pior_projection_tau_mm: float = 0.07,
    paper_l_pior_distance_mode: str = "normal_axis",
    paper_l_pior_candidate_m: int = 2,
    paper_l_pior_max_points_per_tooth: int = 128,
    paper_l_ant_tooth_ids_upper: Sequence[int] = (6, 7, 8, 9, 10, 11),
    paper_l_ant_tooth_ids_lower: Sequence[int] = (22, 23, 24, 25, 26, 27),
) -> Dict[str, torch.Tensor]:
    """
    Paper-like uniformity loss: `L_uni = L_ant + w_pior * L_pior`.

    `L_ant` uses fixed per-tooth peak indices computed by the dataset. `L_pior`
    uses target projected contact masks and target-stable opposite-jaw partners,
    then penalizes variance of predicted distances in that contact area.
    """
    device = pred_points_world.device
    dtype = pred_points_world.dtype
    zero = pred_points_world.new_tensor(0.0)
    pred_centers = pred_centers_world.to(device=device, dtype=dtype)
    target_centers = target_centers_world.to(device=device, dtype=dtype)

    ant_ids = tuple(int(v) for v in tuple(paper_l_ant_tooth_ids_upper) + tuple(paper_l_ant_tooth_ids_lower))
    ant_mask = _resolve_label_mask(
        tooth_mask=tooth_mask,
        tooth_label_ids=tooth_label_ids,
        selected_ids=ant_ids,
    ).to(device=device)
    if anterior_peak_indices is not None:
        peak_idx = anterior_peak_indices.to(device=device, dtype=torch.long)
    else:
        peak_idx = torch.full_like(tooth_mask.to(device=device, dtype=torch.long), -1)
    if anterior_peak_mask is not None:
        peak_valid = anterior_peak_mask.to(device=device).bool()
    else:
        peak_valid = peak_idx >= 0
    ant_valid = ant_mask & peak_valid & (peak_idx >= 0)

    ant_center_terms: List[torch.Tensor] = []
    ant_peak_terms: List[torch.Tensor] = []
    ant_axis_terms: List[torch.Tensor] = []
    ant_axis_metric: List[torch.Tensor] = []
    for b in range(int(pred_points_world.shape[0])):
        idx = torch.nonzero(ant_valid[b], as_tuple=False).squeeze(-1)
        for slot_t in idx.tolist():
            slot = int(slot_t)
            pi = int(peak_idx[b, slot].item())
            if pi < 0 or pi >= int(pred_points_world.shape[2]):
                continue
            pred_center = pred_centers[b, slot]
            tgt_center = target_centers[b, slot]
            center_err = torch.linalg.vector_norm(pred_center - tgt_center)
            ant_center_terms.append(
                F.smooth_l1_loss(
                    center_err / float(paper_l_ant_center_norm_mm),
                    center_err.new_zeros(()),
                )
            )

            pred_peak = pred_points_world[b, slot, pi]
            tgt_peak = target_points_world[b, slot, pi]
            peak_err = torch.linalg.vector_norm(pred_peak - tgt_peak)
            ant_peak_terms.append(
                F.smooth_l1_loss(
                    peak_err / float(paper_l_ant_peak_norm_mm),
                    peak_err.new_zeros(()),
                )
            )

            pred_axis = F.normalize(pred_peak - pred_center, dim=0, eps=1e-6)
            tgt_axis = F.normalize(tgt_peak - tgt_center, dim=0, eps=1e-6)
            dot = torch.sum(pred_axis * tgt_axis).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            axis_loss = 1.0 - dot
            ant_axis_terms.append(axis_loss)
            ant_axis_metric.append((torch.acos(dot.detach()) * (180.0 / math.pi)))

    ant_center = torch.stack(ant_center_terms).mean() if ant_center_terms else zero
    ant_peak = torch.stack(ant_peak_terms).mean() if ant_peak_terms else zero
    ant_axis = torch.stack(ant_axis_terms).mean() if ant_axis_terms else zero
    ant_axis_deg = torch.stack(ant_axis_metric).mean() if ant_axis_metric else zero
    l_ant = (
        float(paper_l_ant_center_weight) * ant_center
        + float(paper_l_ant_peak_weight) * ant_peak
        + float(paper_l_ant_axis_weight) * ant_axis
    )

    posterior_mask = tooth_mask.bool().to(device=device) & (~ant_mask.to(device=device))
    distance_mode = str(paper_l_pior_distance_mode).strip().lower()
    if distance_mode not in {"normal_axis", "euclidean_3d", "projected_2d"}:
        raise ValueError(
            "paper_l_pior_distance_mode must be one of "
            "normal_axis|euclidean_3d|projected_2d, "
            f"got {paper_l_pior_distance_mode!r}"
        )
    pred_pts = _deterministic_point_subsample(
        pred_points_world, max_points_per_tooth=int(paper_l_pior_max_points_per_tooth)
    )
    tgt_pts = _deterministic_point_subsample(
        target_points_world, max_points_per_tooth=int(paper_l_pior_max_points_per_tooth)
    )
    tau = pred_pts.new_tensor(float(paper_l_pior_projection_tau_mm))
    var_terms: List[torch.Tensor] = []
    pair_count = 0
    mask_point_count = pred_pts.new_tensor(0.0)
    posterior_pred_distances: List[torch.Tensor] = []
    posterior_tgt_distances: List[torch.Tensor] = []
    for b in range(int(pred_pts.shape[0])):
        jaw_i = jaw_ids[b] if jaw_ids is not None and jaw_ids.ndim == 2 else None
        upper_mask, lower_mask = _resolve_cross_jaw_masks(
            tooth_mask=posterior_mask[b], jaw_ids=jaw_i
        )
        upper_idx = torch.nonzero(upper_mask, as_tuple=False).squeeze(-1)
        lower_idx = torch.nonzero(lower_mask, as_tuple=False).squeeze(-1)
        if int(upper_idx.numel()) == 0 or int(lower_idx.numel()) == 0:
            continue
        pairs = _build_cross_jaw_candidate_pairs(
            centers_world=target_centers[b],
            upper_idx=upper_idx,
            lower_idx=lower_idx,
            candidate_m=int(paper_l_pior_candidate_m),
        )
        if len(pairs) == 0:
            continue
        if occlusal_dirs is not None and occlusal_dirs.ndim == 3:
            occ_mask = tooth_mask[b].bool()
            occ_input = occlusal_dirs[b].to(device=device, dtype=dtype)
            q_target = target_q[b].to(device=device, dtype=dtype)
            occ_target = _quaternion_apply_wxyz(q_target, occ_input)
            occ = occ_target[occ_mask]
            normal = (
                F.normalize(occ.mean(dim=0), dim=0, eps=1e-6)
                if int(occ.numel()) > 0
                else pred_pts.new_tensor([0.0, 0.0, 1.0])
            )
        else:
            normal = pred_pts.new_tensor([0.0, 0.0, 1.0])

        def _project(points: torch.Tensor) -> torch.Tensor:
            return points - (points @ normal).unsqueeze(-1) * normal.view(1, 3)

        for up_slot, lo_slot in pairs:
            up_slot = int(up_slot)
            lo_slot = int(lo_slot)
            pred_u_3d = pred_pts[b, up_slot]
            pred_l_3d = pred_pts[b, lo_slot]
            pred_u = _project(pred_u_3d)
            pred_l = _project(pred_l_3d)
            tgt_u = _project(tgt_pts[b, up_slot])
            tgt_l = _project(tgt_pts[b, lo_slot])
            d_tgt = torch.cdist(tgt_u.unsqueeze(0), tgt_l.unsqueeze(0)).squeeze(0)
            tgt_nn_ul, partner_ul = d_tgt.min(dim=-1)
            tgt_nn_lu, partner_lu = d_tgt.min(dim=0)
            mask_ul = tgt_nn_ul <= tau
            mask_lu = tgt_nn_lu <= tau

            def _partner_distances(
                src_3d: torch.Tensor,
                dst_3d: torch.Tensor,
                src_proj: torch.Tensor,
                dst_proj: torch.Tensor,
                partner: torch.Tensor,
            ) -> torch.Tensor:
                diff_3d = src_3d - dst_3d[partner]
                if distance_mode == "normal_axis":
                    return torch.abs(torch.sum(diff_3d * normal.view(1, 3), dim=-1))
                if distance_mode == "euclidean_3d":
                    return torch.linalg.vector_norm(diff_3d, dim=-1)
                diff_proj = src_proj - dst_proj[partner]
                return torch.linalg.vector_norm(diff_proj, dim=-1)

            dist_ul = _partner_distances(
                pred_u_3d, pred_l_3d, pred_u, pred_l, partner_ul
            )
            dist_lu = _partner_distances(
                pred_l_3d, pred_u_3d, pred_l, pred_u, partner_lu
            )
            tgt_dist_ul = _partner_distances(
                tgt_pts[b, up_slot], tgt_pts[b, lo_slot], tgt_u, tgt_l, partner_ul
            )
            tgt_dist_lu = _partner_distances(
                tgt_pts[b, lo_slot], tgt_pts[b, up_slot], tgt_l, tgt_u, partner_lu
            )
            selected: List[torch.Tensor] = []
            selected_tgt: List[torch.Tensor] = []
            if bool(mask_ul.any().item()):
                selected.append(dist_ul[mask_ul])
                selected_tgt.append(tgt_dist_ul[mask_ul])
            if bool(mask_lu.any().item()):
                selected.append(dist_lu[mask_lu])
                selected_tgt.append(tgt_dist_lu[mask_lu])
            if not selected:
                continue
            distances = torch.cat(selected, dim=0)
            target_distances = torch.cat(selected_tgt, dim=0)
            pair_count += 1
            mask_point_count = mask_point_count + distances.new_tensor(float(distances.numel()))
            posterior_pred_distances.append(distances)
            posterior_tgt_distances.append(target_distances)
            if int(distances.numel()) < 2:
                continue
            var = torch.var(distances, unbiased=False)
            var_terms.append(
                F.smooth_l1_loss(
                    var / float(paper_l_pior_var_norm_mm2),
                    var.new_zeros(()),
                )
            )

    l_pior = torch.stack(var_terms).mean() if var_terms else zero
    if posterior_pred_distances:
        pred_dist_all = torch.cat(posterior_pred_distances, dim=0)
        tgt_dist_all = torch.cat(posterior_tgt_distances, dim=0)
        pred_dist_mean = pred_dist_all.mean()
        tgt_dist_mean = tgt_dist_all.mean()
        dist_mean_abs_diff = torch.abs(pred_dist_mean - tgt_dist_mean)
        pred_dist_p90 = torch.quantile(pred_dist_all, 0.90)
    else:
        pred_dist_mean = zero
        tgt_dist_mean = zero
        dist_mean_abs_diff = zero
        pred_dist_p90 = zero
    l_uni = l_ant + float(paper_l_uni_w_pior) * l_pior
    return {
        "loss_paper_l_uni": l_uni,
        "paper_l_ant": l_ant.detach(),
        "paper_l_ant_center": ant_center.detach(),
        "paper_l_ant_peak": ant_peak.detach(),
        "paper_l_ant_axis": ant_axis.detach(),
        "paper_l_ant_axis_error_deg": ant_axis_deg.detach(),
        "paper_l_pior_var": l_pior.detach(),
        "paper_l_pior_pair_count": pred_points_world.new_tensor(float(pair_count)),
        "paper_l_pior_mask_point_count": mask_point_count.detach(),
        "paper_l_pior_distance_mean_pred_mm": pred_dist_mean.detach(),
        "paper_l_pior_distance_mean_gt_mm": tgt_dist_mean.detach(),
        "paper_l_pior_distance_mean_abs_diff_mm": dist_mean_abs_diff.detach(),
        "paper_l_pior_distance_p90_pred_mm": pred_dist_p90.detach(),
    }


def asymmetric_shift_progress_loss(
    *,
    pred_centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    input_centers_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    target_tooth_mask: torch.Tensor | None = None,
    asymmetric_shift_under_weight: float = 2.0,
    asymmetric_shift_over_weight: float = 1.0,
    asymmetric_shift_norm_mm: float = 1.0,
    asymmetric_shift_min_target_mm: float = 0.5,
    use_asymmetric_zone_multipliers: bool = False,
    asymm_zone_anterior_multiplier: float = 1.3,
    asymm_zone_premolar_multiplier: float = 1.0,
    asymm_zone_molar_multiplier: float = 0.7,
    tooth_label_ids: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Penalize common-mode per-tooth undershoot along the target motion direction.

    This branch works in world-space millimeters. It is intentionally separate
    from the normalized translation loss: it compares the scalar progress along
    the GT shift vector and can weight undershoot more than overshoot.
    """
    effective_mask = _resolve_loss_mask(
        tooth_mask=tooth_mask,
        target_tooth_mask=target_tooth_mask,
    )
    zero = pred_centers_world.new_tensor(0.0)
    norm_mm = max(float(asymmetric_shift_norm_mm), 1e-6)
    min_target_mm = max(float(asymmetric_shift_min_target_mm), 0.0)

    target_shift = target_centers_world - input_centers_world
    pred_shift = pred_centers_world - input_centers_world
    target_progress = torch.linalg.vector_norm(target_shift, dim=-1)
    valid = effective_mask.bool() & (target_progress >= min_target_mm)
    if not bool(valid.any()):
        return {
            "loss_asymmetric_shift_progress": zero,
            "asym_shift_progress_err_mm_mean": zero,
            "asym_shift_progress_err_mm_p10": zero,
            "asym_shift_progress_err_mm_p50": zero,
            "asym_shift_progress_err_mm_p90": zero,
            "asym_shift_progress_abs_err_mm_mean": zero,
            "asym_shift_progress_abs_err_mm_p90": zero,
            "asym_shift_under_rate": zero,
            "asym_shift_over_rate": zero,
            "asym_shift_valid_tooth_count": zero,
        }

    target_dir = target_shift / target_progress.clamp_min(1e-6).unsqueeze(-1)
    pred_progress = (pred_shift * target_dir).sum(dim=-1)
    progress_err = pred_progress - target_progress
    err_valid = progress_err[valid]
    under = err_valid < 0.0
    weights = torch.where(
        under,
        err_valid.new_tensor(float(asymmetric_shift_under_weight)),
        err_valid.new_tensor(float(asymmetric_shift_over_weight)),
    )
    if bool(use_asymmetric_zone_multipliers):
        zone = _resolve_asymm_zone_multipliers(
            mask=effective_mask,
            tooth_label_ids=tooth_label_ids,
            anterior_multiplier=float(asymm_zone_anterior_multiplier),
            premolar_multiplier=float(asymm_zone_premolar_multiplier),
            molar_multiplier=float(asymm_zone_molar_multiplier),
        ).to(device=err_valid.device, dtype=err_valid.dtype)
        weights = weights * zone[valid]
    scaled = err_valid / norm_mm
    per_tooth = F.smooth_l1_loss(
        scaled,
        torch.zeros_like(scaled),
        reduction="none",
    )
    loss = (per_tooth * weights).mean()
    abs_err = err_valid.abs()
    over = err_valid > 0.0

    return {
        "loss_asymmetric_shift_progress": loss,
        "asym_shift_progress_err_mm_mean": err_valid.detach().mean(),
        "asym_shift_progress_err_mm_p10": torch.quantile(err_valid.detach(), 0.10),
        "asym_shift_progress_err_mm_p50": torch.quantile(err_valid.detach(), 0.50),
        "asym_shift_progress_err_mm_p90": torch.quantile(err_valid.detach(), 0.90),
        "asym_shift_progress_abs_err_mm_mean": abs_err.detach().mean(),
        "asym_shift_progress_abs_err_mm_p90": torch.quantile(abs_err.detach(), 0.90),
        "asym_shift_under_rate": under.to(dtype=err_valid.dtype).mean().detach(),
        "asym_shift_over_rate": over.to(dtype=err_valid.dtype).mean().detach(),
        "asym_shift_valid_tooth_count": pred_centers_world.new_tensor(
            float(err_valid.numel())
        ),
    }


def locked_identity_loss(
    *,
    pred_q: torch.Tensor,
    pred_centers_world: torch.Tensor,
    input_centers_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    locked_teeth_mask: torch.Tensor | None,
    locked_identity_trans_norm_mm: float = 1.0,
    locked_identity_rot_norm_deg: float = 5.0,
    locked_identity_trans_weight: float = 1.0,
    locked_identity_rot_weight: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """Dedicated raw-output identity supervision for locked teeth."""
    zero = pred_q.new_tensor(0.0)
    if locked_teeth_mask is None:
        locked = tooth_mask.new_zeros(tooth_mask.shape, dtype=torch.bool)
    else:
        locked = locked_teeth_mask.to(device=tooth_mask.device, dtype=torch.bool)
    valid = tooth_mask.bool() & locked
    if not bool(valid.any()):
        return {
            "loss_locked_identity": zero,
            "locked_identity_center_err_mm_mean": zero,
            "locked_identity_center_err_mm_p90": zero,
            "locked_identity_rot_err_deg_mean": zero,
            "locked_identity_rot_err_deg_p90": zero,
            "locked_valid_tooth_count": zero,
        }

    trans_norm = max(float(locked_identity_trans_norm_mm), 1.0e-6)
    rot_norm = max(float(locked_identity_rot_norm_deg), 1.0e-6)
    center_err = torch.linalg.vector_norm(
        pred_centers_world - input_centers_world, dim=-1
    )
    rot_err = torch.linalg.vector_norm(_quaternion_log_map_deg(pred_q), dim=-1)
    center_valid = center_err[valid]
    rot_valid = rot_err[valid]
    trans_loss = F.smooth_l1_loss(
        center_valid / trans_norm,
        torch.zeros_like(center_valid),
        reduction="mean",
    )
    rot_loss = F.smooth_l1_loss(
        rot_valid / rot_norm,
        torch.zeros_like(rot_valid),
        reduction="mean",
    )
    loss = (
        float(locked_identity_trans_weight) * trans_loss
        + float(locked_identity_rot_weight) * rot_loss
    )
    return {
        "loss_locked_identity": loss,
        "locked_identity_center_err_mm_mean": center_valid.detach().mean(),
        "locked_identity_center_err_mm_p90": torch.quantile(center_valid.detach(), 0.90),
        "locked_identity_rot_err_deg_mean": rot_valid.detach().mean(),
        "locked_identity_rot_err_deg_p90": torch.quantile(rot_valid.detach(), 0.90),
        "locked_valid_tooth_count": pred_q.new_tensor(float(center_valid.numel())),
    }


def asymmetric_rot_progress_loss(
    *,
    pred_q: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    target_tooth_mask: torch.Tensor | None = None,
    asymmetric_rot_under_weight: float = 2.0,
    asymmetric_rot_over_weight: float = 1.0,
    asymmetric_rot_norm_deg: float = 5.0,
    asymmetric_rot_min_target_deg: float = 3.0,
    use_asymmetric_zone_multipliers: bool = False,
    asymm_zone_anterior_multiplier: float = 1.3,
    asymm_zone_premolar_multiplier: float = 1.0,
    asymm_zone_molar_multiplier: float = 0.7,
    tooth_label_ids: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """SO(3) axis-progress anti-undershoot loss in degrees."""
    effective_mask = _resolve_loss_mask(
        tooth_mask=tooth_mask,
        target_tooth_mask=target_tooth_mask,
    )
    zero = pred_q.new_tensor(0.0)
    norm_deg = max(float(asymmetric_rot_norm_deg), 1.0e-6)
    min_target_deg = max(float(asymmetric_rot_min_target_deg), 0.0)

    target_v = _quaternion_log_map_deg(target_q)
    pred_v = _quaternion_log_map_deg(pred_q)
    target_angle = torch.linalg.vector_norm(target_v, dim=-1)
    valid = effective_mask.bool() & (target_angle >= min_target_deg)
    if not bool(valid.any()):
        return {
            "loss_asymmetric_rot_progress": zero,
            "asym_rot_progress_err_deg_mean": zero,
            "asym_rot_progress_err_deg_p10": zero,
            "asym_rot_progress_err_deg_p50": zero,
            "asym_rot_progress_err_deg_p90": zero,
            "asym_rot_progress_abs_err_deg_mean": zero,
            "asym_rot_progress_abs_err_deg_p90": zero,
            "asym_rot_under_rate": zero,
            "asym_rot_over_rate": zero,
            "asym_rot_valid_tooth_count": zero,
        }

    axis = target_v / target_angle.clamp_min(1.0e-6).unsqueeze(-1)
    pred_progress = (pred_v * axis).sum(dim=-1)
    progress_err = pred_progress - target_angle
    err_valid = progress_err[valid]
    undershoot = torch.relu(-err_valid)
    overshoot = torch.relu(err_valid)
    per_tooth = (
        float(asymmetric_rot_under_weight)
        * F.smooth_l1_loss(
            undershoot / norm_deg,
            torch.zeros_like(undershoot),
            reduction="none",
        )
        + float(asymmetric_rot_over_weight)
        * F.smooth_l1_loss(
            overshoot / norm_deg,
            torch.zeros_like(overshoot),
            reduction="none",
        )
    )
    if bool(use_asymmetric_zone_multipliers):
        zone = _resolve_asymm_zone_multipliers(
            mask=effective_mask,
            tooth_label_ids=tooth_label_ids,
            anterior_multiplier=float(asymm_zone_anterior_multiplier),
            premolar_multiplier=float(asymm_zone_premolar_multiplier),
            molar_multiplier=float(asymm_zone_molar_multiplier),
        ).to(device=err_valid.device, dtype=err_valid.dtype)
        per_tooth = per_tooth * zone[valid]
    loss = per_tooth.mean()
    abs_err = err_valid.abs()
    under = err_valid < 0.0
    over = err_valid > 0.0
    return {
        "loss_asymmetric_rot_progress": loss,
        "asym_rot_progress_err_deg_mean": err_valid.detach().mean(),
        "asym_rot_progress_err_deg_p10": torch.quantile(err_valid.detach(), 0.10),
        "asym_rot_progress_err_deg_p50": torch.quantile(err_valid.detach(), 0.50),
        "asym_rot_progress_err_deg_p90": torch.quantile(err_valid.detach(), 0.90),
        "asym_rot_progress_abs_err_deg_mean": abs_err.detach().mean(),
        "asym_rot_progress_abs_err_deg_p90": torch.quantile(abs_err.detach(), 0.90),
        "asym_rot_under_rate": under.to(dtype=err_valid.dtype).mean().detach(),
        "asym_rot_over_rate": over.to(dtype=err_valid.dtype).mean().detach(),
        "asym_rot_valid_tooth_count": pred_q.new_tensor(float(err_valid.numel())),
    }


def combined_qt_loss(
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
    target_q: torch.Tensor,
    target_t: torch.Tensor,
    tooth_mask: torch.Tensor,
    target_tooth_mask: torch.Tensor | None = None,
    w_rot: float = 0.5,
    w_trans: float = 0.5,
    w_collision: float = 0.0,
    w_bite_tight: float = 0.0,
    w_pointwise: float = 0.0,
    trans_mode: str = "l2",
    rot_mode: str = "geodesic",
    pred_points: torch.Tensor | None = None,
    target_points: torch.Tensor | None = None,
    pred_points_bite_collision: torch.Tensor | None = None,
    pred_points_world: torch.Tensor | None = None,
    target_points_world: torch.Tensor | None = None,
    pred_points_world_bite_collision: torch.Tensor | None = None,
    pred_centers_world: torch.Tensor | None = None,
    target_centers_world: torch.Tensor | None = None,
    pred_centers_world_bite_collision: torch.Tensor | None = None,
    input_centers_world: torch.Tensor | None = None,
    jaw_ids: torch.Tensor | None = None,
    occlusal_dirs: torch.Tensor | None = None,
    collision_margin: float = 0.2,
    collision_max_points_per_tooth: int = 256,
    use_locked_neighbor_collision: bool = False,
    w_locked_neighbor_collision: float = 0.0,
    locked_neighbor_collision_mode: str = "target_aware",
    locked_neighbor_collision_margin_mm: float = 0.10,
    locked_neighbor_collision_eps_mm: float = 0.03,
    locked_neighbor_collision_c_min_mm: float = 0.02,
    locked_neighbor_collision_slot_radius: int = 2,
    locked_neighbor_collision_pair_nn_k: int = 8,
    locked_neighbor_collision_max_points_per_tooth: int = 128,
    locked_neighbor_collision_sampling_mode: str = "deterministic_stride",
    use_intra_arch_neighbor_contact: bool = False,
    w_intra_arch_neighbor_contact: float = 0.0,
    intra_arch_contact_mode: str = "target_aware",
    intra_arch_contact_use_close_penalty: bool = True,
    intra_arch_contact_use_open_penalty: bool = False,
    intra_arch_contact_close_weight: float = 1.0,
    intra_arch_contact_open_weight: float = 0.25,
    intra_arch_contact_margin_mm: float = 0.10,
    intra_arch_contact_close_eps_mm: float = 0.03,
    intra_arch_contact_open_eps_mm: float = 0.10,
    intra_arch_contact_c_min_mm: float = 0.02,
    intra_arch_contact_slot_radius: int = 1,
    intra_arch_contact_pair_nn_k: int = 8,
    intra_arch_contact_max_points_per_tooth: int = 128,
    intra_arch_contact_sampling_mode: str = "deterministic_stride",
    intra_arch_contact_include_movable_movable: bool = True,
    intra_arch_contact_include_locked_movable: bool = False,
    intra_arch_contact_include_locked_locked_in_metrics: bool = True,
    use_bite_tight: bool = False,
    bite_eps_mm: float = 0.10,
    bite_c_min_mm: float = 0.10,
    bite_candidate_m: int = 2,
    bite_top_k_pairs: int = 4,
    bite_pair_nn_k: int = 8,
    bite_max_points_per_tooth: int = 128,
    use_bite_horizontal_vector: bool = False,
    w_bite_horizontal_vector: float = 0.0,
    bite_horizontal_norm_mm: float = 1.0,
    bite_horizontal_candidate_m: int = 2,
    bite_horizontal_target_pair_max_mm: float = 15.0,
    use_asymmetric_shift_progress: bool = False,
    w_asymmetric_shift_progress: float = 0.0,
    asymmetric_shift_under_weight: float = 2.0,
    asymmetric_shift_over_weight: float = 1.0,
    asymmetric_shift_norm_mm: float = 1.0,
    asymmetric_shift_min_target_mm: float = 0.5,
    use_asymmetric_rot_progress: bool = False,
    w_asymmetric_rot_progress: float = 0.0,
    asymmetric_rot_under_weight: float = 2.0,
    asymmetric_rot_over_weight: float = 1.0,
    asymmetric_rot_norm_deg: float = 5.0,
    asymmetric_rot_min_target_deg: float = 3.0,
    use_asymmetric_zone_multipliers: bool = False,
    asymm_zone_anterior_multiplier: float = 1.3,
    asymm_zone_premolar_multiplier: float = 1.0,
    asymm_zone_molar_multiplier: float = 0.7,
    locked_teeth_mask: torch.Tensor | None = None,
    locked_supervision_mode: str = "regular",
    use_locked_identity_loss: bool = False,
    w_locked_identity: float = 0.0,
    locked_identity_trans_norm_mm: float = 1.0,
    locked_identity_rot_norm_deg: float = 5.0,
    locked_identity_trans_weight: float = 1.0,
    locked_identity_rot_weight: float = 0.3,
    use_occlusal_projection_overlap: bool = False,
    w_occlusal_projection_overlap: float = 0.0,
    use_occlusal_distance_uniformity: bool = False,
    w_occlusal_distance_uniformity: float = 0.0,
    occlusal_projection_tau_mm: float = 0.07,
    occlusal_candidate_m: int = 2,
    occlusal_pair_nn_k: int = 8,
    occlusal_max_points_per_tooth: int = 128,
    use_paper_l_uni: bool = False,
    w_paper_l_uni: float = 0.0,
    paper_l_uni_w_pior: float = 2.0,
    paper_l_ant_center_weight: float = 1.0,
    paper_l_ant_peak_weight: float = 1.0,
    paper_l_ant_axis_weight: float = 1.0,
    paper_l_ant_center_norm_mm: float = 1.0,
    paper_l_ant_peak_norm_mm: float = 1.0,
    paper_l_pior_var_norm_mm2: float = 0.10,
    paper_l_pior_projection_tau_mm: float = 0.07,
    paper_l_pior_distance_mode: str = "normal_axis",
    paper_l_pior_candidate_m: int = 2,
    paper_l_pior_max_points_per_tooth: int = 128,
    paper_l_ant_tooth_ids_upper: Sequence[int] = (6, 7, 8, 9, 10, 11),
    paper_l_ant_tooth_ids_lower: Sequence[int] = (22, 23, 24, 25, 26, 27),
    anterior_peak_indices: torch.Tensor | None = None,
    anterior_peak_mask: torch.Tensor | None = None,
    tooth_weights_rot: torch.Tensor | None = None,
    tooth_weights_trans: torch.Tensor | None = None,
    use_social_six_weighting: bool = False,
    social_six_mul: float = 3.0,
    social_six_apply_to_rot: bool = True,
    social_six_apply_to_trans: bool = True,
    social_six_tooth_ids_upper: Sequence[int] = (6, 7, 8, 9, 10, 11),
    social_six_tooth_ids_lower: Sequence[int] = (22, 23, 24, 25, 26, 27),
    social_six_fallback_to_slots_if_no_labels: bool = True,
    normalize_effective_term_weights_mean_one: bool = False,
    tooth_label_ids: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute combined masked objective:
    `w_rot * rot + w_trans * trans + w_collision * collision + w_bite_tight * bite + w_pointwise * pointwise`.

    Args:
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted center deltas `(B, T, 3)`.
        target_q: Target quaternions `(B, T, 4)`.
        target_t: Target center deltas `(B, T, 3)`.
        tooth_mask: Input-side presence mask `(B, T)`.
        target_tooth_mask: Optional target-side supervision mask `(B, T)`.
            When provided, effective loss mask is:
            `effective_mask = tooth_mask & target_tooth_mask`.
            This is used to ignore teeth that are missing in revision targets.
        w_rot: Weight for rotation loss.
        w_trans: Weight for translation loss.
        w_collision: Weight for collision loss.
        w_bite_tight: Weight for cross-jaw bite-tight loss.
        w_pointwise: Weight for pointwise loss.
        trans_mode: Translation metric, one of `{"l1", "l2"}`.
        rot_mode: Rotation metric, one of `{"geodesic", "cosine_square"}`.
        pred_points: Optional predicted point clouds `(B, T, P, 3)`.
        target_points: Optional target point clouds `(B, T, P, 3)`.
        pred_points_world: Optional predicted world-space clouds `(B, T, P, 3)`.
        target_points_world: Optional target world-space clouds `(B, T, P, 3)`.
        pred_centers_world: Optional predicted centers `(B, T, 3)` in world-space.
        target_centers_world: Optional target centers `(B, T, 3)` in world-space.
        input_centers_world: Optional input centers `(B, T, 3)` in world-space.
        jaw_ids: Optional jaw ids `(B, T)` used for cross-jaw split.
        collision_margin: Margin for collision penalty.
        collision_max_points_per_tooth: Point cap for collision computation.
        use_locked_neighbor_collision: Enable target-aware same-jaw locked-neighbor branch.
        w_locked_neighbor_collision: Outer weight for locked-neighbor branch.
        use_intra_arch_neighbor_contact: Enable same-jaw neighbor contact branch.
        w_intra_arch_neighbor_contact: Outer weight for same-jaw contact branch.
        use_bite_tight: Enable bite-tight branch.
        bite_eps_mm: Allowed tightening vs GT before penalty starts.
        bite_c_min_mm: Absolute floor for target clearance.
        bite_candidate_m: Candidate nearest-neighbor count per side.
        bite_top_k_pairs: Number of strongest violating pairs per case.
        bite_pair_nn_k: Number of smallest NN distances for pair proxy.
        bite_max_points_per_tooth: Deterministic point cap per tooth for bite proxy.
        use_bite_horizontal_vector: Enable relative horizontal bite-registration
            vector loss. This compares upper/lower pair vectors in the target
            occlusal plane and does not address common-mode jaw undershoot.
        w_bite_horizontal_vector: Weight for the horizontal vector branch.
        bite_horizontal_norm_mm: Normalization scale for per-pair Smooth-L1.
        bite_horizontal_candidate_m: Symmetric nearest target-center pairs per side.
        bite_horizontal_target_pair_max_mm: Ignore target pairs with larger
            projected horizontal distance.
        use_asymmetric_shift_progress: Enable world-mm scalar progress loss.
            This branch directly targets per-tooth undershoot along the GT shift
            direction. It is not a relative upper/lower bite-registration term.
        w_asymmetric_shift_progress: Outer weight for the asymmetric branch.
        asymmetric_shift_norm_mm: Smooth-L1 normalization in millimeters.

    Returns:
        Dictionary of scalar tensors.

        Always present:
        - `loss_total`
        - `loss_rot`
        - `loss_trans`

        Present only when corresponding branch is actually computed:
        - `loss_collision` (requires `w_collision > 0` and `pred_points`)
        - `loss_bite_tight` (requires `use_bite_tight`, `w_bite_tight > 0` and world tensors)
        - `bite_c_pred_mean` (present only when bite positive-violation top-k set is non-empty)
        - `loss_pointwise` (requires `w_pointwise > 0` and both
          `pred_points` and `target_points`)

    Raises:
        ValueError: If `rot_mode` or `trans_mode` has unsupported value.

    Notes:
        Missing optional branches still contribute zero to `loss_total`, but
        their keys are omitted from the returned dictionary.
    """
    # Important behavior for incomplete revision targets:
    # - Keep model input mask as-is for forward pass context.
    # - Use stricter effective mask for supervision only.
    # This prevents penalizing teeth that exist on input but are absent in target revision.
    effective_mask = _resolve_loss_mask(
        tooth_mask=tooth_mask, target_tooth_mask=target_tooth_mask
    )
    locked_mode = str(locked_supervision_mode).strip().lower()
    if locked_mode not in {"regular", "replace_identity"}:
        raise ValueError(
            "locked_supervision_mode must be one of regular|replace_identity, "
            f"got {locked_supervision_mode!r}"
        )
    if locked_teeth_mask is None:
        locked_mask = effective_mask.new_zeros(effective_mask.shape, dtype=torch.bool)
    else:
        locked_mask = locked_teeth_mask.to(
            device=effective_mask.device, dtype=torch.bool
        )
    locked_valid_mask = effective_mask.bool() & locked_mask
    supervision_mask = (
        effective_mask.bool() & (~locked_mask)
        if locked_mode == "replace_identity"
        else effective_mask.bool()
    )
    movable_valid_count = supervision_mask.to(dtype=pred_q.dtype).sum()
    locked_valid_count = locked_valid_mask.to(dtype=pred_q.dtype).sum()

    rot_weights = tooth_weights_rot
    trans_weights = tooth_weights_trans
    if bool(use_social_six_weighting) and float(social_six_mul) > 1.0:
        social_weights = _resolve_social_six_weights(
            tooth_mask=supervision_mask,
            tooth_label_ids=tooth_label_ids,
            social_six_mul=float(social_six_mul),
            social_six_tooth_ids_upper=social_six_tooth_ids_upper,
            social_six_tooth_ids_lower=social_six_tooth_ids_lower,
            social_six_fallback_to_slots_if_no_labels=bool(
                social_six_fallback_to_slots_if_no_labels
            ),
        )
        if social_weights is not None:
            if bool(social_six_apply_to_rot):
                rot_weights = (
                    social_weights
                    if rot_weights is None
                    else torch.broadcast_to(rot_weights, social_weights.shape)
                    * social_weights
                )
            if bool(social_six_apply_to_trans):
                trans_weights = (
                    social_weights
                    if trans_weights is None
                    else torch.broadcast_to(trans_weights, social_weights.shape)
                    * social_weights
                )

    if bool(normalize_effective_term_weights_mean_one):
        rot_weights = _normalize_weights_mean_one(rot_weights, supervision_mask)
        trans_weights = _normalize_weights_mean_one(trans_weights, supervision_mask)

    if rot_mode == "geodesic":
        rot = quaternion_geodesic_loss(
            pred_q, target_q, supervision_mask, tooth_weights=rot_weights
        )
    elif rot_mode == "cosine_square":
        rot = quaternion_cosine_square_loss(
            pred_q, target_q, supervision_mask, tooth_weights=rot_weights
        )
    else:
        raise ValueError(f"Unknown rot_mode: {rot_mode}")

    if trans_mode == "l1":
        trans = translation_l1_loss(
            pred_t, target_t, supervision_mask, tooth_weights=trans_weights
        )
    elif trans_mode == "l2":
        trans = translation_l2_loss(
            pred_t, target_t, supervision_mask, tooth_weights=trans_weights
        )
    else:
        raise ValueError(f"Unknown trans_mode: {trans_mode}")

    out: Dict[str, torch.Tensor] = {
        "loss_rot": rot,
        "loss_trans": trans,
        "movable_valid_tooth_count": movable_valid_count.detach(),
        "locked_valid_tooth_count": locked_valid_count.detach(),
    }

    pw = rot.new_tensor(0.0)
    if (
        (float(w_pointwise) > 0.0)
        and (pred_points is not None)
        and (target_points is not None)
    ):
        pw = pointwise_mse_loss(pred_points, target_points, supervision_mask)
        out["loss_pointwise"] = pw

    col = rot.new_tensor(0.0)
    collision_points = (
        pred_points_bite_collision
        if pred_points_bite_collision is not None
        else pred_points
    )
    if (float(w_collision) > 0.0) and (collision_points is not None):
        col = collision_loss(
            pred_points=collision_points,
            tooth_mask=effective_mask,
            margin=collision_margin,
            max_points_per_tooth=collision_max_points_per_tooth,
        )
        out["loss_collision"] = col

    locked_neighbor = rot.new_tensor(0.0)
    locked_neighbor_points_world = (
        pred_points_world_bite_collision
        if pred_points_world_bite_collision is not None
        else pred_points_world
    )
    locked_neighbor_should_log = bool(locked_mask.any().item())
    locked_neighbor_enabled = bool(use_locked_neighbor_collision)
    if (
        (locked_neighbor_enabled or locked_neighbor_should_log)
        and locked_neighbor_points_world is not None
        and target_points_world is not None
    ):
        if (
            locked_neighbor_enabled
            and str(locked_neighbor_collision_mode).strip().lower() == "target_aware"
            and locked_mode == "regular"
        ):
            raise ValueError(
                "target_aware locked-neighbor collision requires "
                "locked_supervision_mode=replace_identity. In regular mode locked "
                "target geometry may be non-identity while predicted locked geometry "
                "is hard-mixed to identity."
            )

        def _compute_locked_neighbor() -> Dict[str, torch.Tensor]:
            return locked_neighbor_collision_loss(
                pred_points_world=locked_neighbor_points_world,
                target_points_world=target_points_world,
                tooth_mask=effective_mask,
                locked_teeth_mask=locked_mask,
                jaw_ids=jaw_ids,
                mode=str(locked_neighbor_collision_mode),
                margin_mm=float(locked_neighbor_collision_margin_mm),
                eps_mm=float(locked_neighbor_collision_eps_mm),
                c_min_mm=float(locked_neighbor_collision_c_min_mm),
                slot_radius=int(locked_neighbor_collision_slot_radius),
                pair_nn_k=int(locked_neighbor_collision_pair_nn_k),
                max_points_per_tooth=int(locked_neighbor_collision_max_points_per_tooth),
                sampling_mode=str(locked_neighbor_collision_sampling_mode),
            )

        if locked_neighbor_enabled and float(w_locked_neighbor_collision) > 0.0:
            ln = _compute_locked_neighbor()
        else:
            with torch.no_grad():
                ln = _compute_locked_neighbor()
        locked_neighbor = ln["loss_locked_neighbor_collision"]
        out.update(ln)

    intra_contact = rot.new_tensor(0.0)
    intra_contact_enabled = bool(use_intra_arch_neighbor_contact)
    intra_contact_points_world = (
        pred_points_world_bite_collision
        if pred_points_world_bite_collision is not None
        else pred_points_world
    )
    if (
        intra_contact_enabled
        and intra_contact_points_world is not None
        and target_points_world is not None
    ):

        def _compute_intra_contact() -> Dict[str, torch.Tensor]:
            return intra_arch_neighbor_contact_loss(
                pred_points_world=intra_contact_points_world,
                target_points_world=target_points_world,
                tooth_mask=effective_mask,
                locked_teeth_mask=locked_mask,
                jaw_ids=jaw_ids,
                mode=str(intra_arch_contact_mode),
                use_close_penalty=bool(intra_arch_contact_use_close_penalty),
                use_open_penalty=bool(intra_arch_contact_use_open_penalty),
                close_weight=float(intra_arch_contact_close_weight),
                open_weight=float(intra_arch_contact_open_weight),
                margin_mm=float(intra_arch_contact_margin_mm),
                close_eps_mm=float(intra_arch_contact_close_eps_mm),
                open_eps_mm=float(intra_arch_contact_open_eps_mm),
                c_min_mm=float(intra_arch_contact_c_min_mm),
                slot_radius=int(intra_arch_contact_slot_radius),
                pair_nn_k=int(intra_arch_contact_pair_nn_k),
                max_points_per_tooth=int(intra_arch_contact_max_points_per_tooth),
                sampling_mode=str(intra_arch_contact_sampling_mode),
                include_movable_movable=bool(
                    intra_arch_contact_include_movable_movable
                ),
                include_locked_movable=bool(
                    intra_arch_contact_include_locked_movable
                ),
                include_locked_locked_in_metrics=bool(
                    intra_arch_contact_include_locked_locked_in_metrics
                ),
            )

        if float(w_intra_arch_neighbor_contact) > 0.0:
            intra = _compute_intra_contact()
        else:
            with torch.no_grad():
                intra = _compute_intra_contact()
        intra_contact = intra["loss_intra_arch_neighbor_contact"]
        out.update(intra)

    bite = rot.new_tensor(0.0)
    bite_pred_points_world = (
        pred_points_world_bite_collision
        if pred_points_world_bite_collision is not None
        else pred_points_world
    )
    bite_pred_centers_world = (
        pred_centers_world_bite_collision
        if pred_centers_world_bite_collision is not None
        else pred_centers_world
    )
    if (
        bool(use_bite_tight)
        and float(w_bite_tight) > 0.0
        and (bite_pred_points_world is not None)
        and (target_points_world is not None)
        and (bite_pred_centers_world is not None)
        and (target_centers_world is not None)
    ):
        bite, bite_c_pred_mean = bite_tight_loss(
            pred_points_world=bite_pred_points_world,
            target_points_world=target_points_world,
            pred_centers_world=bite_pred_centers_world,
            target_centers_world=target_centers_world,
            tooth_mask=effective_mask,
            jaw_ids=jaw_ids,
            bite_eps_mm=float(bite_eps_mm),
            bite_c_min_mm=float(bite_c_min_mm),
            bite_candidate_m=int(bite_candidate_m),
            bite_top_k_pairs=int(bite_top_k_pairs),
            bite_pair_nn_k=int(bite_pair_nn_k),
            bite_max_points_per_tooth=int(bite_max_points_per_tooth),
        )
        out["loss_bite_tight"] = bite
        if bite_c_pred_mean is not None:
            out["bite_c_pred_mean"] = bite_c_pred_mean

    bite_horizontal = rot.new_tensor(0.0)
    if bool(use_bite_horizontal_vector):
        if (
            pred_centers_world is not None
            and target_centers_world is not None
            and occlusal_dirs is not None
        ):
            bite_h = bite_horizontal_vector_loss(
                pred_centers_world=pred_centers_world,
                target_centers_world=target_centers_world,
                target_q=target_q,
                tooth_mask=effective_mask,
                jaw_ids=jaw_ids,
                occlusal_dirs=occlusal_dirs,
                bite_horizontal_norm_mm=float(bite_horizontal_norm_mm),
                bite_horizontal_candidate_m=int(bite_horizontal_candidate_m),
                bite_horizontal_target_pair_max_mm=float(
                    bite_horizontal_target_pair_max_mm
                ),
            )
            bite_horizontal = bite_h["loss_bite_horizontal_vector"]
            out.update(bite_h)
        else:
            out["loss_bite_horizontal_vector"] = bite_horizontal
            out["bite_horizontal_vector_err_mm_mean"] = bite_horizontal
            out["bite_horizontal_vector_err_mm_p90"] = bite_horizontal
            out["bite_horizontal_dist_err_mm_mean"] = bite_horizontal
            out["bite_horizontal_dist_err_mm_p90"] = bite_horizontal
            out["bite_horizontal_pair_count"] = bite_horizontal
            out["bite_horizontal_skipped_case_count"] = bite_horizontal

    asymmetric_shift = rot.new_tensor(0.0)
    if bool(use_asymmetric_shift_progress):
        if (
            pred_centers_world is not None
            and target_centers_world is not None
            and input_centers_world is not None
        ):
            asym = asymmetric_shift_progress_loss(
                pred_centers_world=pred_centers_world,
                target_centers_world=target_centers_world,
                input_centers_world=input_centers_world,
                tooth_mask=supervision_mask,
                target_tooth_mask=None,
                asymmetric_shift_under_weight=float(asymmetric_shift_under_weight),
                asymmetric_shift_over_weight=float(asymmetric_shift_over_weight),
                asymmetric_shift_norm_mm=float(asymmetric_shift_norm_mm),
                asymmetric_shift_min_target_mm=float(asymmetric_shift_min_target_mm),
                use_asymmetric_zone_multipliers=bool(
                    use_asymmetric_zone_multipliers
                ),
                asymm_zone_anterior_multiplier=float(
                    asymm_zone_anterior_multiplier
                ),
                asymm_zone_premolar_multiplier=float(
                    asymm_zone_premolar_multiplier
                ),
                asymm_zone_molar_multiplier=float(asymm_zone_molar_multiplier),
                tooth_label_ids=tooth_label_ids,
            )
            asymmetric_shift = asym["loss_asymmetric_shift_progress"]
            out.update(asym)
        else:
            out["loss_asymmetric_shift_progress"] = asymmetric_shift
            out["asym_shift_progress_err_mm_mean"] = asymmetric_shift
            out["asym_shift_progress_err_mm_p10"] = asymmetric_shift
            out["asym_shift_progress_err_mm_p50"] = asymmetric_shift
            out["asym_shift_progress_err_mm_p90"] = asymmetric_shift
            out["asym_shift_progress_abs_err_mm_mean"] = asymmetric_shift
            out["asym_shift_progress_abs_err_mm_p90"] = asymmetric_shift
            out["asym_shift_under_rate"] = asymmetric_shift
            out["asym_shift_over_rate"] = asymmetric_shift
            out["asym_shift_valid_tooth_count"] = asymmetric_shift

    asymmetric_rot = rot.new_tensor(0.0)
    if bool(use_asymmetric_rot_progress):
        asym_rot = asymmetric_rot_progress_loss(
            pred_q=pred_q,
            target_q=target_q,
            tooth_mask=supervision_mask,
            target_tooth_mask=None,
            asymmetric_rot_under_weight=float(asymmetric_rot_under_weight),
            asymmetric_rot_over_weight=float(asymmetric_rot_over_weight),
            asymmetric_rot_norm_deg=float(asymmetric_rot_norm_deg),
            asymmetric_rot_min_target_deg=float(asymmetric_rot_min_target_deg),
            use_asymmetric_zone_multipliers=bool(use_asymmetric_zone_multipliers),
            asymm_zone_anterior_multiplier=float(asymm_zone_anterior_multiplier),
            asymm_zone_premolar_multiplier=float(asymm_zone_premolar_multiplier),
            asymm_zone_molar_multiplier=float(asymm_zone_molar_multiplier),
            tooth_label_ids=tooth_label_ids,
        )
        asymmetric_rot = asym_rot["loss_asymmetric_rot_progress"]
        out.update(asym_rot)

    locked_identity = rot.new_tensor(0.0)
    locked_identity_active = bool(use_locked_identity_loss) or (
        locked_mode == "replace_identity"
    )
    if locked_identity_active:
        if pred_centers_world is not None and input_centers_world is not None:
            locked_out = locked_identity_loss(
                pred_q=pred_q,
                pred_centers_world=pred_centers_world,
                input_centers_world=input_centers_world,
                tooth_mask=effective_mask,
                locked_teeth_mask=locked_mask,
                locked_identity_trans_norm_mm=float(locked_identity_trans_norm_mm),
                locked_identity_rot_norm_deg=float(locked_identity_rot_norm_deg),
                locked_identity_trans_weight=float(locked_identity_trans_weight),
                locked_identity_rot_weight=float(locked_identity_rot_weight),
            )
            locked_identity = locked_out["loss_locked_identity"]
            out.update(locked_out)
        else:
            out["loss_locked_identity"] = locked_identity
            out["locked_identity_center_err_mm_mean"] = locked_identity
            out["locked_identity_center_err_mm_p90"] = locked_identity
            out["locked_identity_rot_err_deg_mean"] = locked_identity
            out["locked_identity_rot_err_deg_p90"] = locked_identity

    occ_overlap = rot.new_tensor(0.0)
    occ_uniformity = rot.new_tensor(0.0)
    if (
        bool(use_occlusal_projection_overlap)
        or bool(use_occlusal_distance_uniformity)
    ) and (
        pred_points_world is not None
        and target_points_world is not None
        and target_centers_world is not None
    ):
        (
            occ_overlap,
            occ_uniformity,
            occ_overlap_diff,
            occ_uniformity_diff,
        ) = occlusal_projection_losses(
            pred_points_world=pred_points_world,
            target_points_world=target_points_world,
            target_centers_world=target_centers_world,
            tooth_mask=effective_mask,
            jaw_ids=jaw_ids,
            occlusal_dirs=occlusal_dirs,
            tau_mm=float(occlusal_projection_tau_mm),
            candidate_m=int(occlusal_candidate_m),
            pair_nn_k=int(occlusal_pair_nn_k),
            max_points_per_tooth=int(occlusal_max_points_per_tooth),
        )
        if bool(use_occlusal_projection_overlap):
            out["loss_occlusal_projection_overlap"] = occ_overlap
        if bool(use_occlusal_distance_uniformity):
            out["loss_occlusal_distance_uniformity"] = occ_uniformity
        out["occlusal_overlap_diff"] = occ_overlap_diff
        out["occlusal_uniformity_diff_mm"] = occ_uniformity_diff

    paper_l_uni = rot.new_tensor(0.0)
    if (
        bool(use_paper_l_uni)
        and pred_points_world is not None
        and target_points_world is not None
        and pred_centers_world is not None
        and target_centers_world is not None
    ):
        paper = paper_l_uni_loss(
            pred_points_world=pred_points_world,
            target_points_world=target_points_world,
            pred_centers_world=pred_centers_world,
            target_centers_world=target_centers_world,
            target_q=target_q,
            tooth_mask=effective_mask,
            jaw_ids=jaw_ids,
            tooth_label_ids=tooth_label_ids,
            occlusal_dirs=occlusal_dirs,
            anterior_peak_indices=anterior_peak_indices,
            anterior_peak_mask=anterior_peak_mask,
            paper_l_uni_w_pior=float(paper_l_uni_w_pior),
            paper_l_ant_center_weight=float(paper_l_ant_center_weight),
            paper_l_ant_peak_weight=float(paper_l_ant_peak_weight),
            paper_l_ant_axis_weight=float(paper_l_ant_axis_weight),
            paper_l_ant_center_norm_mm=float(paper_l_ant_center_norm_mm),
            paper_l_ant_peak_norm_mm=float(paper_l_ant_peak_norm_mm),
            paper_l_pior_var_norm_mm2=float(paper_l_pior_var_norm_mm2),
            paper_l_pior_projection_tau_mm=float(paper_l_pior_projection_tau_mm),
            paper_l_pior_distance_mode=str(paper_l_pior_distance_mode),
            paper_l_pior_candidate_m=int(paper_l_pior_candidate_m),
            paper_l_pior_max_points_per_tooth=int(paper_l_pior_max_points_per_tooth),
            paper_l_ant_tooth_ids_upper=paper_l_ant_tooth_ids_upper,
            paper_l_ant_tooth_ids_lower=paper_l_ant_tooth_ids_lower,
        )
        paper_l_uni = paper["loss_paper_l_uni"]
        out.update(paper)
        out["paper_l_uni_effective_weight"] = rot.new_tensor(float(w_paper_l_uni))

    total = (
        w_rot * rot
        + w_trans * trans
        + w_collision * col
        + w_bite_tight * bite
        + w_pointwise * pw
        + float(w_occlusal_projection_overlap) * occ_overlap
        + float(w_occlusal_distance_uniformity) * occ_uniformity
        + float(w_paper_l_uni) * paper_l_uni
        + float(w_bite_horizontal_vector) * bite_horizontal
        + float(w_asymmetric_shift_progress) * asymmetric_shift
        + float(w_asymmetric_rot_progress) * asymmetric_rot
        + float(w_locked_identity) * locked_identity
        + float(w_locked_neighbor_collision) * locked_neighbor
        + float(w_intra_arch_neighbor_contact) * intra_contact
    )
    out["effective_w_locked_identity"] = rot.new_tensor(float(w_locked_identity))
    out["effective_w_asymmetric_shift_progress"] = rot.new_tensor(
        float(w_asymmetric_shift_progress)
    )
    out["effective_w_asymmetric_rot_progress"] = rot.new_tensor(
        float(w_asymmetric_rot_progress)
    )
    out["effective_w_locked_neighbor_collision"] = rot.new_tensor(
        float(w_locked_neighbor_collision)
    )
    out["effective_w_intra_arch_neighbor_contact"] = rot.new_tensor(
        float(w_intra_arch_neighbor_contact)
    )
    out["loss_total"] = total
    return out
