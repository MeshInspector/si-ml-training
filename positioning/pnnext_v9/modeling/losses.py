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


def anterior_axis_alignment_loss(
    *,
    pred_points_world: torch.Tensor,
    target_points_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None = None,
    occlusal_dirs: torch.Tensor | None = None,
    anterior_tooth_ids_upper: Sequence[int] = (7, 8, 9, 10, 11),
    anterior_tooth_ids_lower: Sequence[int] = (23, 24, 25, 26, 27),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Front-tooth incisal/axis alignment proxy.

    The incisal edge point is approximated as the point farthest along the
    occlusal direction. The loss is Smooth-L1 on angular error in degrees.
    """
    if occlusal_dirs is None or occlusal_dirs.ndim != 3:
        zero = pred_points_world.new_tensor(0.0)
        return zero, zero
    labels = tooth_label_ids
    if labels is None or labels.shape != tooth_mask.shape:
        labels = torch.arange(
            int(tooth_mask.shape[1]), device=tooth_mask.device
        ).unsqueeze(0).expand_as(tooth_mask)
    anterior_ids = tuple(int(v) for v in anterior_tooth_ids_upper) + tuple(
        int(v) for v in anterior_tooth_ids_lower
    )
    if len(anterior_ids) == 0:
        zero = pred_points_world.new_tensor(0.0)
        return zero, zero
    id_tensor = torch.as_tensor(anterior_ids, dtype=labels.dtype, device=labels.device)
    ant_mask = tooth_mask.bool() & torch.isin(labels, id_tensor)
    if not bool(ant_mask.any()):
        zero = pred_points_world.new_tensor(0.0)
        return zero, zero

    losses: List[torch.Tensor] = []
    metrics: List[torch.Tensor] = []
    for b in range(int(pred_points_world.shape[0])):
        idx = torch.nonzero(ant_mask[b], as_tuple=False).squeeze(-1)
        for slot_t in idx.tolist():
            slot = int(slot_t)
            axis = occlusal_dirs[b, slot].to(
                device=pred_points_world.device, dtype=pred_points_world.dtype
            )
            axis = torch.nn.functional.normalize(axis, dim=0, eps=1e-6)
            if not bool(torch.isfinite(axis).all()):
                continue
            pred_pts = pred_points_world[b, slot]
            tgt_pts = target_points_world[b, slot]
            pred_center = pred_pts.mean(dim=0)
            tgt_center = tgt_pts.mean(dim=0)
            pred_edge = pred_pts[torch.argmax((pred_pts - pred_center) @ axis)]
            tgt_edge = tgt_pts[torch.argmax((tgt_pts - tgt_center) @ axis)]
            pred_vec = torch.nn.functional.normalize(pred_edge - pred_center, dim=0, eps=1e-6)
            tgt_vec = torch.nn.functional.normalize(tgt_edge - tgt_center, dim=0, eps=1e-6)
            dot = torch.sum(pred_vec * tgt_vec).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            angle_deg = torch.acos(dot) * (180.0 / math.pi)
            losses.append(torch.nn.functional.smooth_l1_loss(angle_deg, angle_deg.new_zeros(())))
            metrics.append(angle_deg.detach())

    if len(losses) == 0:
        zero = pred_points_world.new_tensor(0.0)
        return zero, zero
    return torch.stack(losses).mean(), torch.stack(metrics).mean()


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
    pred_points_world: torch.Tensor | None = None,
    target_points_world: torch.Tensor | None = None,
    target_centers_world: torch.Tensor | None = None,
    jaw_ids: torch.Tensor | None = None,
    occlusal_dirs: torch.Tensor | None = None,
    collision_margin: float = 0.2,
    collision_max_points_per_tooth: int = 256,
    use_bite_tight: bool = False,
    bite_eps_mm: float = 0.10,
    bite_c_min_mm: float = 0.10,
    bite_candidate_m: int = 2,
    bite_top_k_pairs: int = 4,
    bite_pair_nn_k: int = 8,
    bite_max_points_per_tooth: int = 128,
    use_occlusal_projection_overlap: bool = False,
    w_occlusal_projection_overlap: float = 0.0,
    use_occlusal_distance_uniformity: bool = False,
    w_occlusal_distance_uniformity: float = 0.0,
    occlusal_projection_tau_mm: float = 0.07,
    occlusal_candidate_m: int = 2,
    occlusal_pair_nn_k: int = 8,
    occlusal_max_points_per_tooth: int = 128,
    use_anterior_axis_alignment: bool = False,
    w_anterior_axis_alignment: float = 0.0,
    anterior_tooth_ids_upper: Sequence[int] = (7, 8, 9, 10, 11),
    anterior_tooth_ids_lower: Sequence[int] = (23, 24, 25, 26, 27),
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
        target_centers_world: Optional target centers `(B, T, 3)` in world-space.
        jaw_ids: Optional jaw ids `(B, T)` used for cross-jaw split.
        collision_margin: Margin for collision penalty.
        collision_max_points_per_tooth: Point cap for collision computation.
        use_bite_tight: Enable bite-tight branch.
        bite_eps_mm: Allowed tightening vs GT before penalty starts.
        bite_c_min_mm: Absolute floor for target clearance.
        bite_candidate_m: Candidate nearest-neighbor count per side.
        bite_top_k_pairs: Number of strongest violating pairs per case.
        bite_pair_nn_k: Number of smallest NN distances for pair proxy.
        bite_max_points_per_tooth: Deterministic point cap per tooth for bite proxy.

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

    rot_weights = tooth_weights_rot
    trans_weights = tooth_weights_trans
    if bool(use_social_six_weighting) and float(social_six_mul) > 1.0:
        social_weights = _resolve_social_six_weights(
            tooth_mask=effective_mask,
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
        rot_weights = _normalize_weights_mean_one(rot_weights, effective_mask)
        trans_weights = _normalize_weights_mean_one(trans_weights, effective_mask)

    if rot_mode == "geodesic":
        rot = quaternion_geodesic_loss(
            pred_q, target_q, effective_mask, tooth_weights=rot_weights
        )
    elif rot_mode == "cosine_square":
        rot = quaternion_cosine_square_loss(
            pred_q, target_q, effective_mask, tooth_weights=rot_weights
        )
    else:
        raise ValueError(f"Unknown rot_mode: {rot_mode}")

    if trans_mode == "l1":
        trans = translation_l1_loss(
            pred_t, target_t, effective_mask, tooth_weights=trans_weights
        )
    elif trans_mode == "l2":
        trans = translation_l2_loss(
            pred_t, target_t, effective_mask, tooth_weights=trans_weights
        )
    else:
        raise ValueError(f"Unknown trans_mode: {trans_mode}")

    out: Dict[str, torch.Tensor] = {
        "loss_rot": rot,
        "loss_trans": trans,
    }

    pw = rot.new_tensor(0.0)
    if (
        (float(w_pointwise) > 0.0)
        and (pred_points is not None)
        and (target_points is not None)
    ):
        pw = pointwise_mse_loss(pred_points, target_points, effective_mask)
        out["loss_pointwise"] = pw

    col = rot.new_tensor(0.0)
    if (float(w_collision) > 0.0) and (pred_points is not None):
        col = collision_loss(
            pred_points=pred_points,
            tooth_mask=effective_mask,
            margin=collision_margin,
            max_points_per_tooth=collision_max_points_per_tooth,
        )
        out["loss_collision"] = col

    bite = rot.new_tensor(0.0)
    if (
        bool(use_bite_tight)
        and float(w_bite_tight) > 0.0
        and (pred_points_world is not None)
        and (target_points_world is not None)
        and (target_centers_world is not None)
    ):
        bite, bite_c_pred_mean = bite_tight_loss(
            pred_points_world=pred_points_world,
            target_points_world=target_points_world,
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

    anterior = rot.new_tensor(0.0)
    if (
        bool(use_anterior_axis_alignment)
        and pred_points_world is not None
        and target_points_world is not None
    ):
        anterior, anterior_metric = anterior_axis_alignment_loss(
            pred_points_world=pred_points_world,
            target_points_world=target_points_world,
            tooth_mask=effective_mask,
            tooth_label_ids=tooth_label_ids,
            occlusal_dirs=occlusal_dirs,
            anterior_tooth_ids_upper=anterior_tooth_ids_upper,
            anterior_tooth_ids_lower=anterior_tooth_ids_lower,
        )
        out["loss_anterior_axis_alignment"] = anterior
        out["anterior_axis_error_deg"] = anterior_metric

    total = (
        w_rot * rot
        + w_trans * trans
        + w_collision * col
        + w_bite_tight * bite
        + w_pointwise * pw
        + float(w_occlusal_projection_overlap) * occ_overlap
        + float(w_occlusal_distance_uniformity) * occ_uniformity
        + float(w_anterior_axis_alignment) * anterior
    )
    out["loss_total"] = total
    return out
