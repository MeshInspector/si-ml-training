from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
)

import torch

from .sampling import fast_fps_sample


@dataclass(frozen=True)
class PreprocessConfig:
    """
    Configuration for converting raw tooth point clouds into fixed-shape tensors.

    Attributes:
        num_teeth: Number of tooth slots per case.
        num_points: Target points per tooth after preprocessing.
        use_fps: Whether to use FPS-based sampling.
        max_candidates_fps: Optional candidate cap before FPS (speed/quality tradeoff).
        random_start_fps: Whether FPS starts from random point.
        center_each_tooth: Whether to center each tooth cloud by its centroid.
        normalize: Whether to apply case-level normalization.
        normalization_method: Case normalization formula:
            - `current`: legacy-compatible behavior controlled by `normalization_mode`
            - `minmax`: per-axis `(x - min) / (max - min)`
            - `zscore`: per-axis `(x - mean) / std`
        normalization_mode: Used only when `normalization_method='current'`:
            - `none`: no case-level scaling
            - `fixed`: divide by `fixed_scale`
            - `unit_sphere`: divide by case max radius
        fixed_scale: Constant scale used only in `current+fixed` mode.
        tooth_ids_order: Optional slot-to-tooth-id mapping.
            - If `None`, default slot ids `[0..num_teeth-1]` are used.
            - In Reference dataset pipeline this is typically set to `[1..num_teeth]`.
        direction_orthonorm_mode: Direction sanitation mode (`off|check|repair`).
        direction_unit_norm: Re-normalize occlusal/buccal vectors to unit length.
        direction_eps_norm: Epsilon for near-zero direction norm checks.
        direction_eps_orth: Allowed absolute dot(occlusal, buccal) in `check`.
        direction_on_fail: Invalid-direction policy (`zero|error`).
        direction_anisotropic_policy: Behavior for minmax/zscore normalization
            (`forbid|transform`).
        eps: Numerical stability epsilon for division/clamping.
    """

    num_teeth: int = 32
    num_points: int = 1024
    use_fps: bool = True
    max_candidates_fps: Optional[int] = None
    random_start_fps: bool = True
    center_each_tooth: bool = True
    normalize: bool = False
    normalization_method: Literal["current", "minmax", "zscore"] = "current"
    normalization_mode: Literal["none", "fixed", "unit_sphere"] = "none"
    fixed_scale: float = 80.0
    tooth_ids_order: Optional[list[int]] = None
    direction_orthonorm_mode: Literal["off", "check", "repair"] = "repair"
    direction_unit_norm: bool = True
    direction_eps_norm: float = 1.0e-6
    direction_eps_orth: float = 1.0e-4
    direction_on_fail: Literal["zero", "error"] = "zero"
    direction_anisotropic_policy: Literal["forbid", "transform"] = "forbid"
    eps: float = 1e-8


def _to_tensor_xyz(points) -> torch.Tensor:
    """
    Convert point container to `torch.float32` tensor with shape `(N, 3)`.

    Args:
        points: Input points as tensor/list/array-like.

    Returns:
        Tensor `(N, 3)`.

    Raises:
        ValueError: If input shape is not `(N, 3)`.
    """
    pts = torch.as_tensor(points, dtype=torch.float32)
    if pts.ndim != 2 or pts.shape[-1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {tuple(pts.shape)}")
    return pts


def _default_tooth_ids(num_teeth: int) -> List[int]:
    """
    Build default slot IDs.

    Args:
        num_teeth: Number of slots.

    Returns:
        List `[0, 1, ..., num_teeth-1]`.
    """
    return list(range(num_teeth))


def _default_jaw_ids_from_slots(num_teeth: int) -> torch.Tensor:
    """
    Default jaw partition by slot index:
    first half -> upper (1), second half -> lower (0).
    """
    half = num_teeth // 2
    upper = torch.ones(half, dtype=torch.long)
    lower = torch.zeros(num_teeth - half, dtype=torch.long)
    return torch.cat([upper, lower], dim=0)


def _compute_case_normalization(
    sampled_world: torch.Tensor,
    tooth_mask: torch.Tensor,
    cfg: PreprocessConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute case-level shift/scale used for normalization.

    Normalization behavior:
    - If `cfg.normalize=False` or `cfg.normalization_mode='none'`:
      return zero shift and unit scale (identity transform).
    - If `cfg.normalization_method='current'`:
      - mode=`none`: identity
      - mode=`fixed`: scale = `[fixed_scale, fixed_scale, fixed_scale]`
      - mode=`unit_sphere`: scale = case max point radius
      (`normalization_shift` remains zero for all `current` modes)
    - If `cfg.normalization_method='minmax'`:
      shift = per-axis min, scale = per-axis (max - min)
    - If `cfg.normalization_method='zscore'`:
      shift = per-axis mean, scale = per-axis std

    Inputs:
        sampled_world: Sampled (not centered-by-case) clouds `(T, P, 3)`.
        tooth_mask: Presence mask `(T,)`.
        cfg: Preprocessing configuration.

    Returns:
        shift_xyz: Shift vector `(3,)`.
        scale_xyz: Scale vector `(3,)` with positive values.

    Raises:
        ValueError: If normalization mode/method is invalid.
    """
    shift_xyz = sampled_world.new_zeros(3)
    scale_xyz = sampled_world.new_ones(3)
    # Global on/off switch for case normalization.
    # `normalization_mode` must NOT disable minmax/zscore; it is interpreted
    # only inside the `normalization_method == "current"` branch below.
    if not cfg.normalize:
        return shift_xyz, scale_xyz

    valid = sampled_world[tooth_mask]
    if valid.numel() == 0:
        return shift_xyz, scale_xyz

    valid = valid.reshape(-1, 3)

    if cfg.normalization_method == "current":
        # Backward-compatible scaling behavior from the initial implementation.
        if cfg.normalization_mode == "none":
            return shift_xyz, scale_xyz

        if cfg.normalization_mode == "fixed":
            if cfg.fixed_scale <= 0:
                raise ValueError(
                    "fixed_scale must be > 0 when normalization_mode='fixed'"
                )
            return shift_xyz, sampled_world.new_full((3,), float(cfg.fixed_scale))

        if cfg.normalization_mode == "unit_sphere":
            radius = torch.linalg.norm(valid, dim=-1).max()
            radius = torch.clamp(radius, min=cfg.eps)
            return shift_xyz, radius.repeat(3)

        raise ValueError(
            f"Unsupported normalization_mode for current method: {cfg.normalization_mode}"
        )

    if cfg.normalization_method == "minmax":
        mins = valid.min(dim=0).values
        maxs = valid.max(dim=0).values
        scale = torch.clamp(maxs - mins, min=cfg.eps)
        return mins, scale

    if cfg.normalization_method == "zscore":
        mean = valid.mean(dim=0)
        std = torch.clamp(valid.std(dim=0, unbiased=False), min=cfg.eps)
        return mean, std

    raise ValueError(f"Unsupported normalization_method: {cfg.normalization_method}")


def _fallback_perpendicular_unit(
    vec: torch.Tensor, eps: float
) -> Optional[torch.Tensor]:
    """
    Build a stable unit vector perpendicular to `vec`.

    Args:
        vec: Input direction `(3,)`.
        eps: Numerical epsilon for norm checks.

    Returns:
        Unit perpendicular vector `(3,)`, or `None` if construction failed.
    """
    candidates = (
        vec.new_tensor([1.0, 0.0, 0.0]),
        vec.new_tensor([0.0, 1.0, 0.0]),
        vec.new_tensor([0.0, 0.0, 1.0]),
    )
    best: Optional[torch.Tensor] = None
    best_norm = 0.0
    for axis in candidates:
        cand = torch.cross(vec, axis, dim=0)
        n = float(torch.linalg.norm(cand).item())
        if n > best_norm:
            best_norm = n
            best = cand
    if best is None or best_norm <= float(eps):
        return None
    return best / max(best_norm, float(eps))


def sanitize_tooth_directions(
    occlusal_dirs: torch.Tensor,
    buccal_dirs: torch.Tensor,
    tooth_mask: torch.Tensor,
    normalization_method: str,
    anisotropic_policy: str = "forbid",
    normalization_scale_xyz: Optional[torch.Tensor] = None,
    orthonorm_mode: str = "repair",
    unit_norm: bool = True,
    eps_norm: float = 1.0e-6,
    eps_orth: float = 1.0e-4,
    on_fail: str = "zero",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sanitize occlusal/buccal per-tooth direction vectors.

    Args:
        occlusal_dirs: Per-slot occlusal vectors `(T, 3)`.
        buccal_dirs: Per-slot buccal vectors `(T, 3)`.
        tooth_mask: Presence mask `(T,)`; invalid slots are forced to zero.
        normalization_method: Case normalization method (`current|minmax|zscore`).
        anisotropic_policy: Policy for anisotropic normalization (`forbid|transform`).
        normalization_scale_xyz: Per-axis scale `(3,)`, required for anisotropic `transform`.
        orthonorm_mode: Orthonormality policy (`off|check|repair`).
        unit_norm: If true, output vectors are normalized to unit length.
        eps_norm: Epsilon for zero-norm checks.
        eps_orth: Allowed `abs(dot(o,b))` in `check` mode.
        on_fail: Failure policy (`zero|error`).

    Returns:
        Tuple `(occlusal_out, buccal_out)`, each `(T, 3)`.
    """
    method = str(normalization_method).strip().lower()
    anisotropic = method in {"minmax", "zscore"}
    policy = str(anisotropic_policy).strip().lower()
    mode = str(orthonorm_mode).strip().lower()
    fail_mode = str(on_fail).strip().lower()
    if mode not in {"off", "check", "repair"}:
        raise ValueError(f"Unknown direction_orthonorm_mode={orthonorm_mode!r}")
    if fail_mode not in {"zero", "error"}:
        raise ValueError(f"Unknown direction_on_fail={on_fail!r}")
    if policy not in {"forbid", "transform"}:
        raise ValueError(f"Unknown direction_anisotropic_policy={anisotropic_policy!r}")

    out_occ = occlusal_dirs.clone()
    out_buc = buccal_dirs.clone()
    mask = tooth_mask.bool()

    if anisotropic:
        if policy == "forbid":
            raise ValueError(
                "Tooth directions are enabled with anisotropic normalization "
                f"({normalization_method}). Set direction_anisotropic_policy=transform to continue."
            )
        if normalization_scale_xyz is None:
            raise ValueError(
                "direction_anisotropic_policy=transform requires normalization_scale_xyz."
            )
        scale_xyz = normalization_scale_xyz.to(
            dtype=out_occ.dtype, device=out_occ.device
        ).view(1, 3)
        scale_xyz = torch.clamp(scale_xyz, min=float(eps_norm))
        out_occ = out_occ / scale_xyz
        out_buc = out_buc / scale_xyz

    def _handle_fail(slot: int, message: str) -> None:
        if fail_mode == "error":
            raise ValueError(message)
        out_occ[slot] = 0.0
        out_buc[slot] = 0.0

    for slot in range(int(out_occ.shape[0])):
        if not bool(mask[slot].item()):
            out_occ[slot] = 0.0
            out_buc[slot] = 0.0
            continue

        occ = out_occ[slot]
        buc = out_buc[slot]
        occ_n = float(torch.linalg.norm(occ).item())
        buc_n = float(torch.linalg.norm(buc).item())
        has_occ = occ_n > float(eps_norm)
        has_buc = buc_n > float(eps_norm)

        if mode == "repair":
            if has_occ:
                occ = occ / max(occ_n, float(eps_norm))
            if has_buc:
                buc = buc / max(buc_n, float(eps_norm))
            if has_occ and has_buc:
                buc_proj = buc - torch.dot(buc, occ) * occ
                buc_proj_n = float(torch.linalg.norm(buc_proj).item())
                if buc_proj_n <= float(eps_norm):
                    fallback = _fallback_perpendicular_unit(occ, eps=float(eps_norm))
                    if fallback is None:
                        _handle_fail(
                            slot,
                            f"Cannot repair directions for slot={slot}: degenerate perpendicular basis.",
                        )
                        continue
                    buc = fallback
                else:
                    buc = buc_proj / buc_proj_n
            elif has_occ and (not has_buc):
                fallback = _fallback_perpendicular_unit(occ, eps=float(eps_norm))
                if fallback is None:
                    _handle_fail(
                        slot,
                        f"Cannot repair buccal direction for slot={slot}: degenerate occlusal vector.",
                    )
                    continue
                buc = fallback
            elif has_buc and (not has_occ):
                fallback = _fallback_perpendicular_unit(buc, eps=float(eps_norm))
                if fallback is None:
                    _handle_fail(
                        slot,
                        f"Cannot repair occlusal direction for slot={slot}: degenerate buccal vector.",
                    )
                    continue
                occ = fallback
            else:
                _handle_fail(
                    slot,
                    f"Cannot repair directions for slot={slot}: both vectors are near-zero.",
                )
                continue

        elif mode == "check":
            if (not has_occ) or (not has_buc):
                _handle_fail(
                    slot,
                    f"Direction check failed for slot={slot}: near-zero norm vector.",
                )
                continue
            occ_u = occ / max(occ_n, float(eps_norm))
            buc_u = buc / max(buc_n, float(eps_norm))
            ortho = abs(float(torch.dot(occ_u, buc_u).item()))
            if ortho > float(eps_orth):
                _handle_fail(
                    slot,
                    f"Direction check failed for slot={slot}: abs(dot)={ortho:.6f} > eps_orth={eps_orth}.",
                )
                continue
            occ, buc = occ_u, buc_u

        if bool(unit_norm):
            occ_norm = float(torch.linalg.norm(occ).item())
            buc_norm = float(torch.linalg.norm(buc).item())
            if occ_norm <= float(eps_norm) or buc_norm <= float(eps_norm):
                _handle_fail(
                    slot,
                    f"Direction unit-norm step failed for slot={slot}: near-zero norm after sanitation.",
                )
                continue
            occ = occ / occ_norm
            buc = buc / buc_norm

        out_occ[slot] = occ
        out_buc[slot] = buc

    out_occ[~mask] = 0.0
    out_buc[~mask] = 0.0
    return out_occ, out_buc


def preprocess_case(
    raw_teeth: Mapping[int, object] | Sequence[object],
    cfg: PreprocessConfig,
) -> Dict[str, torch.Tensor]:
    """
    Convert one case into fixed-size model inputs.

    Supported `raw_teeth` formats:
    - `Mapping[int, points]`: key is tooth id, value is `(N, 3)`.
    - `Sequence[points|None]`: index is tooth slot.

    Returns:
        raw_teeth: Case-level raw clouds.
        cfg: Preprocessing config.

    Returns:
        Dictionary with:
        - `sampled_centered_pcds`: `(T, P, 3)`
        - `centers`: `(T, 3)` (normalized if normalization enabled)
        - `tooth_mask`: `(T,)`
        - `tooth_ids`: `(T,)`
        - `jaw_ids`: `(T,)`
        - `normalization_scale_xyz`: `(3,)`
        - `normalization_shift`: `(3,)`

    Raises:
        ValueError: If `cfg.tooth_ids_order` length mismatches `num_teeth`.
    """
    if cfg.tooth_ids_order is None:
        tooth_ids_order = _default_tooth_ids(cfg.num_teeth)
    else:
        tooth_ids_order = list(cfg.tooth_ids_order)
    if len(tooth_ids_order) != cfg.num_teeth:
        raise ValueError("tooth_ids_order length must match cfg.num_teeth")

    sampled_centered = torch.zeros(
        (cfg.num_teeth, cfg.num_points, 3), dtype=torch.float32
    )
    sampled_world = torch.zeros((cfg.num_teeth, cfg.num_points, 3), dtype=torch.float32)
    centers = torch.zeros((cfg.num_teeth, 3), dtype=torch.float32)
    tooth_mask = torch.zeros((cfg.num_teeth,), dtype=torch.bool)
    tooth_ids = torch.as_tensor(tooth_ids_order, dtype=torch.long)
    jaw_ids = _default_jaw_ids_from_slots(cfg.num_teeth)

    for slot, tooth_id in enumerate(tooth_ids_order):
        if isinstance(raw_teeth, Mapping):
            cloud = raw_teeth.get(tooth_id, None)
        else:
            cloud = raw_teeth[slot] if slot < len(raw_teeth) else None

        if cloud is None:
            continue

        pts = _to_tensor_xyz(cloud)
        if pts.shape[0] == 0:
            continue

        if cfg.use_fps:
            sampled = fast_fps_sample(
                pts,
                num_samples=cfg.num_points,
                random_start=cfg.random_start_fps,
                max_candidates=cfg.max_candidates_fps,
            )
        else:
            # No-FPS mode: assume input clouds are already sampled well enough.
            # We still must return exactly `num_points` per tooth because the
            # downstream model expects fixed tensor shapes.
            n = pts.shape[0]
            if n == cfg.num_points:
                # Perfect size: use cloud as-is.
                sampled = pts
            elif n > cfg.num_points:
                # Too many points: deterministic truncation to target size.
                # (No random subsampling here by design in no-FPS mode.)
                sampled = pts[: cfg.num_points]
            else:
                # Too few points: pad by repeating randomly selected existing points
                # so output shape remains (num_points, 3).
                repeat_count = cfg.num_points - n
                extra_idx = torch.randint(0, n, (repeat_count,), device=pts.device)
                sampled = torch.cat([pts, pts[extra_idx]], dim=0)

        center = sampled.mean(dim=0)
        centered = sampled - center if cfg.center_each_tooth else sampled

        sampled_world[slot] = sampled
        sampled_centered[slot] = centered
        centers[slot] = center
        tooth_mask[slot] = True

    normalization_shift, normalization_scale_xyz = _compute_case_normalization(
        sampled_world=sampled_world, tooth_mask=tooth_mask, cfg=cfg
    )
    sampled_centered = sampled_centered / normalization_scale_xyz.view(1, 1, 3)
    if not cfg.center_each_tooth:
        sampled_centered = sampled_centered - normalization_shift.view(
            1, 1, 3
        ) / normalization_scale_xyz.view(1, 1, 3)
    centers = (centers - normalization_shift.view(1, 3)) / normalization_scale_xyz.view(
        1, 3
    )

    return {
        "sampled_centered_pcds": sampled_centered,
        "centers": centers,
        "tooth_mask": tooth_mask,
        "tooth_ids": tooth_ids,
        "jaw_ids": jaw_ids,
        "normalization_scale_xyz": normalization_scale_xyz.to(dtype=torch.float32),
        "normalization_shift": normalization_shift.to(dtype=torch.float32),
    }


def preprocess_batch(
    raw_cases: Iterable[Mapping[int, object] | Sequence[object]],
    num_teeth: int = 32,
    num_points: int = 1024,
    use_fps: bool = True,
    max_candidates_fps: Optional[int] = None,
    random_start_fps: bool = True,
    center_each_tooth: bool = True,
    normalize: bool = False,
    normalization_method: Literal["current", "minmax", "zscore"] = "current",
    normalization_mode: Literal["none", "fixed", "unit_sphere"] = "none",
    fixed_scale: float = 80.0,
    tooth_ids_order: Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Batch wrapper around `preprocess_case`.

    Args:
        raw_cases: Iterable of case objects accepted by `preprocess_case`.
        num_teeth: Number of tooth slots.
        num_points: Target points per tooth.
        use_fps: Whether to sample with FPS.
        max_candidates_fps: Optional candidate cap for FPS.
        random_start_fps: Whether FPS randomizes first point.
        center_each_tooth: Whether to center each tooth cloud.
        normalize: Enable normalization.
        normalization_method: Case normalization formula:
            - `current`: legacy-compatible method using `normalization_mode`
            - `minmax`: `(x - min) / (max - min)`, per axis
            - `zscore`: `(x - mean) / std`, per axis
        normalization_mode: Used only for `normalization_method='current'`:
            - `none`: identity transform
            - `fixed`: divide by `fixed_scale`
            - `unit_sphere`: divide by case max radius
        fixed_scale: Constant scale used only for `current+fixed`.
        tooth_ids_order: Optional slot-to-tooth-id mapping.
            If provided, overrides default slot ids in `PreprocessConfig`.

    Returns:
        Batched dictionary where each tensor has leading batch dim `B`.

    Raises:
        ValueError: If `raw_cases` is empty.
    """
    cfg = PreprocessConfig(
        num_teeth=num_teeth,
        num_points=num_points,
        use_fps=use_fps,
        max_candidates_fps=max_candidates_fps,
        random_start_fps=random_start_fps,
        center_each_tooth=center_each_tooth,
        normalize=normalize,
        normalization_method=normalization_method,
        normalization_mode=normalization_mode,
        fixed_scale=fixed_scale,
        tooth_ids_order=list(tooth_ids_order) if tooth_ids_order is not None else None,
    )

    items = [preprocess_case(raw_teeth=raw_case, cfg=cfg) for raw_case in raw_cases]
    if not items:
        raise ValueError("raw_cases must contain at least one case")

    out: MutableMapping[str, List[torch.Tensor]] = {
        "sampled_centered_pcds": [],
        "centers": [],
        "tooth_mask": [],
        "tooth_ids": [],
        "jaw_ids": [],
        "normalization_scale_xyz": [],
        "normalization_shift": [],
    }
    for item in items:
        for key in out:
            out[key].append(item[key])

    return {key: torch.stack(value, dim=0) for key, value in out.items()}


def reconstruct_final_centers_world(
    delta_centers: torch.Tensor,
    input_centers: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    normalization_shift: torch.Tensor,
) -> torch.Tensor:
    """
    Reconstruct final tooth centers in world coordinates from center deltas.

    Translation head predicts center deltas in normalized space:
    `delta_norm = center_out_norm - center_in_norm`.
    This helper reconstructs:
    - `center_out_norm = center_in_norm + delta_norm`
    - `center_out_world = center_out_norm * scale + shift`

    Args:
        delta_centers: Predicted/target center deltas `(B, T, 3)` in normalized space.
        input_centers: Input centers `(B, T, 3)` in normalized space.
        normalization_scale_xyz: Per-axis scale `(B, 3)`.
        normalization_shift: Per-axis shift `(B, 3)`.

    Returns:
        Final centers `(B, T, 3)` in world coordinates.

    Raises:
        ValueError: If tensor shapes are unsupported.
    """
    if delta_centers.ndim != 3 or delta_centers.shape[-1] != 3:
        raise ValueError("delta_centers must have shape (B, T, 3)")
    if input_centers.ndim != 3 or input_centers.shape[-1] != 3:
        raise ValueError("input_centers must have shape (B, T, 3)")
    if normalization_scale_xyz.ndim != 2 or normalization_scale_xyz.shape[1] != 3:
        raise ValueError("normalization_scale_xyz must have shape (B, 3)")
    if normalization_shift.ndim != 2 or normalization_shift.shape[1] != 3:
        raise ValueError("normalization_shift must have shape (B, 3)")
    center_out_norm = input_centers + delta_centers
    scale = normalization_scale_xyz.view(-1, 1, 3)
    shift = normalization_shift.view(-1, 1, 3)
    return center_out_norm * scale + shift
