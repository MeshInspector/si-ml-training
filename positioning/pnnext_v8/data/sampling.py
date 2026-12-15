from __future__ import annotations

from typing import Optional

import torch

try:
    from pytorch3d.ops import sample_farthest_points as p3d_sample_farthest_points

    _HAS_PYTORCH3D = True
except Exception:
    p3d_sample_farthest_points = None
    _HAS_PYTORCH3D = False


def _as_torch_xyz(
    points: torch.Tensor | list | tuple, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Convert input point cloud to a `torch.float32` tensor of shape `(N, 3)`.

    Args:
        points: Input points as tensor/list/tuple with shape `(N, 3)`.
        device: Optional target torch device.

    Returns:
        Tensor of shape `(N, 3)` and dtype `torch.float32`.

    Raises:
        ValueError: If input shape is not `(N, 3)`.
    """
    if not isinstance(points, torch.Tensor):
        points = torch.as_tensor(points, dtype=torch.float32)
    else:
        points = points.to(dtype=torch.float32)

    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(
            f"Expected point cloud shape (N, 3), got {tuple(points.shape)}"
        )
    if device is not None:
        points = points.to(device)
    return points


def _farthest_point_sample_manual(
    points: torch.Tensor, num_samples: int, random_start: bool = True
) -> torch.Tensor:
    """
    Manual Farthest Point Sampling (FPS) for a single cloud.

    This implementation is used as a pure-PyTorch fallback when PyTorch3D FPS
    is unavailable. It maintains, for every source point, the minimum squared
    distance to the already selected set and repeatedly picks the farthest point.

    Args:
        points: Input cloud `(N, 3)`.
        num_samples: Number of sampled points to return.
        random_start: If `True`, use random first centroid; otherwise use index `0`.

    Returns:
        Sampled indices tensor with shape `(num_samples,)`.

    Raises:
        ValueError: If cloud is empty or `num_samples <= 0`.
    """
    points = _as_torch_xyz(points)
    n_points = points.shape[0]
    if n_points == 0:
        raise ValueError("Cannot sample from an empty point cloud.")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")

    # If the cloud is smaller than requested, we will repeat sampled indices later.
    num_unique = min(num_samples, n_points)
    device = points.device

    centroids = torch.empty(num_unique, dtype=torch.long, device=device)
    min_dist = torch.full((n_points,), 1e10, dtype=torch.float32, device=device)

    if random_start:
        farthest = torch.randint(0, n_points, (1,), device=device).item()
    else:
        farthest = 0

    for i in range(num_unique):
        centroids[i] = farthest
        centroid = points[farthest].view(1, 3)
        dist = torch.sum((points - centroid) ** 2, dim=1)
        min_dist = torch.minimum(min_dist, dist)
        farthest = torch.argmax(min_dist).item()

    if num_unique == num_samples:
        return centroids

    # Repeat sampled points when source cloud has fewer points than requested.
    repeat_count = num_samples - num_unique
    extra = centroids[torch.randint(0, num_unique, (repeat_count,), device=device)]
    return torch.cat([centroids, extra], dim=0)


def farthest_point_sample(
    points: torch.Tensor, num_samples: int, random_start: bool = True
) -> torch.Tensor:
    """
    Compute FPS indices for a single cloud.

    Uses PyTorch3D backend if available, otherwise falls back to the manual FPS
    implementation above. The output behavior is intentionally stable across both
    backends: if the input cloud is smaller than `num_samples`, sampled indices
    are repeated to keep output length fixed.

    Args:
        points: Input cloud `(N, 3)`.
        num_samples: Number of sampled points to return.
        random_start: If `True`, use random first centroid.

    Returns:
        Sampled indices tensor with shape `(num_samples,)`.

    Raises:
        ValueError: If cloud is empty or `num_samples <= 0`.
    """
    points = _as_torch_xyz(points)
    n_points = points.shape[0]
    if n_points == 0:
        raise ValueError("Cannot sample from an empty point cloud.")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")

    if not _HAS_PYTORCH3D:
        return _farthest_point_sample_manual(
            points, num_samples=num_samples, random_start=random_start
        )

    # PyTorch3D API expects batch input.
    points_b = points.unsqueeze(0)  # (1, N, 3)
    k = min(num_samples, n_points)

    _, idx = p3d_sample_farthest_points(
        points_b, K=k, random_start_point=random_start
    )  # idx: (1, k)
    idx = idx.squeeze(0)

    # Match previous behavior: repeat sampled indices if k < num_samples.
    if k < num_samples:
        repeat_count = num_samples - k
        extra = idx[torch.randint(0, k, (repeat_count,), device=points.device)]
        idx = torch.cat([idx, extra], dim=0)
    return idx


def fast_fps_sample(
    points: torch.Tensor | list | tuple,
    num_samples: int,
    random_start: bool = True,
    max_candidates: Optional[int] = None,
) -> torch.Tensor:
    """
    Sample points with FPS, optionally using candidate pre-subsampling for speed.

    Strategy:
    - If `max_candidates` is set and `N > max_candidates`, uniformly subsample
      candidates first.
    - Run FPS on resulting candidate set.

    This is a speed/quality tradeoff helper used before the model encoder.
    With very large tooth clouds, exact FPS over all points can be expensive;
    pre-subsampling reduces cost while usually preserving enough geometric spread.

    Args:
        points: Input cloud `(N, 3)`.
        num_samples: Target number of sampled points.
        random_start: If `True`, random first centroid in FPS.
        max_candidates: Candidate cap for speed. If `None`, no pre-subsampling.

    Returns:
        Sampled point tensor with shape `(num_samples, 3)`.

    Raises:
        ValueError: If cloud is empty.
    """
    points = _as_torch_xyz(points)
    n_points = points.shape[0]
    if n_points == 0:
        raise ValueError("Cannot sample from an empty point cloud.")

    if max_candidates is not None and max_candidates > 0 and n_points > max_candidates:
        perm = torch.randperm(n_points, device=points.device)[:max_candidates]
        candidates = points[perm]
    else:
        candidates = points

    idx = farthest_point_sample(
        candidates, num_samples=num_samples, random_start=random_start
    )
    return candidates[idx]
