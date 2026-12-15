from __future__ import annotations

from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    Compute batched pairwise squared Euclidean distances.

    Args:
        src: Source points of shape `(B, N, 3)`.
        dst: Target points of shape `(B, M, 3)`.

    Returns:
        Tensor of shape `(B, N, M)` where each value is
        `||src[b, n] - dst[b, m]||^2`.
    """
    # Fast squared-distance implementation using batched matmul:
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 * a·b
    # This is typically faster than `torch.cdist(..., p=2) ** 2` for PointNet++ workloads.
    src_norm = torch.sum(src**2, dim=-1, keepdim=True)  # (B, N, 1)
    dst_norm = torch.sum(dst**2, dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, M)
    dist = src_norm + dst_norm - 2.0 * torch.matmul(src, dst.transpose(1, 2))
    dist = torch.clamp(dist, min=0.0)  # numerical stability

    # Alternative (kept for quick rollback):
    # dist = torch.cdist(src, dst, p=2) ** 2
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Gather points by index.

    Args:
        points: Input tensor with shape `(B, N, C)`.
        idx: Index tensor with shape `(B, S)` or `(B, S, K)`.

    Returns:
        Gathered tensor with shape:
        - `(B, S, C)` for `(B, S)` indices
        - `(B, S, K, C)` for `(B, S, K)` indices

    Notes:
        This helper is the main batched gather primitive used by set abstraction
        blocks for both centroid selection and local neighborhood grouping.
    """
    b = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (idx.ndim - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1

    batch_indices = (
        torch.arange(b, dtype=torch.long, device=points.device)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    return points[batch_indices, idx, :]


def farthest_point_sample_batch(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Batched farthest point sampling (FPS).

    Args:
        xyz: Point cloud tensor with shape `(B, N, 3)`.
        npoint: Requested number of sampled indices per batch item.

    Returns:
        Sample indices tensor of shape `(B, S)`, where `S=min(npoint, N)`.

    Notes:
        Sampling is performed independently for each batch item.
        This implementation is intentionally lightweight and does not depend on
        PyTorch3D, because it is used inside the PointNet++ encoder itself.
    """
    device = xyz.device
    b, n, _ = xyz.shape
    npoint = min(npoint, n)

    centroids = torch.zeros((b, npoint), dtype=torch.long, device=device)
    distance = torch.full((b, n), 1e10, device=device)
    farthest = torch.randint(0, n, (b,), dtype=torch.long, device=device)
    batch_indices = torch.arange(b, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(b, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1)[1]

    # Repeat indices if n < requested npoint.
    if centroids.shape[1] < npoint:
        repeat_n = npoint - centroids.shape[1]
        extra_idx = centroids[
            :, torch.randint(0, centroids.shape[1], (repeat_n,), device=device)
        ]
        centroids = torch.cat([centroids, extra_idx], dim=1)
    return centroids


def knn_point(k: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """
    Find k-nearest neighbors in `xyz` for each query point in `new_xyz`.

    Args:
        k: Number of neighbors to retrieve (clamped to `N`).
        xyz: Reference cloud tensor of shape `(B, N, 3)`.
        new_xyz: Query points tensor of shape `(B, S, 3)`.
    Returns:
        Neighbor index tensor of shape `(B, S, k')`, where `k'=min(k, N)`.

    Notes:
        This function returns indices only. Gathering of coordinates/features is
        performed later by `index_points(...)`.
    """
    k = min(k, xyz.shape[1])
    dist = square_distance(new_xyz, xyz)
    _, idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=False)
    return idx


def query_ball_point(
    radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor
) -> torch.Tensor:
    """
    Group neighbors inside a fixed-radius ball around each query point.

    Args:
        radius: Ball radius in the same coordinate units as `xyz`.
        nsample: Maximum number of neighbors to keep per query.
        xyz: Reference cloud tensor `(B, N, 3)`.
        new_xyz: Query points `(B, S, 3)`.

    Returns:
        Neighbor index tensor `(B, S, K)` where `K=min(nsample, N)`.
        If a query has fewer than `K` in-radius neighbors, indices are padded by
        repeating the first valid neighbor. If no in-radius neighbor exists, the
        nearest point from `xyz` is used as fallback.
    """
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    if nsample <= 0:
        raise ValueError(f"nsample must be positive, got {nsample}")

    b, n, _ = xyz.shape
    _, s, _ = new_xyz.shape
    k = min(nsample, n)

    sqrdists = square_distance(new_xyz, xyz)  # (B, S, N)
    inside = sqrdists <= (radius * radius)  # (B, S, N)

    # Mask out-of-radius points and pick nearest in-radius K points.
    masked_dists = sqrdists.masked_fill(~inside, float("inf"))
    _, group_idx = torch.topk(
        masked_dists, k=k, dim=-1, largest=False, sorted=False
    )  # (B, S, K)

    # For queries without enough in-radius points, replace invalid slots
    # by the first valid neighbor; if none exists, fallback to global nearest.
    gathered_inside = inside.gather(dim=-1, index=group_idx)  # (B, S, K)
    has_any_inside = inside.any(dim=-1)  # (B, S)
    nearest_any = torch.argmin(sqrdists, dim=-1)  # (B, S)

    # First valid in-radius index among selected neighbors (or nearest_any fallback).
    first_idx = group_idx[:, :, 0]
    first_valid = torch.where(has_any_inside, first_idx, nearest_any)  # (B, S)
    first_valid_exp = first_valid.unsqueeze(-1).expand(-1, -1, k)  # (B, S, K)

    group_idx = torch.where(gathered_inside, group_idx, first_valid_exp)
    return group_idx


class PointNetSetAbstraction(nn.Module):
    """
    PointNet++ set abstraction (SA) block with selectable grouping.

    The block performs:
    1. Point sampling (FPS) unless `group_all=True`.
    2. Local neighborhood grouping (kNN or ball query) around sampled points.
    3. Shared MLP over grouped features.
    4. Max pooling over neighborhood dimension.
    """

    def __init__(
        self,
        npoint: Optional[int],
        in_channels: int,
        mlp_channels: List[int],
        k: Optional[int] = None,
        grouping_method: Literal["knn", "ball_query"] = "knn",
        radius: Optional[float] = None,
        nsample: Optional[int] = None,
        group_all: bool = False,
    ) -> None:
        """
        Initialize a set abstraction block.

        Args:
            npoint: Number of sampled centroids `S` for local grouping.
                Required when `group_all=False`.
            k: Number of neighbors per centroid for `grouping_method="knn"`.
            grouping_method: Grouping type, `"knn"` or `"ball_query"`.
            radius: Ball radius for `grouping_method="ball_query"`.
            nsample: Max neighbors for `grouping_method="ball_query"`.
            in_channels: Input channel count passed to the MLP.
                Usually `3 + C_in` when concatenating normalized xyz and features.
            mlp_channels: Output channel sizes for shared MLP layers.
            group_all: If `True`, aggregate all points into one global group.
        """
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.grouping_method = grouping_method
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all

        layers = []
        last_c = in_channels
        for out_c in mlp_channels:
            layers.append(nn.Conv2d(last_c, out_c, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            last_c = out_c
        self.mlp = nn.Sequential(*layers)

    def forward(
        self, xyz: torch.Tensor, points: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: Point coordinates `(B, N, 3)`.
            points: Optional point features `(B, N, C)`.
                If `None`, only geometry is used.
        Returns:
            new_xyz: Sampled centroids `(B, S, 3)`; `S=1` in `group_all` mode.
            new_points: Aggregated features `(B, S, C_out)`.

        Raises:
            ValueError: If `group_all=False` and `npoint`/`k` are missing.

        Processing steps:
        1. Sample centroids or create one global group.
        2. Collect local neighborhoods around centroids.
        3. Concatenate normalized xyz with optional incoming features.
        4. Apply shared MLP over grouped points.
        5. Max-pool over local neighborhood dimension.
        """
        b, n, _ = xyz.shape

        if self.group_all:
            s = 1
            new_xyz = xyz.mean(dim=1, keepdim=True)
            grouped_xyz = xyz.unsqueeze(1)  # (B, 1, N, 3)
            grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)
            if points is None:
                grouped = grouped_xyz_norm
            else:
                grouped_points = points.unsqueeze(1)  # (B, 1, N, C)
                grouped = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
        else:
            if self.npoint is None:
                raise ValueError("npoint must be set when group_all=False")
            s = min(self.npoint, n)
            fps_idx = farthest_point_sample_batch(xyz, s)  # (B, S)
            new_xyz = index_points(xyz, fps_idx)  # (B, S, 3)

            if self.grouping_method == "knn":
                if self.k is None:
                    raise ValueError("k must be set when grouping_method='knn'")
                group_idx = knn_point(self.k, xyz, new_xyz)  # (B, S, K)
            elif self.grouping_method == "ball_query":
                if self.radius is None or self.nsample is None:
                    raise ValueError(
                        "radius and nsample must be set when grouping_method='ball_query'"
                    )
                group_idx = query_ball_point(
                    self.radius, self.nsample, xyz, new_xyz
                )  # (B, S, K)
            else:
                raise ValueError(f"Unknown grouping_method: {self.grouping_method}")

            grouped_xyz = index_points(xyz, group_idx)  # (B, S, K, 3)
            grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)

            if points is None:
                grouped = grouped_xyz_norm
            else:
                grouped_points = index_points(points, group_idx)  # (B, S, K, C)
                grouped = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)

        # (B, S, K, C_in) -> (B, C_in, S, K)
        grouped = grouped.permute(0, 3, 1, 2).contiguous()
        grouped = self.mlp(grouped)
        # Max-pool over local neighborhood K.
        new_points = torch.max(grouped, dim=-1)[0]  # (B, C_out, S)
        new_points = new_points.permute(0, 2, 1).contiguous()  # (B, S, C_out)
        return new_xyz, new_points


class PointNetPPEncoder(nn.Module):
    """
    Lightweight PointNet++ encoder for one tooth point cloud.

    Architecture:
    - SA1: local abstraction from raw xyz
    - SA2: deeper local abstraction
    - SA3: global abstraction (`group_all=True`)

    Input shape:
        `(B, P, 3)`
    Output shape:
        `(B, D)` where `D=code_dim`
    """

    def __init__(
        self,
        code_dim: int = 256,
        grouping_method: Literal["knn", "ball_query"] = "knn",
        knn_k_sa1: int = 32,
        knn_k_sa2: int = 32,
        ball_radius_sa1: float = 0.08,
        ball_radius_sa2: float = 0.16,
        ball_nsample_sa1: int = 32,
        ball_nsample_sa2: int = 32,
    ) -> None:
        """
        Args:
            code_dim: Output embedding dimension per tooth.
            grouping_method: Local grouping type for SA1/SA2 (`"knn"` or `"ball_query"`).
            knn_k_sa1: k for SA1 when `grouping_method="knn"`.
            knn_k_sa2: k for SA2 when `grouping_method="knn"`.
            ball_radius_sa1: Radius for SA1 when `grouping_method="ball_query"`.
            ball_radius_sa2: Radius for SA2 when `grouping_method="ball_query"`.
            ball_nsample_sa1: Max neighbors for SA1 in ball-query mode.
            ball_nsample_sa2: Max neighbors for SA2 in ball-query mode.
        """
        super().__init__()
        self.sa1 = PointNetSetAbstraction(
            npoint=256,
            k=knn_k_sa1,
            grouping_method=grouping_method,
            radius=ball_radius_sa1,
            nsample=ball_nsample_sa1,
            in_channels=3,
            mlp_channels=[64, 64, 128],
            group_all=False,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=64,
            k=knn_k_sa2,
            grouping_method=grouping_method,
            radius=ball_radius_sa2,
            nsample=ball_nsample_sa2,
            in_channels=128 + 3,
            mlp_channels=[128, 128, 256],
            group_all=False,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            k=None,
            grouping_method="knn",
            radius=None,
            nsample=None,
            in_channels=256 + 3,
            mlp_channels=[256, 512, code_dim],
            group_all=True,
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Encode one batch of tooth clouds into latent vectors.

        Args:
            xyz: Tooth clouds tensor of shape `(B, P, 3)`.

        Returns:
            Encoded tensor of shape `(B, code_dim)`.

        Notes:
            The encoder consumes already centered/sampled per-tooth clouds.
            It does not handle variable point counts internally; the preprocessing
            pipeline is responsible for producing fixed `(P, 3)` inputs.
        """
        x1_xyz, x1_points = self.sa1(xyz, points=None)
        x2_xyz, x2_points = self.sa2(x1_xyz, points=x1_points)
        _, x3_points = self.sa3(x2_xyz, points=x2_points)
        # group_all=True -> one token per cloud.
        return x3_points.squeeze(1)
