from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    Compute batched squared Euclidean distances.

    Args:
        src: Source points `(B, N, 3)`.
        dst: Target points `(B, M, 3)`.

    Returns:
        Pairwise squared distances `(B, N, M)`.
    """
    src_norm = torch.sum(src**2, dim=-1, keepdim=True)  # (B, N, 1)
    dst_norm = torch.sum(dst**2, dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, M)
    dist = src_norm + dst_norm - 2.0 * torch.matmul(src, dst.transpose(1, 2))
    return torch.clamp(dist, min=0.0)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Gather batched points/features by indices.

    Args:
        points: Tensor `(B, N, C)`.
        idx: Indices `(B, S)` or `(B, S, K)`.

    Returns:
        Gathered tensor `(B, S, C)` or `(B, S, K, C)`.
    """
    bsz = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (idx.ndim - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_idx = (
        torch.arange(bsz, device=points.device, dtype=torch.long)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    return points[batch_idx, idx, :]


def farthest_point_sample_batch(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Batched farthest-point sampling.

    Args:
        xyz: Point cloud `(B, N, 3)`.
        npoint: Number of sampled points.

    Returns:
        Sampled indices `(B, S)`, where `S=min(npoint, N)`.
    """
    bsz, n, _ = xyz.shape
    s = min(int(npoint), int(n))
    device = xyz.device
    centroids = torch.zeros((bsz, s), dtype=torch.long, device=device)
    distance = torch.full((bsz, n), 1e10, device=device)
    farthest = torch.randint(0, n, (bsz,), dtype=torch.long, device=device)
    batch_idx = torch.arange(bsz, dtype=torch.long, device=device)

    for i in range(s):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest, :].view(bsz, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


def knn_point(k: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """
    Find k nearest neighbors in `xyz` for queries `new_xyz`.

    Args:
        k: Number of neighbors.
        xyz: Reference points `(B, N, 3)`.
        new_xyz: Query points `(B, S, 3)`.

    Returns:
        Neighbor indices `(B, S, K)` where `K=min(k, N)`.
    """
    k = min(int(k), int(xyz.shape[1]))
    dist = square_distance(new_xyz, xyz)
    _, idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=False)
    return idx


class PointNextSetAbstraction(nn.Module):
    """
    PointNext-like set abstraction block with FPS + kNN grouping.
    """

    def __init__(
        self,
        npoint: int,
        in_channels: int,
        out_channels: int,
        k_neighbors: int = 32,
    ) -> None:
        super().__init__()
        if npoint <= 0:
            raise ValueError(f"npoint must be > 0, got {npoint}")
        if in_channels < 0:
            raise ValueError(f"in_channels must be >= 0, got {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"out_channels must be > 0, got {out_channels}")
        if k_neighbors <= 0:
            raise ValueError(f"k_neighbors must be > 0, got {k_neighbors}")

        self.npoint = int(npoint)
        self.k_neighbors = int(k_neighbors)
        total_in = int(in_channels) + 3
        self.local_mlp = nn.Sequential(
            nn.Conv2d(total_in, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        features: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: Coordinates `(B, N, 3)`.
            features: Optional features `(B, N, C)`.

        Returns:
            new_xyz: Sampled coordinates `(B, S, 3)`.
            new_features: Aggregated features `(B, S, Cout)`.
        """
        bsz, n, _ = xyz.shape
        s = min(self.npoint, n)

        fps_idx = farthest_point_sample_batch(xyz, s)
        new_xyz = index_points(xyz, fps_idx)  # (B, S, 3)
        group_idx = knn_point(self.k_neighbors, xyz, new_xyz)  # (B, S, K)

        grouped_xyz = index_points(xyz, group_idx)  # (B, S, K, 3)
        grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)

        if features is None:
            grouped = grouped_xyz_norm
        else:
            grouped_feat = index_points(features, group_idx)  # (B, S, K, C)
            grouped = torch.cat([grouped_xyz_norm, grouped_feat], dim=-1)

        grouped = grouped.permute(0, 3, 1, 2).contiguous()  # (B, Cin, S, K)
        grouped = self.local_mlp(grouped)
        new_features = (
            torch.max(grouped, dim=-1)[0].permute(0, 2, 1).contiguous()
        )  # (B, S, Cout)
        return new_xyz, new_features


class PointNextResidualMLPBlock(nn.Module):
    """
    Residual MLP block used inside PointNext stages.
    """

    def __init__(
        self, dim: int, expansion_ratio: float = 4.0, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if expansion_ratio <= 1.0:
            raise ValueError(f"expansion_ratio must be > 1.0, got {expansion_ratio}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0,1), got {dropout}")

        hidden = int(round(float(dim) * float(expansion_ratio)))
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = self.fc1(y)
        y = self.act(y)
        y = self.drop1(y)
        y = self.fc2(y)
        y = self.drop2(y)
        return x + y


class PointNextToothEncoder(nn.Module):
    """
    PointNext-like per-tooth encoder.

    Input:  `(B, P, 3)`
    Output: `(B, code_dim)`
    """

    def __init__(
        self,
        code_dim: int = 256,
        sa1_npoint: int = 256,
        sa2_npoint: int = 64,
        k_neighbors: int = 32,
        stage_dims: tuple[int, int] = (128, 256),
        blocks_per_stage: tuple[int, int] = (2, 2),
        expansion_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if code_dim <= 0:
            raise ValueError(f"code_dim must be > 0, got {code_dim}")
        if len(stage_dims) != 2 or any(int(v) <= 0 for v in stage_dims):
            raise ValueError(
                f"stage_dims must be tuple[int,int] with positive values, got {stage_dims}"
            )
        if len(blocks_per_stage) != 2 or any(int(v) < 0 for v in blocks_per_stage):
            raise ValueError(
                f"blocks_per_stage must be tuple[int,int] with non-negative values, got {blocks_per_stage}"
            )

        c1, c2 = int(stage_dims[0]), int(stage_dims[1])
        b1, b2 = int(blocks_per_stage[0]), int(blocks_per_stage[1])
        self.code_dim = int(code_dim)

        self.sa1 = PointNextSetAbstraction(
            npoint=int(sa1_npoint),
            in_channels=0,
            out_channels=c1,
            k_neighbors=int(k_neighbors),
        )
        self.sa2 = PointNextSetAbstraction(
            npoint=int(sa2_npoint),
            in_channels=c1,
            out_channels=c2,
            k_neighbors=int(k_neighbors),
        )
        self.stage1_blocks = nn.ModuleList(
            [
                PointNextResidualMLPBlock(
                    dim=c1,
                    expansion_ratio=float(expansion_ratio),
                    dropout=float(dropout),
                )
                for _ in range(b1)
            ]
        )
        self.stage2_blocks = nn.ModuleList(
            [
                PointNextResidualMLPBlock(
                    dim=c2,
                    expansion_ratio=float(expansion_ratio),
                    dropout=float(dropout),
                )
                for _ in range(b2)
            ]
        )

        self.out_head = nn.Sequential(
            nn.Linear(c2 * 2, c2),
            nn.LayerNorm(c2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(c2, self.code_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(
                f"points must have shape (B,P,3), got {tuple(points.shape)}"
            )

        xyz1, feat1 = self.sa1(points, None)
        for blk in self.stage1_blocks:
            feat1 = blk(feat1)

        _, feat2 = self.sa2(xyz1, feat1)
        for blk in self.stage2_blocks:
            feat2 = blk(feat2)

        mean_feat = feat2.mean(dim=1)
        max_feat = feat2.max(dim=1).values
        return self.out_head(torch.cat([mean_feat, max_feat], dim=-1))
