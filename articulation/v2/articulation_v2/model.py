from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights

from .data import FDI_MAPS, build_fdi_relations
from .geometry import normalize_quaternion, quaternion_to_matrix, rotation_6d_to_matrix, matrix_to_quaternion


def single_channel_names(cfg):
    names = ["upper_depth", "lower_depth", "upper_mask", "lower_mask"]
    if cfg.features.gap:
        names += ["gap", "gap_mask"]
    if cfg.model.position_encoding.xy_enabled:
        names += ["x", "y"]
    return names


def _resnet(backbone: str, pretrained: bool):
    constructor, weights = (resnet18, ResNet18_Weights.IMAGENET1K_V1) if backbone == "resnet18" else (resnet34, ResNet34_Weights.IMAGENET1K_V1)
    return constructor(weights=weights if pretrained else None)


def adapt_stem(original, names, cfg):
    conv = nn.Conv2d(len(names), original.out_channels, original.kernel_size, original.stride, original.padding, bias=False)
    mean = original.weight.detach().mean(1)
    with torch.no_grad():
        if cfg.strategy == "mean_repeat":
            conv.weight.copy_(mean[:, None].repeat(1, len(names), 1, 1) * (3 / len(names)))
        else:
            depth = mean * cfg.depth_weight_scale
            if cfg.auxiliary_init == "zeros": conv.weight.zero_()
            else: conv.weight.normal_(0, float(depth.std()) * cfg.auxiliary_std_ratio)
            for i, name in enumerate(names):
                if name in ("upper_depth", "lower_depth"): conv.weight[:, i].copy_(depth)
    return conv


def make_head(input_dim, output_dim, cfg):
    layers = []
    for size in cfg.hidden_dims:
        layers += [nn.Linear(input_dim, size), nn.ReLU() if cfg.activation == "relu" else nn.GELU(), nn.Dropout(cfg.dropout)]
        input_dim = size
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


def _masked_softmax_fp32(logits, valid, dim=-1):
    """Stable masked softmax; empty rows produce zeros instead of a uniform map."""
    logits = logits.float()
    valid = valid.bool()
    logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    weights = torch.softmax(logits, dim=dim) * valid.to(logits.dtype)
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(torch.finfo(logits.dtype).tiny)


class FineScaleLocalCorrelation(nn.Module):
    """Bidirectional masked local cosine correlation on the stride-16 map."""
    def __init__(self, cfg, xy_scale_mm):
        super().__init__()
        self.radius = cfg.radius
        self.temperature = cfg.temperature
        self.xy_scale_mm = xy_scale_mm
        self.projection = nn.Conv2d(256, cfg.projection_dim, 1, bias=False)
        offsets = [(dy, dx) for dy in range(-self.radius, self.radius + 1)
                   for dx in range(-self.radius, self.radius + 1)]
        self.offset_list = offsets
        self.offset_to_index = {offset: index for index, offset in enumerate(offsets)}
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32), persistent=False)
        self.register_buffer(
            'boundary_offsets',
            torch.tensor([abs(dy) == self.radius or abs(dx) == self.radius for dy, dx in offsets]),
            persistent=False,
        )
        self.channels_per_direction = len(offsets) + 6
        self.output_channels = 2 * self.channels_per_direction

    @staticmethod
    def _padding(x0, x1, y0, y1, width, height):
        return (x0, width - x1, y0, height - y1)

    def _volumes(self, upper, lower, upper_valid, lower_valid):
        """Compute S_delta(q) and exact R_delta(r)=S_-delta(r+delta)."""
        b, _, height, width = upper.shape
        count = len(self.offset_to_index)
        upper_similarity, upper_validity, upper_bounds = [], [], []
        lower_similarity = [None] * count
        lower_validity = [None] * count
        lower_bounds = [None] * count
        upper_mask = upper_valid[:, 0].bool()
        lower_mask = lower_valid[:, 0].bool()

        for index, (dy, dx) in enumerate(self.offset_list):
            qy0, qy1 = max(0, -dy), min(height, height - dy)
            qx0, qx1 = max(0, -dx), min(width, width - dx)
            ky0, ky1 = qy0 + dy, qy1 + dy
            kx0, kx1 = qx0 + dx, qx1 + dx
            similarity = (
                upper[:, :, qy0:qy1, qx0:qx1] *
                lower[:, :, ky0:ky1, kx0:kx1]
            ).sum(1)
            pair_valid = (
                upper_mask[:, qy0:qy1, qx0:qx1] &
                lower_mask[:, ky0:ky1, kx0:kx1]
            )
            bounds = torch.ones((qy1 - qy0, qx1 - qx0), dtype=torch.bool, device=upper.device)

            upper_pad = self._padding(qx0, qx1, qy0, qy1, width, height)
            upper_similarity.append(F.pad(similarity, upper_pad))
            upper_validity.append(F.pad(pair_valid, upper_pad))
            upper_bounds.append(F.pad(bounds, upper_pad))

            # The same pair is placed at the lower query r=q+delta and in the
            # channel for -delta. Reversing channels without this spatial shift
            # would implement the wrong R_delta(r).
            reverse_index = self.offset_to_index[(-dy, -dx)]
            lower_pad = self._padding(kx0, kx1, ky0, ky1, width, height)
            lower_similarity[reverse_index] = F.pad(similarity, lower_pad)
            lower_validity[reverse_index] = F.pad(pair_valid, lower_pad)
            lower_bounds[reverse_index] = F.pad(bounds, lower_pad)

        return (
            torch.stack(upper_similarity, 1), torch.stack(upper_validity, 1), torch.stack(upper_bounds, 0),
            torch.stack(lower_similarity, 1), torch.stack(lower_validity, 1), torch.stack(lower_bounds, 0),
        )

    def _direction(self, similarity, valid, in_bounds, query_valid, projection, prefix):
        probability = _masked_softmax_fp32(similarity / self.temperature, valid, dim=1)
        valid_count = valid.sum(1).float()
        in_bounds_count = in_bounds.sum(0).float().clamp_min(1).unsqueeze(0)
        has_valid = valid_count > 0
        uniform = valid.float() / valid_count[:, None].clamp_min(1)
        preference = probability - uniform

        cell_size_mm = 16. * projection[:, 0].float()
        dx_mm = self.offsets[:, 1][None, :, None, None] * cell_size_mm[:, None, None, None]
        dy_mm = -self.offsets[:, 0][None, :, None, None] * cell_size_mm[:, None, None, None]
        corrected_x_mm = (preference * dx_mm).sum(1)
        corrected_y_mm = (preference * dy_mm).sum(1)
        corrected_x = corrected_x_mm / self.xy_scale_mm
        corrected_y = corrected_y_mm / self.xy_scale_mm

        max_probability, argmax = probability.max(1)
        probability_baseline = torch.where(has_valid, valid_count.reciprocal(), torch.zeros_like(valid_count))
        max_probability_excess = (max_probability - probability_baseline) * has_valid
        maximum_similarity = similarity.masked_fill(~valid, -torch.inf).max(1).values
        maximum_similarity = torch.where(has_valid, maximum_similarity, torch.zeros_like(maximum_similarity))
        valid_fraction = (valid_count / in_bounds_count) * query_valid[:, 0].float()

        boundary = self.boundary_offsets
        boundary_probability = probability[:, boundary].sum(1)
        boundary_uniform = uniform[:, boundary].sum(1)
        boundary_excess = (boundary_probability - boundary_uniform) * has_valid
        boundary_argmax = boundary[argmax] & has_valid
        corrected_magnitude_mm = torch.sqrt(corrected_x_mm.square() + corrected_y_mm.square())

        valid_queries = has_valid.sum()
        diagnostics = {
            f'{prefix}_surface_queries': query_valid.sum().detach(),
            f'{prefix}_valid_queries': valid_queries.detach(),
            f'{prefix}_valid_keys': valid_count.sum().detach(),
            f'{prefix}_valid_key_fraction_sum': valid_fraction[has_valid].sum().detach(),
            f'{prefix}_max_probability_sum': max_probability[has_valid].sum().detach(),
            f'{prefix}_max_probability_excess_sum': max_probability_excess[has_valid].sum().detach(),
            f'{prefix}_max_similarity_sum': maximum_similarity[has_valid].sum().detach(),
            f'{prefix}_corrected_offset_mm_sum': corrected_magnitude_mm[has_valid].sum().detach(),
            f'{prefix}_boundary_argmax': boundary_argmax.sum().detach(),
            f'{prefix}_boundary_probability_excess_sum': boundary_excess[has_valid].sum().detach(),
        }
        features = torch.cat((
            probability,
            corrected_x[:, None], corrected_y[:, None],
            max_probability_excess[:, None], maximum_similarity[:, None],
            valid_fraction[:, None], has_valid[:, None].float(),
        ), 1)
        return features, diagnostics

    def forward(self, upper, lower, upper_valid, lower_valid, projection):
        dtype = upper.dtype
        projected = self.projection(torch.cat((upper, lower), 0)).float()
        projected = F.normalize(projected, dim=1, eps=1e-6)
        upper_projected, lower_projected = projected.chunk(2, 0)
        us, uv, ub, ls, lv, lb = self._volumes(
            upper_projected, lower_projected, upper_valid, lower_valid)
        upper_features, upper_diagnostics = self._direction(
            us, uv, ub, upper_valid, projection, 'upper_to_lower')
        lower_features, lower_diagnostics = self._direction(
            ls, lv, lb, lower_valid, projection, 'lower_to_upper')
        diagnostics = {**upper_diagnostics, **lower_diagnostics}
        return torch.cat((upper_features, lower_features), 1).to(dtype), diagnostics


class RelativeCrossAttention(nn.Module):
    """One pre-norm cross-attention/FFN block, reused in both directions."""
    def __init__(self, cfg, relative_bias: bool):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.heads, self.head_dim = h, d // h
        self.norm_q, self.norm_kv, self.norm_ff = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.out = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.dropout)
        self.ff = nn.Sequential(nn.Linear(d, cfg.ffn_dim), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.ffn_dim, d), nn.Dropout(cfg.dropout))
        self.relative_bias = nn.Parameter(torch.zeros(h, 39, 39)) if relative_bias else None
        coords = torch.stack(torch.meshgrid(torch.arange(20), torch.arange(20), indexing="ij"), -1).reshape(-1, 2)
        delta = coords[:, None] - coords[None, :] + 19
        self.register_buffer("relative_index", delta, persistent=False)

    def forward(self, query, context, query_valid, key_valid, return_attention=False):
        b, nq, d = query.shape
        nk = context.shape[1]
        q0, kv = self.norm_q(query), self.norm_kv(context)
        q = self.q(q0).reshape(b, nq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(kv).reshape(b, nk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(kv).reshape(b, nk, self.heads, self.head_dim).transpose(1, 2)
        logits = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.relative_bias is not None:
            if (nq, nk) != tuple(self.relative_index.shape[:2]):
                raise ValueError("Relative positional bias requires 20x20 query and context maps")
            idx = self.relative_index
            logits = logits + self.relative_bias[:, idx[..., 0], idx[..., 1]].unsqueeze(0)
        # QK may use autocast, while normalization stays explicit FP32. This also
        # makes the relative-bias and no-bias variants numerically consistent.
        attn = _masked_softmax_fp32(logits, key_valid[:, None, None, :])
        update = (attn.to(v.dtype) @ v).transpose(1, 2).reshape(b, nq, d)
        x = query + self.dropout(self.out(update))
        x = x * query_valid[..., None]
        x = (x + self.ff(self.norm_ff(x))) * query_valid[..., None]
        return (x, attn) if return_attention else x


class ToothCrossAttention(nn.Module):
    """Small pre-norm block shared by upper->lower and lower->upper updates."""
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.dim, cfg.attention_heads
        self.heads, self.head_dim = h, d // h
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.dropout)
        self.ff = nn.Sequential(
            nn.Linear(d, cfg.ffn_dim), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, d), nn.Dropout(cfg.dropout),
        )

    def forward(self, query, context, query_valid, key_valid):
        b, nq, d = query.shape
        nk = context.shape[1]
        q0, kv = self.norm_q(query), self.norm_kv(context)
        q = self.q(q0).reshape(b, nq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(kv).reshape(b, nk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(kv).reshape(b, nk, self.heads, self.head_dim).transpose(1, 2)
        logits = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        attention = _masked_softmax_fp32(logits, key_valid[:, None, None, :])
        update = (attention.to(v.dtype) @ v).transpose(1, 2).reshape(b, nq, d)
        x = (query + self.dropout(self.out(update))) * query_valid[..., None]
        return (x + self.ff(self.norm_ff(x))) * query_valid[..., None]


class ToothTokenBranch(nn.Module):
    """Compact FDI-aware readout over per-jaw F16 content features."""
    def __init__(self, cfg, fdi_maps):
        super().__init__()
        tc = cfg.model.tooth_tokens
        relations = build_fdi_relations(fdi_maps)['primary_counterpart_index']
        self.register_buffer('upper_to_lower', torch.tensor(relations['upper_to_lower'], dtype=torch.long), persistent=False)
        self.register_buffer('lower_to_upper', torch.tensor(relations['lower_to_upper'], dtype=torch.long), persistent=False)
        self.upper_embedding = nn.Embedding(17, tc.fdi_embedding_dim, padding_idx=0)
        self.lower_embedding = nn.Embedding(17, tc.fdi_embedding_dim, padding_idx=0)
        for embedding in (self.upper_embedding, self.lower_embedding):
            nn.init.normal_(embedding.weight, std=cfg.model.fdi_embedding_init.std)
            with torch.no_grad():
                embedding.weight[0].zero_()
        self.project = nn.Sequential(nn.Linear(256 + tc.fdi_embedding_dim + 8, tc.dim), nn.LayerNorm(tc.dim), nn.GELU())
        self.blocks = nn.ModuleList(ToothCrossAttention(tc) for _ in range(tc.blocks))
        self.upper_score = nn.Linear(tc.dim, 1)
        self.lower_score = nn.Linear(tc.dim, 1)
        nn.init.zeros_(self.upper_score.weight); nn.init.zeros_(self.upper_score.bias)
        nn.init.zeros_(self.lower_score.weight); nn.init.zeros_(self.lower_score.bias)
        self.output_dim = 2 * tc.dim + 32
        self.xy_scale = cfg.model.position_encoding.xy_scale_mm
        self.depth_scale = cfg.features.depth_scale_mm

    @staticmethod
    def _pool_content(features, ids):
        b, c, h, w = features.shape
        coarse = F.interpolate(ids[:, None].float(), size=(h, w), mode='nearest-exact')[:, 0].long().flatten(1)
        values = features.flatten(2).transpose(1, 2)
        # The membership matrix exists only at F16 resolution (40x40), not at
        # full image resolution. BMM avoids the highly contended CUDA atomics
        # produced by scatter_add over 256 feature channels.
        membership = F.one_hot(coarse, num_classes=17).transpose(1, 2).to(features.dtype)
        sums = torch.bmm(membership, values)
        # Keep counts exact enough under AMP: BF16 reductions lose unit
        # precision for sufficiently large regions.
        counts = membership.sum(dim=-1, keepdim=True, dtype=torch.float32)
        pooled = (sums.float() / counts.clamp_min(1)).to(features.dtype)
        return pooled[:, 1:], counts[:, 1:, 0] > 0

    def _metadata(self, ids, depth, projection):
        """Current-input centroids and relative areas without a dense tooth one-hot."""
        b, h, w = ids.shape
        # Work only on visible tooth pixels. This keeps exact full-resolution
        # centroids while avoiding four scatter passes over the much larger
        # background and without constructing Bx16xHxW one-hot masks.
        pixels = torch.nonzero(ids, as_tuple=False)
        sums = torch.zeros((3, b * 16), device=ids.device, dtype=torch.float32)
        counts = torch.zeros(b * 16, device=ids.device, dtype=torch.float32)
        if pixels.numel():
            batch_index, row, column = pixels.unbind(1)
            tooth_index = ids[batch_index, row, column] - 1
            group = batch_index * 16 + tooth_index
            ones = torch.ones(group.shape, device=ids.device, dtype=torch.float32)
            counts.scatter_add_(0, group, ones)
            sums[0].scatter_add_(0, group, column.float())
            sums[1].scatter_add_(0, group, row.float())
            sums[2].scatter_add_(0, group, depth[batch_index, 0, row, column].float())
        counts = counts.reshape(b, 16)
        means = sums.reshape(3, b, 16) / counts.clamp_min(1).unsqueeze(0)
        mm, ox, oy = (projection[:, i].float() for i in range(3))
        x = (means[0] + .5) * mm[:, None] - ox[:, None]
        y = (h - means[1] - .5) * mm[:, None] - oy[:, None]
        z = means[2]
        centroids = torch.stack((x / self.xy_scale, y / self.xy_scale,
                                 z / self.depth_scale), -1)
        visible_counts = counts
        present = visible_counts > 0
        centroids = centroids * present[..., None]
        area = visible_counts / visible_counts.sum(1, keepdim=True).clamp_min(1)
        return centroids, area[..., None], present

    @staticmethod
    def _counterpart(own_centroid, other_centroid, own_present, other_present, relation):
        target = relation[1:] - 1
        paired_centroid = other_centroid[:, target]
        paired_present = other_present[:, target]
        valid = own_present & paired_present
        delta = (own_centroid - paired_centroid) * valid[..., None]
        return delta, valid[..., None]

    @staticmethod
    def _readout(tokens, valid, scorer):
        weights = _masked_softmax_fp32(scorer(tokens).squeeze(-1), valid, dim=1).to(tokens.dtype)
        return (tokens * weights[..., None]).sum(1)

    def forward(self, upper_content, lower_content, batch):
        batch_size = upper_content.shape[0]
        pooled, coarse = self._pool_content(
            torch.cat((upper_content, lower_content), 0),
            torch.cat((batch['upper_ids'], batch['lower_ids']), 0),
        )
        upper_pooled, lower_pooled = pooled.split(batch_size, 0)
        upper_coarse, lower_coarse = coarse.split(batch_size, 0)
        centroids, areas, presence = self._metadata(
            torch.cat((batch['upper_ids'], batch['lower_ids']), 0),
            torch.cat((batch['upper_depth_local'], batch['lower_depth_local']), 0),
            torch.cat((batch['projection'], batch['projection']), 0),
        )
        upper_centroid, lower_centroid = centroids.split(batch_size, 0)
        upper_area, lower_area = areas.split(batch_size, 0)
        upper_present, lower_present = presence.split(batch_size, 0)
        upper_delta, upper_counterpart = self._counterpart(upper_centroid, lower_centroid, upper_present, lower_present, self.upper_to_lower)
        lower_delta, lower_counterpart = self._counterpart(lower_centroid, upper_centroid, lower_present, upper_present, self.lower_to_upper)
        indices = torch.arange(1, 17, device=upper_content.device)
        upper_embedding = self.upper_embedding(indices).unsqueeze(0).expand(upper_content.shape[0], -1, -1)
        lower_embedding = self.lower_embedding(indices).unsqueeze(0).expand(lower_content.shape[0], -1, -1)
        upper = self.project(torch.cat((upper_pooled, upper_embedding, upper_centroid.to(upper_pooled.dtype),
                                        upper_area.to(upper_pooled.dtype), upper_delta.to(upper_pooled.dtype),
                                        upper_counterpart.to(upper_pooled.dtype)), -1)) * upper_present[..., None]
        lower = self.project(torch.cat((lower_pooled, lower_embedding, lower_centroid.to(lower_pooled.dtype),
                                        lower_area.to(lower_pooled.dtype), lower_delta.to(lower_pooled.dtype),
                                        lower_counterpart.to(lower_pooled.dtype)), -1)) * lower_present[..., None]
        for block in self.blocks:
            old_upper, old_lower = upper, lower
            upper = block(old_upper, old_lower, upper_present, lower_present)
            lower = block(old_lower, old_upper, lower_present, upper_present)
        readout = torch.cat((self._readout(upper, upper_present, self.upper_score),
                             self._readout(lower, lower_present, self.lower_score),
                             upper_present.to(upper.dtype), lower_present.to(lower.dtype)), -1)
        diagnostics = {
            'upper_full_resolution_visible_teeth': upper_present.sum().detach(),
            'lower_full_resolution_visible_teeth': lower_present.sum().detach(),
            'upper_coarse_visible_teeth': (upper_present & upper_coarse).sum().detach(),
            'lower_coarse_visible_teeth': (lower_present & lower_coarse).sum().detach(),
            'upper_coarse_missing_teeth': (upper_present & ~upper_coarse).sum().detach(),
            'lower_coarse_missing_teeth': (lower_present & ~lower_coarse).sum().detach(),
            'upper_counterpart_valid': upper_counterpart.sum().detach(),
            'lower_counterpart_valid': lower_counterpart.sum().detach(),
        }
        return readout, diagnostics


class Fusion(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.GroupNorm(16, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.GroupNorm(16, out_channels), nn.GELU(),
        )
    def forward(self, x): return self.net(x)


class SpatialPool(nn.Module):
    def __init__(self, mode):
        super().__init__(); self.mode = mode
        self.logits = nn.Conv2d(256, 1, 1) if mode == "spatial_masked_attention" else None
        if self.logits is not None: nn.init.zeros_(self.logits.weight); nn.init.zeros_(self.logits.bias)

    def forward(self, x, valid):
        # 40x40 -> sixteen non-overlapping 10x10 regions.
        b, c, _, _ = x.shape
        xr = x.reshape(b, c, 4, 10, 4, 10).permute(0, 2, 4, 1, 3, 5).reshape(b, 16, c, 100)
        mr = valid.reshape(b, 1, 4, 10, 4, 10).permute(0, 2, 4, 1, 3, 5).reshape(b, 16, 1, 100)
        if self.mode == "spatial_avg": pooled = xr.mean(-1)
        elif self.mode == "spatial_masked_avg":
            pooled = (xr * mr).sum(-1) / mr.sum(-1).clamp_min(1)
        else:
            raw = self.logits(x).reshape(b, 1, 4, 10, 4, 10).permute(0, 2, 4, 1, 3, 5).reshape(b, 16, 1, 100)
            weights = _masked_softmax_fp32(raw, mr.bool()).to(xr.dtype)
            pooled = (xr * weights).sum(-1)
        return pooled.reshape(b, -1)


class SingleEncoder(nn.Module):
    def __init__(self, cfg, pretrained):
        super().__init__(); self.names = single_channel_names(cfg)
        self.backbone = _resnet(cfg.model.backbone, pretrained)
        self.backbone.conv1 = adapt_stem(self.backbone.conv1, self.names, cfg.model.stem_init)
        self.backbone.avgpool = nn.AdaptiveAvgPool2d((cfg.model.pool_size, cfg.model.pool_size)); self.backbone.fc = nn.Identity()
        self.output_dim = 512 * cfg.model.pool_size ** 2
    def forward(self, batch): return self.backbone(batch["image"])


class DualJawEncoder(nn.Module):
    def __init__(self, cfg, pretrained, fdi_maps):
        super().__init__(); base = _resnet(cfg.model.backbone, pretrained)
        mean = base.conv1.weight.detach().mean(1)
        def stem():
            conv = nn.Conv2d(2, 64, 7, 2, 3, bias=False)
            with torch.no_grad(): conv.weight.zero_(); conv.weight[:, 0].copy_(mean * 3)
            return nn.Sequential(conv, copy.deepcopy(base.bn1), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        self.upper_stem, self.lower_stem = stem(), stem()
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.proj16 = nn.Conv2d(256, 256, 1); self.proj32 = nn.Conv2d(512, 256, 1)
        pe = cfg.model.position_encoding
        self.xy_mlp = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 256)) if pe.xy_enabled else None
        self.jaw_embedding = nn.Parameter(torch.empty(2, 256)) if pe.jaw_embedding_enabled else None
        if self.jaw_embedding is not None: nn.init.normal_(self.jaw_embedding, std=.02)
        it = cfg.model.interaction
        self.blocks = nn.ModuleList([RelativeCrossAttention(it, pe.relative_bias_enabled) for _ in range(it.blocks)]) if it.mode == "cross_attention" else nn.ModuleList()
        self.local_correlation = FineScaleLocalCorrelation(
            it.local_correlation, pe.xy_scale_mm) if it.local_correlation.enabled else None
        self.attention_displacement = pe.attention_displacement_enabled
        token_axis = torch.linspace(-1, 1, 20)
        token_y, token_x = torch.meshgrid(token_axis, token_axis, indexing="ij")
        self.register_buffer("token_xy", torch.stack((token_x, token_y), -1).reshape(-1, 2), persistent=False)
        pair = 4 if it.pairwise_features else 2
        correlation_channels = self.local_correlation.output_channels if self.local_correlation is not None else 0
        self.fuse16 = Fusion(256 * pair + correlation_channels)
        self.fuse32 = Fusion(256 * pair + (4 if self.attention_displacement else 0))
        self.fuse_scales = Fusion(512)
        self.pool = SpatialPool(cfg.model.pooling.mode)
        self.tooth_branch = ToothTokenBranch(cfg, fdi_maps) if cfg.model.tooth_tokens.enabled else None
        self.output_dim = 256 * 16 + 32
        self.cfg = cfg

    def _encode(self, image):
        upper = torch.stack((image[:, 0], image[:, 2]), 1); lower = torch.stack((image[:, 1], image[:, 3]), 1)
        u, l = self.upper_stem(upper), self.lower_stem(lower)
        x = torch.cat((u, l), 0); x = self.layer1(x); x = self.layer2(x); f16 = self.layer3(x); f32 = self.layer4(f16)
        return tuple(t.chunk(2, 0) for t in (f16, f32))

    def _position(self, batch, size, dtype):
        if self.xy_mlp is None: return None
        xy = F.interpolate(batch["xy"], size=(size, size), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return self.xy_mlp(xy.to(dtype)).permute(0, 3, 1, 2)

    def _pair(self, u, l):
        xs = [u, l]
        if self.cfg.model.interaction.pairwise_features: xs += [(u-l).abs(), u*l]
        return torch.cat(xs, 1)

    def _displacement(self, attention, query_valid, key_valid, dtype):
        """Expected matched-key offset (dx, dy) for every 20x20 query token."""
        weights = attention.mean(1)
        xy = self.token_xy.to(attention.device)
        matched_xy = weights @ xy
        valid = query_valid & key_valid.any(-1, keepdim=True)
        delta = (matched_xy - xy.unsqueeze(0)) * valid.unsqueeze(-1)
        return delta.transpose(1, 2).reshape(delta.shape[0], 2, 20, 20).to(dtype)

    def forward(self, batch):
        (u16, l16), (u32, l32) = self._encode(batch["image"])
        u16_content,l16_content,u32,l32 = self.proj16(u16),self.proj16(l16),self.proj32(u32),self.proj32(l32)
        tooth = self.tooth_branch(u16_content, l16_content, batch) if self.tooth_branch is not None else None
        um=batch["upper_mask"].float(); lm=batch["lower_mask"].float()
        uv16=F.adaptive_max_pool2d(um,(40,40)).bool(); lv16=F.adaptive_max_pool2d(lm,(40,40)).bool()
        uv32=F.adaptive_max_pool2d(um,(20,20)).bool(); lv32=F.adaptive_max_pool2d(lm,(20,20)).bool()
        correlation, correlation_diagnostics = (None, None)
        if self.local_correlation is not None:
            correlation, correlation_diagnostics = self.local_correlation(
                u16_content, l16_content, uv16, lv16, batch['projection'])
        u16,l16 = u16_content,l16_content
        p16,p32 = self._position(batch,40,u16.dtype),self._position(batch,20,u32.dtype)
        if p16 is not None: u16,l16,u32,l32=u16+p16,l16+p16,u32+p32,l32+p32
        if self.jaw_embedding is not None:
            u16=u16+self.jaw_embedding[0,None,:,None,None]; l16=l16+self.jaw_embedding[1,None,:,None,None]
            u32=u32+self.jaw_embedding[0,None,:,None,None]; l32=l32+self.jaw_embedding[1,None,:,None,None]
        displacements = None
        if self.blocks:
            u=u32.flatten(2).transpose(1,2); l=l32.flatten(2).transpose(1,2); uq=uv32.flatten(1); lq=lv32.flatten(1)
            for index, block in enumerate(self.blocks):
                old_u,old_l=u,l
                need_attention = self.attention_displacement and index == len(self.blocks)-1
                upper_result=block(old_u,old_l,uq,lq,return_attention=need_attention)
                lower_result=block(old_l,old_u,lq,uq,return_attention=need_attention)
                if need_attention:
                    u, upper_attention = upper_result
                    l, lower_attention = lower_result
                    displacements = torch.cat((
                        self._displacement(upper_attention, uq, lq, u32.dtype),
                        self._displacement(lower_attention, lq, uq, l32.dtype),
                    ), 1)
                else:
                    u, l = upper_result, lower_result
            u32,l32=u.transpose(1,2).reshape_as(u32),l.transpose(1,2).reshape_as(l32)
        fine_inputs = self._pair(u16,l16)
        if correlation is not None: fine_inputs = torch.cat((fine_inputs, correlation), 1)
        fine=self.fuse16(fine_inputs)
        coarse_inputs = self._pair(u32,l32)
        if displacements is not None: coarse_inputs = torch.cat((coarse_inputs, displacements), 1)
        coarse=self.fuse32(coarse_inputs)
        valid16=uv16|lv16; fine=fine*valid16; coarse=coarse*(uv32|lv32)
        fused=self.fuse_scales(torch.cat((fine,F.interpolate(coarse,(40,40),mode="bilinear",align_corners=False)),1))*valid16
        spatial=self.pool(fused,valid16)
        occupancy=torch.cat((F.adaptive_avg_pool2d(um,(4,4)).flatten(1),F.adaptive_avg_pool2d(lm,(4,4)).flatten(1)),1)
        encoding = torch.cat((spatial,occupancy),1)
        if tooth is None and correlation_diagnostics is None: return encoding
        return encoding, tooth, correlation_diagnostics


class ArticulationModel(nn.Module):
    def __init__(self, cfg, pretrained=None, fdi_maps=FDI_MAPS):
        super().__init__(); self.cfg=cfg
        use_pretrained=cfg.model.pretrained if pretrained is None else pretrained
        self.encoder=SingleEncoder(cfg,use_pretrained) if cfg.model.architecture=="single_encoder" else DualJawEncoder(cfg,use_pretrained,fdi_maps)
        self.channel_names=single_channel_names(cfg) if cfg.model.architecture=="single_encoder" else ["upper_depth","lower_depth","upper_mask","lower_mask"]
        self.shared=nn.Sequential(nn.Linear(self.encoder.output_dim,cfg.model.shared_dim),nn.ReLU(),nn.Dropout(cfg.model.shared_dropout))
        if cfg.model.tooth_tokens.enabled:
            self.tooth_adapter = nn.Sequential(
                nn.Linear(self.encoder.tooth_branch.output_dim, cfg.model.shared_dim),
                nn.Dropout(cfg.model.tooth_tokens.dropout),
            )
            with torch.no_grad():
                self.tooth_adapter[0].weight.normal_(0, .001)
                self.tooth_adapter[0].bias.zero_()
        else:
            self.tooth_adapter = None
        self.rotation_head=make_head(cfg.model.shared_dim,4 if cfg.model.rotation_representation=="quaternion" else 6,cfg.model.rotation_head)
        self.translation_head=make_head(cfg.model.shared_dim,3,cfg.model.translation_head)
        with torch.no_grad():
            for head in (self.rotation_head,self.translation_head): head[-1].weight.normal_(0,.001); head[-1].bias.zero_()
            self.rotation_head[-1].bias[0]=1
            if cfg.model.rotation_representation=="rotation_6d": self.rotation_head[-1].bias[4]=1

    def assembled_input(self,batch): return batch["image"]
    def forward(self,batch):
        encoded = self.encoder(batch)
        tooth, local_diagnostics = None, None
        if isinstance(encoded, tuple):
            encoded, tooth, local_diagnostics = encoded
        x = self.shared(encoded)
        if self.tooth_adapter is not None:
            tooth_readout, tooth_diagnostics = tooth
            x = x + self.tooth_adapter(tooth_readout)
        raw_r=self.rotation_head(x); raw_t=self.translation_head(x)
        with torch.autocast(device_type=x.device.type,enabled=False):
            if self.cfg.model.rotation_representation=="quaternion": q,bad=normalize_quaternion(raw_r); r=quaternion_to_matrix(q)
            else: r,bad=rotation_6d_to_matrix(raw_r); q=matrix_to_quaternion(r.detach())
            t=raw_t.float()*self.cfg.model.translation_scale_mm
        result = {"rotation":r,"quaternion":q,"translation":t,"degenerate_rotation":bad}
        if tooth is not None:
            result['tooth_token_diagnostics'] = tooth_diagnostics
        if local_diagnostics is not None:
            result['local_correlation_diagnostics'] = local_diagnostics
        return result
