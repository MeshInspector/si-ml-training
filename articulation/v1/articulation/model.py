from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights

from .data import channel_names
from .geometry import normalize_quaternion, quaternion_to_matrix, rotation_6d_to_matrix, matrix_to_quaternion


def adapt_stem(original, names, cfg):
    conv = nn.Conv2d(len(names), original.out_channels, original.kernel_size, original.stride, original.padding, bias=False)
    mean = original.weight.detach().mean(1)
    with torch.no_grad():
        if cfg.strategy == 'mean_repeat':
            conv.weight.copy_(mean[:, None].repeat(1, len(names), 1, 1)*(3/len(names)))
        else:
            depths = mean*cfg.depth_weight_scale
            if cfg.auxiliary_init == 'zeros':
                conv.weight.zero_()
            else:
                conv.weight.normal_(0, float(depths.std())*cfg.auxiliary_std_ratio)
            for i, name in enumerate(names):
                if name in ('upper_depth', 'lower_depth'):
                    conv.weight[:, i].copy_(depths)
    return conv


def make_head(input_dim, output_dim, cfg):
    layers = []
    for size in cfg.hidden_dims:
        layers.extend([nn.Linear(input_dim, size), nn.ReLU() if cfg.activation == 'relu' else nn.GELU(), nn.Dropout(cfg.dropout)])
        input_dim = size
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class ArticulationModel(nn.Module):
    def __init__(self, cfg, pretrained=None):
        super().__init__()
        self.cfg = cfg
        self.channel_names = channel_names(cfg.features)
        use_pretrained = cfg.model.pretrained if pretrained is None else pretrained
        constructor, weights = (resnet18, ResNet18_Weights.IMAGENET1K_V1) if cfg.model.backbone == 'resnet18' else (resnet34, ResNet34_Weights.IMAGENET1K_V1)
        self.backbone = constructor(weights=weights if use_pretrained else None)
        self.backbone.conv1 = adapt_stem(self.backbone.conv1, self.channel_names, cfg.model.stem_init)
        self.backbone.avgpool = nn.AdaptiveAvgPool2d((cfg.model.pool_size, cfg.model.pool_size))
        self.backbone.fc = nn.Identity()
        self.shared = nn.Sequential(nn.Linear(512*cfg.model.pool_size**2, cfg.model.shared_dim), nn.ReLU(), nn.Dropout(cfg.model.shared_dropout))
        self.rotation_head = make_head(cfg.model.shared_dim, 4 if cfg.model.rotation_representation == 'quaternion' else 6, cfg.model.rotation_head)
        self.translation_head = make_head(cfg.model.shared_dim, 3, cfg.model.translation_head)
        self.embeddings = nn.ModuleDict()
        if cfg.features.fdi_embedding:
            for side in ['upper', 'lower']:
                embedding = nn.Embedding(17, cfg.features.fdi_embedding_dim, padding_idx=0)
                nn.init.normal_(embedding.weight, std=cfg.model.fdi_embedding_init.std)
                with torch.no_grad():
                    embedding.weight[0].zero_()
                self.embeddings[side] = embedding
        with torch.no_grad():
            for head in [self.rotation_head, self.translation_head]:
                head[-1].weight.normal_(0, .001)
                head[-1].bias.zero_()
            self.rotation_head[-1].bias[0] = 1
            if cfg.model.rotation_representation == 'rotation_6d':
                self.rotation_head[-1].bias[4] = 1

    def assembled_input(self, batch):
        channels = [batch['image']]
        for side in ['upper', 'lower']:
            if side in self.embeddings:
                channels.append(self.embeddings[side](batch[side+'_ids']).permute(0, 3, 1, 2))
        return torch.cat(channels, dim=1)

    def forward(self, batch):
        x = self.shared(self.backbone(self.assembled_input(batch)))
        raw_rotation = self.rotation_head(x)
        raw_translation = self.translation_head(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.cfg.model.rotation_representation == 'quaternion':
                quaternion, invalid = normalize_quaternion(raw_rotation)
                rotation = quaternion_to_matrix(quaternion)
            else:
                rotation, invalid = rotation_6d_to_matrix(raw_rotation)
                quaternion = matrix_to_quaternion(rotation.detach())
            translation = raw_translation.float()*self.cfg.model.translation_scale_mm
        return {'rotation': rotation, 'quaternion': quaternion, 'translation': translation, 'degenerate_rotation': invalid}
