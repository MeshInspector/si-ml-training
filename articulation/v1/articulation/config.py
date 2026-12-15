from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Experiment:
    name: str = "resnet18_depth_masks_quaternion"
    seed: int = 42
    output_dir: str = "runs"


@dataclass
class Data:
    root: str = "/data/articulation_v.1"
    split_file: str = "../inputs/splits/patient_seed42_85_15_0.json"
    input_size: list = field(default_factory=lambda: [640, 640])
    channel_contract: str = "articulation_v1"
    patient_mapping_file: str | None = None


@dataclass
class Split:
    train: float = .85
    val: float = .15
    test: float = 0.
    seed: int = 42
    group_by: str = "case_prefix"


@dataclass
class Features:
    masks: bool = True
    gap: bool = False
    fdi_embedding: bool = False
    fdi_embedding_dim: int = 4
    xy_coordinates: bool = False
    depth_scale_mm: float = 15.
    gap_scale_mm: float = 15.
    xy_scale_mm: float = 41.6


@dataclass
class Stem:
    strategy: str = "depth_priority"
    depth_weight_scale: float = 1.5
    auxiliary_init: str = "zeros"
    auxiliary_std_ratio: float = .01


@dataclass
class EmbeddingInit:
    std: float = .02


@dataclass
class Head:
    hidden_dims: list = field(default_factory=lambda: [256])
    activation: str = "relu"
    dropout: float = .1


@dataclass
class Model:
    backbone: str = "resnet18"
    pretrained: bool = True
    pool_size: int = 4
    shared_dim: int = 512
    shared_dropout: float = .1
    stem_init: Stem = field(default_factory=Stem)
    fdi_embedding_init: EmbeddingInit = field(default_factory=EmbeddingInit)
    rotation_representation: str = "quaternion"
    translation_scale_mm: float = 10.
    rotation_head: Head = field(default_factory=Head)
    translation_head: Head = field(default_factory=Head)


@dataclass
class Loss:
    geometry_weight: float = 1.
    rotation_weight: float = .1
    translation_weight: float = .1
    geometry_huber_delta_mm: float = 1.
    translation_normalization_mm: float = 10.
    translation_huber_delta_mm: float = 10.
    train_points: int = 1024
    eval_points: int = 4096


@dataclass
class Train:
    epochs: int = 100
    batch_size: int = 16
    num_workers: int = 8
    optimizer: str = "adamw"
    learning_rate: float = .0003
    weight_decay: float = .0001
    warmup_epochs: int = 5
    scheduler: str = "cosine"
    min_learning_rate: float = .000001
    precision: str = "amp"
    gradient_clip_norm: float = 1.
    early_stopping_patience: int = 20
    log_every_steps: int = 100
    gpu_preprocessing: bool = False
    device: str = "auto"


@dataclass
class Augmentation:
    enabled: bool = False


@dataclass
class Bootstrap:
    enabled: bool = True
    unit: str = "patient"
    repeats: int = 2000
    confidence: float = .95
    seed: int = 42


@dataclass
class Evaluation:
    split: str = "val"
    checkpoint_metric: str = "case_mean_surface_error_mm"
    bootstrap: Bootstrap = field(default_factory=Bootstrap)


@dataclass
class Logging:
    tensorboard: bool = True


@dataclass
class Config:
    experiment: Experiment = field(default_factory=Experiment)
    data: Data = field(default_factory=Data)
    split: Split = field(default_factory=Split)
    features: Features = field(default_factory=Features)
    model: Model = field(default_factory=Model)
    loss: Loss = field(default_factory=Loss)
    train: Train = field(default_factory=Train)
    augmentation: Augmentation = field(default_factory=Augmentation)
    evaluation: Evaluation = field(default_factory=Evaluation)
    logging: Logging = field(default_factory=Logging)

    def to_dict(self):
        return asdict(self)


def _update(obj, values, prefix=""):
    if not isinstance(values, dict):
        raise ValueError(f"{prefix or 'config'} must be a mapping")
    for key, value in values.items():
        path = f"{prefix}.{key}".strip(".")
        if key not in obj.__dataclass_fields__:
            raise ValueError(f"Unknown config field: {path}")
        previous = getattr(obj, key)
        if hasattr(previous, "__dataclass_fields__"):
            _update(previous, value, path)
        else:
            if previous is None:
                valid = value is None or isinstance(value, str)
            elif isinstance(previous, float):
                valid = type(value) in (float, int) and math.isfinite(value)
                value = float(value) if valid else value
            else:
                valid = type(value) is type(previous)
            if not valid:
                raise ValueError(f"Invalid value/type for {path}: {value!r}")
            setattr(obj, key, value)


def from_dict(values: dict) -> Config:
    cfg = Config()
    _update(cfg, values)
    validate(cfg)
    return cfg


def validate(c: Config):
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    require(c.data.input_size == [640, 640], "v1 pipeline requires input_size [640, 640]")
    require(c.data.channel_contract == "articulation_v1", "Unsupported channel_contract")
    require(c.split.group_by == "case_prefix", "Unsupported group_by")
    ratios = [c.split.train, c.split.val, c.split.test]
    require(all(x >= 0 for x in ratios) and math.isclose(sum(ratios), 1, abs_tol=1e-8), "Split ratios must sum to 1")
    require(c.split.train > 0 and c.split.val > 0, "Train and validation ratios must be positive")
    require(c.model.backbone in ("resnet18", "resnet34"), "Unsupported backbone")
    require(c.model.pool_size in (1, 4), "pool_size must be 1 or 4")
    require(c.model.rotation_representation in ("quaternion", "rotation_6d"), "Unsupported rotation representation")
    require(c.model.stem_init.strategy in ("depth_priority", "mean_repeat"), "Unsupported stem strategy")
    require(c.model.stem_init.auxiliary_init in ("zeros", "small_random"), "Unsupported auxiliary initialization")
    for name, v in [("shared", c.model.shared_dropout), ("rotation", c.model.rotation_head.dropout), ("translation", c.model.translation_head.dropout)]:
        require(0 <= v < 1, f"Invalid {name} dropout")
    for head in (c.model.rotation_head, c.model.translation_head):
        require(head.activation in ("relu", "gelu"), "Unsupported head activation")
        require(all(type(x) is int and x > 0 for x in head.hidden_dims), "Head dimensions must be positive integers")
    for x in (c.model.shared_dim, c.features.fdi_embedding_dim, c.loss.train_points, c.loss.eval_points, c.train.epochs, c.train.batch_size, c.train.early_stopping_patience, c.train.log_every_steps, c.evaluation.bootstrap.repeats):
        require(type(x) is int and x > 0, "Dimensions/counts must be positive integers")
    for x in (c.features.depth_scale_mm, c.features.gap_scale_mm, c.features.xy_scale_mm, c.model.translation_scale_mm, c.model.stem_init.depth_weight_scale, c.model.fdi_embedding_init.std, c.loss.geometry_huber_delta_mm, c.train.learning_rate, c.train.gradient_clip_norm):
        require(x > 0, "Scales and learning rates must be positive")
    require(all(x >= 0 for x in (c.loss.geometry_weight, c.loss.rotation_weight, c.loss.translation_weight, c.train.weight_decay, c.model.stem_init.auxiliary_std_ratio)), "Weights/scales cannot be negative")
    for name in ('translation_normalization_mm', 'translation_huber_delta_mm'):
        require(math.isfinite(getattr(c.loss, name)) and getattr(c.loss, name) > 0, f'loss.{name} must be finite and positive')
    beta = c.loss.translation_huber_delta_mm / c.loss.translation_normalization_mm
    require(math.isfinite(beta) and beta > 0, 'Translation SmoothL1 beta must be finite and positive')
    require(c.loss.geometry_weight + c.loss.rotation_weight + c.loss.translation_weight > 0, "At least one loss must be enabled")
    require(c.train.num_workers >= 0 and c.train.warmup_epochs >= 0, "Negative workers/warmup")
    require(0 <= c.train.min_learning_rate <= c.train.learning_rate, "Invalid min_learning_rate")
    require(c.train.optimizer == "adamw" and c.train.scheduler == "cosine", "Only AdamW/cosine supported")
    require(c.train.precision in ("amp", "fp32"), "Unsupported precision")
    require(not c.augmentation.enabled, "Online geometric augmentation is not implemented")
    require(c.evaluation.split in ("train", "val", "test"), "Invalid evaluation split")
    require(c.evaluation.checkpoint_metric == "case_mean_surface_error_mm", "Unsupported checkpoint metric")
    require(c.evaluation.bootstrap.unit == "patient" and 0 < c.evaluation.bootstrap.confidence < 1, "Invalid bootstrap configuration")
    require(bool(c.experiment.name) and Path(c.experiment.name).name == c.experiment.name and c.experiment.name not in (".", ".."), "Experiment name must be a directory name")


def _read_yaml(path: Path, seen=None) -> dict:
    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen:
        raise ValueError("Cyclic config inheritance")
    seen.add(path)
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(content, dict):
        raise ValueError("Config must be a YAML mapping")
    parent = content.pop("extends", None)
    base = _read_yaml(path.parent / parent, seen) if parent else {}
    return _merge(base, content)


def _merge(a, b):
    result = dict(a)
    for key, value in b.items():
        result[key] = _merge(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def load_config(path=None, overrides=(), run=None) -> Config:
    values = _read_yaml(Path(path)) if path else {}
    if 'experiments' in values:
        from .runner import load_series
        if not run:
            raise ValueError('Series config requires --run NAME_seedN for this command; use series to run multiple experiments')
        plans = load_series(path, overrides=overrides)
        matches = [c for c in plans if c.experiment.name == run]
        if not matches:
            raise ValueError(f'Unknown run: {run}')
        return matches[0]
    if run:
        raise ValueError('--run is only supported with an experiments config')
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError("--set requires dotted.key=value")
        target = values
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = yaml.safe_load(value)
    return from_dict(values)


def resolve_path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p
