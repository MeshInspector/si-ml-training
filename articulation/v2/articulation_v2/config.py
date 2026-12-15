from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

@dataclass
class Experiment:
    name: str = "a0_single_r18"
    seed: int = 42
    output_dir: str = "runs"

@dataclass
class Data:
    root: str = "/data/articulation_v.1"
    split_file: str = "../inputs/splits/patient_seed42_85_15_0.json"
    manifest_file: str = "../inputs/splits/patient_seed42_85_15_0.manifest.json"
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
class LocalCorrelation:
    enabled: bool = False
    radius: int = 4
    projection_dim: int = 64
    temperature: float = .1

@dataclass
class Interaction:
    mode: str = "conv"
    dim: int = 256
    heads: int = 4
    blocks: int = 2
    ffn_dim: int = 1024
    dropout: float = .1
    pairwise_features: bool = False
    local_correlation: LocalCorrelation = field(default_factory=LocalCorrelation)

@dataclass
class PositionEncoding:
    relative_bias_enabled: bool = False
    xy_enabled: bool = False
    jaw_embedding_enabled: bool = False
    attention_displacement_enabled: bool = False
    xy_scale_mm: float = 41.6

@dataclass
class Pooling:
    mode: str = "spatial_masked_avg"
    spatial_size: int = 4

@dataclass
class ToothTokens:
    enabled: bool = False
    dim: int = 128
    fdi_embedding_dim: int = 16
    attention_heads: int = 4
    ffn_dim: int = 256
    blocks: int = 1
    dropout: float = .1

@dataclass
class Model:
    architecture: str = "single_encoder"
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
    interaction: Interaction = field(default_factory=Interaction)
    position_encoding: PositionEncoding = field(default_factory=PositionEncoding)
    pooling: Pooling = field(default_factory=Pooling)
    tooth_tokens: ToothTokens = field(default_factory=ToothTokens)

@dataclass
class GeometryContactWeighting:
    enabled: bool = False
    alpha: float = 3.
    sigma_mm: float = .75

@dataclass
class SignedGap:
    enabled: bool = False
    weight: float = .1
    huber_delta_mm: float = 1.

@dataclass
class Penetration:
    enabled: bool = False
    weight: float = .1
    tolerance_mm: float = .1
    huber_delta_mm: float = 1.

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
    geometry_contact_weighting: GeometryContactWeighting = field(default_factory=GeometryContactWeighting)
    signed_gap: SignedGap = field(default_factory=SignedGap)
    penetration: Penetration = field(default_factory=Penetration)

@dataclass
class Train:
    epochs: int = 100
    batch_size: int = 80
    gradient_accumulation_steps: int = 1
    num_workers: int = 8
    optimizer: str = "adamw"
    learning_rate: float = .0006
    weight_decay: float = .0001
    warmup_epochs: int = 5
    scheduler: str = "cosine"
    min_learning_rate: float = .000001
    precision: str = "amp"
    gradient_clip_norm: float = 1.
    early_stopping_patience: int = 20
    log_every_steps: int = 100
    gpu_preprocessing: bool = True
    device: str = "auto"

@dataclass
class UpperInplane:
    enabled: bool = False
    probability: float = .5
    max_rotation_deg: float = 5.
    max_translation_mm: float = 2.
    min_retained_fraction: float = .8
    max_attempts: int = 4

@dataclass
class UpperDepthShift:
    enabled: bool = False
    probability: float = .5
    max_translation_mm: float = 3.

@dataclass
class JawProbabilities:
    upper: float = .45
    lower: float = .45
    both: float = .10

@dataclass
class ToothTypeWeights:
    incisor: float = 1.
    canine: float = 1.
    premolar: float = 1.
    molar: float = 1.

@dataclass
class ToothDropout:
    enabled: bool = False
    probability: float = .30
    jaw_probabilities: JawProbabilities = field(default_factory=JawProbabilities)
    count_probabilities: list = field(default_factory=lambda: [.60, .30, .10])
    tooth_type_weights: ToothTypeWeights = field(default_factory=ToothTypeWeights)
    fdi_weight_overrides: dict = field(default_factory=dict)
    contiguous_probability: float = .70
    min_remaining_teeth: int = 10
    min_pixels_per_tooth: int = 64

@dataclass
class Augmentation:
    upper_inplane: UpperInplane = field(default_factory=UpperInplane)
    upper_depth_shift: UpperDepthShift = field(default_factory=UpperDepthShift)
    tooth_dropout: ToothDropout = field(default_factory=ToothDropout)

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
    penetration_tolerance_mm: float = .1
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
    def to_dict(self): return asdict(self)

def _update(obj, values, prefix=""):
    if not isinstance(values, dict): raise ValueError(f"{prefix or 'config'} must be a mapping")
    for key, value in values.items():
        path = f"{prefix}.{key}".strip(".")
        if key not in obj.__dataclass_fields__: raise ValueError(f"Unknown config field: {path}")
        old = getattr(obj, key)
        if hasattr(old, "__dataclass_fields__"): _update(old, value, path)
        else:
            valid = (value is None or isinstance(value, str)) if old is None else (type(value) in (float, int) and math.isfinite(value) if isinstance(old, float) else type(value) is type(old))
            if not valid: raise ValueError(f"Invalid value/type for {path}: {value!r}")
            setattr(obj, key, float(value) if isinstance(old, float) else value)

VALID_PERMANENT_FDI = {
    *(10 * quadrant + tooth for quadrant in range(1, 5) for tooth in range(1, 9))
}


def _canonicalize(cfg: Config):
    """Normalize free-form config mappings before validation/fingerprinting."""
    dropout = cfg.augmentation.tooth_dropout
    probabilities = dropout.count_probabilities
    if isinstance(probabilities, list):
        canonical_probabilities = []
        for value in probabilities:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid tooth_dropout count probability: {value!r}")
            canonical_probabilities.append(float(value))
        dropout.count_probabilities = canonical_probabilities
    overrides = dropout.fdi_weight_overrides
    if isinstance(overrides, dict):
        canonical = {}
        for raw_key, raw_value in overrides.items():
            if type(raw_key) is int:
                fdi = raw_key
            elif isinstance(raw_key, str) and raw_key.isdigit():
                fdi = int(raw_key)
            else:
                raise ValueError(f"Invalid tooth_dropout FDI key: {raw_key!r}")
            key = str(fdi)
            if key in canonical:
                raise ValueError(f"Duplicate tooth_dropout FDI after canonicalization: {key}")
            if type(raw_value) not in (int, float) or not math.isfinite(raw_value):
                raise ValueError(f"Invalid tooth_dropout FDI weight for {key}: {raw_value!r}")
            canonical[key] = float(raw_value)
        dropout.fdi_weight_overrides = dict(sorted(canonical.items(), key=lambda item: int(item[0])))


def from_dict(values: dict) -> Config:
    cfg = Config(); _update(cfg, values); _canonicalize(cfg); validate(cfg); return cfg

def validate(c: Config):
    def req(ok, msg):
        if not ok: raise ValueError(msg)
    req(c.data.input_size == [640, 640], "v1 pipeline requires input_size [640, 640]")
    req(c.data.channel_contract == "articulation_v1", "Unsupported channel_contract")
    req(c.split.group_by == "case_prefix", "Unsupported group_by")
    ratios = [c.split.train, c.split.val, c.split.test]
    req(all(x >= 0 for x in ratios) and math.isclose(sum(ratios), 1, abs_tol=1e-8), "Split ratios must sum to 1")
    req(c.split.train > 0 and c.split.val > 0, "Train and validation ratios must be positive")
    req(c.model.architecture in ("single_encoder", "dual_jaw"), "Unsupported model architecture")
    req(c.model.backbone in ("resnet18", "resnet34"), "Unsupported backbone")
    req(c.model.rotation_representation in ("quaternion", "rotation_6d"), "Unsupported rotation representation")
    req(c.model.stem_init.strategy in ("depth_priority", "mean_repeat"), "Unsupported stem strategy")
    req(c.model.stem_init.auxiliary_init in ("zeros", "small_random"), "Unsupported auxiliary initialization")
    req(c.model.interaction.mode in ("conv", "cross_attention"), "Unsupported interaction mode")
    req(c.model.pooling.mode in ("spatial_avg", "spatial_masked_avg", "spatial_masked_attention"), "Unsupported pooling mode")
    req(c.model.pooling.spatial_size == 4 and c.model.interaction.dim == 256, "v2 requires pooling 4 and interaction dim 256")
    req(c.model.interaction.dim % c.model.interaction.heads == 0, "Attention dimension must be divisible by heads")
    correlation = c.model.interaction.local_correlation
    req(type(correlation.radius) is int and 1 <= correlation.radius <= 8,
        "local_correlation radius must be an integer in [1, 8]")
    req(type(correlation.projection_dim) is int and 8 <= correlation.projection_dim <= 256 and
        correlation.projection_dim % 8 == 0,
        "local_correlation projection_dim must be a multiple of 8 in [8, 256]")
    req(math.isfinite(correlation.temperature) and correlation.temperature > 0,
        "local_correlation temperature must be finite and positive")
    req(not correlation.enabled or
        (c.model.architecture == "dual_jaw" and c.model.interaction.mode == "conv"),
        "local_correlation requires dual_jaw with conv interaction")
    tooth = c.model.tooth_tokens
    req(all(type(x) is int and x > 0 for x in (tooth.dim, tooth.fdi_embedding_dim, tooth.attention_heads, tooth.ffn_dim, tooth.blocks)), "Tooth-token dimensions and blocks must be positive integers")
    req(tooth.dim % tooth.attention_heads == 0, "Tooth-token dimension must be divisible by attention heads")
    req(0 <= tooth.dropout < 1, "Invalid tooth-token dropout")
    req(not tooth.enabled or c.model.architecture == "dual_jaw", "Tooth tokens are supported only by dual_jaw")
    req(c.features.masks and not c.features.fdi_embedding and not c.features.xy_coordinates, "v2 requires masks; FDI and legacy features.xy_coordinates are unsupported")
    if c.model.architecture == "dual_jaw": req(not c.features.gap, "gap=true is only supported by single_encoder")
    else:
        req(not c.model.position_encoding.jaw_embedding_enabled, "Jaw embedding is dual-only")
        req(c.model.interaction.mode == "conv", "Single encoder does not use interaction")
    if c.model.interaction.mode != "cross_attention": req(not c.model.position_encoding.relative_bias_enabled, "Relative bias requires cross_attention")
    if c.model.position_encoding.attention_displacement_enabled:
        req(c.model.architecture == "dual_jaw" and c.model.interaction.mode == "cross_attention", "Attention displacement requires dual cross_attention")
    for v in (c.model.shared_dropout, c.model.rotation_head.dropout, c.model.translation_head.dropout, c.model.interaction.dropout): req(0 <= v < 1, "Invalid dropout")
    for h in (c.model.rotation_head, c.model.translation_head):
        req(h.activation in ("relu", "gelu") and all(type(x) is int and x > 0 for x in h.hidden_dims), "Invalid head")
    ints = (c.model.shared_dim,c.loss.train_points,c.loss.eval_points,c.train.epochs,c.train.batch_size,c.train.gradient_accumulation_steps,c.train.early_stopping_patience,c.train.log_every_steps,c.evaluation.bootstrap.repeats,c.augmentation.upper_inplane.max_attempts,c.augmentation.tooth_dropout.min_remaining_teeth,c.augmentation.tooth_dropout.min_pixels_per_tooth,c.model.interaction.blocks,c.model.interaction.heads)
    req(all(type(x) is int and x > 0 for x in ints), "Counts must be positive integers")
    positives=(c.features.depth_scale_mm,c.features.gap_scale_mm,c.model.position_encoding.xy_scale_mm,c.model.fdi_embedding_init.std,c.model.translation_scale_mm,c.loss.geometry_huber_delta_mm,c.loss.translation_normalization_mm,c.loss.translation_huber_delta_mm,c.loss.geometry_contact_weighting.sigma_mm,c.loss.signed_gap.huber_delta_mm,c.loss.penetration.huber_delta_mm,c.train.learning_rate,c.train.gradient_clip_norm)
    req(all(x > 0 for x in positives), "Scales must be positive")
    req(c.loss.penetration.tolerance_mm >= 0, "Penetration tolerance must be non-negative")
    req(c.evaluation.penetration_tolerance_mm >= 0, "Evaluation penetration tolerance must be non-negative")
    req(all(x >= 0 for x in (c.loss.geometry_weight, c.loss.rotation_weight, c.loss.translation_weight,
                              c.loss.signed_gap.weight, c.loss.penetration.weight)), "Loss weights must be non-negative")
    req(c.train.num_workers >= 0 and c.train.warmup_epochs >= 0, "Negative workers/warmup")
    req(c.train.optimizer == "adamw" and c.train.scheduler == "cosine", "Only AdamW/cosine supported")
    req(c.train.precision in ("amp", "fp32") and 0 <= c.train.min_learning_rate <= c.train.learning_rate, "Invalid precision/LR")
    aug=c.augmentation.upper_inplane
    req(0 <= aug.probability <= 1 and aug.max_rotation_deg >= 0 and aug.max_translation_mm >= 0 and
        0 < aug.min_retained_fraction <= 1, "Invalid augmentation")
    depth_shift = c.augmentation.upper_depth_shift
    req(0 <= depth_shift.probability <= 1 and depth_shift.max_translation_mm >= 0,
        "Invalid upper_depth_shift augmentation")
    dropout = c.augmentation.tooth_dropout
    jaw_probabilities = [dropout.jaw_probabilities.upper, dropout.jaw_probabilities.lower, dropout.jaw_probabilities.both]
    count_probabilities = dropout.count_probabilities
    type_weights = [dropout.tooth_type_weights.incisor, dropout.tooth_type_weights.canine,
                    dropout.tooth_type_weights.premolar, dropout.tooth_type_weights.molar]
    req(0 <= dropout.probability <= 1 and 0 <= dropout.contiguous_probability <= 1,
        "Invalid tooth_dropout probability")
    req(all(math.isfinite(x) and x >= 0 for x in jaw_probabilities) and
        any(x > 0 for x in jaw_probabilities) and math.isclose(sum(jaw_probabilities), 1., abs_tol=1e-8),
        "tooth_dropout jaw_probabilities must be non-negative and sum to 1")
    req(isinstance(count_probabilities, list) and count_probabilities and
        all(math.isfinite(x) and x >= 0 for x in count_probabilities) and
        any(x > 0 for x in count_probabilities) and math.isclose(sum(count_probabilities), 1., abs_tol=1e-8),
        "tooth_dropout count_probabilities must be non-negative and sum to 1")
    req(all(math.isfinite(x) and x >= 0 for x in type_weights) and any(x > 0 for x in type_weights),
        "tooth_dropout requires at least one positive tooth_type_weight")
    req(1 <= dropout.min_remaining_teeth <= 15, "tooth_dropout min_remaining_teeth must be in [1, 15]")
    max_drop = max(i + 1 for i, value in enumerate(count_probabilities) if value > 0)
    req(max_drop <= 16 - dropout.min_remaining_teeth,
        "tooth_dropout positive count exceeds 16 - min_remaining_teeth")
    req(all(int(key) in VALID_PERMANENT_FDI and value >= 0
            for key, value in dropout.fdi_weight_overrides.items()),
        "Invalid tooth_dropout fdi_weight_overrides")
    req(c.evaluation.split in ("train","val","test") and c.evaluation.bootstrap.unit == "patient", "Invalid evaluation")
    req(bool(c.experiment.name) and Path(c.experiment.name).name == c.experiment.name, "Invalid experiment name")

def _merge(a,b):
    out=dict(a)
    for k,v in b.items(): out[k]=_merge(out.get(k,{}),v) if isinstance(v,dict) else v
    return out

def _read_yaml(path: Path, seen=None):
    seen=set() if seen is None else seen; path=path.resolve()
    if path in seen: raise ValueError("Cyclic config inheritance")
    seen.add(path); content=yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(content,dict): raise ValueError("Config must be a YAML mapping")
    parent=content.pop("extends",None)
    return _merge(_read_yaml(path.parent/parent,seen) if parent else {},content)

def load_config(path=None, overrides=(), run=None):
    values=_read_yaml(Path(path)) if path else {}
    if "experiments" in values:
        from .runner import load_series
        if not run: raise ValueError("Series config requires --run")
        matches=[c for c in load_series(path,overrides=overrides) if c.experiment.name==run]
        if not matches: raise ValueError(f"Unknown run: {run}")
        return matches[0]
    if run: raise ValueError("--run is only supported with a series")
    for override in overrides:
        key,sep,value=override.partition("=")
        if not sep: raise ValueError("--set requires dotted.key=value")
        target=values; parts=key.split(".")
        for part in parts[:-1]: target=target.setdefault(part,{})
        target[parts[-1]]=yaml.safe_load(value)
    return from_dict(values)

def resolve_path(value: str) -> Path:
    p=Path(value).expanduser(); return p if p.is_absolute() else PROJECT_ROOT/p
