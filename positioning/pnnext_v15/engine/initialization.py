"""Initialize a new experiment from model weights without restoring training state."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import torch

from .config import ModelConfig, PreprocessingConfig
from .resume import digest


def load_warm_start(cfg, model, config_snapshot=None):
    """Validate before output creation; accept best weights as well as last weights."""
    if not cfg.warm_start_from_checkpoint:
        return None
    module_root = Path(__file__).resolve().parents[1]
    for root in (cfg.checkpoint_dir, cfg.log_dir):
        root = Path(root)
        destination = (root if root.is_absolute() else module_root / root) / cfg.run_name
        if destination.exists():
            raise FileExistsError(f"Warm-start output already exists: {destination}")
    source = Path(cfg.warm_start_from_checkpoint).expanduser()
    source = (source if source.is_absolute() else module_root / source).resolve()
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Warm-start checkpoint must contain a model state dictionary")
    state = payload.get("model_state_dict", payload.get("model_state", payload))
    expected = model.state_dict()
    if not isinstance(state, Mapping) or state.keys() != expected.keys():
        raise ValueError("Warm-start model parameter keys do not match")
    for key, value in state.items():
        if (not torch.is_tensor(value) or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype):
            raise ValueError(f"Warm-start model parameter does not match: {key}")

    # Shapes alone cannot detect changed coordinate normalization or model options.
    source_config = payload.get("config_snapshot")
    if isinstance(source_config, Mapping) and config_snapshot is not None:
        for section, cls in (("model", ModelConfig), ("preprocessing", PreprocessingConfig)):
            if section in source_config and section in config_snapshot:
                old = asdict(cls(**source_config[section]))
                new = asdict(cls(**config_snapshot[section]))
                if old != new:
                    raise ValueError(f"Warm-start config mismatch: {section}")

    model.load_state_dict(state, strict=True)
    metadata = {
        "checkpoint": str(source),
        "sha256": digest(source),
        "source_epoch": payload.get("epoch"),
        "source_checkpoint_kind": payload.get("checkpoint_kind"),
        "weights_only": True,
        "optimizer_reset": True,
        "scheduler_reset": True,
    }
    print(f"[warm_start] loaded weights: {source}; source_epoch={metadata['source_epoch']}")
    print("[warm_start] new optimizer, scheduler and history; starting at epoch 1")
    return metadata
