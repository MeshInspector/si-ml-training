"""Epoch-boundary recovery. Only an atomically published last.pt commits an epoch."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import tempfile
import time
import warnings
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np
import torch

VERSION = 2
SELECTORS = {
    "best": "loss_total",
    "best_task": "val_task_score",
    "best_task_2": "val_task_score_2",
    "best_task_3": "val_task_score_3",
}


def plain(value):
    """Keep checkpoints readable by torch.load's default weights-only unpickler."""
    if isinstance(value, torch.Tensor):
        return value
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {plain(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(plain(v) for v in value) if isinstance(value, tuple) else [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if type(value) in (str, int, float, bool, type(None)):
        return value
    # torch.__version__ is a str subclass, not a safe pickle global.
    if isinstance(value, str):
        return str(value)
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def rng_state():
    n = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": n[0], "keys": n[1].tolist(), "position": int(n[2]),
                  "has_gauss": int(n[3]), "cached_gaussian": float(n[4])},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["algorithm"], np.asarray(n["keys"], dtype=np.uint32),
                         n["position"], n["has_gauss"], n["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] and torch.cuda.is_available():
        if len(state["torch_cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
        else:
            warnings.warn("CUDA device count changed; exact RNG replay is unavailable")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_torch_save(payload, path):
    atomic_write(path, lambda stream: torch.save(plain(payload), stream))


def atomic_copy(source, target):
    def write(stream):
        with Path(source).open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                stream.write(block)
    atomic_write(target, write)


def atomic_json(path, payload):
    atomic_write(path, lambda stream: stream.write(json.dumps(plain(payload), indent=2).encode()))


def equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def history_from_records(records):
    return {k: [r[k] for r in records] for k in ("train", "val")}


def best_from_records(records):
    best = {name: {"score": float("inf"), "epoch": None, "metrics": None} for name in SELECTORS}
    wait = 0
    for r in records:
        v = r["val"]
        for name, key in SELECTORS.items():
            value = v.get(key)
            if value is not None and math.isfinite(float(value)) and value < best[name]["score"]:
                best[name] = {"score": float(value), "epoch": r["epoch"],
                              "metrics": {k.removeprefix("val_"): x for k, x in v.items()}}
        if v:
            wait = 0 if best["best"]["epoch"] == r["epoch"] else wait + 1
    return best, wait


def enabled_selectors(cfg):
    return [name for name in SELECTORS if getattr(cfg, "save_" + name)]


def _effective_config(raw):
    from .config import (PreprocessingConfig, ModelConfig, LossConfig, RuntimeConfig,
                         DatasetConfig, TrainingConfig)
    classes = {"preprocessing": PreprocessingConfig, "model": ModelConfig, "loss": LossConfig,
               "runtime": RuntimeConfig, "dataset": DatasetConfig, "training": TrainingConfig}
    return {key: plain(asdict(cls(**raw.get(key, {})))) for key, cls in classes.items()}


def validate_config(old, new, old_split, new_split):
    old, new = _effective_config(old), _effective_config(new)
    allowed = {
        "training": {"checkpoint_dir", "log_dir", "run_name", "resume_from_checkpoint",
                     "resume_source_run_dir", "device", "log_every_n_steps", "epochs", "case_split_path",
                     "warm_start_from_checkpoint"},
        "dataset": {"num_workers", "pin_memory"},
    }
    for section in old:
        for key in old[section]:
            if key not in allowed.get(section, set()) and not equal(old[section][key], new[section][key]):
                raise ValueError(f"Resume config mismatch: {section}.{key}")
    for key in ("train_case_ids", "val_case_ids"):
        a, b = old_split.get(key, []), new_split.get(key, [])
        if len(a) != len(set(a)) or len(b) != len(set(b)) or sorted(a) != sorted(b):
            raise ValueError(f"Resume split mismatch: {key}")
    if old["training"]["scheduler_name"] == "cosine":
        old_period = old["training"]["scheduler_t_max"] or old["training"]["epochs"]
        new_period = new["training"]["scheduler_t_max"] or new["training"]["epochs"]
        if old_period != new_period:
            raise ValueError("Resume must preserve the effective cosine T_max")
    if old["training"]["device"] != new["training"]["device"] or old["dataset"]["num_workers"] != new["dataset"]["num_workers"] or old["dataset"]["pin_memory"] != new["dataset"]["pin_memory"]:
        warnings.warn("Resume device/workers/loader settings changed; exact trajectory is not guaranteed")


def verify_reference(root, ref):
    path = (Path(root) / ref["path"]).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file() or digest(path) != ref["sha256"]:
        raise ValueError(f"Missing or corrupt committed best generation: {ref['path']}")
    return path


def validate_records(payload):
    epoch = payload["last_committed_epoch"]
    records = payload["epoch_records"]
    if type(epoch) is not int or epoch < 1 or [r["epoch"] for r in records] != list(range(1, epoch + 1)):
        raise ValueError("Checkpoint has inconsistent committed epochs")
    if not equal(payload["history"], history_from_records(records)) or payload["epoch"] != epoch:
        raise ValueError("Checkpoint history disagrees with committed records")
    best, wait = best_from_records(records)
    if not equal(best, payload["best_state"]) or wait != payload["early_stopping_wait"]:
        raise ValueError("Checkpoint best/early-stopping state disagrees with history")
    for name, ref in payload["best_refs"].items():
        if name not in best or ref["epoch"] != best[name]["epoch"] or ref["score"] != best[name]["score"]:
            raise ValueError("Checkpoint best references disagree with committed history")


def load_resume(cfg, model, config_snapshot, split):
    """Read and validate everything before RunLogger creates any output files."""
    if not cfg.resume_from_checkpoint:
        return None
    if not cfg.run_name or not cfg.save_last:
        raise ValueError("Resume requires an explicit run_name and save_last=true")
    module = Path(__file__).resolve().parents[1]
    for root in (cfg.log_dir, cfg.checkpoint_dir):
        root = Path(root)
        destination = (root if root.is_absolute() else module / root) / cfg.run_name
        if destination.exists():
            raise FileExistsError(f"Resume output already exists: {destination}")
    source = Path(cfg.resume_from_checkpoint)
    if not source.is_absolute():
        source = module / source
    source = source.resolve()
    payload = torch.load(source, map_location="cpu")
    if not isinstance(payload, dict) or not {"epoch", "model_state_dict", "optimizer_state_dict", "history"} <= payload.keys():
        raise ValueError("Not a full training checkpoint")
    if not config_snapshot or split is None:
        raise ValueError("Resume requires config_snapshot and explicit split_case_ids")
    epoch = payload["epoch"]
    if type(epoch) is not int or epoch < 1 or cfg.epochs <= epoch:
        raise ValueError("training.epochs must exceed the saved positive epoch")
    state = model.state_dict()
    if state.keys() != payload["model_state_dict"].keys() or any(state[k].shape != v.shape or state[k].dtype != v.dtype for k, v in payload["model_state_dict"].items()):
        raise ValueError("Resume model parameters do not match checkpoint")
    best_sources = {}
    if payload.get("checkpoint_version") == VERSION:
        if payload.get("checkpoint_kind") != "last":
            raise ValueError("Resume requires an authoritative last.pt, not best weights")
        validate_records(payload)
        old_config, old_split = payload["config_snapshot"], payload["split_case_ids"]
        for name, ref in payload["best_refs"].items():
            best_sources[name] = verify_reference(source.parent, ref)
    elif "checkpoint_version" in payload:
        raise ValueError("Unsupported checkpoint version")
    else:
        if not cfg.resume_source_run_dir:
            raise ValueError("Legacy resume requires training.resume_source_run_dir")
        directory = Path(cfg.resume_source_run_dir)
        directory = (directory if directory.is_absolute() else module / directory).resolve()
        def read(name):
            return json.loads((directory / name).read_text())
        old_config = read("config_snapshot.json")["config_snapshot"]
        old_split, summary = read("training_case_split.json"), read("summary.json")
        if Path(summary.get("last_checkpoint", "")).resolve() != source:
            raise ValueError("Legacy source summary does not identify this last.pt")
        records = []
        for line in (directory / "epoch_metrics.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record["epoch"] <= epoch:
                records.append(record)
        if [r["epoch"] for r in records] != list(range(1, epoch + 1)) or not equal(history_from_records(records), payload["history"]):
            raise ValueError("Legacy checkpoint history does not match source epoch metrics")
        best, wait = best_from_records(records)
        for name in enabled_selectors(cfg):
            b = best[name]
            if b["epoch"] is None:
                continue
            candidate = source.parent / f"{name}.pt"
            other = torch.load(candidate, map_location="cpu")
            if other.get("epoch") != b["epoch"] or not equal(other.get("history"), history_from_records(records[:b["epoch"]])):
                raise ValueError(f"Legacy {name}.pt does not match committed best history")
            best_sources[name] = candidate
        if cfg.scheduler_name != "cosine":
            raise ValueError("Legacy scheduler recovery only supports cosine")
        payload = {**payload, "last_committed_epoch": epoch, "epoch_records": records,
                   "best_state": best, "early_stopping_wait": wait, "rng_state": None,
                   "scheduler_state_dict": None, "scaler_state_dict": None}
        warnings.warn("Legacy checkpoint has no RNG state; original random trajectory cannot be replayed")
    validate_config(old_config, config_snapshot, old_split, split)
    required = {name for name in enabled_selectors(cfg) if payload["best_state"][name]["epoch"] is not None}
    if not required <= best_sources.keys():
        raise ValueError("Checkpoint is missing a selected best generation")
    return {"payload": payload, "source": str(source), "best_sources": best_sources,
            "source_config": old_config, "source_sha256": digest(source),
            "legacy": "checkpoint_version" not in payload}


def restore_training(prepared, model, optimizer, scheduler, scaler, cfg):
    p = prepared["payload"]
    model.load_state_dict(p["model_state_dict"], strict=True)
    optimizer.load_state_dict(p["optimizer_state_dict"])
    saved_lrs = [g["lr"] for g in optimizer.param_groups]
    if p["scheduler_state_dict"] is not None:
        if scheduler is None:
            raise ValueError("Checkpoint requires a scheduler")
        scheduler.load_state_dict(p["scheduler_state_dict"])
    elif prepared["legacy"]:
        dummy = torch.nn.Parameter(torch.zeros(()))
        shadow = torch.optim.SGD([dummy], lr=float(cfg.learning_rate))
        replay = torch.optim.lr_scheduler.CosineAnnealingLR(
            shadow, T_max=cfg.scheduler_t_max or cfg.epochs, eta_min=float(cfg.scheduler_min_lr))
        for _ in range(p["epoch"]):
            shadow.step()
            replay.step()
        if scheduler is None:
            raise ValueError("Legacy cosine scheduler is required")
        scheduler.load_state_dict(replay.state_dict())
    if scheduler is not None:
        recovered_lrs = scheduler.get_last_lr()
        if len(saved_lrs) != len(recovered_lrs) or any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(saved_lrs, recovered_lrs)):
            raise ValueError("Recovered scheduler LR disagrees with optimizer")
    if p["scaler_state_dict"]:
        scaler.load_state_dict(p["scaler_state_dict"])


class CheckpointJournal:
    def __init__(self, logger, config_snapshot, split):
        self.logger = logger
        self.config = plain(config_snapshot or {})
        self.split = plain(split or {})
        self.latest = None
        self.staged = set()
        self.lineage = None
        self.started = time.perf_counter()

    def stage_best(self, name):
        self.staged.add(name)
        return self.logger.ckpt_dir / f"{name}.pt"

    def _generation(self, payload=None, source=None):
        directory = self.logger.ckpt_dir / ".resume" / "best"
        if source is not None:
            h = digest(source)
            path = directory / f"{h}.pt"
            if not path.exists():
                atomic_copy(source, path)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".generation.", dir=directory)
            os.close(fd)
            try:
                atomic_torch_save({**payload, "checkpoint_kind": "best"}, temporary)
                h = digest(temporary)
                path = directory / f"{h}.pt"
                os.replace(temporary, path)
                fsync_directory(directory)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return {"path": path.relative_to(self.logger.ckpt_dir).as_posix(), "sha256": h}

    def initialize(self, prepared, model, optimizer, scheduler, scaler):
        if prepared is None:
            return
        self.lineage = {"resumed_from": prepared["source"], "source_sha256": prepared["source_sha256"],
                        "saved_epoch": prepared["payload"]["epoch"],
                        "legacy_scheduler_recovered": prepared["legacy"],
                        "source_rng_available": prepared["payload"]["rng_state"] is not None,
                        "parent": prepared["payload"].get("resume_lineage")}
        startup = json.loads(self.logger.config_path.read_text())
        startup["resume_lineage"] = self.lineage
        atomic_json(self.logger.config_path, startup)
        refs = {}
        for name, path in prepared["best_sources"].items():
            refs[name] = {**self._generation(source=path), **prepared["payload"]["best_state"][name]}
        p = self._payload(prepared["payload"]["epoch_records"], model, optimizer, scheduler, scaler, refs)
        p["rng_state"] = prepared["payload"]["rng_state"] or rng_state()
        self._publish(p)

    def _payload(self, records, model, optimizer, scheduler, scaler, refs):
        best, wait = best_from_records(records)
        return plain({
            "checkpoint_version": VERSION, "checkpoint_kind": "last", "epoch": records[-1]["epoch"],
            "last_committed_epoch": records[-1]["epoch"], "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict(), "rng_state": rng_state(),
            "best_val_loss": best["best"]["score"], "best_state": best, "best_refs": refs,
            "early_stopping_wait": wait, "history": history_from_records(records),
            "epoch_records": records, "config_snapshot": self.config, "split_case_ids": self.split,
            "run_id": self.logger.run_id, "resume_lineage": self.lineage,
        })

    def commit_epoch(self, record, model, optimizer, scheduler, scaler):
        previous = self.latest["epoch_records"] if self.latest else []
        if record["epoch"] != len(previous) + 1:
            raise ValueError("Non-contiguous epoch commit")
        refs = copy.deepcopy(self.latest["best_refs"]) if self.latest else {}
        payload = self._payload(previous + [record], model, optimizer, scheduler, scaler, refs)
        if self.staged:
            generation = self._generation(payload=payload)
            for name in self.staged:
                refs[name] = {**generation, **payload["best_state"][name]}
        payload["best_refs"] = refs
        self._publish(payload)
        self.staged.clear()

    def _publish(self, payload):
        validate_records(payload)
        for ref in payload["best_refs"].values():
            verify_reference(self.logger.ckpt_dir, ref)
        atomic_torch_save(payload, self.logger.ckpt_dir / "last.pt")
        self.latest = payload
        self.sync_artifacts()

    def reload(self):
        path = self.logger.ckpt_dir / "last.pt"
        if path.exists():
            payload = torch.load(path, map_location="cpu")
            validate_records(payload)
            self.latest = payload
            self.lineage = payload["resume_lineage"]
            self.sync_artifacts()
        return self.latest

    def sync_artifacts(self):
        if self.latest is None:
            return
        for name, ref in self.latest["best_refs"].items():
            source = verify_reference(self.logger.ckpt_dir, ref)
            alias = self.logger.ckpt_dir / f"{name}.pt"
            if not alias.is_file() or digest(alias) != ref["sha256"]:
                atomic_copy(source, alias)
        self.logger.replace_epoch_records(self.latest["epoch_records"])
        self.logger.resume_metadata = {
            "last_committed_epoch": self.latest["epoch"], "resume_lineage": self.lineage,
            "committed_epoch_time_sec": sum(r.get("system", {}).get("epoch_wall_time_sec", 0.) for r in self.latest["epoch_records"]),
        }
        atomic_json(self.logger.run_dir / "resume_state.json", self.logger.resume_metadata)
        summary = {
            "start_at": self.logger.started_at, "stop_reason": "running",
            "stopped_epoch": self.latest["epoch"], "history": self.latest["history"],
            "last_checkpoint": str(self.logger.ckpt_dir / "last.pt"),
            "early_stopping_wait": self.latest["early_stopping_wait"],
            "session_wall_time_sec": time.perf_counter() - self.started,
            **self.logger.resume_metadata,
        }
        for name, value in self.latest["best_state"].items():
            prefix = "best_val" if name == "best" else name
            summary[prefix + ("_loss" if name == "best" else "_score")] = value["score"] if math.isfinite(value["score"]) else None
            summary[prefix + "_epoch"] = value["epoch"]
            summary[name + "_checkpoint"] = str(self.logger.ckpt_dir / f"{name}.pt") if name in self.latest["best_refs"] else None
            if name != "best":
                summary[name + "_metrics"] = value["metrics"]
        atomic_json(self.logger.summary_path, summary)
