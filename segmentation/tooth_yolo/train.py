from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import ensure_config, train_args


def run(config_path: str | Path | dict[str, Any]):
    config = ensure_config(config_path)
    args = train_args(config)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to train YOLO models: pip install ultralytics") from exc

    model_name = config["train"]["model"]
    model = YOLO(model_name)
    max_train_batches = config["train"].get("max_train_batches")
    budget_state: dict[str, Any] | None = None
    if max_train_batches is not None:
        max_train_batches = int(max_train_batches)
        if max_train_batches < 1:
            raise ValueError("train.max_train_batches must be a positive integer")
        if config["train"].get("resume"):
            raise ValueError("train.max_train_batches is not compatible with resume training")
        budget_state = {
            "requested_train_batches": max_train_batches,
            "completed_train_batches": 0,
            "stopped_by_batch_budget": False,
        }

        def stop_at_batch_budget(trainer: Any) -> None:
            assert budget_state is not None
            budget_state["completed_train_batches"] += 1
            if budget_state["completed_train_batches"] >= max_train_batches:
                budget_state["stopped_by_batch_budget"] = True
                trainer.stop = True

        model.add_callback("on_train_batch_end", stop_at_batch_budget)
    results = model.train(**args)
    if budget_state is not None:
        trainer = getattr(model, "trainer", None)
        save_dir = Path(getattr(trainer, "save_dir", args.get("project", "."))).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)
        budget_state["save_dir"] = str(save_dir)
        (save_dir / "train_budget.json").write_text(
            json.dumps(budget_state, indent=2), encoding="utf-8"
        )
        if budget_state["completed_train_batches"] != max_train_batches:
            raise RuntimeError(
                "Training ended before the requested train batch budget: "
                f"{budget_state['completed_train_batches']}/{max_train_batches}"
            )
    return results


def best_weights_from_train_results(results: Any) -> Path | None:
    save_dir = getattr(results, "save_dir", None)
    if save_dir is None and getattr(results, "trainer", None) is not None:
        save_dir = getattr(results.trainer, "save_dir", None)
    if save_dir is None:
        return None
    best = Path(save_dir) / "weights" / "best.pt"
    return best.resolve() if best.exists() else None
