from __future__ import annotations

from .config import load_config
from .prepare import run as run_prepare
from .train import best_weights_from_train_results, run as run_train
from .predict import run as run_predict
from .evaluate import run as run_evaluate


def run(config_path: str) -> None:
    config = load_config(config_path)
    pipeline = config.get("pipeline", {})
    if pipeline.get("run_prepare", False):
        print("Running prepare...")
        run_prepare(config)
    if pipeline.get("run_train", False):
        print("Running train...")
        train_results = run_train(config)
        best_weights = best_weights_from_train_results(train_results)
        if best_weights is not None:
            config.setdefault("artifacts", {})["best_weights"] = str(best_weights)
            print(f"Using trained weights: {best_weights}")
    if pipeline.get("run_evaluate", False):
        print("Running evaluate...")
        run_evaluate(config)
    if pipeline.get("run_predict", False):
        print("Running predict...")
        run_predict(config)
    if pipeline.get("run_fdi_assignment", False) or config.get("fdi_assignment", {}).get("enabled", False):
        raise NotImplementedError("FDI assignment is deferred to phase 2.")
