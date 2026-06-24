"""
End-to-end pipeline.

    python main.py

Generates synthetic Black-Scholes data, trains the pricing network, evaluates
pricing and Greeks accuracy, and writes the model plus all figures to results/.
Everything is seeded, so repeated runs reproduce the reported numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data import make_dataset, train_val_split
from src.evaluate import run_full_evaluation
from src.train import train

CONFIG = {
    "n_samples": 250_000,
    "test_samples": 50_000,
    "val_fraction": 0.15,
    "hidden": 128,
    "depth": 4,
    "epochs": 100,
    "batch_size": 1024,
    "lr": 1e-3,
    "seed": 42,
}


def main(config: dict):
    seed = config["seed"]
    here = Path(__file__).parent
    results_dir = here / "results"

    print("Generating synthetic Black-Scholes data ...")
    X, y = make_dataset(config["n_samples"], seed=seed)
    train_data, val_data = train_val_split(X, y, config["val_fraction"], seed=seed)
    X_test, y_test = make_dataset(config["test_samples"], seed=seed + 1)

    print(
        f"train {train_data[0].shape[0]:,} | "
        f"val {val_data[0].shape[0]:,} | test {X_test.shape[0]:,}\n"
    )

    print("Training ...")
    model, history = train(
        train_data,
        val_data,
        hidden=config["hidden"],
        depth=config["depth"],
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        lr=config["lr"],
        seed=seed,
    )

    print("\nEvaluating and writing figures ...")
    metrics = run_full_evaluation(model, history, X_test, y_test, results_dir)
    torch.save(model.state_dict(), results_dir / "pricing_net.pt")

    p, g = metrics["pricing"], metrics["greeks_mae"]
    print("\n================ results ================")
    print(f"price  RMSE   : {p['rmse']:.3e}")
    print(f"price  MAE    : {p['mae']:.3e}")
    print(f"price  max err: {p['max_abs_err']:.3e}")
    print(f"price  R^2    : {p['r2']:.6f}")
    print(f"Delta  MAE    : {g['delta']:.3e}")
    print(f"Gamma  MAE    : {g['gamma']:.3e}")
    print(f"Vega   MAE    : {g['vega']:.3e}")
    print("=========================================")
    print(f"\nSaved model + figures to {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the differentiable BS pricer.")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--n-samples", type=int, default=CONFIG["n_samples"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    args = parser.parse_args()

    cfg = dict(CONFIG)
    cfg.update(epochs=args.epochs, n_samples=args.n_samples, seed=args.seed)
    main(cfg)
