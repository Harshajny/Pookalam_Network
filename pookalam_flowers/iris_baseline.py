"""Separate Iris 4→H→3 baseline. Not used as flower morphometrics."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .mlp import NumpyMLP


def run_iris_baseline(cfg: dict) -> dict:
    iris = load_iris()
    X = iris.data.astype(np.float64)
    y = iris.target.astype(int)
    X_train, X_hold, y_train, y_hold = train_test_split(
        X,
        y,
        test_size=cfg["iris"]["holdout_fraction"],
        random_state=cfg["seed"],
        stratify=y,
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_hold_s = scaler.transform(X_hold)
    mlp = NumpyMLP(4, int(cfg["iris"]["hidden"]), 3, seed=cfg["seed"])
    mlp.fit(
        X_train_s,
        y_train,
        epochs=int(cfg["iris"]["epochs"]),
        lr=float(cfg["iris"]["learning_rate"]),
        X_val=X_hold_s,
        y_val=y_hold,
    )
    hold_acc = float(np.mean(mlp.predict(X_hold_s) == y_hold))
    train_acc = float(np.mean(mlp.predict(X_train_s) == y_train))
    return {
        "dataset": "sklearn.datasets.load_iris",
        "features": list(iris.feature_names),
        "classes": list(iris.target_names),
        "architecture": f"4→{cfg['iris']['hidden']}→3",
        "train_accuracy": train_acc,
        "holdout_accuracy": hold_acc,
        "n_train": int(len(y_train)),
        "n_holdout": int(len(y_hold)),
        "note": "Real Iris sepal/petal measurements. Not used for daisy/dandelion/rose/sunflower/tulip.",
    }
