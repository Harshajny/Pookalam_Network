"""Separate Iris 4→H→3 baseline. Not used as flower morphometrics."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .mlp import NumpyMLP

SPECIES = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica",
}
SPECIES_TO_ID = {name: i for i, name in SPECIES.items()}
SHORT_TO_ID = {"setosa": 0, "versicolor": 1, "virginica": 2}


def _load_iris_table(cfg: dict):
    csv_path = cfg["_root"] / "data" / "iris" / "Iris.csv"
    if csv_path.is_file():
        import pandas as pd

        frame = pd.read_csv(csv_path)
        X = frame[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]].to_numpy(dtype=np.float64)
        labels = []
        for value in frame["Species"].astype(str):
            key = value.replace("Iris-", "").strip().lower()
            if value in SPECIES_TO_ID:
                labels.append(SPECIES_TO_ID[value])
            elif key in SHORT_TO_ID:
                labels.append(SHORT_TO_ID[key])
            else:
                raise ValueError(f"unknown Iris species: {value}")
        y = np.array(labels, dtype=int)
        source = str(csv_path)
        feature_names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
        target_names = ["setosa", "versicolor", "virginica"]
        return X, y, source, feature_names, target_names

    iris = load_iris()
    return (
        iris.data.astype(np.float64),
        iris.target.astype(int),
        "sklearn.datasets.load_iris",
        list(iris.feature_names),
        list(iris.target_names),
    )


def run_iris_baseline(cfg: dict) -> dict:
    X, y, source, feature_names, target_names = _load_iris_table(cfg)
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
        "dataset": source,
        "features": feature_names,
        "classes": target_names,
        "architecture": f"4→{cfg['iris']['hidden']}→3",
        "train_accuracy": train_acc,
        "holdout_accuracy": hold_acc,
        "n_train": int(len(y_train)),
        "n_holdout": int(len(y_hold)),
        "note": "Real Iris sepal/petal measurements. Not used for daisy/dandelion/rose/sunflower/tulip.",
    }
