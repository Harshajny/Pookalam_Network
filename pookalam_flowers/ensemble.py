from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def stack_features(member_probs: dict[str, np.ndarray]) -> np.ndarray:
    names = sorted(member_probs)
    return np.concatenate([member_probs[name] for name in names], axis=1)


class StackingEnsemble:
    def __init__(self, seed: int = 42):
        self.meta = LogisticRegression(max_iter=500, random_state=seed)
        self.member_names: list[str] = []

    def fit(self, member_probs: dict[str, np.ndarray], y):
        self.member_names = sorted(member_probs)
        X = stack_features(member_probs)
        self.meta.fit(X, y)
        return self

    def predict_proba(self, member_probs: dict[str, np.ndarray]) -> np.ndarray:
        X = np.concatenate([member_probs[name] for name in self.member_names], axis=1)
        return self.meta.predict_proba(X)

    def predict(self, member_probs: dict[str, np.ndarray]) -> np.ndarray:
        return np.argmax(self.predict_proba(member_probs), axis=1)


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))
