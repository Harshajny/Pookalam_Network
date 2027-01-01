"""NumPy from-scratch MLP."""

from __future__ import annotations

import numpy as np


def _relu(z):
    return np.maximum(0.0, z)


def _softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class NumpyMLP:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.35, size=(n_in, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0, 0.35, size=(n_hidden, n_out))
        self.b2 = np.zeros((1, n_out))
        self.n_out = n_out

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = _relu(z1)
        z2 = a1 @ self.W2 + self.b2
        probs = _softmax(z2)
        cache = (X, z1, a1, probs)
        return probs, cache

    def predict_proba(self, X):
        probs, _ = self.forward(np.asarray(X, dtype=np.float64))
        return probs

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def fit(self, X, y, epochs: int, lr: float, X_val=None, y_val=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        n = X.shape[0]
        history = []
        Y = np.eye(self.n_out)[y]
        for epoch in range(epochs):
            probs, (Xb, z1, a1, _) = self.forward(X)
            dz2 = (probs - Y) / n
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ self.W2.T
            dz1 = da1 * (z1 > 0)
            dW1 = Xb.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1
            train_acc = float(np.mean(np.argmax(probs, axis=1) == y))
            val_acc = None
            if X_val is not None:
                val_acc = float(np.mean(self.predict(X_val) == y_val))
            history.append({"epoch": epoch, "train_acc": train_acc, "val_acc": val_acc})
        return history
