from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .torch_bridge import numpy_from_tensor, tensor_from_numpy


def train_sklearn_baselines(X_train, y_train, seed: int) -> dict:
    models = {
        "logreg": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=400, random_state=seed)),
            ]
        ),
        "svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=seed)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120, random_state=seed, n_jobs=1
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def images_to_nchw(images: list[np.ndarray]) -> np.ndarray:
    batch = np.stack(images, axis=0).astype(np.float32) / 255.0
    return np.transpose(batch, (0, 3, 1, 2))


class TinyCNN:
    def __init__(self, n_classes: int, embedding_dim: int, seed: int):
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((4, 4)),
                )
                self.embed = nn.Linear(64 * 4 * 4, embedding_dim)
                self.head = nn.Linear(embedding_dim, n_classes)

            def forward(self, x, return_embed=False):
                h = self.features(x).flatten(1)
                z = torch.relu(self.embed(h))
                logits = self.head(z)
                if return_embed:
                    return logits, z
                return logits

        self.torch = torch
        self.nn = nn
        self.net = _Net()
        self.n_classes = n_classes
        self.embedding_dim = embedding_dim

    def _iterate(self, X, y, batch_size, shuffle, seed):
        n = X.shape[0]
        idx = np.arange(n)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(idx)
        for start in range(0, n, batch_size):
            sel = idx[start : start + batch_size]
            xb = tensor_from_numpy(X[sel])
            yb = tensor_from_numpy(y[sel], dtype=self.torch.long)
            yield xb, yb

    def train_epoch(self, X, y, batch_size, lr, seed):
        self.net.train()
        opt = self.torch.optim.Adam(self.net.parameters(), lr=lr)
        total = 0.0
        n = 0
        for xb, yb in self._iterate(X, y, batch_size, True, seed):
            opt.zero_grad()
            logits = self.net(xb)
            loss = self.nn.functional.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * xb.shape[0]
            n += xb.shape[0]
        return total / max(n, 1)

    def predict_proba(self, X, batch_size=64):
        self.net.eval()
        outs = []
        dummy_y = np.zeros((X.shape[0],), dtype=np.int64)
        with self.torch.no_grad():
            for xb, _ in self._iterate(X, dummy_y, batch_size, False, 0):
                logits = self.net(xb)
                probs = self.torch.softmax(logits, dim=1)
                outs.append(numpy_from_tensor(probs))
        return np.concatenate(outs, axis=0)

    def embeddings(self, X, batch_size=64):
        self.net.eval()
        outs = []
        dummy_y = np.zeros((X.shape[0],), dtype=np.int64)
        with self.torch.no_grad():
            for xb, _ in self._iterate(X, dummy_y, batch_size, False, 0):
                _, z = self.net(xb, return_embed=True)
                outs.append(numpy_from_tensor(z))
        return np.concatenate(outs, axis=0)

    def snapshot(self):
        state = {}
        for key, value in self.net.state_dict().items():
            state[key] = numpy_from_tensor(value)
        return state

    def load_snapshot(self, state):
        mapped = {k: tensor_from_numpy(v) for k, v in state.items()}
        self.net.load_state_dict(mapped)


class FrozenMobileNetHead:
    def __init__(self, n_classes: int, seed: int):
        import torch
        import torch.nn as nn
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        torch.manual_seed(seed)
        weights = MobileNet_V2_Weights.IMAGENET1K_V1
        backbone = mobilenet_v2(weights=weights)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad = False
        self.torch = torch
        self.nn = nn
        self.backbone = backbone
        self.head = nn.Linear(1280, n_classes)
        self.n_classes = n_classes
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _prep(self, images_224: list[np.ndarray]):
        x = images_to_nchw(images_224)
        t = tensor_from_numpy(x)
        return (t - self.mean) / self.std

    def extract(self, images_224: list[np.ndarray], batch_size=16) -> np.ndarray:
        feats = []
        self.backbone.eval()
        with self.torch.no_grad():
            for start in range(0, len(images_224), batch_size):
                batch = images_224[start : start + batch_size]
                xb = self._prep(batch)
                h = self.backbone.features(xb)
                h = self.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
                feats.append(numpy_from_tensor(h))
        return np.concatenate(feats, axis=0)

    def fit(self, embeddings, y, epochs=40, lr=0.05):
        X = tensor_from_numpy(embeddings)
        yt = tensor_from_numpy(np.asarray(y, dtype=np.int64), dtype=self.torch.long)
        opt = self.torch.optim.Adam(self.head.parameters(), lr=lr)
        self.head.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.head(X)
            loss = self.nn.functional.cross_entropy(logits, yt)
            loss.backward()
            opt.step()

    def predict_proba_from_embeddings(self, embeddings) -> np.ndarray:
        self.head.eval()
        with self.torch.no_grad():
            logits = self.head(tensor_from_numpy(embeddings))
            probs = self.torch.softmax(logits, dim=1)
        return numpy_from_tensor(probs)
