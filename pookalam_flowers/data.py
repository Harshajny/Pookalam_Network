from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

TF_FOLDER = {
    "daisy": "daisy",
    "dandelion": "dandelion",
    "rose": "roses",
    "sunflower": "sunflowers",
    "tulip": "tulips",
}
KAGGLE_FOLDER = {
    "daisy": "daisy",
    "dandelion": "dandelion",
    "rose": "rose",
    "sunflower": "sunflower",
    "tulip": "tulip",
}


def kaggle_creds_status(creds_path: str) -> dict:
    path = Path(os.path.expanduser(creds_path))
    info = {"path": str(path), "exists": path.is_file(), "mode_ok": False, "usable": False}
    if not info["exists"]:
        return info
    mode = stat.S_IMODE(path.stat().st_mode)
    info["mode"] = oct(mode)
    info["mode_ok"] = mode == 0o600
    info["usable"] = info["mode_ok"]
    return info


def _list_images(folder: Path) -> list[Path]:
    files = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        files.extend(folder.glob(pattern))
    return sorted(set(files))


def discover_labeled_source(cfg: dict) -> dict:
    trio = cfg["flowers"]["trio"]
    kaggle_root = cfg["_root"] / cfg["paths"]["kaggle_dir"]
    tf_root = cfg["_root"] / cfg["paths"]["flower_photos_dir"]
    creds = kaggle_creds_status(cfg["kaggle"]["creds_path"])

    kaggle_ok = creds["usable"] and all((kaggle_root / "train" / KAGGLE_FOLDER[c]).is_dir() for c in trio)
    if kaggle_ok:
        mapping = {c: kaggle_root / "train" / KAGGLE_FOLDER[c] for c in trio}
        source = "kaggle_imsparsh_train"
    elif all((tf_root / TF_FOLDER[c]).is_dir() for c in trio):
        mapping = {c: tf_root / TF_FOLDER[c] for c in trio}
        source = "tensorflow_flower_photos"
    else:
        raise FileNotFoundError(
            "Flower photos not found. Run ./setup_flowers.sh to download the TensorFlow tarball "
            "and, if credentials exist, the Kaggle split."
        )
    return {"source": source, "folders": mapping, "kaggle_creds": creds, "kaggle_root": kaggle_root}


def load_rgb(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def collect_records(cfg: dict) -> dict:
    found = discover_labeled_source(cfg)
    rng = np.random.default_rng(cfg["seed"])
    cap = cfg["flowers"].get("max_images_per_class")
    records = []
    for label, name in enumerate(cfg["flowers"]["trio"]):
        paths = _list_images(found["folders"][name])
        if not paths:
            raise FileNotFoundError(f"no images for class {name} in {found['folders'][name]}")
        if cap is not None and len(paths) > int(cap):
            idx = rng.choice(len(paths), size=int(cap), replace=False)
            paths = [paths[i] for i in sorted(idx)]
        for path in paths:
            records.append({"path": path, "label": label, "class_name": name})
    return {"records": records, **found}


def stratified_holdout(records: list[dict], holdout_fraction: float, seed: int):
    labels = [r["label"] for r in records]
    train_idx, hold_idx = train_test_split(
        np.arange(len(records)),
        test_size=holdout_fraction,
        random_state=seed,
        stratify=labels,
    )
    train = [records[i] for i in train_idx]
    hold = [records[i] for i in hold_idx]
    return train, hold
