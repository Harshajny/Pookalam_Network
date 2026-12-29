from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    trio = list(cfg["flowers"]["trio"])
    allowed = set(cfg["flowers"]["allowed"])
    if len(trio) != 3 or len(set(trio)) != 3:
        raise ValueError(f"flowers.trio must be three distinct classes, got {trio}")
    unknown = [name for name in trio if name not in allowed]
    if unknown:
        raise ValueError(f"unknown flower classes: {unknown}")
    cfg["_root"] = ROOT
    cfg["_config_path"] = cfg_path
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    return (cfg["_root"] / cfg["paths"][key]).resolve()
