"""Classical CV image-derived traits. These are not botanical Iris measurements."""

from __future__ import annotations

import cv2
import numpy as np

TRAIT_NAMES = [
    "bloom_mask_fraction",
    "bloom_diameter_px",
    "petal_length_over_width",
    "mean_bloom_hue",
]


def _bloom_mask(rgb: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    border = np.concatenate(
        [
            hsv[0, :, :].reshape(-1, 3),
            hsv[-1, :, :].reshape(-1, 3),
            hsv[:, 0, :].reshape(-1, 3),
            hsv[:, -1, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(hsv.astype(np.float32) - bg.astype(np.float32), axis=2)
    sat_mask = s > 40
    val_mask = v > 35
    dist_mask = dist > 28
    mask = (sat_mask & val_mask & dist_mask).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def extract_traits(rgb: np.ndarray) -> dict:
    h, w = rgb.shape[:2]
    mask = _bloom_mask(rgb)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        peri = float(cv2.arcLength(contour, True))
        filled = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(filled, [contour], -1, 255, thickness=-1)
        mask = filled
    else:
        cy0, cy1 = h // 4, 3 * h // 4
        cx0, cx1 = w // 4, 3 * w // 4
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[cy0:cy1, cx0:cx1] = 255
        area = float((cy1 - cy0) * (cx1 - cx0))
        peri = float(2 * ((cy1 - cy0) + (cx1 - cx0)))
        contour = None

    mask_fraction = float(np.mean(mask > 0))
    diameter = float(np.sqrt(max(area, 1.0) * 4.0 / np.pi))
    circumference = peri if peri > 0 else float(np.pi * diameter)

    if contour is not None and len(contour) >= 5:
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        long_side = max(rw, rh, 1.0)
        short_side = max(min(rw, rh), 1.0)
        petal_lw = float(long_side / short_side)
    else:
        petal_lw = 1.0

    hsv = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2HSV)
    bloom = mask > 0
    if np.any(bloom):
        mean_hue = float(np.mean(hsv[:, :, 0][bloom]) / 179.0)
        mean_rgb = rgb[bloom].mean(axis=0)
    else:
        mean_hue = float(np.mean(hsv[:, :, 0]) / 179.0)
        mean_rgb = rgb.reshape(-1, 3).mean(axis=0)

    vector = np.array(
        [mask_fraction, diameter, petal_lw, mean_hue],
        dtype=np.float64,
    )
    return {
        "vector": vector,
        "mask_fraction": mask_fraction,
        "diameter": diameter,
        "circumference": circumference,
        "petal_lw": petal_lw,
        "mean_hue": mean_hue,
        "mean_rgb": mean_rgb.astype(np.float64),
        "mask": mask,
    }


def extract_trait_table(images: list[np.ndarray]) -> tuple[np.ndarray, list[dict]]:
    rows = [extract_traits(img) for img in images]
    X = np.stack([row["vector"] for row in rows], axis=0)
    return X, rows


SANITY_BOUNDS = {
    "bloom_mask_fraction": (0.02, 0.98),
    "bloom_diameter_px": (4.0, 256.0),
    "petal_length_over_width": (1.0, 8.0),
    "mean_bloom_hue": (0.0, 1.0),
}


def sanity_report(X: np.ndarray) -> dict:
    report = {}
    for i, name in enumerate(TRAIT_NAMES):
        lo, hi = SANITY_BOUNDS[name]
        col = X[:, i]
        report[name] = {
            "min": float(col.min()),
            "max": float(col.max()),
            "mean": float(col.mean()),
            "inside_documented_bounds": bool(np.all((col >= lo) & (col <= hi))),
            "bounds": [lo, hi],
            "note": "image-derived trait; not a botanical Iris measurement",
        }
    return report
