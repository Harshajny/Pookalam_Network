from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw

from .fractal import phyllotaxis_points

CREAM = "#F6EBD4"
LEAF = "#2F6B3A"
LAMP = "#C9A227"


def circular_texture(rgb: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((1, 1, size - 2, size - 2), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(img, (0, 0))
    out.putalpha(mask)
    return np.asarray(out)


def ring_positions(cx, cy, radius, n_nodes, start_offset_deg):
    pos = []
    for i in range(n_nodes):
        angle = math.radians(start_offset_deg + i * (360.0 / n_nodes))
        pos.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return pos


def aggregate_embedding(embedding: np.ndarray, n_nodes: int) -> np.ndarray:
    chunks = np.array_split(np.asarray(embedding, dtype=np.float64), n_nodes)
    return np.array([float(np.mean(np.abs(c))) if len(c) else 0.0 for c in chunks])


def layout_from_traits(trio, trait_rows, labels, cfg) -> dict:
    circ = {}
    for name in trio:
        vals = [
            row["circumference"]
            for row, lab in zip(trait_rows, labels)
            if trio[lab] == name
        ]
        circ[name] = float(np.mean(vals)) if vals else 1.0
    ordered = sorted(trio, key=lambda n: circ[n], reverse=True)
    min_n = int(cfg["visual"]["min_nodes"])
    max_n = int(cfg["visual"]["max_nodes"])
    values = [circ[n] for n in ordered]
    lo, hi = min(values), max(values)

    def n_nodes(name):
        if hi - lo < 1e-9:
            return (min_n + max_n) // 2
        t = (circ[name] - lo) / (hi - lo)
        return int(round(min_n + t * (max_n - min_n)))

    rings = []
    radii = [300, 205, 118]
    offsets = [0, 12, 0]
    roles = ["outer", "middle", "inner"]
    for i, name in enumerate(ordered):
        rings.append(
            {
                "role": roles[i],
                "class_name": name,
                "circumference": circ[name],
                "n_nodes": n_nodes(name),
                "radius": radii[i],
                "offset": offsets[i],
            }
        )
    return {"rings": rings, "class_circumference": circ, "order": ordered}


def _petal_fill(ax, cx, cy, radius, n_petals, color, width, height):
    for i in range(n_petals):
        ang = 2 * math.pi * i / n_petals
        px = cx + radius * math.cos(ang)
        py = cy + radius * math.sin(ang)
        ax.add_patch(
            patches.Ellipse(
                (px, py),
                width,
                height,
                angle=math.degrees(ang),
                facecolor=color,
                edgecolor="none",
                alpha=0.55,
                zorder=1,
            )
        )


def draw_frame(
    ax,
    snapshot: dict,
    layout: dict,
    textures: dict,
    sample_rgb: np.ndarray,
    trio: list[str],
    show_edges: bool,
    canvas: int,
):
    cx = cy = canvas / 2
    ax.clear()
    ax.set_xlim(0, canvas)
    ax.set_ylim(0, canvas)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_facecolor(CREAM)

    rings = layout["rings"]
    positions = []
    for ring in rings:
        positions.append(
            ring_positions(cx, cy, ring["radius"], ring["n_nodes"], ring["offset"])
        )

    confidence = float(snapshot["ensemble_confidence"])
    petal_colors = ["#C0392B", "#F4F1EA", "#E67E22"]
    for ring, color in zip(rings, petal_colors):
        _petal_fill(
            ax,
            cx,
            cy,
            ring["radius"] + 28,
            max(8, ring["n_nodes"]),
            color,
            42,
            20,
        )
        ax.add_patch(
            patches.Circle(
                (cx, cy),
                ring["radius"] + 8,
                fill=False,
                edgecolor=LEAF,
                linewidth=2.0,
                alpha=0.35,
                zorder=1,
            )
        )

    n_seeds = 40 + int(80 * confidence)
    rot = confidence * math.pi
    for x, y in phyllotaxis_points(n_seeds, 3.2 + 2.0 * confidence, rot, cx, cy):
        ax.add_patch(
            patches.Circle((x, y), 1.6, facecolor="#D4A017", edgecolor="none", alpha=0.35, zorder=2)
        )

    outer_agg = aggregate_embedding(snapshot["embedding"], rings[0]["n_nodes"])
    mid_agg = aggregate_embedding(snapshot["embedding"], rings[1]["n_nodes"])
    inner_probs = snapshot["ensemble_probs"]
    inner_vals = np.resize(inner_probs, rings[2]["n_nodes"])

    if show_edges:
        for i, (x1, y1) in enumerate(positions[0]):
            for j, (x2, y2) in enumerate(positions[1]):
                w = 0.5 * (outer_agg[i] + mid_agg[j]) * (0.35 + confidence)
                lw = 0.45 + 2.8 * min(1.0, w)
                alpha = min(1.0, 0.22 + 0.7 * min(1.0, w))
                ax.plot([x1, x2], [y1, y2], color="#F08C1D", linewidth=lw, alpha=alpha, zorder=2)
        for i, (x1, y1) in enumerate(positions[1]):
            for j, (x2, y2) in enumerate(positions[2]):
                w = 0.5 * (mid_agg[i] + inner_vals[j]) * (0.35 + confidence)
                lw = 0.45 + 2.8 * min(1.0, w)
                alpha = min(1.0, 0.22 + 0.7 * min(1.0, w))
                ax.plot([x1, x2], [y1, y2], color="#D6336C", linewidth=lw, alpha=alpha, zorder=2)

    node_sizes = [52, 44, 38]
    for ring, pts, size in zip(rings, positions, node_sizes):
        tex_list = textures[ring["class_name"]]
        for k, (x, y) in enumerate(pts):
            tex = tex_list[k % len(tex_list)]
            half = size / 2
            ax.imshow(
                tex,
                extent=(x - half, x + half, y + half, y - half),
                zorder=3,
                interpolation="bilinear",
            )
            ax.add_patch(
                patches.Circle(
                    (x, y),
                    half,
                    fill=False,
                    edgecolor="#8B1E3F" if ring["role"] != "outer" else "#F08C1D",
                    linewidth=1.0,
                    zorder=4,
                )
            )

    lamp = circular_texture(sample_rgb, 78)
    ax.imshow(lamp, extent=(cx - 39, cx + 39, cy + 39, cy - 39), zorder=5)
    ax.add_patch(patches.Circle((cx, cy), 42, fill=False, edgecolor=LAMP, linewidth=3, zorder=6))
    ax.add_patch(
        patches.FancyBboxPatch(
            (cx - 10, cy + 28),
            20,
            10,
            boxstyle="round,pad=0.2",
            facecolor=LAMP,
            edgecolor="#8A6A12",
            zorder=6,
        )
    )

    pred = trio[int(snapshot["pred"])]
    expected = trio[int(snapshot["expected"])]
    mode = "edges on" if show_edges else "edges hidden"
    ax.set_title(
        f"Flower pookalam | epoch {snapshot['epoch']} | expected: {expected} | "
        f"ensemble: {pred} | holdout: {snapshot['holdout_acc']:.1%} | "
        f"conf: {confidence:.2f} | {mode}",
        fontsize=9,
    )
    ax.text(
        0.5,
        0.015,
        "Flower photos CC BY 2.0 — credits in licenses/flower_photos_LICENSE.txt. "
        "Traits are image-derived, not Iris measurements.",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7,
        color="#4A3728",
    )


def build_textures(records, trio, image_size=72, per_class=8) -> dict:
    from .data import load_rgb

    textures = {name: [] for name in trio}
    counts = {name: 0 for name in trio}
    for rec in records:
        name = rec["class_name"]
        if counts[name] >= per_class:
            continue
        rgb = load_rgb(rec["path"], image_size)
        textures[name].append(circular_texture(rgb, image_size))
        counts[name] += 1
    return textures


def _render_rgb(snapshot, layout, textures, sample_rgb, trio, show_edges, canvas):
    fig, ax = plt.subplots(figsize=(8.2, 8.2), facecolor=CREAM)
    draw_frame(ax, snapshot, layout, textures, sample_rgb, trio, show_edges, canvas)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    rgb = buf[:, :, :3].copy()
    plt.close(fig)
    return rgb


def write_gif_and_still(
    snapshots: list[dict],
    layout: dict,
    textures: dict,
    sample_rgb: np.ndarray,
    trio: list[str],
    cfg: dict,
    gif_path: Path,
    still_path: Path,
):
    canvas = int(cfg["visual"]["canvas"])
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [
        Image.fromarray(_render_rgb(snap, layout, textures, sample_rgb, trio, True, canvas))
        for snap in snapshots
    ]
    hold = int(cfg["visual"]["hold_frames"])
    last = np.array(frames[-1])
    for k in range(hold):
        held = last.copy()
        # Pillow drops identical consecutive GIF frames; nudge one pixel so the linger survives.
        held[0, k % held.shape[1], 0] = (int(held[0, k % held.shape[1], 0]) + 1 + k) % 256
        frames.append(Image.fromarray(held))
    duration_ms = int(1000 / max(int(cfg["visual"]["gif_fps"]), 1))
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )

    still = Image.fromarray(
        _render_rgb(snapshots[-1], layout, textures, sample_rgb, trio, False, canvas)
    )
    still.save(still_path)
