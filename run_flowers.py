"""Local CPU runner for the flower / Iris pookalam path. MNIST stays in run.py."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pookalam_flowers.config import load_config
from pookalam_flowers.data import collect_records, load_rgb, stratified_holdout
from pookalam_flowers.ensemble import StackingEnsemble, accuracy
from pookalam_flowers.iris_baseline import run_iris_baseline
from pookalam_flowers.mlp import NumpyMLP
from pookalam_flowers.models import (
    FrozenMobileNetHead,
    TinyCNN,
    images_to_nchw,
    train_sklearn_baselines,
)
from pookalam_flowers.render import build_textures, layout_from_traits, write_gif_and_still
from pookalam_flowers.traits import extract_trait_table, sanity_report

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm._base")


def _member_holdout_report(name, model_predict, X, y):
    pred = model_predict(X)
    return {name: accuracy(y, pred)}


def main():
    cfg = load_config()
    rng_seed = int(cfg["seed"])
    np.random.seed(rng_seed)
    trio = list(cfg["flowers"]["trio"])
    out_dir = cfg["_root"] / cfg["paths"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Iris baseline (separate 4→H→3 run)")
    iris_report = run_iris_baseline(cfg)
    print(f"  Iris holdout accuracy: {iris_report['holdout_accuracy']:.1%}")

    bundle = collect_records(cfg)
    records = bundle["records"]
    train_recs, hold_recs = stratified_holdout(
        records, float(cfg["flowers"]["holdout_fraction"]), rng_seed
    )
    print(f"Flower source: {bundle['source']}")
    print(f"Trio: {trio} | train {len(train_recs)} | holdout {len(hold_recs)}")

    size = int(cfg["flowers"]["image_size"])
    train_imgs = [load_rgb(r["path"], size) for r in train_recs]
    hold_imgs = [load_rgb(r["path"], size) for r in hold_recs]
    y_train = np.array([r["label"] for r in train_recs], dtype=int)
    y_hold = np.array([r["label"] for r in hold_recs], dtype=int)

    print("Extracting image-derived traits")
    Xtr_traits_raw, trait_rows_train = extract_trait_table(train_imgs)
    Xho_traits_raw, trait_rows_hold = extract_trait_table(hold_imgs)
    trait_scaler = StandardScaler()
    Xtr_traits = trait_scaler.fit_transform(Xtr_traits_raw)
    Xho_traits = trait_scaler.transform(Xho_traits_raw)
    trait_sanity = sanity_report(Xtr_traits_raw)

    fit_idx, stack_idx = train_test_split(
        np.arange(len(train_recs)),
        test_size=0.25,
        random_state=rng_seed,
        stratify=y_train,
    )

    print("Training NumPy trait MLP and sklearn baselines")
    mlp = NumpyMLP(4, int(cfg["flowers"]["mlp_hidden"]), 3, seed=rng_seed)
    mlp.fit(
        Xtr_traits[fit_idx],
        y_train[fit_idx],
        epochs=int(cfg["flowers"]["mlp_epochs"]),
        lr=float(cfg["flowers"]["mlp_lr"]),
    )
    sklearn_models = train_sklearn_baselines(Xtr_traits[fit_idx], y_train[fit_idx], rng_seed)

    member_hold = {}
    member_hold["trait_mlp"] = accuracy(y_hold, mlp.predict(Xho_traits))
    for name, model in sklearn_models.items():
        member_hold[name] = accuracy(y_hold, model.predict(Xho_traits))
        print(f"  {name} holdout: {member_hold[name]:.1%}")
    print(f"  trait_mlp holdout: {member_hold['trait_mlp']:.1%}")

    skipped = []
    mobilenet = None
    mobile_hold_probs = None
    mobile_stack_probs = None
    mobile_fit_probs = None
    try:
        print("Extracting frozen MobileNet embeddings")
        msize = int(cfg["flowers"]["mobilenet_size"])
        train_224 = [load_rgb(r["path"], msize) for r in train_recs]
        hold_224 = [load_rgb(r["path"], msize) for r in hold_recs]
        mobilenet = FrozenMobileNetHead(3, rng_seed)
        emb_train = mobilenet.extract(train_224)
        emb_hold = mobilenet.extract(hold_224)
        mobilenet.fit(emb_train[fit_idx], y_train[fit_idx])
        mobile_fit_probs = mobilenet.predict_proba_from_embeddings(emb_train[fit_idx])
        mobile_stack_probs = mobilenet.predict_proba_from_embeddings(emb_train[stack_idx])
        mobile_hold_probs = mobilenet.predict_proba_from_embeddings(emb_hold)
        member_hold["mobilenet_head"] = accuracy(y_hold, np.argmax(mobile_hold_probs, axis=1))
        print(f"  mobilenet_head holdout: {member_hold['mobilenet_head']:.1%}")
    except Exception as exc:
        skipped.append(
            {
                "component": "mobilenet",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        )
        print(f"  MobileNet skipped: {exc}")

    print("Training scratch CNN with stacking snapshots")
    Xtr_img = images_to_nchw(train_imgs)
    Xho_img = images_to_nchw(hold_imgs)
    cnn = TinyCNN(3, int(cfg["flowers"]["embedding_dim"]), rng_seed)

    def static_probs(indices, traits, images_nchw, include_cnn_probs=None, mobile_probs=None):
        probs = {
            "trait_mlp": mlp.predict_proba(traits),
            "logreg": sklearn_models["logreg"].predict_proba(traits),
            "svm": sklearn_models["svm"].predict_proba(traits),
            "random_forest": sklearn_models["random_forest"].predict_proba(traits),
        }
        if include_cnn_probs is not None:
            probs["cnn"] = include_cnn_probs
        if mobile_probs is not None:
            probs["mobilenet_head"] = mobile_probs
        return probs

    snapshots = []
    best_acc = -1.0
    best_state = None
    stale = 0
    patience = int(cfg["flowers"]["patience"])
    min_delta = float(cfg["flowers"]["min_delta"])
    max_epochs = int(cfg["flowers"]["cnn_epochs"])
    sample_i = 0
    expected = int(y_hold[sample_i])

    for epoch in range(max_epochs):
        loss = cnn.train_epoch(
            Xtr_img[fit_idx],
            y_train[fit_idx],
            batch_size=int(cfg["flowers"]["cnn_batch_size"]),
            lr=float(cfg["flowers"]["cnn_lr"]),
            seed=rng_seed + epoch,
        )
        cnn_stack = cnn.predict_proba(Xtr_img[stack_idx])
        cnn_hold = cnn.predict_proba(Xho_img)
        stack_members = static_probs(
            stack_idx,
            Xtr_traits[stack_idx],
            Xtr_img[stack_idx],
            include_cnn_probs=cnn_stack,
            mobile_probs=mobile_stack_probs,
        )
        hold_members = static_probs(
            None,
            Xho_traits,
            Xho_img,
            include_cnn_probs=cnn_hold,
            mobile_probs=mobile_hold_probs,
        )
        ensemble = StackingEnsemble(rng_seed)
        ensemble.fit(stack_members, y_train[stack_idx])
        ens_probs = ensemble.predict_proba(hold_members)
        ens_pred = np.argmax(ens_probs, axis=1)
        hold_acc = accuracy(y_hold, ens_pred)
        cnn_acc = accuracy(y_hold, np.argmax(cnn_hold, axis=1))
        embedding = cnn.embeddings(Xho_img[sample_i : sample_i + 1])[0]
        snapshots.append(
            {
                "epoch": epoch,
                "loss": loss,
                "holdout_acc": hold_acc,
                "cnn_holdout_acc": cnn_acc,
                "ensemble_probs": ens_probs[sample_i],
                "ensemble_confidence": float(np.max(ens_probs[sample_i])),
                "pred": int(ens_pred[sample_i]),
                "expected": expected,
                "embedding": embedding,
                "cnn_state": cnn.snapshot(),
            }
        )
        print(
            f"  epoch {epoch:02d} loss={loss:.3f} cnn_hold={cnn_acc:.1%} "
            f"ensemble_hold={hold_acc:.1%}"
        )
        if hold_acc > best_acc + min_delta:
            best_acc = hold_acc
            best_state = cnn.snapshot()
            stale = 0
        else:
            stale += 1
            if stale >= patience and epoch >= 3:
                print("  holdout accuracy stopped improving; stopping")
                break

    if best_state is not None:
        cnn.load_snapshot(best_state)

    cnn_hold = cnn.predict_proba(Xho_img)
    cnn_stack = cnn.predict_proba(Xtr_img[stack_idx])
    member_hold["cnn"] = accuracy(y_hold, np.argmax(cnn_hold, axis=1))
    print(f"  cnn holdout: {member_hold['cnn']:.1%}")

    final_stack_members = static_probs(
        stack_idx,
        Xtr_traits[stack_idx],
        Xtr_img[stack_idx],
        include_cnn_probs=cnn_stack,
        mobile_probs=mobile_stack_probs,
    )
    final_hold_members = static_probs(
        None,
        Xho_traits,
        Xho_img,
        include_cnn_probs=cnn_hold,
        mobile_probs=mobile_hold_probs,
    )
    final_ensemble = StackingEnsemble(rng_seed)
    final_ensemble.fit(final_stack_members, y_train[stack_idx])
    final_probs = final_ensemble.predict_proba(final_hold_members)
    final_pred = np.argmax(final_probs, axis=1)
    ensemble_acc = accuracy(y_hold, final_pred)
    print(f"  stacked ensemble holdout: {ensemble_acc:.1%}")

    if snapshots:
        snapshots[-1]["ensemble_probs"] = final_probs[sample_i]
        snapshots[-1]["ensemble_confidence"] = float(np.max(final_probs[sample_i]))
        snapshots[-1]["pred"] = int(final_pred[sample_i])
        snapshots[-1]["holdout_acc"] = ensemble_acc
        snapshots[-1]["embedding"] = cnn.embeddings(Xho_img[sample_i : sample_i + 1])[0]

    layout = layout_from_traits(trio, trait_rows_train, y_train, cfg)
    print("Ring layout (largest circumference outside):")
    for ring in layout["rings"]:
        print(
            f"  {ring['role']}: {ring['class_name']} "
            f"circ={ring['circumference']:.1f} nodes={ring['n_nodes']}"
        )

    textures = build_textures(train_recs, trio)
    sample_rgb = hold_imgs[sample_i]
    gif_path = out_dir / "flowers_training.gif"
    still_path = out_dir / "flowers_final.png"
    write_gif_and_still(
        snapshots,
        layout,
        textures,
        sample_rgb,
        trio,
        cfg,
        gif_path,
        still_path,
    )
    print(f"wrote {gif_path}")
    print(f"wrote {still_path}")

    report = {
        "source": bundle["source"],
        "kaggle_creds": bundle["kaggle_creds"],
        "trio": trio,
        "n_train": len(train_recs),
        "n_holdout": len(hold_recs),
        "trait_names": [
            "bloom_mask_fraction",
            "bloom_diameter_px",
            "petal_length_over_width",
            "mean_bloom_hue",
        ],
        "trait_note": "image-derived traits, never botanical Iris measurements",
        "trait_sanity": trait_sanity,
        "member_holdout_accuracy": member_hold,
        "ensemble_holdout_accuracy": ensemble_acc,
        "iris_baseline": iris_report,
        "layout": layout,
        "skipped": skipped,
        "artifacts": {
            "gif": str(gif_path),
            "still": str(still_path),
        },
        "license": "Flower photos CC BY 2.0; credits in licenses/flower_photos_LICENSE.txt",
    }
    report_path = out_dir / "flowers_run_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {report_path}")
    snap_path = out_dir / "flowers_snapshots.npz"
    np.savez_compressed(
        snap_path,
        epochs=np.array([s["epoch"] for s in snapshots]),
        holdout_acc=np.array([s["holdout_acc"] for s in snapshots]),
        confidence=np.array([s["ensemble_confidence"] for s in snapshots]),
        pred=np.array([s["pred"] for s in snapshots]),
        expected=np.array([s["expected"] for s in snapshots]),
        embeddings=np.stack([s["embedding"] for s in snapshots]),
        ensemble_probs=np.stack([s["ensemble_probs"] for s in snapshots]),
    )
    print(f"wrote {snap_path}")


if __name__ == "__main__":
    main()
