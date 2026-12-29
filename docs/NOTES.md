# Flower / Iris path notes

This repository keeps the original MNIST pookalam (`run.py`, `pookalam-network.ipynb`). The flower path is a second pipeline beside it.

## What this path is

A local CPU classifier for **three** flower photo classes, plus a separate Iris baseline. Default trio: `daisy`, `sunflower`, `rose`. Any three of `{daisy, dandelion, rose, sunflower, tulip}` can be set in `config.yaml`.

The pookalam visual is driven by **ensemble** outputs (stacked meta-model). No single network owns the rings.

## Data sources

### Flower photos (no login)

- URL: https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
- Same Flickr photos as the Kaggle `imsparsh/flowers-dataset` set.
- Archive folders: `daisy/`, `dandelion/`, `roses/`, `sunflowers/`, `tulips/`.
- Canonical names used in config: `daisy`, `dandelion`, `rose`, `sunflower`, `tulip`.
- License: Creative Commons Attribution 2.0. Photographer credits live in the archive `LICENSE.txt` and are copied to `licenses/flower_photos_LICENSE.txt`.
- If flower photos appear in GIF/still output, captions credit CC BY 2.0 and point at that license file.

### Kaggle imsparsh split

- Dataset: https://www.kaggle.com/datasets/imsparsh/flowers-dataset
- Not committed. Fetch with `./download-data.sh` after Kaggle credentials exist, or unpack a manual download into `data/kaggle_flowers/`.
- If that folder is present, training uses it.
- Credentials are never copied into this repo.
- Kaggle `test/` images are unlabeled. Accuracy is reported on a **stratified holdout** carved from labeled train photos.
- If the Kaggle folder is missing, the TensorFlow photos are the training source. Token and manual steps: `docs/KAGGLE.md` and `docs/DATA.md`.

### Iris baseline (separate)

- Fisher / Anderson Iris measurements from `data/iris/Iris.csv` after `./download-data.sh`, with `sklearn.datasets.load_iris()` as fallback.
- This is a real 4-feature → hidden → 3-class run on **Iris**, not on daisy/dandelion/rose/sunflower/tulip.
- There are **no** published sepal/petal tables for those five garden flowers in this project, and none are invented.

## Image-derived traits (not botanical Iris measurements)

Each flower photo yields four classical-CV numbers:

1. Bloom-mask area fraction
2. Bloom diameter / circumference (mask geometry)
3. Petal length/width from the bloom bounding geometry
4. Mean bloom color (hue or RGB summary)

These are **image-derived traits**. They are not sepal length, sepal width, petal length, or petal width as in the Iris table.

### Flora / paper ranges (sanity bounds only)

Used only as documented sanity checks after extraction. They never become fake training rows.

| Class | Typical bloom size (order of magnitude) | Notes / gaps |
|---|---|---|
| daisy (*Bellis perennis* and similar) | heads often ~2–3 cm | Photos mix species and close-ups; pixel size is not centimetres. |
| dandelion (*Taraxacum*) | heads often ~2–5 cm | Same scale gap. |
| rose (garden *Rosa*) | blooms often ~5–12 cm | Cultivar range is wide. |
| sunflower (*Helianthus*) | heads often ~10–30+ cm | Close-up photos destroy absolute scale. |
| tulip (*Tulipa*) | blooms often ~3–8 cm | Same scale gap. |

Gap: the photo datasets have no ruler, no camera calibration, and no species-level botanical sheet. Pixel diameter is a relative image trait, not a field measurement.

## Models

- NumPy from-scratch MLP on the 4 image-derived traits.
- sklearn baselines on the same 4 traits: logistic regression, SVM, random forest.
- Small scratch CNN on resized RGB photos.
- Frozen MobileNet embeddings + tiny head when a CPU torch/torchvision (or equivalent) install works. If that install is too heavy, a smaller CPU embedding is used and the skip is recorded in `output/flowers_run_report.json`.
- Flower-path requirements pin `numpy<2` because the tested CPU wheel is `torch==2.2.2`, which was built against NumPy 1.x. Tensor conversion still goes through Python lists as a belt-and-suspenders bridge.
- Ensemble: stacking. sklearn meta-model on member probability outputs.
- Fractals / phyllotaxis: renderer only. Golden-angle parameters may follow trained outputs. Fractal features never enter a classifier.

## Visual

- Training GIF keeps connection lines, in the same spirit as `output/pookalam_training.gif`.
- After stratified holdout accuracy stops improving, a final still is written with edges hidden, same rings/nodes, flower textures kept.
- Layout is dynamic: larger mean bloom circumference → outer ring, then middle, then inner. Node counts follow flower size.
- Creative reference image (not dataset species): concentric rings, lamp center. Baseline Wikimedia/PIB pookalam photos are layout reference only; species in those photos are unverified.

## What this path does not do

- Does not replace or rewrite the MNIST runner.
- Does not invent Iris-style morphometric tables for the five photo classes.
- Does not train on unlabeled Kaggle test images.
- Does not put Kaggle secrets in the repo.
