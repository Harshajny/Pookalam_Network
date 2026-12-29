# Pookalam Network: an Onam pookalam made of a real, training neural network

An animated Onam pookalam where every ring, line, and flicker is real data pulled from an actual neural network, the same 784→10→10 MNIST digit classifier built from scratch earlier in this project, captured mid-training and rendered as a traditional flower-petal rangoli.

**What it shows:** a fixed handwritten digit image being fed through the network at 200 different snapshots of training, watching the network's guess flicker through wrong answers before locking onto the correct digit as accuracy climbs; all rendered as concentric rings of nodes, with connection thickness driven by real trained weight magnitudes.

---

## The idea

Pookalams are traditional Onam flower arrangements: concentric rings of petals radiating outward from a center. Neural network diagrams are also, structurally, concentric layers radiating outward from an input. The visual grammar overlaps almost exactly: rings of "things," connected across rings, with the connections carrying meaning (color, thickness, density).

The goal was to make that overlap literal rather than decorative, not a flower shape with a neural net theme painted on top, but an actual neural network's actual training data, laid out in a pookalam's ring structure.

## The approach

### 1. Train the network with memory of its own past

A 784→10→10 digit classifier, built from scratch with `forward_propagation`, `back_propagation`, and `gradient_descent`. The one addition beyond a normal training run was a way to *remember* what the weights looked like at various points during training, since a normal run only keeps the final result.

### 2. Solve the "784 is too many to draw" problem honestly

The input layer has 784 neurons (one per pixel), far too many to draw as individual pookalam nodes without it becoming an unreadable smear. Rather than faking this layer as pure decoration, the 784 pixels (and their corresponding weights) are aggregated into 10 representative groups by splitting into 10 contiguous chunks and averaging each one. This keeps the outer ring visually clean while still being derived from real data, not invented.

The hidden layer and output layer, both already exactly 10 neurons, needed no simplification; every node and every connection there maps 1:1 to a real neuron and a real trained weight.

### 3. Fix one image, vary the weights, not the other way around

Training a neural network doesn't process one image at a time; every iteration runs the entire ~41,000-image training set through the network at once, and gradients are averaged across all of them before the weights update. That meant there was never a single "the image currently being trained on" to animate.

The resolution: pick **one single image** from the training set and never change it. What *does* change, frame to frame, is the shared network weights, snapshotted every 10 iterations across 2000 total. Each animation frame asks the same question with progressively better-trained weights: "what does the network currently think this one image is?"

### 4. Build the geometry from first principles

Every node's position comes from converting an angle and a radius into (x, y) coordinates, the standard trigonometric identity for placing points evenly around a circle (`x = cx + r·cos(θ)`, `y = cy + r·sin(θ)`), with each ring's angular spacing determined by how many nodes it holds and an optional rotation offset so rings interleave rather than stack in straight spokes.

Three rings, all 10 nodes each:
- **Outer ring**: the 10 aggregated pixel-groups (input layer stand-in)
- **Middle ring**: the network's real 10 hidden neurons
- **Inner ring**: the network's real 10 output neurons (digits 0–9)

Connections are fully fanned out (every node in one ring connects to every node in the next), matching how a real fully-connected layer actually works: 100 edges outer→hidden, 100 edges hidden→output.

### 5. Let weight magnitude drive the visuals

Every edge's line thickness and opacity is computed directly from `abs(weight)` at that snapshot; strong connections render bold and solid, weak or near-zero connections render thin and faint. As training progresses and the network's real weights shift, this produces exactly what it looks like: connections visibly strengthening and fading as the network actually learns.

### 6. Show the answer resolving, not just numbers changing

At the center of each frame sits a small pixel-art digit glyph, a live rendering of `argmax()` of the network's output for the one fixed sample image, at that snapshot's weights. Early frames show it flickering through wrong guesses (matching the near-random accuracy at the start of training); later frames converge and hold on the correct digit as accuracy climbs toward its final value; the true label, predicted digit, and live accuracy are all displayed together in the frame title.

### 7. Animate without looping back into the wrong-answer phase

A GIF loops by default, which meant it would jump straight from "correct, high-accuracy final frame" back to "wrong guess, iteration 0", undercutting the whole payoff. The final frame is deliberately repeated several extra times before the sequence ends, so the animation lingers on the resolved, correct answer rather than immediately restarting on a mispredicted one.

---

## What's real vs. what's simplified

| Element | Status |
|---|---|
| Hidden layer weights & connections | Real, exact, pulled directly from `W2` at each training snapshot |
| Output layer weights & connections | Real, exact, pulled directly from `W2` at each training snapshot |
| Input layer weights & connections | Real, but aggregated: 784 pixels/weights averaged into 10 groups per node, since drawing all 784 individually wasn't legible |
| Predicted digit at center | Real, computed via an actual forward pass through that snapshot's weights |
| Accuracy readout | Real, recomputed on the full ~41,000-image training set at each snapshot's weights |
| Ring layout, colors, petal styling | Stylistic choices, not derived from network data; this is the "pookalam" part |

Nothing in the final animation is randomly generated or simulated; every visual change traces back to an actual value produced during a real training run.

## Built with

NumPy (all network math, from scratch, no PyTorch/TensorFlow), Matplotlib (`FuncAnimation` + `Pillow` writer for the GIF), on Kaggle, using the MNIST digit-recognizer dataset.

---

## Local MNIST runner

The original notebook is unchanged. A local CPU runner sits beside it so the same 784→10→10 training GIF can be rebuilt off Kaggle.

The notebook reads `/kaggle/input/competitions/digit-recognizer/train.csv`. That file is Digit Recognizer `train.csv` (42,000 rows, `label` + `pixel0`…`pixel783`). There is no `data.csv` in this project. Datasets are not committed: GitHub blocks files over 100 MB, and the unpacked trees are too large for this branch.

```bash
git clone --branch extension-to-pookalam-network-work https://github.com/vaibhavbarmy/extension-to-pookalam-network-work.git
cd Pookalam_Network
./setup.sh
.venv/bin/python run.py
```

`setup.sh` creates `.venv` (Python 3.12 if present, otherwise `python3`), installs NumPy/Pandas/Matplotlib/Pillow, then runs `./download-data.sh --public-only` to fetch `data/train.csv` if missing. `run.py` is the notebook pipeline with local paths. Output: `output/pookalam_training.gif`.

Training is unseeded, same as the notebook, so the sample digit and accuracy curve change each run. Expect a few minutes on CPU.

## Flower / Iris extension

This second path keeps the original first principle: train first, then draw a pookalam from real model values. It does **not** replace the MNIST notebook or `run.py`.

Default task: classify a config-driven trio of flower photos (`daisy`, `sunflower`, `rose` out of `{daisy, dandelion, rose, sunflower, tulip}`) and render concentric rings whose node counts follow image-derived bloom circumference. Larger mean circumference goes on the outer ring, then middle, then inner.

A separate Iris `4→8→3` baseline still runs on real sepal/petal measurements. Those Iris columns are **not** copied onto daisy/dandelion/rose/sunflower/tulip. No public Iris-style table exists for those five photo classes, and none is invented here.

### Setup and run

Python 3.12 is the tested interpreter. The flower path needs a CPython that can install the CPU wheels in `requirements-flowers.txt`.

```bash
./setup.sh
./setup_flowers.sh
.venv/bin/python run_flowers.py
```

To fetch data only:

```bash
./download-data.sh              # public files, plus Kaggle originals if ~/.kaggle/kaggle.json is mode 600
./download-data.sh --public-only
```

`setup_flowers.sh`:

1. Creates `.venv` via `./setup.sh` if needed
2. Installs flower-path packages, including `numpy<2` so the pinned CPU `torch==2.2.2` wheel can run
3. Runs `./download-data.sh` for public flower/Iris files and, when credentials exist, the Kaggle splits
4. Copies CC BY 2.0 photographer credits to `licenses/flower_photos_LICENSE.txt`
5. Downloads any missing baseline pookalam reference photos

Edit `config.yaml` to change the trio, seed, epoch caps, holdout fraction, or node-count range.

### Data

Datasets stay out of git. Download them with `./download-data.sh`. Source table and placement rules: `docs/DATA.md`.

| Local path | Public / Kaggle | Origin | Role |
|---|---|---|---|
| `data/train.csv` | Public mirror of Kaggle Digit Recognizer | https://www.kaggle.com/competitions/digit-recognizer/data | MNIST runner |
| `data/flower_photos/` | Public, no login | TensorFlow Flowers tarball; same Flickr set as imsparsh; CC BY 2.0 | Flower fallback |
| `data/kaggle_flowers/` | Kaggle, login-gated | https://www.kaggle.com/datasets/imsparsh/flowers-dataset | Preferred flower split |
| `data/iris/Iris.csv` | Public | UCI Iris, Kaggle-style columns; card https://www.kaggle.com/datasets/uciml/iris | Iris baseline |
| `assets/baseline_pookalam/` | Public Wikimedia / PIB | layout reference only | Visual baseline |

Private Kaggle files need either:

- `~/.kaggle/kaggle.json` with mode `600`, then `./download-data.sh`, or
- a manual download from the Kaggle URLs above, placed at the paths in `docs/DATA.md`

Never commit `kaggle.json`. Digit Recognizer also requires accepting the competition rules before the official Kaggle download works.

If `data/kaggle_flowers/train/` is present, `run_flowers.py` trains on that labeled split. `test/` stays unlabeled and is not scored. Holdout is a stratified 20% slice of the labeled trio photos. `config.yaml` also caps each class at 280 images so the CPU run stays practical.

See `docs/KAGGLE.md` for token setup and manual download steps.

### Image-derived traits

Each resized photo yields four classical-CV numbers:

1. Bloom-mask area fraction
2. Bloom diameter / contour circumference
3. Petal length/width from bloom bounding geometry
4. Mean bloom hue

These are **image-derived traits**. They are not sepal length, sepal width, petal length, or petal width. Flora size ranges in `docs/NOTES.md` are sanity notes only. Close-up photos have no ruler, so pixel circumference is a relative image trait.

### Models and ensemble

All flower training is local CPU.

| Member | Input | Role |
|---|---|---|
| NumPy MLP `4→16→3` | 4 image-derived traits | From-scratch baseline, same spirit as the MNIST net |
| Logistic regression | same 4 traits | sklearn linear baseline |
| RBF SVM | same 4 traits | sklearn nonlinear baseline |
| Random forest | same 4 traits | sklearn tree baseline |
| Scratch CNN | 64×64 RGB | Small conv net; 128-d embedding is aggregated onto ring nodes |
| Frozen MobileNetV2 + tiny head | 224×224 RGB | ImageNet backbone frozen; only the 3-class head is trained |

Train photos are split again: 75% to fit members, 25% to fit the stacker. The ensemble is **stacking**: a sklearn logistic meta-model on the concatenated member class-probability vectors. Holdout accuracy of that stacked model is the number that drives early stopping.

The visual is owned by the **ensemble**, not by any single member. Fractal / phyllotaxis dots are renderer-only. Golden-angle seed count and rotation follow ensemble confidence. Fractal features never enter a classifier.

Iris stays a separate NumPy `4→H→3` run and is reported beside the flower scores. It does not vote in the flower ensemble.

### Visual

- Training GIF: `output/flowers_training.gif`. Connection lines stay on. Thickness/opacity follow aggregated CNN embedding magnitude and ensemble confidence.
- After stratified holdout accuracy stops improving (`patience` / `min_delta` in `config.yaml`), the best CNN snapshot is restored, the stacker is refit, and a still is written with edges hidden: `output/flowers_final.png`.
- Each ring is one flower from the trio. Node textures are circular crops of real photos from that class. Petal ellipses behind the rings give a carpet flavor; the ring/node layout stays.
- Center crop is the fixed holdout sample photo, with a lamp-like ring. Title shows epoch, expected class, ensemble class, holdout accuracy, and confidence.
- Caption credits CC BY 2.0 and points at `licenses/flower_photos_LICENSE.txt`.

### Outputs and report

| File | Contents |
|---|---|
| `output/flowers_training.gif` | Lined training animation |
| `output/flowers_final.png` | Line-free final still |
| `output/flowers_run_report.json` | Source, trio, trait sanity, member/ensemble/Iris accuracies, ring layout, skips |
| `output/flowers_snapshots.npz` | Per-epoch holdout accuracy, confidence, predictions, embeddings |

A verified CPU run on the Kaggle labeled split, trio daisy/sunflower/rose, seed 42, produced:

| Member | Holdout |
|---|---|
| Trait MLP | 53.6% |
| Logistic regression | 54.2% |
| SVM | 56.0% |
| Random forest | 55.4% |
| Scratch CNN | 68.5% |
| MobileNet head | 96.4% |
| Stacked ensemble | 96.4% |
| Iris baseline | 96.7% |

On that run the stacker matched MobileNet and did not beat it. Trait-only models sit well below the photo CNNs, which is expected: four hand traits discard most of the image. Ring order was outer sunflower (16 nodes), middle daisy (11), inner rose (7). Mean pixel circumferences were close because every photo is resized to 64×64 and the bloom often fills the frame. Layout still follows the measured order.

If TensorFlow photos are used instead of Kaggle, counts and scores will change. Re-run `run_flowers.py` and read `output/flowers_run_report.json`.

### Honest limits

- Heterogeneous garden-flower photos are a harder, messier family than MNIST digits or the Iris table. Perfecting this visual further needs better per-flower measurements, scale, and species control than these two public sets provide.
- Traditional Kerala pookalam flowers are not this five-class set. Baseline carpet photos are geometry references only.
- The original MNIST path remains NumPy-only. The flower path adds sklearn, OpenCV, and CPU PyTorch because the photo ensemble needs them.

More detail: `docs/NOTES.md`, `docs/BASELINE_URLS.md`, `licenses/README.md`.
