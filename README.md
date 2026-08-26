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
