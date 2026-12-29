"""Local runner for the Kaggle Pookalam Network notebook."""

from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    ROOT / "data" / "train.csv",
    ROOT / "train.csv",
    Path("/kaggle/input/competitions/digit-recognizer/train.csv"),
]
OUT_DIR = ROOT / "output"
GIF_PATH = OUT_DIR / "pookalam_training.gif"


def load_train_csv():
    for path in DATA_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "train.csv not found. Run ./setup.sh or put Kaggle Digit Recognizer train.csv in data/"
    )


data_path = load_train_csv()
data = pd.read_csv(data_path)
data = np.array(data)
m, n = data.shape
np.random.shuffle(data)
data_dev = data[0:1000].T
Y_dev = data_dev[0]
X_dev = data_dev[1:n] / 255.0
data_train = data[1000:m].T
Y_train = data_train[0]
X_train = data_train[1:n] / 255.0
print(m, n)
print(X_train.shape[1])


def init_params():
    W1 = np.random.rand(10, 784) - 0.5
    b1 = np.random.rand(10, 1) - 0.5
    W2 = np.random.rand(10, 10) - 0.5
    b2 = np.random.rand(10, 1) - 0.5
    return W1, b1, W2, b2


def ReLu(Z):
    return np.maximum(0, Z)


def softMax(A):
    A = np.exp(A - np.max(A, axis=0, keepdims=True))
    return A / np.sum(A, axis=0, keepdims=True)


def forward_propagation(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = ReLu(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softMax(Z2)
    return Z1, A1, Z2, A2


def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y


def derivative_ReLu(Z):
    return Z > 0


def back_propagation(Z1, A1, Z2, A2, W2, X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = 1 / m * dZ2.dot(A1.T)
    db2 = 1 / m * np.sum(dZ2, axis=1, keepdims=True)
    dZ1 = W2.T.dot(dZ2) * derivative_ReLu(Z1)
    dW1 = 1 / m * dZ1.dot(X.T)
    db1 = 1 / m * np.sum(dZ1, axis=1, keepdims=True)
    return dW1, db1, dW2, db2


def update(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2


def get_predictions(A2):
    return np.argmax(A2, 0)


def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size


ref = []


def gradient_descent(X, Y, iterations, alpha):
    W1, b1, W2, b2 = init_params()
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_propagation(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = back_propagation(Z1, A1, Z2, A2, W2, X, Y)
        W1, b1, W2, b2 = update(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        if i % 10 == 0:
            ref.append((W1.copy(), b1.copy(), W2.copy(), b2.copy()))
            print(i)
    return W1, b1, W2, b2


W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 2000, 0.1)
Z1, A1, Z2, A2 = forward_propagation(W1, b1, W2, b2, X_train)
final_acc = get_accuracy(get_predictions(A2), Y_train)
print(f"final train accuracy: {final_acc:.1%}")

sample_index = 400
X_sample = X_train[:, sample_index]
Y_sample = Y_train[sample_index]


def aggregate(X_sample):
    sample_split = np.array_split(X_sample, 10, axis=0)
    sample = []
    for i in range(10):
        sample.append(np.mean(sample_split[i]))
    return sample


def aggregate_W1(W1):
    result = []
    for neuron_i in range(10):
        row = W1[neuron_i]
        chunks = aggregate(row)
        result.append(chunks)
    return result


def poscalc(radius, n_nodes, start_offset):
    cx = 340
    cy = 340
    pos = []
    for i in range(n_nodes):
        angle_for_node_i = start_offset + i * (360 / n_nodes)
        angle_rad = math.radians(angle_for_node_i)
        x = cx + radius * math.cos(angle_rad)
        y = cy + radius * math.sin(angle_rad)
        pos.append((x, y))
    return pos


outer = poscalc(radius=260, n_nodes=10, start_offset=0)
hidden = poscalc(radius=175, n_nodes=10, start_offset=18)
output = poscalc(radius=95, n_nodes=10, start_offset=0)


def paintout(outer, hidden, W1):
    agg = []
    aggregated = aggregate_W1(W1)
    for i in range(10):
        for j in range(10):
            x1, y1 = outer[i]
            x2, y2 = hidden[j]
            weight = aggregated[j][i]
            agg.append((x1, y1, x2, y2, weight))
    return agg


def paintin(hidden, output, W2):
    agg = []
    for i in range(10):
        for j in range(10):
            x1, y1 = hidden[i]
            x2, y2 = output[j]
            weight = W2[j][i]
            agg.append((x1, y1, x2, y2, weight))
    return agg


digits = {
    0: ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    1: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    2: ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    3: ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    4: ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    5: ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    6: ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    7: ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    8: ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    9: ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def draw_frame(snapshot_index, ax):
    cx, cy = 340, 340
    ax.clear()
    ax.set_xlim(0, 680)
    ax.set_ylim(0, 680)
    ax.invert_yaxis()
    ax.axis("off")

    W1_s, b1_s, W2_s, b2_s = ref[snapshot_index]

    edges_outer_hidden = paintout(outer, hidden, W1_s)
    edges_hidden_output = paintin(hidden, output, W2_s)

    X_sample_col = X_sample.reshape(784, 1)
    _, _, _, A2_s = forward_propagation(W1_s, b1_s, W2_s, b2_s, X_sample_col)
    predicted_digit = int(np.argmax(A2_s))

    for (x1, y1, x2, y2, w) in edges_outer_hidden:
        lw = 0.3 + abs(w) * 3
        alpha = min(1.0, 0.15 + abs(w) * 0.6)
        ax.plot([x1, x2], [y1, y2], color="#F08C1D", linewidth=lw, alpha=alpha)

    for (x1, y1, x2, y2, w) in edges_hidden_output:
        lw = 0.3 + abs(w) * 3
        alpha = min(1.0, 0.15 + abs(w) * 0.6)
        ax.plot([x1, x2], [y1, y2], color="#D6336C", linewidth=lw, alpha=alpha)
    predictions_full = get_predictions(forward_propagation(W1_s, b1_s, W2_s, b2_s, X_train)[3])
    accuracy = get_accuracy(predictions_full, Y_train)

    for (x, y) in outer:
        ax.add_patch(patches.Circle((x, y), 10, facecolor="#FFF3D6", edgecolor="#F08C1D", linewidth=1, zorder=3))
    for (x, y) in hidden:
        ax.add_patch(patches.Circle((x, y), 9, facecolor="#FFF7D6", edgecolor="#C0392B", linewidth=1, zorder=3))
    for (x, y) in output:
        ax.add_patch(patches.Circle((x, y), 8, facecolor="#FFE6EF", edgecolor="#D6336C", linewidth=1, zorder=3))

    cell = 8
    bitmap = digits[predicted_digit]
    gh, gw = len(bitmap), len(bitmap[0])
    start_x = cx - (gw * cell) / 2
    start_y = cy - (gh * cell) / 2
    for ry, row in enumerate(bitmap):
        for rx, val in enumerate(row):
            if val == "1":
                ax.add_patch(
                    patches.Rectangle(
                        (start_x + rx * cell, start_y + ry * cell),
                        cell,
                        cell,
                        facecolor="black",
                        zorder=4,
                    )
                )

    ax.set_title(
        f"Snapshot {snapshot_index} | expected: {Y_sample} | predicted: {predicted_digit} | accuracy: {accuracy:.1%}",
        fontsize=10,
    )


last_index = len(ref) - 1
hold_frames = [last_index] * 15
frame_sequence = list(range(len(ref))) + hold_frames

OUT_DIR.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 7))


def animate(frame_number):
    actual_snapshot = frame_sequence[frame_number]
    draw_frame(actual_snapshot, ax)


ani = animation.FuncAnimation(
    fig,
    animate,
    frames=len(frame_sequence),
    interval=150,
)
ani.save(str(GIF_PATH), writer="pillow", fps=6)
print(f"wrote {GIF_PATH}")

fig, ax = plt.subplots(figsize=(7, 7))
draw_frame(0, ax)
fig.savefig(OUT_DIR / "frame_000.png")
draw_frame(last_index, ax)
fig.savefig(OUT_DIR / "frame_last.png")
print(f"wrote {OUT_DIR / 'frame_000.png'} and {OUT_DIR / 'frame_last.png'}")
