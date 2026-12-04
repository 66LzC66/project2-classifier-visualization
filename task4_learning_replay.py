"""Task #4 extension — replay the saved classifier states (no retraining).

The question this extension answers:
    How do the predicted regions change while the classifier learns?

`data/learning_states.npz` holds 301 snapshots of a linear classifier, one per
training epoch: `weights[e]` is (2, 3) and `biases[e]` is (3,).  The two inputs
are the standardized petal length and petal width — the same two features as
Task #1.  Feeding every snapshot to `tasks.draw_frame` produces, in outputs/:

- learning_snapshots.png : epochs 0, 15 and 300 side by side on one fixed grid
- accuracy.png           : training / validation accuracy across the 301 states
- learning.gif           : the animation, one frame per state

Run from the assignment folder:  python task4_learning_replay.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import COLORS, INK, draw_frame


def build_inputs():
    """Rebuild exactly the data, split, scaler and grid that main.py uses."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target            # x3 petal length, x4 petal width
    train, validation = train_test_split(np.arange(len(y)), test_size=.3,
                                        stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])         # fitted on the 105 training flowers
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    return X, y, train, validation, scaler, xx, yy


def correctness(state, scaler, X, y, index):
    """How many flowers of `index` this saved state gets right (lecture lines 28-29)."""
    W, b = state
    prediction = (scaler.transform(X[index]) @ W + b).argmax(axis=1)
    return int(np.sum(prediction == y[index])), len(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--step", type=int, default=5,
                        help="epoch stride between animation frames")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    base = Path(__file__).resolve().parent

    X, y, train, validation, scaler, xx, yy = build_inputs()
    with np.load(base / "data" / "learning_states.npz") as data:
        weights, biases = data["weights"], data["biases"]
    states = [(weights[e], biases[e]) for e in range(len(weights))]

    def frame(ax, epoch):
        """Draw one saved state and return how many validation flowers it gets right."""
        draw_frame(ax, states[epoch], (xx, yy), xx.shape, X, y, scaler=scaler)
        return correctness(states[epoch], scaler, X, y, validation)[0]

    # 1) Three snapshots of the same grid -------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained")
    for ax, epoch in zip(axes, [0, 15, 300]):
        correct = frame(ax, epoch)
        ax.set_title(f"epoch {epoch}   validation {correct}/45", fontsize=13)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("The flowers never move; only the boundaries do", color=INK)
    fig.savefig(args.out / "learning_snapshots.png", dpi=160)
    plt.close(fig)

    # 2) Accuracy curves from the saved history -------------------------------
    history = np.genfromtxt(base / "data" / "learning_history.csv",
                            delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    ax.plot(history["epoch"], history["train_accuracy"], color=COLORS[0],
            linewidth=2, label="Train (105 flowers)")
    ax.plot(history["epoch"], history["val_accuracy"], color=COLORS[1],
            linewidth=2, linestyle="--", label="Validation (45 flowers)")
    for epoch in (0, 15, 300):
        row = history[history["epoch"] == epoch][0]
        ax.plot(epoch, row["train_accuracy"], "o", color=COLORS[0], ms=6)
        ax.plot(epoch, row["val_accuracy"], "o", color=COLORS[1], ms=6)
        ax.annotate(f"{row['val_accuracy']:.1%}", (epoch, row["val_accuracy"]),
                    textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9, color=COLORS[1])
    correct, total = correctness(states[300], scaler, X, y, validation)
    ax.set(xlabel="epoch (one pass over the training flowers)", ylabel="accuracy",
           ylim=(0, 1.05), title="Accuracy across the 301 saved states")
    ax.grid(alpha=.25)
    ax.legend(loc="lower right")
    fig.savefig(args.out / "accuracy.png", dpi=160)
    plt.close(fig)

    # 3) Animation: one frame per saved state, assembled with Pillow ----------
    train_acc = history["train_accuracy"]
    val_acc = history["val_accuracy"]
    frames, temporary = [], []
    for epoch in range(0, len(states), args.step):
        fig = plt.figure(figsize=(12, 5.4))
        ax = fig.add_axes([.055, .12, .44, .74])     # fixed boxes => no jitter
        axc = fig.add_axes([.60, .12, .36, .74])
        draw_frame(ax, states[epoch], (xx, yy), xx.shape, X, y, scaler=scaler)
        correct = correctness(states[epoch], scaler, X, y, validation)[0]
        # equal-length titles keep the axes box identical on every frame
        ax.set_title(f"epoch {epoch:3d}    validation {correct:2d}/45",
                     fontsize=13)
        ax.legend(loc="upper left", fontsize=9, frameon=False)

        axc.plot(history["epoch"], train_acc, color=COLORS[0], lw=2, label="train")
        axc.plot(history["epoch"], val_acc, color=COLORS[1], lw=2,
                 linestyle="--", label="validation")
        axc.axvline(epoch, color=INK, lw=1, alpha=.55)   # where we are now
        axc.plot(epoch, train_acc[epoch], "o", color=COLORS[0], ms=6)
        axc.plot(epoch, val_acc[epoch], "o", color=COLORS[1], ms=6)
        axc.set(xlabel="epoch", ylabel="accuracy", ylim=(0, 1.05),
                xlim=(-8, 308), title="accuracy of the same state")
        axc.grid(alpha=.25)
        axc.legend(loc="lower right", fontsize=9)

        path = args.out / f"frame_{epoch:03d}.png"
        fig.savefig(path, dpi=90)
        plt.close(fig)
        frames.append(Image.open(path).convert("P", palette=Image.ADAPTIVE,
                                               colors=256))
        temporary.append(path)
    frames[0].save(args.out / "learning.gif", save_all=True,
                   append_images=frames[1:], duration=120, loop=0)
    for path in temporary:
        path.unlink()

    print("SAVED", args.out / "learning_snapshots.png")
    print("SAVED", args.out / "accuracy.png")
    print("SAVED", args.out / "learning.gif", f"({len(frames)} frames)")
    for epoch in (0, 15, 300):
        right, total = correctness(states[epoch], scaler, X, y, validation)
        print(f"epoch {epoch:3d}: validation {right}/{total} correct")


if __name__ == "__main__":
    main()
