"""Task #4 extension (option A) — probabilities around the 3D decision plane.

The question this extension answers:
    Where is the two-species classifier confident, and where is it undecided?

Task #2 draws the q = 0.5 plane; Task #3 colours a 3D grid by
q = P(virginica | x2, x3, x4).  This figure keeps both at once: the plane stays
where it is, and every probe carries its own probability.  A probe that lies on
the plane must be exactly q = 0.5, so the colour has to switch from one side of
the surface to the other.

Left  panel: the plane and the same probes in one flat colour ("before").
Right panel: the same view with the probability colouring ("after").

Run from the assignment folder:  python task4_boundary_probes.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# 与 TODO-C / TODO-D 完全一致的外观参数，保证这张图和六张核心图是一套
PLANE = dict(color="#759a9e", alpha=.32, edgecolor="#41585A", linewidth=.8)
VIEW = dict(elev=25, azim=140)


def build_model():
    """Fit exactly the binary model that main.py fits (versicolor vs virginica)."""
    iris = load_iris()
    mask = iris.target > 0
    X3 = iris.data[mask][:, [1, 2, 3]]      # x2 sepal width, x3/x4 petal length/width
    y3 = iris.target[mask]
    return LogisticRegression(max_iter=1000).fit(X3, y3), X3, y3


def plane_mesh(model, steps=24):
    """The q = 0.5 surface: w2*x2 + w3*x3 + w4*x4 + b = 0 solved for x4."""
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2g, x3g = np.meshgrid(np.linspace(2.0, 3.75, steps),   # sepal width range
                           np.linspace(4.3, 5.4, steps))   # window where x4 stays in the box
    return x2g, x3g, -(w2 * x2g + w3 * x3g + b) / w4


def probe_grid(X3, n=(11, 15, 11)):
    """The same 11 x 15 x 11 = 1815 probes as Task #3."""
    axes = [np.linspace(X3[:, k].min(), X3[:, k].max(), n[k]) for k in range(3)]
    return np.column_stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    model, X3, y3 = build_model()
    x2g, x3g, x4g = plane_mesh(model)
    probes = probe_grid(X3)
    q = model.predict_proba(probes)[:, 1]                  # P(virginica) per probe

    # How well does the drawn plane agree with the colour boundary?  A probe is
    # ambiguous (q ~ 0.5) exactly when its signed score is zero, so its distance
    # to the plane should be ~0 for the probes coloured mid-scale.
    w = model.coef_[0]
    signed = probes @ w + model.intercept_[0]              # w2*x2 + w3*x3 + w4*x4 + b
    distance = np.abs(signed) / np.linalg.norm(w)          # cm, perpendicular
    undecided = np.abs(q - .5) < .01
    print(f"{len(probes)} probes, {undecided.sum()} of them within q = 0.5 +- 0.01")
    print(f"their distance to the drawn plane: max {distance[undecided].max():.3f} cm")

    fig = plt.figure(figsize=(13.5, 6.2))
    before = fig.add_axes([.03, .06, .40, .78], projection="3d")
    after = fig.add_axes([.455, .06, .40, .78], projection="3d")
    cax = fig.add_axes([.90, .30, .013, .42])

    # Left: the same probes without the probability, so the plane is all you see
    before.scatter(*probes.T, s=5, color="#8C8C8C", alpha=.28, depthshade=False)

    # Right: the same probes coloured by their own probability
    points = after.scatter(*probes.T, c=q, cmap="viridis_r", vmin=0, vmax=1,
                           s=6, depthshade=False, alpha=.75)
    bar = fig.colorbar(points, cax=cax, ticks=[0, .25, .5, .75, 1])
    bar.set_label(r"$q = P(\mathrm{virginica}\mid x_2,x_3,x_4)$", labelpad=8)

    for ax, title in ((before, "the plane alone"), (after, "the plane plus one colour per probe")):
        ax.plot_surface(x2g, x3g, x4g, **PLANE)
        ax.set(xlabel=r"$x_2$  sepal width (cm)",
               ylabel=r"$x_3$  petal length (cm)",
               zlabel=r"$x_4$  petal width (cm)",
               zlim=(.8, 2.6), title=title)
        ax.view_init(**VIEW)
        ax.tick_params(labelsize=8)

    fig.suptitle("Where the classifier changes its mind", fontsize=15, y=.97)
    fig.text(.5, .915, "yellow = surely versicolor, purple = surely virginica, "
                       f"and the q = 0.5 colour boundary lands on the plane "
                       f"to within {distance[undecided].max():.2f} cm",
             ha="center", fontsize=10)

    path = args.out / "boundary_probes.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("SAVED", path)


if __name__ == "__main__":
    main()
