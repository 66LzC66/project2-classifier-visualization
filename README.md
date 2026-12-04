# Project 2 — Classifier Visualization

Coursework for *Python Programming* (SZU). The goal is not to build a better classifier but to
**show what a fitted classifier is doing**: which regions it predicts, how sure it is, what its
decision boundary looks like in 3D, and how all of that changes while it learns.

Every figure in this repository is produced by Matplotlib from the supplied pipeline in
[main.py](main.py). No model is retrained in order to be drawn — the plotting functions receive an
already fitted model and only draw it. The one exception is the self-contained Task #4 probe script,
which refits the same binary model so it can run on its own.

## The setup

| item | value |
|---|---|
| features (Tasks 1) | `x3` petal length (cm), `x4` petal width (cm) — `iris.data[:, 2:4]` |
| features (Tasks 2–3) | `x2` sepal width, `x3` petal length, `x4` petal width — three species → two |
| split | `train_test_split(test_size=.3, stratify=y, random_state=42)` → 105 train / 45 validation |
| scaling | `StandardScaler` fitted **on the 105 training flowers only** |
| probe grid | `meshgrid(linspace(.6, 7.3, 160), linspace(-.1, 2.8, 120))` = 19 200 positions |

## Results

| task | model | validation accuracy |
|---|---|---|
| 1–2 (2D, three species) | `LogisticRegression(max_iter=500)` | **91.1 %** (41/45) |
| 1–2 (2D, three species) | `RandomForestClassifier(n_estimators=100, random_state=42)` | **95.6 %** (43/45) |
| 3–4 (3D, versicolor vs virginica) | `LogisticRegression(max_iter=1000)` on raw cm | separates the two species with one plane |

## The figures

All of them land in [`outputs/`](outputs/); regenerate with the three commands below.

| file | the question it answers |
|---|---|
| `logistic_regions.png`, `forest_regions.png` | Which species does the classifier predict at every position? |
| `logistic_probabilities.png`, `forest_probabilities.png` | How *sure* is it, per species, on a shared 0–1 scale? |
| `boundary_3d.png` | Where does the two-species classifier switch from versicolor to virginica? |
| `probability_3d.png` | What does that confidence look like as a volume? |
| `learning_snapshots.png` *(Task #4)* | How do the predicted regions move while the classifier learns? |
| `learning.gif` *(Task #4)* | The same, as an animation, next to the accuracy curve of each state |
| `accuracy.png` *(Task #4)* | Where does the training/validation gap open? |
| `boundary_probes.png` *(Task #4)* | Which locations sit on the decision plane, i.e. where is the model undecided? |

## Quick start

```bash
pip install -r requirements.txt

python main.py --completed        # the six core figures
python task4_learning_replay.py   # Task #4: snapshots + accuracy curves + learning.gif
python task4_boundary_probes.py   # Task #4: decision plane + per-probe probability
```

`--completed` is a self-check supplied with the assignment: it makes `main.py` exit with status 1
if any `NotImplementedError` is still raised, so `EXIT=0` is proof that all four plotting tasks
have been filled in.

## Repository layout

```
main.py                        supplied pipeline — untouched, never edited
tasks.py                       the four plotting tasks + the Task #4 hook
task4_learning_replay.py       Task #4 extension: replay the 301 saved states
task4_boundary_probes.py       Task #4 extension: plane + probability in one view
requirements.txt               numpy, matplotlib, scikit-learn, pillow
data/                          the supplied saved states and accuracy history
task-sources/                  the four task sheets the code follows
outputs/                       every figure this repository produces
ASSIGNMENT.md                  the four task sheets, condensed into readable text
```

## Code structure

```mermaid
classDiagram

    class IrisFlowers {
        +X : 150 by 2 array, petal length and width in cm
        +y : 150 labels, setosa 0 versicolor 1 virginica 2
    }

    class FittedClassifier {
        +classes_ : array of the trained labels
        +coef_ : array of weights
        +intercept_ : array of bias
        +predict_proba(X) ndarray
    }

    class SavedStates {
        +weights : 301 by 2 by 3 array, one state per epoch
        +biases : 301 by 3 array
        +history : 301 epochs of train and validation accuracy
    }

    class main {
        <<driver>>
        +build_split()
        +fit_two_classifiers()
        +fit_binary_model()
        +save(name, draw, kind)
    }

    class tasks {
        <<plotting module>>
        +palette : INK COLORS PASTEL NAMES XLIM YLIM
        +plot_regions(ax, xx, yy, region, X, y) None
        +plot_probabilities(axes, xx, yy, probabilities, class_names) None
        +plot_boundary_3d(ax, model, X, y) None
        +plot_probability_3d(ax, model, X, y) None
        +draw_frame(ax, state, grid, shape, X, y, scaler) ndarray
    }

    class task4_learning_replay {
        <<Task 4 extension>>
        +build_inputs()
        +correctness(state, scaler, X, y, index) int
        +main()
    }

    class task4_boundary_probes {
        <<Task 4 extension>>
        +build_model()
        +plane_mesh(model) ndarray
        +probe_grid(X3) ndarray
        +main()
    }

    main ..> IrisFlowers : loads
    main ..> FittedClassifier : fits, never plots itself
    main ..> tasks : hands over axes and fitted model
    tasks ..> IrisFlowers : scatters
    task4_learning_replay ..> SavedStates : replays
    task4_learning_replay ..> tasks : reuses draw_frame
    task4_boundary_probes ..> FittedClassifier : fits its own binary model
    task4_boundary_probes ..> IrisFlowers : probes the same space
```

The separation to notice: **`main.py` fits, `tasks.py` draws.** That is why every plotting function
receives `ax`/`axes` as its first argument and builds no figure of its own — the same function can be
reused inside a 1×3 panel, a single 3D axes, or an animation frame.

## What each task does

**Task #1 — `plot_regions(ax, xx, yy, region, X, y)`.** A `contourf` of the predicted species over
the probe grid, three pastel bands from a `ListedColormap`, plus the measured flowers scattered on
top in three saturated colours. A flower whose colour disagrees with the band it sits in *is* a
misclassification, so the picture doubles as an error plot.

**Task #1 — `plot_probabilities(axes, xx, yy, probabilities, class_names)`.** One panel per species,
each showing `probabilities[..., k]` with the *same* `np.linspace(0, 1, 11)` levels and its own
0–1 colorbar. Identical scales are what make the three panels comparable: the virginica panel is
dark exactly where the setosa panel is bright. `viridis_r` is used throughout this repository so
that "bright" always means "low probability", in 2D and in 3D alike.

**Task #2 — `plot_boundary_3d(ax, model, X, y)`.** The supplied binary model is fitted in raw cm, so
the boundary is the set `w2·x2 + w3·x3 + w4·x4 + b = 0`, i.e. the plane where
`q = sigmoid(score) = 0.5`. Solved for the height: `x4 = -(w2·x2 + w3·x3 + b) / w4`. The `x3` window
of the plane is deliberately narrow (4.3–5.4 cm): over the whole petal-length range `x4` would run
from −0.9 to +4.1 cm and the surface would leave the 0.8–2.6 cm box, which Matplotlib does not clip
in 3D.

**Task #3 — `plot_probability_3d(ax, model, X, y)`.** An 11×15×11 = 1815-point probe volume, each
point coloured by `model.predict_proba(probes)[:, 1]` on a fixed `vmin=0, vmax=1` scale (column 1 is
virginica, because `classes_ == [1, 2]` for this two-species model).

## Task #4 — the extension

Two extension options in `task-sources/Task-4.pdf` are answered here.

### A. Learning replay (does not retrain anything)

`data/learning_states.npz` stores 301 snapshots of a linear classifier, one per training epoch.
`tasks.draw_frame(ax, state, grid, shape, X, y, scaler=None)` takes one `(W, b)` pair and paints the
regions it would predict on the **same** grid of Task #1. The states act on *standardized* petal
measurements, so the probe grid is standardized with the scaler fitted on the 105 training flowers
before it meets `W`:

```python
scores = (probe - scaler.mean_) / scaler.scale_ @ W + b
classes = scores.argmax(axis=1).reshape(shape)
```

Because nothing is refitted, the flowers never move and the only thing that changes between frames is
`θ = (W, b)`. What the extension makes visible:

* **the regions converge to an ordering**, from a nearly arbitrary split at epoch 0 to three bands
  stacked along petal length at epoch 300 — the classifier ends up imitating the feature that
  actually separates the species;
* **the accuracy of each state is checkable**, epoch 0 = 12/45, epoch 15 = 31/45,
  epoch 300 = 41/45 validation flowers, matching `learning_history.csv` (26.7 %, 68.9 %, 91.1 %);
* **the train/validation gap** (97.1 % vs 91.1 %) is only six points: a linear model this simple
  cannot overfit the petal data badly, even after 300 epochs.

### B. Plane and probabilities in one view

`task4_boundary_probes.py` keeps the `q = 0.5` plane of Task #2 and colours the 1815 probes of
Task #3 by their own `q`. A probe sitting on the plane must be exactly `q = 0.5`, so the colour has
to switch across the surface — and it does: the 12 probes with `|q − 0.5| < 0.01` lie within
**0.010 cm** of the drawn plane. The figure is two panels (plane alone / plane plus probability) so
the colour adds information instead of replacing the geometry.

## Data and provenance

`data/learning_states.npz`, `data/learning_history.csv` and the PDFs in `task-sources/` are supplied
with the assignment and are used unchanged. `main.py` and `requirements.txt` are also unchanged;
everything under `outputs/` is regenerated from the three commands above.

## Author

**66LzC66** — implementation, figures and the Task #4 extension.
