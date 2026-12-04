# Assignment — Project 2 · Classifier Visualization

A condensed transcription of the task sheets in [`task-sources/`](task-sources/) (`Task-1.pdf` …
`Task-4.pdf`). The full wording lives in those PDFs; this file exists so the requirements of the
repository are readable without opening four PDFs.

## What has to be delivered

* `tasks.py` with the four plotting functions filled in (plus the optional Task #4 hook).
* The figures those functions produce.
* A short report (< 5 pages) that explains the axes and units, the colours, the evaluation setup,
  the comparison of the two classifiers, the overlapping / misclassified flowers, and the 3D views.
* The code on GitHub: a README, sufficient comments, and a UML-style class diagram.

`main.py` is the supplied driver and must not be edited. The four function signatures must not
change — the driver calls them exactly as they are declared.

## The supplied pipeline (`main.py`)

```python
X, y = iris.data[:, 2:4], iris.target          # petal length, petal width in cm
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=.3,
                                                  stratify=y, random_state=42)
scaler = StandardScaler().fit(X_train)         # 105 flowers, never the validation ones
xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
```

Two classifiers are fitted on the standardized petals — a `LogisticRegression(max_iter=500)` and a
`RandomForestClassifier(n_estimators=100, random_state=42)` — and every probe of the 160 × 120 grid
is labelled (`region`) and scored (`probabilities`). A third model is fitted for the 3D tasks on
`iris.data[mask][:, [1, 2, 3]]` (sepal width, petal length, petal width — **raw cm, not
standardized**) with `mask = y > 0`, so it only ever sees the 100 versicolor / virginica flowers.

## Task #1 — `plot_regions` and `plot_probabilities`

`plot_regions(ax, xx, yy, region, X, y)`

* Fill the plane with the predicted species (`contourf` over `region`), not with the probabilities.
* Scatter the measured flowers on top, coloured by their true species.
* Label both axes with the feature name **and the unit**; give both axes readable ticks.
* A flower whose colour disagrees with the band under it is a misclassification — the picture has to
  make that visible.

`plot_probabilities(axes, xx, yy, probabilities, class_names)`

* One panel per species, each showing `probabilities[..., k]`.
* All three panels share one 0–1 colour scale, each with its own colorbar, so the panels can be
  compared.
* The task sheet's worked example is the probe at (5.0, 1.2) cm: setosa 0.01, versicolor 0.85,
  virginica 0.14.

Typical pitfall the sheet warns about: a grid of 12 probes cannot show a boundary — the point of the
exercise is to move from 12 to 117 to 19 200 probes and watch the picture stop being blocky.

## Task #2 — `plot_boundary_3d`

`plot_boundary_3d(ax, model, X, y)`

* Scatter the 100 two-species flowers in 3D (`x2` sepal width, `x3` petal length, `x4` petal width).
* Draw the surface where the model is undecided, `q = 0.5`. For a linear model the score is
  `s = w2·x2 + w3·x3 + w4·x4 + b` and `s = 0` is exactly that plane, so
  `x4 = -(w2·x2 + w3·x3 + b) / w4`.
* Label the three axes with the feature name and the unit.

## Task #3 — `plot_probability_3d`

`plot_probability_3d(ax, model, X, y)`

* Probe an 11 × 15 × 11 = 1815-point grid across the measured ranges of `x2`, `x3`, `x4`, and colour
  each probe by the model's probability of virginica.
* `probes.shape == (1815, 3)`, `p = model.predict_proba(probes)`, `p.shape == (1815, 2)`, and for
  this two-species model `model.classes_ == [1, 2]`, so the second column `p[:, 1]` is
  P(virginica).
* One fixed 0–1 colour scale, labelled colourbar, three labelled axes. Outlined circles mark the
  measured flowers.

## Task #4 — optional extension (one, explained)

Pick a theme that helps a reader answer a question about the classifier, and say in the report what
was extended and what it makes visible. Two options are suggested:

**A. Replay the saved classifier states.** `data/learning_states.npz` holds 301 states (one per
epoch): `weights[e]` of shape `(2, 3)` and `biases[e]` of shape `(3,)`. The states act on the
*standardized* petal measurements, so they must be paired with a `StandardScaler` fitted on the same
training split. `draw_frame(ax, state, grid, shape, X, y)` is the optional hook for this. Pair the
frames with `data/learning_history.csv` (301 rows: epoch, train accuracy, validation accuracy).
Reference points given by the sheet: epoch 0 → 26.7 % / 26.7 %, epoch 15 → 70.5 % / 68.9 %,
epoch 300 → 97.1 % / 91.1 % (41 of 45 validation flowers).

**B. Probe the 3D boundary.** Keep the `q = 0.5` plane of Task #2 and colour the 1815 probes of
Task #3 by their own `q`, so the geometry and the probability are read from the same picture.

Both options are implemented here — see `task4_learning_replay.py` and `task4_boundary_probes.py`,
and the Task #4 section of [`README.md`](README.md).
