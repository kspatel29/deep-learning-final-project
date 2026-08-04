# Deep Learning Final Project — ROGII Wellbore Geology Prediction (CS 7643)

Code for the Kaggle *ROGII Wellbore Geology Prediction* competition: predicting
True Vertical Thickness (TVT, the drill bit's stratigraphic position) along the
unobserved toe of a horizontal well from its gamma-ray log, trajectory, and a
paired vertical reference log (typewell).

## Kaggle submission notebooks

- **`kaggle_pf/kaggle_pf_submission.ipynb`** — our best submission (public LB
  **8.259**). A self-contained typewell particle-filter + structural-projection
  pipeline; depends only on `numpy`/`pandas`/`scipy` plus the competition data,
  and needs no trained weights.
- **`kaggle/kaggle_submission.ipynb`** — the deep-learning submission (public LB
  **12.02**): an increment-prediction model that predicts the per-station change
  in TVT and integrates it from the last observed value.

## Repository layout

- `src/tvt/` — core library: I/O, features, the particle filter, structural
  projection, cross-validation, cost-volume/DP inference, and submission builders.
- `scripts/` — cross-validation, reproduction, training, and submission scripts.
- `kaggle/`, `kaggle_pf/` — the two Kaggle submission notebooks and packaging.
- `tests/` — unit tests for the library modules.
- `docs/` — design notes and plans.

## Attribution

The typewell particle-filter / beam-search pipeline **reproduces and extends** the
public Apache-2.0 Kaggle notebook *ROGII Solution* by kaiwalyaatulraut
(<https://www.kaggle.com/code/kaiwalyaatulraut/rogii-solution>). Our extensions
include a neighbour-surface dip prior, a decorrelated multi-family blend, and an
exact grid hidden-Markov decoder.

## Not included

- The competition dataset (`rogii-wellbore-geology-prediction-data/`) — download
  it from the Kaggle competition page.
- Trained deep-learning weights (`final_all.pt`, ~90 MB) — excluded for size; the
  particle-filter notebook above is self-contained and requires no weights.
