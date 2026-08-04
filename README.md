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

## Training and reproduction

All training and cross-validation was run on the Georgia Tech PACE-ICE SLURM
cluster. The Python scripts under `scripts/` are the portable entrypoints; the
`run_*.sbatch` files are the PACE-ICE job wrappers around them (they carry
absolute cluster paths and a `coc-ice` account, so adapt those for another
machine). Each script reads the competition data via the `ROGII_DATA_ROOT`
environment variable.

Key entrypoints:

- `scripts/train_dl.py` — trains the deep-learning drift model (predicts the
  per-station residual from an anchored baseline), the basis of the 12.02 LB
  submission.
- `scripts/rogii_repro_cv.py` — runs the ported particle-filter selector +
  structural-projection pipeline on our cross-validation split; this is the
  reproduction behind the 8.259 submission.
- `scripts/rogii_learned_track.py` — the learned-track (T^L) variant.
- `scripts/rogii_xattn_dl.py` — the learned cost volume C(MD, TVT) used as an
  HMM emission.
- `scripts/rogii_gridhmm.py` — the exact grid hidden-Markov fixed-interval
  smoother.
- `scripts/rogii_dipprior.py` — the neighbour-surface dip prior.
- `scripts/rogii_ensemble.py` — the decorrelated multi-family blend.

The remaining `diag_*`, `probe_*`, and `instrument_*` scripts are the diagnostic
experiments from our error-ceiling study and are not needed to reproduce a
submission.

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
