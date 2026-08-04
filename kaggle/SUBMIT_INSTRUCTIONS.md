# ROGII Wellbore TVT — Kaggle Submission Instructions

Everything here is offline-tested (a simulated `/kaggle/input` run reproduced the
exact validated submission). Follow these steps once; no internet or pip needed.

## What's in this folder
- `kaggle_submission.ipynb` — the inference notebook (Run All → writes `submission.csv`).
- `kaggle_pkg/` — the folder you upload as a **Kaggle Dataset**. Contains:
  - `final_all.pt` — our trained all-data DL model (~90 MB).
  - `tvt/` — the package source the notebook imports (`import tvt`).

---

## Step 1 — Create the model Kaggle Dataset from `kaggle_pkg/`
1. Kaggle → **Datasets** → **New Dataset**.
2. Upload the **contents of `kaggle_pkg/`** (drag in both `final_all.pt` and the
   `tvt/` folder). Keep the folder structure — `tvt/` must stay a subfolder next
   to `final_all.pt`.
3. Name the dataset **`rogii-tvt-model`** (recommended). It will mount at:

   ```
   /kaggle/input/rogii-tvt-model/
       final_all.pt
       tvt/...
   ```

   > The notebook does **not** hardcode this path — it auto-finds `final_all.pt`
   > anywhere under `/kaggle/input`, so a different dataset name still works. The
   > name just keeps things matching the docs.
4. Create / publish the dataset (Private is fine).

## Step 2 — Create the notebook and add both inputs
1. Kaggle → **Code** → **New Notebook**.
2. **File → Import Notebook** and upload `kaggle_submission.ipynb`
   (or open a blank notebook and paste the cells in order).
3. In the right-hand panel, **Add Input** twice:
   - the **competition dataset** (the ROGII wellbore competition data — this is
     added automatically if you start the notebook from the competition page), and
   - your **`rogii-tvt-model`** dataset from Step 1.
4. **Settings → Internet: OFF** (no installs are needed). Accelerator can be
   **None/CPU** (GPU is fine too but unnecessary — inference is seconds).

## Step 3 — Run and submit
1. **Run All.** The last cell prints a summary ending with:
   - `id-set match vs sample_submission: PASS`
   - `global TVT range: [...]  (no NaN/inf)`
   - `DONE — submit this submission.csv.`
2. It writes `/kaggle/working/submission.csv` (`id,tvt`).
3. **Submit** that `submission.csv` to the competition (Save Version → Submit, or
   the competition's Submit button pointing at the notebook output).

---

## How the notebook finds things (robustness notes)
- **Model / package**: globs `**/final_all.pt` under `/kaggle/input`, then adds
  that folder to `sys.path` so `import tvt` resolves to the uploaded package.
- **Competition data**: globs `**/*__horizontal_well.csv` and classifies each
  well as **train** (has a `TVT` column) or **test** (no `TVT`). It does *not*
  assume any specific competition path.
- **Marker surface**: uses the surface pickled inside `final_all.pt` (the exact
  validated path). If that were ever missing it refits on the competition train
  wells automatically (~40s).
- **Per-well safety net**: if any single well fails to build features or predict,
  that well falls back to a persistence prediction (last known `TVT`) so the
  submission is always **complete** and structurally valid — the run never aborts.

## If something looks off
- "final_all.pt not found …": you didn't add the model dataset as an input, or it
  isn't named/mounted under `/kaggle/input`. Re-check Step 1/2.
- "No `*__horizontal_well.csv` found …": the competition dataset isn't added as an
  input. Add it (Step 2.3).
- A well printed "persistence fallback": prediction failed for that one well but
  the submission is still complete; check that well's CSV columns if you want to
  investigate — submission is still valid to send.
