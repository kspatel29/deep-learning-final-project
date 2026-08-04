"""Early empirical task: spatial distribution of well heads + pad structure.
Outputs a recommendation for random-pad vs spatial-block CV.
Run: python scripts/run_eda_interleaving.py
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from tvt.io import load_dataset, data_root
from tvt.cv import pad_ids

ROOT = data_root()
OUT_TXT = os.path.join("docs", "plans", "eda_interleaving_report.txt")
OUT_PNG = os.path.join("docs", "plans", "head_positions.png")
TEST_IDS = ["000d7d20", "00bbac68", "00e12e8b"]

def head_xy(wd):
    return float(wd.features["X"].iloc[0]), float(wd.features["Y"].iloc[0])

def main():
    train = load_dataset(ROOT, "train")
    pads = pad_ids(train)
    ids = list(train.keys())
    heads = np.array([head_xy(train[w]) for w in ids])
    pad_of = np.array([pads[w] for w in ids])

    n_pads = len(set(pad_of))
    _, counts = np.unique(pad_of, return_counts=True)

    tree = cKDTree(heads)
    d, j = tree.query(heads, k=2)  # nearest other well
    nn_dist = d[:, 1]
    same_pad = pad_of[j[:, 1]] == pad_of
    within = nn_dist[same_pad]
    across = nn_dist[~same_pad]

    lines = []
    lines.append(f"train wells: {len(ids)}   pads: {n_pads}")
    lines.append(f"wells/pad: min={counts.min()} median={np.median(counts):.0f} max={counts.max()}")
    lines.append(f"nearest-neighbour head distance (ft): median={np.median(nn_dist):.1f}")
    if within.size:
        lines.append(f"  within-pad NN median={np.median(within):.1f}")
    if across.size:
        lines.append(f"  across-pad NN median={np.median(across):.1f}")
    for t in TEST_IDS:
        if t in train:
            lines.append(f"visible test {t}: IS a train well (target stripped) — pad {pads[t][:8]}")
    # Recommendation (labelled hypothesis):
    ratio = (np.median(across) / max(np.median(within), 1e-9)) if within.size and across.size else float("nan")
    lines.append("")
    lines.append("HYPOTHESIS (unverified until hidden-test scores land):")
    if np.isfinite(ratio) and ratio > 3:
        lines.append(f"  Pads are spatially compact (across/within NN ratio={ratio:.1f}). "
                     "Prefer pad-grouped GroupKFold AND report a spatial-block CV to bound the gap.")
    else:
        lines.append(f"  Pads spatially interleaved (across/within NN ratio={ratio:.1f}). "
                     "Random pad-grouped GroupKFold is representative.")

    os.makedirs(os.path.dirname(OUT_TXT), exist_ok=True)
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.figure(figsize=(8, 8))
    codes = {p: i for i, p in enumerate(sorted(set(pad_of)))}
    plt.scatter(heads[:, 0], heads[:, 1], c=[codes[p] for p in pad_of], s=8, cmap="tab20")
    for t in TEST_IDS:
        if t in train:
            hx, hy = head_xy(train[t]); plt.scatter([hx], [hy], marker="x", c="k", s=120)
    plt.title("Well head positions coloured by pad (x = visible test)")
    plt.xlabel("X"); plt.ylabel("Y"); plt.tight_layout(); plt.savefig(OUT_PNG, dpi=120)
    print(f"wrote {OUT_TXT} and {OUT_PNG}")

if __name__ == "__main__":
    main()
