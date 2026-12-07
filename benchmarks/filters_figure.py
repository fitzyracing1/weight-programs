"""Picture of first-layer (W0) filters: fp32 vs programs vs searched seeds vs scales-only,
at a low rate (~0.05 bits/weight) and a higher one (~0.3)."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weightprog import pcodec, pipeline  # noqa: E402
from weightprog.data import load_mnist  # noqa: E402
from weightprog.nn import MLP  # noqa: E402

Xtr, ytr, Xte, yte, dname = load_mnist()
model = MLP([784, 256, 128, 10])
p = dict(np.load(Path.home() / ".cache" / "subbit" / f"mlp_{dname}.npz"))
rows = []
for f in sorted((ROOT / "results").glob("matched_mnist_*.csv")):
    rows += list(csv.DictReader(open(f)))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

methods = ["programs", "seeds-search", "scales-only", "mixed"]
targets = [0.05, 0.3]
units = list(range(8))
fig, axes = plt.subplots(len(targets) * 2, len(units), figsize=(1.3 * len(units), 1.35 * len(targets) * 2))
# layout: for each target, one row of fp32? simpler: rows = [fp32, programs, seeds, scales-only, mixed] per target -> too many
plt.close(fig)
rowspec = []
for t in targets:
    rowspec.append((t, "fp32"))
    for m in methods:
        rowspec.append((t, m))
fig, axes = plt.subplots(len(rowspec), len(units), figsize=(1.25 * len(units), 1.3 * len(rowspec)))
cache = {}
for ri, (t, m) in enumerate(rowspec):
    if m == "fp32":
        W = p["W0"]
        label = f"fp32\n(target {t})"
    else:
        cand = [r for r in rows if r["method"] == m and float(r["target"]) == t and r["run_seed"] == "0"]
        if not cand:
            continue
        r = cand[0]
        key = (m, r["block"], r["prog_bits"])
        if key not in cache:
            mode = {"programs": pcodec.MODE_PROGRAM, "seeds-search": pcodec.MODE_SEED,
                    "scales-only": pcodec.MODE_SEED_NOSEARCH, "mixed": pcodec.MODE_MIXED}[m]
            codes, _ = pipeline.compress(model, p, block=int(r["block"]), mode=mode,
                                         prog_bits=int(r["prog_bits"]), seed_bits=12,
                                         grids={"W0": 28})
            _, q2 = pipeline.finetune_scales(model, p, codes, Xtr, ytr, steps=600, lr=3e-3, seed=0)
            cache[key] = q2
        W = cache[key]["W0"]
        label = f"{m}\n{float(r['bits_per_weight']):.3f} b/w"
    for ci, u in enumerate(units):
        ax = axes[ri, ci]
        f = W[:, u].reshape(28, 28)
        v = np.abs(f).max() + 1e-12
        ax.imshow(f, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_xticks([])
        ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(label, fontsize=8)
fig.suptitle("MNIST MLP first-layer filters (columns of W0), after scale/bias fine-tuning", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "results" / "first_layer_filters.png", dpi=110)
print("saved")
