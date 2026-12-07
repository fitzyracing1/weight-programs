"""Programs vs seeds vs mixed at matched bits/weight on the MNIST MLP (784-256-128-10).

For every method and target rate, a small pilot (no fine-tuning) measures the exact
bits/weight of candidate (block size, program budget) settings; the candidate closest to the
target within 25% is kept.  Then the chosen setting is encoded and only the per-block scales
and fp16 biases are fine-tuned, for `--seeds` runs.  Results go to results/matched_mnist.csv.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weightprog import pcodec, pipeline  # noqa: E402
from weightprog.data import load_mnist  # noqa: E402
from weightprog.nn import MLP  # noqa: E402

METHODS = {
    # name: (mode, prog budget candidates, seed bits)
    "programs": (pcodec.MODE_PROGRAM, (8, 12, 16, 18), 0),
    "seeds-search": (pcodec.MODE_SEED, (0,), 12),
    "scales-only": (pcodec.MODE_SEED_NOSEARCH, (0,), 12),
    "mixed": (pcodec.MODE_MIXED, (8, 12, 16, 18), 12),
}
BLOCKS = sorted({int(round(2 ** (k / 2))) for k in range(4, 31)})  # 4 .. 32768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ft-steps", type=int, default=600)
    ap.add_argument("--targets", default="0.03,0.05,0.1,0.3,0.5")
    ap.add_argument("--layouts", default="C")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default="matched_mnist")
    args = ap.parse_args()
    targets = [float(t) for t in args.targets.split(",")]

    Xtr, ytr, Xte, yte, dname = load_mnist()
    model = MLP([784, 256, 128, 10])
    p = dict(np.load(Path.home() / ".cache" / "subbit" / f"mlp_{dname}.npz"))
    ev = lambda q: model.evaluate(q, Xte, yte)["acc"]  # noqa: E731
    print(f"fp32 acc = {ev(p):.4f}", flush=True)
    grids = {"W0": 28}

    rows = []
    out = ROOT / "results" / f"{args.out}.csv"
    for lay in args.layouts.split(","):
        layouts = {k: lay for k in ("W0", "W1", "W2")}
        for mname in args.methods.split(","):
            mode, pbs, sb = METHODS[mname]
            cache = {}

            def bits_of(b, pb, s=0):
                from weightprog.codec import _codebook_cached
                _codebook_cached.cache_clear()
                if sb > 0 and (2 ** sb) * b * 4 > 1.2e9:
                    return None  # seed codebook too large for memory
                if (b, pb) not in cache:
                    codes, _ = pipeline.compress(model, p, block=b, mode=mode, prog_bits=pb,
                                                 seed_bits=sb, grids=grids, layouts=layouts)
                    cache[(b, pb)] = pipeline.bit_report(p, codes)["bits_per_weight"]
                return cache[(b, pb)]

            pilot = {}
            for tgt in targets:
                mid = pbs[len(pbs) // 2] if len(pbs) > 1 else pbs[0]
                # nearest block at the middle program budget, then try every budget there
                for b in BLOCKS:
                    v = bits_of(b, mid)
                    if v is not None:
                        pilot[(tgt, b, mid)] = v
                b0 = min(BLOCKS, key=lambda b: abs(pilot[(tgt, b, mid)] - tgt))
                for pb in pbs:
                    pilot[(tgt, b0, pb)] = bits_of(b0, pb)
            for tgt in targets:
                (_, b, pb), bpw = min(((k, v) for k, v in pilot.items() if k[0] == tgt),
                                      key=lambda kv: abs(kv[1] - tgt))
                if abs(bpw - tgt) / tgt > 0.25:
                    print(f"{lay} {mname} target {tgt}: no setting within 25% (closest {bpw:.4f})",
                          flush=True)
                    continue
                for s in range(args.seeds):
                    t = time.time()
                    codes, q = pipeline.compress(model, p, block=b, mode=mode, prog_bits=pb,
                                                 seed_bits=sb, base_seed=100 * s, grids=grids,
                                                 layouts=layouts)
                    rep = pipeline.bit_report(p, codes)
                    post = ev(q)
                    _, q2 = pipeline.finetune_scales(model, p, codes, Xtr, ytr,
                                                     steps=args.ft_steps, lr=3e-3, seed=s)
                    ft = ev(q2)
                    nblk = sum(c.nblocks for c in codes.values())
                    pfrac = sum(int((c.kind == 0).sum()) for c in codes.values()) / nblk
                    r = dict(layout=lay, target=tgt, method=mname, block=b, prog_bits=pb,
                             seed_bits=sb, run_seed=s,
                             bits_per_weight=round(rep["bits_per_weight"], 5),
                             stored_bits=rep["stored_bits"], generator_bits=rep["generator_bits"],
                             scale_bits=rep["scale_bits_total"], header_bits=rep["header_bits"],
                             bias_bits=rep["bias_bits"], blocks=nblk,
                             program_block_frac=round(pfrac, 3), post=round(post, 4),
                             finetuned=round(ft, 4))
                    rows.append(r)
                    print(r, f"{time.time() - t:.0f}s", flush=True)
                    with open(out, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)


if __name__ == "__main__":
    main()
