"""Model-level compression and scale/bias fine-tuning for the program codec.

Same protocol as subbit: after the per-block generators (programs and/or seeds) are chosen
they are frozen, and only the per-block scales and the fp16 biases are tuned on training data
(straight-through through the 4-bit scale grid).
"""
from __future__ import annotations

import numpy as np

from . import pcodec
from .nn import OTHER_PARAM_BITS, Adam


def compress(model, p, block=64, mode=pcodec.MODE_PROGRAM, prog_bits=16, seed_bits=12,
             base_seed=0, scale_bits=4, grids=None, layouts=None, grid_axis=0):
    """Encode every weight matrix. ``grids``/``layouts`` may be dicts keyed by tensor name."""
    codes, q = {}, dict(p)
    grids = grids or {}
    layouts = layouts or {}
    for j, name in enumerate(model.weight_names):
        codes[name] = pcodec.encode(
            p[name], block=block, mode=mode, prog_bits=prog_bits, seed_bits=seed_bits,
            base_seed=base_seed + j, grid=grids.get(name, 1), scale_bits=scale_bits,
            layout=layouts.get(name, "C"), grid_axis=grid_axis)
        q[name] = pcodec.decode(codes[name])
    for k in q:
        if k not in codes:
            q[k] = q[k].astype(np.float16).astype(np.float32)
    return codes, q


def bit_report(p, codes):
    """Exact storage accounting over all parameters (weights and fp16 biases)."""
    total = sum(int(v.size) for v in p.values())
    coded_bits = sum(c.stored_bits() for c in codes.values())
    coded = sum(c.numel for c in codes.values())
    other = total - coded
    gen = sum(c.generator_bits() + c.selector_bits() for c in codes.values())
    scales = sum(c.scale_storage_bits() for c in codes.values())
    headers = sum(c.header_bits() for c in codes.values())
    return {
        "params": total,
        "stored_bits": coded_bits + other * OTHER_PARAM_BITS,
        "bits_per_weight": (coded_bits + other * OTHER_PARAM_BITS) / total,
        "generator_bits": gen,
        "scale_bits_total": scales,
        "header_bits": headers,
        "bias_bits": other * OTHER_PARAM_BITS,
    }


def _alpha_grad_cached(code, gens, grad_w):
    g = pcodec._pad_blocks(grad_w, code.block, code.layout)
    return (g * gens).sum(axis=1)[None, :]


def finetune_scales(model, p_fp, codes, X, y, steps=600, batch=256, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    alphas = {n: c.alphas().copy() for n, c in codes.items()}
    other = {k: v.copy() for k, v in p_fp.items() if k not in codes}
    opt = Adam(lr)
    gens = {n: c.candidates() for n, c in codes.items()}   # frozen generator vectors

    def rebuild(n, a_store):
        c = codes[n]
        flat = (a_store[0][:, None] * gens[n]).reshape(-1)[: c.numel]
        if c.layout == "F":
            from . import dsl
            inv = np.empty_like(flat)
            inv[dsl.flat_order(c.shape, "F")] = flat
            flat = inv
        return flat.reshape(c.shape)

    for t in range(steps):
        cur = {n: pcodec.requantize(codes[n], alphas[n]) for n in codes}
        q = dict(other)
        for n in codes:
            q[n] = rebuild(n, cur[n].alphas())
        i = rng.integers(0, len(X), batch)
        _, g = model.loss_grads(q, X[i], y[i])
        upd = {f"alpha:{n}": _alpha_grad_cached(cur[n], gens[n], g[n]) for n in codes}
        upd.update({k: g[k] for k in other})
        state = {f"alpha:{n}": alphas[n] for n in codes}
        state.update(other)
        opt.step(state, upd)
        for n in codes:
            alphas[n] = state[f"alpha:{n}"]
        for k in other:
            other[k] = state[k]
    cur = {n: pcodec.requantize(codes[n], alphas[n]) for n in codes}
    q = {k: v.astype(np.float16).astype(np.float32) for k, v in other.items()}
    for n in codes:
        q[n] = pcodec.decode(cur[n])
    return cur, q
