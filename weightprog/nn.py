"""Tiny numpy models (manual backprop) and the compress + scale-finetune pipeline."""
from __future__ import annotations

import numpy as np

from .codec import SeedCode, encode, decode, alpha_grad, requantize

OTHER_PARAM_BITS = 16  # biases etc. are kept, stored as fp16


def _softmax_ce(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = y.shape[0]
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d = p
    d[np.arange(n), y] -= 1.0
    return float(loss), d / n


class MLP:
    """ReLU MLP classifier. Weight matrices are named W0, W1, ...; biases b0, b1, ..."""

    def __init__(self, sizes):
        self.sizes = list(sizes)
        self.weight_names = [f"W{i}" for i in range(len(sizes) - 1)]

    def init(self, seed=0):
        rng = np.random.default_rng(seed)
        p = {}
        for i, (a, b) in enumerate(zip(self.sizes[:-1], self.sizes[1:])):
            p[f"W{i}"] = (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
            p[f"b{i}"] = np.zeros(b, np.float32)
        return p

    def logits(self, p, X):
        h = X
        L = len(self.sizes) - 1
        for i in range(L):
            h = h @ p[f"W{i}"] + p[f"b{i}"]
            if i < L - 1:
                h = np.maximum(h, 0)
        return h

    def loss_grads(self, p, X, y):
        L = len(self.sizes) - 1
        acts = [X]
        h = X
        for i in range(L):
            h = h @ p[f"W{i}"] + p[f"b{i}"]
            if i < L - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        loss, d = _softmax_ce(acts[-1], y)
        g = {}
        for i in reversed(range(L)):
            g[f"W{i}"] = acts[i].T @ d
            g[f"b{i}"] = d.sum(axis=0)
            if i > 0:
                d = (d @ p[f"W{i}"].T) * (acts[i] > 0)
        return loss, g

    def evaluate(self, p, X, y, batch=4096):
        correct, loss = 0, 0.0
        for s in range(0, len(X), batch):
            lg = self.logits(p, X[s:s + batch])
            l, _ = _softmax_ce(lg.astype(np.float64), y[s:s + batch])
            loss += l * len(lg)
            correct += int((lg.argmax(1) == y[s:s + batch]).sum())
        return {"acc": correct / len(X), "loss": loss / len(X)}


class CharMLP:
    """Bengio-style character language model: embed ctx chars -> ReLU MLP -> next char."""

    def __init__(self, vocab, ctx=8, emb=24, hidden=512):
        self.vocab, self.ctx, self.emb, self.hidden = vocab, ctx, emb, hidden
        self.weight_names = ["E", "W0", "W1"]

    def init(self, seed=0):
        rng = np.random.default_rng(seed)
        d = self.ctx * self.emb
        return {
            "E": (rng.standard_normal((self.vocab, self.emb)) * 0.5).astype(np.float32),
            "W0": (rng.standard_normal((d, self.hidden)) * np.sqrt(2.0 / d)).astype(np.float32),
            "b0": np.zeros(self.hidden, np.float32),
            "W1": (rng.standard_normal((self.hidden, self.vocab)) * np.sqrt(1.0 / self.hidden)).astype(np.float32),
            "b1": np.zeros(self.vocab, np.float32),
        }

    def _fwd(self, p, X):
        e = p["E"][X].reshape(len(X), -1)
        h = np.maximum(e @ p["W0"] + p["b0"], 0)
        return e, h, h @ p["W1"] + p["b1"]

    def logits(self, p, X):
        return self._fwd(p, X)[2]

    def loss_grads(self, p, X, y):
        e, h, lg = self._fwd(p, X)
        loss, d = _softmax_ce(lg, y)
        g = {"W1": h.T @ d, "b1": d.sum(0)}
        dh = (d @ p["W1"].T) * (h > 0)
        g["W0"] = e.T @ dh
        g["b0"] = dh.sum(0)
        de = (dh @ p["W0"].T).reshape(len(X), self.ctx, self.emb)
        gE = np.zeros_like(p["E"])
        np.add.at(gE, X, de)
        g["E"] = gE
        return loss, g

    def evaluate(self, p, X, y, batch=8192):
        loss, correct = 0.0, 0
        for s in range(0, len(X), batch):
            lg = self.logits(p, X[s:s + batch])
            l, _ = _softmax_ce(lg.astype(np.float64), y[s:s + batch])
            loss += l * len(lg)
            correct += int((lg.argmax(1) == y[s:s + batch]).sum())
        loss /= len(X)
        return {"loss": loss, "ppl": float(np.exp(loss)), "acc": correct / len(X)}


class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            if k not in self.m:
                self.m[k] = np.zeros_like(g)
                self.v[k] = np.zeros_like(g)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] = (params[k] - self.lr * mh / (np.sqrt(vh) + self.eps)).astype(params[k].dtype)


def train(model, p, X, y, steps=2000, batch=256, lr=1e-3, seed=0, log_every=0):
    rng = np.random.default_rng(seed)
    opt = Adam(lr)
    for t in range(steps):
        i = rng.integers(0, len(X), batch)
        loss, g = model.loss_grads(p, X[i], y[i])
        opt.step(p, g)
        if log_every and t % log_every == 0:
            print(f"step {t} loss {loss:.4f}", flush=True)
    return p


def compress(model, p, block=64, seed_bits=12, scale_bits=4, stages=1, base_seed=0,
             search=True):
    """Encode every weight matrix in ``model.weight_names``. Returns (codes, params)."""
    codes = {}
    q = dict(p)
    for j, name in enumerate(model.weight_names):
        codes[name] = encode(p[name], block, seed_bits, scale_bits, stages, base_seed + j, search)
        q[name] = decode(codes[name])
    for k in q:
        if k not in codes:
            q[k] = q[k].astype(np.float16).astype(np.float32)
    return codes, q


def bit_report(model, p, codes):
    """Exact storage accounting over *all* parameters (weights and biases)."""
    total_params = sum(int(v.size) for v in p.values())
    coded_bits = sum(c.stored_bits() for c in codes.values())
    coded_params = sum(c.numel for c in codes.values())
    other_params = total_params - coded_params
    other_bits = other_params * OTHER_PARAM_BITS
    return {
        "params": total_params,
        "stored_bits": coded_bits + other_bits,
        "bits_per_weight": (coded_bits + other_bits) / total_params,
        "bits_per_weight_matrices_only": coded_bits / coded_params,
    }


def finetune_scales(model, p_fp, codes, X, y, steps=300, batch=256, lr=1e-3, seed=0):
    """Keep every seed fixed; tune only the per-block scales and biases on data.

    Uses a straight-through estimator: the forward pass uses quantised scales,
    the update goes to a continuous copy. Storage cost is unchanged.
    """
    rng = np.random.default_rng(seed)
    alphas = {n: c.alphas().copy() for n, c in codes.items()}
    other = {k: v.copy() for k, v in p_fp.items() if k not in codes}
    opt = Adam(lr)
    cur = dict(codes)
    for t in range(steps):
        cur = {n: requantize(codes[n], alphas[n]) for n in codes}
        q = dict(other)
        for n, c in cur.items():
            q[n] = decode(c)
        i = rng.integers(0, len(X), batch)
        _, g = model.loss_grads(q, X[i], y[i])
        upd = {f"alpha:{n}": alpha_grad(cur[n], g[n]) for n in codes}
        upd.update({k: g[k] for k in other})
        state = {f"alpha:{n}": alphas[n] for n in codes}
        state.update(other)
        opt.step(state, upd)
        for n in codes:
            alphas[n] = state[f"alpha:{n}"]
        for k in other:
            other[k] = state[k]
    cur = {n: requantize(codes[n], alphas[n]) for n in codes}
    q = {k: v.astype(np.float16).astype(np.float32) for k, v in other.items()}
    for n, c in cur.items():
        q[n] = decode(c)
    return cur, q
