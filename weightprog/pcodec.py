"""Program codec: every block of a weight tensor is stored as (a tiny program OR a random
seed) plus a 4-bit scale.

Candidates
----------
* **program**: a DSL tree (``weightprog.dsl``).  Evaluated at every weight's coordinates it
  gives a full-tensor pattern; block *j* uses that pattern restricted to block *j*.  Because
  the program can read the block index, the same tree can look different in different blocks.
  Its cost is its own prefix-coded length in bits (variable).
* **seed**: subbit's PRNG candidate, a fixed-length random vector of ``block`` weights, cost
  ``seed_bits``.

Per block we keep the candidate with the largest |cosine| to the trained block, and the
least-squares scale, quantised to ``scale_bits``.  Ties go to the cheaper candidate.

Mixed mode stores one selector bit per block (program vs seed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import dsl
from .codec import codebook, dequantize_alpha, quantize_alpha

# header per tensor: shape (32/dim), block (32), mode (2), program budget (8), seed bits (8),
# base seed (64, only if seeds are used), grid width (8, only for programs),
# scale range amax (32)
MODE_PROGRAM, MODE_SEED, MODE_MIXED, MODE_SEED_NOSEARCH = 0, 1, 2, 3


def _pad_blocks(w, block, layout: str = "C"):
    flat = np.asarray(w, dtype=np.float32).reshape(-1)
    if layout == "F":
        flat = flat[dsl.flat_order(tuple(np.shape(w)), "F")]
    nb = -(-flat.size // block)
    pad = np.zeros(nb * block, np.float32)
    pad[: flat.size] = flat
    return pad.reshape(nb, block)


@dataclass
class ProgCode:
    shape: tuple
    block: int
    mode: int
    prog_bits: int
    seed_bits: int
    base_seed: int
    grid: int
    scale_bits: int
    kind: np.ndarray            # (nb,) 0 program, 1 seed
    choice: list                # (nb,) program tree or seed index
    cost: np.ndarray            # (nb,) stored bits for the generator choice of each block
    q: np.ndarray               # (nb,) quantised scale levels
    amax: np.float32
    layout: str = "C"
    grid_axis: int = 0

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nblocks(self) -> int:
        return int(self.kind.shape[0])

    def header_bits(self) -> int:
        h = 32 * len(self.shape) + 32 + 2 + 8 + 8
        if self.mode in (MODE_SEED, MODE_MIXED, MODE_SEED_NOSEARCH):
            h += 64
        if self.mode in (MODE_PROGRAM, MODE_MIXED):
            h += 8   # grid width
            h += 2   # layout (C/F) + grid axis
        h += 32  # amax
        return h

    def selector_bits(self) -> int:
        return self.nblocks if self.mode == MODE_MIXED else 0

    def generator_bits(self) -> int:
        if self.mode == MODE_SEED_NOSEARCH:
            return 0
        return int(self.cost.sum())

    def scale_storage_bits(self) -> int:
        return self.nblocks * self.scale_bits

    def stored_bits(self) -> int:
        return (self.header_bits() + self.selector_bits() + self.generator_bits()
                + self.scale_storage_bits())

    def alphas(self) -> np.ndarray:
        return dequantize_alpha(self.q, self.amax, self.scale_bits)[None, :]

    # generator vectors -----------------------------------------------------
    def candidates(self, stage: int = 0) -> np.ndarray:
        out = np.zeros((self.nblocks, self.block), np.float32)
        prog_cache: dict = {}
        seed_cb = None
        if np.any(self.kind == 1):
            seed_cb, _ = codebook(self.base_seed, 0, self.block, self.seed_bits)
        co = None
        for j in range(self.nblocks):
            if self.kind[j] == 1:
                out[j] = seed_cb[self.choice[j]]
            else:
                p = self.choice[j]
                if p not in prog_cache:
                    if co is None:
                        co = dsl.make_coords(self.shape, self.block, self.grid, self.layout,
                                             self.grid_axis)
                    prog_cache[p] = (dsl.evaluate(p, co) * co.valid).reshape(self.nblocks,
                                                                              self.block)
                out[j] = prog_cache[p][j]
        prog_rows = self.kind == 0
        if prog_rows.any():
            if DECORR:
                out[prog_rows] = out[prog_rows] * block_signs(self.nblocks, self.block)[prog_rows]
            out[prog_rows] = _unit_rows(out[prog_rows])
        return out


def _unit_rows(B: np.ndarray) -> np.ndarray:
    """Normalise every block pattern to unit L2 norm.

    Program outputs can be tiny (e.g. sin(pi * sign(x)) is +-8.7e-8), which would make the
    least-squares scale huge and blow up the shared 4-bit scale range.  Seeds keep subbit's
    raw Gaussian scale so the seed baselines match subbit exactly.
    """
    B = B.astype(np.float64)
    n = np.sqrt((B ** 2).sum(1, keepdims=True))
    return (B / np.where(n > 1e-20, n, 1.0)).astype(np.float32)


# DECORR: per-block Rademacher sign pattern from a fixed hash of the block index (0 stored bits).
# Breaks the symmetry where many blocks / hidden units get the same smooth program pattern.
DECORR = True
_SIGN_CACHE: dict = {}


def block_signs(nblocks: int, block: int) -> np.ndarray:
    key = (nblocks, block)
    if key not in _SIGN_CACHE:
        j = np.arange(nblocks, dtype=np.uint64)[:, None]
        k = np.arange(block, dtype=np.uint64)[None, :]
        x = (j + 1) * np.uint64(0x9E3779B97F4A7C15) ^ (k + 1) * np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
        s = np.where((x & np.uint64(1)) == 1, 1.0, -1.0).astype(np.float32)
        _SIGN_CACHE[key] = s
    return _SIGN_CACHE[key]


def encode(w: np.ndarray, block: int = 64, mode: int = MODE_PROGRAM, prog_bits: int = 16,
           seed_bits: int = 12, base_seed: int = 0, grid: int = 1, scale_bits: int = 4,
           batch: int = 64, programs: tuple | None = None, layout: str = "C",
           grid_axis: int = 0) -> ProgCode:
    W = _pad_blocks(w, block, layout)
    nb = W.shape[0]
    wnorm2 = (W * W).sum(1)
    best_score = np.full(nb, -1.0)
    best_alpha = np.zeros(nb, np.float32)
    best_cost = np.full(nb, 1 << 30, np.int64)
    best_kind = np.zeros(nb, np.int8)
    best_choice: list = [None] * nb

    def consider(vecs, kind, choices, costs):
        # vecs: (C, nb, block)
        dots = np.einsum("cjb,jb->cj", vecs, W)
        norms = np.einsum("cjb,cjb->cj", vecs, vecs)
        ok = norms > 1e-12
        score = np.where(ok, dots * dots / np.where(ok, norms, 1.0), -1.0)
        alpha = np.where(ok, dots / np.where(ok, norms, 1.0), 0.0)
        for c in range(vecs.shape[0]):
            s = score[c]
            cst = costs[c]
            better = (s > best_score * (1 + 1e-9)) | (
                (np.abs(s - best_score) <= 1e-9 * np.maximum(1, np.abs(best_score)))
                & (cst < best_cost) & (s > 0))
            if not better.any():
                continue
            best_score[better] = s[better]
            best_alpha[better] = alpha[c][better]
            best_cost[better] = cst
            best_kind[better] = kind
            for j in np.nonzero(better)[0]:
                best_choice[j] = choices[c]

    if mode in (MODE_PROGRAM, MODE_MIXED) and prog_bits > 0:
        co = dsl.make_coords(tuple(np.shape(w)), block, grid, layout, grid_axis)
        progs = programs if programs is not None else dsl.enumerate_programs(prog_bits)
        # cheapest first so ties prefer short programs
        progs = sorted(progs, key=dsl.prog_bits)
        buf, ch, cs = [], [], []
        for p in progs:
            v = (dsl.evaluate(p, co) * co.valid).reshape(nb, block)
            if DECORR:
                v = v * block_signs(nb, block)
            buf.append(_unit_rows(v))
            ch.append(p)
            cs.append(dsl.prog_bits(p))
            if len(buf) >= batch:
                consider(np.stack(buf), 0, ch, cs)
                buf, ch, cs = [], [], []
        if buf:
            consider(np.stack(buf), 0, ch, cs)

    if mode in (MODE_SEED, MODE_MIXED, MODE_SEED_NOSEARCH) and seed_bits > 0:
        cb, norms = codebook(base_seed, 0, block, seed_bits)
        cb = np.asarray(cb, dtype=np.float32)
        if mode == MODE_SEED_NOSEARCH:
            idx = np.arange(nb) % cb.shape[0]
            dots = (W * cb[idx]).sum(1)
            nn = (cb[idx] ** 2).sum(1)
            best_score[:] = np.where(nn > 1e-12, dots * dots / np.maximum(nn, 1e-12), -1)
            best_alpha[:] = dots / np.maximum(nn, 1e-12)
            best_kind[:] = 1
            best_cost[:] = 0
            best_choice = [int(i) for i in idx]
        else:
            proj = W @ cb.T                                        # (nb, K)
            cn = (cb * cb).sum(1)
            ok = cn > 1e-12
            score = np.where(ok, proj * proj / np.where(ok, cn, 1.0), -1.0)
            alpha = proj / np.where(ok, cn, 1.0)
            k = np.argmax(score, axis=1)
            s = score[np.arange(nb), k]
            better = (s > best_score * (1 + 1e-9))
            for j in np.nonzero(better)[0]:
                best_score[j] = s[j]
                best_alpha[j] = alpha[j, k[j]]
                best_cost[j] = seed_bits
                best_kind[j] = 1
                best_choice[j] = int(k[j])

    q, amax = quantize_alpha(best_alpha, scale_bits)
    return ProgCode(tuple(np.shape(w)), block, mode, prog_bits, seed_bits, int(base_seed),
                    int(grid), scale_bits, best_kind, best_choice, best_cost.astype(np.int64),
                    q, amax, layout, grid_axis)


def decode(code: ProgCode, alphas: np.ndarray | None = None) -> np.ndarray:
    if alphas is None:
        alphas = code.alphas()
    flat = (alphas[0][:, None] * code.candidates()).reshape(-1)[: code.numel]
    if code.layout == "F":
        inv = np.empty_like(flat)
        inv[dsl.flat_order(code.shape, "F")] = flat
        flat = inv
    return flat.reshape(code.shape)


def alpha_grad(code: ProgCode, grad_w: np.ndarray) -> np.ndarray:
    g = _pad_blocks(grad_w, code.block, code.layout)
    return (g * code.candidates()).sum(axis=1)[None, :]


def requantize(code: ProgCode, alphas: np.ndarray) -> ProgCode:
    q, amax = quantize_alpha(np.asarray(alphas).reshape(-1), code.scale_bits)
    return ProgCode(code.shape, code.block, code.mode, code.prog_bits, code.seed_bits,
                    code.base_seed, code.grid, code.scale_bits, code.kind, list(code.choice),
                    code.cost, q, amax, code.layout, code.grid_axis)


def bitstream(code: ProgCode) -> str:
    """The per-block generator choices as one bit string (selector + program bits / seed)."""
    out = []
    for j in range(code.nblocks):
        if code.mode == MODE_MIXED:
            out.append(str(int(code.kind[j])))
        if code.mode == MODE_SEED_NOSEARCH:
            continue
        if code.kind[j] == 1:
            out.append(format(int(code.choice[j]), f"0{code.seed_bits}b"))
        else:
            out.append(dsl.encode_prog(code.choice[j]))
    return "".join(out)
