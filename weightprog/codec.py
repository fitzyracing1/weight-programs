"""Seed codec: store a weight tensor as PRNG seeds plus a few scale bits.

How it works
------------
The tensor is flattened and cut into blocks of ``block`` weights.  For every
block we look at ``K = 2**seed_bits`` candidate vectors.  Candidate ``c`` is
row ``c`` of a matrix drawn from a fixed PRNG stream (numpy PCG64 seeded with
``[base_seed, stage, block]``), so a candidate is fully described by its
``seed_bits``-bit index -- that index *is* the seed.  We keep the candidate that
best matches the block (largest |cosine|), store its index, and store a
quantised scale ``alpha`` (``scale_bits`` bits) so the block is approximated by
``alpha * candidate``.  Optionally this is repeated on the residual for
``stages`` rounds.

Nothing else about the weights is stored.  Decoding regenerates the candidates
from the seeds, so::

    bits per weight = stored bits / number of weights
                    = (stages * nblocks * (seed_bits + scale_bits) + header) / numel
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MAX_SEED_BITS = 20
# Header bits per tensor: 64-bit base seed, one fp32 scale range per stage,
# 32 bits per shape dim, and 32 bits for (block, seed_bits, scale_bits, stages).
_BASE_SEED_BITS = 64


@lru_cache(maxsize=8)
def _codebook_cached(base_seed: int, stage: int, block: int, seed_bits: int):
    rng = np.random.Generator(np.random.PCG64([base_seed, stage, block]))
    cb = rng.standard_normal((2 ** seed_bits, block), dtype=np.float32)
    cb.setflags(write=False)
    norms = np.sqrt((cb * cb).sum(axis=1))
    norms.setflags(write=False)
    return cb, norms


def codebook(base_seed: int, stage: int, block: int, seed_bits: int):
    """Regenerate the candidate matrix (K, block) and its row norms."""
    if not 0 <= seed_bits <= MAX_SEED_BITS:
        raise ValueError(f"seed_bits must be in [0, {MAX_SEED_BITS}]")
    return _codebook_cached(int(base_seed), int(stage), int(block), int(seed_bits))


def quantize_alpha(alpha: np.ndarray, scale_bits: int):
    """Quantise signed block scales. Returns (levels int array, amax float32).

    scale_bits == 1: sign only, every block shares one magnitude (mean |alpha|).
    scale_bits >= 2: symmetric uniform grid of 2**scale_bits levels on [-amax, amax].
    """
    alpha = np.asarray(alpha, dtype=np.float32)
    if scale_bits < 1:
        raise ValueError("scale_bits must be >= 1 (the sign needs a bit)")
    if scale_bits == 1:
        amax = np.float32(np.abs(alpha).mean()) if alpha.size else np.float32(0)
        q = (alpha >= 0).astype(np.int32)
        return q, amax
    amax = np.float32(np.abs(alpha).max()) if alpha.size else np.float32(0)
    L = 2 ** scale_bits
    if amax == 0:
        return np.zeros(alpha.shape, np.int32), amax
    k = np.rint((alpha / amax + 1.0) * (L - 1) / 2.0)
    q = np.clip(k, 0, L - 1).astype(np.int32)
    return q, amax


def dequantize_alpha(q: np.ndarray, amax, scale_bits: int) -> np.ndarray:
    q = np.asarray(q)
    if scale_bits == 1:
        return np.where(q > 0, amax, -amax).astype(np.float32)
    L = 2 ** scale_bits
    return (amax * (2.0 * q - (L - 1)) / (L - 1)).astype(np.float32)


@dataclass
class SeedCode:
    shape: tuple
    block: int
    seed_bits: int
    scale_bits: int
    stages: int
    base_seed: int
    idx: np.ndarray   # (stages, nblocks) chosen seed per block
    q: np.ndarray     # (stages, nblocks) quantised scale level per block
    amax: np.ndarray  # (stages,) fp32 scale range
    searched: bool = True  # False = ablation: seeds not searched, so not stored

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nblocks(self) -> int:
        return int(self.idx.shape[1])

    def header_bits(self) -> int:
        return _BASE_SEED_BITS + 32 * self.stages + 32 * len(self.shape) + 32

    def payload_bits(self) -> int:
        seed = self.seed_bits if self.searched else 0
        return self.stages * self.nblocks * (seed + self.scale_bits)

    def stored_bits(self) -> int:
        return self.payload_bits() + self.header_bits()

    def bits_per_weight(self) -> float:
        return self.stored_bits() / self.numel

    def alphas(self) -> np.ndarray:
        return np.stack([dequantize_alpha(self.q[m], self.amax[m], self.scale_bits)
                         for m in range(self.stages)])

    def candidates(self, stage: int) -> np.ndarray:
        cb, _ = codebook(self.base_seed, stage, self.block, self.seed_bits)
        return cb[self.idx[stage]]


def _blocks(w: np.ndarray, block: int) -> np.ndarray:
    flat = np.asarray(w, dtype=np.float32).reshape(-1)
    nb = -(-flat.size // block)
    pad = np.zeros(nb * block, np.float32)
    pad[: flat.size] = flat
    return pad.reshape(nb, block)


def encode(w: np.ndarray, block: int = 64, seed_bits: int = 12, scale_bits: int = 4,
           stages: int = 1, base_seed: int = 0, search: bool = True,
           chunk: int | None = None) -> SeedCode:
    """Encode ``w`` as per-block seeds + quantised scales (greedy residual search).

    ``search=False`` is an ablation: block i simply uses candidate ``i mod K``
    (derivable, so it costs 0 seed bits) and only the scales are fitted.
    """
    if block < 1:
        raise ValueError("block must be >= 1")
    if stages < 1:
        raise ValueError("stages must be >= 1")
    resid = _blocks(w, block)
    nb = resid.shape[0]
    idx = np.zeros((stages, nb), np.int64)
    qs = np.zeros((stages, nb), np.int32)
    amaxs = np.zeros(stages, np.float32)
    for m in range(stages):
        cb, norms = codebook(base_seed, m, block, seed_bits)
        alpha = np.zeros(nb, np.float32)
        step = chunk or max(16, 2 ** 24 // cb.shape[0])
        if not search:
            best = np.arange(nb) % cb.shape[0]
            idx[m] = best
            alpha = ((resid * cb[best]).sum(1) / norms[best] ** 2).astype(np.float32)
        for s in (range(0, nb, step) if search else ()):
            proj = resid[s:s + step] @ cb.T                      # (step, K)
            best = np.argmax(np.abs(proj) / norms, axis=1)
            idx[m, s:s + step] = best
            alpha[s:s + step] = proj[np.arange(best.size), best] / norms[best] ** 2
        q, amax = quantize_alpha(alpha, scale_bits)
        qs[m], amaxs[m] = q, amax
        resid -= dequantize_alpha(q, amax, scale_bits)[:, None] * cb[idx[m]]
    return SeedCode(tuple(np.shape(w)), block, seed_bits, scale_bits, stages,
                    int(base_seed), idx, qs, amaxs, search)


def decode(code: SeedCode, alphas: np.ndarray | None = None) -> np.ndarray:
    """Regenerate the tensor from its seeds. ``alphas`` overrides the stored scales."""
    if alphas is None:
        alphas = code.alphas()
    out = np.zeros((code.nblocks, code.block), np.float32)
    for m in range(code.stages):
        out += alphas[m][:, None] * code.candidates(m)
    return out.reshape(-1)[: code.numel].reshape(code.shape)


def alpha_grad(code: SeedCode, grad_w: np.ndarray) -> np.ndarray:
    """dLoss/dalpha for each (stage, block), given dLoss/dW."""
    g = _blocks(grad_w, code.block)
    return np.stack([(g * code.candidates(m)).sum(axis=1) for m in range(code.stages)])


def requantize(code: SeedCode, alphas: np.ndarray) -> SeedCode:
    """Return a copy of ``code`` with new (continuous) scales quantised in."""
    qs = np.zeros_like(code.q)
    amaxs = np.zeros_like(code.amax)
    for m in range(code.stages):
        qs[m], amaxs[m] = quantize_alpha(alphas[m], code.scale_bits)
    return SeedCode(code.shape, code.block, code.seed_bits, code.scale_bits, code.stages,
                    code.base_seed, code.idx.copy(), qs, amaxs, code.searched)


def relative_error(w: np.ndarray, w_hat: np.ndarray) -> float:
    w = np.asarray(w, np.float64)
    return float(np.linalg.norm(w - w_hat) / (np.linalg.norm(w) + 1e-12))
