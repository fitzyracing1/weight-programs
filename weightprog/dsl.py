"""A tiny DSL of procedural programs that generate weight blocks.

A *program* is an expression tree written in prefix (Polish) order.  Its leaves read
coordinates of a weight inside its matrix:

* ``r``  - row position, mapped to (-1, 1)
* ``c``  - column position, mapped to (-1, 1)
* ``gx`` - column inside a ``grid``-wide tiling of the row index (for MNIST's first layer the
  row index is a pixel, so with ``grid=28`` this is the pixel's x position)
* ``gy`` - which tile the row index falls in (pixel y for MNIST's first layer)
* ``b``  - index of the block the weight belongs to, mapped to (-1, 1)
* ``k1``..``k8`` - small integer constants

and combines them with ``sin``/``cos`` (of pi times the argument), ``neg``, ``sign``,
``gauss`` (exp(-x^2)), ``saw`` (a repeating sawtooth), ``add``, ``mul``, ``mod`` and ``had``
(a Walsh/Hadamard +-1 pattern indexed by its two arguments).

Bit cost
--------
Every symbol gets a prefix-free bit code (canonical prefix code, table below); an integer
constant ``kn`` (n = 1..8) costs 6 bits plus the Elias-gamma code of n.  Because the code
is prefix-free and every operator has a fixed arity, a program's bit string decodes uniquely
and its length is exact::

    bits(program) = sum of symbol costs (+ Elias-gamma payloads of constants)

The table and the operator semantics are part of the shared decoder, so they are *not*
counted per model (see the README's Kolmogorov section).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MAX_CONST = 8

# symbol -> (code length in bits, arity)
SYMBOLS: dict[str, tuple[int, int]] = {
    "r": (3, 0), "c": (3, 0), "sin": (3, 1), "cos": (3, 1), "neg": (3, 1),
    "sign": (4, 1), "gauss": (4, 1), "saw": (4, 1),
    "add": (4, 2), "mul": (4, 2),
    "had": (6, 2),
    "b": (7, 0), "gx": (7, 0), "gy": (7, 0),
    "mod": (7, 2),
}
COMMUTATIVE = {"add", "mul", "had"}
LEAVES = ["r", "c", "b", "gx", "gy"] + [f"k{n}" for n in range(1, MAX_CONST + 1)]


def elias_gamma_bits(n: int) -> int:
    return 2 * int(math.log2(n)) + 1


def symbol_bits(sym: str) -> int:
    if sym.startswith("k") and sym[1:].isdigit():
        return 6 + elias_gamma_bits(int(sym[1:]))
    return SYMBOLS[sym][0]


def kraft_sum() -> float:
    """Sum of 2^-length over every symbol that can appear in a bit string (must be <= 1)."""
    syms = list(SYMBOLS) + [f"k{n}" for n in range(1, MAX_CONST + 1)]
    return sum(2.0 ** -symbol_bits(k) for k in syms)


# ---------------------------------------------------------------- prefix code
_code_items = [(SYMBOLS[k][0], k) for k in SYMBOLS]
for n in range(1, MAX_CONST + 1):
    _code_items.append((symbol_bits(f"k{n}"), f"k{n}"))
_code_items.sort()


def _code_table() -> dict[str, str]:
    """Canonical prefix code over all leaf symbols k1..kMAX and the other symbols."""
    codes, code, prev = {}, 0, _code_items[0][0]
    for length, sym in _code_items:
        code <<= (length - prev)
        codes[sym] = format(code, f"0{length}b")
        code += 1
        prev = length
    return codes


CODES = _code_table()
_DECODE = {v: k for k, v in CODES.items()}


def arity(sym: str) -> int:
    if sym.startswith("k") and sym[1:].isdigit():
        return 0
    return SYMBOLS[sym][1]


# ---------------------------------------------------------------- programs
# A program is a nested tuple (sym, child, ...) with leaves (sym,).
Prog = tuple


def prog_bits(p: Prog) -> int:
    return symbol_bits(p[0]) + sum(prog_bits(ch) for ch in p[1:])


def prog_str(p: Prog) -> str:
    if len(p) == 1:
        return p[0]
    return f"{p[0]}(" + ", ".join(prog_str(ch) for ch in p[1:]) + ")"


def encode_prog(p: Prog) -> str:
    return CODES[p[0]] + "".join(encode_prog(ch) for ch in p[1:])


def decode_prog(bits: str, pos: int = 0) -> tuple[Prog, int]:
    """Decode one program starting at bit ``pos``. Returns (program, new_pos)."""
    for end in range(pos + 1, min(len(bits), pos + 24) + 1):
        sym = _DECODE.get(bits[pos:end])
        if sym is not None:
            children = []
            pos = end
            for _ in range(arity(sym)):
                ch, pos = decode_prog(bits, pos)
                children.append(ch)
            return (sym, *children), pos
    raise ValueError("invalid program bit string")


def canonical(p: Prog) -> Prog:
    if len(p) == 1:
        return p
    ch = [canonical(c) for c in p[1:]]
    if p[0] in COMMUTATIVE and len(ch) == 2:
        ch.sort(key=encode_prog)
    return (p[0], *ch)


def uses(p: Prog, sym: str) -> bool:
    return p[0] == sym or any(uses(ch, sym) for ch in p[1:])


@lru_cache(maxsize=16)
def enumerate_programs(max_bits: int) -> tuple:
    """All canonical programs with bit length <= max_bits (commutative children ordered)."""
    by_cost: dict[int, list] = {}
    out = []
    for c in range(1, max_bits + 1):
        cur = []
        for sym in list(SYMBOLS) + [f"k{n}" for n in range(1, MAX_CONST + 1)]:
            cs, ar = symbol_bits(sym), arity(sym)
            if cs > c:
                continue
            if ar == 0:
                if cs == c:
                    cur.append((sym,))
            elif ar == 1:
                for ch in by_cost.get(c - cs, []):
                    cur.append((sym, ch))
            else:
                rem = c - cs
                for a in range(1, rem):
                    for left in by_cost.get(a, []):
                        for right in by_cost.get(rem - a, []):
                            if sym in COMMUTATIVE and encode_prog(left) > encode_prog(right):
                                continue
                            cur.append((sym, left, right))
        by_cost[c] = cur
        out.extend(cur)
    return tuple(out)


# ---------------------------------------------------------------- coordinates
@dataclass(frozen=True)
class Coords:
    """Per-weight coordinate arrays (padded length = nblocks * block)."""
    r: np.ndarray
    c: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    b: np.ndarray
    valid: np.ndarray  # 1.0 for real weights, 0.0 for padding


def _norm(i, n):
    n = max(int(n), 1)
    return ((2.0 * i + 1.0) / n - 1.0).astype(np.float32)


def flat_order(shape, layout: str = "C") -> np.ndarray:
    """Order in which the matrix is laid out and cut into blocks.

    ``"C"``: row-major, exactly like subbit.  ``"F"``: column-major, so a block can hold
    consecutive entries of one column (for MNIST's first layer, one hidden unit's inputs).
    """
    rows, cols = (shape if len(shape) == 2 else (1, int(np.prod(shape))))
    if layout == "C":
        return np.arange(rows * cols)
    if layout == "F":
        return np.arange(rows * cols).reshape(rows, cols).T.reshape(-1).copy()
    raise ValueError("layout must be 'C' or 'F'")


def make_coords(shape, block: int, grid: int = 1, layout: str = "C",
                grid_axis: int = 0) -> Coords:
    """Coordinates for every position of the (padded) block layout.

    ``gx``/``gy`` split one matrix axis into a ``grid``-wide tiling: with ``grid_axis=0`` the
    row index is split (MNIST first layer: row index = pixel, grid 28 gives pixel x and y),
    with ``grid_axis=1`` the column index is split.
    """
    rows, cols = (shape if len(shape) == 2 else (1, int(np.prod(shape))))
    numel = rows * cols
    nb = -(-numel // block)
    padded = nb * block
    order = flat_order((rows, cols), layout)
    valid = np.zeros(padded, np.float32)
    valid[:numel] = 1.0
    pos = np.zeros(padded, np.int64)
    pos[:numel] = order
    row = pos // cols
    col = pos % cols
    grid = max(int(grid), 1)
    g = row if grid_axis == 0 else col
    gsize = rows if grid_axis == 0 else cols
    gx = g % grid
    gy = g // grid
    ntiles = -(-gsize // grid)
    blk = np.arange(padded) // block
    return Coords(_norm(row, rows), _norm(col, cols), _norm(gx, grid), _norm(gy, ntiles),
                  _norm(blk, nb), valid)


# ---------------------------------------------------------------- evaluation
def _walsh_index(x):
    # map a real value to a 10-bit integer index through a wrapped fractional part
    f = x - np.floor(x)
    return (f * 1024.0).astype(np.int64) & 1023


def _popcount_parity(v):
    v = v.astype(np.int64)
    p = np.zeros_like(v)
    for _ in range(10):
        p ^= v & 1
        v >>= 1
    return p


def evaluate(p: Prog, co: Coords) -> np.ndarray:
    s = p[0]
    if s == "r":
        return co.r
    if s == "c":
        return co.c
    if s == "gx":
        return co.gx
    if s == "gy":
        return co.gy
    if s == "b":
        return co.b
    if s.startswith("k") and s[1:].isdigit():
        return np.full(co.r.shape, float(s[1:]), np.float32)
    if s == "sin":
        return np.sin(np.pi * evaluate(p[1], co)).astype(np.float32)
    if s == "cos":
        return np.cos(np.pi * evaluate(p[1], co)).astype(np.float32)
    if s == "neg":
        return -evaluate(p[1], co)
    if s == "sign":
        return np.sign(evaluate(p[1], co)).astype(np.float32)
    if s == "gauss":
        x = np.clip(evaluate(p[1], co), -20, 20)
        return np.exp(-x * x).astype(np.float32)
    if s == "saw":
        x = evaluate(p[1], co)
        return (2.0 * (x - np.floor(x)) - 1.0).astype(np.float32)
    x = evaluate(p[1], co)
    y = evaluate(p[2], co)
    if s == "add":
        return x + y
    if s == "mul":
        return x * y
    if s == "mod":
        yy = np.where(np.abs(y) < 1e-6, 1.0, y)
        return (x - yy * np.floor(x / yy)).astype(np.float32)
    if s == "had":
        par = _popcount_parity(_walsh_index(x) & _walsh_index(y))
        return (1.0 - 2.0 * par).astype(np.float32)
    raise ValueError(f"unknown symbol {s}")
