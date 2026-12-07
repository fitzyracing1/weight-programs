import numpy as np
import pytest

from weightprog import dsl, pcodec, pipeline
from weightprog.nn import MLP


def test_prefix_code_is_prefix_free_and_kraft_ok():
    codes = list(dsl.CODES.values())
    for a in codes:
        for b in codes:
            if a != b:
                assert not b.startswith(a)
    assert dsl.kraft_sum() <= 1.0 + 1e-12


def test_program_bits_are_exact_and_roundtrip():
    for p in dsl.enumerate_programs(13):
        bits = dsl.encode_prog(p)
        assert len(bits) == dsl.prog_bits(p)
        q, pos = dsl.decode_prog(bits + "01")
        assert q == p and pos == len(bits)


def test_enumeration_counts_grow_and_are_canonical():
    a = dsl.enumerate_programs(10)
    b = dsl.enumerate_programs(12)
    assert 0 < len(a) < len(b)
    assert all(dsl.prog_bits(p) <= 10 for p in a)
    for p in b:
        assert dsl.canonical(p) == p


def test_block_signs_deterministic_balanced():
    s1 = pcodec.block_signs(20, 64)
    s2 = pcodec.block_signs(20, 64)
    assert np.array_equal(s1, s2)
    assert set(np.unique(s1)) <= {-1.0, 1.0}
    assert abs(s1.mean()) < 0.2
    # different blocks get different patterns
    assert not np.array_equal(s1[0], s1[1])


@pytest.mark.parametrize("layout", ["C", "F"])
@pytest.mark.parametrize("mode", [pcodec.MODE_PROGRAM, pcodec.MODE_SEED, pcodec.MODE_MIXED,
                                  pcodec.MODE_SEED_NOSEARCH])
def test_decode_matches_scale_times_generator(layout, mode):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((40, 28)).astype(np.float32)
    c = pcodec.encode(w, block=14, mode=mode, prog_bits=10, seed_bits=5, layout=layout, grid=7)
    B = pcodec._pad_blocks(pcodec.decode(c), 14, layout)
    assert np.allclose(B, c.alphas()[0][:, None] * c.candidates(), atol=1e-5)
    assert len(pcodec.bitstream(c)) == c.generator_bits() + c.selector_bits()


def test_program_blocks_are_unit_norm_so_scales_stay_bounded():
    # sin(pi * sign(.)) is ~1e-7; without per-block normalisation it blew up the scale range
    rng = np.random.default_rng(1)
    w = rng.standard_normal((64, 32)).astype(np.float32)
    c = pcodec.encode(w, block=32, mode=pcodec.MODE_PROGRAM, prog_bits=12)
    g = c.candidates()
    prog = c.kind == 0
    assert np.allclose((g[prog] ** 2).sum(1), 1.0, atol=1e-4)
    assert c.amax < 10.0


def test_seed_modes_match_subbit():
    from weightprog.codec import decode as sd
    from weightprog.codec import encode as se
    rng = np.random.default_rng(2)
    w = rng.standard_normal((64, 32)).astype(np.float32)
    for mode, search in ((pcodec.MODE_SEED, True), (pcodec.MODE_SEED_NOSEARCH, False)):
        c = pcodec.encode(w, block=32, mode=mode, seed_bits=8)
        s = se(w, block=32, seed_bits=8, search=search)
        assert np.allclose(pcodec.decode(c), sd(s), atol=1e-6)


def test_bit_accounting_counts_everything():
    rng = np.random.default_rng(3)
    m = MLP([16, 32, 4])
    p = m.init(0)
    codes, q = pipeline.compress(m, p, block=16, mode=pcodec.MODE_MIXED, prog_bits=8, seed_bits=4)
    rep = pipeline.bit_report(p, codes)
    manual = sum(c.header_bits() + c.selector_bits() + c.generator_bits() + c.scale_storage_bits()
                 for c in codes.values()) + 16 * (p["b0"].size + p["b1"].size)
    assert rep["stored_bits"] == manual
    assert rep["bits_per_weight"] == pytest.approx(manual / sum(v.size for v in p.values()))


def test_scale_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    w = rng.standard_normal((30, 20)).astype(np.float32)
    c = pcodec.encode(w, block=15, mode=pcodec.MODE_PROGRAM, prog_bits=10, layout="F")
    R = rng.standard_normal(w.shape).astype(np.float32)
    ga = pcodec.alpha_grad(c, R)[0]
    a0 = c.alphas()
    eps = 1e-3
    for j in range(c.nblocks):
        ap, am = a0.copy(), a0.copy()
        ap[0, j] += eps
        am[0, j] -= eps
        fd = ((pcodec.decode(c, ap) * R).sum() - (pcodec.decode(c, am) * R).sum()) / (2 * eps)
        assert abs(ga[j] - fd) < 2e-2 * max(1.0, abs(fd))
