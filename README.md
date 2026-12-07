# weight-programs

**Can a tiny program beat a random seed as the code for a block of neural-network weights?**

[fitzyracing1/subbit](https://github.com/fitzyracing1/subbit) stores each block of weights as a
random-number **seed** plus a 4-bit scale. This repo swaps the seed for a **tiny program**, a
demoscene-style formula such as `sin(mul(c, r))` or `had(c, gauss(r))` that draws the block's
weights from their coordinates. It then compares programs, seeds, and a mixed codebook at the
same exact bits per weight on the same MNIST MLP.

**Short answer: no.** On this model, programs lose to random seeds at every rate we tested, and
both lose to subbit's scales-only baseline (no search at all) up to about 0.3 bits/weight. Details
are below.

## How it works

### The DSL (`weightprog/dsl.py`)

A program is an expression tree. Its leaves read where a weight sits:

| leaf | meaning |
|---|---|
| `r`, `c` | row and column of the weight in its matrix, scaled to (-1, 1) |
| `gx`, `gy` | the row index split on a 28-wide grid: for MNIST's first layer that is the pixel's x and y |
| `b` | which block the weight is in |
| `k1`..`k8` | small integer constants |

The operators are `sin`, `cos` (of π·x), `neg`, `sign`, `gauss` (e^(-x²)), `saw` (a repeating
sawtooth), `add`, `mul`, `mod`, and `had` (a Walsh/Hadamard ±1 pattern of its two arguments).

Every symbol has a **prefix-free bit code** (a canonical prefix code; Kraft sum 0.998). Every
operator has a fixed number of inputs, so a program's bit string decodes uniquely, and **its
length in bits is exact**:

| bits | symbols |
|---|---|
| 3 | `c` `r` `sin` `cos` `neg` |
| 4 | `add` `mul` `gauss` `saw` `sign` |
| 6 | `had` |
| 7 | `b` `gx` `gy` `mod` `k1` |
| 9 / 11 / 13 | `k2`–`k3` / `k4`–`k7` / `k8` |

All distinct programs up to a budget are enumerated (commutative arguments ordered canonically):
189 programs fit in ≤12 bits, 2,155 in ≤16, and 6,324 in ≤18.

### The codec (`weightprog/pcodec.py`)

Each weight matrix is cut into blocks, the same way subbit does it. For each block we try every
candidate and keep the one whose pattern best matches the trained block (largest |cosine|),
plus a least-squares scale quantized to 4 bits. Candidates are:

- **programs**: cost = the program's own bit length (variable, ≤ the budget)
- **seeds** (subbit): cost = `seed_bits` (12)
- **scales-only** (subbit's no-search ablation): block *i* uses random vector *i*, cost 0
- **mixed**: each block picks a program *or* a seed, plus a 1-bit selector

After encoding, the choices are frozen and **only the per-block scales and the fp16 biases are
fine-tuned** (600 Adam steps, straight-through through the 4-bit grid), exactly like subbit.

Two details made programs work at all:

1. **Unit-normalized patterns.** Some programs output almost nothing (`sin(π·sign(x))` is
   ±8.7e-8). Their least-squares scale was then about 1.7e5, which stretched the shared 4-bit
   scale grid until every other block rounded to zero. Fine-tuning then *hurt* (10% → 9%).
   Program patterns are now scaled to unit length per block.
2. **A per-block sign pattern (0 stored bits).** A program depends only on coordinates, so
   neighbouring blocks get near-identical patterns. At large blocks, W0 encoded with programs
   had rank 43 out of 256, and fine-tuning couldn't break the symmetry: accuracy stayed at
   11.35% (always predicting the most common digit). Each program block is now multiplied by
   a fixed ±1 pattern hashed from the block index. That costs no stored bits; it is part of
   the decoder, like subbit's PRNG. Rank went back to 256, and with 300 fine-tune steps:
   4096-blocks 11.4% → 21.9%, 1024-blocks 20.7% → 51.3%, 256-blocks 56.6% → 75.4%. At 64-blocks
   it made no real difference (89.3% → 88.6%). Subtracting each block's mean was also tried:
   it revived dead ReLUs but didn't help accuracy, so it was dropped.

### Exact bit accounting

```
bits per weight = (program bits or seed bits + selector bits + 4-bit scales
                   + per-tensor headers + fp16 biases) / all 235,146 parameters
```

`tests/test_programs.py` checks that the stored bit string really has that length. Not counted:
the decoder itself (the DSL, its code table, the operator definitions, the sign hash, numpy's
PCG64). That's the same convention as subbit. The next section says why that matters.

## Results: MNIST MLP 784-256-128-10

235,146 parameters, fp32 test accuracy **97.86%**, chance 10%. Accuracy after scale/bias
fine-tuning, **mean ± std over 3 runs** (different codec seeds and fine-tune seeds). The
`(…)` gives exact bits/weight and block size. For each method and target, the closest setting
was chosen from a grid of block sizes (and program budgets 8/12/16/18).

| target bits/weight | **programs** | seeds (12-bit, searched) | scales-only (no search) | mixed (program or seed) |
|---|---|---|---|---|
| ~0.03 | 29.9 ± 5.0% (0.0301, blk 16384) | 66.5 ± 3.0% (0.0301, blk 32768) | 65.1 ± 8.8% (0.0300, blk 8192) | 53.4 ± 10.0% (0.0302, blk 32768; 22% programs) |
| ~0.05 | 66.6 ± 0.5% (0.0491, blk 1024) | 76.3 ± 1.1% (0.0517, blk 724) | **88.6 ± 0.5%** (0.0516, blk 181) | 72.2 ± 1.0% (0.0531, blk 724; 1% programs) |
| ~0.1 | 83.5 ± 0.1% (0.1030, blk 256) | 85.4 ± 0.5% (0.0919, blk 256) | **92.8 ± 0.2%** (0.0919, blk 64) | 81.6 ± 0.7% (0.0969, blk 256; 6% programs) |
| ~0.3 | 91.0 ± 0.2% (0.3291, blk 64) | 92.9 ± 1.7% (0.2791, blk 64) | **94.9 ± 0.7%** (0.2791, blk 16) | 90.7 ± 1.8% (0.2973, blk 64; 3% programs) |
| ~0.5 | 92.8 ± 0.1% (0.4929, blk 45) | **96.4 ± 0.2%** (0.5286, blk 32) | 96.2 ± 0.5% (0.5286, blk 8) | 96.3 ± 0.2% (0.5599, blk 32; 0% programs) |

Raw rows are in `results/matched_mnist_*.csv`. Every run uses row-major blocks (subbit's
layout) and 600 fine-tune steps. Programs read pixel x/y (`gx`, `gy`) in the first layer. A
column-major layout (one block = one hidden unit's inputs) is implemented (`layout="F"`); in
pilots it helped programs at 64-blocks (93.2% vs 91.4%) but hurt or tied elsewhere, so it isn't
in the main table.

### What the table says

1. **Programs lose to random seeds at every rate.** The gap is 2 to 10 points at matched bits
   and largest at the low end. At ~0.03 bits/weight programs are the worst method by far
   (30% vs 65–67%).
2. **Bits spent picking a generator are bits not spent on scales.** As subbit found for seed
   search, the no-search scales-only baseline beats *both* searched codebooks up to ~0.3
   bits/weight. A 12–18-bit program per block buys only a slightly better starting direction.
   Spending those bits on 3–4 more 4-bit scales is worth more once the scales are fine-tuned.
3. **The mixed codebook rarely picks programs.** Under a tie-break by cost, seeds win the fit on
   94–100% of blocks except at ~0.03 (22% programs). Paying 1 selector bit per block then
   makes mixed slightly *worse* than seeds alone.
4. **Before fine-tuning, programs do fit better in one case.** When a block is exactly one
   first-layer unit's 784 inputs (column-major), the best ≤16-bit program has |cos| 0.21 with
   the trained filter versus 0.16 for the best 16-bit seed. Short smooth formulas capture a
   bit of a filter's blob-like shape. That edge disappears after scale fine-tuning and the
   bit costs are paid.

### First-layer filters

![first-layer filters](results/first_layer_filters.png)

Each column shows one hidden unit's 784 input weights as a 28×28 image, after fine-tuning. The
trained fp32 filters (top row) **are smooth and structured**: neighbouring pixels correlate
0.34 vertically and 0.37 horizontally, and about 30% of their energy sits in the lowest spatial
frequencies (6% for random weights). That structure is why programs looked promising.

None of the compressed filters recover it:

- **Programs at ~0.05 bits/weight show horizontal bands.** That's the block layout, not
  learned smoothness. A 1024-weight row-major block covers 4 pixel rows × all 256 units, so
  each band is one block with one scale. The per-block sign pattern hides most of each
  program's shape (neighbour correlation ≈ 0.00).
- **At ~0.3 every method looks like noise**, with neighbour correlation 0.02–0.08 against
  0.34–0.37 for fp32. What remains is mostly the per-block scale pattern.

## The Kolmogorov-complexity view (the honest limit)

The real question isn't "seed or program" but **how many bits it takes to describe weights
that work**. The Kolmogorov complexity *K(w)* of a weight set is the length of the shortest
program that outputs it, and no encoder can beat *K(w)* (up to a constant). For "weights good
enough to reach accuracy *a*", the limit is the shortest program that outputs *any* such
weights. Two consequences:

1. **A seed is a special case of a program, and a weak one.** "Run PCG64 from seed 1234" is a
   program, and random output is the *least* compressible kind. A DSL program can in principle
   do better, because trained weights aren't random (the smooth filters above). But the program
   has to be *found*. Exhaustive search over a DSL only reaches programs of ~20 bits per block,
   and in that range the best formulas fit a trained block only about as well as a random
   vector of the same length. Short programs don't produce trained-looking weights for this
   model. The structure exists, but describing it takes more than a few bits per block.

2. **The decoder is shared knowledge, and it carries information.** These numbers don't count
   the DSL, its 23-symbol code table, the operator definitions, the coordinate conventions
   (including the hard-coded 28-pixel grid), the sign hash, or numpy. A richer DSL makes every
   model's programs shorter by moving information into the shared decoder. Taken to the
   extreme, a DSL with one symbol meaning "this trained MNIST net" makes every model cost 1 bit
   while the decoder holds all of it. A fair comparison either keeps the decoder fixed and
   small (as here: a few hundred lines of numpy) or adds its length to the bill. The same
   applies to subbit's PRNG and to the
   [seed-library](https://github.com/fitzyracing1/seed-library) idea.

So the floor is set by what the network has to *know*, not by how clever the generator is.
Here, a decent MNIST classifier needs thousands to tens of thousands of stored bits in total
(about 7,000 bits gives 65–67%, about 12,000 gives 88%), and tiny programs didn't lower that.

## Use it

```bash
pip install -e ".[test]"
pytest -q
```

```python
import numpy as np
from weightprog import dsl, pcodec

w = np.random.randn(256, 128).astype(np.float32)
code = pcodec.encode(w, block=256, mode=pcodec.MODE_PROGRAM, prog_bits=16)
w_hat = pcodec.decode(code)
print(code.stored_bits() / w.size, dsl.prog_str(code.choice[0]))
```

Model level: `weightprog.pipeline.compress`, `finetune_scales`, and `bit_report`.

### Reproduce

```bash
# uses the MNIST data and trained checkpoint cached by subbit in ~/.cache/subbit
python benchmarks/matched_sweep.py --methods programs --out matched_mnist_programs
python benchmarks/matched_sweep.py --methods seeds-search,scales-only --out matched_mnist_seeds
python benchmarks/matched_sweep.py --methods mixed --out matched_mnist_mixed
python benchmarks/filters_figure.py
```

CPU-only numpy. The whole sweep takes about 30–40 minutes on a loaded 8-core box. Program
enumeration up to 18 bits is fast; 12-bit seed search at large blocks needs a few GB of RAM.

## Caveats

- One small model (MNIST MLP) and one DSL. A DSL designed for conv filters, or a model with
  more spatial structure, could change the picture.
- Search is exhaustive enumeration by fit to the trained block (projection), not by task loss.
  An evolutionary search over longer programs scored by loss is untested.
- The per-block sign pattern is a fixed choice of the decoder. Without it, programs collapse
  to chance at large blocks (see above).

MIT licensed. The seed codec, numpy models, and data loaders in `weightprog/codec.py`,
`nn.py`, and `data.py` are vendored from subbit (MIT).
