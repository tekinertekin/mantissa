# Design notes

## 1. Numeric formats

All formats are IEEE-style `(-1)^sign · 1.mantissa · 2^(exp-bias)` with a
subnormal branch when the exponent field is zero and no-implicit-leading-one.
Only the bit budget differs.

| Format  | S | E | M | bias | max finite | min normal | mantissa digits |
|---------|:-:|:-:|:-:|:----:|-----------:|-----------:|:---------------:|
| float32 | 1 | 8 | 23 | 127 | 3.4e38 | 1.2e-38 | ~7.2 |
| fp16    | 1 | 5 | 10 | 15  | 65504  | 6.1e-5  | ~3.3 |
| bfloat16| 1 | 8 | 7  | 127 | 3.4e38 | 1.2e-38 | ~2.4 |
| tekin32 | 1 | 7 | 24 | 63  | 1.8e19 | 2.2e-19 | ~7.5 |
| tekin8  | 1 | 4 | 3  | 7   | 480    | 1.6e-2  | ~1.1 |
| e5m2    | 1 | 5 | 2  | 15  | 57344  | 6.1e-5  | ~0.9 |
| fp4     | 1 | 2 | 1  | 1   | 6      | 1.0     | ~0.3 |

References for the standard formats:
- **fp16 / mixed precision** — Micikevicius et al., *Mixed Precision Training*,
  ICLR 2018 (arXiv:1710.03740). IEEE 754-2008 binary16.
- **bfloat16** — Kalamkar et al., *A Study of BFLOAT16 for Deep Learning
  Training*, 2019 (arXiv:1905.12322). Same 8-bit exponent as float32, so it is
  literally the top 16 bits of a float32 — conversion is a shift.
- **fp8 E4M3 / E5M2** — Micikevicius et al., *FP8 Formats for Deep Learning*,
  2022 (arXiv:2209.05433), OCP FP8. E4M3 (tekin8) favors precision; E5M2 favors
  range and is used for gradients. tekin8 does not reserve the `S.1111.111` NaN
  slot, so its max finite is 480 rather than OCP's 448.
- **fp4 E2M1** — the element type of MXFP4/NVFP4 (OCP Microscaling v1.0, 2023;
  NVIDIA Blackwell). Eight magnitudes `{0,.5,1,1.5,2,3,4,6}`, no inf/nan. Only
  usable inside a block-scaling scheme, which the engine now implements: on its
  own it scores 80.61% on the MNIST demo, with per-block scales 91.16%, against
  91.36% for float32.

### Why bfloat16 beats fp16 for training

Both are 16 bits. fp16 spends them on precision (10 mantissa bits) with only 5
exponent bits, so its dynamic range is narrow (~6e-5 to 65504) and gradients
underflow without loss scaling. bfloat16 keeps float32's full 8-bit exponent
and spends only 7 bits on mantissa: far coarser, but the range never changes,
which is what makes it drop-in for training. The formats encode a genuine
range-vs-precision decision, not a quality ranking — that decision is the whole
subject of this library.

### tekin32 (1·7·24) — the design choice

The premise: a 32-bit float for neural networks does not need float32's ±3.4e38
range. Weights, activations, and loss-scaled gradients live comfortably inside
±1e18. Those unused exponent bits are pure waste.

tekin32 reallocates **one exponent bit into the mantissa**: 7 exponent bits
still cover ±1.8e19 (ample for any NN tensor), while 24 mantissa bits give a
25-bit significand — one bit *more* precise than float32. Consequences:

- Round-trips float32 **losslessly** for any value in `[2^-62, 2^63)`, i.e. the
  entire NN operating range (the 24th mantissa bit is zero-padded).
- Provides an extra bit of precision for values produced *inside* tekin32
  arithmetic or quantized down from float64 — useful as an accumulator or
  high-precision master-weight format.
- Costs range that NN workloads never use.

This is the bfloat16 philosophy inverted: bf16 assumes range is scarce and
sacrifices precision; tekin32 assumes range is abundant and buys precision back.
NVIDIA's TF32 (8 exp, 10 mantissa in a 32-bit lane) makes the opposite bet —
keep full range, cut precision to fp16 levels — which suits GPU matmul
throughput. tekin32 targets fidelity instead.

### tekin8 (1·4·3)

The 1-byte experiment: 4× smaller than float32. With 3 mantissa bits its
relative step is ~1/8, so it is only usable where quantization noise is
tolerable (post-training weight quantization, activations feeding a robust
layer). Included to make the memory-vs-accuracy trade visible at its extreme —
running the test suite across formats shows exactly where 3 mantissa bits stop
being enough.

## 2. Performance

### Store narrow, accumulate wide

Inputs are read as narrow types; every dot-product accumulator is float32
(`tk_dot`, `ops.c`). This is the mixed-precision recipe (Micikevicius 2017):
narrow storage cuts memory traffic, float32 accumulation keeps the error of a
sum over millions of terms bounded. Accumulating in the narrow type instead
would lose low-order bits catastrophically for large layers.

### Memory bandwidth is the budget

A dense layer's forward pass (GEMV) reads the whole weight matrix once and does
~2 FLOPs per weight — when the matrix exceeds cache it is **memory-bandwidth
bound**, so halving the storage size approaches halving the runtime. `make
bench` confirms the direction: bfloat16 (half the bytes, a one-shift read) edges
out float32.

But the benchmark also tells the honest counter-story: **tekin8 is still slower**
than float32, not 4× faster — roughly half its GEMV throughput in the same run
(M4, 2048²: 28.8 vs 59.2 GFLOP/s). The cause has moved once, which is worth
recording because the lesson outlived its first fix:

- It *was* the conversion. E4M3→float went through a subnormal *branch*, so the
  compiler built a compare/select/lane-extract chain and the conversion dominated
  the arithmetic. Since E4M3 reserves no inf/nan slot here, that read is now
  branch-free (shift the exp:mantissa field into a float32 significand, multiply
  by `2^(254−bias)`) — 1.5–2.3× across GEMV, batch GEMM and the dense backward,
  bit-identical over all 256 encodings.
- Then it was the missing SIMD kernel. tekin8, tekin32 and fp4 have since gained
  vector loaders for `tk__dot4` as well; only e5m2 still runs the portable loop,
  because its explicit NEON read measured slower (see the rejected list).

The general lesson stands either way: narrow storage only converts to speed when
the read is cheap (a shift), hardware-accelerated (F16C, AVX512-BF16, Blackwell
FP8 tensor cores), *and* fed by a vector kernel. Byte count alone buys nothing.

One further byte-count caveat: on the plain path **fp4 is stored one element per
byte** (`tk_fp4_t` is a `uint8_t` holding a 4-bit value), so it has the same
footprint and the same memory traffic as tekin8 — a 2048² weight matrix is 4.0 MB
in both. Only the block-scaled path packs two elements per byte.

### Conversion: hot path vs cold path

- **narrow → float32 (hot)**: runs for every weight, every forward pass. These
  are branchless `static inline` bit manipulations in `dtypes.h` so they inline
  into `tk_dot` and vectorize. bf16 is a single shift.
- **float32 → narrow (cold)**: runs once, when weights are quantized/loaded, so
  `dtypes.c` favors clear, correct code (`frexpf`/`lroundf`).

For fp16 that door is now walked through: the hot read uses **hardware
conversion** — a single `FCVT` on arm64 (base ISA, via `__fp16`; verified
bit-exact against the software converter across all 65536 patterns, sNaN
payloads excepted) and `_mm_cvtph_ps` on x86 builds compiled with F16C. The
software converter remains the portable fallback. This took the fp16 GEMV from
~3 GFLOP/s (conversion-bound: ~10 instructions + 2 branches per element) to
parity with bfloat16 — the tekin8 lesson above, closed for fp16. AVX512-BF16
remains future work for the x86 bf16 path.

### The dot-product loop

`tk_dot` uses four independent accumulators. A single accumulator serializes on
the floating-point adder's latency (a loop-carried dependency); four let the
out-of-order engine keep multiple FMAs in flight. Combined with
`-ffp-contract=fast` (fold `a*b + c` into one FMA), `restrict` (no
aliasing → free to vectorize), and `-O3 -funroll-loops`, the compiler emits
vectorized FMA. `-march=native` unlocks the full SIMD width locally.

`-fno-math-errno` lets `sqrtf` become an instruction: with errno, the default on Linux,
the Adam loop stays scalar. Same bits without it, measured on GitHub's Linux runners: x86-64
0.055 → 0.016 ms for 60,000 weights with gcc and 0.060 → 0.019 with clang, arm64 0.057 →
0.035 with either. On macOS it is the default already.

**Register blocking (GEMV).** `tk_linear_forward` does not call `tk_dot`
per row; it computes **four output rows at once** (`tk__dot4`). Each `x[i]` is
loaded and converted once and feeds four independent FMA chains, so the FP units
stay busy and the shared input is reused instead of reloaded per row — a
single-row loop can do neither. This is ~1.3× across all dtypes.

**Explicit NEON.** On arm64, `tk__dot4` uses hand-written NEON kernels with
**two accumulator chains per row** (depth-8): a single 4-wide chain per row is
bound by FMA *latency*, not throughput, and splitting it measured ~1.55× on its
own (M4, interleaved runs). The portable blocked loop stays as the fallback on
every other target/dtype:
- **float32** loads with `vld1q_f32` — serial 31 → 39 GFLOP/s (+25%,
  bandwidth-bound at 4 B/element).
- **bfloat16** loads 4 values with `vld1_u16` and widens them in-register with
  `vshll_n_u16(v, 16)` (bf16 *is* the top 16 bits of a float32, so the shift is
  the conversion) — serial 34 → 53 GFLOP/s with depth-8.
- **fp16** loads 4 values and widens with a single `FCVTL`
  (`vcvt_f32_f16`, base A64) — with the hardware scalar read above, serial
  ~3 → ~54 GFLOP/s overall (~18×).
- **bfloat16 on FEAT_BF16 CPUs** (ARMv8.6: Apple M2+, Graviton3+) additionally
  dispatches to a `BFMLALB`/`BFMLALT` kernel — exact f32 FMAs of exact bf16
  products, two instructions per row per 8 elements — for serial ~65 GFLOP/s
  (1.9× total over the old depth-4 kernel; ~140 GFLOP/s at 10 threads). Runtime
  detection mirrors the AVX2 pattern: compiled via a per-function target
  attribute, called only when `sysctl`/`hwcap` reports the feature.

On **x86-64** the same kernels exist as **AVX2 + FMA** (`_mm256_fmadd_ps` into
four `__m256` accumulators; bfloat16 widened with `_mm256_cvtepu16_epi32` +
`_mm256_slli_epi32`). They are compiled unconditionally via a per-function
`__attribute__((target("avx2,fma")))` and dispatched at runtime with
`__builtin_cpu_supports`, so a single portable binary uses AVX2 where the CPU
has it and falls back to the scalar loop on older chips — no build flags, no
separate binaries. Authoritative CI numbers (GitHub ubuntu runner, medians of 5): f32 GEMV
45.8 GFLOP/s, bf16 50.8, fp16 63.2 with the runtime-dispatched AVX2+F16C
kernel — fp16 is the fastest storage dtype on that machine, and its batch
GEMM hits 119 GFLOP/s vs bf16's 72 (`VCVTPH2PS` widens cheaper than the
bf16 zext+shift sequence there). `tekin8`'s E4M3 unpack does not map to a single widening
instruction, so it stays on the portable path on both architectures.

**Multithreading.** A dense layer's output rows are independent, so
`tk_linear_forward` splits them across a **persistent thread pool** (`pool.c`):
a fixed set of workers created once (lazily) and woken per call via a
condition-variable barrier — never `pthread_create` per call, which would be
fatal for a function invoked millions of times. Each thread owns a contiguous
row range and writes its own slice of `y`, so there is no locking and every dot
product is still computed start-to-finish by one thread — no cross-thread
reduction ever happens. One honest caveat on reproducibility: each chunk runs
rows through the 4-row SIMD kernel and finishes its `<4` leftover rows with the
scalar kernel, whose reduction orders differ by ~1–2 ULP. Chunk boundaries move
with the thread count, so a row near a boundary can switch kernels between
`MANTISSA_THREADS` settings — results are **bitwise reproducible for a fixed
thread count**, but only ULP-stable across different ones (a determinism test
in `tests/test_dtypes.c` pins this envelope). Pin `MANTISSA_THREADS` when exact
run-to-run bit-reproducibility matters. Small layers run serially below a work
threshold so the pool never adds overhead to the common small-call case;
`MANTISSA_THREADS` overrides the worker count, and platforms without pthreads
compile a serial stub.

The **backward pass** parallelizes the same way, with one wrinkle: `dW` and `db`
are per-row (disjoint, bitwise-identical to serial), but `dx = Σ_o Wᵀ·dz` is a
*reduction* over rows — every row contributes to every `dx[i]`. Splitting rows
would race on `dx`. So when `dx` is requested, each worker accumulates into a
private `dx` buffer and the partials are summed afterwards; `dW`/`db` stay
bitwise-identical and `dx` differs only by float reduction order. When `dx` is
`NULL` (e.g. the first layer, which needs no input gradient) the reduction
disappears and the whole backward is bitwise-identical.

Measured on bfloat16 across 10 cores: forward ~2.9×, backward ~3.1×. Sub-linear
because GEMV's low arithmetic intensity (~2 FLOPs per byte) makes it
memory-bandwidth bound before it is compute bound — the classic reason narrow
storage matters.

**Where it saturates, and why (M4, 4 P-cores + 6 E-cores, bf16, interleaved
medians).** The scaling curve is not monotone in thread count, and the reason is
the heterogeneous cores under a static equal-split barrier:

| threads | 2048² (8 MB, cache-resident) | 4096² (32 MB, DRAM-bound) |
|:-------:|:----------------------------:|:-------------------------:|
| 1       | 1.00×                        | 1.00×                     |
| 2       | 1.76×                        | 1.67×                     |
| 4       | **2.87× (peak)**             | 2.44×                     |
| 6       | 2.42×                        | **3.12× (peak)**          |
| 8       | 2.44×                        | 2.91×                     |
| 10      | 2.35×                        | 2.73×                     |

A cache-resident layer peaks at **4 threads — the P-core count** — then
*regresses*: `tk_parallel_for` gives every thread an equal row range, so once the
6 slower E-cores join, the fork-join barrier waits on an E-core straggler while
the P-cores idle, and total throughput falls below the P-core-only peak. A
DRAM-bound layer (working set past the SLC) peaks later, at ~6 threads, because
there the E-cores buy *memory-level parallelism* — more outstanding loads against
shared DRAM bandwidth — before that too saturates. Either way the ceiling is
bandwidth, not cores: ~2.9–3.1× is the most this GEMV extracts from 10 cores, and
the online-CPU-count default (10) is slightly past the sweet spot for
cache-resident work. Pin `MANTISSA_THREADS` to the P-core count for the
cache-resident regime if a workload lives there. (`make benchscale` /
`benchscale-cross`, `bench/bench_scaling.c`, reproduce the curve, the crossover,
and the per-dispatch barrier latency — ~19 µs at T=10, ~7.5 µs at T=4.)

The multithread work threshold (`TK_MT_MIN_WORK = 1<<18`) was swept per dtype
against this barrier cost and kept as one conservative constant — see the
rejected list below.

**Mid-sized jobs run on four threads.** The table above says a cache-resident
layer is fastest at the P-core count, and the dispatch costs say small jobs
should not wake ten threads, so between `TK_MT_MIN_WORK` and a second threshold
the pool now wakes only three workers plus the caller. The workers wait in two
groups, so the others stay asleep. Row ranges are cut at multiples of four, which
keeps the 4-row kernel off its leftover path at every chunk edge.

The second threshold depends on how much time a MAC takes, so each family has its
own. Ten threads against four, M4, paired medians in µs:

| job | MACs | 10 threads | 4 threads |
|---|--:|--:|--:|
| dense forward 32×84×120 | 0.3M | 26.6 | **11.8** |
| dense forward 32×64×784 | 1.6M | 39.5 | **24.2** |
| dense forward 64×256×784 | 12.8M | 148 | **113** |
| dense forward 32×256×4096 | 33.6M | 301 | **281** |
| dense backward 32×120×400 | 1.5M | 75.4 | **52.1** |
| dense backward 64×256×784 | 12.8M | **315** | 327 |
| dense backward 32×256×4096 | 33.6M | **583** | 819 |
| bf16 GEMV 512×1024 | 0.5M | 29.4 | **13.5** |
| bf16 GEMV 2048×2048 | 4.2M | **64** | 67 |
| bf16 GEMV 4096×4096 | 16.8M | **263** | 357 |
| conv backward, LeNet C1 | 2.8M | **327** | 412 |

Hence `TK_MT_FULL_DENSE` = 2^24 (halved for backward, which makes two passes),
`TK_MT_FULL_GEMV` = 2^22 and `TK_MT_FULL_CONV` = 2^21. They come from one
machine; a pool of four threads or fewer never reaches them.

### The batched dense head

`tk_linear_forward_batch_f32` runs four rows of `W` against **two samples** at a
time (`tk__dot4x2_f32`). Each of the eight dot products keeps the accumulators and
the tail it had in the one-sample kernel, so the bits are the same; a load of `W`
now feeds two samples and sixteen FMA chains are in flight instead of eight. That
does not contradict the "four chains per row" rejection below: there one `x` meets
a matrix streaming from memory, here both operands sit in L1. Time against the
one-sample kernel, M4, paired medians: 0.73 (32×128×3136), 0.75 (1024×200×300),
0.80 (222×120×400), 0.91 (32×200×300), 1.00 (32×84×120 and a batch of one).

The backward pass applies four updates per load and store of the row it is
building. It gathers the non-zero gradients first, up to 64 at a time: after a ReLU
about half of them are zero, so taking four as they come found a zero nearly every
time and fell back to one update per pass. The order is kept, and so are the bits.
Same measurement: 0.78 (32×128×3136), 0.87 (32×200×300), 0.95 to 0.98 for the small
layers.

`dW` and `dX` used to be two jobs, so two wake-ups. They are now one: two pieces per
thread for each of them, taken from a shared counter (`tk_parallel_for_shared`), so
the fast cores do more and nobody waits in between. Every row of `dW` and every
sample of `dX` is still written by one thread, hence the same bits. With the
gathering above: 0.55 (32×120×400), 0.59 (64×256×784), 0.60 (32×128×3136), 0.65
(32×200×300), 0.79 (32×1024×4096). Six pieces per thread instead of two made the
largest one 34% slower.

### The dense head on the matrix unit (SME2)

Since the M4, Apple's matrix unit can be programmed directly through Arm's Scalable
Matrix Extension; before, only Accelerate could reach it. `FMOPA` adds the outer
product of two 16-float vectors to a 16×16 tile of accumulators. One unit serves the
four performance cores and one thread can fill it
([m4-sme-exploration](https://github.com/tzakharko/m4-sme-exploration), which puts
it at 2 TFLOPS), so `src/sme.c` runs on the calling thread and wakes nobody.

A dense layer is three matrix products, and each is a sum of outer products over
rows. `dW = dZ^T X` needs no rearranging at all: a step is one row of each. `dX`
needs `dZ` transposed, the forward pass needs both `X` and `W`; the tiles do that as
well, written by rows and read by columns. Four tiles are used as one 32×32 block.

Time against the NEON kernels, M4, batch 32, relu, paired medians:

| out×in | forward, 1 thread | 10 threads | backward, 1 thread | 10 threads |
|---|:-:|:-:|:-:|:-:|
| 64×784 | 0.18 | 0.31 | 0.13 | 0.27 |
| 256×320 | 0.13 | 0.30 | 0.10 | 0.29 |

A single product `dW` of 2048×256×320 runs at 1.96 TFLOPS, level with Accelerate's
`sgemm`. In training: higgsml 0.41, mnist_flat 0.60, LeNet-5 0.92, a character RNN
0.64 (0.39 with the vectorized tanh below).

What decided the details:

- **Scratch is aligned to 128 bytes.** With the 16 bytes that malloc and the stack
  give, the forward pass took three times as long.
- **Small layers stay on NEON.** The operands have to reach the unit through the
  shared L2 cache. The first thresholds came from calling one kernel in a loop, where
  the data stays on the unit's side, and were too low: with other work in between,
  32×10×84 was slower. Measured that way a forward pass breaks even at 2^15
  multiplications, and needs 32 samples if it has fewer than 16 outputs, which leaves
  most of a tile empty. A backward pass breaks even at 2^13.
- **The core touches as little as possible in between.** `dZ` and the bias gradient
  were computed on the core, and the unit then had to fetch them out of its cache.
  Doing both on the unit's side made 300→200 take 0.57 of the time and 30→300 0.40.
- **Entering streaming mode once per call instead of once per panel** changed nothing.
- **Threads.** The four performance cores share one unit: 2 to 4 threads give 2 to 3%
  together. The other cores cannot help either. Letting them compute `dW` on NEON made
  layers 1.2 to 2.4 times slower, because the unit then waits for data another core
  has written. In a prediction, whole images can go to different cores, and the slow
  cluster has a small unit of its own. On five of the ten cores that takes 0.78 to 0.90
  of the time, on all ten 0.80 to 1.01, and in training it gains nothing. So there is
  a call of its own for it, `tk_conv2d_predict_f32`.

**One sample at a time.** With a single input there is nothing to share the cost of
rearranging `W`, so its rows are added up where they lie: sixteen at a time, each in four
vectors of ZA. The gain is in reading the weights, over 200 GB/s out of the L2 cache
against 90 for a core. Two limits come from whole networks, not from the call alone:

- *Below 262k weights (INT8: 1M) it stays on the cores.* A core that has used the unit runs
  about a quarter slower for the next 25 µs, and the sampling loop of a small GRU lost 10%.
- *Above 2 MB too.* One layer of 2 to 8 MB takes 0.5 to 0.6 of the time, but four or more in
  a row no longer fit the L2 cache, and there several cores read faster: 1.2 to 1.4. At 2 MB
  and below, no depth from 1 to 48 layers was more than 2% slower in bfloat16 and INT8, and
  one of the float32 networks (16 layers of 2 MB) 12%.

`dW` and `dX` came out bit-equal to NEON in a direct comparison without zero
gradients, the forward pass within 1e-6. One difference remains: NEON skips a sample
whose gradient is exactly zero, the unit multiplies it, so an infinite input there
now gives nan. `MANTISSA_SME=0` selects the NEON kernels. SME is compiled in on Apple
only: other processors with SME have not been tested.

### Convolution on the matrix unit

The NEON path copies every patch into a matrix first (im2col) and multiplies then. On
the matrix unit the copy would cost more than the product, so there is none. Output
pixels that are neighbours in a row see input pixels that are neighbours too, for every
tap of the kernel. An `FMOPA` therefore takes one tap of 16 filters and 16 pixels
straight from the image, and after all taps the tile holds 16 finished pixels of 16
channels. Only the filters are packed, and the image gets its border of zeros.

`dX` is the same routine run on `dZ`, with the kernel turned around and its channel axes
swapped. `dK` is the same routine again. With the channels of the image last, one row
of the kernel over a pixel is a run of `kw × in_c` floats side by side, so `dK` is a
sum over pixels of `dZ` in up to 32 channels times such runs of 16: pixels take the
place of taps. Up to eight samples go into one sum.

Time against the NEON kernels on 10 threads, batch 32, relu, paired medians:

| in, image, filters | forward | backward |
|---|:-:|:-:|
| 1×28×28, 6 of 5×5 | 0.36 | 0.84 |
| 6×14×14, 16 of 5×5 | 0.33 | 0.52 |
| 16×28×28, 16 of 3×3 | 0.26 | 0.25 |
| 32×28×28, 32 of 3×3 | 0.31 | 0.26 |
| 32×14×14, 64 of 3×3 | 0.33 | 0.28 |

- **Tiles are emptied four rows at a time.** Reading them row by row made every shallow
  convolution slow: 3 input channels to 32 filters took 3 times as long as NEON, and
  half as long after the change.
- **Whole cache lines.** Storing part of a 64-byte line takes the unit 3 to 6 times as
  long as storing all of it. The rows of a padded image therefore start on a line and
  share their border with the next row, and the last vector of a row is written whole.
  Copying 32 channels of 28×28 went from 2.5 to 0.7 µs.
- **The first `dK` left the tiles empty.** It multiplied all output channels by all
  input channels of one pixel, one kernel position at a time. With 6 inputs and 16
  outputs one tile of four was in use, and that one by three eighths; on a batch of 128
  the layer was slower than on NEON. As a run of the forward kernel it takes 0.53 of
  that time.
- **Two or three channels become four**, with zeros, since four vectors interleave
  directly. That opened the unit to the first layer of a network on color images.
- **The border is written from streaming mode.** With `memcpy` on the core the padded
  image had to come back out of its cache, and 64 channels of 14×14 took twice as long.
- **Large images go through fewer at a time.** Emptying the tiles of `dK` is shared by
  up to eight samples, but by no more than it takes to reach 4096 patches: past that
  the transposed copies only push each other out of the L2 cache. Training on 128×128
  images, batch 8: 0.34 to 0.25 s and 201 to 155 MiB, same bits.
- **Few filters share a tile.** Six filters fill 6 of a tile's 16 rows. With eight or
  less, neighbouring output rows go into the same tile, whose panel then holds the filters
  once per row, each shifted down by a row of the image. LeNet-5 trains in 0.85 of the
  time, autoencoders in 0.83 to 0.87. The price: a nan in the input can reach the output
  rows that share its tile. Masking it out cost 40 to 100% of the gain.
- **All threads read one copy of the filters.** The forward pass for predictions packed
  them once per thread; a VGG-11 sized network now predicts with 90 MiB in place of 158, in
  0.73 of the time.
- **What stays on NEON:** strides other than 1; fewer than 2^12 multiplications; the
  gradient from one or two channels to one; and the backward pass of kernels that are
  not square, because `dX` pads both directions alike.
- **Tried without gain:** 2×2 pooling on the unit (forward 11 to 18 times slower),
  reading the image without a border under masks, moving addresses apart by 4 KB,
  halving the batch to fit the cache, one scratch buffer kept for good.

### The recurrence

`src/rnn.c` runs a tanh recurrence over a whole sequence. A step is one dense layer and
could be called as such, which is what mantissa-rnn did first; but a dense forward pass
rearranges `W` for the unit every time, and between two steps `W` does not change. Doing
that once per sequence cuts a step from 14.2 to 9.2 µs forward and from 9.3 to 5.4 µs
backward (32 samples, 256 units). A single step of a single sample does not repay it
and takes the ordinary dense path.

The product waits for the activations of the step before, and the unit idles while a
core computes them. The samples of a batch never meet, though. So up to four workers take
16 samples each through the whole sequence, and one multiplies while another is busy with
tanh: 0.73 of the time for a GRU, 0.81 for an RNN, bit for bit the same. Slices of 8
samples were worse, since they leave half a tile empty.

The backward pass wants the gradient of the weights, a sum over samples and steps, and
the first version kept everything that sum needs for the whole sequence: the inputs
joined to the states, and for the GRU the gradients of six products. Now the sum is taken
every 512 rows (GRU: 256) and the operands live that long. The unit reads inputs and
states from where they are and joins nothing. Against keeping it all, M4, peak RSS and
training time:

| | peak RSS, MiB | time |
|---|---|:-:|
| RNN, 256 units, batch 32, 64 steps | 46.9 → 44.4 | 1.00 |
| RNN, 2 × 128 units | 46.7 → 42.8 | 1.02 |
| RNN, 512 units, batch 64 | 85.1 → 76.2 | 0.95 |
| GRU, 256 units, batch 32, 64 steps | 60.4 → 57.7 | 0.96 |
| GRU, 2 × 256 units, 128 steps | 114.6 → 98.8 | 0.93 |
| GRU, 512 units, batch 64 | 135.2 → 119.2 | 1.00 |

Losses over six seeds agree to four digits. With 256 rows the RNN took 4% longer, because
its workers met twice as often.

The gated recurrent unit has six products per step, three with the input and three with
the state. The three with the input are known for the whole sequence beforehand and run
as one batch over all steps; the three with the state are one product with the weights
stacked, once per step. That needs the reset gate behind the product, `r · (U h)`, and
not inside, `U (r · h)`: the form of cuDNN and PyTorch, and the reason they chose it.

### The conv path: the batch is one GEMM

The first conv implementation was per-sample: im2col one sample's patch
matrix, then run the 4-row `tk__dot4` GEMV kernel over it. That re-streams
the filter matrix K (out_c x kdim) from L2 for **every sample**, and re-reads
the sample's 2.3 MB im2col scratch once per 4-row filter block (16x for a
64-filter layer) — measured 49 GFLOP/s single-thread on the VGG 64-channel
block, ~28% of what the M4's FP units can do.

The whole batch is now treated as **one GEMM**, C (out_c x n·oh·ow) = K · im2col, blocked
BLIS-style (Van Zee & van de Geijn, 2015):

- **A (= K) is packed once per call** into MR-row micro-panels, k-major.
- **B (= im2col patches) is packed panel-by-panel**: NC=256 columns at a
  time (a panel spans batch samples), each panel into NR-column micro-panels.
  The full-batch im2col matrix is never materialized — that stays rejected
  (v0.2.1: n× the footprint); a worker's whole working set is one
  kdim x NC panel (~590 KB at VGG shape).
- An **MR x NR register tile of C** accumulates over the full kdim, then one
  store applies bias + activation, splitting at sample boundaries (C rows are
  only contiguous within a sample).
- **kdim is deliberately not blocked** (no kc loop): target conv shapes keep
  kdim small (576 for a 64-channel 3x3 layer), so one A micro-panel
  (MR·kdim ≈ 18 KB) plus one B micro-panel (kdim·NR ≈ 27 KB) sit inside the
  M4's 128 KB L1d and the register tile accumulates the entire dot product in
  one pass — no partial-C read-modify-write traffic, and bias/activation fold
  into the tile store. A kc loop would buy nothing at these shapes and cost a
  second store variant; revisit only if someone runs 512-channel 7x7 filters
  through this library.
- **Threading is over column panels.** Every output element is accumulated in
  the same k-order by the same kernel regardless of the split, so the conv
  forward is **bit-identical across thread counts** (stronger than the dense
  path's ULP envelope).
- **Only outputs under 16 patches stay on the per-sample path** (a 1x1 output
  fills one of the sixteen lanes of a tile and ran 1.6-2.3x slower). There used
  to be a 2^24-MAC threshold here, placed when the micro-kernel was still
  portable C; the NEON kernel landed right after and the threshold was not
  revisited. Measured over 18 further shapes down to 2K MACs, the GEMM is faster
  single-threaded on all of them but the 1x1 one.
- **Threads get columns, not 256-column panels.** A batch of eight 7x7 outputs is
  392 columns, two panels, so two of ten threads worked. Forward hands out bursts
  of `TK_CONV_PB` micro-panels; backward shrinks its chunk so every thread gets
  the same number.

  | paired medians, µs | T=1 before | T=1 now | T=10 before | T=10 now |
  |---|--:|--:|--:|--:|
  | LeNet C1 forward | 363 | **159** | 129 | **64** |
  | LeNet C1 backward | 1256 | **697** | 317 | **250** |
  | LeNet C3 forward | 431 | **320** | 149 | **121** |
  | LeNet C3 backward | 1045 | **906** | **285** | 325 |
  | 8→16@3x3 14x14 forward | 465 | **339** | 157 | **122** |
  | 32→32@3x3 14x14, batch 1, forward | 81 | **63** | 81 | **36** |

  C3 backward on ten threads is the one bench shape that got slower. Not
  measured on x86.

- **Wide layers split dK by taps.** Splitting columns needs a private dK per
  worker and a sum at the end. That is nothing for a 64-channel layer and
  34 MiB for 384→256@3x3 on ten threads. From 96 taps per thread, workers take
  tap ranges instead and write dK in place; each packs dZ for itself, a T/kdim
  share of the pass. At 384→256 the scratch of one backward call falls from 39
  to 8 MiB and the time by 14%. Below that width columns are faster (up to 18%
  at 144 taps), so both stay.

Measured (M4, VGG 64x32x32 → 64@3x3 batch 16, interleaved medians): forward
24.5 → 17.9 ms single-thread (49 → 67 GFLOP/s), 8.2 → 3.8 ms at 10 threads
(148 → 320 GFLOP/s) — with the portable C micro-kernel alone, before the
explicit NEON kernel.

**The micro-kernel (arm64 NEON, x86-64 AVX2).** The portable tile loop was
then replaced with a BLIS-style outer-product register kernel: on arm64 a
**6x16 f32 tile** — 24 accumulator registers, 4 B loads + 1.5 A loads per k
step feeding 24 *independent* FMAs. Unlike the dot-product kernels there is
no per-accumulator latency chain to split: each accumulator sees one FMA per
k step, so tile width covers the FMA latency-throughput product structurally
(the ops.c dual-chain argument, resolved by shape). On x86-64 the same
kernel is a **6x16 AVX2 tile** (12 YMM accumulators, 2 B loads + 6 A
broadcasts per k), compiled via the per-function target attribute and
runtime-dispatched exactly like the ops.c kernels, portable C fallback
otherwise.

Two flanking costs turned out to matter as much as the kernel:

- **The tile store de-vectorized.** The first store looped elements with a
  per-element `if (Z)` and `tk_act_scalar` switch — ~6 ms of a 16 ms forward
  (the activation-dispatch lesson again, in a two-destination loop).
  Hoisting both out of the element loops (branchless relu/identity bodies,
  scalar switch only for the exotic activations) shrank the store to ~1.5%
  of the pass.
- **Packing B was per-element bounds-checked** (~5.5 ms). Rewritten
  run-based: a micro-panel's columns split into runs sharing (sample, output
  row), so at stride 1 each (c, ky, kx) is one clipped contiguous copy from
  an X row instead of 16 predicated gathers. Pack is now ~25% of the pass;
  profiling (`sample`) puts the kernel itself at ~86% of the core's ~144
  GFLOP/s f32 peak in situ.

Net stage 2 (same shape): forward 17.9 → 12.3 ms single-thread (67 → 98
GFLOP/s), 3.8 → 3.0 ms at 10 threads (320 → 401 GFLOP/s). The 3-channel VGG
stem (kdim = 27) gains more: 2.28 → 0.73 ms serial, 0.58 → 0.22 ms at 10T —
short-kdim GEMMs live and die by pack/store overhead.

**Backward through the same machinery.** Both gradients are GEMMs over the
same packed layouts and the same micro-kernel:
`dK (out_c x kdim) = dZ · im2col^T` and `dcols (kdim x N) = K^T · dZ`
followed by col2im, with `dZ = dY · act'(Z)` computed once into scratch (the
only full-size intermediate — same size as dY, so the whole-batch-im2col
rejection still stands). Race-freedom keeps the v0.2.1 design, mapped onto
the new axes:

- **dK reduces over N** (all batch columns), so N is split into fixed
  JC=256-column chunks, each worker accumulates a private dK partial, and
  partials are reduced after the join — the `tk_linear_backward` pattern.
  Chunk boundaries depend only on the thread count: dK stays
  **bit-reproducible at fixed MANTISSA_THREADS**.
- **dX is split by sample ownership**: overlapping patches of one sample
  scatter into the same dX pixels, so patch-level splitting would race.
  The col2im scatter runs per micro-kernel tile, while the tile is L1-hot —
  no kdim x N dcols matrix is ever materialized. The scatter itself is
  run-based like the pack (patches sharing an output row become contiguous
  clipped adds into one dX row per tap); its first per-element form was
  ~57% of the whole dX phase (`sample` profile).
- db falls out of the dZ pass with per-worker partials.

Measured (M4, VGG 64-channel block): backward 53.9 → 31.6 ms single-thread
(45 → 77 GFLOP/s), 15.0 → 8.5 ms at 10 threads (161 → 284 GFLOP/s) —
backward now runs at ~78% of the forward's GFLOP/s serial (it was ~2x slower
per FLOP before). Two honest deltas vs the old path: the GEMM backward no
longer skips dead-relu patches (the old path's `g == 0` shortcut — dense
compute is still 1.7x faster than the sparse shortcut at these shapes), and
dX's reduction order over out_c is the kernel's tile order (ULP-level
differences, same envelope as the forward's documented reduction-order
caveat; the finite-difference and numpy cross-checks are the contract).

**Forward columns come from a shared counter**, 64 at a time (`TK_CONV_PB` panels),
instead of in ten equal shares that made the fast cores wait. An output does not
depend on who computed it, so the bits hold. Layers take 0.76 to 0.97 of the time;
the coarser 128 and 256 columns were as good on large batches but up to 1.8× slower
on a batch of one.

**Backward runs in one wake-up.** The three passes (dZ, dK, dX) used to be three
jobs with a join after each. For batches of eight or more the batch is now cut into
16 groups of samples; whoever takes a group runs all three passes on it. `dK` and
`db` are summed per group and then over the groups in order, so they are
the same for two threads and for ten (one thread adds everything in a single pass,
up to 5e-7 away), and dZ needs scratch for one group per thread
instead of the whole batch. Against that stand 15 private copies of `dK` instead of
nine, which is why layers with many taps (≥ 96 per thread) keep the older split.
Layers take 0.67 to 0.93 of the time, LeNet training 0.84, the denoising
auto-encoder 0.83. Rounding in `dK` and `db` moves by up to 4e-7 of the largest
entry; `dX` is bit-identical.

Summing the bias gradient in eight lanes looked good while there were three passes
(0.80 on LeNet's first layer) and gained nothing after this change, so it stayed out.

**One output channel skips the packing.** An auto-encoder's last layer writes one
channel, so most of every tile is empty and laying out patches costs more than the
convolution. There each tap adds a scaled, shifted input row to the output row,
border pixels apart; `dX` is the same with rows and taps mirrored, and `dK` is a dot
product per tap. Forward keeps the GEMM's order of taps and its bits. 16→1 at 28×28
takes 0.43 of the time forward and 0.48 backward, the denoising auto-encoder trains
in 0.84. With two channels it was 0.80 to 1.03, so the limit is one.

### Activation dispatch: switch beats a function pointer

Intuition says an indirect `function pointer` avoids the cost of a `switch`.
The benchmark says otherwise: applying an activation element-wise, the inline
`switch` runs ~7× faster than a resolved pointer for `relu` on Apple Silicon
(the x86 CI runner shows ≤1.2× — the branch-predictor/vectorization economics
are platform-dependent). Reason — the
`switch` body inlines and the loop **vectorizes**; an indirect call per element
is opaque to the vectorizer and pays call overhead each iteration. So
`tk_activate` uses the `switch`, and `tk_act_resolve()` (the pointer table) is
kept only for genuinely pluggable dispatch (e.g. a caller-supplied activation).
A dispatch mechanism is only "faster" if you measure it in the loop it runs in.

### Our own exp and tanh

`tanhf` and `expf` are library calls, and a loop around a call does not vectorize: 3 ns
per element. Once the matrix product was fast, tanh was over a third of a recurrent
network's training time. `activations.h` now computes both the textbook way: split
off a power of two, take a degree-7 polynomial for `e^r - 1` on what is left, and for
tanh use `(e^2x - 1) / (e^2x + 1)`, which keeps its digits near zero. The compiler
vectorizes it on any target: 0.4 ns per element on an M4.

Accuracy against float64, over every third float: tanh within 2.4 ulp (`tanhf`: 0.8),
sigmoid within 2.5 ulp, the same as with `expf`. `make testedge` checks a sample of
them. Results of networks with tanh, sigmoid, gelu or a softmax change in the last
digits.

Inlined into the scalar loops of the dense backward pass, the new arithmetic made
*relu* layers 25-35% slower, by taking registers. The curved slopes are therefore a
separate function there.

### The optimizer's memory: Adam's averages in bfloat16

Adam keeps two averages per weight. In bfloat16 they take as much memory as the weights and
not twice as much. The average of squares falls by a thousandth per step, which is less than
half a bf16 digit, so rounded to nearest it would stay where it is. It is rounded
stochastically instead (Gupta et al., 2015). M4, training:

| | peak RSS, MiB | time |
|---|---|:-:|
| small AlexNet, batch 32 | 212 → 185 | 0.98 |
| VGG-11 on 32×32, batch 64 | 206 → 185 | 0.99 |
| GRU, 512 units | 120 → 114 | 0.99 |
| flat MNIST MLP | 41.9 → 41.7 | 1.04 |

Final quality against float32 averages, difference ± standard error: covertype +0.03 ± 0.12
points (24 seeds, 30 epochs), flat MNIST +0.02 ± 0.07 (24, 30), LeNet-5 −0.05 ± 0.07 (18, 25),
Mini-VGG on CIFAR-10 +0.28 ± 0.55 (18, 6), RNN and GRU 0.000 ± 0.002 nats. After 5 epochs
LeNet-5 was 0.28 ± 0.11 behind and flat MNIST 0.16 ± 0.06 ahead. Small layers save nothing and
lose the 4%, so mantissa-nn uses it from 131,072 weights on.

### Reading the vectorizer report

`make vecreport` compiles every kernel at every storage dtype with
`-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize` and
`-Rpass-analysis=loop-vectorize`, and prints vectorized/refused counts per
file per dtype. It replaces guessing about which loops are hot-but-scalar.

**The counts are not a score to minimize, and this is the main thing to know
before reading them.** Three quarters of the "loop not vectorized" remarks are
loops that *should* refuse:

- **Hand-written NEON intrinsic loops.** `TK__LD4`-based kernels are already
  vector code; the vectorizer reports "loop control flow is not understood" or
  "instruction cannot be vectorized" on them because there is nothing left for
  it to do. This is why fp4 reads 0 vectorized / 29 refused and float32 reads
  15/7 — fp4's read is a hand-written pair of `TBL` lookups and float32's is a
  plain `vld1q_f32` the compiler is free to re-derive. **Lower is not worse.**
- **`-funroll-loops` scalar tails.** Every `for (; i + 8 <= n; i += 8)` block
  leaves a remainder loop, and the horizontal reduction that closes a
  four-accumulator dot is scalar by construction. Both get their own remark.
- **`memset`/`memcpy`/conversion calls** the vectorizer sees as opaque
  ("call instruction cannot be vectorized") — the packing and zero-fill loops
  in `conv.c`, and `tk_q` on the f32 ladder.

**A static instruction mix is not a measurement either.** Counting
`fmla.4s` against scalar `fadd s` per symbol looked alarming — `_gemv_range`
reads 20% vector by static count — but the scalar instructions are almost all
in unrolled tails and horizontal reductions executed O(1) times per row, while
the vector instructions sit in the inner loop executed n/8 times. Static
counts weight those equally, so the ratio says nothing about the kernel that
runs. Two false leads came out of it before the loops were read: `_tk_dot`'s
25 `fmul.4s` against 102 scalar `fadd s`, and a "runtime pointer checks
needed" refusal at the `wr[j] += a * x[j]` update in `tk_perceptron_epoch_f32`
whose two pointers are **already** `restrict`-qualified. Neither is a defect.

`llvm-mca` would be the right tool for the port-pressure and spill question
and is **not available** — Apple's toolchain does not ship it, and the
Homebrew build reachable on this machine is x86_64, so it would model the
wrong core. That half of the investigation is open, not done.

What the report does say, after the noise is subtracted:

- **tekin32 is the only storage format with neither a vector loader nor a
  vectorized fallback** — 0 vectorized / 43 refused in `ops.c`, against
  tekin8's 17/11. `TK__LD4` covers float32, bfloat16, tekin8, fp4 and fp16;
  e5m2 is absent deliberately (its explicit NEON read measured 0.85-0.87×,
  below), but tekin32 was simply never tried.
- **`conv_fwd_direct`'s reduction refuses on FP reassociation**, and its
  per-tap `if (ix < 0 || ix >= in_w) continue;` bounds test sits in the
  innermost loop where the batched path hoists it (the `interior` predicate).
  **Not a target, on inspection:** that function runs only when the `cols`
  scratch `malloc` fails, and it is the reference the conv tests cross-check
  against. It is an out-of-memory fallback whose value is being obviously
  correct, so the bounds test stays where it is easiest to read.
- **`tk_loss`'s BCE reduction** refuses for the same reassociation reason.
  Also not worth taking: it is O(outputs) against the GEMM's
  O(outputs x inputs), and allowing the reassociation would change results —
  a numerics decision, not a free win.
- **The maxpool backward scatter** (`dxp[ap[i]] += dyp[i]`) refuses with
  "cannot identify array bounds". A genuine scatter through an argmax index,
  not a vectorization candidate at all.

So the report's yield was **one** actionable item out of four flagged sites,
and three sites that are correctly the way they are. That is a reasonable
return for a compile-only sweep, and worth writing down in both directions:
the value of the report is as much in closing off the three as in finding the
one.

### Measuring an A/B on this machine

Three traps that cost real time, recorded because anyone benchmarking this repo
will hit them. They are about the harness and the host, not about any kernel.

**Use the GFLOP/s fields, not the `ms` fields, for anything under 5%.** The
benchmark prints both, and the `ms` figures are printed to three decimals —
which at GEMV's ~0.061 ms and GEMM's ~0.021 ms is **two significant figures**.
One unit in the last place is therefore 1.6% for GEMV and roughly 5% for GEMM,
so a paired ratio built from `ms` snaps onto exactly 1.0000 with a degenerate
confidence interval and reports "no difference" whatever the truth is. The
GFLOP/s fields carry 4-5 significant figures and are the ones to parse.

**The noise floor is a property of how settled the machine is, not of the
machine.** Measured, not asserted: with one sibling job at 768% CPU (load
average 13.9) nothing was resolvable at all, and that sibling's *own* A/A
control drifted from ±20% early in its run to ±3% late, as thermals and DVFS
settled. Waiting 690 s for the machine to drain was the difference between an
unusable and a usable campaign. Two practical consequences: take the A/A
control **in the same session and the same threading regime** as the comparison
it gates, and treat a wide A/A as "come back later" rather than as the floor.

**Multithreaded GEMV is close to unmeasurable here.** Within a single 40-round
campaign the *baseline* arm's absolute throughput wandered **281%** — 42 to 160
GFLOP/s — with individual round ratios as extreme as 0.302 and 5.13. Paired,
randomised, median-of-ratio survived that intact; any unpaired comparison of
absolute numbers would have been noise dressed as a finding. This is the
concrete version of the warning that two measurements taken at different
moments compare two different machines.

### Optimizations measured and rejected

- **Rounding fp4 weights for the inputs they will get** (GPTQ; Frantar et al., 2023,
  arXiv:2210.17323) — five seeds, loss of accuracy against float32, rows scaled: covertype
  1.3 → 0.8 points, higgsml 0.2 → none, flat MNIST 0.22 → 0.18, the last two within the
  noise. Preparing a layer of 4096 inputs took 914 MiB more and 1.4 s instead of 22 ms.
- **The best scale for each narrow row**, tried one by one, instead of the one from its
  largest weight — 0.5% less error at most, 7 to 15 times the time.
- **Stochastic rounding as the default for training tekin8** — a demo network gets from 56%
  to 86%, but a step takes 19% longer, and bfloat16 and fp16 gain nothing. It stays a switch.
- **A rational tanh** in place of the exponential one — RNN training 0.96 of the time, error
  2.2 → 4.7 ulp.
- **tanh on the matrix unit, and predicting on one thread** — slower.

- **Pooling other windows a tap at a time** (loop over the window outside, over
  the output row inside, so that the row vectorizes the way 2x2/2 does) — 4-7x
  *slower* than one scalar loop per window on seven shapes from 2x2/1 to 7x7/7.
  Also rejected there: testing for nan inside the window loop (a branch per
  value, up to 7x slower) and compiling a separate nan-free copy of the loop
  (1.07-1.27x against 1.02-1.17x for passing a flag). A plain per-plane scan
  shipped instead.
- **Dense layers through the conv tile kernel** (a 1×1 convolution) — 2.2 to 4.3x
  slower at batch 32, break-even at batch 1024. The conv path packs both operands
  on every call, and a dense layer's are already contiguous. Two samples per pass
  over unpacked rows gave 1.2 to 1.4x instead.
- **Bias gradient out of the weight gradient's product.** The rows of `dZ` pass through the
  unit there anyway, and adding them up on the way made RNN training 2 to 4% faster. Then
  the loop that had done it before learned to add four vectors at once, and the gain was
  gone (1.00 on three models).
- **Leftover rows through the 4-row kernel for packed fp4** — 1.2x slower at ten
  outputs; unpacking four rows costs more than one or two single-row dots.

Several textbook optimizations were tried and dropped because the measurement
disagreed with the theory. Recorded here so they are not re-attempted.

- **Software prefetch** (`__builtin_prefetch`) in the GEMV loop — **0.55× (≈2×
  slower)**. GEMV streams weights sequentially, the case hardware prefetchers
  handle perfectly; manual prefetch only adds instructions and competes with the
  hardware unit.
- **Cache-line padding of the per-thread `dx` partials** to defeat false
  sharing — a ~1.6× win in an *isolated* contention microbenchmark, but **~10%
  slower in the real backward** across three variants (aligned+memset, and
  calloc with an aligned base). In the real kernel the boundary false-sharing is
  masked by the per-element weight read + FMA, while the padding adds allocation
  overhead. Kept the plain contiguous buffer.
- **IFUNC dispatch** for the SIMD kernel — rejected on portability: `ifunc` is an
  ELF feature and does not exist on macOS/Mach-O (a development and release
  target). The `__builtin_cpu_supports` check it would replace is a cached,
  perfectly-predicted invariant branch (~0 cost), so there was nothing to win.
- **Stack (VLA) scratch instead of `malloc`** in the f32 binding path —
  measured **~60% slower** (large fixed stack frame + a runtime-typed pointer
  hurt codegen), and that path is quantization-bound, not allocator-bound.
- **Manual branchless `dropout`/L1-sign and loop unswitching** — no change:
  `-O3` already emits `csel`/`cmov` for the data-dependent selects and hoists the
  loop-invariant branches.
- **fp4 two-per-byte packing on the flat path** — halves the weight bytes and
  measures **0.89-0.91× out of cache, ~0.93× in cache**, never winning at 1, 4,
  16 or 64 MB. An earlier prototype had measured 1.32× *for the packed arm
  against the scalar table read*; that advantage disappeared once the unpacked
  read was vectorized through `TBL`. Not done on the flat path, where it would
  touch ~200 indexing sites for a loss. It **is** done on the block-scaled path,
  where MXFP4 requires it — see below.

- **Explicit NEON read for E5M2** — **0.85-0.87× (13-15% slower)**: GEMV
  31.13 → 26.48 GFLOP/s, GEMM batch=64 41.24 → 35.90 (M4, 2048×2048). The
  vectorized read was bit-exact — all 256 patterns in all four lanes, inf and
  the three nan payloads included — so this was a pure throughput loss. E5M2's
  scalar read is a single load from a 1 KB table that stays resident in L1;
  reproducing it arithmetically costs ~10 instructions per four values (widen
  twice, four mask/shift pairs, or, multiply, and a compare-plus-select for the
  exponent-all-ones lanes, which the scaled form otherwise maps to a finite
  2^16). This is the same boundary as the scalar finding above — a table wins
  for E5M2 and loses for tekin8 — and it holds after vectorizing: tekin8's read
  is arithmetic either way, so NEON helps it (1.34-1.49×), while E5M2 is already
  one load and cannot be beaten by arithmetic. Note that being table-backed is
  not on its own the deciding factor: fp4 is table-backed too and its vectorized
  read *wins* (~1.17×), because its sixteen entries fit what TBL indexes while
  E5M2's 256 do not. What loses is reconstructing a table lookup with
  arithmetic, not vectorizing a small table.

  **tekin32 is the same rule's clearest case, and the largest win of the set at
  1.87×/1.91×** (GEMV 10.66 → 19.72 GFLOP/s, batch GEMM 11.65 → 22.20, 22
  paired runs against a ±1.3% A/A floor). At 32 bits wide there is no table
  option at all — 2^32 entries — so its scalar read is unavoidably arithmetic
  *plus branches*: a subnormal case, an inf/nan case, and a carry test on the
  round-half-to-even tie. That is precisely the "arithmetic beats a table when
  the arithmetic vectorizes" side of the rule, with the extra headroom that it
  was starting from branches rather than from a clean scalar multiply. Its
  vector form needs no reassembly for the normal case: leaving tekin32's
  exponent in the float32 exponent field and correcting the bias with one exact
  multiply by 2^64 is the same trick as tekin8's 2^247, and adding the mantissa
  to the exponent field instead of or-ing it lets the tie carry increment the
  exponent for free. Only subnormals and inf/nan need selects.

  Two things fell out of measuring it that are worth keeping. The vectorized
  read is bit-identical over **all 2^32 encodings**, not a sample — the domain
  is small enough to sweep exhaustively, which is the strongest form of the
  bit-exactness argument used elsewhere in this file. And the 4-row kernel's
  results *change* while `tk_dot`'s do not (`TK__LD4` only feeds the 4-row
  path), because 4 lanes × 2 chains is a different reduction order from 4
  scalar accumulators. It is the **more accurate** order: against a float64
  reference over 64×2048, worst relative error 3.30e-04 → 1.80e-04 and mean
  2.18e-06 → 1.53e-06, a shallower summation tree. Reduction-order changes in
  this library are not automatically losses and are worth scoring rather than
  assuming.
- **Explicit NEON for the backward pass** — **~40% slower** for the `dx`
  reduction than the compiler's auto-vectorized scalar loop. Backward is
  store-bandwidth bound (it writes `dW`, 4×params bytes), so hand-vectorizing the
  arithmetic wins nothing and the extra shuffle/reduce instructions cost. Kept the
  scalar loop the compiler already vectorizes.
- **Depth-16 (four accumulator chains per row)** in the NEON GEMV — no gain
  over depth-8 (56.5 vs 56.3 GFLOP/s): two chains already cover the FMA
  latency-throughput product; more only burns registers.
- **Single-chain BFMLALB/T** (the naive form: both instructions accumulating
  into one register) — no gain over widen+FMA (~37 vs ~35 GFLOP/s): the two
  BFMLALs form one serial dependency chain, so it is latency-bound exactly like
  a depth-4 loop. The instruction only pays with split even/odd accumulator
  chains (see the kernel section above).
- **Sharing one range function between the f32 serial and pooled paths** (the
  clean refactor, and exactly how the narrow path is structured) — **~40%
  slower serial** (bf16 3.5 → 2.5 GFLOP/s). Passing the serial branch's
  `W`/`x`/`y` into an external pool worker from the same function makes the
  pointers *escape*, defeating no-alias analysis and de-vectorizing the serial
  quantization loop. The narrow path is immune only because it uses the
  hand-written NEON/AVX2 kernel rather than the auto-vectorizer. Fix shipped:
  the pristine serial loop lives in its own pool-free function and a thin
  wrapper dispatches — isolation wins over elegance.
- **Non-temporal (streaming) stores for `dW`** in the backward pass — the
  theory says a write-only 16 MB gradient stream should bypass the cache; the
  consumer analysis says the opposite: in the real training loop `tk_sgd_step`
  reads `dW` immediately after `tk_linear_backward`, so evicting it buys a DRAM
  round-trip. Measured (arm64 `stnp` via inline asm — clang silently drops
  `__builtin_nontemporal_store`'s hint on a single q register — against a
  shape-identical `stp` control, interleaved medians): **38% slower** on the
  backward alone (M4's LLC absorbs the write stream that NT forces out) and no
  better chained with the SGD consumer. A cautionary footnote: the first cold,
  non-interleaved run showed NT "faster" — DVFS lying exactly as the benchmark
  header warns.
- **Software-pipelining `tk_train_step_f32`** (fusing row *o*'s SGD update with
  row *o+1*'s forward dot so the store and load streams overlap) — **+6% measured
  (0.994 → 0.935 ms/pass), rejected on numerics**. The W-traffic theory was
  already void: a 8 KB row is L1-resident between its dot and its update, so
  DRAM traffic is 1R+1W either way and the win is only ILP overlap. The
  disqualifier: per-row *source* order can be preserved exactly, but the
  baseline's rounding on this path is not a function of source order —
  `-O3 -funroll-loops -ffp-contract=fast` contracts the same `s += w*x` into
  `fmla` in the 4-wide loop, *unfused* `fmul`+`fadd` in the 16-wide unrolled
  block, and `fmadd` in the scalar tail, and the fused loop shifts which
  variant runs for which `in_dim` (observed: 1-ULP `dz` divergence at
  `in_dim % 4 == 3`, bit-identical at 1024/2048). Any restructuring of this
  function moves weight trajectories at *some* shape; +6% does not buy that.
- **Spin-wait in the thread pool** instead of the condvar barrier — declined:
  it would burn CPU on idle workers, which directly contradicts the
  low-footprint / millions-of-small-calls goal (small layers stay serial and the
  pool sits idle most of the time). The condvar's wake latency is negligible
  against the per-GEMV work above the threshold.
- **Dynamic atomic-counter chunking** in the pool (fixed-grain chunks handed out
  from a shared `atomic_int` so fast P-cores drain more than slow E-cores) —
  measured a real but *narrow* win and dropped. At T=10 on the M4 it recovered
  the E-core straggler loss on large layers (2048²/4096²: ~6–10% over the static
  split, best grain ~256 rows: +25%), but (a) it *regressed* small layers ~5–15%
  (atomic contention + finer dispatch), (b) the auto-grain the pool can pick
  blindly (~8 chunks/thread) captured only part of the win — the peak needs
  size-dependent tuning, (c) it breaks the documented **fixed-thread-count
  bit-reproducibility** of the backward `dx` reduction: each worker's private
  partial would sum a race-dependent set of rows, so `dx` would vary run-to-run
  even at pinned `MANTISSA_THREADS`. Decisively, its best case (T=10, ~150
  GFLOP/s) is still *below* simply running the static split at T=4 (~189): the
  real lever for the P+E asymmetry is the thread count (see the scaling curve
  above), not a cleverer load balancer. Static equal chunks stay.
- **Per-dtype `TK_MT_MIN_WORK`** instead of one constant — swept and rejected in
  favor of the single conservative `1<<18`. The break-even where threading beats
  serial tracks the per-element cost: the fast SIMD dtypes (f32/fp16/bf16) break
  even *near* the current threshold at T=10 (the ~19 µs dispatch ≈ a 512² serial
  GEMV), while the slow portable-path dtypes (tekin8/e5m2/fp4, ~10× the per-
  element cost) break even at smaller layers but have large absolute runtimes
  regardless. One constant is therefore correct for the fast common case and
  merely *conservative* — never harmful — for the slow types; a dtype-varying
  threshold adds a moving constant across three consumers (`ops.c` ×2,
  `backprop.c`) for no common-case gain. Honesty over cleverness.
- **Row padding for the SIMD tail at odd `in_dim`** (pad each weight row to a
  multiple of the vector width so the kernel never runs a scalar tail) — the
  tail is not the cost, so this was dropped. bf16/fp16 GEMV at `in_dim` = 2049 /
  2050 / 2055 is within noise (±1–3%) of the aligned 2048/2056. float32 *does*
  show a real ~7–10% penalty at those widths, but it is **row-stride**-driven,
  not scalar-tail-driven: adding a 4-wide NEON tail step to the kernel did not
  help, and even `in_dim` = 2049 (a one-element tail) regresses — the penalty is
  the odd row stride mis-aligning the 4-row-blocked `vld1q_f32` loads and
  crossing cache lines. The only remedy is caller-side padded row *stride*, which
  the library cannot impose without copying the whole caller-owned `W` each call
  (far more than the 7% saved), it bites only float32 (not the narrow-storage
  headline), and it vanishes once the layer is DRAM-bandwidth bound. Callers who
  hit it can pad the stride themselves: the public API already accepts a padded
  `in_dim` with zeroed tail columns and returns bit-consistent results (verified
  in `bench/bench_layout.c`). `make benchlayout` reproduces the tail, padding,
  alignment, and cache-residency sweeps.
- **A caller-owned scratch context** (`tk_ctx`) to eliminate `tk_linear_forward_f32`'s
  per-call `malloc(xq)` and `tk_linear_backward`'s per-call `calloc` of the
  dx-partials — the churn is real (a `tk_linear_forward_f32` inference loop
  allocates once per call: 16,217 allocations over a 16k-call run, cut to 211 by
  the context) but the *time* is not. The `xq` malloc is 12–25 ns; against the
  call it rides on that is **~5% at a toy 16×16 layer and 0.5–4% at 64–256**
  (interleaved medians, M4, serial). The dx-partials `calloc` only fires above
  the multithreading work threshold (`out_dim·in_dim ≥ 2^18`), where each
  backward call is ~250 µs and a 20 KB `calloc` is <1%. Meanwhile the real
  inference win — holding weights **resident narrow** so the forward skips
  re-quantizing every weight *and* runs the SIMD kernel instead of the scalar
  f32 loop — is **6–35× faster** (`tk_quantize` once + `tk_linear_forward`,
  already shipped) and strictly dominates removing the malloc. A per-call scratch
  buffer is not worth a new lifetime-managed, non-thread-safe API surface for a
  sub-5% gain on a path the resident-narrow route already replaces. (The Python
  binding exposes that route as `Mantissa.prepare()` / `Prepared`.)

- **8x12 conv micro-kernel tile** (vs the shipped 6x16; both 24 NEON
  accumulators) — the *order of optimizations changed the winner*, so both
  measurements are recorded. Against the per-element pack, 8x12 won (16.5 vs
  18.2 ms, VGG64 block 1T): its 3-vector B row is cheaper to feed from a
  12-wide pack. After the run-based pack rewrite, 6x16 wins (12.0–12.6 vs
  13.2–13.6 ms 1T; 2.8–3.5 vs 3.3–3.9 ms 10T, interleaved pairs): NR=16
  makes fewer micro-panels (less pack bookkeeping), divides the common ow=32
  so pack runs stay whole, and streams less A per FLOP. 8x12 stays buildable
  under `TK_CONV_TILE_8X12` for re-measurement.
- **k-unrolling the conv micro-kernel x2** — no change (16.42 vs 16.46 ms,
  interleaved): 24 independent accumulators already saturate the FMA pipes,
  so the loop overhead it removes was hidden anyway.
- **dK reduction-chunk width JC other than 256** — swept 128/256/512 (VGG
  64-channel block, 1T and 10T backward, two interleaved rounds): all within
  the run-to-run noise band (1T 31.0–34.5 ms with no consistent ordering;
  10T likewise). The chunk only bounds the per-worker pack scratch and the
  partial-accumulate cadence, neither of which is the bottleneck. 256 kept
  for symmetry with NC.
- **Conv B-panel width NC other than 256** — swept 128/256/512 on the VGG
  64-channel block (M4, interleaved, two rounds). NC=512 is ~2% faster
  single-thread (17.4 vs 17.7/17.9 ms) but 10–15% *slower* at 10 threads
  (4.2–4.8 vs 3.7–3.8 ms): ten workers' 1.2 MB panels start fighting for the
  shared L2. NC=128 loses ~10% single-thread (19.7–19.8 ms; A-panel sweeps
  amortize the pack less) and matches 256 threaded. 256 is the only width
  good at both thread counts.

- **Hardware fp16 conversion for the WRITE path** (`__fp16` on arm64,
  `_mm256_cvtps_ph` on x86 — both suggested by `dtypes.c`'s own comment) —
  faster, and **rejected on numerics**. The reference rounds ties *away from
  zero* (`lroundf`); the hardware convert rounds ties *to even*. Swept over all
  2^32 patterns: they differ on **16,776,192 inputs (0.39%)**, first at
  `0x33000000`. Adopting it would move every fp16 weight trajectory, so it is a
  numerics decision and not an optimization. The shipped inline writer is a
  hand-written bit-arithmetic reproduction of the *reference's* rounding
  instead — bit-identical over all 2^32 patterns.
- **Inlining the bf16 write path** alongside fp16/tekin8 — no gain, so not
  shipped. bf16's converter was already branchless bit arithmetic with no libm
  call to hoist; the float32 ladder measured 1.007x against a 1.049x A/A noise
  band. The two formats that *did* pay (fp16, tekin8) had `frexpf`/`lroundf`
  bodies behind a call boundary that blocked vectorization outright.
- **`memcpy` fast path for the unclipped runs in `convg_pack_run`** — bit-identical,
  and ~1% at the VGG64 shape (13.13 → 13.00 ms 1T), i.e. nothing. Consistent with
  the phase split below: the whole non-kernel remainder is ~19% of the forward and
  the copy loop inside it was already fine.
- **Hoisting the col2im tap decode in `convb_dx_worker`** — real, consistent,
  correctly signed, and **too small to ship**: four runs at 25 reps gave
  −0.9/−0.9/−0.6/−0.4% of the backward (≈−0.4% of `bench_conv_ser`), against a
  forward column moving ±1.6% as that run's own noise calibration. The scatter's
  ~1/3-of-backward cost is the 9.4M float read-modify-writes into `dX`, not the
  ~2.4M integer divisions it removes. Bit-identical; patch kept for the record.
- **Eliminating the 4 MB `dZ` intermediate** on the conv backward (recomputing
  `dy·act'(z)` on the fly) — the largest single allocation on that path, ~33% of
  its scratch, and the implementation is correct with bit-identical output. Still
  withdrawn: every timing run put it on the wrong side, and three controls
  localise why — reading a different single array is free, reading the same array
  twice plus the select is free, reading *two distinct* 4 MB arrays is not. It is
  the **stream count**: the dX pass sweeps 64 rows 4 KB apart in 64-byte bites and
  doubling that thrashes the prefetcher. Revisit only with a blocked recompute.
- **Shrinking worker thread stacks** (512 KiB → 128/64 KiB, 9 workers) to reclaim
  nominally 4 MiB — measured **zero** RSS effect. macOS faults stacks lazily and
  the worker frames are shallow, so those pages were never resident. Same result
  from `madvise(MADV_FREE)` before `free()`: no measurable benefit.
- **`TK_CONV_JC` 256 → 128 as a *memory* lever** — the earlier sweep rejected
  changing JC on time grounds, and re-examining it for footprint did find a real
  −3.1 MB on pristine. Still not taken: the pack-burst change subsumes most of it
  (it replaces the `npad·JC` term with `PB·NR·JC`, leaving ~650 KiB), and JC moves
  `dK`'s reduction-chunk boundaries, so `dK` stops being bit-identical (~3.3e-7
  relative, single-ULP scale — inside the documented reduction-order envelope, but
  not free). A smaller saving for a numerics change is the wrong trade.
- **`mmap`/`munmap` instead of `malloc` for the big conv GEMM scratch** — a real
  and repeatable −3.3 MB, but the timing came out +9.8% on one run and −12.4% on
  another. Unresolved rather than rejected; needs a quiet machine.

- **A lookup table for the tekin8 (E4M3) read** — the trick that won for fp4 and
  e5m2, and it **loses** here: mostly inconclusive on the forward and **1.6x
  slower on the dense backward** (wall 1.597 [1.410, 1.698], CPU 1.729, against
  an A/A control that was inconclusive throughout). The rule that falls out of
  the three measurements is worth stating, because it decides which converter
  each format should get:

  > A table beats a *branch*. Arithmetic beats a *table* when the arithmetic
  > vectorizes.

  fp4 and e5m2 had branchy converters (subnormal case, and for e5m2 an inf/nan
  case too) that could not vectorize at all, so replacing them with one load was
  a pure win — 1.4-2.0x and 1.8-2.4x. tekin8's converter is now branchless
  arithmetic that the compiler *does* vectorize, and the backward is
  auto-vectorized and store-bandwidth bound, so swapping arithmetic for a
  per-element table load de-vectorizes the loop and costs more than it saves.
  Keep the multiply for E4M3, keep the table for E2M1 and E5M2.

Two suggestions were already in place: `dW`/`dx` are computed in one pass over
the weights (no double read), and small layers skip the thread pool via a work
threshold.

- **Flushing denormals to zero via `FPCR.FZ` (FZ/DAZ)** — **there is no
  denormal penalty to flush.** `FPCR.FZ` is writable from user space on this
  M4, and the same NEON FMA loop over all-normal against all-subnormal data
  measures, min of 25 interleaved passes:

  | | time | vs normals |
  | --- | --- | --- |
  | FZ=0, normals | 0.0284 s | baseline |
  | FZ=0, subnormals | 0.0281 s | 0.991× |
  | FZ=1, normals | 0.0285 s | 1.003× |
  | FZ=1, subnormals | 0.0282 s | 0.992× |

  The FZ=1-on-normals cell is the control — flushing cannot help data with no
  subnormals in it — and at 1.003× it puts resolution near ±1%, inside which
  every other cell sits. Apple Silicon handles subnormals in hardware without
  trapping, so the latency-spike premise the suggestion rests on is
  x86-flavoured and does not transfer.

  **Worth recording how this nearly went wrong.** An earlier run of the same
  harness, taken while two other measurement jobs were on the machine, reported
  subnormals at **1.073×** and would have justified shipping an opt-in flag for
  a 7% win that does not exist. The tell was in the control: it read 0.955×,
  and a number that says flushing speeds up data containing no subnormals is a
  statement about the machine, not the flag. Same lesson as the paired-timing
  entries above, in the opposite direction — contention manufactures penalties
  as readily as it manufactures wins.

  Two further reasons not to revisit it: the narrow-format loaders decode
  subnormal *encodings* into normal float32 values (tekin32's subnormal path
  yields `m · 2^-86`, tekin8's ~`2^-9`, fp4's 0.5), so the kernels barely see a
  float32 subnormal in the first place — bfloat16's `e == 0` encodings are the
  one exception, and weights at 1e-40 mean training has already collapsed. And
  flushing changes results, in a library whose entire argument is numerics.
- **Narrow storage for conv** — the top item on this project's own list and on
  two outside reviews', all three of which scoped it as *porting the existing
  narrow-read machinery from `ops.c`*, on the reasoning that `ops.c` already
  has `TK__LD4`, the TBL loaders and all seven dtypes while `conv.c` is the one
  file still hard-wired to float32. **The premise is wrong, and it changes the
  estimate.** Counted with `grep -ow float src/conv.c | wc -l`: `conv.c`
  contains **331** whole-word occurrences of `float` and **zero** of
  `tk_scalar_t`, `TK_TO_FLOAT` or `TK_FROM_FLOAT` — it shares nothing at all
  with the narrow path. (Quote that command, not `grep -c`, which counts
  matching *lines* — 281 — nor a bare `grep -o`, which reaches 352 by also
  matching inside `float32`.) So the work is a numerics rewrite, not a port,
  and it has three parts:

  1. **Extract the loaders into a shared internal header — DONE**, as
     `src/internal/dtype_load.h`. They had been `static inline` inside `ops.c`,
     which in C means reachable from exactly one translation unit: that is why
     `conv.c` could not use them and why `tests/test_simd.c` had to
     `#include "../src/ops.c"` wholesale. Verified behaviour-neutral — `ops.o`
     is byte-identical at all seven dtypes.
  2. **Thread a storage type through the conv driver, both packers and the
     micro-kernels.** Not done, and the bulk of the effort, across those 331
     sites.
  3. **The public API: decided — parallel `tk_scalar_t` entry points beside the
     existing `_f32` ones**, e.g. `tk_conv2d_forward` next to
     `tk_conv2d_forward_f32`. Additive, so nothing breaks; it adds no
     object-lifetime concept to a library that has none; and it is the ordinary
     C numeric-library convention, the same split BLAS makes between `sgemm`
     and `dgemm`. It still gets the narrow-once-at-load property, because the
     *caller* narrows once and hands over narrow pointers. A prepare/pack
     handle can be layered on top later for the statically-packed-weights item
     without breaking anything.

     An opaque prepare-once handle was considered first and rejected. Its main
     argument was that it would follow an existing
     `prepare_blocked`/`PreparedBlocked` precedent — **and that precedent does
     not exist in the C library.** `src/` and `include/` contain no
     `prepare`/`prepared` symbol whatsoever; what exists is
     `tk_quantize_blocked` and `tk_linear_forward_blocked`, neither returning a
     handle, and the packers that do exist (`convg_pack_A`, `convg_pack_run`,
     `convg_pack_B`, `convb_pack_dzT`, `convb_pack_colsT`, `convb_pack_Kt`) are
     per-call `static void` internals taking `const float *restrict`. The
     `prepare`/`Prepared` pattern lives only in the **Python binding**. So that
     option meant inventing a lifetime-managed handle API rather than following
     one — a materially worse trade than it appeared.

  **Why part 2 is deferred, and the honest reason to do it later.** The payoff
  is *not* performance. It is product consistency: mantissa presents itself as
  a low-precision engine, yet a CNN built at `TK_DTYPE=4` silently gets 1-byte
  dense weights and 4-byte conv weights, because conv ignores the storage type
  altogether. That inconsistency is the reason to fix it. The memory saving is
  real in principle but should be claimed cautiously — the closest prior
  prediction, −21% peak RSS on the CNN figures, **failed to materialize**,
  because interpreter and data dominated the footprint. So: high effort, a
  memory win of unproven size, and a genuine consistency argument. Worth a day
  eventually, with that expectation set rather than a performance one.
- **Hyper-fusion: folding max-pooling into the conv tile store** — rejected on
  tile geometry, which is decidable by reading the packer and needs no
  measurement. The mechanism exists (bias and activation already fold into the
  tile store), and the usual caveat attached to the idea is that the pool
  window must align with the tile. It cannot here. A GEMM column is output
  pixel *(sample, patch)*, and `convg_pack_panel` splits a micro-panel's
  columns into runs that share *one output row* — so the `NR = 16` columns a
  tile covers lie along a single row of the output. A 2×2 pool window needs
  rows `oy` and `oy+1`, which are `ow` columns apart. The window therefore
  straddles two different micro-panels whenever `ow > NR`, i.e. at every shape
  this library targets (LeNet's 28/14, VGG's 32/64, ImageNet's 224). Fusing
  would also have to emit the `argmax` the backward pass needs, which the tile
  store has no cheap row/column context for. Pooling stays a separate pass.
- **Output-stationary `dx` (deleting the `calloc(T * in_dim)`)** — the best
  *idea* an outside review produced, and its ceiling is small enough to state
  before writing it. `tk_linear_backward` parallelizes over output rows `o`, so
  `dW` and `db` are disjoint per worker and need no partials; only `dx` is a
  reduction over `o`, and it pays a `calloc(T * in_dim)` plus a `T × in_dim`
  write, read and final sum. Inverting the nest to own disjoint spans of `i`
  and accumulate `sum_o W[o][i] * dz[o]` to completion would delete that
  buffer outright — and would make `dx` bit-reproducible independent of thread
  count, which is a correctness gain, not just a speed one.
  **But the overhead it removes is `2T/out_dim` of the pass's traffic**
  (`2 · T · in_dim` against `dW`'s `out_dim · in_dim`), and the path only
  engages at all when `T > 1`, `dx != NULL` and `out_dim · in_dim >=
  TK_MT_MIN_WORK` (2^18). At T=10 that is ~2% at `out_dim` 1024, ~8% at 256,
  and only reaches ~31% at `out_dim` 64 — which additionally forces `in_dim >=
  4096` to clear the threshold. So it is a narrow-regime win, not a general
  one, and the honest expectation is low single digits at typical shapes.
  Two implementation notes for whoever takes it: the second pass needs every
  `dz[o]`, which the first pass already writes to `db` when `db != NULL` (so
  no new scratch in the common case), and the `W` read stays contiguous and
  auto-vectorizable if `i` is blocked — hand-written NEON there measured ~40%
  *slower* than the compiler's scalar loop, per the entry above.
- **LTO (`-flto`) and PGO (`-fprofile-generate`/`-fprofile-use`)** — **LTO has
  no speed effect; PGO has no useful one.** Both are implemented and both stay
  opt-in (`make LTO=1`, `make pgo`), which is now a measured position rather
  than caution. ~1140 benchmark runs across 14 phases, every comparison ≥20
  paired randomised rounds and most 30-40, each with its own A/A control taken
  in the same threading regime.

  *The controls were proven, not assumed.* The two A/A arms were compiled from
  identical source to different output names, and their Mach-O `__text`
  sections hash the same (`3aa6eae1cd787bcf`) — the 1228 bytes that differ are
  only `LC_UUID` and the ad-hoc code signature computed over it. The `lto` and
  `pgo` binaries hash *differently*, which proves the flags were actually
  applied rather than silently dropped. **Hashing `__text` to validate an A/A
  arm is a better proof than trusting the build system**, and it is cheap;
  prefer it whenever a control is supposed to be byte-equivalent.

  *Resolution floors:* 0.25-0.58% single-threaded, **1.5-13% multithreaded**.
  The number that makes the point: the multithreaded bfloat16 GEMV A/A median
  landed at **1.0189** — byte-identical code measuring 1.9% apart.

  *Two false wins, caught by the gate.* float32 GEMV under LTO measured 0.9788
  with a CI excluding 1.0, which reads as "2.1% faster" — but the A/A band in
  that same regime is **3.04% wide**, so the effect is inside the noise.
  bfloat16 GEMM under PGO excluded 1.0 by 0.02%, then failed a confirmation run
  against a simultaneous A/A channel. Both are named here deliberately: they
  are the argument for why a control taken *in the same regime* is not
  optional. A CI excluding 1.0 is not a result if the A/A band is wider than
  the effect.

  *The one real effect, with its limits.* float32 GEMM batch=64,
  single-threaded, under PGO: **1.0% faster** (0.9899, replicated at 0.9900 on
  an independent seed, against an in-rotation A/A of 0.9972, CIs disjoint). The
  mechanism was identified rather than guessed — PGO relocated `_gemm_worker`,
  so this is **instruction locality, not vectorization**. It then fails every
  test of generality: it vanishes under the shipped multithreaded default, does
  nothing on bfloat16, and the profile was trained on the very benchmark it was
  scored against. 1.0% is a best case under favourable conditions, not a
  shippable claim.

  *Binary size, stated honestly.* bfloat16 shrank 154,408 → 68,648 bytes
  (−55.5%) under LTO, which sounds dramatic and mostly is not: it is
  dead-stripping `conv`, `backprop` and `loss`, which the benchmark binary
  never calls, made possible by a static executable plus `-fvisibility=hidden`.
  **The shipped `.dylib` has to export its API, so expect far less there.**

  *Build cost:* PGO is **3.6×** a normal build at bfloat16 and 2.8× at
  float32, for its three passes. LTO builds were *faster* than baseline —
  per-translation-unit work becomes bitcode and codegen happens once at link.
- **Runtime tile autotuning** (measure 4×8 / 6×8 / 6×12 / 6×16 / 8×8 on first
  run, cache the winner, ATLAS-style) — **not rejected on merit, deferred
  because it is not the drop-in it is usually described as.** Worth writing
  down, because outside reviews rank it first and scope it as a micro-kernel
  swap. In this tree `TK_CONV_MR`/`TK_CONV_NR` are compile-time `enum`s with 29
  use sites, six of them array dimensions (`float Ct[MR*NR]` in three drivers,
  `int run_t0[NR]`/`run_len[NR]`/`run_iy0[NR]`/`run_ixb[NR]` in the run-based
  packer), and the aarch64 micro-kernel is hand-unrolled *per tile shape* —
  6×16 and 8×12 are two separate functions selected by `#if`. The tile
  geometry is baked into the packing layout, the scratch sizing and the loop
  nest, not just the kernel. So the options are (a) compile the whole GEMM
  driver once per shape and dispatch, which multiplies code size in a kernel
  where I-cache pressure is already a suspected limit, or (b) make MR/NR
  runtime with max-sized buffers, which puts variable strides into the hot
  packing loops. Meanwhile the cheap version — autotuning only the parameters
  that are already runtime-safe, `NC` and `PB` — aims at values this file
  records as **swept 128/256/512 and flat within noise**, so its expected
  payoff is about zero.

  **Decided: not building it.** The numbers settle it rather than taste. The
  tile parameters that are cheap to tune are *flat within noise* (`NC` at
  128/256/512), and the one that is not flat is worth **~8%** (8×12 against
  6×16 on this M4). Against that, an autotuner's entire value proposition is
  portability to hardware that **cannot be measured here** — there is no x86
  machine available, the same constraint that leaves AVX-512 unshippable. So
  building it means paying a hot-code-size multiplier plus a
  where-does-the-cached-winner-live persistence mechanism, in order to chase 8%
  on machines whose behaviour we could not verify. That contradicts the rule
  the rest of this section is built on: an unverifiable win is unshippable.
  The compile-time alternates stay exactly as they are — `TK_CONV_TILE_8X12`
  already keeps the loser buildable so anyone on different silicon can
  re-measure the choice in one build flag, which is the cheap 90% of what an
  autotuner would provide.
- **Cache-line padding of `db` to defeat false sharing** in `bwd_range` —
  rejected on structure, before spending a measurement on it. `db[o] = dz` is
  the only `db` write, `tk_parallel_for` hands each worker a *contiguous*
  range of `o`, and each `o` costs an O(`in_dim`) inner loop. So at most the
  first and last cache line of a worker's range is shared with a neighbour,
  each written exactly once per call, against `in_dim` floats of real work per
  row — there is no repeated contention to defeat. The `dx` partials entry
  above is the cautionary precedent: padding them won ~1.6× in an isolated
  contention microbenchmark and lost ~10% in the real backward. An isolated
  microbenchmark of `db` would make the same mistake more cheaply.

## 3. Reuse across architectures

`tk_linear_forward` — `activation(W·x + bias)` with an optional (NULL-able)
bias — is deliberately the only "layer". It is the shared primitive of:

- **MLP / ANN**: stack it.
- **RNN / GRU / LSTM**: apply it per timestep; gates are just linear projections
  followed by sigmoid/tanh, both provided.
- **Transformer**: Q/K/V and feed-forward are linear projections; attention
  output projections are typically bias-free (hence the NULL bias path), and
  GELU (Hendrycks & Gimpel, 2016, arXiv:1606.08415) is provided.
- **CNN**: a convolution is a batch of dot products of a filter over input
  patches. `tk_dot` is that inner product already; a conv layer adds an
  `im2col`/patch iterator (or a direct sliding window) on top and reuses the
  same narrow-store/float-accumulate numerics — no new arithmetic. Planned.

Heterogeneous models are supported today: bias is a per-call NULL-able pointer
and the activation is a per-call argument, so each layer chooses independently
(see `examples/mlp_example.c`).

Building this one primitive well now means those models reuse it later instead
of reimplementing the numerics.

## 4. Numeric landscape (context for the format choices)

- **Microscaling (MX)** — OCP MX v1.0 (2023): a block of 32 elements shares one
  E8M0 scale, restoring the dynamic range that 4/6-bit elements lack. Element
  types MXFP8 (E4M3/E5M2), MXFP6, MXFP4 (E2M1). mantissa implements the element
  formats and the shared per-block scale: `tk_quantize_blocked` writes one E8M0
  exponent per 32 elements and `tk_linear_forward_blocked` applies it, which is
  what takes fp4 from 80.61% to 91.16% on the MNIST demo. Elements are packed
  two per byte there, which is what MXFP4 means and what makes the format
  actually four bits: 3920 weight bytes instead of 7840, plus 250 bytes of
  scales, i.e. 4.26 bits per weight against the 4.25 the format implies. Packing
  costs about 22% throughput even with a packed `TBL` loader, so it is carried
  for the memory, not against the clock. Formats that already
  span float32's exponent range are left unscaled -- there is nothing for a
  shared exponent to recover, and scaling them underflowed the dot product's
  combined scale factor to zero. Two-per-byte packing is what remains.
- **One scale per row** (`tk_quantize_rows`; per-channel quantization, Krishnamoorthi
  2018, arXiv:1806.08342). The rows of a weight matrix are where magnitudes really
  differ; within a row 32 neighbours have about the spread of the whole row. A block
  scale is a power of two, so its peak lands anywhere between half the format's
  maximum and all of it, and on fp4 that costs as much as the finer blocks gain. A
  free float scale does not have that problem, and it can be searched: letting the
  largest few weights clip makes the grid finer for the rest. Relative error of fp4
  weights on the demo model, six seeds, and accuracy against float32 (± 0.16):

  | scale | error | accuracy |
  |---|---:|---:|
  | per 32, power of two | 0.118 | −0.10 |
  | per 32, power of two, peaks up to 7 clip to 6 | 0.115 | −0.11 |
  | per 32, any float | 0.104 | −0.04 |
  | per 32, any float, searched | 0.089 | −0.02 |
  | per row, power of two | 0.154 | −0.09 |
  | **per row, any float, searched** | **0.118** | **−0.05** |

  Clipping peaks of up to 7 in the block path was the cheapest candidate and changes
  nothing that can be seen, so blocks stay as the standard describes them.
- **INT8** (`int8.c`; symmetric, per row, Krishnamoorthi 2018) — evenly spaced codes.
  Weights with a scale of their own fill the range, and there an even grid has less
  error than E4M3, which spends 62% of its codes on values below 1/64 of the peak. It is
  a set of functions and not an eighth storage type: it is for inference only, and a
  library built for any type can use it. Sums are exact 32-bit integers, so the result
  does not depend on how rows are shared between threads.
- **NVFP4** — NVIDIA Blackwell (2024 hardware): 16-element blocks, an FP8 E4M3
  block scale plus a per-tensor FP32 scalar; LLMs pretrained at 4 bits per
  "Pretraining LLMs with NVFP4" (NVIDIA, arXiv:2509.25149, 2025).
- **Posit / takum** (Gustafson) — tapered-precision alternatives to IEEE
  floats; more precision near ±1 where zero-centered weights concentrate.
- **IEEE P3109** — emerging standard for ML arithmetic formats (2025).

## 5. Back-propagation

The backward pass keeps the forward core's philosophy: no autograd graph, an
explicit primitive the caller drives.

`tk_linear_backward` collapses the activation derivative into the output
gradient once (`dz = dy · act'(z)`), then computes `dW`, `db`, and `dx` in a
single pass over each weight row — `W`/`dW` accessed sequentially (cache
friendly) while `dx` stays hot across the output loop. Accumulation is float32,
matching the forward pass.

**Stochastic rounding** is the key low-precision-training idea (Gupta et al.,
2015, arXiv:1502.02551). Storing weights narrow, a plain round-to-nearest write
of `w - lr·g` discards any update below the type's ULP, so with a small learning
rate training silently stalls. SR rounds to the neighbouring grid point with
probability equal to the fractional distance, so an update of ⅓ ULP moves the
weight ⅓ of the time — correct in expectation. `sr_block` does this in bit
arithmetic. **While the result is normal in the storage type**, the grid is the
float32 patterns whose low `k = 23 − TK_MANT_BITS` bits are zero, and adding k
random bits before dropping them rounds up with probability equal to the
fractional distance; a carry into the exponent lands on the first grid point of
the next binade.

**The qualifier matters.** Below the type's smallest normal the grid is uniform,
and SR there is `floor(x + u)` with the spacing scaled to 1. An early version used
the float32 lattice throughout: fp4 gave `E[SR(0.75)] = 0.5` and turned every
`|v| ≤ 0.25` into 0, tekin8 doubled 1e-3. `test_sr_unbiased_own_subnormal` pins
this in units of each format's own step, `test_sr_array` pins the whole array path.

**Random numbers per block.** One generator for the whole array is a chain that
neither a vector unit nor a second core can break. Each block of 1024 weights
therefore has four generators of its own, seeded from the caller's `tk_rng` and the
block's position, and the loop over the weights has no branches or calls, so the
compiler vectorizes it. The result depends on the seed, not on the number of
threads. Time per weight on an M4, before and after:

| | 1,000 weights | 65,536 | 2,000,000 |
|---|---:|---:|---:|
| bfloat16 | 1.73 → 0.52 ns | 1.72 → 0.41 | 1.84 → 0.27 |
| tekin8 | 1.89 → 0.90 | 2.26 → 0.53 | 2.23 → 0.38 |
| fp4 | 1.97 → 1.28 | 4.78 → 0.96 | 5.09 → 0.51 |

This is what lets `make train` learn
XOR in bfloat16 without an fp32 master weight copy; on float32/tekin32 it is a
no-op. It is the same mechanism used for FP8 weight updates on
Hopper/Blackwell.

**Error feedback, measured and not adopted.** What rounding drops from an update could
be kept and added to the next one (Seide et al., 2014) in place of a random decision.
Accuracy of a 784-128-10 network on 20,000 MNIST digits after 4 epochs, lr 0.1, three
seeds (a numpy model of the storage types):

| weights | nearest | stochastic | error feedback |
|---|---:|---:|---:|
| tekin8 | 87.60 % | 94.40 % | 94.55 % |
| fp8 E5M2 | 82.03 % | 93.97 % | 94.55 % |
| bfloat16 | 94.35 % | 94.61 % | 94.56 % |

float32 gets 94.54 %. Error feedback matches it because the narrow weight and its
remainder together *are* a float32 weight, and they take the memory of one and more.
Whoever has that memory can keep float32 weights; stochastic rounding is for those who
do not, and costs 0.1 to 0.6 points.

**Backward in place, not adopted.** Writing dX over X would save the input gradients.
Placing the buffers of a model in one block (mantissa-nn, `share_scratch`) gets 7 to
13 MiB of that back without a second set of functions here. The copy of dY that the
conv backward pass used to make for the whole batch is one image long on the matrix
unit.

The **plain (non-SR) bf16 update** has a NEON fast path on arm64: the scalar
loop pays a `tk_float_to_bf16` call per weight — the requantizing store, not
the FMA, dominates. The kernel widens with a shift, updates with a fused
`vfmsq` (the same single-rounding `w − lr·g` the scalar `fmsub` computes), and
narrows in-register with the identical RNE+NaN bit recipe (verified against
the scalar converter over all 2^32 patterns): 1.34 → 6.1 G weights/s (4.55×,
interleaved medians), trajectories bit-identical. L1/L2/SR fall back to the
scalar loop.

`make benchbp` quantifies it on the XOR run (4000 epochs, final loss): in the
1-byte tekin8, round-to-nearest stalls at 0.280 (never learns) while stochastic
rounding reaches 0.00005; in bfloat16, 0.0066 vs 0.00007; in float32 the two are
identical, as expected.

**L1/L2** fold into the gradient at the optimizer step (`g += l2·w`,
`g += l1·sign(w)`); **dropout** is inverted (survivors scaled by `1/(1-rate)`),
with the mask reused on the backward pass. All are config-gated, off by default.

**Correctness** is not asserted, it is checked: `make testbp` compares analytic
gradients against central finite differences (`(L(w+h)−L(w−h))/2h`) at float32,
requiring <1e-2 relative error over all weight and input gradients for tanh,
sigmoid, relu, and gelu. Finite-difference gradient checking is the standard way
to prove a hand-written backward pass matches its forward pass.

## 6. Gradient-free training — a spike, and what it does not show

*(Numbers in this section predate v0.2.12, which changed how `tk_rng_seed` mixes
the seed. The conclusions do not rest on a particular stream, but a rerun prints
different digits.)*

`examples/neuroevolve_xor.c` (`make evolve`) evolves the 2-4-1 XOR MLP's
parameters with a genetic algorithm instead of back-propagating them. It is a
feasibility spike, not a supported training path, and the result is written up
here in both directions because the flattering half does not survive scrutiny.

The motivation was that gradient training here is slow, and that gradient-free
search ought to pair well with narrow storage: no backward pass means no
backprop numerics, so weights could stay in the storage format throughout.

**What holds up.**

*The genome never leaves the storage type.* It is the parameter vector itself,
laid out `[W1|b1|W2|b2]` so each slice is passed to `tk_linear_forward`
directly — no copy, no conversion, and no float32 master copy anywhere. That is
a real difference from the gradient path, which needs float32 gradient buffers
alongside the narrow weights.

*The cost advantage is real when counted in primitive calls rather than
seconds.* To reach the gradient arm's own 4000-epoch final loss:

| arm | forwards | backwards | sgd_steps | iterations |
| --- | --- | --- | --- | --- |
| SGD, 4000 epochs | 32,000 | 32,000 | 64,000 | 4000 |
| GA | 29,696 | 0 | 0 | 58 generations |

**4.3× fewer primitive calls for the same loss**, and it replicates across
float32 (58 generations), bfloat16 (61) and tekin8 (58). Primitive-call counts
are used here deliberately in preference to wall-clock: they are immune to the
DVFS, thermal and background-load problems that make timing on this machine
unreliable, and the timings actually taken were contaminated by concurrent load
and are not reported.

*The memory law is exact.* The population costs `2 · POP · NP ·
sizeof(tk_scalar_t)`, measured to within one 16 KiB page at 1025 parameters:
544 / 272 / 128 KiB for float32 / bfloat16 / tekin8, against 512.5 / 256.2 /
128.1 predicted. The gradient arm is flat in width. So narrow storage cuts the
GA's dominant cost 4×, which is a sharper statement of the mantissa fit than
"no backprop numerics". At 17 parameters neither arm is resolvable at all —
both pin to the process-image floor — which is why the law was measured by
sweeping width.

**What does not hold up, and is the reason this is not being built out.**

*The headline margin is an artifact of the benchmark.* XOR's MSE optimum sits
at `|w| → ∞`: driving the sigmoid to saturation is genuinely optimal on four
noiseless points, and the GA finds it (`|w|max ≈ 21`, outputs exactly 1.0 and
1.6e-22). SGD's step is proportional to the vanishing sigmoid derivative, so it
crawls — its tail falls as 1/epochs, needing ~1e11 epochs to match. Two
controls establish that the GA machinery is doing real work rather than getting
lucky: random search with the same evaluation budget and no selection stalls at
0.222 and never solves XOR, and 64-restart SGD at 69× the GA's primitive calls
reaches only 4.4e-05. But saturation is the *wrong* move on any task with label
noise or a held-out split, so this measures "the GA exploits an optimum SGD
cannot reach", not "the GA optimizes better". No number from this task belongs
in a README.

*The narrow-format comparison flips at the two narrowest formats.* GA against
the stock gradient recipe, final loss:

| dtype | GA | gradient | |
| --- | --- | --- | --- |
| float32 | 3.49e-40 | 7.01e-05 | GA |
| fp16 | 8.87e-41 | 7.35e-05 | GA |
| bfloat16 | 1.52e-26 | 5.68e-05 | GA |
| tekin32 | 3.49e-40 | 7.01e-05 | GA |
| tekin8 | 5.62e-08 | 9.25e-05 | GA |
| fp8_e5m2 | 2.29e-04 | 2.01e-04 | gradient |
| fp4_e2m1 | 7.11e-03 | 6.05e-05 | gradient |

The mechanism is the same one that produces the win. The GA's advantage depends
on *representing large weights*, and **fp4's `TK_MAX_MAG` is 6.0** — it cannot
hold the `|w| ≈ 21` the saturation trick needs, so the advantage disappears
exactly where the format runs out of range. e5m2 has ample range and loses for
the other reason, two mantissa bits. This is a neat illustration of the
library's own thesis and a warning: a training method whose advantage rests on
weight magnitude interacts with the storage format's range, not just its
precision.

*"Mutation and crossover are cheap elementwise ops" was false as first
written.* Box-Muller costs three libm calls **per gene** and measured 58% of
total GA time at 17 parameters and 79% at 257 — the operators dominated the
population evaluation, inverting the premise. The variance-matched uniform
perturbation now in the file is 1.6-1.7× faster per generation with convergence
unchanged (58-61 generations to target against 47-51). Anyone benchmarking a
GA here will hit this first.

**The open question, and the design that would change it.** Everything hinges
on whether any of this survives a task with a held-out set and enough
parameters that `2 · POP` copies hurt. At 100k parameters and POP 64 that is
~51 MB of population against SGD's ~1.2 MB, and the GA needs a full-training-set
forward per individual per generation — free on four XOR points, the entire
budget on MNIST. Generations-to-target stayed flat as the hidden layer widened,
but that is not evidence about dimension scaling: a wider net on four noiseless
points is an *easier* fit. An ES-style single-parent form (Salimans et al.,
2017) needs no crossover and no population *storage* at all — perturbations
regenerate from seeds — which would collapse the memory law to O(1) and is
probably the variant worth testing next. Population evaluation is also
embarrassingly parallel and the spike is serial, so the ~10× there is real but
unclaimed; it cannot pay back a 64× data-traffic cost on its own.
