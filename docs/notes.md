# Development notes

These are the dated notes from the performance and numerics work on MARS. They
moved out of CLAUDE.md on 2026-11-23, so they no longer load into every Claude
Code session. CLAUDE.md keeps the rules that come from them. Each note records
what was measured or decided on its date. Later work can replace a detail. A
reference to a TODO.md item points at TODO.md as it was on that date.

Notes in this file:

- Performance note (2026-04-12): `omp simd` in `covariates()`
- Performance note (2026-05-16): AVX-512 in `covariates_impl()`
- Performance note (2026-06-02): f32 `y` and `dot_widen`
- Architecture note (2026-06-09): Eigen removed from the library
- Performance note (2026-06-09): f32 hinge-sweep accumulators, REJECTED, do not retry
- Performance note (2026-06-15): bf16 basis storage, REJECTED, a performance dead end, do not retry
- Performance note (2026-06-16): CUDA `linear_only` forward pass
- Performance note (2026-06-16): cuBLAS FP64 emulation, REJECTED, do not retry
- Review pass (2026-10-22): numerics and CPU performance
- CUDA note (2026-11-03): the GPU hinge sweep, first pass
- Numerics note (2026-11-04): linear ΔSSE scored against the residual target
- Performance note (2026-11-04): closed-form linear ΔSSE (CPU `linear_only`)
- Performance note (2026-11-04): register-tiled Phase 1
- Performance note (2026-11-04): `linear_only` T cache (CPU)
- Performance note (2026-11-04): `linear_only` T cache (GPU)
- Performance note (2026-11-04): threaded `append()`, dead-on-append
- Performance note (2026-10-23): `expand()` is a row-blocked C++ kernel
- Benchmarking note

---

## Performance note (2026-04-12): `omp simd` in `covariates()`

We benchmarked `#pragma omp simd` as a replacement for the hand-written AVX
intrinsics in `covariates()`. The pragma version was ~22% slower: 0.93 vs
1.14 ms/call, on a pinned core with `-O3 -march=native`.
`-mprefer-vector-width=256` did not help. The hand-written intrinsics stay.

## Performance note (2026-05-16): AVX-512 in `covariates_impl()`

We benchmarked a version of `covariates_impl()` widened to AVX-512
(`__m512d`, 8-wide doubles). It gave no measurable speedup on Skylake-AVX512
or on EPYC 9845 (Zen 5, full-width 512-bit FPU). At typical m (~50–100) the
hot loop is not FMA-bound. The likely limits are the L1 load/store ports and
the per-call setup. The AVX2 intrinsics stay.

## Performance note (2026-06-02): f32 `y` and `dot_widen`

We narrowed the target `_data->y` from f64 to f32 storage. We also replaced
the Eigen `Bx.col(j).cast<double>().dot(...)` in the eval() linear-delta-SSE
loop with a hand-written AVX2 kernel, `mars::dot_widen` (`cvtps_pd` widening,
f64 FMA, two accumulators). `linear_only` fits got ~10% faster on the x86
AVX2 server. Full hinge fits gain less, because there the linear dot is only
~1/m of eval(). The kernel upcasts the inputs at the load, so the dot still
accumulates in f64. Accuracy does not change: DeltaSSE moves only at ~1e-13.

The speedup is consistent with Eigen scalarizing the size-changing f32→f64
cast inside the reduction. The packed widening recovers that loss. Later, the
one-shot strided `Bo.col()` ybo dots in the constructor and in `append()` also
moved off Eigen (see the 2026-06-09 architecture note below).

## Architecture note (2026-06-09): Eigen removed from the library

We removed Eigen from the shipped library. `MarsData`
(`X`/`B`/`Bo`/`y`/`ybo`/`s`) and the per-thread `eval()` scratch are now
`std::vector` or raw pointers with explicit strides. `B` is preallocated
column-major, with stride `n` and no resize per append. `Bo` is row-major. Its
row stride (`bo_stride`) is independent of the live basis count. The stride
grows geometrically (it doubles, capped at `max_terms`) through an in-place
back-to-front repack (`restride_rows`). This keeps the random Bo-row gather in
the hinge sweep near the live count. It also drops the repack cost over a fit
from O(n·m²) to O(n·m). The sweep takes the stride (`ldBo`) and the column
count (`m`) as separate arguments, so it never assumes `stride == count`.

The Gram-Schmidt in `append()` is now `mars::orthonormalize_col`:
single-column GS with DGKS. It was modified GS at the time, and it is
classical GS since 2026-10-22 (see that note). The tests validate it against
an Eigen oracle. The `s` column norms were widened from f32 to f64, because
the prior Eigen `colwise().squaredNorm()` accumulated in f32.

`marsalgo.cc`, `marslib.cc` and `kernels.{h,cc}` are Eigen-free.
`find_package(Eigen3)` sits in the `BUILD_TESTING` block, so a library or
wheel build does not need Eigen. Eigen remains only as the unit-test oracle.

## Performance note (2026-06-09): f32 hinge-sweep accumulators, REJECTED, do not retry

We tried narrowing the hinge-sweep accumulators `f`/`g` in `covariates_impl()`
from f64 to f32 (an f32 8-wide recurrence, with the reductions still in f64).
The goal was to halve the load/store traffic on the bandwidth-bound off-grid
path. It corrupts the hinge-cut selection, and it must not be done.

The per-cut score is `sse = uw² / den` with `den = (k0+k1) − o.ff`. This is a
cancellation. Once `f` is f32, `o.ff = Σf[i]²` carries an f32-level relative
error. At marginal or extreme cuts `den` is small, and the cancellation
amplifies that error into spurious ΔSSE peaks. These peaks win the argmax and
give wrong knots. f64 reductions do **not** save it, because the error comes
from the f32 `f` itself.

On the x86/AVX server, the ΔSSE of the chosen cut was off by ~53% (2.36e-4 vs
the 1.54e-4 oracle). `MinSpan` placed a planted knot at −0.96 instead of 0.25.
The macOS *scalar* path hid this, because its error stayed under the 1e-5
scalar `HINGE_DSSE_TOL`. Only the AVX server, at 1e-6, exposed it. So validate
numerics on the server. `f`/`g` stay f64.

## Performance note (2026-06-15): bf16 basis storage, REJECTED, a performance dead end, do not retry

We built bf16 storage for `B`/`Bo`/`Bx` to halve the volume of basis loads.
Only the storage was bf16. The code widened to f32/f64 to compute. On the CPU
it caps at **parity** with f32, so it is not in `master`. A SIMD bf16
widen-load fixed the initial scalar slowdown (~1.4× → parity), but it cannot
beat f32. With f64 accumulation, the `T = Boᵀ·Bx` GEMM is bound by the f64 `T`
traffic and the 4-wide f64 FMA, not by the `Bo`/`Bx` load.

The ~2× needs **f32 accumulation**, and that is numerically unacceptable. `T`
is full of near-zero (cancelling) projection entries. f32 accumulation gives a
relative error of 1e-2…4.6e-1, against ~1e-10 for f64. The error persists even
for bf16 inputs. f64 accumulation is load-bearing.

The dead end is fundamental, and it is not specific to the CPU. Any bf16
scheme pays off only if it accumulates in ≤f32, and the cancelling `T` forbids
that. By the same argument the obvious GPU move should fail too, because bf16
tensor cores accumulate in f32 at best. That is a prediction from the
numerics. We did not benchmark it. The only measurements were the CPU
experiment and the GPU FP64-emulation path. This precision contract is why the
CUDA lever is blocked-**f32** GEMMs with f64 accumulation across chunks, not
bf16 (see the 2026-06-16 CUDA note). The CUDA port (TODO.md) is the real
speedup. The work is archived on the unmerged `refactor/bf16-basis-seam` and
`feat/bf16-linear-only` branches.

## Performance note (2026-06-16): CUDA `linear_only` forward pass

This work was on branch `feat/cuda-orthonormalize`, opt-in with
`-DUSE_CUDA=ON` / `make configure-cuda`.

`fit(cuda=True)` runs a GPU `mars::cuda::orthonormalize` path. The CPU kernel
stays the oracle. The GPU path is ~12× faster than native f64 at n=500k, m=400
on the sm_120 server (RTX PRO 6000 Blackwell, ~96 GB). This card has *weak*
f64 (≈1.44 TFLOP/s) and no f64 tensor acceleration, which is why f32 matters.
The wins:

- Batch the X columns into one set of GEMMs per block.
- Keep the scaled `X` and `Bo`/`B` resident on the device.
- Compute `ybx=Bxᵀy` on the device, so the n×p `Bx` never crosses PCIe.

The lever past the f64 ceiling is **blocked-f32 GEMMs**. `T=Boᵀ·Bx` runs as a
chunked `cublasSgemm` with f64 accumulation across chunks, in the style of
gram(). The projection `Bx-=Bo·T` runs in f32 (`MARS_CUDA_KCHUNK=2048`).
`MARS_CUDA_KCHUNK=0` selects the full-f64 reference.

The f32 path keeps the fit *quality*. R² is bit-identical to f64 on the
well-conditioned, correlated and 0.98-collinear stress tests. But the f32 path
**reorders near-tied ΔSSE terms** on correlated features. On such data the GPU
fit does not reproduce the CPU fit bit for bit. The quality is equal, and the
order of the terms differs.

## Performance note (2026-06-16): cuBLAS FP64 emulation, REJECTED, do not retry

We routed the f64 GEMMs through `cublasGemmEx` with
`CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (gated by the environment variable
`MARS_CUDA_FP64_EMULATE=1`) and benchmarked it. On sm_120 the emulation
engages and is accurate. It passes the cancellation gate (DGKS, plus the
collinear and degenerate cases at 1e-5). But it is **~30× slower** for our
small, skinny GEMMs. The `T` output is ~100×100, and K=n is large. The Ozaki
fixed-point packing, the scaling and the workspace malloc on every call dwarf
the matmul. The emulation targets *large dense* f64 GEMMs.

The toggle has since been removed from `context_create()`. The blocked-f32
split-K path above is the correct lever. Emulation is the wrong tool for these
shapes.

## Review pass (2026-10-22): numerics and CPU performance

### The hinge sweep had a real f32 failure mode, now gated

Once a cut passes below the parent's support, `h+ = b·x − h·b` lies exactly in
span(Bo, Bx). Then `den = ‖h+‖² − ‖proj h+‖²` is 0 in exact arithmetic. The
computed value is noise of either sign at ~eps_f32/√n·‖h+‖². That noise is the
orthonormality defect of the f32 `Bo`, and the two sums that `den` subtracts
are O(‖h+‖²).

The old test `den > _tol` (∝ n·eps_f64) let positive noise through. Then
`uw²/den` (noise over noise) scored up to 1e-2, above every legitimate cut.
`bench_sweep` showed this on 2 of 100 bases at n=5e5, and such cuts *would
have been selected*. The fix has two parts:

- A relative gate: `den > HINGE_DEN_REL·‖h+‖²` (8·eps_f32 ≈ 1e-6).
- **Support tracking.** Each basis column keeps its exact nonzero count `nnz`.
  The sweep stops a column when all its nonzero rows are above the cut.

Results are bit-identical at every non-degenerate cut. This bug plausibly
contributes to the "unreliable at order ≥ 3" symptom in TODO.md, because
small-support parents hit it most.

### `_tol` has a floor at 8·eps_f32²

The floor is in `degeneracy_tol()`. Below n≈1000, the n-scaled term sat under
the f32 rounding noise of an exactly degenerate candidate. At n=300 a
duplicate input scored ~1/n, and `append()` accepted it as a basis. Nothing
changes above n≈25k. `MarsTest.DegenerateCandidateIsZeroAtSmallN` covers this.

### `append()` is 13–16× faster

Classical GS replaces modified GS. Classical GS makes two streaming sweeps
over the row-major `Bo`. Modified GS walked one column at a time and touched
one cache line per row per column. The time went from 172 to 14 ms at n=5e5,
m=100, and from 447 to 29 ms at m=250. `append()` had become the largest cost
per epoch on the GPU path, where eval takes ~0.1 s.

The DGKS gate is the same. With `Bo` orthonormal to f32 precision, the two
methods agree to that floor. The test cross-checks both references.

### The sweep is 3.3–3.6× faster and bit-exact

The sweep went from 4.6 to 1.3 s at n=5e5, m=100, and from 21.9 to 6.7 s at
m=250. A 16-thread hinge fit of n=2e5, p=40, 41 terms went from 19 to 9 s. The
changes:

- JB=4 columns per gathered `Bo` row.
- Prefetch of the full row and of the gather.
- 64-byte-aligned `f`/`g`.
- Forced inline of `covariates_impl`.

Most of the gain came from one discovery: **the sweep had no software
prefetch at all**. GCC 13 deletes a loop of `__builtin_prefetch` calls inside
a lambda. A single call or a plain loop survives, and clang keeps every form.
The code before the review only ever prefetched the first line of each row. On
x86, `prefetch_line()` is inline asm, so the compiler cannot drop it. The
sweep now runs at the compute floor that a standalone microbench of the same
loop measured.

Bisection also showed that the per-row gathers of `b`/`bx`/`y` are the largest
stall once the row is prefetched. Without their prefetch the sweep is 2.5×
slower. The on-grid work, the support bookkeeping and the scalar accumulators
together cost <5%. An L1-resident `Bo` row in place of the gathered one cut
the sweep from 2.8 to 0.93 s. Yet no prefetch variant moved it, until we
checked the binary: it contained no prefetch instructions. Tuning then
confirmed prefetch distance 4, JB=4 columns per row and the forced inline. The
compute floor of the loop is ~0.9 s at n=5e5, m=100 (1.3 s measured).

**After you touch the sweep, check
`objdump -d marslib*.so | grep -c prefetcht0`.**

### Smaller changes

- `argsort` is a stable LSD radix sort (51→~5 ms at n=5e5). The planned LRU
  cache is moot.
- The per-thread `Bx` is sized by the active columns `p`, not by `m`
  (Fast-MARS memory).
- `fit()` caches `max(sse1, sse2)`. With `linear_only`, or with no admissible
  cut, `sse2` is 0, and the Fast-MARS ranking was running on all-zero scores.
- The appended linear column is formed as `b·(x·s)`, like the candidate, so it
  is bit-identical to what was scored.
- `threads` is clamped to ≥1.
- RAII restores the MXCSR FTZ/DAZ state.
- CUDA f64 GEMMs call `cublasDgemm` directly. The plumbing for the emulation
  compute type is gone.

The review also dropped one suspect. The row-order sensitivity of the
constructor reductions is not a source of fit variation (f64 sums,
~√n·eps_f64). The row-order dependence in `tests/repro_shuffle.py` comes from
the tie-breaking by row index in the sort. See the comment in the `MarsAlgo`
constructor.

### The `fit()` candidate filter is vectorized (2026-10-23)

`fit()` keeps `degree[k]` and a `(p, M)` boolean `contains[i, k]` next to the
`basis` list. It applies the degree and self-interaction filter as array
operations over the whole candidate block. A user `xfilter` is called only on
the survivors, and never when the user does not supply one. The models are
bit-identical. The Python side of an epoch went from 3.3 to 1.0 ms at p=200,
M=150. The ~130 ms/epoch once blamed on this loop came mostly from the strided
modified-GS `append()`.

### `bench_sweep`

`tests/bench_sweep.cc` (the `bench_sweep` target under `BUILD_TESTING`) times
`append()`, `eval(linear)` and `eval(hinge)` at a fit-like basis. It dumps the
outputs for a bit-exact A/B. On the EPYC box, pin with `taskset` and run the
variants one after another on the same core. Concurrent runs on different
cores disagree by ±20%.

## CUDA note (2026-11-03): the GPU hinge sweep, first pass

This note covers `cuda/hinge_sweep.cu`, validated on the sm_120 box.

With `cuda=True` and `linear_only=False`, `eval()` keeps the normalized `Bx`
on the device (`orthonormalize(..., normalize_resident=true)`). It then calls
`mars::cuda::hinge_sweep()`. This function sorts the raw X column with a CUB
radix sort. The sort folds `-0.0` and is stable descending, like `argsort`.
Then the function runs the f/g recurrence of the CPU sweep as a **two-pass
chunked scan** over the sorted rows:

1. Pass 1 computes the local end state of each chunk, starting from zero.
2. A propagate kernel turns those end states into carry-ins:
   `g_b = g_a + g_loc`, `f_b = f_a + D(a,b)·g_a + f_loc` and
   `h2_b = h2_a + D(a,b)(2bd_a + D(a,b)b2_a) + h2_loc`. `D(a,b)` is the sum
   of the f32 deltas over `[a, b)`, so `d_a` is in and `d_b` is out. These are
   exactly the steps that the chunk applies, so the weight of every row
   matches the CPU.
3. Pass 2 reruns each chunk from its carry-in. It scores the min_span grid
   with the same `HINGE_DEN_REL` gate (now in `kernels.h`) and the same
   support clipping. The clip point `i_last[j]` is the last sorted position
   with a nonzero parent, clamped to `tail-1`.

Each block handles one (chunk, JB=4 columns) pair. The thread lanes are:

- the m Bo columns,
- the Bx column,
- one parent-b lane per column (b2/bd/‖h+‖²). These lanes sit in consecutive
  threads, so their k0/k1 FMAs share two warp instructions.
- one y lane per column (vb/w).

The device keeps Bo row-major (`dBo_rm`), so the gathered row is contiguous.
Shared memory stages 16 rows at a time. The block-uniform per-row values (d,
y, b, Bx) are staged as f64. The grid scoring writes per-thread `ff`/`fy`
partials to shared memory and reduces them cooperatively per grid slot. Each
thread sums a strided run, and a short shuffle follows. Everything
accumulates in f64. The rejected f32 f/g mode applies here too.

### Measurements

With `bench_sweep 500000 {100,250} 20 7 2 - 1`, eval(hinge) takes 76 ms at
m=100 (one CPU core: 2.1 s, 28×) and 386 ms at m=250 (12.4 s, 32×). The cuts
are identical at m=100. At m=250 they differ in 1/250, on a near-tie. Against
the CPU sweep on the *same* device `Bx`, the scores agree to ≤ 7e-9 relative
with identical cuts (`CudaSweepTest.*`, up to m=260).

Per eval, at m=100 / 250: sort and prep 1.5 ms, pass 1 27 / 165 ms, pass 2
41 / 196 ms. Pass 1 runs at ~1.9× the f64 FMA floor (14 / 88 ms). The grid
scoring costs the difference between pass 2 and pass 1.

### What the tuning found (2026-11-03, all measured on the box)

1. On this card, f32→f64 conversion runs at the f64 rate. Staging the uniform
   values as f64 took pass 1 from 67 to 38 ms.
2. The warp-shuffle reduction per grid point (5 f64-add rounds per warp per
   value) added ~70% extra f64 work at min_span=7. The batched shared-memory
   reduction cut the grid cost from 27 to ~12 ms at m=100.
3. The single parent-b lane issued 8 k0/k1 FMAs alone in its warp. That cost
   ~25% of pass 1. With the b/y lanes spread one column per thread, pass 1
   went from 38 to 27 ms.
4. Once the f64 reduction work is gone, residency matters for pass 2. A block
   with more than ~34 KB of shared memory (one resident block) costs ~2×. So
   the partials buffer is one grid slot wide, and only as wide as the lanes
   that contribute. The pass 2 tile shrinks to fit. Larger batches
   (`MARS_CUDA_SWEEP_BATCH`) measured no better.
5. Idle padding lanes cost real FMAs. With 259 lanes, a 256-thread block at
   two lanes per thread wasted half the work (pass 1 +34% at m=250). So the
   block size follows the lane count: 160 threads for 259 lanes.
6. 8 columns per block (`MARS_CUDA_SWEEP_JB=8`) ties at m=100 and loses at
   m=250 (registers/tile). So 4 is the default. The default variants have no
   register spills (pass 2: 117 regs, pass 1: 62 at one lane per thread). The
   JB=8 variant with four lanes per thread spills.

### Validation lesson

A CPU emulation of the chunked scan matched the sequential sweep to 1e-13 on a
heavily quantized column. The GPU tests failed by up to 3% on continuous
columns. The carry had been defined as the state *after* step `a` (an extra
f-step with `d_b`, with deltas over `(a, b]`). So pass 2 applied `d_a·g_a`
twice. The error is invisible wherever `d_a` is a tie (0).

Validate sweep numerics on continuous data. A/B the GPU sweep against the CPU
sweep on the same device `Bx` (`MARS_CUDA_SWEEP=0`). The f32 projection in the
GPU orthonormalize alone moves near-gate scores by up to ~5e-4 relative, and
that would mask a sweep bug. `MARS_CUDA_SWEEP_CHUNK=65536` (one chunk)
isolates the carry logic. The f64 atomics in the orthonormalize make the
linear term vary at the ULP between runs (TODO.md). So do not test anything
downstream of it for bit equality.

### Knobs and tests

- `MARS_CUDA_SWEEP=0`: GPU orthonormalize and CPU sweep.
- `MARS_CUDA_SWEEP_CHUNK`: rows per chunk. The default size gives ~6k blocks.
- `MARS_CUDA_SWEEP_TILE`: rows per shared-memory tile, in both passes.
- `MARS_CUDA_SWEEP_BLOCK`: block size. The tests use 32 to force 2 and 4 lanes
  per thread.
- `MARS_CUDA_SWEEP_JB`: 4 or 8 columns per block.
- `MARS_CUDA_SWEEP_BATCH`: grid slots per reduction batch.
- `MARS_CUDA_PROFILE=1`: per-phase times at context destroy.
- `MARS_CUDA_VERBOSE=1`: the chosen shape.

The sweep throws when it needs more than 1024 lanes (`m + 1 + 2·JB > 1024`).

Tests:

- `CudaSweepTest.*` in `tests/test_cuda.cc` compares three ways: CPU, hybrid
  and GPU.
- `tests/test_cuda.py` runs whole fits and expects an identical basis for the
  hinge fit.
- `bench_sweep ... 1` reports the timing and the deviation from the CPU eval.

## Numerics note (2026-11-04): linear ΔSSE scored against the residual target

`eval()` now computes `ybx = <q, y_res>` with `y_res = y − Bo·ybo`, instead of
`<q, y>`. The CPU keeps `y_res` in `MarsData::yres`. The GPU gets it through
`context_set_residual()`. The two products agree in exact arithmetic. But `Bo`
is f32, so `BoᵀBo = I + E`. One projection pass leaves the unit candidate `q`
with an in-span error of O(E·T). The in-span part of `y` is `Bo·ybo`, which is
O(1), so against `y` that error enters `ybx` at first order. The in-span part
of `y_res` is O(E·ybo), so against `y_res` the error is second order.

The intercept dominates `E`. A constant column rounds coherently, so
`‖bo₀‖² − 1` is ~eps_f32 (6.6e-8 at n=2e4), with no √n damping. So the error
scales with the intercept's share of `y`, which is the mean of the target.

`MarsTest.LinearDsseMatchesOracleOnUncenteredInputs` (n=2e4, m=120, inputs
with mean/std 3 and 0) scores every candidate against an exact f64 QR
projection onto span(`Bo`). The relative ΔSSE error went from median
1.7–3.9e-7, max 5.2–5.9e-5 to median 6.6–7.5e-8, max 1.1e-5. A numpy model put
the old tail at 1.5e-3, on columns that the DGKS retry skips. The oracle must
use span(`Bo`), read through `MarsAlgo::ortho_basis()`, and not span(`B`). The
two differ by the f32 rounding of `Bo`, ~eps_f32·κ on the residual, and that
swamps the effect. The hinge sweep uses `ybx` as the coefficient of `q`, so
its scores move at the same level. The CPU sweep tests pass unchanged.
`CudaSweepTest.*` uses the same target on both sides.

The same review changed the CPU DGKS retry. It now reruns the flagged columns
through the batched Phase 1/2a (`bo_t_bx` / `project_out` over an index list),
instead of two `Bo` sweeps per column. This gave **no measurable speedup**
(7.6 → 7.3 s, n=2e5, m=80, p=16, uncentered, one core). The per-column passes
already ran at the batched rate. On uncentered inputs the retry fires on
nearly every candidate, so its cost is a full second pass of arithmetic. Only
avoiding the retry helps (TODO.md 1.B).

The GPU half (same date): the batched and per-eval DGKS retry used to restart
from the residual that the f32 projection sgemm left. That residual carries
out-of-span noise of ~eps_f32·√m·‖T‖, which is eps_f32·√m·κ relative on a
cancelling column. No further projection removes it. The retry now recomputes
the f64 `B·x` of each flagged column (`refill_widen_kernel`, the same f32
product as the fill). Then it runs both passes in f64 against the gathered
first-pass `T`. This takes three Dgemms at width `fired`, where it used to
take two.

`CudaKernelsTest.LinearDsseMatchesOracleCollinearLargeBasis` (n=6000, m=400,
uncentered, default blocked-f32 `T`) ran on the sm_120 box. Against the
span(`Bo`) oracle, GPU eval / eval_batch gave median 2.6e-7, max 7.5e-6
relative (CPU: 2.8e-7 / 1.1e-5). The old retry gave median 6.7e-4 / 1.1e-3,
max 0.12 / 0.24. Neither half changes the loose GPU-vs-CPU A/B of the hinge
sweep (`CudaSweepTest.MatchesCpuEvalLargeBasis`, m=260: max rel 6.1e-2 before
and after, pairs > 1e-3 34 → 32, differing cuts 9 → 6). That spread comes from
the f32 projection on non-retried columns near `HINGE_DEN_REL`, not from this
change.

## Performance note (2026-11-04): closed-form linear ΔSSE (CPU `linear_only`)

On the CPU, `eval(linear_only)` calls `mars::linear_dsse` instead of
`orthonormalize()` and a dot. It uses `T = BoᵀBx` (Phase 1), plus `‖Bx‖²` and
`<Bx,y>`, which the fill computes on the way. It scores:

    den  = ‖Bx‖² − TᵀT + TᵀET
    u    = <Bx,y> − Tᵀybo + TᵀE·ybo
    ΔSSE = u²/(den+tol)

This is the projection onto span(`Bo`) with the exact Gram `I + E`, to first
order. The dropped term is ~‖E‖²κ², ~5e-9 at the gate. There is no
projection, no DGKS retry, no normalize and no f32 rounding of the residual.

Columns with κ² = ‖Bx‖²/den > `LINEAR_KAPPA2_MAX` (1e6) fall back to the
explicit path. The f64 cancellation in `den` costs ~eps_f64·√n·κ² relative,
so the gate keeps that under ~1e-7 at n=5e5 (observed: 3e-10 at κ² ~ 7e4,
n=4096). The closed form needs the full `E`. Its diagonal alone (the coherent
intercept defect) left errors up to 1.7e-3 in a numpy model.

Accuracy against the span(`Bo`) oracle (n=2e4, m=120): median 4.5e-9 /
1.1e-12, max 8.5e-7 / 1.5e-10 for inputs with mean/std 3 / 0. The explicit
path gives median ~7e-8, max ~1.1e-5.

Speed, on one core, n=2e5, m=80, p=16, with two noisy back-to-back runs each:

- Uncentered: 8.1 / 10.8 → 3.7 / 4.1 s (2.2–2.6×). The DGKS retry is gone.
- Centered: 3.9 / 5.7 → 3.6 / 4.0 s (~1.1–1.4×). Phase 2a was the cheap half,
  so Phase 1 was nearly the whole cost. Phase 1 was store-bound then. It is
  register-tiled now (next note).

The accuracy of `T` is load-bearing, because `den` takes a `T` error at first
order. So the blocked-f32 `T` of the GPU (~2e-7·κ² relative at n=5e5) cannot
feed the closed form. The GPU uses the closed form only with its own f64 T
cache (see the GPU T cache note below).

Tests: `KernelsTest.LinearDsseMatchesExactProjection` (closed form, high κ,
fallback with a residual, in-span, zero column) and the tightened
`MarsTest.LinearDsseMatchesOracleOnUncenteredInputs`.

## Performance note (2026-11-04): register-tiled Phase 1

`bo_t_bx` computes `T = BoᵀBx` with f32 inputs and f64 accumulation. It walks
the rows in 128-row panels. For each panel, it packs the `Bo` rows as f64 in
12-row k-tiles and widens the `Bx` columns. It accumulates a 12×4 block of `T`
in YMM registers across the panel: 12 accumulators, 3 `Bo` vectors and 1
broadcast use all 16 registers. It adds the block to `T` once per panel. The
old loop stored a `T` element on every FMA. Calls with fewer than 4 columns
(small DGKS retries) keep the old loop. The sums become two-level, so `T` is
not bit-identical to before. It is slightly more accurate. All tests are
unchanged.

`bench_sweep 500000 {100,250}`, one core, interleaved A/B under heavy shared
load: `eval(linear)` went 0.63 → 0.30 s at m=100 and 4.8 → 1.7–2.2 s at m=250
(2.0–2.2×, on top of the closed form). `eval(hinge)` gains ~10%, because it
shares Phase 1. The kernel reaches ~15 GFMA/s at m=250, ~60–80% of the AVX2
peak of one core.

Tried and rejected:

- An AVX-512 16×4 tile: 15–30% slower, the same result as the 2026-05-16 note.
- Panel rows 64/256/512: no difference within the noise.
- An 8×4 tile: ~10–15% slower than 12×4. Re-check this on a quiet box.

## Performance note (2026-11-04): `linear_only` T cache (CPU)

`Bo`, `B` and the scaled X never change. So `T[r, (k,c)] = <bo_r, fl(b_k·x_c)>`
never changes once computed. `MarsAlgo::eval_linear_cached` keeps a `LinCache`
per X column c. It holds the `T` column of every parent that the mask has
requested, plus `‖Bx‖²`, `<Bx,y>`, `TᵀT`, `TᵀET` and `Tᵀybo`. Each eval does
three things:

1. It extends the live parents by the rows appended since the last eval of c
   (`mars::cross_rows`). This is one pass over their `B` columns, and it forms
   the f32 product the same way the fill does. An unrounded `B·(bo⊙x)` GEMM
   would read `B` once for all c, but it would perturb `den` at first order.
2. It adds a full Phase 1 column for newly requested parents.
3. It scores in closed form at O(m) per candidate. Only `TᵀE·ybo` is
   recomputed.

Per X column per epoch, this costs O(n·m) instead of O(n·m·p).

When the explicit fallback finds a candidate in span(`Bo`) (residual ≤ tol),
the cache marks it dead. The span only grows, so the candidate scores 0 for
good, and the cache stops extending it. Without this, every later epoch proved
each appended (c, k) pair degenerate again (projection and DGKS retry). That
cut the gain from ~5× to 2.5×.

Memory: up to `max_terms²` f64 per X column. The cache is on when that worst
case fits `MARS_LINEAR_CACHE_GB` (default 8, 0 disables it).

Whole `fit(linear_only=True)`, n=2e5, p=16 uncentered inputs, one core, under
heavy shared load:

- 60 terms: 13.5 → 2.8 s (eval 13.0 → 2.3 s).
- 120 max terms (stops at 72): 23.2 → 4.0 s (eval 22.6 → 3.4 s).

The models are identical. What remains per column per epoch is the Phase 1
column of the new parent and the row extension. A single column takes the
store-bound axpy loop. `MarsTest.LinearCacheMatchesUncached` drives both paths
through 79 lagged, randomly masked epochs. The two stay within 3e-8 relative
of each other. The final scores are within median 4.5e-10 / max 2e-8 of the
oracle. The next note covers the GPU half.

## Performance note (2026-11-04): `linear_only` T cache (GPU)

This note covers `cuda/linear_cache.cu`. When `MARS_LINEAR_CACHE_GB` allows,
`eval_batch()` keeps the same cache on the device. It has one dense slot per
(X column, parent): an f64 `T` column of `max_terms` rows plus the five
scalars. If the allocation fails, it falls back to `orthonormalize_batch()`.
Each call does the following:

- One f64 kernel extends every live slot by the Bo rows appended since the
  last call. One thread per slot walks a row chunk. It forms the f32 product
  the same way the fill does, with f64 atomics across chunks and up to 4 rows
  per launch.
- A warp per slot updates TᵀT / TᵀET / Tᵀybo row by row. The kernel reads only
  the upper triangle of `E`, so only the new columns of `E` are uploaded.
- Newly requested slots get a fill and an f64 `cublasDgemm`.
- A warp per candidate scores the closed form.
- Candidates with κ² > `LINEAR_KAPPA2_MAX` go through `f64_reproject`. This
  function holds the two f64 passes of the DGKS retry, factored out of
  `project_reduce` and shared. These candidates score `<r,y_res>²/(s+tol)` in
  f64 and die when `s <= tol`.

This path never uses the blocked-f32 `T`, because `den` takes `T` errors at
first order.

Whole `fit(linear_only=True, cuda=True)` on the sm_120 box, uncentered inputs:

- n=2e5, p=16, 72 terms: 1.91 → 0.90 s (eval 1.07 → 0.15 s).
- n=5e5, p=50, 53 terms: 5.12 → 1.78 s (eval 3.66 → 0.33 s). The parts:
  extension 52 ms, fresh slots 74 ms, scoring 2 ms, fallback 106 ms for 79
  candidates, all dead.

The models are identical with and without the cache. Most of the cost of the
uncached path was the DGKS retry (2.8 of 3.6 s), which fires on ~2/3 of
uncentered candidates. After this change, the CPU `append()` bound the fit
(~0.84 s of the 1.78 s). The next note threads it.

`CudaKernelsTest.LinearCacheMatchesCpuOverEpochs` drives the device cache
against the CPU cache on one MarsAlgo over a 90-term fit. It uses random
masks, inactive X columns, lagged calls (multi-row extensions) and double
appends. The two caches stay within 4.2e-8 relative over 6305 comparisons
(931 candidates are 0 on both). The final scores are median 7.1e-10 / max
1.9e-7 from the span(`Bo`) oracle. The same change clamps the batch capacity
`p_cap` to 65535 (`grid.y`).

## Performance note (2026-11-04): threaded `append()`, dead-on-append

With the T caches, `append()` became the largest cost per epoch of a
`linear_only` fit. It took 12–20 ms per call at n=5e5, single-threaded, about
half of a GPU fit. Its row passes now run over fixed 4096-row blocks
(`mars::row_blocks`, `ROW_BLOCK`) on the `threads` OpenMP threads that `fit()`
passes (`append(..., threads)`). The binding resolves ≤ 0 the same way as for
`eval()`. Each reduction is formed per block and combined in block order. So
B, Bo, the MSE and all downstream scores are bit-identical for any thread
count (`MarsTest.AppendIsThreadCountIndependent`). One sweep
(`mars::store_col`, which replaced `gram_col`) produces the new Bo column, its
Gram column for `E` and the new `ybo` entry. The `y_res` update counts the
support in the same pass.

With n=5e5 and 53 appends, the total was 634 ms at 1 thread (839 before the
fusion), and 260 / 131 / 79 / 65 ms at 4 / 8 / 16 / 32 threads. The 16- and
32-thread runs were unpinned. Pinned to 16 busy cores of the shared box, it
collapsed to 50 ms per call. So oversubscription hurts here, as in `eval()`.
The whole CPU fit (n=2e5, p=16, 72 terms, 16 threads) went 1.37 → 0.6 s, with
an identical model.

**Dead-on-append.** The linear candidate (c, k) that `append()` just committed
is the new B column bit for bit, so it is in span by construction. `append()`
only records the term in `MarsData::lin_x` / `lin_b` (-1 for the intercept and
hinges). Each cache marks the slot dead itself when it catches up with that
row. The CPU cache does this per X column in `eval_linear_cached`, and the
device cache does it in `linear_cache_eval`. So neither cache has to prove the
slot dead through the explicit fallback, and neither fills dead slots.
Candidates that reach the span by other routes (b_j·x_c·x_c' reached in both
orders) still take the fallback.

`append()` holds no cache or GPU logic. The CPU and GPU paths share only
`MarsData`. `MarsData::lin_cache` (the `MARS_LINEAR_CACHE_GB` budget check)
switches each cache on independently.

GPU `fit(linear_only=True, cuda=True)`, n=5e5, p=50, 53 terms: 1.78 → 0.92 s
with the cache, identical model. Orchestration went 1.37 → 0.49 s. The
fallbacks went from 79 to 28 candidates and from 106 to 44 ms. 52 slots died
on append. Of the 0.32 s eval, `context_sync_basis` is now the largest piece
(~130 ms). It is a single-threaded strided gather of each new `Bo` column from
the row-major host copy (TODO.md 1). Keep that fix inside the CUDA path. The
CPU path must not carry work for the GPU.

## Performance note (2026-10-23): `expand()` is a row-blocked C++ kernel

`mars.expand()` used to build `B` one column at a time in numpy, on one core.
Each hinge column took three temporaries, so ~4 passes of memory traffic per
column. It now calls `marslib.expand()`. This kernel splits the rows into
blocks, sized so that all `m` columns of a block fit in ~256 KB of L2. Inside
each block it walks the nodes in index order. Because `basis[i] < i`, every
parent block is still in cache when its children are formed. So the
parent/child dependency costs no second pass and no synchronization. The
OpenMP loop runs over independent row blocks. The DRAM traffic is one read of
the X columns that the model uses plus one write of `B`.

The kernel takes `X` and `B` with arbitrary strides. So `X` can be C- or
F-ordered, and `B` comes back in the `order` that the caller asked for. For a
column-major `B`, a contiguous, vectorized column loop fills it in place. For a
row-major `B`, the same loop computes into a per-thread column-major tile. The
kernel then scatters the tile out in 16×16 sub-blocks (`transpose_tile`).
Computing straight into the strided rows was ~3× slower per thread. That held
whether the loop walked by column (a cache-line fill per element) or by row
(scalar, ~4 cycles/element). The scalar transpose costs ~1 cycle/element. An
AVX 8×8 shuffle transpose is the obvious next step if single-thread C-order
ever matters.

The arithmetic is in the dtype of X (f32 or f64), and the cut is rounded to
that dtype first. This matches how `append()` forms the column that `fit()`
scored. The pytest suite checks bit-identity against a dtype-faithful numpy
reference. The thread count follows `eval()`: all cores, capped at 64, and
clamped to the block count. The main thread polls for Ctrl-C every 256 blocks.

`tests/bench_expand.py` times the old numpy loop against the kernel at several
thread counts, in both orders. Each call gets a fresh `B`, so the timings
include page faults. On the EPYC box at n=4e6, m=100, p=16, f32 (`B` = 1.6 GB):

| threads | numpy loop | order="F" | order="C" |
|--------:|-----------:|----------:|----------:|
|       1 |    0.78 s  |   0.157 s |   0.274 s |
|       8 |            |   0.027 s |   0.036 s |
|      16 |            |   0.022 s |   0.018 s |
|      32 |            |   0.020 s |   0.014 s |

Past ~16 threads, both orders sit on the memory/page-fault wall (73–114 GB/s
written). The F-order plateau is lower. The likely reason is that each thread
writes `m` separate 2.5 KB column segments per block, instead of one
contiguous run.

## Benchmarking note

On the shared EPYC server, timings differ by ±20% between cores and between
concurrent runs. That is enough to invert small A/B results. Build each
variant as its own binary and pin it with `taskset -c <one core>`. Run the
variants back to back on that core, and diff the `bench_sweep` dump files for
bit-exactness.

The basis of the bench must stay well conditioned. Random hinges on random
parents make the summed delta-SSEs noise-dominated and useless for an A/B.

A perf benchmark must also exercise the DGKS retry, or it measures a path that
production never takes. The random-`Bo` benches never fire it. In a 2026-11-04
numpy emulation, a fit-like basis on uncentered features (mean/std = 3) fired
it on 66–89% of candidates. The same offset doubled the CPU `eval(linear)`
time (3.8 → 7.6 s, n=2e5, m=80, p=16, one core). The 2026-06-17 GPU profile
had DGKS at 19%. `CudaKernelsTest.BatchDgksRetryMatchesPerColumn` covers the
batched retry.

For whole `linear_only` fits, `tests/bench_linear.py` (`--cuda` for the GPU)
A/Bs the T cache against `MARS_LINEAR_CACHE_GB=0` in one process. It checks
that the models match. `tests/bench_eval.py` is the whole-fit bench for hinge
fits (`--cuda`, `--linear-only`). Set `MARS_CUDA_PROFILE=1` for the per-phase
GPU breakdown.
