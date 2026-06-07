# Performance Notes — FasterLivePortrait-MLX

> **2026-05 update — batched warp + exhaustive warp post-mortem.** A later
> investigation (in-process, thermal-controlled benchmarking) revised several
> conclusions below. Read ["Batched warp (2026-05)"](#batched-warp-2026-05)
> first; where it conflicts with the original text, the newer section wins.
> TL;DR:
> - warp's cost is **mask Conv3d (58%) + hourglass (36%)**, *not* `grid_sample`
>   (<1%, despite the old "hottest kernel" claim).
> - batching warp is a real but modest **~14%** on M1 Pro (plateau B≈4–6);
>   **SPADE** batches far better (**+41%**) and rides the same `predict_batch`.
> - **fp16 dtype for the warp stage** is a genuine **~1.12×** *and more
>   accurate* than bf16 (warp has no overflow; the fp16 NaN issue is SPADE-only).
> - the experimental "fused" env flags give **no** steady-state speedup
>   (single-process gains were thermal/allocator noise).
> - the mask conv is at a **structural OC=22 wall (~1.1 TFLOP/s)**, not MLX
>   slack: confirmed by roofline, 5 custom Metal kernels (all ≤ the library),
>   low-rank (full-rank), CPU (swaps), and **torch-MPS (same wall, framework-
>   independent)**. Native conv3d is worse only because MLX lacks a good KD=7
>   kernel — `packed2d` already routes around it.
> - net realizable warp ceiling without quality loss: **fp16 × batch ≈ 1.3×**.
>   Bigger wins live outside warp (SPADE), off M1 (M3/M4 matmul), or behind
>   retraining (3×3 mask head). Temporal/spatial shortcuts all break eyes/mouth.


Summary of benchmarks and dtype/profile investigations performed on this
fork. Written for a future Claude agent picking up perf work — gives you
the current numbers, what was tried, what failed, and where the realistic
headroom sits.

## Setup

- Hardware: **Apple M1 Pro, 16 GB unified memory**, 8-core CPU (6P+2E), 16-core GPU.
- macOS: 14.5+ (Metal 3.2 toolchain, Xcode 16+ — see [CLAUDE.md](CLAUDE.md) "Platform requirements" for why this matters; older toolchains fail with "lambda expressions are not supported in Metal").
- MLX: `mlx==0.31.2` / `mlx-metal==0.31.2` (pinned in `uv.lock`).
- Python: 3.12.
- Default MLX profile used unless noted: `quality`.
- Default dtype layout (from `configs/mlx_infer.yaml`):
  - `warping_spade`, `motion_extractor`, `app_feat_extractor`: **bf16**
  - `landmark`, `face_analysis`, `stitching` MLPs: **fp32**

All "honest" numbers below have `FLP_MLX_TEMPORAL_WARP_INTERVAL=1` and
`FLP_MLX_CACHE_SOURCE_GAUSSIAN=0`, i.e. no temporal reuse and no
per-source kp-gaussian cache.

## Component cost breakdown (quality bf16, B=1)

| Component | p50 | FPS | Notes |
|---|---|---|---|
| `motion_extractor` (ConvNeXt-v2 tiny) | 11.6 ms | 86 | Per driving frame |
| `appearance_feature` (3D U-net) | 29.8 ms | 33 | One-shot per source, NOT per frame |
| **`warping` (DenseMotion + grid_sample_3d)** | **282 ms** | 3.5 | Per driving frame |
| **`SPADE` decoder** | **215 ms** | 4.6 | Per driving frame |
| `landmark` (with letterbox preprocessing) | 15.5 ms | 65 | — |
| `stitching_mlp` | 0.24 ms | 4150 | Trivial |
| **warp+SPADE total (per frame)** | **~497 ms** | **2.0** | Dominates everything else |

The pipeline is **completely dominated** by `warping + SPADE` at ~500 ms
out of ~510 ms total per-frame inference cost. Everything else combined
is in the noise.

With `FLP_MLX_CACHE_SOURCE_GAUSSIAN=1` (the default in quality, correct
for production since kp_source is fixed per source image) warping drops
to ~250 ms → full pipeline ~470 ms.

## Batch scaling (B=1..5, per-frame after dividing by B)

True batching (bypassing the public `predict()` API which hardcodes B=1
via `[0]` indexing — see `mlx_warping_spade_model.py:268`):

| Component | B=1 | B=5 | Speedup |
|---|---|---|---|
| `motion_extractor` | 11.5 ms | 9.5 ms | **+22%** |
| `appearance_feature` | 29.4 ms | 28.4 ms | +3% (negligible) |
| `warping` | 283 ms | 269 ms | **+5%** (in noise) |
| `SPADE` | 223 ms | 158 ms | **+41%** |
| `landmark` (net only) | 12.8 ms | 10.1 ms | +27% |

**Takeaway:** `warping` is fully compute-bound on M1 Pro at B=1 — batching
gives nothing. `SPADE` has room and gains ~40% throughput at B=5. But
since `warping` is half the cost and doesn't batch, the **whole pipeline
only gains ~15–20% from batching**, not the 5x naïve hope.

Public `predict()` API does NOT support batching as of writing — it
calls `[0]` on the output. Would require an API change to expose.

## Profile comparison

| Profile | Per-frame avg (calc) | Behavior |
|---|---|---|
| `quality` | ~470 ms (2.1 fps) | warp recomputed every frame |
| `speed` | ~250 ms (4.0 fps) | warp recomputed every 2nd frame, adaptive threshold |
| `turbo` | ~177 ms (5.6 fps) | every 3rd frame |
| `ultra` | ~85 ms (12 fps) | every 8th frame, larger threshold |
| `reference` | ~535 ms | all fusions, compile wrappers, packed/tensorops backends OFF |

`speed`/`turbo`/`ultra` work via **temporal warp reuse** — the warped
feature volume is cached and reused for N frames, then SPADE runs on
the cached value. Implementation: `_warping_out()` in
`mlx_warping_spade_model.py:204`.

**Cost:** N consecutive output frames are **bit-identical** (same warped
feature → same SPADE input → same output). The adaptive threshold
(`FLP_MLX_TEMPORAL_WARP_THRESHOLD`) force-refreshes the cache when
keypoint motion exceeds it, so sudden head movements don't get "stuck".

This trades per-frame freshness for throughput. Fine for webcam/realtime
where 30+ fps perception matters more than per-frame uniqueness; visible
as stutter on offline videos with fast motion at `ultra`.

`reference` is barely slower than `quality` (~7% on SPADE, none on
warping). The "fancy" backends (`packed2d`, `tensorops`, fused
deformation, fused sparse sample) tune SPADE-side things but do NOT
materially help warping in the `quality` config.

## Dtype investigation (warp + SPADE, B=1, no cache)

| Regime | warp | spade | sum | Accuracy vs bf16 |
|---|---|---|---|---|
| **bf16** | 282 ms | 215 ms | **497 ms** | baseline |
| fp16 (SPADE upcasts to fp32) | 276 ms | 361 ms | 637 ms | mean Δ=1.1%, max Δ=52% |
| fp16 (no upcast) | 318 ms | 208 ms | 526 ms | **NaN on real inputs** |
| fp32 | 272 ms | 355 ms | 627 ms | reference |
| fp16-warp + bf16-SPADE (hybrid) | 256 ms | 217 ms | **473 ms** | mean Δ=0.6% |

### Critical finding: SPADE fp16 upcast is required on Metal

The upcast at `mlx_modules/spade_generator.py:106-114` (SPADEResnetBlock
runs inner ops in fp32 when input is fp16) is **not paranoia** — it is
needed for correctness on Metal:

- Tested on a real source (`assets/examples/source/s10.jpg`) with real
  appearance-extracted feature volume (`f_s` range −32.75..+17.75,
  std=3.83). Disabling the upcast produces **NaN** at the output.
- Root cause: MLX Conv2d on Metal does **not** silently accumulate fp16
  in fp32 the way PyTorch + CUDA autocast does. The 9-tap 3×3 conv at
  G_middle_4 hits fp16 max (`sqrt(65504)≈256` per accumulator slot) and
  overflows. Comment in source is accurate.
- This explains why a developer used to CUDA autocast may expect fp16
  to "just work" — it doesn't on MLX/Metal.

### Why bf16 wins overall

bf16 has the wider exponent range (same as fp32) which keeps SPADE
stable natively, AND `FLP_MLX_SPADE_BF16_NATIVE_NORM=1` skips the fp32
upcast that fp16 needs. Net result: bf16 is **both faster and more
accurate** than fp16 on this pipeline on Metal. The project's default
is correct.

### Hybrid fp16-warp + bf16-SPADE

Looks tempting (−5% wall-time, mean output drift 0.6%) but would
require:
1. Separate `warping_dtype` / `spade_dtype` fields in
   `MlxWarpingSpadeModel`.
2. An explicit cast on the warped feature between the two stages.
3. Validation on real video, not just one frame.

Probably not worth the complexity for a 5% wall-time win when temporal
warp reuse already gets you 2–6x.

## Things that did NOT help

- **`mx.compile` on warping** (`FLP_MLX_COMPILE_WARPING=1`): zero
  speedup (282 → 283 ms). MLX compile cannot fuse across the custom
  `mx.fast.metal_kernel` ops that warping is built on.
- **`reference` profile** (all fusions OFF): essentially the same
  warping time. The project's optimizations are SPADE-side tuning, not
  warping-side. Warping cost is the raw MLX baseline.
- **fp16** (see above) — slower or NaN.
- **True batching** for `warping` (B>=2): GPU already saturated at B=1.

## Where the actual headroom is

Roughly **1.5–2x of implementation slack** vs theoretical compute
budget. Reference: linear-scaling from upstream PyTorch+TensorRT on
RTX 3090 (~40 ms per frame full pipeline) to M1 Pro (compute ratio
~6.8x) predicts ~270 ms; we see ~470 ms. The gap is real but not huge.

The slack is **not** in Python or env-flag tuning. It is in the
custom MSL kernels under `src/models/mlx_modules/`:

- **`grid_sample.py`** — `mx.fast.metal_kernel` for 3D grid sampling.
  Hottest single kernel in `warping`. Likely no threadgroup memory,
  no SIMD-group reduction, plain gather. Realistic 1.5–2x available
  if rewritten properly (tiled threadgroup, channel-vectorized).
- **`mask_conv.py` / `motion_kernels.py`** — custom Conv3D and
  fused softmax-deformation. Same story.
- **`tensor_ops.py`** — TensorOps backends are used as alternatives
  to MLX-native ops; some are wins, some are not, see SWEEP_VARIANTS
  in `scripts/bench_mlx_pipeline.py`.
- **`util.py:conv3d_via_2d`** — Conv3D decomposed through 2D convs
  because native MLX Conv3D was slow when this was written. May be
  worth re-testing on current MLX (`FLP_MLX_CONV3D_BACKEND=native|auto`).

Cheaper paths to "more FPS" that don't require kernel work:
1. **M2/M3/M4 hardware** — same code, 1.5–3x faster GPU, better bf16.
2. **`turbo`/`ultra` profile** — 3–6x via temporal reuse, with the
   bit-identical-frames caveat.
3. **Wait for upstream MLX** to ship faster `grid_sample_3d` /
   `conv3d` and remove the need for these custom kernels.

## Bench scripts left for re-running

The pre-existing `scripts/bench_mlx_pipeline.py` has **stale torch
checkpoint paths** (`./checkpoints/liveportrait_torch/*.pth`) and won't
run as-is in the MLX-only runtime. Use `--component` if you fix the
paths to point at the HF-cache `.npz` files instead.

One-off bench scripts written during this investigation
(`/tmp/bench_batch.py`, `/tmp/bench_pure.py`, `/tmp/bench_configs.py`,
`/tmp/bench_fp16.py`, `/tmp/bench_fp16_real.py`) demonstrate the
methodology — they load models once in-process (no subprocess
overhead — DO NOT loop over profiles via `subprocess.run`, that hit
~20 min runs because of MLX import + Metal kernel JIT every
subprocess), bypass the public `predict()` to enable B>1, and disable
caches explicitly via env. They are NOT checked into the repo; recreate
from this doc if needed.

Always set MLX profile via `apply_mlx_profile(...)` **before** importing
any model module — env vars are read at import time
(`src/utils/mlx_profiles.py` comment confirms this).

## Batched warp (2026-05)

Work to warp 5 driving frames against one source in a single batch.
Entry points added to `MlxWarpingSpadeModel`:

- `warp_batch(f_s, kp_s, kp_d)` — batched **WarpingNetwork only** (no
  SPADE). `f_s`/`kp_s` are one source (`N=1`), `kp_d` is `(B, num_kp, 3)`
  stacked driving keypoints. The source is `broadcast_to` the batch (not
  tiled), so it stays resident once. Returns the warped feature
  `(B, H, W, C)`. Temporal reuse is bypassed (every element is fresh).
- `predict_batch(f_s, kp_s, kp_d, ...)` — `warp_batch` + SPADE, returns
  `(B, H, W, 3)` uint8/float crops. For offline video; realtime keeps
  `predict()`.

Both are **bit-exact** vs the per-frame `predict()` path (verified:
`tests/test_mlx_runtime.py::test_warp_batch_matches_per_frame_warp` and
`::test_predict_batch_matches_per_frame_predict`, max diff = 0). The whole
`warping` / `dense_motion` / `mask_conv` / `grid_sample` stack was already
batch-generic (everything keys off `shape[0]`), so no kernel changes were
needed for correctness.

### Measured warp batch scaling (M1 Pro, bf16, in-process, interleaved)

Honest steady-state numbers. **Methodology matters here**: measuring each
config in its own process gave wildly inconsistent results (warp at B=5
read anywhere from 240 to 348 ms/frame run-to-run) due to thermal drift and
cold-allocator pool growth. Loading the model once and interleaving trials
across batch sizes collapses that noise.

| B | warp /frame | speedup |
|---|---|---|
| 1 | ~320 ms | 1.00x |
| 2 | ~289 ms | 1.11x |
| 4 | ~283 ms | 1.13x |
| 5 | ~283 ms | 1.13x |
| 6 | ~275 ms | **1.16x** |
| 8–12 | ~280–285 ms | plateau/slight regress |

**Takeaway:** warp batching is worth ~13–16% on M1 Pro and plateaus at
B≈4–6 (B=5 is near-optimal; higher B only costs memory). Warp is
compute-bound, so this is the realizable ceiling from batching alone.

### Corrected warp profile (B=5, where the time actually goes)

Per-substep, whole warp = ~1195 ms (239 ms/frame):

| Step | ms | /frame | share |
|---|---|---|---|
| **mask Conv3d (packed2d)** | 700 | 140 | **58%** |
| **hourglass (3D U-net)** | 434 | 87 | **36%** |
| occlusion conv2d | 32 | 6.4 | 3% |
| sparse + deformed + warp-out grid_sample | ~10 | 2 | <1% |
| compress / sparse-motion / softmax-deform | <15 | — | ~1% |

This **contradicts** the older "Where the actual headroom is" section,
which named `grid_sample.py` the hottest kernel. It is not — the trilinear
samplers are negligible. The cost is the two big 3D convolutions:

- **mask Conv3d** — `Conv3d(in=142, out=22, k=7×7×7, pad=3)`. Backends
  measured: `packed2d` 700 ms (best, current default), `packed2d_stack`
  700, native `nn.Conv3d` 724, `conv3d_via_2d` 728, **`tensorops`
  (Metal-4 cooperative matmul) 1895 ms (worse on M1 — no hardware matrix
  units; emulated)**, naive `metal-direct` 23661 ms (catastrophic). Padding
  OC 22→32/48/64 to fill GEMM tiles gave 1.00x/0.50x/0.62x — the conv2d is
  bound by the IC=994 reduction, not the thin output. ~507 GFLOP/s
  effective (≈10% of peak); the slack is inside MLX's `conv2d` for this odd
  fat-input/thin-output shape, not reachable by env tuning.
- **hourglass** — native conv3d (440) ≈ auto (432) < 2d-decomposed (544).
  Current default is already best.

### fp16 for the warp stage — a real win (corrects the old dtype section)

The "Dtype investigation" section below concluded fp16-warp ≈ bf16-warp
(276 vs 282 ms) and treated fp16 as a loss. **That was thermal noise from
separate-process measurement.** In-process, interleaved, B=5 (40 iters,
min/p50/p90 spread ~1%):

| warp dtype | ms (B=5) | /frame | vs bf16 | accuracy (maxΔ/meanΔ vs fp32) |
|---|---|---|---|---|
| bf16 | 1207 | 241 | 1.00x | 0.172 / 0.0127 |
| **fp16** | **1081** | **216** | **1.12x** | **0.029 / 0.0019** |

So for the **warp stage specifically**, fp16 is *both* ~1.12x faster *and*
~6–7x closer to fp32 than bf16. The accuracy win is because the warp
activations stay inside fp16's range — there is **no overflow in warp**; the
fp16 NaN problem documented below is **SPADE-only** (the 9-tap conv at
G_middle_4). Verified: no NaN/Inf in warp at fp16 on realistic inputs.

This makes a **hybrid fp16-warp + bf16-SPADE** path attractive: ~1.12x on
the warp half (stacks with the ~1.14x batch gain) at *better* warp accuracy,
with SPADE kept at bf16 to avoid its overflow. Cost: separate
`warping_dtype` / `spade_dtype` and an explicit cast on the warped feature
between the two stages. The old section dismissed this as "5%, not worth
it" — that estimate was on noisy whole-pipeline wall-time; the clean
warp-isolated number is 12% and the accuracy improves, so it is worth
re-considering (not yet implemented).

### Things that did NOT help (re-confirmed in-process)

- **`FLP_MLX_FUSED_SPARSE_SAMPLE` / `FUSED_HOURGLASS_INPUT` /
  `FUSED_DEFORMATION` / `WARP_OUT_BACKEND=c4`** — individually and combined,
  **0–1% in steady state**. They are numerically within bf16 noise of the
  standard path (the fused full-combo and standard both deviate from an
  fp32 reference by ~0.014 mean / 0.24 max on random N(0, 3.83) inputs —
  same envelope, just different float-accumulation order; bit-exact for
  batch consistency). The big single-process swings that made them look
  like wins/losses were thermal. Leaving them off (project default) is fine.
- **OC padding** on the mask conv — no help (see above).

### Mask Conv3d is at its floor — micro-opts and low-rank both fail (fp16, B=5)

The mask conv (58% of warp) was attacked directly. Nothing moved it:

- **Micro-opts** (contiguous input/weight, splitting the K=994 reduction into
  2–4 summed conv2d, `mx.compile`): all within 1–2% of the 622 ms baseline.
  MLX's `conv2d` is already at the floor for this fat-in/thin-out shape.
- **Low-rank (Tucker) factorization** — the only path to *fewer* FLOPs — is
  not available: the learned 7×7×7 kernel is essentially full-rank. HOSVD
  energy along the input-channel mode needs **rank 118/142 for 95%** energy
  (136/142 for 99%); the output-channel mode needs 20/22. A Tucker-2 factor
  (1×1×1 reduce → 7×7×7 → 1×1×1 expand) only beats the baseline FLOPs for
  rank ≥ ~48, but accuracy needs rank ≥ ~118 → the accuracy-preserving
  factorization is *slower* (0.76x). The kernel uses its full capacity.

Conclusion: on M1 the mask conv is irreducible without changing the model
(smaller kernel / retraining). hourglass (36%) is likewise on MLX's native
conv3d floor. **fp16 (~1.12x) + batch (~1.14x) is the realizable warp
ceiling on this hardware (~1.3x combined vs bf16 B=1); there is no further
kernel win.**

#### Empirical roofline + custom-kernel attempts (the OC=22 wall)

Measured on M1 Pro, fp16, B=5:

- MLX achievable GEMM peak (square fp16 matmul, 4096³): **4.1 TFLOP/s**.
- mask conv (OC=22, 7×7 packed2d): 617 ms = **1.14 TFLOP/s = 28% of that**.
- Sweeping output channels (input 80×64×64×994, varying OC, fixed everything
  else) shows efficiency is governed **entirely by OC, not kernel size**:
  OC=22 → ~1.1 TFLOP/s; OC=64 → ~2.1; OC=256 → ~2.2. Spatial size
  (1×1/3×3/5×5/7×7) does not change TFLOP/s at fixed OC. The thin output
  dimension (N=22 in the implicit GEMM) underfills 32–64-wide matmul tiles.

Three hand-written Metal kernels were prototyped to beat MLX's `conv2d` on
this exact shape; all lost:

| kernel | vs packed2d | note |
|---|---|---|
| `tensorops` (Metal-4 cooperative matrix) | 0.33x | wrong strategy for thin N; no matrix HW on M1 |
| naive reduction (1 thread/position, 22 acc) | 0.42x | no cross-thread input reuse → DRAM-bound |
| tiled (16×16 out tile, per-channel TG cache) | **0.90x** | best; correct; fp32 accumulate |

The tiled kernel (fp32 accumulate) is *more accurate* than packed2d
(maxΔ 0.065 vs 0.185 vs an fp32 reference) but ~10% slower; channel-chunking
to cut threadgroup barriers did not break past it — barriers were not the
limit. A 4th attempt, a true **SIMD-group reduction** (`simd_sum`, IC
partitioned across 32 lanes, one SIMD group per output), was the *worst*
(0.34x): the 22 per-output `simd_sum`s plus the low per-lane arithmetic
(IC/32 ≈ 4.4 channels/tap) dominate.

**fp16 vs fp32 accumulate (the speed/accuracy knob).** Switching the tiled
kernel's accumulator from fp32 to fp16 finally beats MLX — **1.21x** (mask
627→521 ms), because 22 fp16 accumulators halve register pressure (better
occupancy) and use the faster fp16 ALU. But a single fp16 accumulator over
the 48706-term reduction loses precision badly (swamping): mask logits
maxΔ jumps to 20, and **end-to-end the final crop degrades visibly** — max
87/255 pixel delta, mean 1.8, 14% of pixels off by >3 levels (random-input
worst case). A **hybrid** (fp16 multiply per spatial tap, flush to an fp32
master each channel) keeps accuracy (final crop max 24, mean 0.5, 0.45% of
pixels >3 levels) but is only **1.05x** (mask 627→597) → ~3% on warp.

Bottom line: a custom kernel *can* beat MLX's packed2d, but only the
accuracy-destroying fp16-accumulate version gives a real margin (1.21x), and
its output is visibly wrong; the accuracy-safe version is ~1.05x → ~3% on
warp, below the bar for shipping a hand-written, shape-specific, per-chip-
tuned Metal kernel into the runtime. **Keep MLX `packed2d`.** Note this is
distinct from running the whole warp in fp16 *dtype* (the ~1.12x, accuracy-
*improving* win above) — there MLX's own conv accumulates correctly; the
breakage is only when *we* hand-accumulate in fp16.

Prototypes (not checked in): `/tmp/proto_mask_kernel.py` (naive),
`/tmp/proto_mask_tiled.py` (tiled fp32), `/tmp/proto_mask_tiled2.py`
(channel-chunked), `/tmp/proto_mask_simd.py` (SIMD-group reduction),
`/tmp/proto_mask_acc.py` (fp32/fp16/hybrid accumulate),
`/tmp/e2e_mask_acc.py` (end-to-end pixel impact), `/tmp/roofline_mask.py`.

### Why native conv3d is slow, and why packed2d is optimal (KD/OC scan)

The reason the project uses the packed2d "Conv3d-as-Conv2d" trick became
concrete. Native `nn.Conv3d` (142→22) efficiency vs depth-kernel KD (fp16, B=5):

| KD | native | packed2d | native TFLOP/s |
|---|---|---|---|
| 1 | 102 ms | 94 | 0.98 |
| 3 | 317 | 273 | 0.95 |
| 5 | 650 | 451 | 0.77 |
| **7** | **1636** | **628** | **0.43** |

And vs output channels at 7×7×7: OC=22 → 1617 ms (0.43 TFLOP/s), OC=64 →
**652 ms (3.13)**, OC=142 → **20145 ms (0.22)**. So MLX's native conv3d has
**no good Metal kernel for large depth kernels (KD=7)** and its efficiency is
wildly non-monotonic in OC (a kernel-selection artifact). The mask (7³,
OC=22) lands in the worst cell of both axes. `packed2d` sidesteps all of it
by routing the depth-flattened conv through MLX's mature `conv2d`, landing at
the conv2d OC=22 roofline floor (628 ms, ~1.1 TFLOP/s). The efficient native
point (OC=64, 3.13 TFLOP/s) is unreachable for 22 outputs without doing
64-output work (652 ms ≈ packed2d). **packed2d is optimal; native is not a
missing opportunity, it's a worse formulation we already avoid.**

### torch-MPS confirms the wall is hardware-level, not MLX-specific

Same mask shape on PyTorch 2.12 MPS (fp16, B=5): packed Conv2d (994→22)
= **675 ms** (MLX 628 — MLX ~8% faster, parity); native Conv3d = **1469 ms**
(2.3× slower, same as the naive LivePortrait port would be); square matmul
4096³ = **4.1 TFLOP/s, identical to MLX** (both bottom out on the same Apple
Metal GEMM). Conclusion: the OC=22 ~1.1 TFLOP/s ceiling is a property of the
hardware + Apple's MPS kernels, **independent of framework**. A torch port
would be the same or slower; MLX + packed2d is the right choice on Mac.

### Hourglass is also at the floor — but because it's already efficient

Per-block profile (fp16, B=5, whole hourglass ~394 ms): the high-resolution
convs dominate — `down[0]` (110→64 @64²) 44 ms, `up[4]` 51 ms, and the
**final Conv3d(142→142, 3³) 161 ms** (the single largest, ~15% of the whole
warp); the deep low-res blocks are ~13 ms each. These are **fat-channel
3×3×3 convs running at 2.2–2.8 TFLOP/s (50–68% of peak)** — efficient, no
thin-OC penalty. Tested depth-packed conv2d and conv3d_via_2d on them: both
**lose** to native (0.6–0.7×), the opposite of the mask. So hourglass is at
MLX's floor *because native conv3d is already good for 3×3×3* — nothing to
exploit. (The packed2d trick only wins for the degenerate 7³/thin-OC mask.)

### Things that look promising but aren't (this round)

- **mask on CPU.** The conv's im2col is ~32–64 GB (994×49 reduction over
  327680 positions) → blows past 16 GB RAM → swap thrash. Even ignoring that,
  CPU/AMX faces the same OC=22 tile penalty and is lower throughput, plus a
  CPU step mid-pipeline forces a GPU→CPU→GPU sync barrier. Slower on all axes.
- **Replacing the 7×7×7 with stacked 3×3 convs (exactly).** Impossible without
  retraining: three 3×3×3 composed have ≤ 3×27 = **81 spatial DOF** vs the
  7³ kernel's **343**; the learned kernel is full-rank (HOSVD), so it doesn't
  live on that 81-dim manifold. A least-squares fit loses the unrepresentable
  energy → degrades eyes/mouth. (Two 3×3 don't even match the RF — need three.)
- **As a *retrained* architecture, stacked 3×3 is the single best big-win
  path:** three 3×3×3 with ~64 intermediate channels ≈ **2.7× fewer FLOPs**
  *and* escapes the KD=7 native pathology into the efficient 3×3×3 path →
  potentially several× on the mask (>1.3× on warp). But it requires retraining
  the dense-motion head (no weights for it) + eye/mouth re-validation. Out of
  scope for inference-only work; flagged for anyone with a training setup.

### Why our custom kernels lost to the library conv2d

`mx.conv2d` is a production GEMM with years of Apple-GPU tuning: **register
micro-tiling** (each thread computes a tile of outputs so loads amortize in
registers), **vectorized loads** (float4/half8), **double-buffered prefetch**
(load next tile while computing current), and **occupancy tuning**. Our
prototypes were "one thread = one output position, scalar loads, explicit
barriers" — memory/issue-bound. The tiled kernel got closest (0.90×) because
it had *one* of those tricks (threadgroup tiling) but missed the rest. And
even a perfect re-implementation would only *reach* MLX's ~1.1 TFLOP/s, not
beat it, because the OC=22 structural ceiling sits above everyone. Custom
kernels only win when the op has structure the general GEMM can't use *and*
there's headroom — here there is neither.

### Where warp headroom actually is now

Exhausted on M1 for accuracy-preserving inference. Confirmed component-by-
component: mask (58%) at the OC=22 conv2d floor; hourglass (36%) at the
efficient-native-conv3d floor; `grid_sample` negligible; custom kernels,
low-rank, temporal/spatial reduction, CPU, and a framework switch all ruled
out by measurement. The realizable warp ceiling without quality loss is
**fp16-dtype (~1.12×) × batch=5 (~1.14×) ≈ 1.3×**. Bigger wins exist only
**outside warp** (SPADE batches +41% — see batch-scaling table; it rides the
same `predict_batch`) or **off M1** (M3/M4 hardware matmul may revive the
`tensorops` path; re-benchmark there) or **with retraining** (3×3 mask head).

### Bench/verify scripts (recreate as needed, per repo convention)

One-off, not checked in. Harnesses: `/tmp/bench_warp_v2.py` (in-process
interleaved backend sweep — the trustworthy timing harness), `/tmp/bench_
bsweep.py` (batch-size sweep), `/tmp/bench_fp16_warp.py` + `/tmp/bench_fp16_
b5.py` (bf16 vs fp16 warp), `/tmp/prof_warp.py` (per-substep + mask backend
profile), `/tmp/prof_hourglass.py` (per-block hourglass profile),
`/tmp/verify_batch.py` (bit-exactness). Investigations: `/tmp/roofline_mask.py`
(GEMM-peak vs OC sweep), `/tmp/analyze_mask_rank.py` (HOSVD low-rank),
`/tmp/exp_mask_native_why.py` (native conv3d KD/OC scan), `/tmp/exp_hourglass_
conv.py` (packed2d vs native on hourglass), `/tmp/bench_torch_mps.py` (torch-
MPS comparison), `/tmp/proto_mask_{kernel,tiled,tiled2,simd,acc}.py` +
`/tmp/e2e_mask_acc.py` (custom-kernel prototypes + end-to-end accuracy),
`/tmp/exp_interp.py` + `/tmp/exp_lowres_deform.py` (temporal/spatial reduction).
All load the model once, force `FLP_MLX_TEMPORAL_WARP_INTERVAL=1` +
`FLP_MLX_CACHE_SOURCE_GAUSSIAN=0`, bypass `predict()`'s `[0]` indexing, and
flip backend module-globals at runtime (read inside `__call__`, so
monkeypatching works without re-import). **Always interleave configs in one
process** — separate processes are dominated by thermal/allocator noise, and
**never run the mask conv on CPU** (im2col > RAM → swap).

## Honest summary for triage

If a user reports "LivePortrait is slow on my Mac":
1. First check macOS/Xcode — Metal 3.2 toolchain (Xcode 16+) is
   required for current MLX. See CLAUDE.md.
2. Confirm they're on Apple Silicon, not Intel Mac.
3. Confirm profile — `quality` is intentionally slow. Suggest
   `turbo`/`ultra` for realtime use cases and explain the
   bit-identical-frames caveat.
4. M1-series: ~2 fps in quality is expected. M2 Pro/Max should
   roughly double, M3/M4 better still.
5. If user wants to actually make it faster: that's MSL kernel
   rewriting work, not config tuning.
