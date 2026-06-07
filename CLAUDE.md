# CLAUDE.md

Project-specific guidance for Claude Code working in this repository.

## What this project is

Apple MLX port of FasterLivePortrait (image/video/audio-driven portrait animation) for Apple Silicon. Derived from `warmshao/FasterLivePortrait`, which is based on `KwaiVGI/LivePortrait`.

The configured runtime path is **MLX-only**. ONNX, PyTorch and Transformers exist only in optional `convert`/`dev` extras for weight export and tests. The long-term plan is to keep the runtime user-facing MLX so the stack can later move to `mlx-swift`.

## Toolchain

- Python: pinned to **3.12** via `.python-version` (project requires `>=3.11`).
- Package manager: **uv** (`pyproject.toml` + `uv.lock`). Always use `uv run ...` for project commands.
- ML runtime: `mlx` + `mlx-metal` (lockfile pins `0.31.2`), `mlx-audio`, `mlx-lm`.
- Custom Metal kernels: the project itself defines `mx.fast.metal_kernel(...)` kernels under `src/models/mlx_modules/` (see `grid_sample.py`, `tensor_ops.py`, `motion_kernels.py`, `mask_conv.py`, `image_kernels.py`). These compile Metal source at runtime.
- External tools: `ffmpeg` (used via `ffmpeg-python`).

## Entry points

- `webui.py` — Gradio web UI (`uv run python webui.py`, default `http://127.0.0.1:9870`).
- `run.py` — CLI rendering and realtime camera driving.
- `api.py` — experimental FastAPI server (`http://127.0.0.1:9871`, endpoint `POST /predict/`).

## Repository layout

```
src/
  pipelines/
    faster_live_portrait_pipeline.py     # Core inference orchestration (single-frame `run`, video `run_video_driving`).
    gradio_live_portrait_pipeline.py     # UI-facing wrapper, multi-face source, sources/driving state, video writing.
    joyvasa_audio_to_motion_pipeline.py  # Experimental audio/text -> motion driving.
    mlx_audio_tts.py                     # Kokoro text-to-speech via mlx-audio.
  models/
    mlx_warping_spade_model.py           # WarpingNetwork + SPADE generator (combined per-frame head).
    mlx_motion_extractor_model.py
    mlx_appearance_feature_extractor_model.py
    mlx_face_analysis_model.py / mlx_animal_face_analysis_model.py
    mlx_landmark_model.py
    mlx_stitching_model.py
    mlx_joyvasa_audio_model.py / mlx_joyvasa_motion_model.py
    mlx_modules/                         # Lower-level MLX nn modules and Metal kernels.
      warping_network.py, dense_motion.py, spade_generator.py
      convnextv2.py, appearance_feature_extractor.py
      grid_sample.py, motion_kernels.py, tensor_ops.py, mask_conv.py, image_kernels.py
      weight_convert.py                  # Loads `.npz` runtime weights into MLX modules.
      util.py                            # Shared helpers (e.g. freeze_batch_norm_3d).
  utils/
    crop.py, face_align.py, transform.py # Source/driving cropping + alignment.
    mlx_profiles.py                      # Named runtime profiles (quality/reference/speed/turbo/ultra/custom).
    ffmpeg_utils.py, utils.py, logger.py, tqdm_utils.py, nvtx_compat.py
  runtime_assets.py                      # Hugging Face snapshot resolution + checkpoint path rewriting.
configs/mlx_infer.yaml                    # Single source of truth for the MLX runtime.
scripts/                                  # download/export/publish weights, benchmarks.
tests/                                    # pytest suites (see Tests).
assets/                                   # Bundled example sources, driving videos, masks.
```

`src/models/__init__.py` uses lazy attribute loading for Mlx* model classes.

## Configuration & runtime assets

- `configs/mlx_infer.yaml` is the only inference config. It declares `models` (human), `animal_models`, `joyvasa_models`, `text_to_speech`, `crop_params`, and `infer_params`.
- Weights are MLX `.npz` files. On first run, `runtime_assets.ensure_runtime_assets()` calls `snapshot_download` on `ivanfioravanti/FasterLivePortrait-MLX-weights` (override via `FLIP_MLX_WEIGHTS_REPO` / `FLIP_MLX_WEIGHTS_REVISION`).
- Set `FLIP_CHECKPOINT_DIR=/abs/path` to use a local checkpoint tree instead of the HF cache.
- `mask_crop_path` is bundled at `assets/mask_template.png`.

## MLX runtime profiles

Defined in `src/utils/mlx_profiles.py` and selected via `--mlx-profile {quality,reference,speed,turbo,ultra,custom}` on `run.py`. They set a block of `FLP_MLX_*` env vars that several modules read at **import time** — so `apply_mlx_profile` must run before model modules are imported.

- `quality` — default, no temporal warp reuse.
- `reference` — disables fusions, `mx.compile` wrappers, and temporal reuse; useful for parity validation.
- `speed` / `turbo` / `ultra` — increase `FLP_MLX_TEMPORAL_WARP_INTERVAL` (warp output reused for 2/3/8 frames) with adaptive refresh thresholds.
- `custom` — leaves explicit env values untouched.

## Common commands

```sh
# Install/refresh deps (note: no system venv exists by default; uv creates one).
uv sync

# Web UI
uv run python webui.py --host_ip 0.0.0.0 --port 9870

# CLI render
uv run python run.py \
  --cfg configs/mlx_infer.yaml \
  --src_image assets/examples/source/s10.jpg \
  --dri_video assets/examples/driving/d14.mp4 \
  --paste-back --mlx-profile quality

# FastAPI
uv run python api.py

# Pre-push lint (no formatter; pyflakes only)
uv run --group dev pyflakes \
  run.py api.py webui.py \
  src/pipelines \
  src/models/mlx_face_analysis_model.py \
  src/models/mlx_animal_face_analysis_model.py \
  src/models/mlx_joyvasa_audio_model.py \
  src/models/mlx_joyvasa_motion_model.py \
  scripts/download_mlx_weights.py scripts/export_mlx_weights.py \
  tests/test_mlx_runtime.py tests/test_mlx_joyvasa_motion_model.py

# Tests
uv run --group dev pytest tests/test_mlx_runtime.py -q
uv run --group dev pytest tests/test_mlx_joyvasa_motion_model.py -q
FLP_RUN_JOYVASA_TEST=1 uv run --group dev pytest tests/ -q   # heavy E2E gated

# Weights
uv run python scripts/download_mlx_weights.py --repo-id ivanfioravanti/FasterLivePortrait-MLX-weights
uv run --group convert python scripts/export_mlx_weights.py --include-animal --include-joyvasa

# Benchmarks
uv run python scripts/bench_mlx_pipeline.py --profile quality --component warping --warmup 6 --iters 42
uv run python scripts/bench_mlx_experiments.py --warmup 2 --iters 4 --markdown
```

## Conventions

- The runtime is MLX-only — do not introduce ONNX/Torch/Transformers imports into `src/pipelines/` or `src/models/` runtime modules; those deps belong to `dev`/`convert` extras only.
- Tensor layout: MLX modules use **NHWC** for 2D and **NDHWC** for 3D features. The warping pipeline takes upstream NCDHW once at the boundary and transposes to NDHWC inside `mlx_warping_spade_model._feature_to_mx`. Stay in NHWC/NDHWC throughout.
- New tuning knobs follow the `FLP_MLX_*` env-var convention and should be wired through `src/utils/mlx_profiles.py`.
- Custom Metal kernels go under `src/models/mlx_modules/` and are cached per-shape/dtype in module-level dicts (`_*_KERNELS`).
- Weights load via `mlx_modules/weight_convert.load_into_model(model, path, strict=True)`; new modules must produce matching key names.
- The MLX runtime supports `dtype` of `fp32` / `fp16` / `bf16`. The configured human/animal warping+SPADE+motion paths run in `bf16`; landmarks/face-analysis/stitching MLPs stay in `fp32`. Keep new modules following that pattern unless there is a measured reason.

## Platform requirements & known gotchas

- Apple Silicon Mac. macOS Sonoma is supported in principle, but the MLX `mlx-metal` wheel pinned in `uv.lock` (`0.31.2`) emits Metal source that uses **Metal Shading Language 3.2** features (lambda expressions in `mlx/backend/metal/kernels/utils.h`).
- Metal 3.2 requires the **Xcode 16 toolchain** (metal compiler `metalfe-32024.*` or newer), which itself requires **macOS Sonoma 14.5 or later** (full Xcode 16 needs Sequoia 15). On older toolchains MLX fails at runtime with:
  - `[metal::Device] Unable to build metal library from source`
  - `error: lambda expressions are not supported in Metal`
- To check the local Metal compiler: `xcrun -sdk macosx metal --version`. If the reported `metalfe` build is older than 32024, update macOS to 14.5+ and install Xcode 16+ (or its Command Line Tools).
- If macOS upgrade is not possible, the fallback is to pin MLX to a Metal-3.1-compatible version in `pyproject.toml` (`"mlx<0.22"`-ish) and re-run `uv sync` — but `mlx-audio` and `mlx-lm` may need matching downgrades, and some recent features in this fork may regress.

## Adding new MLX-only models

1. Add an `MlxXxxModel` class under `src/models/`, dtype-aware in `__init__` like the existing models (see `mlx_warping_spade_model.py`).
2. Register the class in `src/models/__init__.py` `_MODEL_MODULES` mapping.
3. Add a config entry under `configs/mlx_infer.yaml` with `predict_type: "mlx"` and an `.npz` `model_path`.
4. Wire up weight loading via `mlx_modules/weight_convert.load_into_model`; add a `_cast_params` step if you support reduced precision.
5. If the model exposes new tuning knobs, surface them as `FLP_MLX_*` env vars and add to `MLX_PROFILES`.
