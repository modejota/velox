# Velox Architecture

This document explains how Velox is structured, its core invariants, hardware-adaptation logic, and how to safely modify or extend it (for both human contributors and AI agents).

---

## High-Level Flow

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                      GPUI Desktop UI / Headless CLI                       │
│  src/main.rs · src/ui/ (app, titlebar, dropzone, controls, compare, ...)  │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │ crossbeam-channel (ProgressEvent)
┌────────────────────────────────────▼──────────────────────────────────────┐
│                         Pipeline Orchestration                            │
│  src/pipeline/mod.rs · probe.rs · image_pipe.rs · video_pipe.rs           │
│                                                                           │
│  Image: Decode ─▶ RGB24 (+ alpha) ─▶ UpscalerEngine ─▶ SIMD Resize ─▶ Out │
│  Video: [FFmpeg HW Decode] ─▶ Ring Pool ─▶ [RIFE VFI (opt.)]              │
│                                                  │                        │
│                                                  ▼                        │
│         [FFmpeg HW Encode] ◀─ Ring Pool ◀─ [UpscalerEngine + SIMD Resize] │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼──────────────────────────────────────┐
│                      In-Process ONNX Inference Engine                     │
│  src/engine/ (mod, upscaler, interpolator, tensor) · src/models.rs        │
│  Windows: CUDA 13 (Tier B) ─▶ DirectML (HighPerformance)                  │
│  Linux:   CUDA 13 (Tier B) ─▶ CPU                                         │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## Core Invariants

1. **100% Safe Rust**: `#![forbid(unsafe_code)]` is enforced in `src/main.rs`. Keep all new code safe.
2. **Strict Lints**: `task check` runs `cargo clippy --all-targets -- -D warnings` and `cargo test`. Zero `#[allow(clippy::...)]` attributes are used in `src/`.
3. **Zero Temp Disk Frames**: Video decoding and encoding stream raw `rgb24` frames over pipes using bounded, pre-allocated `crossbeam-channel` buffer pools (`in_pool` / `out_pool`). Never write intermediate video frames to disk.
4. **Atomic Model Downloads**: `src/models.rs` downloads `.onnx` weights into `.part` files guarded by `TempFileGuard` and atomically renames on completion (removing any existing target first on Windows).
5. **Cross-Platform (Windows 10/11 + Linux / Ubuntu 24.04+)**:
   - Paths use `dirs::data_local_dir()` (`%LOCALAPPDATA%\velox` on Windows, `~/.local/share/velox` on Linux).
   - Process spawning uses `silent_command()` in `src/pipeline/probe.rs` (applies `CREATE_NO_WINDOW` on Windows).
   - Platform-specific ONNX Runtime features are gated in `Cargo.toml`.

---

## Module Map

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Global `MiMalloc` allocator, `#![forbid(unsafe_code)]`, headless `--upscale` CLI runner, and GPUI window bootstrap. |
| `src/config.rs` | Domain enums (`TargetResolution`, `ImageFormat`, `VideoCodec`, `TargetFps`, `ModelPreset`, `ModelSelection`, `TileSizeOption`, `QualityPreset`, `AudioMode`, `ThemeMode`), `VramTier` parameter tables, `SystemCaps`, `UpscaleRequest`, `ProgressEvent`, and `AppSettings` JSON persistence (`settings.json`). |
| `src/models.rs` | Built-in & RIFE model URLs, cache paths, custom `.onnx` discovery/installation, and resumable/cancellable HTTP downloads (`ureq`). |
| `src/engine/mod.rs` | Singleton `ort::environment::Environment` (`shared_ort_env`), `create_ort_session` (EP selection & fallback), `execution_provider_label`, and shared `lock_mutex`. |
| `src/engine/upscaler.rs` | `UpscalerEngine`, FP16/FP32 dtype & dynamic-batch auto-detection, direct vs. tiled inference (`plan_tiles`), reusable `ScratchBuffers`. |
| `src/engine/interpolator.rs` | `RifeInterpolator` (Practical-RIFE v4.25 `vs-mlrt` v2), `PaddedDims` (64px alignment), strided MAD scene-cut detector, 7-channel `(I0, I1, t)` packing. |
| `src/engine/tensor.rs` | Parallel `rayon` + L1-resident 256-entry LUT `RGB24 ↔ CHW` (`f16`/`f32`) conversion and clamp-to-edge tile extract/blit helpers. |
| `src/pipeline/mod.rs` | `run_upscale_batch` — dispatches queued `UpscaleRequest`s to image or video pipelines and aggregates progress/cancellation. |
| `src/pipeline/probe.rs` | `detect_system_caps`, `GpuVendor`, `select_encoders`, `nvidia-smi` `(name, memory.total, compute_cap)` parsing, `lspci` Linux GPU detection, `/dev/dri/renderD*` VAAPI detection, FFmpeg flag probing, `ffprobe` media inspection, and video thumbnail extraction. |
| `src/pipeline/image_pipe.rs` | Image decoding, alpha-channel separation & Lanczos3 SIMD resize (`fast_image_resize`), AI upscaling, and PNG/WebP/JPEG encoding. |
| `src/pipeline/video_pipe.rs` | 3-stage streaming video pipeline (`spawn_decoder`, `spawn_encoder`, `FrameEmitter`, `ProgressTracker`), optional arbitrary-FPS RIFE interpolation, batched GPU upscaling, and hardware encoder tuning. |
| `src/ui/mod.rs` | UI module exports. |
| `src/ui/app.rs` | `VeloxApp` state, `JobState`, keyboard shortcuts, drag-and-drop & file-picker handlers, background worker polling, and top-level `Render`. |
| `src/ui/theme.rs` | `Palette` (light/dark tokens), `c()` helper, font constants. |
| `src/ui/components.rs` | Reusable GPUI widgets (`styled_chip`, `segment_chip`, `compact_chip`, `corner_bracket`, `control_row`, `advanced_row`, `spec_row`, `intensity_dot`, `legend_item`, `format_bytes`). |
| `src/ui/titlebar.rs` | Custom frameless titlebar, theme toggle, window controls. |
| `src/ui/dropzone.rs` | Empty drop zone and loaded media / batch queue card. |
| `src/ui/compare.rs` | Interactive Before/After split-slider comparison overlay. |
| `src/ui/controls.rs` | Scale dial, image format / video codec selector, model dropdown & info popover, and video FPS interpolation row. |
| `src/ui/advanced.rs` | Collapsible Advanced drawer (tile size, quality preset, audio mode, output directory, model cache manager). |
| `src/ui/footer.rs` | Status/progress/error banners and primary action button. |

---

## Hardware Detection & Adaptive Optimization

### 1. ONNX Execution Provider Selection (`src/engine/mod.rs`)

When loading a model, `create_ort_session` selects the best available execution provider and falls back silently if runtime libraries are missing:

- **Windows**: `CUDA` (if NVIDIA GPU detected and CUDA 13 + cuDNN 9 DLLs are installed) → **`DirectML`** with `PerformancePreference::HighPerformance` (so multi-GPU laptops choose the discrete GPU over the iGPU).
  - *DirectML quirk*: Requires `with_memory_pattern(false)` and `with_parallel_execution(false)` for stable scheduling.
- **Linux**: `CUDA` (if NVIDIA GPU detected and CUDA 13 + cuDNN 9 `.so`s are installed) → **`CPU`**.
- **CUDA EP Optimizations**: Always enables `prefer_nhwc(true)`, `fuse_conv_bias(true)`, `conv_max_workspace(true)`, and `ConvAlgorithmSearch::Heuristic`. On NVIDIA Ampere / Ada / Blackwell (`compute_cap >= (8, 0)`), also enables **`with_tf32(true)`** (accelerating FP32 models on Tensor Cores) and **Flash / cuDNN Flash / Efficient Attention** (`AttentionBackend`).

### 2. VRAM Tiers (`VramTier` in `src/config.rs`)

Detected from `nvidia-smi` total VRAM (`>= 15_360 MiB` → `High`, `< 7_680 MiB` → `Low`, otherwise `Medium`):

| Tier | Auto Tile (CNN / Transformer) | Max Direct Pixels (CNN / Transformer) | Video Micro-Batch (240p / 360p / 480p / 720p) |
| --- | --- | --- | --- |
| **High (`>= 16 GB`)** | `768px` / `384px` | `1280×720` / `384×384` | `12` / `6` / `4` / `2` |
| **Medium (`8–16 GB` / unknown)** | `512px` / `256px` | `640×512` / `256×256` | `8` / `4` / `2` / `1` |
| **Low (`< 8 GB`)** | `384px` / `192px` | `512×384` / `192×192` | `2` / `1` / `1` / `1` |

### 3. Hardware Video Encoding (`src/pipeline/probe.rs` & `src/pipeline/video_pipe.rs`)

- **NVIDIA**: Selects `h264_nvenc` / `hevc_nvenc`. Gates `av1_nvenc` strictly on `compute_cap >= (8, 9)` (Ada / Blackwell) to prevent runtime failures on RTX 20/30. On Ada/Blackwell, enables `-spatial-aq 1 -temporal-aq 1`, `-multipass qres` (on `QualityPreset::High`), and `-split_encode_mode auto` (only if probed as supported by the installed `ffmpeg`).
- **AMD**: `*_amf` on Windows; `*_vaapi` on Linux when `/dev/dri/renderD*` is present; CPU fallback otherwise.
- **Intel**: `*_qsv` on Windows; `*_vaapi` (or `*_qsv`) on Linux.
- **VAAPI pipeline**: Automatically prepends `-vaapi_device <node>` and uses `-vf format=nv12,hwupload` instead of `-pix_fmt yuv420p`.

---

## How to Extend Velox

### Adding a New Built-In ONNX Model
1. Add a variant to `ModelPreset` in `src/config.rs` and include it in `ModelPreset::ALL`.
2. Implement its `label()`, `tag()`, `filename()`, `download_url()`, `native_scale()`, `approx_size_mb()`, `intensity()`, `summary()`, and `is_heavy_transformer()` arms.
3. Add a CLI alias in `run_cli` (`src/main.rs`) if desired.
4. No engine changes are needed — `UpscalerEngine` auto-detects `FP16`/`FP32` dtype and dynamic vs. static batching from the ONNX input tensor metadata.

### Adding a New Execution Provider (e.g. TensorRT / NVRTX / WebGPU)
1. Gate the `ort` feature by target OS in `Cargo.toml`.
2. Add a `try_create_<ep>_session` helper in `src/engine/mod.rs` using `.error_on_failure()` so missing system runtimes fall back cleanly to the next provider in `create_ort_session`.
3. Update `execution_provider_label` in `src/engine/mod.rs`.

### Adding a New UI Control or Setting
1. Add the field (with `#[serde(default)]` for backwards compatibility with existing `settings.json` files) to `AdvancedOptions` or `AppSettings` in `src/config.rs`.
2. Wire persistence in `VeloxApp::persist_settings` (`src/ui/app.rs`).
3. Render the control in `src/ui/controls.rs` or `src/ui/advanced.rs` using shared helpers from `src/ui/components.rs`.

### Adding a New Hardware Video Encoder
1. Add selection logic to `select_encoders` in `src/pipeline/probe.rs` (and add a unit test in `probe::tests`).
2. Add encoder-specific flags to `append_encoder_tuning` (and any pre-input / filter flags in `spawn_encoder`) in `src/pipeline/video_pipe.rs`.

---

## Build, Test & Release

- **Task runner**: `Taskfile.yml` (`task dev`, `task prod`, `task lint`, `task test`, `task check`, `task dist`).
- **Cargo aliases**: `.cargo/config.toml` (`cargo dev`, `cargo prod`, `cargo lint`, `cargo pkg`).
- **CI / Releases**: `.github/workflows/release.yml` runs Clippy, unit tests, release builds, and publishes `velox-windows-x64.zip` and `velox-linux-x64.tar.gz` on `v*` tags or manual dispatch.
