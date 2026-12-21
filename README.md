<p align="center">
  <img src="assets/velox_256.png" width="84" alt="Velox Icon" />
</p>

<h1 align="center">VELOX</h1>

<p align="center">
  <strong>Native Rust + GPUI AI Image & Video Enhancer, Upscaler, and Frame Interpolator</strong><br/>
  Zero Python · Zero Temp Disk Frames · DirectML GPU Inference · Hardware NVENC/AMF/QSV · <code>#![forbid(unsafe_code)]</code>
</p>

---

## Overview

**Velox** is a lightweight, high-throughput desktop application built in **Rust** with Zed's GPU-accelerated **[GPUI](https://gpui.rs/)** framework. It brings local, open-weight neural super-resolution, blind denoising/restoration, and **RIFE v4.25** video frame interpolation (e.g., `24 FPS → 60 FPS`) into a minimal, tactile **Paper × Dial** interface — engineered to run dramatically faster than Python/Node-based wrappers.

### Key Features

- **Minimal Native UI (`420 × 740` Frameless GPUI Window)**:
  - Integrated custom titlebar with **Paper / Dark (Obsidian)** theme toggle, live image & video frame thumbnails, interactive **Before / After split-slider** image comparison, multi-file drag-and-drop & batch queue, native OS File Explorer picker, color-coded model resource intensity dots + `?` info tooltip, **custom `.onnx` model drop-in auto-discovery**, keyboard shortcuts (`Enter`, `Esc`, `←`/`→`, `T`), collapsible **Advanced Mode** (tile size, quality preset, audio copy/mute, custom output folder, model cache manager), and persistent user settings.
- **Native In-Process GPU AI (`ort` + DirectML)**:
  - Runs ONNX models directly in-process over **DirectX 12 (DirectML)** on NVIDIA, AMD, and Intel GPUs — no Python environment or external CUDA SDK required.
  - Auto-detects model tensor precision (`FP16` / `FP32`), dynamic vs. static batching, and dynamically adapts tile sizes (`512px` for CNNs, `256px` for heavyweight Transformers).
- **Zero-Disk 3-Stage Streaming Video Pipeline**:
  - **Stage 1 (HW Decode)**: Spawns `ffmpeg -hwaccel auto` streaming raw `rgb24` frames directly into pre-allocated recycled `crossbeam-channel` buffer pools (**zero temporary PNGs on disk**).
  - **Stage 2 (GPU VFI + Super-Resolution + SIMD Resize)**: Optional **RIFE v4.25** arbitrary-FPS frame interpolation (with strided scene-cut detection), parallel `rayon` L1-LUT `RGB24 ↔ NCHW` tensor packing, GPU inference, and AVX2/SSE SIMD `fast_image_resize` Lanczos3 supersampling.
  - **Stage 3 (HW Encode + Lossless Audio Copy)**: Auto-selects `h264_nvenc` / `hevc_nvenc` / `av1_nvenc` (with AMF, QSV, and CPU fallbacks) and copies original audio tracks losslessly (`-c:a copy`) in a single pass.
- **100% Safe Rust**: Enforced crate-wide with `#![forbid(unsafe_code)]`, `mimalloc` global allocator, and `lto = "fat"` release tuning.

---

## Open-Weight Local Models

Models are downloaded automatically on first use to `%LOCALAPPDATA%\velox\models` with atomic `.part` guards and live progress reporting:

| Model | Role | Native Scale | Precision / Size | Source |
| --- | --- | --- | --- | --- |
| **Turbo v3** | RealESR-General-x4v3 (`SRVGGNetCompact`) — fastest real-time upscale | 4× | FP16 (~2.3 MB) | `FuryTMP/RealESR_Gx4_fp16` |
| **UltraSharp v2** | General-purpose sharp upscale + mild artifact cleanup | 4× | FP32 (~51.8 MB) | `huggingworld/onnx-image-models` |
| **Nomos DAT** | Dual Aggregation Transformer — strong compression & noise restoration | 4× | FP32 (~89.9 MB) | `huggingworld/onnx-image-models` |
| **Nomos HAT-L** | Hybrid Attention Transformer Large — flagship heavyweight restoration | 4× | FP32 (~162 MB) | `huggingworld/onnx-image-models` |
| **RealESRGAN x4+** | Classic RRDBNet photographic upscale | 4× | FP16 (~33 MB) | `FuryTMP/RealESRGANx4_fp16` |
| **Anime x4** | Crisp line-art & animation super-resolution | 4× | FP16 (~33 MB) | `FuryTMP/RealESR_Animex4_fp16` |
| **SCUNet Denoise** | Swin-Conv-UNet dedicated blind denoiser & artifact remover | 1× | FP32 (~91.3 MB) | `deepghs/image_restoration` |
| **RIFE v4.25 (`vs-mlrt` v2)** | Optical-flow video frame interpolation (`24→60 FPS`, `2× FPS`) | 1× | FP32 (~22.7 MB) | `notaneimu/onnx-image-models` |

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                        GPUI Native Window (Paper × Dial)                     │
│  Custom Titlebar · Live Thumbnails · Scale Dial · Model/Codec/FPS Controls   │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ crossbeam-channel (ProgressEvent)
┌───────────────────────────────────────▼──────────────────────────────────────┐
│                       Zero-Disk Streaming Video Pipeline                     │
│                                                                              │
│  [FFmpeg HW Decode] ──▶ Pooled Ring Buffer ──▶ [RIFE v4.25 GPU VFI (opt.)]   │
│                                                       │                      │
│                                                       ▼                      │
│  [FFmpeg NVENC/AMF/QSV] ◀── Pooled Ring Buffer ◀── [ONNX DirectML SR + SIMD] │
│   (+ Lossless Audio Copy)                                                    │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Benchmarks (NVIDIA RTX 5080 16 GB · DirectML + NVENC)

Measured with the release build (`Turbo v3`, `480×270 → 1920×1080`):

| Workload | Output | Total Wall Time (incl. cold GPU init) | Steady-State Throughput |
| --- | --- | --- | --- |
| Image 4× | `1920×1080` PNG | **422 ms** (~160 ms inference, ~2 ms PNG) | — |
| Video 60 frames + AAC | `1920×1080` H.265 (`hevc_nvenc`) | **1.36 s** (44.0 fps avg) | **~76 fps** |
| Video 60 frames + AAC | `1920×1080` AV1 (`av1_nvenc`) | **1.34 s** (45.0 fps avg) | **~80 fps** |

---

## Requirements

- **OS**: Windows 10 / 11 with a DirectX 12 GPU
- **Rust**: 1.88+ (Edition 2024)
- **FFmpeg**: `ffmpeg` and `ffprobe` available on `PATH` (for video processing & thumbnails)

---

## Build & Usage

Velox includes **Cargo aliases** (`.cargo/config.toml`), a zero-dependency **PowerShell runner** (`velox.ps1`), and a **`justfile`**:

```powershell
# Using Cargo aliases (built-in, zero extra tools)
cargo dev       # Run debug build
cargo prod      # Run optimized release build
cargo lint      # Strict Clippy check (-D warnings)
cargo pkg       # Build release executable

# Or using the PowerShell runner
.\velox.ps1 check   # Clippy + unit tests
.\velox.ps1 dist    # Build & package portable dist\velox-windows-x64.zip
```

### Publishing a GitHub Release

Push a version tag (e.g. `git tag v0.1.0 && git push origin v0.1.0`) or trigger `.github/workflows/release.yml` manually in GitHub Actions to automatically lint, test, build, and attach `velox-windows-x64.zip` to a GitHub Release.

### Headless CLI Mode

Velox also supports a scriptable CLI for batch jobs and benchmarking:

```powershell
# Upscale an image 4x with UltraSharp v2
.\target\release\velox.exe --upscale photo.jpg --res 4x --fmt png --model ultrasharp

# Denoise a noisy image at 1x with SCUNet
.\target\release\velox.exe --upscale noisy.png --res 1x --fmt png --model denoise

# Upscale a 24fps video to 1080p 60fps AV1 (RIFE v4.25 + Turbo v3 + AV1 NVENC)
.\target\release\velox.exe --upscale clip.mp4 --res 1080p --codec av1 --fps 60 --model fast
```

---

## License

MIT — see [LICENSE](LICENSE).
