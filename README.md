<p align="center">
  <img src="assets/velox_256.png" width="84" alt="Velox Icon" />
</p>

<h1 align="center">VELOX</h1>

<p align="center">
  <strong>Native Rust + GPUI AI Image & Video Enhancer, Upscaler, and Frame Interpolator</strong><br/>
  DirectML / CUDA GPU Inference · Hardware NVENC / AMF / QSV / VAAPI · RIFE Frame Interpolation
</p>

---

## Overview

**Velox** is a native desktop application built in **Rust** with **[GPUI](https://gpui.rs/)** for local AI image and video upscaling, denoising/restoration, and **RIFE v4.25** video frame interpolation (`24 FPS → 60 FPS`, `2×`).

### Highlights

- **Local GPU AI Inference**: Runs open-weight ONNX super-resolution, restoration, and frame interpolation models directly in-process via **CUDA** / **DirectML** on Windows and **CUDA** (with CPU fallback) on Linux.
- **Zero-Disk Video Pipeline**: Streams frames directly from FFmpeg hardware decode through GPU inference into hardware-encoded output (`NVENC`, `AMF`, `QSV`, `VAAPI`, or CPU fallback) with lossless audio copy.
- **Interactive Desktop UI**: Light/Dark theme, resizable window with persistent layout, live image & video thumbnails, zoomable/pannable Before/After split-slider comparison, aspect-locked custom resolutions, drag-and-drop batch queue, custom `.onnx` model auto-discovery, and non-destructive output naming.
- **Scriptable CLI**: Run headless image or video jobs from the terminal.

---

## Included Models

Models download automatically on first use to `%LOCALAPPDATA%\velox\models` (Windows) or `~/.local/share/velox/models` (Linux). You can also drop custom `.onnx` models directly into the window.

| Model | Role | Scale | Size |
| --- | --- | --- | --- |
| **Turbo v3** | Fast general-purpose real-time upscaling (`RealESR-General-x4v3`) | 4× | ~2.3 MB |
| **UltraSharp v2** | Sharp general-purpose upscaling & mild cleanup | 4× | ~52 MB |
| **Nomos DAT** | Strong compression & noise restoration | 4× | ~90 MB |
| **Nomos HAT-L** | Heavyweight flagship restoration | 4× | ~162 MB |
| **RealESRGAN x4+** | Classic photographic super-resolution | 4× | ~33 MB |
| **Anime x4** | Crisp line-art & animation upscaling | 4× | ~33 MB |
| **SCUNet Denoise** | Dedicated blind denoiser & artifact remover | 1× | ~91 MB |
| **RIFE v4.25** | Optical-flow video frame interpolation | 1× | ~23 MB |

---

## Requirements

- **Windows 10 / 11**: DirectX 12 GPU (optional CUDA 13 + cuDNN 9 for accelerated CUDA inference)
- **Linux (Ubuntu 24.04+)**: Vulkan/X11 or Wayland (optional CUDA 13 + cuDNN 9; VAAPI supported for AMD/Intel video encoding)
- **FFmpeg**: `ffmpeg` and `ffprobe` on `PATH` (for video processing & thumbnails)
- **Building from source**: Rust 1.100+ (Edition 2024) and [Task](https://taskfile.dev/)

On Ubuntu 24.04+, install the build libraries first:

```bash
sudo apt-get install -y \
  ffmpeg libasound2-dev libfontconfig1-dev libssl-dev libvulkan-dev \
  libwayland-dev libx11-xcb-dev libxcb-render0-dev libxcb-shape0-dev \
  libxcb-xfixes0-dev libxkbcommon-dev libxkbcommon-x11-dev pkg-config
```

---

## Quick Start

```bash
task dev      # Run debug build
task prod     # Run optimized release build
task check    # Run Clippy (-D warnings) + unit tests
task dist     # Build & package portable release archive in dist/
```

### Headless CLI

```bash
# Upscale an image 4x with UltraSharp v2
velox --upscale photo.jpg --res 4x --fmt png --model ultrasharp

# Upscale to a custom width (preserving aspect ratio)
velox --upscale photo.jpg --width 2560 --fmt png --model dat

# Denoise a noisy image at 1x with SCUNet
velox --upscale noisy.png --res 1x --fmt png --model denoise

# Upscale a 24fps video to 1080p 60fps AV1
velox --upscale clip.mp4 --res 1080p --codec av1 --fps 60 --model fast
```

---

## Documentation

For internal architecture, module layout, GPU execution provider & VRAM-tier tuning, video pipeline internals, and guides for extending Velox, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## License

MIT — see [LICENSE](LICENSE).
