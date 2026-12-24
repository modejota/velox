use crate::config::{ModelPreset, ModelSelection, ProgressEvent, TileSizeOption, VramTier};
use crate::engine::tensor::{
    TileBlit, TileExtract, extract_tile_to_chw_f16, extract_tile_to_chw_f32, unpack_tile_crop_f16,
    unpack_tile_crop_f32,
};
use crate::engine::{ExecutionProvider, fp32, lock_mutex};
use crate::models::resolve_model_path;
use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::Sender;
use half::f16;
use ort::session::Session;
use ort::value::{TensorElementType, TensorRef, ValueType};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Context pixels around each tile, discarded after upscaling.
const TILE_PAD: usize = 16;
/// Model input sides are multiples of this (covers 8/16/32 window and U-Net constraints).
const TILE_ALIGN: usize = 64;
const MIN_TILE: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelDtype {
    Float16,
    Float32,
}

struct LoadedSession {
    selection: ModelSelection,
    session: Session,
    source: SessionSource,
    provider: ExecutionProvider,
    input_name: String,
    output_name: String,
    dtype: ModelDtype,
    scale: usize,
    supports_dynamic_batch: bool,
    /// `(height, width)` for models exported with a static input size.
    fixed_input: Option<(usize, usize)>,
}

/// What is needed to (re)open a session when recovering from a failed inference.
#[derive(Clone)]
struct SessionSource {
    path: PathBuf,
    nvidia_compute_cap: Option<(u32, u32)>,
    force_fp32: bool,
}

/// The model ran without an ONNX error but its output is unusable.
#[derive(Debug)]
struct CorruptOutput(&'static str);

impl std::fmt::Display for CorruptOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Model produced corrupted output ({})", self.0)
    }
}

impl std::error::Error for CorruptOutput {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Recovery {
    SmallerTile,
    Fp32,
    NextProvider,
}

/// Reusable scratch memory to avoid per-frame / per-tile heap allocations.
#[derive(Default)]
struct ScratchBuffers {
    in_f16: Vec<f16>,
    in_f32: Vec<f32>,
}

pub struct UpscalerEngine {
    loaded: Mutex<Option<LoadedSession>>,
    scratch: Mutex<ScratchBuffers>,
    /// Lock-free snapshot of active `(provider, fp32_fallback)` for UI polling without blocking.
    /// Bits 0..=1: 0=none, 1=CUDA, 2=DirectML, 3=CPU; bit 7: force_fp32.
    runtime_badge: AtomicU8,
}

fn encode_runtime_badge(provider: ExecutionProvider, force_fp32: bool) -> u8 {
    let code = match provider {
        ExecutionProvider::Cuda => 1,
        ExecutionProvider::DirectMl => 2,
        ExecutionProvider::Cpu => 3,
    };
    code | if force_fp32 { 0x80 } else { 0 }
}

impl Default for UpscalerEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl UpscalerEngine {
    pub fn new() -> Self {
        Self {
            loaded: Mutex::new(None),
            scratch: Mutex::new(ScratchBuffers::default()),
            runtime_badge: AtomicU8::new(0),
        }
    }

    pub fn load_model(
        &self,
        selection: &ModelSelection,
        nvidia_compute_cap: Option<(u32, u32)>,
        progress_tx: Option<&Sender<ProgressEvent>>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        if lock_mutex(&self.loaded, "loaded")?
            .as_ref()
            .is_some_and(|s| &s.selection == selection)
        {
            return Ok(());
        }

        let path = resolve_model_path(selection, progress_tx, cancel)?;

        if let Some(tx) = progress_tx {
            let _ = tx.send(ProgressEvent::Status(format!(
                "Initializing {} ({})...",
                selection.display_label(),
                crate::engine::execution_provider_label(nvidia_compute_cap)
            )));
        }

        let source = SessionSource {
            path,
            nvidia_compute_cap,
            // The published HAT-L export is FP16, which HAT overflows in (black/noise output).
            force_fp32: matches!(selection, ModelSelection::Preset(ModelPreset::NomosHatL)),
        };
        let mut guard = lock_mutex(&self.loaded, "loaded")?;
        // Release the previous model's VRAM before allocating the next one.
        *guard = None;
        let session = open_with_fallback(selection, source)?;
        self.runtime_badge.store(
            encode_runtime_badge(session.provider, session.source.force_fp32),
            Ordering::Relaxed,
        );
        *guard = Some(session);

        Ok(())
    }

    /// Returns the active `(provider_label, used_fp32_fallback)` without locking the session
    /// mutex, so the UI thread can poll it safely during GPU inference.
    pub fn active_runtime_info(&self) -> Option<(&'static str, bool)> {
        let bits = self.runtime_badge.load(Ordering::Relaxed);
        let provider = match bits & 0x03 {
            1 => "CUDA",
            2 => "DirectML",
            3 => "CPU",
            _ => return None,
        };
        Some((provider, (bits & 0x80) != 0))
    }

    /// Optimal micro-batch size for a given frame resolution so we saturate GPU Tensor Cores
    /// without exceeding VRAM or stalling the video pipeline.
    pub fn recommended_video_batch(&self, w: usize, h: usize, vram_tier: VramTier) -> usize {
        let Ok(guard) = self.loaded.lock() else {
            return 1;
        };
        let Some(ref loaded) = *guard else {
            return 1;
        };
        if !loaded.supports_dynamic_batch
            || loaded.selection.is_heavy_transformer()
            || loaded.dtype == ModelDtype::Float32
            || loaded.provider == ExecutionProvider::DirectMl
        {
            return 1;
        }
        vram_tier.recommended_video_batch(w.saturating_mul(h))
    }

    /// Upscales a batch of same-sized RGB24 frames in a single GPU dispatch (or tiled if large).
    /// Returns `(out_w, out_h)` and writes upscaled RGB24 frames into `outputs`.
    #[allow(clippy::too_many_arguments)]
    pub fn upscale_batch_rgb(
        &self,
        inputs: &[&[u8]],
        w: usize,
        h: usize,
        tile_opt: TileSizeOption,
        vram_tier: VramTier,
        outputs: &mut [Vec<u8>],
        cancel: Option<&AtomicBool>,
    ) -> Result<(usize, usize)> {
        self.upscale_batch_rgb_inner(inputs, w, h, tile_opt, vram_tier, outputs, cancel, None)
    }

    /// Upscales a single RGB24 image or frame and returns `(out_rgb, out_w, out_h)`.
    /// Checks `cancel` between tiles and invokes `on_tile_progress(done_tiles, total_tiles)`.
    #[allow(clippy::too_many_arguments)]
    pub fn upscale_image_rgb(
        &self,
        input_rgb: &[u8],
        w: usize,
        h: usize,
        tile_opt: TileSizeOption,
        vram_tier: VramTier,
        cancel: Option<&AtomicBool>,
        on_tile_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<(Vec<u8>, usize, usize)> {
        let mut output = Vec::new();
        let (out_w, out_h) = self.upscale_batch_rgb_inner(
            &[input_rgb],
            w,
            h,
            tile_opt,
            vram_tier,
            std::slice::from_mut(&mut output),
            cancel,
            on_tile_progress,
        )?;
        Ok((output, out_w, out_h))
    }

    #[allow(clippy::too_many_arguments)]
    fn upscale_batch_rgb_inner(
        &self,
        inputs: &[&[u8]],
        w: usize,
        h: usize,
        tile_opt: TileSizeOption,
        vram_tier: VramTier,
        outputs: &mut [Vec<u8>],
        cancel: Option<&AtomicBool>,
        mut on_tile_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<(usize, usize)> {
        ensure!(
            inputs.len() == outputs.len(),
            "input/output batch size mismatch ({} vs {})",
            inputs.len(),
            outputs.len()
        );

        ensure!(w > 0 && h > 0, "Cannot upscale an empty image");
        let in_frame_bytes = w
            .checked_mul(h)
            .and_then(|p| p.checked_mul(3))
            .context("Input image dimensions overflow")?;
        for (idx, frame) in inputs.iter().enumerate() {
            ensure!(
                frame.len() >= in_frame_bytes,
                "Input frame {idx} too small ({} < {in_frame_bytes} bytes)",
                frame.len()
            );
        }

        let mut guard = lock_mutex(&self.loaded, "loaded")?;
        let mut scratch = lock_mutex(&self.scratch, "scratch")?;
        let scale = guard
            .as_ref()
            .context("Upscaler model not loaded before inference")?
            .scale;
        let out_w = w.checked_mul(scale).context("Output width overflow")?;
        let out_h = h.checked_mul(scale).context("Output height overflow")?;
        let out_frame_bytes = out_w
            .checked_mul(out_h)
            .and_then(|p| p.checked_mul(3))
            .context("Output image dimensions overflow")?;

        for out in outputs.iter_mut() {
            out.resize(out_frame_bytes, 0);
        }

        let mut tile_cap = usize::MAX;
        loop {
            let loaded = guard.as_mut().context("Upscaler session lost")?;
            let (max_tile, max_direct_pixels) = effective_tile_limits(
                tile_opt,
                loaded.selection.is_heavy_transformer(),
                loaded.dtype,
                vram_tier,
                loaded.provider,
            );
            let limits = Limits {
                max_tile: max_tile.min(tile_cap),
                max_direct_pixels: max_direct_pixels.min(tile_cap.saturating_mul(tile_cap)),
            };

            crate::debug_log!(
                "INFO",
                "Upscaling {} frame(s) {w}x{h} -> {out_w}x{out_h} | model={} provider={} dtype={:?} vram={vram_tier:?} tile_opt={tile_opt:?} max_tile={}",
                inputs.len(),
                loaded.selection.display_label(),
                loaded.provider.label(),
                loaded.dtype,
                limits.max_tile
            );

            let progress = on_tile_progress
                .as_mut()
                .map(|cb| &mut **cb as &mut dyn FnMut(usize, usize));
            let Err(err) = run_frames(
                loaded, &mut scratch, inputs, w, h, limits, outputs, cancel, progress,
            ) else {
                return Ok((out_w, out_h));
            };
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(err);
            }

            let recovery = next_recovery(
                &err,
                loaded.dtype,
                loaded.provider,
                limits.max_tile,
                loaded.fixed_input.is_some(),
            );
            crate::debug_log!(
                "ERROR",
                "Inference failed on {} ({}), recovery={recovery:?}: {err:#}",
                loaded.selection.display_label(),
                loaded.provider.label()
            );

            match recovery {
                Some(Recovery::SmallerTile) => tile_cap = smaller_tile(limits.max_tile),
                Some(step) => {
                    let selection = loaded.selection.clone();
                    let source = loaded.source.after(step);
                    *guard = None;
                    let reopened = open_with_fallback(&selection, source).with_context(|| {
                        format!("Recovery from inference failure also failed: {err:#}")
                    })?;
                    ensure!(reopened.scale == scale, "Model scale changed while reloading");
                    self.runtime_badge.store(
                        encode_runtime_badge(reopened.provider, reopened.source.force_fp32),
                        Ordering::Relaxed,
                    );
                    *guard = Some(reopened);
                }
                None => {
                    // Never reuse a session whose device may be hung or removed.
                    *guard = None;
                    self.runtime_badge.store(0, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
    }
}

impl SessionSource {
    fn after(&self, step: Recovery) -> Self {
        let mut next = self.clone();
        match step {
            Recovery::SmallerTile => {}
            Recovery::Fp32 => next.force_fp32 = true,
            // Without NVIDIA caps the session factory skips CUDA (DirectML / CPU).
            Recovery::NextProvider => next.nvidia_compute_cap = None,
        }
        next
    }
}

/// Picks the next, strictly more conservative way to run a model after `err`.
fn next_recovery(
    err: &anyhow::Error,
    dtype: ModelDtype,
    provider: ExecutionProvider,
    max_tile: usize,
    fixed_input: bool,
) -> Option<Recovery> {
    let corrupt = err.downcast_ref::<CorruptOutput>().is_some();
    let message = format!("{err:#}").to_ascii_lowercase();
    // Allocation failures, plus DirectML device removal after a GPU timeout.
    let out_of_memory = ["out of memory", "allocate", "8007000e", "887a0005", "887a0006"]
        .iter()
        .any(|needle| message.contains(needle));
    let can_shrink = !fixed_input && max_tile > MIN_TILE;

    if out_of_memory && can_shrink {
        Some(Recovery::SmallerTile)
    } else if corrupt && dtype == ModelDtype::Float16 {
        Some(Recovery::Fp32)
    } else if provider == ExecutionProvider::Cuda {
        Some(Recovery::NextProvider)
    } else if !corrupt && can_shrink {
        Some(Recovery::SmallerTile)
    } else {
        None
    }
}

fn smaller_tile(max_tile: usize) -> usize {
    ((max_tile / 2) / TILE_ALIGN * TILE_ALIGN).max(MIN_TILE)
}

/// Disk cache path for an FP16->FP32 converted model (e.g. `4xNomos8kSCHAT-L_fp32_cache.onnx`).
fn fp32_cache_path(src: &std::path::Path) -> PathBuf {
    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    src.with_file_name(format!("{stem}_fp32_cache.onnx"))
}

/// Ensures an up-to-date on-disk FP32 converted copy of `src` exists, avoiding repeated
/// 160MB->320MB in-memory conversion on subsequent launches. Falls back to in-memory bytes if
/// writing to disk fails (e.g. read-only directory).
fn load_or_create_fp32(src: &std::path::Path) -> Result<(PathBuf, Option<Vec<u8>>)> {
    let cache = fp32_cache_path(src);
    if let (Ok(src_meta), Ok(cache_meta)) = (std::fs::metadata(src), std::fs::metadata(&cache))
        && cache_meta.len() > src_meta.len()
        && cache_meta.modified().ok() >= src_meta.modified().ok()
    {
        return Ok((cache, None));
    }

    let bytes = std::fs::read(src).with_context(|| format!("Failed to read {}", src.display()))?;
    let converted = fp32::fp16_to_fp32(&bytes).context("Failed to convert model to FP32")?;

    // Best-effort atomic write to cache so future runs load directly from file.
    let tmp = cache.with_extension("onnx.part");
    if std::fs::write(&tmp, &converted).is_ok() {
        let _ = std::fs::remove_file(&cache);
        if std::fs::rename(&tmp, &cache).is_ok() {
            return Ok((cache, None));
        }
        let _ = std::fs::remove_file(&tmp);
    }

    Ok((src.to_path_buf(), Some(converted)))
}

/// Opens a session and verifies it with a tiny inference, stepping down to safer configurations
/// (FP32, then another provider) until one works.
fn open_with_fallback(
    selection: &ModelSelection,
    mut source: SessionSource,
) -> Result<LoadedSession> {
    let mut fp32_ready: Option<(PathBuf, Option<Vec<u8>>)> = None;
    loop {
        let (session_path, converted_bytes) = if source.force_fp32 {
            let (p, b) = match fp32_ready {
                Some(ref pair) => pair,
                None => fp32_ready.insert(load_or_create_fp32(&source.path)?),
            };
            (p.as_path(), b.as_deref())
        } else {
            (source.path.as_path(), None)
        };
        let mut loaded = open_session(selection, &source, session_path, converted_bytes)?;
        match probe_scale(&mut loaded) {
            Ok(scale) => {
                loaded.scale = scale;
                crate::debug_log!(
                    "INFO",
                    "Upscaler ready: model={}, provider={}, dtype={:?}, scale={scale}x, dynamic_batch={}, fixed_input={:?}",
                    selection.display_label(),
                    loaded.provider.label(),
                    loaded.dtype,
                    loaded.supports_dynamic_batch,
                    loaded.fixed_input
                );
                return Ok(loaded);
            }
            Err(err) => {
                let recovery = next_recovery(&err, loaded.dtype, loaded.provider, 0, true);
                crate::debug_log!("ERROR", "Model probe failed, recovery={recovery:?}: {err:#}");
                let Some(step) = recovery else {
                    return Err(err.context(format!(
                        "{} cannot run on this system",
                        selection.display_label()
                    )));
                };
                source = source.after(step);
            }
        }
    }
}

fn open_session(
    selection: &ModelSelection,
    source: &SessionSource,
    session_path: &std::path::Path,
    converted: Option<&[u8]>,
) -> Result<LoadedSession> {
    let env = crate::engine::shared_ort_env()?;
    let (session, provider) = crate::engine::create_ort_session(
        &env,
        session_path,
        source.nvidia_compute_cap,
        converted,
    )?;

    let input = session
        .inputs()
        .first()
        .context("ONNX model has no inputs")?;
    let input_name = input.name().to_string();
    let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
        bail!("Model input is not a tensor");
    };
    let dtype = match ty {
        TensorElementType::Float16 => ModelDtype::Float16,
        TensorElementType::Float32 => ModelDtype::Float32,
        other => bail!("Unsupported model input type {other:?} (expected FP16 or FP32)"),
    };
    ensure!(
        shape.len() == 4 && matches!(shape[1], -1 | 3),
        "Unsupported model input shape {shape:?} (expected [batch, 3, height, width])"
    );
    // Dynamic dimensions are reported as -1.
    let supports_dynamic_batch = shape[0] < 0;
    let fixed_input = (shape[2] > 0 && shape[3] > 0)
        .then(|| (shape[2] as usize, shape[3] as usize));
    let output_name = session
        .outputs()
        .first()
        .context("ONNX model has no outputs")?
        .name()
        .to_string();

    Ok(LoadedSession {
        selection: selection.clone(),
        session,
        source: source.clone(),
        provider,
        input_name,
        output_name,
        dtype,
        scale: 1,
        supports_dynamic_batch,
        fixed_input,
    })
}

/// Runs a non-neutral flat tile (`[64, 128, 192]`) to learn the model's real scale factor and
/// catch broken configurations (all-black, all-white, uniform noise, or channel swaps) before
/// any user pixels are processed.
fn probe_scale(loaded: &mut LoadedSession) -> Result<usize> {
    let (h, w) = loaded.fixed_input.unwrap_or((TILE_ALIGN, TILE_ALIGN));
    let mut probe = vec![0u8; w * h * 3];
    for px in probe.as_chunks_mut::<3>().0 {
        *px = [64, 128, 192];
    }
    let rect = TileExtract {
        x0: 0,
        y0: 0,
        tile_w: w,
        tile_h: h,
        valid_x: 0,
        valid_y: 0,
        valid_w: w,
        valid_h: h,
    };
    let mut scratch = ScratchBuffers::default();
    let frame = 3 * w * h;
    let shape = [1, 3, h, w];

    macro_rules! run_probe {
        ($buf:ident, $zero:expr, $ty:ty, $extract:ident, $unpack:ident) => {{
            scratch.$buf.resize(frame, $zero);
            let in_sums = $extract(&probe, w, h, rect, &mut scratch.$buf);
            let tensor = TensorRef::from_array_view((shape, &scratch.$buf[..frame]))
                .context("Failed to create probe input tensor")?;
            let outputs = loaded
                .session
                .run(ort::inputs![loaded.input_name.as_str() => tensor])
                .context("ONNX probe inference failed")?;
            let (out_shape, data) = outputs[loaded.output_name.as_str()]
                .try_extract_tensor::<$ty>()
                .context("Failed to extract probe output tensor")?;
            ensure!(
                out_shape.len() == 4
                    && out_shape[0] == 1
                    && out_shape[1] == 3
                    && out_shape[2] > 0
                    && out_shape[3] > 0,
                "Unsupported model output shape {out_shape:?}"
            );
            let (out_h, out_w) = (out_shape[2] as usize, out_shape[3] as usize);
            let scale = out_w / w;
            ensure!(
                scale >= 1 && out_w == w * scale && out_h == h * scale,
                "Unsupported model output size {out_w}x{out_h} for a {w}x{h} input"
            );
            let out_frame = out_w
                .checked_mul(out_h)
                .and_then(|p| p.checked_mul(3))
                .context("Probe output tensor dimensions overflow")?;
            ensure!(
                data.len() == out_frame,
                "Probe output tensor length mismatch (got {}, expected {out_frame})",
                data.len()
            );
            let mut out_rgb = vec![0u8; out_frame];
            let region = TileBlit {
                src_x: 0,
                src_y: 0,
                dst_x: 0,
                dst_y: 0,
                width: out_w,
                height: out_h,
            };
            let out_sums = $unpack(data, out_w, out_h, &mut out_rgb, out_w, out_h, region)
                .map_err(|()| CorruptOutput("NaN or infinite values"))?;
            check_color_drift(
                &loaded.selection,
                in_sums,
                w * h,
                out_sums,
                out_w * out_h,
            )?;
            Ok(scale)
        }};
    }

    match loaded.dtype {
        ModelDtype::Float16 => run_probe!(
            in_f16,
            f16::ZERO,
            f16,
            extract_tile_to_chw_f16,
            unpack_tile_crop_f16
        ),
        ModelDtype::Float32 => run_probe!(
            in_f32,
            0.0,
            f32,
            extract_tile_to_chw_f32,
            unpack_tile_crop_f32
        ),
    }
}

/// Rejects output whose average color drifts far from the input: restoration and upscaling
/// presets preserve it, so a large shift means numerical failure. Custom models may legitimately
/// recolor, so they are only checked for non-finite values during unpack.
fn check_color_drift(
    selection: &ModelSelection,
    in_sums: [u64; 3],
    in_pixels: usize,
    out_sums: [u64; 3],
    out_pixels: usize,
) -> Result<()> {
    const MAX_DRIFT: u64 = 40;
    if matches!(selection, ModelSelection::Custom(_)) {
        return Ok(());
    }
    let in_n = in_pixels.max(1) as u64;
    let out_n = out_pixels.max(1) as u64;
    let drifted = (0..3).any(|c| (in_sums[c] / in_n).abs_diff(out_sums[c] / out_n) > MAX_DRIFT);
    if drifted {
        return Err(CorruptOutput("colors do not match the input").into());
    }
    Ok(())
}

/// Packs, runs, validates, and unpacks a chunk of `(frame, tile)` jobs directly between
/// `inputs` and `outputs` with zero intermediate RGB tile buffers.
#[allow(clippy::too_many_arguments)]
fn infer_and_blit_chunk(
    loaded: &mut LoadedSession,
    scratch: &mut ScratchBuffers,
    inputs: &[&[u8]],
    outputs: &mut [Vec<u8>],
    chunk: &[(usize, &TileJob)],
    w: usize,
    h: usize,
    tile_w: usize,
    tile_h: usize,
) -> Result<()> {
    let n = chunk.len();
    let scale = loaded.scale;
    let frame = 3 * tile_w * tile_h;
    let total = n * frame;
    let shape = [n, 3, tile_h, tile_w];
    let dst_w = w * scale;
    let dst_h = h * scale;
    let mut in_sums = Vec::with_capacity(n);

    macro_rules! run_chunk {
        ($buf:ident, $zero:expr, $ty:ty, $extract:ident, $unpack:ident) => {{
            if scratch.$buf.len() < total {
                scratch.$buf.resize(total, $zero);
            }
            for (&(frame_idx, tile), dst_chw) in chunk
                .iter()
                .zip(scratch.$buf[..total].chunks_exact_mut(frame))
            {
                let rect = TileExtract {
                    x0: tile.src_x0,
                    y0: tile.src_y0,
                    tile_w,
                    tile_h,
                    valid_x: tile.valid_x0 - tile.src_x0,
                    valid_y: tile.valid_y0 - tile.src_y0,
                    valid_w: tile.valid_w,
                    valid_h: tile.valid_h,
                };
                in_sums.push($extract(inputs[frame_idx], w, h, rect, dst_chw));
            }

            let tensor = TensorRef::from_array_view((shape, &scratch.$buf[..total]))
                .context("Failed to create input tensor")?;
            let ort_outputs = loaded
                .session
                .run(ort::inputs![loaded.input_name.as_str() => tensor])
                .context("ONNX inference failed")?;
            let (out_shape, data) = ort_outputs[loaded.output_name.as_str()]
                .try_extract_tensor::<$ty>()
                .context("Failed to extract output tensor")?;
            ensure!(
                out_shape.len() == 4
                    && out_shape[0] == n as i64
                    && out_shape[1] == 3
                    && out_shape[2] > 0
                    && out_shape[3] > 0,
                "Unsupported model output shape {out_shape:?}"
            );
            let (out_th, out_tw) = (out_shape[2] as usize, out_shape[3] as usize);
            ensure!(
                out_tw == tile_w * scale && out_th == tile_h * scale,
                "Model returned {out_tw}x{out_th} for a {tile_w}x{tile_h} tile at {scale}x"
            );
            let out_frame = out_tw
                .checked_mul(out_th)
                .and_then(|p| p.checked_mul(3))
                .context("Model output tensor dimensions overflow")?;
            ensure!(
                data.len() == n.saturating_mul(out_frame),
                "Model output tensor length mismatch (got {}, expected {})",
                data.len(),
                n.saturating_mul(out_frame)
            );

            for ((&(frame_idx, tile), &tile_in_sums), tile_out_chw) in chunk
                .iter()
                .zip(in_sums.iter())
                .zip(data.chunks_exact(out_frame))
            {
                let region = tile.blit_region(scale);
                let out_sums = $unpack(
                    tile_out_chw,
                    out_tw,
                    out_th,
                    &mut outputs[frame_idx],
                    dst_w,
                    dst_h,
                    region,
                )
                .map_err(|()| CorruptOutput("NaN or infinite values"))?;
                check_color_drift(
                    &loaded.selection,
                    tile_in_sums,
                    tile.valid_w * tile.valid_h,
                    out_sums,
                    region.width * region.height,
                )?;
            }
            Ok(())
        }};
    }

    match loaded.dtype {
        ModelDtype::Float16 => run_chunk!(
            in_f16,
            f16::ZERO,
            f16,
            extract_tile_to_chw_f16,
            unpack_tile_crop_f16
        ),
        ModelDtype::Float32 => run_chunk!(
            in_f32,
            0.0,
            f32,
            extract_tile_to_chw_f32,
            unpack_tile_crop_f32
        ),
    }
}

#[derive(Debug, Clone, Copy)]
struct Limits {
    max_tile: usize,
    max_direct_pixels: usize,
}

/// Upscales same-sized frames, whole when they are small enough and tile by tile otherwise.
/// Model inputs are always padded to `TILE_ALIGN` multiples (window-attention and U-Net models
/// reject other sizes) and the padding is cropped from the result.
#[allow(clippy::too_many_arguments)]
fn run_frames(
    loaded: &mut LoadedSession,
    scratch: &mut ScratchBuffers,
    inputs: &[&[u8]],
    w: usize,
    h: usize,
    limits: Limits,
    outputs: &mut [Vec<u8>],
    cancel: Option<&AtomicBool>,
    mut on_tile_progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<()> {
    let (pad_w, pad_h) = (
        w.next_multiple_of(TILE_ALIGN),
        h.next_multiple_of(TILE_ALIGN),
    );
    let direct =
        loaded.fixed_input.is_none() && pad_w.saturating_mul(pad_h) <= limits.max_direct_pixels;
    let (tile_w, tile_h, tiles) = if direct {
        let whole = TileJob {
            src_x0: 0,
            src_y0: 0,
            valid_x0: 0,
            valid_y0: 0,
            valid_w: w,
            valid_h: h,
        };
        (pad_w, pad_h, vec![whole])
    } else if let Some((fixed_h, fixed_w)) = loaded.fixed_input {
        ensure!(
            fixed_w > 2 * TILE_PAD && fixed_h > 2 * TILE_PAD,
            "Model input size {fixed_w}x{fixed_h} is too small for tiling"
        );
        (fixed_w, fixed_h, tile_grid(w, h, fixed_w, fixed_h))
    } else {
        plan_tiles(w, h, limits.max_tile)
    };

    // Each job is one (frame, tile) pair, so video batching and image tiling share one path.
    let jobs: Vec<(usize, &TileJob)> = (0..inputs.len())
        .flat_map(|frame| tiles.iter().map(move |tile| (frame, tile)))
        .collect();
    let batch = if !loaded.supports_dynamic_batch {
        1
    } else if direct {
        inputs.len()
    } else {
        effective_tile_batch(
            true,
            loaded.selection.is_heavy_transformer(),
            loaded.dtype,
            loaded.provider,
            tile_w,
            tile_h,
            limits.max_direct_pixels,
        )
    };
    crate::debug_log!(
        "INFO",
        "Dispatch: {} job(s) of {tile_w}x{tile_h}, batch={batch}",
        jobs.len()
    );

    let mut done = 0;
    for chunk in jobs.chunks(batch) {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Cancelled");
        }
        infer_and_blit_chunk(loaded, scratch, inputs, outputs, chunk, w, h, tile_w, tile_h)?;

        done += chunk.len();
        if let Some(cb) = on_tile_progress.as_deref_mut() {
            cb(done, jobs.len());
        }
    }

    Ok(())
}

/// Computes `(max_tile_px, max_direct_pixels)` accounting for provider and precision stability.
/// FP32 transformers use 256px auto tiles (same speed as larger ones at under half the peak VRAM,
/// and no spill when other apps hold VRAM), DirectML also stays under Windows' 2s TDR timeout,
/// and FP32 models cap auto tiles at 512px to avoid VRAM spillover on large convolutions.
fn effective_tile_limits(
    tile_opt: TileSizeOption,
    is_heavy: bool,
    dtype: ModelDtype,
    vram_tier: VramTier,
    provider: ExecutionProvider,
) -> (usize, usize) {
    let mut max_tile = tile_opt.max_tile_px(is_heavy, vram_tier);
    if tile_opt == TileSizeOption::Auto {
        if is_heavy && dtype == ModelDtype::Float32 {
            max_tile = max_tile.min(256);
        } else if is_heavy && provider == ExecutionProvider::DirectMl {
            max_tile = match vram_tier {
                VramTier::High => max_tile.min(256),
                VramTier::Medium | VramTier::Low => max_tile.min(192),
            };
        } else if dtype == ModelDtype::Float32 && !is_heavy {
            max_tile = max_tile.min(512);
        }
    }

    let tier_direct_pixels = vram_tier.max_direct_pixels(is_heavy);
    let max_direct_pixels = if dtype == ModelDtype::Float32
        || is_heavy
        || provider == ExecutionProvider::DirectMl
        || max_tile <= 256
    {
        tier_direct_pixels.min(max_tile.saturating_mul(max_tile))
    } else {
        tier_direct_pixels
    };
    (max_tile, max_direct_pixels)
}

/// Number of tiles dispatched per GPU call.
/// Heavy transformers, FP32 models, and DirectML run 1 tile at a time to avoid TDR timeouts and
/// VRAM spikes; FP16 CUDA models stay within the `max_direct_pixels` budget.
fn effective_tile_batch(
    supports_dynamic_batch: bool,
    is_heavy: bool,
    dtype: ModelDtype,
    provider: ExecutionProvider,
    tile_w: usize,
    tile_h: usize,
    max_direct_pixels: usize,
) -> usize {
    if !supports_dynamic_batch
        || is_heavy
        || dtype == ModelDtype::Float32
        || provider == ExecutionProvider::DirectMl
    {
        return 1;
    }
    let tile_pixels = tile_w.saturating_mul(tile_h).max(1);
    (max_direct_pixels / tile_pixels).clamp(1, 4)
}

struct TileJob {
    src_x0: usize,
    src_y0: usize,
    valid_x0: usize,
    valid_y0: usize,
    valid_w: usize,
    valid_h: usize,
}

impl TileJob {
    fn blit_region(&self, scale: usize) -> TileBlit {
        TileBlit {
            src_x: (self.valid_x0 - self.src_x0) * scale,
            src_y: (self.valid_y0 - self.src_y0) * scale,
            dst_x: self.valid_x0 * scale,
            dst_y: self.valid_y0 * scale,
            width: self.valid_w * scale,
            height: self.valid_h * scale,
        }
    }
}

/// Uniform tiles (so compiled GPU kernels are reused) no larger than `max_tile`.
fn plan_tiles(w: usize, h: usize, max_tile: usize) -> (usize, usize, Vec<TileJob>) {
    let size = |len: usize| {
        (len + 2 * TILE_PAD)
            .next_multiple_of(TILE_ALIGN)
            .min(max_tile)
    };
    let (tile_w, tile_h) = (size(w), size(h));
    (tile_w, tile_h, tile_grid(w, h, tile_w, tile_h))
}

/// Covers a `w`x`h` image with the non-overlapping interiors of `tile_w`x`tile_h` tiles.
fn tile_grid(w: usize, h: usize, tile_w: usize, tile_h: usize) -> Vec<TileJob> {
    let step_x = tile_w - 2 * TILE_PAD;
    let step_y = tile_h - 2 * TILE_PAD;

    let mut tiles = Vec::new();
    for y in (0..h).step_by(step_y) {
        for x in (0..w).step_by(step_x) {
            tiles.push(TileJob {
                src_x0: x.saturating_sub(TILE_PAD),
                src_y0: y.saturating_sub(TILE_PAD),
                valid_x0: x,
                valid_y0: y,
                valid_w: step_x.min(w - x),
                valid_h: step_y.min(h - y),
            });
        }
    }
    tiles
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_batch_and_limits_protect_directml_and_fp32_models() {
        let direct_hi = VramTier::High.max_direct_pixels(false);
        assert_eq!(
            effective_tile_batch(true, true, ModelDtype::Float16, ExecutionProvider::DirectMl, 256, 256, direct_hi),
            1
        );
        assert_eq!(
            effective_tile_batch(true, false, ModelDtype::Float16, ExecutionProvider::DirectMl, 512, 512, direct_hi),
            1
        );
        assert_eq!(
            effective_tile_batch(true, true, ModelDtype::Float16, ExecutionProvider::Cuda, 256, 256, direct_hi),
            1
        );
        // FP32 models always run 1 tile at a time to avoid VRAM explosion
        assert_eq!(
            effective_tile_batch(true, false, ModelDtype::Float32, ExecutionProvider::Cuda, 512, 512, direct_hi),
            1
        );
        // FP16 CUDA models respect max_direct_pixels budget (768x768 -> 1, 512x512 -> 3, 256x256 -> 4)
        assert_eq!(
            effective_tile_batch(true, false, ModelDtype::Float16, ExecutionProvider::Cuda, 768, 768, direct_hi),
            1
        );
        assert_eq!(
            effective_tile_batch(true, false, ModelDtype::Float16, ExecutionProvider::Cuda, 512, 512, direct_hi),
            3
        );
        assert_eq!(
            effective_tile_batch(true, false, ModelDtype::Float16, ExecutionProvider::Cuda, 256, 256, direct_hi),
            4
        );
        assert_eq!(
            effective_tile_batch(false, false, ModelDtype::Float16, ExecutionProvider::Cuda, 256, 256, direct_hi),
            1
        );

        let (dml_high_heavy, _) = effective_tile_limits(
            TileSizeOption::Auto,
            true,
            ModelDtype::Float16,
            VramTier::High,
            ExecutionProvider::DirectMl,
        );
        assert_eq!(dml_high_heavy, 256);

        let (dml_med_heavy, _) = effective_tile_limits(
            TileSizeOption::Auto,
            true,
            ModelDtype::Float16,
            VramTier::Medium,
            ExecutionProvider::DirectMl,
        );
        assert_eq!(dml_med_heavy, 192);

        let (cuda_high_fp32, cuda_high_fp32_direct) = effective_tile_limits(
            TileSizeOption::Auto,
            false,
            ModelDtype::Float32,
            VramTier::High,
            ExecutionProvider::Cuda,
        );
        assert_eq!(cuda_high_fp32, 512);
        assert_eq!(cuda_high_fp32_direct, 512 * 512);

        let (cuda_high_heavy, _) = effective_tile_limits(
            TileSizeOption::Auto,
            true,
            ModelDtype::Float16,
            VramTier::High,
            ExecutionProvider::Cuda,
        );
        assert_eq!(cuda_high_heavy, 384);

        let (cuda_high_heavy_fp32, _) = effective_tile_limits(
            TileSizeOption::Auto,
            true,
            ModelDtype::Float32,
            VramTier::High,
            ExecutionProvider::Cuda,
        );
        assert_eq!(cuda_high_heavy_fp32, 256);
    }

    #[test]
    fn plan_tiles_covers_full_image_with_uniform_aligned_tiles() {
        let (tile_w, tile_h, tiles) = plan_tiles(1000, 600, 512);
        assert_eq!(tile_w % TILE_ALIGN, 0);
        assert_eq!(tile_h % TILE_ALIGN, 0);
        assert!(tile_w <= 512 && tile_h <= 512);

        let covered_area: usize = tiles.iter().map(|t| t.valid_w * t.valid_h).sum();
        assert_eq!(covered_area, 1000 * 600);
        for t in &tiles {
            assert!(t.valid_x0 + t.valid_w <= 1000);
            assert!(t.valid_y0 + t.valid_h <= 600);
            assert!(t.src_x0 <= t.valid_x0);
            assert!(t.src_y0 <= t.valid_y0);
        }
    }

    #[test]
    fn plan_tiles_handles_tiny_and_narrow_images() {
        for (w, h) in [(1, 1), (17, 33), (4000, 3), (385, 385)] {
            let (tile_w, tile_h, tiles) = plan_tiles(w, h, 384);
            assert_eq!((tile_w % TILE_ALIGN, tile_h % TILE_ALIGN), (0, 0));
            let covered: usize = tiles.iter().map(|t| t.valid_w * t.valid_h).sum();
            assert_eq!(covered, w * h);
        }
    }

    #[test]
    fn recovery_steps_get_strictly_safer_and_terminate() {
        use ExecutionProvider::{Cuda, DirectMl};
        let corrupt = anyhow::Error::from(CorruptOutput("test"));
        let oom = anyhow::anyhow!("Failed to allocate memory for requested buffer");
        let other = anyhow::anyhow!("CUDNN_FE failure 8");
        let f16 = ModelDtype::Float16;
        let f32 = ModelDtype::Float32;

        assert_eq!(next_recovery(&oom, f32, Cuda, 512, false), Some(Recovery::SmallerTile));
        assert_eq!(next_recovery(&corrupt, f16, Cuda, 512, false), Some(Recovery::Fp32));
        assert_eq!(next_recovery(&corrupt, f32, Cuda, 512, false), Some(Recovery::NextProvider));
        assert_eq!(next_recovery(&corrupt, f32, DirectMl, 512, false), None);
        assert_eq!(next_recovery(&other, f32, Cuda, 512, false), Some(Recovery::NextProvider));
        assert_eq!(next_recovery(&other, f32, DirectMl, MIN_TILE, false), None);
        assert_eq!(next_recovery(&oom, f32, DirectMl, 512, true), None);
        assert_eq!(smaller_tile(512), 256);
        assert_eq!(smaller_tile(192), MIN_TILE);
    }

    #[test]
    fn color_drift_is_rejected_for_presets_only() {
        let preset = ModelSelection::Preset(ModelPreset::NomosHatL);
        assert!(check_color_drift(&preset, [128 * 4; 3], 4, [0; 3], 16).is_err());
        assert!(check_color_drift(&preset, [128 * 4; 3], 4, [130 * 16; 3], 16).is_ok());
        let custom = ModelSelection::Custom(PathBuf::from("colorize.onnx"));
        assert!(check_color_drift(&custom, [128 * 4; 3], 4, [0; 3], 16).is_ok());
    }
}
