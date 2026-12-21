use crate::config::{ModelPreset, ProgressEvent};
use crate::engine::tensor::{
    TileBlit, TileExtract, blit_tile_crop_rgb24, chw_f16_to_rgb24, chw_f32_to_rgb24,
    extract_tile_rgb24, rgb24_to_chw_f16, rgb24_to_chw_f32,
};
use crate::models::ensure_model;
use anyhow::{Context, Result, anyhow, ensure};
use crossbeam_channel::Sender;
use half::f16;
use ort::ep::DirectML;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef, ValueType};
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, MutexGuard};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelDtype {
    Float16,
    Float32,
}

struct LoadedSession {
    preset: ModelPreset,
    session: Session,
    input_name: String,
    output_name: String,
    dtype: ModelDtype,
    scale: usize,
    supports_dynamic_batch: bool,
}

/// Reusable scratch memory to avoid per-frame / per-tile heap allocations.
#[derive(Default)]
struct ScratchBuffers {
    in_f16: Vec<f16>,
    in_f32: Vec<f32>,
    tile_in_rgb: Vec<u8>,
    tile_out_rgb: Vec<u8>,
}

pub struct UpscalerEngine {
    loaded: Mutex<Option<LoadedSession>>,
    scratch: Mutex<ScratchBuffers>,
}

impl Default for UpscalerEngine {
    fn default() -> Self {
        Self::new()
    }
}

fn lock_mutex<'a, T>(mutex: &'a Mutex<T>, name: &str) -> Result<MutexGuard<'a, T>> {
    mutex
        .lock()
        .map_err(|_| anyhow!("Internal lock poisoned ({name})"))
}

impl UpscalerEngine {
    pub fn new() -> Self {
        Self {
            loaded: Mutex::new(None),
            scratch: Mutex::new(ScratchBuffers::default()),
        }
    }

    /// Ensures the requested model is downloaded and compiled onto the GPU via DirectML.
    pub fn load_model(
        &self,
        preset: ModelPreset,
        progress_tx: Option<&Sender<ProgressEvent>>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        if lock_mutex(&self.loaded, "loaded")?
            .as_ref()
            .is_some_and(|s| s.preset == preset)
        {
            return Ok(());
        }

        let path = ensure_model(preset, progress_tx, cancel)?;

        if let Some(tx) = progress_tx {
            let _ = tx.send(ProgressEvent::Status(format!(
                "Initializing {} on GPU (DirectML)...",
                preset.label()
            )));
        }

        let env = ort::init()
            .with_name("velox")
            .build()
            .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;

        // DirectML requires memory_pattern = false and sequential execution for optimal GPU scheduling
        let session = Session::builder(&env)
            .map_err(|e| anyhow!("Failed to create ONNX session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("Failed to disable memory pattern: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("Failed to set sequential execution: {e}"))?
            .with_execution_providers([DirectML::default().with_device_id(0).build()])
            .map_err(|e| anyhow!("Failed to register DirectML execution provider: {e}"))?
            .commit_from_file(&path)
            .map_err(|e| anyhow!("Failed to load ONNX model from {}: {e}", path.display()))?;

        let input_meta = session
            .inputs()
            .first()
            .context("ONNX model has no inputs")?;
        let input_name = input_meta.name().to_string();
        let (dtype, supports_dynamic_batch) = match input_meta.dtype() {
            ValueType::Tensor { ty, shape, .. } => {
                let dt = match ty {
                    TensorElementType::Float16 => ModelDtype::Float16,
                    _ => ModelDtype::Float32,
                };
                // Dynamic batch dim is represented as -1 in ONNX shape metadata
                let dyn_batch = shape.first().copied().is_some_and(|d| d < 0);
                (dt, dyn_batch)
            }
            _ => (ModelDtype::Float32, false),
        };

        let output_name = session
            .outputs()
            .first()
            .context("ONNX model has no outputs")?
            .name()
            .to_string();

        let mut guard = lock_mutex(&self.loaded, "loaded")?;
        *guard = Some(LoadedSession {
            preset,
            session,
            input_name,
            output_name,
            dtype,
            scale: preset.native_scale(),
            supports_dynamic_batch,
        });

        Ok(())
    }

    /// Optimal micro-batch size for a given frame resolution so we saturate GPU Tensor Cores
    /// without exceeding VRAM or stalling the video pipeline.
    pub fn recommended_video_batch(&self, w: usize, h: usize) -> usize {
        let dyn_batch = self
            .loaded
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|s| s.supports_dynamic_batch))
            .unwrap_or(false);
        if !dyn_batch {
            return 1;
        }
        let pixels = w.saturating_mul(h);
        if pixels <= 320 * 240 {
            8
        } else if pixels <= 640 * 360 {
            4
        } else if pixels <= 854 * 480 {
            2
        } else {
            1
        }
    }

    /// Upscales a batch of same-sized RGB24 frames in a single GPU dispatch (or tiled if large).
    /// Returns `(out_w, out_h)` and writes upscaled RGB24 frames into `outputs`.
    pub fn upscale_batch_rgb(
        &self,
        inputs: &[&[u8]],
        w: usize,
        h: usize,
        outputs: &mut [Vec<u8>],
    ) -> Result<(usize, usize)> {
        ensure!(
            inputs.len() == outputs.len(),
            "input/output batch size mismatch ({} vs {})",
            inputs.len(),
            outputs.len()
        );

        let mut guard = lock_mutex(&self.loaded, "loaded")?;
        let loaded = guard
            .as_mut()
            .context("Upscaler model not loaded before inference")?;
        let mut scratch = lock_mutex(&self.scratch, "scratch")?;

        let scale = loaded.scale;
        let out_w = w * scale;
        let out_h = h * scale;

        if inputs.is_empty() {
            return Ok((out_w, out_h));
        }

        let out_frame_bytes = out_w * out_h * 3;
        for out in outputs.iter_mut() {
            out.resize(out_frame_bytes, 0);
        }

        // Direct single-dispatch path for small/medium frames; heavier Transformer models
        // use smaller tiles in FP32 to cap peak VRAM on 16 GB GPUs.
        let max_direct_pixels = if loaded.preset.is_heavy_transformer() {
            256 * 256
        } else {
            640 * 512
        };
        if w * h <= max_direct_pixels {
            if loaded.supports_dynamic_batch || inputs.len() == 1 {
                run_batch_direct(loaded, &mut scratch, inputs, w, h, outputs)?;
            } else {
                for (inp, out) in inputs.iter().zip(outputs.iter_mut()) {
                    run_batch_direct(loaded, &mut scratch, &[*inp], w, h, std::slice::from_mut(out))?;
                }
            }
        } else {
            for (inp, out) in inputs.iter().zip(outputs.iter_mut()) {
                run_single_tiled(loaded, &mut scratch, inp, w, h, out)?;
            }
        }

        Ok((out_w, out_h))
    }

    /// Upscales a single RGB24 image or frame and returns `(out_rgb, out_w, out_h)`.
    pub fn upscale_image_rgb(
        &self,
        input_rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<(Vec<u8>, usize, usize)> {
        let mut output = Vec::new();
        let (out_w, out_h) =
            self.upscale_batch_rgb(&[input_rgb], w, h, std::slice::from_mut(&mut output))?;
        Ok((output, out_w, out_h))
    }
}

fn run_batch_direct(
    loaded: &mut LoadedSession,
    scratch: &mut ScratchBuffers,
    inputs: &[&[u8]],
    w: usize,
    h: usize,
    outputs: &mut [Vec<u8>],
) -> Result<()> {
    let batch = inputs.len();
    let in_frame_elems = 3 * w * h;
    let total_in_elems = batch * in_frame_elems;
    let out_w = w * loaded.scale;
    let out_h = h * loaded.scale;
    let out_frame_elems = 3 * out_w * out_h;
    let shape = [batch, 3, h, w];

    match loaded.dtype {
        ModelDtype::Float16 => {
            if scratch.in_f16.len() < total_in_elems {
                scratch.in_f16.resize(total_in_elems, f16::ZERO);
            }
            for (b, inp) in inputs.iter().enumerate() {
                let slice = &mut scratch.in_f16[b * in_frame_elems..(b + 1) * in_frame_elems];
                rgb24_to_chw_f16(inp, slice, w, h);
            }

            let tensor = TensorRef::from_array_view((shape, &scratch.in_f16[..total_in_elems]))
                .context("Failed to create FP16 input tensor view")?;
            let ort_outputs = loaded
                .session
                .run(ort::inputs![loaded.input_name.as_str() => tensor])
                .context("ONNX FP16 inference failed")?;

            let (_, out_slice) = ort_outputs[loaded.output_name.as_str()]
                .try_extract_tensor::<f16>()
                .context("Failed to extract FP16 output tensor")?;

            for (b, out_rgb) in outputs.iter_mut().enumerate() {
                let frame_slice = &out_slice[b * out_frame_elems..(b + 1) * out_frame_elems];
                chw_f16_to_rgb24(frame_slice, out_rgb, out_w, out_h);
            }
        }
        ModelDtype::Float32 => {
            if scratch.in_f32.len() < total_in_elems {
                scratch.in_f32.resize(total_in_elems, 0.0);
            }
            for (b, inp) in inputs.iter().enumerate() {
                let slice = &mut scratch.in_f32[b * in_frame_elems..(b + 1) * in_frame_elems];
                rgb24_to_chw_f32(inp, slice, w, h);
            }

            let tensor = TensorRef::from_array_view((shape, &scratch.in_f32[..total_in_elems]))
                .context("Failed to create FP32 input tensor view")?;
            let ort_outputs = loaded
                .session
                .run(ort::inputs![loaded.input_name.as_str() => tensor])
                .context("ONNX FP32 inference failed")?;

            let (_, out_slice) = ort_outputs[loaded.output_name.as_str()]
                .try_extract_tensor::<f32>()
                .context("Failed to extract FP32 output tensor")?;

            for (b, out_rgb) in outputs.iter_mut().enumerate() {
                let frame_slice = &out_slice[b * out_frame_elems..(b + 1) * out_frame_elems];
                chw_f32_to_rgb24(frame_slice, out_rgb, out_w, out_h);
            }
        }
    }

    Ok(())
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

fn run_single_tiled(
    loaded: &mut LoadedSession,
    scratch: &mut ScratchBuffers,
    input_rgb: &[u8],
    w: usize,
    h: usize,
    output_rgb: &mut [u8],
) -> Result<()> {
    let scale = loaded.scale;
    let out_w = w * scale;
    let out_h = h * scale;

    // Choose uniform tile dimensions (multiple of 16) so DirectML reuses compiled GPU kernels.
    // Heavier Transformer models (DAT, HAT-L, SCUNet) use 256px tiles in FP32 to cap VRAM.
    let (tile_core, max_tile) = if loaded.preset.is_heavy_transformer() {
        (224usize, 256usize)
    } else {
        (480usize, 512usize)
    };
    const PAD: usize = 16;
    let tile_w = (tile_core + 2 * PAD).min(w + 2 * PAD).next_multiple_of(16).min(max_tile);
    let tile_h = (tile_core + 2 * PAD).min(h + 2 * PAD).next_multiple_of(16).min(max_tile);
    let step_x = tile_w.saturating_sub(2 * PAD).max(64);
    let step_y = tile_h.saturating_sub(2 * PAD).max(64);

    let mut tiles = Vec::new();
    let mut y = 0;
    while y < h {
        let valid_h = step_y.min(h - y);
        let src_y0 = y.saturating_sub(PAD);
        let mut x = 0;
        while x < w {
            let valid_w = step_x.min(w - x);
            let src_x0 = x.saturating_sub(PAD);
            tiles.push(TileJob {
                src_x0,
                src_y0,
                valid_x0: x,
                valid_y0: y,
                valid_w,
                valid_h,
            });
            x += step_x;
        }
        y += step_y;
    }

    // Process up to 4 tiles per GPU batch when the model supports dynamic batching, else 1 tile.
    let tile_batch: usize = if loaded.supports_dynamic_batch { 4 } else { 1 };
    let tile_in_bytes = tile_w * tile_h * 3;
    let tile_out_w = tile_w * scale;
    let tile_out_h = tile_h * scale;
    let tile_out_bytes = tile_out_w * tile_out_h * 3;
    let in_tile_elems = 3 * tile_w * tile_h;
    let out_tile_elems = 3 * tile_out_w * tile_out_h;

    if scratch.tile_in_rgb.len() < tile_in_bytes * tile_batch {
        scratch.tile_in_rgb.resize(tile_in_bytes * tile_batch, 0);
    }
    if scratch.tile_out_rgb.len() < tile_out_bytes {
        scratch.tile_out_rgb.resize(tile_out_bytes, 0);
    }

    for chunk in tiles.chunks(tile_batch) {
        let b = chunk.len();
        let total_in_elems = b * in_tile_elems;
        let shape = [b, 3, tile_h, tile_w];

        for (i, tj) in chunk.iter().enumerate() {
            let dst_tile = &mut scratch.tile_in_rgb[i * tile_in_bytes..(i + 1) * tile_in_bytes];
            extract_tile_rgb24(
                input_rgb,
                w,
                h,
                TileExtract {
                    x0: tj.src_x0,
                    y0: tj.src_y0,
                    tile_w,
                    tile_h,
                },
                dst_tile,
            );
        }

        match loaded.dtype {
            ModelDtype::Float16 => {
                if scratch.in_f16.len() < total_in_elems {
                    scratch.in_f16.resize(total_in_elems, f16::ZERO);
                }
                for i in 0..b {
                    let src_tile = &scratch.tile_in_rgb[i * tile_in_bytes..(i + 1) * tile_in_bytes];
                    let dst_chw = &mut scratch.in_f16[i * in_tile_elems..(i + 1) * in_tile_elems];
                    rgb24_to_chw_f16(src_tile, dst_chw, tile_w, tile_h);
                }

                let tensor = TensorRef::from_array_view((shape, &scratch.in_f16[..total_in_elems]))
                    .context("Failed to create tiled FP16 input tensor")?;
                let ort_outputs = loaded
                    .session
                    .run(ort::inputs![loaded.input_name.as_str() => tensor])
                    .context("Tiled ONNX FP16 inference failed")?;

                let (_, out_slice) = ort_outputs[loaded.output_name.as_str()]
                    .try_extract_tensor::<f16>()
                    .context("Failed to extract tiled FP16 output tensor")?;

                let tile_out_buf = &mut scratch.tile_out_rgb[..tile_out_bytes];
                for (i, tj) in chunk.iter().enumerate() {
                    let frame_slice = &out_slice[i * out_tile_elems..(i + 1) * out_tile_elems];
                    chw_f16_to_rgb24(frame_slice, tile_out_buf, tile_out_w, tile_out_h);
                    blit_tile_crop_rgb24(
                        tile_out_buf,
                        tile_out_w,
                        output_rgb,
                        out_w,
                        out_h,
                        tj.blit_region(scale),
                    );
                }
            }
            ModelDtype::Float32 => {
                if scratch.in_f32.len() < total_in_elems {
                    scratch.in_f32.resize(total_in_elems, 0.0);
                }
                for i in 0..b {
                    let src_tile = &scratch.tile_in_rgb[i * tile_in_bytes..(i + 1) * tile_in_bytes];
                    let dst_chw = &mut scratch.in_f32[i * in_tile_elems..(i + 1) * in_tile_elems];
                    rgb24_to_chw_f32(src_tile, dst_chw, tile_w, tile_h);
                }

                let tensor = TensorRef::from_array_view((shape, &scratch.in_f32[..total_in_elems]))
                    .context("Failed to create tiled FP32 input tensor")?;
                let ort_outputs = loaded
                    .session
                    .run(ort::inputs![loaded.input_name.as_str() => tensor])
                    .context("Tiled ONNX FP32 inference failed")?;

                let (_, out_slice) = ort_outputs[loaded.output_name.as_str()]
                    .try_extract_tensor::<f32>()
                    .context("Failed to extract tiled FP32 output tensor")?;

                let tile_out_buf = &mut scratch.tile_out_rgb[..tile_out_bytes];
                for (i, tj) in chunk.iter().enumerate() {
                    let frame_slice = &out_slice[i * out_tile_elems..(i + 1) * out_tile_elems];
                    chw_f32_to_rgb24(frame_slice, tile_out_buf, tile_out_w, tile_out_h);
                    blit_tile_crop_rgb24(
                        tile_out_buf,
                        tile_out_w,
                        output_rgb,
                        out_w,
                        out_h,
                        tj.blit_region(scale),
                    );
                }
            }
        }
    }

    Ok(())
}
