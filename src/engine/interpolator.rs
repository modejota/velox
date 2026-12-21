use crate::config::ProgressEvent;
use crate::engine::tensor::u8_to_f32_lut;
use crate::models::ensure_rife_model;
use anyhow::{Context, Result, anyhow};
use crossbeam_channel::Sender;
use ort::ep::DirectML;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, MutexGuard};

const RIFE_PAD_ALIGN: usize = 64;
const SCENE_CUT_MAD_THRESHOLD: f32 = 0.18;

struct LoadedRife {
    session: Session,
    input_name: String,
    output_name: String,
}

#[derive(Default)]
struct RifeScratch {
    input_tensor: Vec<f32>,
}

/// GPU-accelerated Practical-RIFE v4.25 (`vs-mlrt` v2 ONNX) video frame interpolator.
pub struct RifeInterpolator {
    loaded: Mutex<Option<LoadedRife>>,
    scratch: Mutex<RifeScratch>,
}

impl Default for RifeInterpolator {
    fn default() -> Self {
        Self::new()
    }
}

impl RifeInterpolator {
    pub fn new() -> Self {
        Self {
            loaded: Mutex::new(None),
            scratch: Mutex::new(RifeScratch::default()),
        }
    }

    pub fn load(
        &self,
        progress_tx: Option<&Sender<ProgressEvent>>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        {
            let guard = lock_mutex(&self.loaded, "RIFE session")?;
            if guard.is_some() {
                return Ok(());
            }
        }

        let path = ensure_rife_model(progress_tx, cancel)?;

        if let Some(tx) = progress_tx {
            let _ = tx.send(ProgressEvent::Status(
                "Initializing RIFE v4.25 on GPU (DirectML)...".into(),
            ));
        }

        let env = ort::init()
            .with_name("velox")
            .build()
            .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;

        let session = Session::builder(&env)
            .map_err(|e| anyhow!("Failed to create RIFE session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set RIFE optimization level: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("Failed to disable RIFE memory pattern: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("Failed to set RIFE sequential execution: {e}"))?
            .with_execution_providers([DirectML::default().with_device_id(0).build()])
            .map_err(|e| anyhow!("Failed to register DirectML for RIFE: {e}"))?
            .commit_from_file(&path)
            .map_err(|e| anyhow!("Failed to load RIFE model from {}: {e}", path.display()))?;

        let input_name = session
            .inputs()
            .first()
            .context("RIFE ONNX model has no inputs")?
            .name()
            .to_string();
        let output_name = session
            .outputs()
            .first()
            .context("RIFE ONNX model has no outputs")?
            .name()
            .to_string();

        let mut guard = lock_mutex(&self.loaded, "RIFE session")?;
        *guard = Some(LoadedRife {
            session,
            input_name,
            output_name,
        });
        Ok(())
    }

    /// Interpolates an intermediate RGB24 frame between `frame0` and `frame1` at `timestep ∈ [0.0, 1.0]`.
    /// Automatically detects hard scene cuts and snaps to the nearest frame instead of morphing.
    pub fn interpolate_rgb24(
        &self,
        frame0: &[u8],
        frame1: &[u8],
        w: usize,
        h: usize,
        timestep: f32,
        dst_rgb: &mut Vec<u8>,
    ) -> Result<()> {
        let frame_bytes = w * h * 3;
        dst_rgb.resize(frame_bytes, 0);

        if timestep <= 1e-4 {
            dst_rgb.copy_from_slice(&frame0[..frame_bytes]);
            return Ok(());
        }
        if timestep >= 1.0 - 1e-4 {
            dst_rgb.copy_from_slice(&frame1[..frame_bytes]);
            return Ok(());
        }

        // Lightweight strided scene-cut detector (avoids ghosting across hard edits)
        if is_scene_cut(&frame0[..frame_bytes], &frame1[..frame_bytes]) {
            let src = if timestep < 0.5 { frame0 } else { frame1 };
            dst_rgb.copy_from_slice(&src[..frame_bytes]);
            return Ok(());
        }

        let mut guard = lock_mutex(&self.loaded, "RIFE session")?;
        let loaded = guard
            .as_mut()
            .context("RIFE interpolator not loaded before inference")?;
        let mut scratch = lock_mutex(&self.scratch, "RIFE scratch")?;

        let pad_w = w.next_multiple_of(RIFE_PAD_ALIGN);
        let pad_h = h.next_multiple_of(RIFE_PAD_ALIGN);
        let plane = pad_w * pad_h;
        let total_elems = 7 * plane;

        if scratch.input_tensor.len() < total_elems {
            scratch.input_tensor.resize(total_elems, 0.0);
        }

        pack_rife_input(
            &frame0[..frame_bytes],
            &frame1[..frame_bytes],
            w,
            h,
            pad_w,
            pad_h,
            timestep,
            &mut scratch.input_tensor[..total_elems],
        );

        let shape = [1, 7, pad_h, pad_w];
        let tensor = TensorRef::from_array_view((shape, &scratch.input_tensor[..total_elems]))
            .map_err(|e| anyhow!("Failed to create RIFE input tensor view: {e}"))?;

        let ort_outputs = loaded
            .session
            .run(ort::inputs![loaded.input_name.as_str() => tensor])
            .map_err(|e| anyhow!("RIFE ONNX inference failed: {e}"))?;

        let (_, out_slice) = ort_outputs[loaded.output_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract RIFE output tensor: {e}"))?;

        unpack_rife_output(out_slice, pad_w, pad_h, w, h, dst_rgb);
        Ok(())
    }
}

fn lock_mutex<'a, T>(mutex: &'a Mutex<T>, name: &str) -> Result<MutexGuard<'a, T>> {
    mutex
        .lock()
        .map_err(|_| anyhow!("{name} mutex poisoned after a worker panic"))
}

/// Fast strided Mean Absolute Difference in `[0.0, 1.0]` to detect hard scene cuts.
fn is_scene_cut(a: &[u8], b: &[u8]) -> bool {
    let len = a.len().min(b.len());
    if len == 0 {
        return false;
    }
    // Sample every 16th pixel (48 bytes) for near-instant check
    const STEP: usize = 48;
    let mut sum: u64 = 0;
    let mut count: u64 = 0;
    let mut i = 0;
    while i + 2 < len {
        sum += u64::from(a[i].abs_diff(b[i]));
        sum += u64::from(a[i + 1].abs_diff(b[i + 1]));
        sum += u64::from(a[i + 2].abs_diff(b[i + 2]));
        count += 3;
        i += STEP;
    }
    if count == 0 {
        return false;
    }
    let mad = (sum as f32) / (count as f32 * 255.0);
    mad > SCENE_CUT_MAD_THRESHOLD
}

/// Packs `(I0, I1, t)` into `[7, pad_h, pad_w]` NCHW `f32` with replicate/edge padding.
#[allow(clippy::too_many_arguments)]
fn pack_rife_input(
    f0: &[u8],
    f1: &[u8],
    w: usize,
    h: usize,
    pad_w: usize,
    pad_h: usize,
    timestep: f32,
    dst: &mut [f32],
) {
    let plane = pad_w * pad_h;
    let lut = u8_to_f32_lut();

    let (c0, rest) = dst.split_at_mut(plane * 3);
    let (c1, t_plane) = rest.split_at_mut(plane * 3);

    pack_single_padded_chw(f0, w, h, pad_w, pad_h, lut, c0);
    pack_single_padded_chw(f1, w, h, pad_w, pad_h, lut, c1);
    t_plane.fill(timestep);
}

fn pack_single_padded_chw(
    src_rgb: &[u8],
    w: usize,
    h: usize,
    pad_w: usize,
    pad_h: usize,
    lut: &[f32; 256],
    dst_chw: &mut [f32],
) {
    let plane = pad_w * pad_h;
    let (r_plane, gb) = dst_chw.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    r_plane
        .par_chunks_exact_mut(pad_w)
        .zip(g_plane.par_chunks_exact_mut(pad_w))
        .zip(b_plane.par_chunks_exact_mut(pad_w))
        .enumerate()
        .for_each(|(y, ((r_row, g_row), b_row))| {
            let sy = y.min(h - 1);
            let src_row = &src_rgb[sy * w * 3..(sy + 1) * w * 3];
            let (pixels, _) = src_row.as_chunks::<3>();
            for (x, (&[r, g, b], ((ro, go), bo))) in pixels
                .iter()
                .zip(
                    r_row[..w]
                        .iter_mut()
                        .zip(&mut g_row[..w])
                        .zip(&mut b_row[..w]),
                )
                .enumerate()
            {
                let _ = x;
                *ro = lut[usize::from(r)];
                *go = lut[usize::from(g)];
                *bo = lut[usize::from(b)];
            }
            if w < pad_w {
                let last_r = r_row[w - 1];
                let last_g = g_row[w - 1];
                let last_b = b_row[w - 1];
                r_row[w..].fill(last_r);
                g_row[w..].fill(last_g);
                b_row[w..].fill(last_b);
            }
        });
}

/// Unpacks `[3, pad_h, pad_w]` `f32` back into unpadded `w × h` RGB24.
fn unpack_rife_output(
    src_chw: &[f32],
    pad_w: usize,
    pad_h: usize,
    w: usize,
    h: usize,
    dst_rgb: &mut [u8],
) {
    let plane = pad_w * pad_h;
    let r_plane = &src_chw[0..plane];
    let g_plane = &src_chw[plane..plane * 2];
    let b_plane = &src_chw[plane * 2..plane * 3];

    dst_rgb[..w * h * 3]
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let row_start = y * pad_w;
            let r_row = &r_plane[row_start..row_start + w];
            let g_row = &g_plane[row_start..row_start + w];
            let b_row = &b_plane[row_start..row_start + w];
            let (dst_pixels, _) = dst_row.as_chunks_mut::<3>();

            for (px, ((&r, &g), &b)) in dst_pixels
                .iter_mut()
                .zip(r_row.iter().zip(g_row).zip(b_row))
            {
                px[0] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                px[1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                px[2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_cut_detector_distinguishes_similar_vs_cut() {
        let black = vec![10u8; 64 * 64 * 3];
        let dark = vec![15u8; 64 * 64 * 3];
        let white = vec![240u8; 64 * 64 * 3];
        assert!(!is_scene_cut(&black, &dark));
        assert!(is_scene_cut(&black, &white));
    }

    #[test]
    fn rife_pack_and_unpack_with_64px_padding_roundtrips() {
        let (w, h) = (10usize, 6usize);
        let pad_w = w.next_multiple_of(RIFE_PAD_ALIGN);
        let pad_h = h.next_multiple_of(RIFE_PAD_ALIGN);
        let frame0: Vec<u8> = (0..(w * h * 3)).map(|i| (i % 251) as u8).collect();
        let frame1 = vec![128u8; w * h * 3];
        let mut packed = vec![0.0f32; 7 * pad_w * pad_h];

        pack_rife_input(&frame0, &frame1, w, h, pad_w, pad_h, 0.4, &mut packed);

        let mut unpacked = vec![0u8; w * h * 3];
        unpack_rife_output(&packed[..3 * pad_w * pad_h], pad_w, pad_h, w, h, &mut unpacked);
        assert_eq!(unpacked, frame0);
    }
}
