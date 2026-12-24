use crate::config::ProgressEvent;
use crate::engine::lock_mutex;
use crate::engine::tensor::u8_to_f32_lut;
use crate::models::ensure_rife_model;
use anyhow::{Context, Result, anyhow, ensure};
use crossbeam_channel::Sender;
use ort::session::Session;
use ort::value::TensorRef;
use rayon::prelude::*;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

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
        nvidia_compute_cap: Option<(u32, u32)>,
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
            let _ = tx.send(ProgressEvent::Status(format!(
                "Initializing RIFE v4.25 ({})...",
                crate::engine::execution_provider_label(nvidia_compute_cap)
            )));
        }

        let env = crate::engine::shared_ort_env()?;
        let (session, _provider) =
            crate::engine::create_ort_session(&env, &path, nvidia_compute_cap, None)?;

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
        let frame_bytes = w
            .checked_mul(h)
            .and_then(|p| p.checked_mul(3))
            .context("RIFE frame dimensions overflow")?;
        dst_rgb.resize(frame_bytes, 0);
        if w == 0 || h == 0 {
            return Ok(());
        }
        ensure!(
            frame0.len() >= frame_bytes && frame1.len() >= frame_bytes,
            "RIFE input frame buffer too small (expected {frame_bytes} bytes)"
        );

        if timestep <= 1e-4 {
            dst_rgb.copy_from_slice(&frame0[..frame_bytes]);
            return Ok(());
        }
        if timestep >= 1.0 - 1e-4 {
            dst_rgb.copy_from_slice(&frame1[..frame_bytes]);
            return Ok(());
        }

        if is_scene_cut(&frame0[..frame_bytes], &frame1[..frame_bytes]) {
            let src = if timestep < 0.5 { frame0 } else { frame1 };
            dst_rgb.copy_from_slice(&src[..frame_bytes]);
            return Ok(());
        }

        let mut guard = lock_mutex(&self.loaded, "RIFE session")?;
        let mut scratch = lock_mutex(&self.scratch, "RIFE scratch")?;

        let run_result: Result<()> = (|| {
            let loaded = guard
                .as_mut()
                .context("RIFE interpolator not loaded before inference")?;

            let dims = PaddedDims::for_frame(w, h);
            let total_elems = 7 * dims.plane();

            if scratch.input_tensor.len() < total_elems {
                scratch.input_tensor.resize(total_elems, 0.0);
            }

            pack_rife_input(
                &frame0[..frame_bytes],
                &frame1[..frame_bytes],
                dims,
                timestep,
                &mut scratch.input_tensor[..total_elems],
            );

            let shape = [1, 7, dims.pad_h, dims.pad_w];
            let tensor = TensorRef::from_array_view((shape, &scratch.input_tensor[..total_elems]))
                .map_err(|e| anyhow!("Failed to create RIFE input tensor view: {e}"))?;

            let ort_outputs = loaded
                .session
                .run(ort::inputs![loaded.input_name.as_str() => tensor])
                .map_err(|e| anyhow!("RIFE ONNX inference failed: {e}"))?;

            let (_, out_slice) = ort_outputs[loaded.output_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Failed to extract RIFE output tensor: {e}"))?;

            ensure!(
                out_slice.len() >= 3 * dims.plane(),
                "RIFE output tensor too small (got {}, expected {})",
                out_slice.len(),
                3 * dims.plane()
            );

            unpack_rife_output(out_slice, dims, dst_rgb);
            Ok(())
        })();

        if let Err(err) = run_result {
            crate::debug_log!("ERROR", "RIFE inference failed (evicting session): {err:#}");
            *guard = None;
            return Err(err);
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct PaddedDims {
    w: usize,
    h: usize,
    pad_w: usize,
    pad_h: usize,
}

impl PaddedDims {
    fn for_frame(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            pad_w: w.next_multiple_of(RIFE_PAD_ALIGN),
            pad_h: h.next_multiple_of(RIFE_PAD_ALIGN),
        }
    }

    fn plane(self) -> usize {
        self.pad_w * self.pad_h
    }
}

/// Fast strided Mean Absolute Difference in `[0.0, 1.0]` to detect hard scene cuts.
fn is_scene_cut(a: &[u8], b: &[u8]) -> bool {
    let len = a.len().min(b.len());
    if len == 0 {
        return false;
    }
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
fn pack_rife_input(f0: &[u8], f1: &[u8], dims: PaddedDims, timestep: f32, dst: &mut [f32]) {
    let plane = dims.plane();
    let lut = u8_to_f32_lut();

    let (c0, rest) = dst.split_at_mut(plane * 3);
    let (c1, t_plane) = rest.split_at_mut(plane * 3);

    pack_single_padded_chw(f0, dims, lut, c0);
    pack_single_padded_chw(f1, dims, lut, c1);
    t_plane.fill(timestep);
}

fn pack_single_padded_chw(
    src_rgb: &[u8],
    dims: PaddedDims,
    lut: &[f32; 256],
    dst_chw: &mut [f32],
) {
    let plane = dims.plane();
    let (r_plane, gb) = dst_chw.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    r_plane
        .par_chunks_exact_mut(dims.pad_w)
        .zip(g_plane.par_chunks_exact_mut(dims.pad_w))
        .zip(b_plane.par_chunks_exact_mut(dims.pad_w))
        .enumerate()
        .for_each(|(y, ((r_row, g_row), b_row))| {
            let sy = y.min(dims.h - 1);
            let src_row = &src_rgb[sy * dims.w * 3..(sy + 1) * dims.w * 3];
            let (pixels, _) = src_row.as_chunks::<3>();
            for (&[r, g, b], ((ro, go), bo)) in pixels.iter().zip(
                r_row[..dims.w]
                    .iter_mut()
                    .zip(&mut g_row[..dims.w])
                    .zip(&mut b_row[..dims.w]),
            ) {
                *ro = lut[usize::from(r)];
                *go = lut[usize::from(g)];
                *bo = lut[usize::from(b)];
            }
            if dims.w < dims.pad_w {
                let last_r = r_row[dims.w - 1];
                let last_g = g_row[dims.w - 1];
                let last_b = b_row[dims.w - 1];
                r_row[dims.w..].fill(last_r);
                g_row[dims.w..].fill(last_g);
                b_row[dims.w..].fill(last_b);
            }
        });
}

/// Unpacks `[3, pad_h, pad_w]` `f32` back into unpadded `w × h` RGB24.
fn unpack_rife_output(src_chw: &[f32], dims: PaddedDims, dst_rgb: &mut [u8]) {
    let plane = dims.plane();
    let r_plane = &src_chw[0..plane];
    let g_plane = &src_chw[plane..plane * 2];
    let b_plane = &src_chw[plane * 2..plane * 3];

    dst_rgb[..dims.w * dims.h * 3]
        .par_chunks_exact_mut(dims.w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let row_start = y * dims.pad_w;
            let r_row = &r_plane[row_start..row_start + dims.w];
            let g_row = &g_plane[row_start..row_start + dims.w];
            let b_row = &b_plane[row_start..row_start + dims.w];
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
        let dims = PaddedDims::for_frame(10, 6);
        let frame0: Vec<u8> = (0..(dims.w * dims.h * 3)).map(|i| (i % 251) as u8).collect();
        let frame1 = vec![128u8; dims.w * dims.h * 3];
        let mut packed = vec![0.0f32; 7 * dims.plane()];

        pack_rife_input(&frame0, &frame1, dims, 0.4, &mut packed);

        let mut unpacked = vec![0u8; dims.w * dims.h * 3];
        unpack_rife_output(&packed[..3 * dims.plane()], dims, &mut unpacked);
        assert_eq!(unpacked, frame0);
    }
}
