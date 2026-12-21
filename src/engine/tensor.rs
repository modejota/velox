use half::f16;
use rayon::prelude::*;
use std::sync::OnceLock;

static U8_TO_F16_LUT: OnceLock<[f16; 256]> = OnceLock::new();
static U8_TO_F32_LUT: OnceLock<[f32; 256]> = OnceLock::new();

#[inline]
pub fn u8_to_f16_lut() -> &'static [f16; 256] {
    U8_TO_F16_LUT.get_or_init(|| {
        std::array::from_fn(|i| f16::from_f32(i as f32 * (1.0 / 255.0)))
    })
}

#[inline]
pub fn u8_to_f32_lut() -> &'static [f32; 256] {
    U8_TO_F32_LUT.get_or_init(|| std::array::from_fn(|i| i as f32 * (1.0 / 255.0)))
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Monomorphized safe HWC RGB24 -> planar CHW conversion backed by an L1-resident 256-entry LUT.
/// Using `par_chunks_exact` + `as_chunks::<3>` lets LLVM elide all per-pixel bounds checks safely.
fn rgb24_to_chw_with_lut<T: Copy + Send + Sync>(
    src_rgb: &[u8],
    dst_chw: &mut [T],
    w: usize,
    h: usize,
    lut: &[T; 256],
) {
    let plane = w * h;
    let total = plane * 3;
    assert!(src_rgb.len() >= total, "src_rgb buffer too small");
    assert!(dst_chw.len() >= total, "dst_chw buffer too small");
    if plane == 0 {
        return;
    }

    let (r_plane, gb) = dst_chw[..total].split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    r_plane
        .par_chunks_exact_mut(w)
        .zip(g_plane.par_chunks_exact_mut(w))
        .zip(b_plane.par_chunks_exact_mut(w))
        .zip(src_rgb[..total].par_chunks_exact(w * 3))
        .for_each(|(((r_row, g_row), b_row), src_row)| {
            let (rgb_pixels, _) = src_row.as_chunks::<3>();
            for (((r_dst, g_dst), b_dst), &[r, g, b]) in r_row
                .iter_mut()
                .zip(g_row.iter_mut())
                .zip(b_row.iter_mut())
                .zip(rgb_pixels.iter())
            {
                *r_dst = lut[usize::from(r)];
                *g_dst = lut[usize::from(g)];
                *b_dst = lut[usize::from(b)];
            }
        });
}

/// Monomorphized safe planar CHW -> packed HWC RGB24 conversion with Rayon row parallelism.
fn chw_to_rgb24_with<T: Copy + Sync>(
    src_chw: &[T],
    dst_rgb: &mut [u8],
    w: usize,
    h: usize,
    to_f32: impl Fn(T) -> f32 + Sync,
) {
    let plane = w * h;
    let total = plane * 3;
    assert!(src_chw.len() >= total, "src_chw buffer too small");
    assert!(dst_rgb.len() >= total, "dst_rgb buffer too small");
    if plane == 0 {
        return;
    }

    let (r_plane, gb) = src_chw[..total].split_at(plane);
    let (g_plane, b_plane) = gb.split_at(plane);

    dst_rgb[..total]
        .par_chunks_exact_mut(w * 3)
        .zip(r_plane.par_chunks_exact(w))
        .zip(g_plane.par_chunks_exact(w))
        .zip(b_plane.par_chunks_exact(w))
        .for_each(|(((dst_row, r_row), g_row), b_row)| {
            let (dst_pixels, _) = dst_row.as_chunks_mut::<3>();
            for (((dst_px, &r), &g), &b) in dst_pixels
                .iter_mut()
                .zip(r_row.iter())
                .zip(g_row.iter())
                .zip(b_row.iter())
            {
                *dst_px = [
                    f32_to_u8(to_f32(r)),
                    f32_to_u8(to_f32(g)),
                    f32_to_u8(to_f32(b)),
                ];
            }
        });
}

/// Converts packed HWC RGB24 (`w * h * 3`) into planar CHW FP16 (`3 * w * h`)
/// using an L1-resident LUT and Rayon parallel row chunks.
pub fn rgb24_to_chw_f16(src_rgb: &[u8], dst_chw: &mut [f16], w: usize, h: usize) {
    rgb24_to_chw_with_lut(src_rgb, dst_chw, w, h, u8_to_f16_lut());
}

/// Converts packed HWC RGB24 (`w * h * 3`) into planar CHW FP32 (`3 * w * h`).
pub fn rgb24_to_chw_f32(src_rgb: &[u8], dst_chw: &mut [f32], w: usize, h: usize) {
    rgb24_to_chw_with_lut(src_rgb, dst_chw, w, h, u8_to_f32_lut());
}

/// Converts planar CHW FP16 (`3 * w * h`) back to packed HWC RGB24 (`w * h * 3`).
pub fn chw_f16_to_rgb24(src_chw: &[f16], dst_rgb: &mut [u8], w: usize, h: usize) {
    chw_to_rgb24_with(src_chw, dst_rgb, w, h, f16::to_f32);
}

/// Converts planar CHW FP32 (`3 * w * h`) back to packed HWC RGB24 (`w * h * 3`).
pub fn chw_f32_to_rgb24(src_chw: &[f32], dst_rgb: &mut [u8], w: usize, h: usize) {
    chw_to_rgb24_with(src_chw, dst_rgb, w, h, |v| v);
}

/// Source rectangle for extracting a fixed-size tile from an RGB24 frame.
#[derive(Debug, Clone, Copy)]
pub struct TileExtract {
    pub x0: usize,
    pub y0: usize,
    pub tile_w: usize,
    pub tile_h: usize,
}

/// Extracts a fixed-size tile from `src_rgb (src_w, src_h)` with clamp-to-edge padding
/// when the tile extends beyond image boundaries.
pub fn extract_tile_rgb24(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    rect: TileExtract,
    dst_tile: &mut [u8],
) {
    if src_w == 0 || src_h == 0 || rect.tile_w == 0 || rect.tile_h == 0 {
        return;
    }

    let valid_w = src_w.saturating_sub(rect.x0).min(rect.tile_w);
    let valid_bytes = valid_w * 3;
    let dst_row_stride = rect.tile_w * 3;
    let src_row_stride = src_w * 3;

    for ty in 0..rect.tile_h {
        let sy = (rect.y0 + ty).min(src_h - 1);
        let src_row = &src_rgb[sy * src_row_stride..(sy + 1) * src_row_stride];
        let dst_row = &mut dst_tile[ty * dst_row_stride..(ty + 1) * dst_row_stride];

        if valid_bytes > 0 {
            let src_start = rect.x0 * 3;
            dst_row[..valid_bytes].copy_from_slice(&src_row[src_start..src_start + valid_bytes]);
        }

        if valid_w < rect.tile_w {
            let last_px = &src_row[(src_w - 1) * 3..];
            for dst_px in dst_row[valid_bytes..].chunks_exact_mut(3) {
                dst_px.copy_from_slice(last_px);
            }
        }
    }
}

/// Region parameters for blitting an upscaled tile interior crop onto the output canvas.
#[derive(Debug, Clone, Copy)]
pub struct TileBlit {
    pub src_x: usize,
    pub src_y: usize,
    pub dst_x: usize,
    pub dst_y: usize,
    pub width: usize,
    pub height: usize,
}

/// Copies the non-overlapping interior crop of an upscaled tile into the final canvas.
/// Using `pad` pixels of context around each tile eliminates convolution border artifacts
/// with zero double-blending blur and maximum memcpy speed.
pub fn blit_tile_crop_rgb24(
    tile_rgb: &[u8],
    tile_out_w: usize,
    dst_rgb: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    region: TileBlit,
) {
    let clamped_w = region.width.min(dst_w.saturating_sub(region.dst_x));
    let clamped_h = region.height.min(dst_h.saturating_sub(region.dst_y));
    let row_bytes = clamped_w * 3;
    if row_bytes == 0 || clamped_h == 0 {
        return;
    }

    for row in 0..clamped_h {
        let s = ((region.src_y + row) * tile_out_w + region.src_x) * 3;
        let d = ((region.dst_y + row) * dst_w + region.dst_x) * 3;
        dst_rgb[d..d + row_bytes].copy_from_slice(&tile_rgb[s..s + row_bytes]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb24_chw_f16_roundtrip_all_byte_values() {
        let w = 16;
        let h = 16;
        let mut src = Vec::with_capacity(w * h * 3);
        for i in 0..(w * h) {
            let v = i as u8;
            src.extend_from_slice(&[v, 255 - v, v.wrapping_mul(3)]);
        }

        let mut chw = vec![f16::ZERO; w * h * 3];
        let mut dst = vec![0u8; w * h * 3];

        rgb24_to_chw_f16(&src, &mut chw, w, h);
        chw_f16_to_rgb24(&chw, &mut dst, w, h);

        // FP16 has 10 mantissa bits (>8 bits), so every u8 in 0..=255 round-trips losslessly.
        assert_eq!(dst, src);
    }

    #[test]
    fn rgb24_chw_f32_roundtrip_and_clamping() {
        let w = 8;
        let h = 4;
        let src: Vec<u8> = (0..(w * h * 3)).map(|i| (i * 7 % 256) as u8).collect();
        let mut chw = vec![0.0f32; w * h * 3];
        let mut dst = vec![0u8; w * h * 3];

        rgb24_to_chw_f32(&src, &mut chw, w, h);
        chw_f32_to_rgb24(&chw, &mut dst, w, h);
        assert_eq!(dst, src);

        // Verify out-of-range values clamp cleanly to [0, 255]
        let extreme = [-0.5f32, 1.5, 0.5];
        let mut out = [0u8; 3];
        chw_f32_to_rgb24(&extreme, &mut out, 1, 1);
        assert_eq!(out, [0, 255, 128]);
    }

    #[test]
    fn zero_dimension_tensor_conversion_is_noop() {
        rgb24_to_chw_f16(&[], &mut [], 0, 0);
        chw_f16_to_rgb24(&[], &mut [], 0, 0);
    }

    #[test]
    fn extract_and_blit_tile_with_edge_clamping() {
        // 2x2 image with distinct pixels
        let src = [
            10, 20, 30, 40, 50, 60, // row 0
            70, 80, 90, 100, 110, 120, // row 1
        ];
        // Extract 3x3 starting at (1, 0) -> x clamps to col 1, y clamps to row 1
        let mut tile = vec![0u8; 3 * 3 * 3];
        extract_tile_rgb24(
            &src,
            2,
            2,
            TileExtract {
                x0: 1,
                y0: 0,
                tile_w: 3,
                tile_h: 3,
            },
            &mut tile,
        );
        // Row 0 of tile should be 3 copies of pixel (1, 0) = [40, 50, 60]
        assert_eq!(&tile[0..9], &[40, 50, 60, 40, 50, 60, 40, 50, 60]);
        // Row 2 of tile should be 3 copies of pixel (1, 1) = [100, 110, 120]
        assert_eq!(&tile[18..27], &[100, 110, 120, 100, 110, 120, 100, 110, 120]);

        // Blit 1x2 interior crop from tile into a 2x2 destination at (1, 0)
        let mut dst = vec![0u8; 2 * 2 * 3];
        blit_tile_crop_rgb24(
            &tile,
            3,
            &mut dst,
            2,
            2,
            TileBlit {
                src_x: 0,
                src_y: 0,
                dst_x: 1,
                dst_y: 0,
                width: 1,
                height: 2,
            },
        );
        assert_eq!(&dst[3..6], &[40, 50, 60]);
        assert_eq!(&dst[9..12], &[100, 110, 120]);
    }
}
