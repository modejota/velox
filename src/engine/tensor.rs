use half::f16;
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static U8_TO_F16_LUT: OnceLock<[f16; 256]> = OnceLock::new();
static U8_TO_F32_LUT: OnceLock<[f32; 256]> = OnceLock::new();
static F16_TO_U8_LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();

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
pub fn f16_to_u8_lut() -> &'static [u8; 65536] {
    F16_TO_U8_LUT.get_or_init(|| {
        let mut lut = vec![0u8; 65536].into_boxed_slice();
        for (bits, slot) in lut.iter_mut().enumerate() {
            let v = f16::from_bits(bits as u16).to_f32();
            *slot = if v.is_finite() {
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            } else {
                0
            };
        }
        lut.try_into().expect("65536-byte f16->u8 LUT")
    })
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[derive(Debug, Clone, Copy)]
pub struct TileExtract {
    pub x0: usize,
    pub y0: usize,
    pub tile_w: usize,
    pub tile_h: usize,
    /// Valid interior crop inside the tile (used for exact color-drift mean calculation).
    pub valid_x: usize,
    pub valid_y: usize,
    pub valid_w: usize,
    pub valid_h: usize,
}

/// Reflects an out-of-bounds coordinate `idx >= len` back into `0..len` (mirror padding),
/// avoiding clamp-to-edge border smears on textured image edges.
#[inline]
fn reflect_index(idx: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if idx < len {
        return idx;
    }
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len { m } else { period - m }
}

/// Fused tile extraction (with mirror/reflect padding) + RGB24 -> planar CHW conversion +
/// valid-crop RGB channel sum, in a single parallel pass with zero intermediate buffer.
fn extract_tile_to_chw_with_lut<T: Copy + Send + Sync>(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    rect: TileExtract,
    dst_chw: &mut [T],
    lut: &[T; 256],
) -> [u64; 3] {
    let plane = rect.tile_w * rect.tile_h;
    let total = plane * 3;
    assert!(dst_chw.len() >= total, "dst_chw buffer too small");
    if src_w == 0 || src_h == 0 || plane == 0 {
        return [0; 3];
    }

    let valid_src_w = src_w.saturating_sub(rect.x0).min(rect.tile_w);
    let src_row_stride = src_w * 3;
    let valid_y_end = (rect.valid_y + rect.valid_h).min(rect.tile_h);
    let valid_x_end = (rect.valid_x + rect.valid_w).min(rect.tile_w);

    let (r_plane, gb) = dst_chw[..total].split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    r_plane
        .par_chunks_exact_mut(rect.tile_w)
        .zip(g_plane.par_chunks_exact_mut(rect.tile_w))
        .zip(b_plane.par_chunks_exact_mut(rect.tile_w))
        .enumerate()
        .map(|(ty, ((r_row, g_row), b_row))| {
            let sy = reflect_index(rect.y0 + ty, src_h);
            let src_row = &src_rgb[sy * src_row_stride..(sy + 1) * src_row_stride];
            let (src_pixels, _) = src_row.as_chunks::<3>();
            let in_valid_y = ty >= rect.valid_y && ty < valid_y_end;
            let mut row_sum = [0u64; 3];

            if valid_src_w > 0 {
                let valid_slice = &src_pixels[rect.x0..rect.x0 + valid_src_w];
                for (((r_dst, g_dst), b_dst), &[r, g, b]) in r_row[..valid_src_w]
                    .iter_mut()
                    .zip(&mut g_row[..valid_src_w])
                    .zip(&mut b_row[..valid_src_w])
                    .zip(valid_slice.iter())
                {
                    *r_dst = lut[usize::from(r)];
                    *g_dst = lut[usize::from(g)];
                    *b_dst = lut[usize::from(b)];
                }
                if in_valid_y {
                    let vx0 = rect.valid_x.min(valid_src_w);
                    let vx1 = valid_x_end.min(valid_src_w);
                    for &[r, g, b] in &valid_slice[vx0..vx1] {
                        row_sum[0] += u64::from(r);
                        row_sum[1] += u64::from(g);
                        row_sum[2] += u64::from(b);
                    }
                }
            }

            if valid_src_w < rect.tile_w {
                for tx in valid_src_w..rect.tile_w {
                    let sx = reflect_index(rect.x0 + tx, src_w);
                    let [r, g, b] = src_pixels[sx];
                    r_row[tx] = lut[usize::from(r)];
                    g_row[tx] = lut[usize::from(g)];
                    b_row[tx] = lut[usize::from(b)];
                    if in_valid_y && tx >= rect.valid_x && tx < valid_x_end {
                        row_sum[0] += u64::from(r);
                        row_sum[1] += u64::from(g);
                        row_sum[2] += u64::from(b);
                    }
                }
            }

            row_sum
        })
        .reduce(
            || [0u64; 3],
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        )
}

pub fn extract_tile_to_chw_f16(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    rect: TileExtract,
    dst_chw: &mut [f16],
) -> [u64; 3] {
    extract_tile_to_chw_with_lut(src_rgb, src_w, src_h, rect, dst_chw, u8_to_f16_lut())
}

pub fn extract_tile_to_chw_f32(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    rect: TileExtract,
    dst_chw: &mut [f32],
) -> [u64; 3] {
    extract_tile_to_chw_with_lut(src_rgb, src_w, src_h, rect, dst_chw, u8_to_f32_lut())
}

#[derive(Debug, Clone, Copy)]
pub struct TileBlit {
    pub src_x: usize,
    pub src_y: usize,
    pub dst_x: usize,
    pub dst_y: usize,
    pub width: usize,
    pub height: usize,
}

/// Fused FP16 planar CHW -> cropped RGB24 unpack + finite check + RGB channel sum.
/// Uses a 64 KiB `f16 -> u8` LUT and integer exponent bitmask for NaN/Inf detection,
/// avoiding intermediate tile buffers and software float conversion.
pub fn unpack_tile_crop_f16(
    src_chw: &[f16],
    tile_out_w: usize,
    tile_out_h: usize,
    dst_rgb: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    region: TileBlit,
) -> Result<[u64; 3], ()> {
    let plane = tile_out_w * tile_out_h;
    let clamped_w = region
        .width
        .min(dst_w.saturating_sub(region.dst_x))
        .min(tile_out_w.saturating_sub(region.src_x));
    let clamped_h = region
        .height
        .min(dst_h.saturating_sub(region.dst_y))
        .min(tile_out_h.saturating_sub(region.src_y));
    if clamped_w == 0 || clamped_h == 0 {
        return Ok([0; 3]);
    }
    assert!(src_chw.len() >= plane * 3, "src_chw buffer too small");
    assert!(dst_rgb.len() >= dst_w * dst_h * 3, "dst_rgb buffer too small");

    let lut = f16_to_u8_lut();
    let r_plane = &src_chw[0..plane];
    let g_plane = &src_chw[plane..plane * 2];
    let b_plane = &src_chw[plane * 2..plane * 3];

    let had_non_finite = AtomicBool::new(false);
    let dst_stride = dst_w * 3;
    let dst_start = region.dst_y * dst_stride;
    let dst_end = (region.dst_y + clamped_h) * dst_stride;

    let sums = dst_rgb[dst_start..dst_end]
        .par_chunks_exact_mut(dst_stride)
        .enumerate()
        .map(|(row, dst_row)| {
            let src_row_off = (region.src_y + row) * tile_out_w + region.src_x;
            let r_row = &r_plane[src_row_off..src_row_off + clamped_w];
            let g_row = &g_plane[src_row_off..src_row_off + clamped_w];
            let b_row = &b_plane[src_row_off..src_row_off + clamped_w];
            let dst_slice = &mut dst_row[region.dst_x * 3..(region.dst_x + clamped_w) * 3];
            let (dst_pixels, _) = dst_slice.as_chunks_mut::<3>();

            let mut non_finite = 0u16;
            let mut row_sum = [0u64; 3];
            for (((dst_px, &r), &g), &b) in dst_pixels
                .iter_mut()
                .zip(r_row.iter())
                .zip(g_row.iter())
                .zip(b_row.iter())
            {
                let rb = r.to_bits();
                let gb = g.to_bits();
                let bb = b.to_bits();
                non_finite |= u16::from((rb & 0x7C00) == 0x7C00)
                    | u16::from((gb & 0x7C00) == 0x7C00)
                    | u16::from((bb & 0x7C00) == 0x7C00);
                let ru = lut[usize::from(rb)];
                let gu = lut[usize::from(gb)];
                let bu = lut[usize::from(bb)];
                *dst_px = [ru, gu, bu];
                row_sum[0] += u64::from(ru);
                row_sum[1] += u64::from(gu);
                row_sum[2] += u64::from(bu);
            }
            if non_finite != 0 {
                had_non_finite.store(true, Ordering::Relaxed);
            }
            row_sum
        })
        .reduce(
            || [0u64; 3],
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );

    if had_non_finite.load(Ordering::Relaxed) {
        Err(())
    } else {
        Ok(sums)
    }
}

/// Fused FP32 planar CHW -> cropped RGB24 unpack + finite check + RGB channel sum.
pub fn unpack_tile_crop_f32(
    src_chw: &[f32],
    tile_out_w: usize,
    tile_out_h: usize,
    dst_rgb: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    region: TileBlit,
) -> Result<[u64; 3], ()> {
    let plane = tile_out_w * tile_out_h;
    let clamped_w = region
        .width
        .min(dst_w.saturating_sub(region.dst_x))
        .min(tile_out_w.saturating_sub(region.src_x));
    let clamped_h = region
        .height
        .min(dst_h.saturating_sub(region.dst_y))
        .min(tile_out_h.saturating_sub(region.src_y));
    if clamped_w == 0 || clamped_h == 0 {
        return Ok([0; 3]);
    }
    assert!(src_chw.len() >= plane * 3, "src_chw buffer too small");
    assert!(dst_rgb.len() >= dst_w * dst_h * 3, "dst_rgb buffer too small");

    let r_plane = &src_chw[0..plane];
    let g_plane = &src_chw[plane..plane * 2];
    let b_plane = &src_chw[plane * 2..plane * 3];

    let had_non_finite = AtomicBool::new(false);
    let dst_stride = dst_w * 3;
    let dst_start = region.dst_y * dst_stride;
    let dst_end = (region.dst_y + clamped_h) * dst_stride;

    let sums = dst_rgb[dst_start..dst_end]
        .par_chunks_exact_mut(dst_stride)
        .enumerate()
        .map(|(row, dst_row)| {
            let src_row_off = (region.src_y + row) * tile_out_w + region.src_x;
            let r_row = &r_plane[src_row_off..src_row_off + clamped_w];
            let g_row = &g_plane[src_row_off..src_row_off + clamped_w];
            let b_row = &b_plane[src_row_off..src_row_off + clamped_w];
            let dst_slice = &mut dst_row[region.dst_x * 3..(region.dst_x + clamped_w) * 3];
            let (dst_pixels, _) = dst_slice.as_chunks_mut::<3>();

            let mut non_finite = false;
            let mut row_sum = [0u64; 3];
            for (((dst_px, &r), &g), &b) in dst_pixels
                .iter_mut()
                .zip(r_row.iter())
                .zip(g_row.iter())
                .zip(b_row.iter())
            {
                non_finite |= !(r.is_finite() & g.is_finite() & b.is_finite());
                let ru = f32_to_u8(r);
                let gu = f32_to_u8(g);
                let bu = f32_to_u8(b);
                *dst_px = [ru, gu, bu];
                row_sum[0] += u64::from(ru);
                row_sum[1] += u64::from(gu);
                row_sum[2] += u64::from(bu);
            }
            if non_finite {
                had_non_finite.store(true, Ordering::Relaxed);
            }
            row_sum
        })
        .reduce(
            || [0u64; 3],
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );

    if had_non_finite.load(Ordering::Relaxed) {
        Err(())
    } else {
        Ok(sums)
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
        let region = TileBlit {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            width: w,
            height: h,
        };

        let mut chw = vec![f16::ZERO; w * h * 3];
        let mut dst = vec![0u8; w * h * 3];

        let in_sums = extract_tile_to_chw_f16(&src, w, h, rect, &mut chw);
        let out_sums = unpack_tile_crop_f16(&chw, w, h, &mut dst, w, h, region).unwrap();

        // FP16 has 10 mantissa bits (>8 bits), so every u8 in 0..=255 round-trips losslessly.
        assert_eq!(dst, src);
        assert_eq!(out_sums, in_sums);
    }

    #[test]
    fn rgb24_chw_f32_roundtrip_and_clamping() {
        let w = 8;
        let h = 4;
        let src: Vec<u8> = (0..(w * h * 3)).map(|i| (i * 7 % 256) as u8).collect();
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
        let region = TileBlit {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            width: w,
            height: h,
        };
        let mut chw = vec![0.0f32; w * h * 3];
        let mut dst = vec![0u8; w * h * 3];

        let in_sums = extract_tile_to_chw_f32(&src, w, h, rect, &mut chw);
        let out_sums = unpack_tile_crop_f32(&chw, w, h, &mut dst, w, h, region).unwrap();
        assert_eq!(dst, src);
        assert_eq!(out_sums, in_sums);

        let extreme = [-0.5f32, 1.5, 0.5];
        let mut out = [0u8; 3];
        let one = TileBlit {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            width: 1,
            height: 1,
        };
        unpack_tile_crop_f32(&extreme, 1, 1, &mut out, 1, 1, one).unwrap();
        assert_eq!(out, [0, 255, 128]);
    }

    #[test]
    fn zero_dimension_tensor_conversion_is_noop() {
        let empty_rect = TileExtract {
            x0: 0,
            y0: 0,
            tile_w: 0,
            tile_h: 0,
            valid_x: 0,
            valid_y: 0,
            valid_w: 0,
            valid_h: 0,
        };
        let empty_region = TileBlit {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            width: 0,
            height: 0,
        };
        assert_eq!(extract_tile_to_chw_f16(&[], 0, 0, empty_rect, &mut []), [0; 3]);
        assert_eq!(unpack_tile_crop_f16(&[], 0, 0, &mut [], 0, 0, empty_region), Ok([0; 3]));
    }

    #[test]
    fn extract_and_unpack_tile_crop_f16_and_f32_with_edge_clamping() {
        let src = [
            10, 20, 30, 40, 50, 60,
            70, 80, 90, 100, 110, 120,
        ];
        let rect = TileExtract {
            x0: 1,
            y0: 0,
            tile_w: 3,
            tile_h: 3,
            valid_x: 0,
            valid_y: 0,
            valid_w: 1,
            valid_h: 2,
        };
        let region = TileBlit {
            src_x: 0,
            src_y: 0,
            dst_x: 1,
            dst_y: 0,
            width: 1,
            height: 2,
        };

        let mut chw16 = vec![f16::ZERO; 3 * 3 * 3];
        let in_sum16 = extract_tile_to_chw_f16(&src, 2, 2, rect, &mut chw16);
        assert_eq!(in_sum16, [140, 160, 180]);

        let mut dst16 = vec![0u8; 2 * 2 * 3];
        let out_sum16 = unpack_tile_crop_f16(&chw16, 3, 3, &mut dst16, 2, 2, region).unwrap();
        assert_eq!(out_sum16, in_sum16);
        assert_eq!(&dst16[3..6], &[40, 50, 60]);
        assert_eq!(&dst16[9..12], &[100, 110, 120]);

        // NaN in crop is rejected
        chw16[0] = f16::NAN;
        assert!(unpack_tile_crop_f16(&chw16, 3, 3, &mut dst16, 2, 2, region).is_err());

        let mut chw32 = vec![0.0f32; 3 * 3 * 3];
        let in_sum32 = extract_tile_to_chw_f32(&src, 2, 2, rect, &mut chw32);
        assert_eq!(in_sum32, [140, 160, 180]);

        let mut dst32 = vec![0u8; 2 * 2 * 3];
        let out_sum32 = unpack_tile_crop_f32(&chw32, 3, 3, &mut dst32, 2, 2, region).unwrap();
        assert_eq!(out_sum32, in_sum32);
        assert_eq!(&dst32[3..6], &[40, 50, 60]);
        assert_eq!(&dst32[9..12], &[100, 110, 120]);

        chw32[0] = f32::INFINITY;
        assert!(unpack_tile_crop_f32(&chw32, 3, 3, &mut dst32, 2, 2, region).is_err());
    }
}
