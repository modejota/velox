use crate::config::{ImageFormat, ProgressEvent, QualityPreset, SystemCaps, UpscaleRequest};
use crate::engine::UpscalerEngine;
use anyhow::{Context, Result, bail};
use crossbeam_channel::Sender;
use fast_image_resize::images::{Image as FirImage, ImageRef as FirImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::codecs::webp::WebPEncoder;
use image::{ColorType, ImageEncoder};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn lanczos3_options() -> ResizeOptions {
    ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3))
}

fn resize_simd(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pixel_type: PixelType,
) -> Result<Vec<u8>> {
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let src_img = FirImageRef::new(src_w, src_h, src, pixel_type)
        .context("Failed to wrap source image for SIMD resize")?;
    let mut dst_img = FirImage::new(dst_w, dst_h, pixel_type);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src_img, &mut dst_img, &lanczos3_options())
        .context("SIMD resize failed")?;
    Ok(dst_img.into_vec())
}

/// Resizes an RGB24 frame directly into a pre-allocated destination buffer using a reusable
/// SIMD `Resizer`, avoiding per-frame allocations in the video pipeline.
pub fn resize_rgb24_simd_into(
    resizer: &mut Resizer,
    src_rgb: &[u8],
    src_dims: (u32, u32),
    dst_rgb: &mut [u8],
    dst_dims: (u32, u32),
) -> Result<()> {
    if src_dims == dst_dims {
        dst_rgb.copy_from_slice(src_rgb);
        return Ok(());
    }
    let src_img = FirImageRef::new(src_dims.0, src_dims.1, src_rgb, PixelType::U8x3)
        .context("Failed to wrap source RGB24 for SIMD resize")?;
    let mut dst_img = FirImage::from_slice_u8(dst_dims.0, dst_dims.1, dst_rgb, PixelType::U8x3)
        .context("Failed to wrap destination RGB24 for SIMD resize")?;
    resizer
        .resize(&src_img, &mut dst_img, &lanczos3_options())
        .context("SIMD RGB24 resize failed")
}

pub fn upscale_image(
    engine: &UpscalerEngine,
    request: &UpscaleRequest,
    caps: &SystemCaps,
    progress_tx: &Sender<ProgressEvent>,
    cancel: &AtomicBool,
) -> Result<(PathBuf, f64, Option<f64>)> {
    let start = Instant::now();

    engine.load_model(&request.model, caps.nvidia_compute_cap, Some(progress_tx), cancel)?;
    if cancel.load(Ordering::Relaxed) {
        bail!("Cancelled");
    }

    let _ = progress_tx.send(ProgressEvent::Status("Decoding image...".into()));
    let dyn_img = image::open(&request.media.path)
        .with_context(|| format!("Failed to open image {}", request.media.path.display()))?;

    let src_w = dyn_img.width();
    let src_h = dyn_img.height();
    let (target_w, target_h) = request.resolution.compute_dims(src_w, src_h, false);

    let has_alpha = dyn_img.color().has_alpha() && request.image_format != ImageFormat::Jpeg;
    let (rgb_bytes, alpha_channel) = if has_alpha {
        let rgba = dyn_img.to_rgba8();
        let pixels = (src_w as usize) * (src_h as usize);
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha = Vec::with_capacity(pixels);
        for px in rgba.pixels() {
            rgb.extend_from_slice(&px.0[..3]);
            alpha.push(px.0[3]);
        }
        (rgb, Some(alpha))
    } else {
        (dyn_img.to_rgb8().into_raw(), None)
    };

    let _ = progress_tx.send(ProgressEvent::Progress {
        fraction: 0.25,
        current_frame: 0,
        total_frames: 1,
        fps: 0.0,
        elapsed_secs: start.elapsed().as_secs_f64(),
    });
    let _ = progress_tx.send(ProgressEvent::Status(format!(
        "AI upscaling on GPU ({src_w}×{src_h} → {target_w}×{target_h})..."
    )));

    let (ai_rgb, ai_w, ai_h) = engine.upscale_image_rgb(
        &rgb_bytes,
        src_w as usize,
        src_h as usize,
        request.advanced.tile_size,
        caps.vram_tier,
    )?;

    if cancel.load(Ordering::Relaxed) {
        bail!("Cancelled");
    }

    let _ = progress_tx.send(ProgressEvent::Progress {
        fraction: 0.78,
        current_frame: 1,
        total_frames: 1,
        fps: 0.0,
        elapsed_secs: start.elapsed().as_secs_f64(),
    });

    let final_rgb = if ai_w as u32 != target_w || ai_h as u32 != target_h {
        let _ = progress_tx.send(ProgressEvent::Status("SIMD supersampling...".into()));
        resize_simd(
            &ai_rgb,
            ai_w as u32,
            ai_h as u32,
            target_w,
            target_h,
            PixelType::U8x3,
        )?
    } else {
        ai_rgb
    };

    let output_path = request.output_path();
    let _ = progress_tx.send(ProgressEvent::Status(format!(
        "Encoding {}...",
        request.image_format.label()
    )));

    if let Some(alpha) = alpha_channel {
        let resized_alpha =
            resize_simd(&alpha, src_w, src_h, target_w, target_h, PixelType::U8)?;
        let pixels = (target_w as usize) * (target_h as usize);
        let mut rgba = Vec::with_capacity(pixels * 4);
        for (rgb, &a) in final_rgb.as_chunks::<3>().0.iter().zip(resized_alpha.iter()) {
            rgba.extend_from_slice(rgb);
            rgba.push(a);
        }
        save_image(
            &output_path,
            &rgba,
            target_w,
            target_h,
            ColorType::Rgba8,
            request.image_format,
            request.advanced.quality,
        )?;
    } else {
        save_image(
            &output_path,
            &final_rgb,
            target_w,
            target_h,
            ColorType::Rgb8,
            request.image_format,
            request.advanced.quality,
        )?;
    }

    let elapsed = start.elapsed().as_secs_f64();
    Ok((output_path, elapsed, None))
}

fn save_image(
    path: &Path,
    pixels: &[u8],
    w: u32,
    h: u32,
    color: ColorType,
    format: ImageFormat,
    quality: QualityPreset,
) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("Failed to create output file {}", path.display()))?;
    let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, file);

    match format {
        ImageFormat::Png => {
            let compression = match quality {
                QualityPreset::High => CompressionType::Fast,
                QualityPreset::Balanced => CompressionType::Default,
                QualityPreset::Compact => CompressionType::Best,
            };
            let encoder = PngEncoder::new_with_quality(&mut writer, compression, PngFilter::Sub);
            encoder
                .write_image(pixels, w, h, color.into())
                .context("PNG encoding failed")?;
        }
        ImageFormat::Jpeg => {
            if color != ColorType::Rgb8 {
                bail!("JPEG output does not support alpha channel");
            }
            let mut encoder = JpegEncoder::new_with_quality(&mut writer, quality.jpeg_quality());
            encoder
                .encode(pixels, w, h, color.into())
                .context("JPEG encoding failed")?;
        }
        ImageFormat::WebP => {
            let encoder = WebPEncoder::new_lossless(&mut writer);
            encoder
                .write_image(pixels, w, h, color.into())
                .context("WebP encoding failed")?;
        }
    }
    Ok(())
}
