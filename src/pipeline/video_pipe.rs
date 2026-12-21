use crate::config::{
    AudioMode, ModelPreset, ModelSelection, ProgressEvent, QualityPreset, SystemCaps,
    TargetResolution, TileSizeOption, UpscaleRequest,
};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crate::pipeline::image_pipe::resize_rgb24_simd_into;
use crate::pipeline::probe::silent_command;
use anyhow::{Context, Result};
use crossbeam_channel::{Sender, bounded};
use fast_image_resize::Resizer;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Instant;

/// Zero-disk 3-stage pipelined video upscaler + optional RIFE v4.25 frame interpolator:
///   [HW FFmpeg Decode] -> [Optional RIFE VFI + GPU AI Upscale + SIMD Resize] -> [HW NVENC/AMF/QSV Encode + Audio Copy]
pub fn upscale_video(
    engine: &UpscalerEngine,
    rife: &RifeInterpolator,
    request: &UpscaleRequest,
    caps: &SystemCaps,
    progress_tx: &Sender<ProgressEvent>,
    cancel: &Arc<AtomicBool>,
) -> Result<(PathBuf, f64, Option<f64>)> {
    if !caps.has_ffmpeg {
        anyhow::bail!("FFmpeg not found on PATH. Please install FFmpeg to process videos.");
    }

    let start = Instant::now();
    let src_w = request.media.width;
    let src_h = request.media.height;
    let src_fps = request.media.fps.unwrap_or(30.0);
    let target_fps = request.target_fps.resolve_output_fps(src_fps);
    let out_fps = target_fps.unwrap_or(src_fps);

    let (target_w, target_h) = request.resolution.compute_dims(src_w, src_h, true);
    // Pure frame interpolation mode (1× scale with non-denoise model + FPS boost): skip SR model!
    let skip_upscaler = request.resolution == TargetResolution::Scale1x
        && request.model != ModelSelection::Preset(ModelPreset::ScuNetDenoise)
        && request.model.native_scale() != 1
        && target_fps.is_some();

    if target_fps.is_some() {
        rife.load(Some(progress_tx), cancel)?;
        if cancel.load(Ordering::Relaxed) {
            anyhow::bail!("Cancelled");
        }
    }

    if !skip_upscaler {
        engine.load_model(&request.model, Some(progress_tx), cancel)?;
        if cancel.load(Ordering::Relaxed) {
            anyhow::bail!("Cancelled");
        }
    }

    let src_total_frames = request.media.frame_count.unwrap_or(0);
    let est_out_frames = if src_total_frames > 0 {
        ((src_total_frames as f64) * (out_fps / src_fps)).round() as u64
    } else {
        0
    };

    let output_path = request.output_path();
    let encoder = caps.encoder_for(request.video_codec);

    let status_msg = if target_fps.is_some() {
        format!(
            "Streaming {src_w}×{src_h} → {target_w}×{target_h} · {out_fps:.0} fps ({encoder})..."
        )
    } else {
        format!("Streaming {src_w}×{src_h} → {target_w}×{target_h} ({encoder})...")
    };
    let _ = progress_tx.send(ProgressEvent::Status(status_msg));

    let batch_size = if target_fps.is_some() || skip_upscaler {
        1
    } else {
        engine.recommended_video_batch(src_w as usize, src_h as usize)
    };
    let in_frame_bytes = (src_w as usize) * (src_h as usize) * 3;
    let out_frame_bytes = (target_w as usize) * (target_h as usize) * 3;

    // Pre-allocated buffer pools (zero per-frame heap allocations during steady state)
    let pool_depth = (batch_size * 3).clamp(4, 12);
    let (in_pool_tx, in_pool_rx) = bounded::<Vec<u8>>(pool_depth);
    for _ in 0..pool_depth {
        let _ = in_pool_tx.send(vec![0u8; in_frame_bytes]);
    }

    let (out_pool_tx, out_pool_rx) = bounded::<Vec<u8>>(pool_depth);
    for _ in 0..pool_depth {
        let _ = out_pool_tx.send(vec![0u8; out_frame_bytes]);
    }

    let (decode_tx, decode_rx) = bounded::<Vec<u8>>(pool_depth);
    let (encode_tx, encode_rx) = bounded::<Vec<u8>>(pool_depth);

    // 1. Spawn Hardware-Accelerated Decoder FFmpeg
    let mut dec_child = silent_command("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "auto",
            "-i",
        ])
        .arg(&request.media.path)
        .args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-fps_mode",
            "passthrough",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn FFmpeg decoder")?;

    let dec_stdout = dec_child
        .stdout
        .take()
        .context("Failed to capture FFmpeg decoder stdout")?;

    // 2. Spawn Hardware-Accelerated Encoder FFmpeg (single-pass with optional lossless audio copy)
    let mut enc_cmd = silent_command("ffmpeg");
    enc_cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{target_w}x{target_h}"),
        "-r",
        &format!("{out_fps:.6}"),
        "-i",
        "pipe:0",
    ]);

    match request.advanced.audio {
        AudioMode::Copy => {
            enc_cmd
                .arg("-i")
                .arg(&request.media.path)
                .args(["-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]);
        }
        AudioMode::Mute => {
            enc_cmd.args(["-an"]);
        }
    }

    enc_cmd.args(["-c:v", encoder]);
    append_encoder_tuning(&mut enc_cmd, encoder, request.advanced.quality);

    enc_cmd
        .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        .arg(&output_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut enc_child = enc_cmd.spawn().context("Failed to spawn FFmpeg encoder")?;
    let enc_stdin = enc_child
        .stdin
        .take()
        .context("Failed to capture FFmpeg encoder stdin")?;

    // Thread 1: Decoder reader
    let cancel_dec = Arc::clone(cancel);
    let dec_handle = thread::spawn(move || -> Result<u64> {
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, dec_stdout);
        let mut read_frames = 0u64;
        while !cancel_dec.load(Ordering::Relaxed) {
            let Ok(mut buf) = in_pool_rx.recv() else {
                break;
            };
            if buf.len() != in_frame_bytes {
                buf.resize(in_frame_bytes, 0);
            }
            if !read_exact_or_eof(&mut reader, &mut buf)? {
                break;
            }
            read_frames += 1;
            if decode_tx.send(buf).is_err() {
                break;
            }
        }
        drop(decode_tx);
        Ok(read_frames)
    });

    // Thread 3: Encoder writer
    let cancel_enc = Arc::clone(cancel);
    let enc_handle = thread::spawn(move || -> Result<u64> {
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, enc_stdin);
        let mut written = 0u64;
        while let Ok(buf) = encode_rx.recv() {
            if cancel_enc.load(Ordering::Relaxed) {
                break;
            }
            writer
                .write_all(&buf)
                .context("Failed writing upscaled frame to FFmpeg encoder")?;
            written += 1;
            let _ = out_pool_tx.send(buf);
        }
        if !cancel_enc.load(Ordering::Relaxed) {
            writer
                .flush()
                .context("Failed flushing FFmpeg encoder pipe")?;
        }
        Ok(written)
    });

    // Thread 2 (current worker thread): GPU RIFE VFI + AI Upscale + SIMD Resize
    let mut processed_frames: u64 = 0;
    let mut resizer = Resizer::new();
    let mut last_ui_emit = Instant::now();
    let mut inference_error: Option<anyhow::Error> = None;

    if let Some(dst_fps) = target_fps {
        // Streaming arbitrary-FPS interpolation path (e.g. 24fps -> 60fps or 2x)
        let mut interp_buf = vec![0u8; in_frame_bytes];
        let mut ai_out = Vec::new();
        let fps_ratio = src_fps / dst_fps;
        let mut out_idx: u64 = 0;

        if let Ok(mut prev_frame) = decode_rx.recv() {
            let mut prev_idx: u64 = 0;

            'vfi: while !cancel.load(Ordering::Relaxed) {
                match decode_rx.recv() {
                    Ok(curr_frame) => {
                        let curr_idx = prev_idx + 1;
                        loop {
                            if cancel.load(Ordering::Relaxed) {
                                break 'vfi;
                            }
                            let src_pos = (out_idx as f64) * fps_ratio;
                            if src_pos > curr_idx as f64 {
                                break;
                            }
                            let t = (src_pos - prev_idx as f64).clamp(0.0, 1.0) as f32;
                            if let Err(e) = rife.interpolate_rgb24(
                                &prev_frame,
                                &curr_frame,
                                src_w as usize,
                                src_h as usize,
                                t,
                                &mut interp_buf,
                            ) {
                                inference_error = Some(e);
                                break 'vfi;
                            }

                            if let Err(e) = emit_processed_frame(
                                engine,
                                &mut resizer,
                                &interp_buf,
                                src_w,
                                src_h,
                                target_w,
                                target_h,
                                skip_upscaler,
                                request.advanced.tile_size,
                                &mut ai_out,
                                &out_pool_rx,
                                &encode_tx,
                            ) {
                                inference_error = Some(e);
                                break 'vfi;
                            }

                            out_idx += 1;
                            processed_frames += 1;
                            maybe_emit_progress(
                                progress_tx,
                                &start,
                                &mut last_ui_emit,
                                processed_frames,
                                est_out_frames,
                            );
                        }

                        let _ = in_pool_tx.send(prev_frame);
                        prev_frame = curr_frame;
                        prev_idx = curr_idx;
                    }
                    Err(_) => {
                        // Emit final source frame at EOF
                        if let Err(e) = emit_processed_frame(
                            engine,
                            &mut resizer,
                            &prev_frame,
                            src_w,
                            src_h,
                            target_w,
                            target_h,
                            skip_upscaler,
                            request.advanced.tile_size,
                            &mut ai_out,
                            &out_pool_rx,
                            &encode_tx,
                        ) {
                            inference_error = Some(e);
                        } else {
                            processed_frames += 1;
                        }
                        let _ = in_pool_tx.send(prev_frame);
                        break;
                    }
                }
            }
        }
    } else {
        // Direct non-interpolated batched GPU upscaling path
        let mut batch_in: Vec<Vec<u8>> = Vec::with_capacity(batch_size);
        let mut ai_outs: Vec<Vec<u8>> = (0..batch_size).map(|_| Vec::new()).collect();

        'outer: while !cancel.load(Ordering::Relaxed) {
            batch_in.clear();
            match decode_rx.recv() {
                Ok(first) => batch_in.push(first),
                Err(_) => break,
            }
            while batch_in.len() < batch_size {
                match decode_rx.try_recv() {
                    Ok(next) => batch_in.push(next),
                    Err(_) => break,
                }
            }

            let n = batch_in.len();
            let slice_refs: Vec<&[u8]> = batch_in.iter().map(Vec::as_slice).collect();
            let res = engine.upscale_batch_rgb(
                &slice_refs,
                src_w as usize,
                src_h as usize,
                request.advanced.tile_size,
                &mut ai_outs[..n],
            );

            for buf in batch_in.drain(..) {
                let _ = in_pool_tx.send(buf);
            }

            let (ai_w, ai_h) = match res {
                Ok(dims) => dims,
                Err(e) => {
                    inference_error = Some(e);
                    break 'outer;
                }
            };

            let needs_resize = ai_w as u32 != target_w || ai_h as u32 != target_h;

            for ai_out in &mut ai_outs[..n] {
                if cancel.load(Ordering::Relaxed) {
                    break 'outer;
                }
                let Ok(mut out_buf) = out_pool_rx.recv() else {
                    break 'outer;
                };

                if needs_resize {
                    if let Err(e) = resize_rgb24_simd_into(
                        &mut resizer,
                        ai_out,
                        (ai_w as u32, ai_h as u32),
                        &mut out_buf,
                        (target_w, target_h),
                    ) {
                        inference_error = Some(e);
                        break 'outer;
                    }
                } else {
                    std::mem::swap(&mut out_buf, ai_out);
                }

                if encode_tx.send(out_buf).is_err() {
                    break 'outer;
                }
                processed_frames += 1;
            }

            maybe_emit_progress(
                progress_tx,
                &start,
                &mut last_ui_emit,
                processed_frames,
                est_out_frames,
            );
        }
    }

    // Signal EOF to encoder and cleanly join threads & child processes
    drop(encode_tx);
    drop(decode_rx);

    if cancel.load(Ordering::Relaxed) || inference_error.is_some() {
        let _ = dec_child.kill();
        let _ = enc_child.kill();
    }

    let _dec_res = dec_handle.join();
    let enc_res = enc_handle.join();

    let dec_out = dec_child.wait_with_output();
    let enc_out = enc_child.wait_with_output();

    if let Some(err) = inference_error {
        return Err(err);
    }
    if cancel.load(Ordering::Relaxed) {
        let _ = std::fs::remove_file(&output_path);
        anyhow::bail!("Cancelled");
    }

    if let Ok(Err(e)) = enc_res {
        return Err(e);
    }

    if let Ok(out) = enc_out
        && !out.status.success()
    {
        let stderr = String::from_utf8_lossy(&out.stderr);
        anyhow::bail!("FFmpeg encoder failed ({encoder}): {}", stderr.trim());
    }
    if let Ok(out) = dec_out
        && !out.status.success()
        && processed_frames == 0
    {
        let stderr = String::from_utf8_lossy(&out.stderr);
        anyhow::bail!("FFmpeg decoder failed: {}", stderr.trim());
    }

    let elapsed = start.elapsed().as_secs_f64();
    let avg_fps = (elapsed > 0.001).then_some(processed_frames as f64 / elapsed);

    Ok((output_path, elapsed, avg_fps))
}

#[allow(clippy::too_many_arguments)]
fn emit_processed_frame(
    engine: &UpscalerEngine,
    resizer: &mut Resizer,
    frame_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    skip_upscaler: bool,
    tile_opt: TileSizeOption,
    ai_out: &mut Vec<u8>,
    out_pool_rx: &crossbeam_channel::Receiver<Vec<u8>>,
    encode_tx: &Sender<Vec<u8>>,
) -> Result<()> {
    let Ok(mut out_buf) = out_pool_rx.recv() else {
        return Ok(());
    };

    if skip_upscaler {
        if src_w != target_w || src_h != target_h {
            resize_rgb24_simd_into(
                resizer,
                frame_rgb,
                (src_w, src_h),
                &mut out_buf,
                (target_w, target_h),
            )?;
        } else {
            out_buf.resize(frame_rgb.len(), 0);
            out_buf.copy_from_slice(frame_rgb);
        }
    } else {
        let (ai_w, ai_h) = engine.upscale_batch_rgb(
            &[frame_rgb],
            src_w as usize,
            src_h as usize,
            tile_opt,
            std::slice::from_mut(ai_out),
        )?;
        if ai_w as u32 != target_w || ai_h as u32 != target_h {
            resize_rgb24_simd_into(
                resizer,
                ai_out,
                (ai_w as u32, ai_h as u32),
                &mut out_buf,
                (target_w, target_h),
            )?;
        } else {
            std::mem::swap(&mut out_buf, ai_out);
        }
    }

    let _ = encode_tx.send(out_buf);
    Ok(())
}

fn maybe_emit_progress(
    progress_tx: &Sender<ProgressEvent>,
    start: &Instant,
    last_ui_emit: &mut Instant,
    processed_frames: u64,
    total_frames: u64,
) {
    if last_ui_emit.elapsed().as_millis() >= 80 || (total_frames > 0 && processed_frames >= total_frames) {
        let elapsed = start.elapsed().as_secs_f64();
        let current_fps = if elapsed > 0.001 {
            processed_frames as f64 / elapsed
        } else {
            0.0
        };
        let fraction = if total_frames > 0 {
            (processed_frames as f32 / total_frames as f32).clamp(0.0, 0.99)
        } else {
            0.5
        };
        let _ = progress_tx.send(ProgressEvent::Progress {
            fraction,
            current_frame: processed_frames,
            total_frames,
            fps: current_fps,
            elapsed_secs: elapsed,
        });
        *last_ui_emit = Instant::now();
    }
}

fn read_exact_or_eof<R: Read>(reader: &mut R, mut buf: &mut [u8]) -> Result<bool> {
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => return Ok(false),
            Ok(n) => buf = &mut buf[n..],
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("Failed reading frame from FFmpeg decoder"),
        }
    }
    Ok(true)
}

fn append_encoder_tuning(cmd: &mut std::process::Command, encoder: &str, quality: QualityPreset) {
    let (nvenc_h264, nvenc_hevc, nvenc_av1, qp, crf_264, crf_265, crf_av1) = match quality {
        QualityPreset::High => ("16", "17", "20", "17", "16", "18", "22"),
        QualityPreset::Balanced => ("19", "21", "24", "20", "19", "21", "28"),
        QualityPreset::Compact => ("24", "26", "30", "25", "24", "26", "34"),
    };
    match encoder {
        "h264_nvenc" => {
            cmd.args([
                "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", nvenc_h264, "-b:v", "0",
            ]);
        }
        "hevc_nvenc" => {
            cmd.args([
                "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", nvenc_hevc, "-b:v", "0",
            ]);
        }
        "av1_nvenc" => {
            cmd.args([
                "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", nvenc_av1, "-b:v", "0",
            ]);
        }
        "h264_amf" | "hevc_amf" | "av1_amf" => {
            cmd.args(["-quality", "balanced", "-rc", "cqp", "-qp_i", qp, "-qp_p", qp]);
        }
        "h264_qsv" | "hevc_qsv" | "av1_qsv" => {
            cmd.args(["-preset", "fast", "-global_quality", qp]);
        }
        "libx264" => {
            cmd.args(["-preset", "fast", "-crf", crf_264]);
        }
        "libx265" => {
            cmd.args(["-preset", "fast", "-crf", crf_265]);
        }
        "libsvtav1" => {
            cmd.args(["-preset", "8", "-crf", crf_av1]);
        }
        _ => {}
    }
}
