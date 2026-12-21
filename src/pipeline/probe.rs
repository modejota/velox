use crate::config::{MediaInfo, MediaKind, SystemCaps};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;
use std::process::Command;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn silent_command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

pub fn detect_system_caps() -> SystemCaps {
    let gpu_name = detect_gpu_name().unwrap_or_else(|| "DirectML GPU".to_string());
    let encoders_out = silent_command("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output();

    let (has_ffmpeg, encoders_str) = match encoders_out {
        Ok(out) if out.status.success() => (true, String::from_utf8_lossy(&out.stdout).into_owned()),
        _ => (false, String::new()),
    };

    let pick = |candidates: &[&'static str], fallback: &'static str| -> &'static str {
        candidates
            .iter()
            .copied()
            .find(|&c| encoders_str.contains(c))
            .unwrap_or(fallback)
    };

    let lower_gpu = gpu_name.to_ascii_lowercase();
    let is_nvidia = lower_gpu.contains("nvidia")
        || lower_gpu.contains("rtx")
        || lower_gpu.contains("gtx")
        || lower_gpu.contains("quadro")
        || lower_gpu.contains("tesla");
    let is_amd = lower_gpu.contains("amd") || lower_gpu.contains("radeon");

    let (h264_encoder, h265_encoder, av1_encoder) = if is_nvidia {
        (
            pick(&["h264_nvenc", "h264_qsv", "h264_amf"], "libx264"),
            pick(&["hevc_nvenc", "hevc_qsv", "hevc_amf"], "libx265"),
            pick(&["av1_nvenc", "av1_qsv", "av1_amf"], "libsvtav1"),
        )
    } else if is_amd {
        (
            pick(&["h264_amf", "h264_qsv", "h264_nvenc"], "libx264"),
            pick(&["hevc_amf", "hevc_qsv", "hevc_nvenc"], "libx265"),
            pick(&["av1_amf", "av1_qsv", "av1_nvenc"], "libsvtav1"),
        )
    } else {
        (
            pick(&["h264_qsv", "h264_nvenc", "h264_amf"], "libx264"),
            pick(&["hevc_qsv", "hevc_nvenc", "hevc_amf"], "libx265"),
            pick(&["av1_qsv", "av1_nvenc", "av1_amf"], "libsvtav1"),
        )
    };

    let hw_accel_label = if h264_encoder.contains("nvenc") {
        "NVENC"
    } else if h264_encoder.contains("amf") {
        "AMF"
    } else if h264_encoder.contains("qsv") {
        "QSV"
    } else {
        "CPU"
    };

    SystemCaps {
        gpu_name,
        h264_encoder,
        h265_encoder,
        av1_encoder,
        hw_accel_label,
        has_ffmpeg,
    }
}

fn detect_gpu_name() -> Option<String> {
    let out = silent_command("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let first_line = stdout.lines().next()?.trim();
    if first_line.is_empty() {
        return None;
    }
    Some(first_line.replace("NVIDIA GeForce ", ""))
}

pub fn probe_media(path: &Path) -> Result<MediaInfo> {
    let kind = MediaKind::from_path(path)
        .with_context(|| format!("Unsupported media file: {}", path.display()))?;
    match kind {
        MediaKind::Image => {
            let (width, height) = image::image_dimensions(path)
                .with_context(|| format!("Failed to read image dimensions: {}", path.display()))?;
            Ok(MediaInfo {
                path: path.to_path_buf(),
                thumbnail_path: Some(path.to_path_buf()),
                kind,
                width,
                height,
                fps: None,
                frame_count: Some(1),
                duration_secs: None,
            })
        }
        MediaKind::Video => probe_video(path),
    }
}

#[derive(Deserialize)]
struct FfprobeOutput {
    streams: Option<Vec<FfprobeStream>>,
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

fn probe_video(path: &Path) -> Result<MediaInfo> {
    let output = silent_command("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("Failed to execute ffprobe. Is FFmpeg installed and on PATH?")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("ffprobe failed: {}", stderr.trim());
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&output.stdout).context("Failed to parse ffprobe JSON")?;
    let stream = parsed
        .streams
        .and_then(|s| s.into_iter().next())
        .context("No video stream found in file")?;

    let width = stream.width.context("Missing video width")?;
    let height = stream.height.context("Missing video height")?;

    let fps = stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_fraction)
        .filter(|&f| f > 0.1 && f < 1000.0)
        .or_else(|| stream.r_frame_rate.as_deref().and_then(parse_fraction))
        .unwrap_or(30.0);

    let duration_secs = stream
        .duration
        .as_deref()
        .and_then(|d| d.parse::<f64>().ok())
        .or_else(|| {
            parsed
                .format
                .and_then(|f| f.duration)
                .and_then(|d| d.parse::<f64>().ok())
        });

    let frame_count = stream
        .nb_frames
        .as_deref()
        .and_then(|n| n.parse::<u64>().ok())
        .or_else(|| duration_secs.map(|d| (d * fps).round() as u64));

    let thumbnail_path = extract_video_thumbnail(path, duration_secs);

    Ok(MediaInfo {
        path: path.to_path_buf(),
        thumbnail_path,
        kind: MediaKind::Video,
        width,
        height,
        fps: Some(fps),
        frame_count,
        duration_secs,
    })
}

fn extract_video_thumbnail(path: &Path, duration_secs: Option<f64>) -> Option<std::path::PathBuf> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    let thumb_path = std::env::temp_dir().join(format!("velox_thumb_{:016x}.jpg", hasher.finish()));

    let seek = duration_secs
        .map(|d| (d * 0.15).min(1.5))
        .unwrap_or(0.0);

    let status = silent_command("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-ss", &format!("{seek:.2}"), "-i"])
        .arg(path)
        .args(["-vframes", "1", "-vf", "scale=160:-2", "-q:v", "4"])
        .arg(&thumb_path)
        .status()
        .ok()?;

    if status.success() && std::fs::metadata(&thumb_path).is_ok_and(|m| m.len() > 0) {
        Some(thumb_path)
    } else {
        None
    }
}

fn parse_fraction(s: &str) -> Option<f64> {
    let (num_str, den_str) = s.split_once('/').unwrap_or((s, "1"));
    let num: f64 = num_str.parse().ok()?;
    let den: f64 = den_str.parse().ok()?;
    (den != 0.0).then_some(num / den)
}

#[cfg(test)]
mod tests {
    use super::parse_fraction;

    #[test]
    fn parses_valid_and_invalid_fractions() {
        assert_eq!(parse_fraction("60/1"), Some(60.0));
        assert_eq!(parse_fraction("24000/1001").map(|v| (v * 1000.0).round()), Some(23976.0));
        assert_eq!(parse_fraction("30"), Some(30.0));
        assert_eq!(parse_fraction("30/0"), None);
        assert_eq!(parse_fraction("invalid"), None);
    }
}
