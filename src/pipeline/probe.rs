use crate::config::{MediaInfo, MediaKind, SystemCaps, VramTier};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;
use std::process::Command;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn silent_command(program: &str) -> Command {
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new(program);
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd
    }
    #[cfg(not(target_os = "windows"))]
    {
        Command::new(program)
    }
}

pub fn detect_system_caps() -> SystemCaps {
    let default_gpu = if cfg!(target_os = "windows") {
        "DirectML GPU"
    } else {
        "GPU"
    };
    let nvidia_info = query_nvidia_gpu();
    let gpu_name = nvidia_info
        .as_ref()
        .map(|g| g.name.clone())
        .or_else(detect_non_nvidia_gpu_name)
        .unwrap_or_else(|| default_gpu.to_string());
    let vram_mib = nvidia_info.as_ref().and_then(|g| g.vram_mib);
    let vram_tier = VramTier::from_vram_mib(vram_mib);
    let nvidia_compute_cap = nvidia_info.as_ref().and_then(|g| g.compute_cap);
    let vaapi_device = detect_vaapi_device();

    let encoders_out = silent_command("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output();

    let (has_ffmpeg, encoders_str) = match encoders_out {
        Ok(out) if out.status.success() => (true, String::from_utf8_lossy(&out.stdout).into_owned()),
        _ => (false, String::new()),
    };

    let vendor = GpuVendor::detect(&gpu_name, nvidia_info.is_some());
    let has_av1_nvenc = nvidia_compute_cap.is_some_and(|cc| cc >= (8, 9));
    let (h264_encoder, h265_encoder, av1_encoder) = select_encoders(
        vendor,
        cfg!(target_os = "windows"),
        cfg!(target_os = "linux"),
        vaapi_device.is_some(),
        has_av1_nvenc,
        &encoders_str,
    );

    let nvenc_supports_split_encode = has_ffmpeg
        && h265_encoder == "hevc_nvenc"
        && nvidia_compute_cap.is_some_and(|cc| cc >= (8, 9))
        && probe_nvenc_split_encode();

    let hw_accel_label = if h264_encoder.contains("nvenc") {
        "NVENC"
    } else if h264_encoder.contains("amf") {
        "AMF"
    } else if h264_encoder.contains("qsv") {
        "QSV"
    } else if h264_encoder.contains("vaapi") {
        "VAAPI"
    } else {
        "CPU"
    };

    let caps = SystemCaps {
        gpu_name,
        vram_tier,
        nvidia_compute_cap,
        nvenc_supports_split_encode,
        vaapi_device,
        h264_encoder,
        h265_encoder,
        av1_encoder,
        hw_accel_label,
        has_ffmpeg,
    };

    crate::debug_log!(
        "INFO",
        "SystemCaps: gpu={}, vram_tier={:?}, nvidia_cc={:?}, ep_expected={}, video_hw={} ({}/{}/{}), ffmpeg={}",
        caps.gpu_name,
        caps.vram_tier,
        caps.nvidia_compute_cap,
        crate::engine::execution_provider_label(caps.nvidia_compute_cap),
        caps.hw_accel_label,
        caps.h264_encoder,
        caps.h265_encoder,
        caps.av1_encoder,
        caps.has_ffmpeg
    );

    caps
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Unknown,
}

impl GpuVendor {
    fn detect(gpu_name: &str, has_nvidia_smi: bool) -> Self {
        let lower = gpu_name.to_ascii_lowercase();
        if has_nvidia_smi
            || lower.contains("nvidia")
            || lower.contains("rtx")
            || lower.contains("gtx")
            || lower.contains("quadro")
            || lower.contains("tesla")
        {
            Self::Nvidia
        } else if lower.contains("amd") || lower.contains("radeon") {
            Self::Amd
        } else if lower.contains("intel") {
            Self::Intel
        } else {
            Self::Unknown
        }
    }
}

fn select_encoders(
    vendor: GpuVendor,
    is_windows: bool,
    is_linux: bool,
    has_vaapi: bool,
    has_av1_nvenc: bool,
    encoders_str: &str,
) -> (&'static str, &'static str, &'static str) {
    let pick = |candidates: &[&'static str], fallback: &'static str| -> &'static str {
        candidates
            .iter()
            .copied()
            .find(|&c| encoders_str.contains(c))
            .unwrap_or(fallback)
    };

    match vendor {
        GpuVendor::Nvidia => (
            pick(&["h264_nvenc"], "libx264"),
            pick(&["hevc_nvenc"], "libx265"),
            if has_av1_nvenc {
                pick(&["av1_nvenc"], "libsvtav1")
            } else {
                "libsvtav1"
            },
        ),
        GpuVendor::Amd if is_windows => (
            pick(&["h264_amf"], "libx264"),
            pick(&["hevc_amf"], "libx265"),
            pick(&["av1_amf"], "libsvtav1"),
        ),
        GpuVendor::Amd if has_vaapi => (
            pick(&["h264_vaapi"], "libx264"),
            pick(&["hevc_vaapi"], "libx265"),
            pick(&["av1_vaapi"], "libsvtav1"),
        ),
        GpuVendor::Amd => ("libx264", "libx265", "libsvtav1"),
        GpuVendor::Intel if is_linux && has_vaapi => (
            pick(&["h264_vaapi", "h264_qsv"], "libx264"),
            pick(&["hevc_vaapi", "hevc_qsv"], "libx265"),
            pick(&["av1_vaapi", "av1_qsv"], "libsvtav1"),
        ),
        GpuVendor::Intel => (
            pick(&["h264_qsv"], "libx264"),
            pick(&["hevc_qsv"], "libx265"),
            pick(&["av1_qsv"], "libsvtav1"),
        ),
        GpuVendor::Unknown if is_windows => (
            pick(&["h264_qsv", "h264_amf"], "libx264"),
            pick(&["hevc_qsv", "hevc_amf"], "libx265"),
            pick(&["av1_qsv", "av1_amf"], "libsvtav1"),
        ),
        GpuVendor::Unknown if has_vaapi => (
            pick(&["h264_vaapi"], "libx264"),
            pick(&["hevc_vaapi"], "libx265"),
            pick(&["av1_vaapi"], "libsvtav1"),
        ),
        GpuVendor::Unknown => ("libx264", "libx265", "libsvtav1"),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NvidiaGpuInfo {
    name: String,
    vram_mib: Option<u64>,
    compute_cap: Option<(u32, u32)>,
}

fn query_nvidia_gpu() -> Option<NvidiaGpuInfo> {
    let out = silent_command("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_nvidia_smi_output(&String::from_utf8_lossy(&out.stdout))
}

fn parse_nvidia_smi_output(stdout: &str) -> Option<NvidiaGpuInfo> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut parts = line.split(',').map(str::trim);
            let raw_name = parts.next().filter(|s| !s.is_empty())?;
            let vram_mib = parts
                .next()
                .and_then(|s| s.split_whitespace().next())
                .and_then(|n| n.parse::<u64>().ok());
            let compute_cap = parts.next().and_then(|s| {
                let (maj, min) = s.split_once('.')?;
                Some((maj.parse::<u32>().ok()?, min.parse::<u32>().ok()?))
            });
            Some(NvidiaGpuInfo {
                name: raw_name.replace("NVIDIA GeForce ", ""),
                vram_mib,
                compute_cap,
            })
        })
        .max_by_key(|g| (g.compute_cap.unwrap_or((0, 0)), g.vram_mib.unwrap_or(0)))
}

fn probe_nvenc_split_encode() -> bool {
    silent_command("ffmpeg")
        .args(["-hide_banner", "-h", "encoder=hevc_nvenc"])
        .output()
        .ok()
        .is_some_and(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout).contains("split_encode_mode")
        })
}

fn detect_vaapi_device() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let default = Path::new("/dev/dri/renderD128");
        if default.exists() {
            return Some(default.display().to_string());
        }
        if let Ok(entries) = std::fs::read_dir("/dev/dri") {
            let mut nodes: Vec<_> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("renderD"))
                })
                .collect();
            nodes.sort();
            if let Some(first) = nodes.into_iter().next() {
                return Some(first.display().to_string());
            }
        }
    }
    None
}

fn detect_non_nvidia_gpu_name() -> Option<String> {
    #[cfg(target_os = "linux")]
    if let Ok(out) = silent_command("lspci").output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        for line in stdout.lines() {
            if (line.contains("VGA compatible controller") || line.contains("3D controller"))
                && let Some((_, desc)) = line.split_once(": ")
            {
                let trimmed = desc.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }

    None
}

/// Header-only image size after EXIF orientation, matching what the image pipeline outputs.
fn upright_dimensions(path: &Path) -> image::ImageResult<(u32, u32)> {
    use image::ImageDecoder;
    use image::metadata::Orientation;

    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    reader.no_limits();
    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    Ok(match decoder.orientation()? {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (h, w),
        _ => (w, h),
    })
}

pub fn probe_media(path: &Path) -> Result<MediaInfo> {
    let kind = MediaKind::from_path(path)
        .with_context(|| format!("Unsupported media file: {}", path.display()))?;
    match kind {
        MediaKind::Image => {
            let (width, height) = upright_dimensions(path)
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
                audio_codec: None,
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
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
    tags: Option<FfprobeStreamTags>,
    side_data_list: Option<Vec<FfprobeSideData>>,
}

#[derive(Deserialize)]
struct FfprobeStreamTags {
    rotate: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeSideData {
    rotation: Option<i32>,
}

/// Extracts display rotation in degrees from stream side_data or legacy `rotate` tag.
fn stream_rotation_degrees(stream: &FfprobeStream) -> i32 {
    if let Some(ref list) = stream.side_data_list
        && let Some(rot) = list.iter().find_map(|sd| sd.rotation)
    {
        return rot;
    }
    stream
        .tags
        .as_ref()
        .and_then(|t| t.rotate.as_deref())
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0)
}

fn apply_video_rotation(width: u32, height: u32, rotation_deg: i32) -> (u32, u32) {
    if rotation_deg.rem_euclid(180) == 90 {
        (height, width)
    } else {
        (width, height)
    }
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
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:stream_tags=rotate:stream_side_data=rotation",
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
    let streams = parsed.streams.unwrap_or_default();
    let audio_codec = streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("audio"))
        .and_then(|s| s.codec_name.clone());
    let stream = streams
        .into_iter()
        .find(|s| s.codec_type.as_deref() == Some("video") || s.width.is_some())
        .context("No video stream found in file")?;

    let coded_width = stream.width.context("Missing video width")?;
    let coded_height = stream.height.context("Missing video height")?;
    // FFmpeg auto-rotates frames on decode by default, so match its upright output dimensions.
    let (width, height) =
        apply_video_rotation(coded_width, coded_height, stream_rotation_degrees(&stream));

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
        audio_codec,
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
    use super::{
        GpuVendor, NvidiaGpuInfo, apply_video_rotation, parse_fraction, parse_nvidia_smi_output,
        select_encoders,
    };

    #[test]
    fn video_rotation_swaps_dimensions_on_quarter_turns() {
        assert_eq!(apply_video_rotation(1920, 1080, 0), (1920, 1080));
        assert_eq!(apply_video_rotation(1920, 1080, 180), (1920, 1080));
        assert_eq!(apply_video_rotation(1920, 1080, -180), (1920, 1080));
        assert_eq!(apply_video_rotation(1920, 1080, 90), (1080, 1920));
        assert_eq!(apply_video_rotation(1920, 1080, -90), (1080, 1920));
        assert_eq!(apply_video_rotation(1920, 1080, 270), (1080, 1920));
        assert_eq!(apply_video_rotation(1920, 1080, -270), (1080, 1920));
    }

    #[test]
    fn parses_valid_and_invalid_fractions() {
        assert_eq!(parse_fraction("60/1"), Some(60.0));
        assert_eq!(parse_fraction("24000/1001").map(|v| (v * 1000.0).round()), Some(23976.0));
        assert_eq!(parse_fraction("30"), Some(30.0));
        assert_eq!(parse_fraction("30/0"), None);
        assert_eq!(parse_fraction("invalid"), None);
    }

    #[test]
    fn parses_nvidia_smi_and_picks_strongest_gpu() {
        let out = "NVIDIA GeForce RTX 3060, 12288 MiB, 8.6\nNVIDIA GeForce RTX 5080, 16303 MiB, 12.0\n";
        assert_eq!(
            parse_nvidia_smi_output(out),
            Some(NvidiaGpuInfo {
                name: "RTX 5080".to_string(),
                vram_mib: Some(16_303),
                compute_cap: Some((12, 0)),
            })
        );
        assert_eq!(parse_nvidia_smi_output(""), None);
    }

    #[test]
    fn selects_platform_appropriate_encoders() {
        let all = "h264_nvenc hevc_nvenc av1_nvenc h264_amf hevc_amf av1_amf h264_vaapi hevc_vaapi av1_vaapi h264_qsv hevc_qsv av1_qsv";
        assert_eq!(
            select_encoders(GpuVendor::Nvidia, true, false, false, true, all),
            ("h264_nvenc", "hevc_nvenc", "av1_nvenc")
        );
        assert_eq!(
            select_encoders(GpuVendor::Nvidia, true, false, false, false, all),
            ("h264_nvenc", "hevc_nvenc", "libsvtav1")
        );
        assert_eq!(
            select_encoders(GpuVendor::Amd, false, true, true, false, all),
            ("h264_vaapi", "hevc_vaapi", "av1_vaapi")
        );
        assert_eq!(
            select_encoders(GpuVendor::Intel, false, true, true, false, all),
            ("h264_vaapi", "hevc_vaapi", "av1_vaapi")
        );
        assert_eq!(
            select_encoders(GpuVendor::Unknown, false, true, false, false, ""),
            ("libx264", "libx265", "libsvtav1")
        );
    }
}
