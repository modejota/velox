#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod config;
mod engine;
mod logging;
mod models;
mod pipeline;
mod ui;

use crate::config::{
    AdvancedOptions, AppSettings, CustomAxis, CustomResolution, ImageFormat, ModelPreset,
    ModelSelection, ProgressEvent, TargetFps, TargetResolution, UpscaleRequest, VideoCodec,
};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crate::pipeline::probe::{detect_system_caps, probe_media};
use crate::ui::VeloxApp;
use anyhow::Result;
use gpui::{
    App, AppContext, Application, Bounds, Point, Size, TitlebarOptions, WindowBounds,
    WindowOptions, px, size,
};
use mimalloc::MiMalloc;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

fn main() {
    logging::init();
    let args: Vec<String> = std::env::args().collect();

    if let Some(pos) = args.iter().position(|a| a == "--upscale")
        && let Some(input) = args.get(pos + 1)
    {
        if let Err(err) = run_cli(Path::new(input), &args) {
            let _ = writeln!(std::io::stderr(), "\n[error] {err:#}");
            std::process::exit(1);
        }
        return;
    }

    Application::new().run(|cx: &mut App| {
        let saved = AppSettings::load();
        let bounds = saved
            .window_bounds
            .filter(|b| {
                b.x.is_finite()
                    && b.y.is_finite()
                    && b.width.is_finite()
                    && b.height.is_finite()
                    && b.width >= 420.0
                    && b.height >= 560.0
                    && b.width <= 3840.0
                    && b.height <= 2160.0
            })
            .map(|b| Bounds {
                origin: Point::new(px(b.x), px(b.y)),
                size: Size::new(px(b.width), px(b.height)),
            })
            .unwrap_or_else(|| Bounds::centered(None, size(px(420.0), px(740.0)), cx));
        if let Err(err) = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Velox".into()),
                    appears_transparent: true,
                    traffic_light_position: None,
                }),
                is_resizable: true,
                window_min_size: Some(size(px(420.0), px(560.0))),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| VeloxApp::new(window, cx)),
        ) {
            let _ = writeln!(std::io::stderr(), "Failed to open Velox window: {err:#}");
            cx.quit();
            return;
        }
        cx.activate(true);
    });
}

fn run_cli(input: &Path, args: &[String]) -> Result<()> {
    let mut out = std::io::stdout();
    let caps = detect_system_caps();
    let _ = writeln!(
        out,
        "Velox CLI | GPU: {} | Video HW: {} ({} / {} / {})",
        caps.gpu_name, caps.hw_accel_label, caps.h264_encoder, caps.h265_encoder, caps.av1_encoder
    );

    let media = probe_media(input)?;
    let mut custom_resolution = CustomResolution::default();
    let resolution = if let Some(w) = arg_val(args, "--width").and_then(|s| s.parse::<u32>().ok()) {
        custom_resolution = CustomResolution {
            axis: CustomAxis::Width,
            value: w,
        };
        TargetResolution::Custom
    } else if let Some(h) = arg_val(args, "--height").and_then(|s| s.parse::<u32>().ok()) {
        custom_resolution = CustomResolution {
            axis: CustomAxis::Height,
            value: h,
        };
        TargetResolution::Custom
    } else {
        match arg_val(args, "--res").as_deref() {
            Some("1x") => TargetResolution::Scale1x,
            Some("2x") => TargetResolution::Scale2x,
            Some("1080p") => TargetResolution::P1080,
            Some("1440p") => TargetResolution::P1440,
            Some("4k") => TargetResolution::P4K,
            _ => TargetResolution::Scale4x,
        }
    };
    let image_format = match arg_val(args, "--fmt").as_deref() {
        Some("webp") => ImageFormat::WebP,
        Some("jpg" | "jpeg") => ImageFormat::Jpeg,
        _ => ImageFormat::Png,
    };
    let video_codec = match arg_val(args, "--codec").as_deref() {
        Some("h264") => VideoCodec::H264,
        Some("av1") => VideoCodec::Av1,
        _ => VideoCodec::H265,
    };
    let target_fps = match arg_val(args, "--fps").as_deref() {
        Some("60" | "60fps") => TargetFps::Fps60,
        Some("2x") => TargetFps::Double,
        _ => TargetFps::Original,
    };
    let model = match arg_val(args, "--model").as_deref() {
        Some("ultrasharp" | "sharp") => ModelSelection::Preset(ModelPreset::UltraSharpV2),
        Some("dat" | "nomos-dat") => ModelSelection::Preset(ModelPreset::NomosDat),
        Some("hat" | "hat-l" | "nomos-hat") => ModelSelection::Preset(ModelPreset::NomosHatL),
        Some("ultra") => ModelSelection::Preset(ModelPreset::UltraX4),
        Some("anime") => ModelSelection::Preset(ModelPreset::AnimeX4),
        Some("denoise" | "scunet") => ModelSelection::Preset(ModelPreset::ScuNetDenoise),
        Some(custom) if custom.ends_with(".onnx") => {
            ModelSelection::Custom(std::path::PathBuf::from(custom))
        }
        _ => ModelSelection::Preset(ModelPreset::FastV3),
    };

    let request = UpscaleRequest {
        media,
        resolution,
        custom_resolution,
        image_format,
        video_codec,
        target_fps,
        model,
        advanced: AdvancedOptions::default(),
    };
    let engine = Arc::new(UpscalerEngine::new());
    let rife = Arc::new(RifeInterpolator::new());
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = crossbeam_channel::unbounded();

    let handle = std::thread::spawn(move || {
        pipeline::run_upscale_batch(engine, rife, vec![request], caps, tx, cancel);
    });

    let mut job_error: Option<String> = None;

    while let Ok(ev) = rx.recv() {
        match ev {
            ProgressEvent::Status(s) => {
                let _ = writeln!(out, "[status] {s}");
            }
            ProgressEvent::ModelDownload { downloaded, total } => {
                if let Some(t) = total.filter(|&t| t > 0) {
                    let _ = write!(
                        out,
                        "\r[download] {:.1}% ({:.1}/{:.1} MB)",
                        (downloaded as f64 / t as f64) * 100.0,
                        downloaded as f64 / BYTES_PER_MIB,
                        t as f64 / BYTES_PER_MIB
                    );
                    let _ = out.flush();
                }
            }
            ProgressEvent::Progress {
                fraction,
                current_frame,
                total_frames,
                fps,
                elapsed_secs,
            } => {
                let _ = writeln!(
                    out,
                    "[progress] {:.1}% ({current_frame}/{total_frames}) {fps:.2} fps ({elapsed_secs:.2}s)",
                    fraction * 100.0,
                );
            }
            ProgressEvent::BatchItemStarted {
                index,
                total,
                filename,
            } => {
                let _ = writeln!(out, "[batch] ({index}/{total}) {filename}");
            }
            ProgressEvent::Finished {
                output_path,
                elapsed_secs,
                avg_fps,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "\n[done] {} in {elapsed_secs:.3}s (avg_fps: {avg_fps:?})",
                    output_path.display(),
                );
            }
            ProgressEvent::Cancelled => {
                let _ = writeln!(out, "\n[cancelled]");
            }
            ProgressEvent::Failed(e) => {
                job_error = Some(e);
            }
        }
    }

    let _ = handle.join();

    if let Some(err) = job_error {
        anyhow::bail!("{err}");
    }
    Ok(())
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.to_ascii_lowercase())
}
