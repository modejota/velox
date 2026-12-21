use crate::config::{
    ImageFormat, MediaInfo, MediaKind, ModelPreset, ProgressEvent, SystemCaps, TargetFps,
    TargetResolution, UpscaleRequest, VideoCodec,
};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crate::pipeline;
use crate::pipeline::probe::{detect_system_caps, probe_media};
use crate::ui::theme::{self, c};
use crossbeam_channel::{TryRecvError, unbounded};
use gpui::{
    Context, ExternalPaths, FontWeight, ObjectFit, PathPromptOptions, Render, SharedString, Window,
    WindowControlArea, div, img, prelude::*, px, relative,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const FONT_SANS: &str = "Space Grotesk";
const FONT_MONO: &str = "JetBrains Mono";

#[derive(Debug, Clone)]
enum JobState {
    Idle,
    Running {
        status: String,
        fraction: f32,
        fps: f64,
        current_frame: u64,
        total_frames: u64,
        elapsed_secs: f64,
    },
    Done {
        output_path: PathBuf,
        elapsed_secs: f64,
        avg_fps: Option<f64>,
    },
    Error(String),
}

pub struct VeloxApp {
    engine: Arc<UpscalerEngine>,
    rife: Arc<RifeInterpolator>,
    caps: SystemCaps,
    media: Option<MediaInfo>,
    resolution: TargetResolution,
    image_format: ImageFormat,
    video_codec: VideoCodec,
    target_fps: TargetFps,
    model: ModelPreset,
    model_menu_open: bool,
    job_state: JobState,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl VeloxApp {
    pub fn new(_window: &mut Window, _cx: &mut Context<Self>) -> Self {
        let caps = detect_system_caps();
        Self {
            engine: Arc::new(UpscalerEngine::new()),
            rife: Arc::new(RifeInterpolator::new()),
            caps,
            media: None,
            resolution: TargetResolution::Scale4x,
            image_format: ImageFormat::Png,
            video_codec: VideoCodec::H265,
            target_fps: TargetFps::Original,
            model: ModelPreset::FastV3,
            model_menu_open: false,
            job_state: JobState::Idle,
            cancel_flag: None,
        }
    }

    fn is_running(&self) -> bool {
        matches!(self.job_state, JobState::Running { .. })
    }

    fn load_path(&mut self, path: &Path, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        self.model_menu_open = false;
        match probe_media(path) {
            Ok(info) => {
                self.media = Some(info);
                self.job_state = JobState::Idle;
            }
            Err(e) => {
                self.job_state = JobState::Error(format!("{e}"));
            }
        }
        cx.notify();
    }

    fn browse_file(&mut self, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select Image or Video".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = this.update(cx, |app, cx| {
                    app.load_path(&path, cx);
                });
            }
        })
        .detach();
    }

    fn step_resolution(&mut self, delta: isize, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        let all = TargetResolution::ALL;
        if let Some(idx) = all.iter().position(|&r| r == self.resolution) {
            let next = (idx as isize + delta).clamp(0, (all.len() - 1) as isize) as usize;
            if next != idx {
                self.resolution = all[next];
                cx.notify();
            }
        }
    }

    fn handle_progress_event(&mut self, ev: ProgressEvent) -> bool {
        match ev {
            ProgressEvent::Status(msg) => {
                if let JobState::Running { ref mut status, .. } = self.job_state {
                    *status = msg;
                }
                false
            }
            ProgressEvent::ModelDownload { downloaded, total } => {
                if let JobState::Running {
                    ref mut status,
                    ref mut fraction,
                    ..
                } = self.job_state
                {
                    let mb = downloaded as f64 / (1024.0 * 1024.0);
                    if let Some(t) = total.filter(|&t| t > 0) {
                        let total_mb = t as f64 / (1024.0 * 1024.0);
                        *fraction = (downloaded as f32 / t as f32).clamp(0.0, 1.0);
                        *status = format!("Downloading model ({mb:.1} / {total_mb:.1} MB)");
                    } else {
                        *status = format!("Downloading model ({mb:.1} MB)");
                    }
                }
                false
            }
            ProgressEvent::Progress {
                fraction: f,
                current_frame: cf,
                total_frames: tf,
                fps: speed,
                elapsed_secs: el,
            } => {
                if let JobState::Running {
                    ref mut fraction,
                    ref mut current_frame,
                    ref mut total_frames,
                    ref mut fps,
                    ref mut elapsed_secs,
                    ..
                } = self.job_state
                {
                    *fraction = f;
                    *current_frame = cf;
                    *total_frames = tf;
                    *fps = speed;
                    *elapsed_secs = el;
                }
                false
            }
            ProgressEvent::Finished {
                output_path,
                elapsed_secs,
                avg_fps,
            } => {
                self.job_state = JobState::Done {
                    output_path,
                    elapsed_secs,
                    avg_fps,
                };
                self.cancel_flag = None;
                true
            }
            ProgressEvent::Cancelled => {
                self.job_state = JobState::Idle;
                self.cancel_flag = None;
                true
            }
            ProgressEvent::Failed(err) => {
                self.job_state = JobState::Error(err);
                self.cancel_flag = None;
                true
            }
        }
    }

    fn start_upscale(&mut self, cx: &mut Context<Self>) {
        let Some(media) = self.media.clone() else {
            return;
        };
        if self.is_running() {
            return;
        }

        self.model_menu_open = false;

        let request = UpscaleRequest {
            media,
            resolution: self.resolution,
            image_format: self.image_format,
            video_codec: self.video_codec,
            target_fps: self.target_fps,
            model: self.model,
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_flag = Some(Arc::clone(&cancel));
        self.job_state = JobState::Running {
            status: "Preparing GPU pipeline...".into(),
            fraction: 0.02,
            fps: 0.0,
            current_frame: 0,
            total_frames: request.media.frame_count.unwrap_or(1),
            elapsed_secs: 0.0,
        };
        cx.notify();

        let (tx, rx) = unbounded::<ProgressEvent>();
        let engine = Arc::clone(&self.engine);
        let rife = Arc::clone(&self.rife);
        let caps = self.caps.clone();

        std::thread::spawn(move || {
            pipeline::run_upscale_job(engine, rife, request, caps, tx, cancel);
        });

        cx.spawn(async move |this, cx| {
            let mut events = Vec::new();
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(50))
                    .await;

                events.clear();
                let mut disconnected = false;
                loop {
                    match rx.try_recv() {
                        Ok(ev) => events.push(ev),
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }

                if events.is_empty() {
                    if disconnected {
                        break;
                    }
                    continue;
                }

                let mut done = false;
                let update_res = this.update(cx, |app, cx| {
                    for ev in events.drain(..) {
                        done |= app.handle_progress_event(ev);
                    }
                    cx.notify();
                });

                if update_res.is_err() || done || disconnected {
                    break;
                }
            }
        })
        .detach();
    }

    fn cancel_upscale(&mut self, cx: &mut Context<Self>) {
        if let Some(ref flag) = self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
        }
        if let JobState::Running { ref mut status, .. } = self.job_state {
            *status = "Cancelling...".into();
        }
        cx.notify();
    }

    fn render_titlebar(&self) -> impl IntoElement {
        div()
            .h(px(44.0))
            .w_full()
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_between()
            .pl(px(24.0))
            .pr(px(8.0))
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .items_center()
                    .window_control_area(WindowControlArea::Drag)
                    .font_family(FONT_MONO)
                    .text_size(px(12.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(c(theme::INK))
                    .child("V E L O X"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .child(
                        div()
                            .id("win-minimize-btn")
                            .w(px(44.0))
                            .h(px(36.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(c(theme::MUTED))
                            .hover(|s| s.bg(c(theme::SURFACE_BG)).text_color(c(theme::INK)))
                            .on_click(|_, window, _| {
                                window.minimize_window();
                            })
                            .child(div().w(px(10.0)).h(px(1.5)).bg(c(theme::MUTED))),
                    )
                    .child(
                        div()
                            .id("win-close-btn")
                            .w(px(44.0))
                            .h(px(36.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .font_family(FONT_SANS)
                            .text_size(px(16.0))
                            .text_color(c(theme::MUTED))
                            .hover(|s| s.bg(c(theme::SURFACE_BG)).text_color(c(theme::INK)))
                            .on_click(|_, window, _| {
                                window.remove_window();
                            })
                            .child("×"),
                    ),
            )
    }

    fn render_drop_zone(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let is_running = self.is_running();

        if let Some(ref media) = self.media {
            let is_video = media.kind == MediaKind::Video;
            let (out_w, out_h) = self
                .resolution
                .compute_dims(media.width, media.height, is_video);

            let ext_label = media
                .path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_uppercase)
                .unwrap_or_else(|| if is_video { "VIDEO".into() } else { "IMAGE".into() });
            let kind_overline = if is_video {
                match media.duration_secs {
                    Some(d) => format!("VIDEO · {ext_label} · {d:.1}S"),
                    None => format!("VIDEO · {ext_label}"),
                }
            } else {
                format!("IMAGE · {ext_label}")
            };

            let (row2_label, row2_left, row2_right) = if is_video {
                let src_fps = media.fps.unwrap_or(30.0);
                let out_fps = self
                    .target_fps
                    .resolve_output_fps(src_fps)
                    .unwrap_or(src_fps);
                (
                    "Frame rate",
                    format!("{src_fps:.0} fps"),
                    format!("{out_fps:.0} fps"),
                )
            } else {
                let in_mp = (f64::from(media.width) * f64::from(media.height)) / 1_000_000.0;
                let out_mp = (f64::from(out_w) * f64::from(out_h)) / 1_000_000.0;
                (
                    "Pixels",
                    format!("{in_mp:.1} MP"),
                    format!("{out_mp:.1} MP"),
                )
            };

            let thumb_element = if let Some(ref thumb) = media.thumbnail_path {
                div()
                    .w(px(52.0))
                    .h(px(52.0))
                    .flex_shrink_0()
                    .rounded(px(3.0))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(theme::INK))
                    .bg(c(theme::PAPER_BG))
                    .child(
                        img(thumb.clone())
                            .w_full()
                            .h_full()
                            .object_fit(ObjectFit::Cover),
                    )
                    .into_any_element()
            } else {
                div()
                    .w(px(52.0))
                    .h(px(52.0))
                    .flex_shrink_0()
                    .rounded(px(3.0))
                    .border_1()
                    .border_color(c(theme::INK))
                    .bg(c(theme::PAPER_BG))
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(c(theme::MUTED))
                    .child(if is_video { "VID" } else { "IMG" })
                    .into_any_element()
            };

            div()
                .id("loaded-media-card")
                .relative()
                .w_full()
                .h(px(172.0))
                .flex_shrink_0()
                .bg(c(theme::SURFACE_BG))
                .rounded(px(4.0))
                .pt(px(22.0))
                .pb(px(18.0))
                .pl(px(26.0))
                .pr(px(12.0))
                .flex()
                .flex_col()
                .justify_between()
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                    if let Some(p) = paths.paths().first() {
                        this.load_path(p, cx);
                    }
                }))
                .drag_over::<ExternalPaths>(|style, _, _, _| style.bg(c(theme::SURFACE_HOVER)))
                .child(corner_tl())
                .child(corner_bl())
                .child(corner_br())
                // Header: Live Thumbnail + File info + Remove button
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(14.0))
                        .w_full()
                        .child(thumb_element)
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .font_family(FONT_MONO)
                                        .text_size(px(10.0))
                                        .text_color(c(theme::MUTED))
                                        .child(kind_overline),
                                )
                                .child(
                                    div()
                                        .text_size(px(17.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(c(theme::INK))
                                        .truncate()
                                        .child(media.filename().into_owned()),
                                ),
                        )
                        .when(!is_running, |d| {
                            d.child(
                                div()
                                    .id("clear-media-btn")
                                    .w(px(38.0))
                                    .h(px(38.0))
                                    .flex_shrink_0()
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(16.0))
                                    .text_color(c(theme::MUTED))
                                    .hover(|s| {
                                        s.bg(c(theme::SURFACE_HOVER)).text_color(c(theme::INK))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.media = None;
                                        this.model_menu_open = false;
                                        this.job_state = JobState::Idle;
                                        cx.notify();
                                    }))
                                    .child("×"),
                            )
                        }),
                )
                // 2-row spec table (File size omitted as requested)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .mr(px(12.0))
                        .border_t_1()
                        .border_color(c(theme::INK))
                        .font_family(FONT_MONO)
                        .text_size(px(11.0))
                        .text_color(c(theme::INK))
                        .child(spec_row(
                            "Resolution",
                            format!("{} × {}", media.width, media.height),
                            format!("{out_w} × {out_h}"),
                            true,
                        ))
                        .child(spec_row(row2_label, row2_left, row2_right, false)),
                )
                .into_any_element()
        } else {
            div()
                .id("empty-drop-zone")
                .relative()
                .w_full()
                .h(px(208.0))
                .flex_shrink_0()
                .bg(c(theme::SURFACE_BG))
                .rounded(px(4.0))
                .cursor_pointer()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(10.0))
                .hover(|s| s.bg(c(theme::SURFACE_HOVER)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.browse_file(cx);
                }))
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                    if let Some(p) = paths.paths().first() {
                        this.load_path(p, cx);
                    }
                }))
                .drag_over::<ExternalPaths>(|style, _, _, _| style.bg(c(theme::SURFACE_HOVER)))
                .child(corner_tl())
                .child(corner_tr())
                .child(corner_bl())
                .child(corner_br())
                .child(
                    div()
                        .text_size(px(24.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(theme::INK))
                        .child("Drop a file"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(11.0))
                        .text_color(c(theme::MUTED))
                        .child("IMAGE OR VIDEO · CLICK TO BROWSE"),
                )
                .into_any_element()
        }
    }

    fn render_controls(&self, media: &MediaInfo, cx: &mut Context<Self>) -> impl IntoElement {
        let is_video = media.kind == MediaKind::Video;
        let is_running = self.is_running();
        let (out_w, out_h) = self
            .resolution
            .compute_dims(media.width, media.height, is_video);

        let scale_idx = TargetResolution::ALL
            .iter()
            .position(|&r| r == self.resolution)
            .unwrap_or(2);
        let can_step_down = !is_running && scale_idx > 0;
        let can_step_up = !is_running && scale_idx + 1 < TargetResolution::ALL.len();

        let dial_text = self.resolution.label().to_ascii_uppercase();
        let dial_font_size = match self.resolution {
            TargetResolution::Scale1x
            | TargetResolution::Scale2x
            | TargetResolution::Scale4x
            | TargetResolution::P4K => 78.0,
            TargetResolution::P1080 | TargetResolution::P1440 => 54.0,
        };

        div()
            .flex()
            .flex_col()
            .w_full()
            // 01 SCALE — Dial section
            .child(
                div()
                    .flex()
                    .flex_col()
                    .mt(px(16.0))
                    .pb(px(8.0))
                    .border_b_1()
                    .border_color(c(theme::HAIRLINE))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .font_family(FONT_MONO)
                            .text_size(px(11.0))
                            .child(div().text_color(c(theme::MUTED)).child("01 SCALE"))
                            .child(
                                div()
                                    .text_color(c(theme::INK))
                                    .child(format!("{out_w} × {out_h}")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .mt(px(2.0))
                            .h(px(90.0))
                            .child(
                                div()
                                    .id("scale-prev-btn")
                                    .w(px(44.0))
                                    .h(px(44.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(c(theme::HAIRLINE))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(20.0))
                                    .text_color(if can_step_down {
                                        c(theme::INK)
                                    } else {
                                        c(theme::TICK_INACTIVE)
                                    })
                                    .when(can_step_down, |d| {
                                        d.cursor_pointer()
                                            .hover(|s| {
                                                s.bg(c(theme::SURFACE_BG))
                                                    .border_color(c(theme::INK))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.step_resolution(-1, cx);
                                            }))
                                    })
                                    .child("‹"),
                            )
                            .child(
                                div()
                                    .text_size(px(dial_font_size))
                                    .font_weight(FontWeight::LIGHT)
                                    .text_color(c(theme::INK))
                                    .child(dial_text),
                            )
                            .child(
                                div()
                                    .id("scale-next-btn")
                                    .w(px(44.0))
                                    .h(px(44.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(c(theme::HAIRLINE))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(20.0))
                                    .text_color(if can_step_up {
                                        c(theme::INK)
                                    } else {
                                        c(theme::TICK_INACTIVE)
                                    })
                                    .when(can_step_up, |d| {
                                        d.cursor_pointer()
                                            .hover(|s| {
                                                s.bg(c(theme::SURFACE_BG))
                                                    .border_color(c(theme::INK))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.step_resolution(1, cx);
                                            }))
                                    })
                                    .child("›"),
                            ),
                    )
                    // 6-tick scale selector (1×, 2×, 4×, 1080P, 1440P, 4K)
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .mt(px(6.0))
                            .font_family(FONT_MONO)
                            .children(TargetResolution::ALL.into_iter().map(|res| {
                                let active = self.resolution == res;
                                let label = res.label().to_ascii_uppercase();
                                div()
                                    .id(SharedString::from(format!("tick-{label}")))
                                    .flex_1()
                                    .h(px(32.0))
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(px(5.0))
                                    .text_size(px(10.5))
                                    .font_weight(if active {
                                        FontWeight::MEDIUM
                                    } else {
                                        FontWeight::NORMAL
                                    })
                                    .text_color(if active {
                                        c(theme::INK)
                                    } else {
                                        c(theme::MUTED)
                                    })
                                    .when(!is_running, |d| {
                                        d.cursor_pointer()
                                            .hover(|s| s.text_color(c(theme::INK)))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if !this.is_running() {
                                                    this.resolution = res;
                                                    cx.notify();
                                                }
                                            }))
                                    })
                                    .child(div().w(px(1.5)).h(px(8.0)).bg(if active {
                                        c(theme::INK)
                                    } else {
                                        c(theme::TICK_INACTIVE)
                                    }))
                                    .child(label)
                            })),
                    ),
            )
            // 02 FORMAT (Image) or 02 ENCODER (Video)
            .child(
                div()
                    .h(px(50.0))
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(c(theme::HAIRLINE))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(11.0))
                            .text_color(c(theme::MUTED))
                            .child(if is_video { "02 ENCODER" } else { "02 FORMAT" }),
                    )
                    .child(if is_video {
                        div()
                            .flex()
                            .gap(px(2.0))
                            .font_family(FONT_MONO)
                            .children(VideoCodec::ALL.into_iter().map(|codec| {
                                let active = self.video_codec == codec;
                                segment_chip(
                                    SharedString::from(format!("codec-{}", codec.label())),
                                    codec.label(),
                                    active,
                                    is_running,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        if !this.is_running() {
                                            this.video_codec = codec;
                                            cx.notify();
                                        }
                                    },
                                ))
                            }))
                            .into_any_element()
                    } else {
                        div()
                            .flex()
                            .gap(px(2.0))
                            .font_family(FONT_MONO)
                            .children(ImageFormat::ALL.into_iter().map(|fmt| {
                                let active = self.image_format == fmt;
                                let label = fmt.label().to_ascii_uppercase();
                                segment_chip(
                                    SharedString::from(format!("fmt-{label}")),
                                    label,
                                    active,
                                    is_running,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        if !this.is_running() {
                                            this.image_format = fmt;
                                            cx.notify();
                                        }
                                    },
                                ))
                            }))
                            .into_any_element()
                    }),
            )
            // 03 MODEL selector (7 open-weight local ONNX models)
            .child(
                div()
                    .relative()
                    .h(px(50.0))
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(c(theme::HAIRLINE))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(11.0))
                            .text_color(c(theme::MUTED))
                            .child("03 MODEL"),
                    )
                    .child(
                        div()
                            .id("model-select-btn")
                            .h(px(32.0))
                            .min_w(px(184.0))
                            .pl(px(12.0))
                            .pr(px(10.0))
                            .border_1()
                            .border_color(c(theme::INK))
                            .rounded(px(4.0))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(10.0))
                            .font_family(FONT_MONO)
                            .text_size(px(11.5))
                            .text_color(c(theme::INK))
                            .when(!is_running, |d| {
                                d.cursor_pointer()
                                    .hover(|s| s.bg(c(theme::SURFACE_BG)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.model_menu_open = !this.model_menu_open;
                                        cx.notify();
                                    }))
                            })
                            .child(self.model.label().to_ascii_uppercase())
                            .child(if self.model_menu_open { "▴" } else { "▾" }),
                    )
                    .when(self.model_menu_open && !is_running, |d| {
                        d.child(
                            div()
                                .absolute()
                                .right(px(0.0))
                                .bottom(px(44.0))
                                .w(px(252.0))
                                .bg(c(theme::PAPER_BG))
                                .border_1()
                                .border_color(c(theme::INK))
                                .rounded(px(4.0))
                                .p(px(4.0))
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .children(ModelPreset::ALL.into_iter().map(|preset| {
                                    let active = self.model == preset;
                                    let label = preset.label().to_ascii_uppercase();
                                    div()
                                        .id(SharedString::from(format!("model-opt-{label}")))
                                        .h(px(30.0))
                                        .px(px(10.0))
                                        .rounded(px(3.0))
                                        .cursor_pointer()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .font_family(FONT_MONO)
                                        .bg(if active {
                                            c(theme::INK)
                                        } else {
                                            c(theme::PAPER_BG)
                                        })
                                        .text_color(if active {
                                            c(theme::PAPER_BG)
                                        } else {
                                            c(theme::INK)
                                        })
                                        .when(!active, |item| {
                                            item.hover(|s| s.bg(c(theme::SURFACE_BG)))
                                        })
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.model = preset;
                                            this.model_menu_open = false;
                                            cx.notify();
                                        }))
                                        .child(div().text_size(px(11.0)).child(label))
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .text_color(if active {
                                                    c(theme::SURFACE_BG)
                                                } else {
                                                    c(theme::MUTED)
                                                })
                                                .child(preset.tag()),
                                        )
                                })),
                        )
                    }),
            )
            // 04 FRAME RATE (Video only — RIFE v4.25 GPU interpolation)
            .when(is_video, |d| {
                d.child(
                    div()
                        .h(px(50.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_between()
                        .border_b_1()
                        .border_color(c(theme::HAIRLINE))
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(11.0))
                                .text_color(c(theme::MUTED))
                                .child("04 INTERPOLATE"),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(2.0))
                                .font_family(FONT_MONO)
                                .children(TargetFps::ALL.into_iter().map(|fps_opt| {
                                    let active = self.target_fps == fps_opt;
                                    segment_chip(
                                        SharedString::from(format!("fps-{}", fps_opt.label())),
                                        fps_opt.label(),
                                        active,
                                        is_running,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, _, cx| {
                                            if !this.is_running() {
                                                this.target_fps = fps_opt;
                                                cx.notify();
                                            }
                                        },
                                    ))
                                })),
                        ),
                )
            })
    }

    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let status_block = match &self.job_state {
            JobState::Idle => div().into_any_element(),
            JobState::Running {
                status,
                fraction,
                fps,
                current_frame,
                total_frames,
                elapsed_secs,
            } => {
                let pct = (*fraction * 100.0).clamp(0.0, 100.0);
                let telemetry = if *fps > 0.1 {
                    format!("{pct:.0}% · {current_frame}/{total_frames} · {fps:.1} fps")
                } else {
                    format!("{pct:.0}% · {elapsed_secs:.1}s")
                };

                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .font_family(FONT_MONO)
                            .text_size(px(10.5))
                            .child(
                                div()
                                    .text_color(c(theme::MUTED))
                                    .truncate()
                                    .child(status.clone()),
                            )
                            .child(div().text_color(c(theme::INK)).child(telemetry)),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(3.0))
                            .bg(c(theme::HAIRLINE))
                            .child(
                                div()
                                    .h_full()
                                    .w(relative(fraction.clamp(0.02, 1.0)))
                                    .bg(c(theme::INK)),
                            ),
                    )
                    .into_any_element()
            }
            JobState::Done {
                output_path,
                elapsed_secs,
                avg_fps,
            } => {
                let summary = match avg_fps {
                    Some(f) => format!("DONE · {elapsed_secs:.2}s · {f:.1} FPS"),
                    None => format!("DONE · {:.0} MS", elapsed_secs * 1000.0),
                };
                let reveal_path = output_path.clone();

                div()
                    .w_full()
                    .px(px(12.0))
                    .py(px(8.0))
                    .rounded(px(4.0))
                    .bg(c(theme::SUCCESS_BG))
                    .border_1()
                    .border_color(c(theme::SUCCESS))
                    .flex()
                    .items_center()
                    .justify_between()
                    .font_family(FONT_MONO)
                    .child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(c(theme::SUCCESS))
                            .child(summary),
                    )
                    .child(
                        div()
                            .id("reveal-output-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .bg(c(theme::INK))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(theme::PAPER_BG))
                            .hover(|s| s.bg(c(theme::INK_HOVER)))
                            .on_click(move |_, _, cx| {
                                cx.reveal_path(&reveal_path);
                            })
                            .child("SHOW FILE"),
                    )
                    .into_any_element()
            }
            JobState::Error(err) => div()
                .w_full()
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(4.0))
                .bg(c(theme::DANGER_BG))
                .border_1()
                .border_color(c(theme::DANGER))
                .font_family(FONT_MONO)
                .text_size(px(11.0))
                .text_color(c(theme::DANGER))
                .child(err.clone())
                .into_any_element(),
        };

        let cta = if self.is_running() {
            div()
                .id("cancel-btn")
                .w_full()
                .h(px(52.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .bg(c(theme::SURFACE_BG))
                .border_1()
                .border_color(c(theme::INK))
                .px(px(20.0))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_between()
                .hover(|s| s.bg(c(theme::DANGER_BG)).border_color(c(theme::DANGER)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.cancel_upscale(cx);
                }))
                .child(
                    div()
                        .text_size(px(15.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(theme::INK))
                        .child("Cancel"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(18.0))
                        .text_color(c(theme::MUTED))
                        .child("×"),
                )
        } else if self.media.is_some() {
            div()
                .id("enhance-btn")
                .w_full()
                .h(px(52.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .bg(c(theme::INK))
                .px(px(20.0))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_between()
                .hover(|s| s.bg(c(theme::INK_HOVER)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.start_upscale(cx);
                }))
                .child(
                    div()
                        .text_size(px(15.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(theme::PAPER_BG))
                        .child("Enhance"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(24.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(theme::PAPER_BG))
                        .child("→"),
                )
        } else {
            div()
                .id("enhance-disabled-btn")
                .w_full()
                .h(px(52.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .bg(c(theme::DISABLED_BG))
                .px(px(20.0))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(15.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(theme::MUTED))
                        .child("Enhance"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(22.0))
                        .text_color(c(theme::MUTED))
                        .child("→"),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap(px(10.0))
            .w_full()
            .child(status_block)
            .child(cta)
    }
}

impl Render for VeloxApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let media_snapshot = self.media.clone();

        div()
            .size_full()
            .bg(c(theme::PAPER_BG))
            .text_color(c(theme::INK))
            .font_family(FONT_SANS)
            .border_1()
            .border_color(c(theme::HAIRLINE))
            .flex()
            .flex_col()
            .overflow_hidden()
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                if let Some(p) = paths.paths().first() {
                    this.load_path(p, cx);
                }
            }))
            .child(self.render_titlebar())
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .flex()
                    .flex_col()
                    .pt(px(4.0))
                    .px(px(24.0))
                    .pb(px(24.0))
                    .child(self.render_drop_zone(cx))
                    .when_some(media_snapshot, |d, media| {
                        d.child(self.render_controls(&media, cx))
                    })
                    .child(div().flex_1().min_h(px(12.0)))
                    .child(self.render_footer(cx)),
            )
    }
}

fn corner_tl() -> impl IntoElement {
    div()
        .absolute()
        .top(px(12.0))
        .left(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_t(px(1.5))
        .border_l(px(1.5))
        .border_color(c(theme::INK))
}

fn corner_tr() -> impl IntoElement {
    div()
        .absolute()
        .top(px(12.0))
        .right(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_t(px(1.5))
        .border_r(px(1.5))
        .border_color(c(theme::INK))
}

fn corner_bl() -> impl IntoElement {
    div()
        .absolute()
        .bottom(px(12.0))
        .left(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_b(px(1.5))
        .border_l(px(1.5))
        .border_color(c(theme::INK))
}

fn corner_br() -> impl IntoElement {
    div()
        .absolute()
        .bottom(px(12.0))
        .right(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_b(px(1.5))
        .border_r(px(1.5))
        .border_color(c(theme::INK))
}

fn spec_row(
    label: &'static str,
    left: String,
    right: String,
    bottom_border: bool,
) -> impl IntoElement {
    div()
        .h(px(28.0))
        .w_full()
        .flex()
        .items_center()
        .when(bottom_border, |d| {
            d.border_b_1().border_color(c(theme::HAIRLINE))
        })
        .child(
            div()
                .w(px(84.0))
                .flex_shrink_0()
                .text_color(c(theme::MUTED))
                .child(label),
        )
        .child(
            div()
                .flex_1()
                .flex()
                .justify_end()
                .text_color(c(theme::MUTED))
                .child(left),
        )
        .child(
            div()
                .w(px(26.0))
                .flex_shrink_0()
                .flex()
                .justify_center()
                .text_color(c(theme::MUTED))
                .child("→"),
        )
        .child(
            div()
                .flex_1()
                .flex()
                .justify_end()
                .font_weight(FontWeight::MEDIUM)
                .text_color(c(theme::INK))
                .child(right),
        )
}

fn segment_chip(
    id: SharedString,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .h(px(28.0))
        .px(px(8.0))
        .rounded(px(4.0))
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(11.5))
        .bg(if active {
            c(theme::INK)
        } else {
            c(theme::PAPER_BG)
        })
        .text_color(if active {
            c(theme::PAPER_BG)
        } else {
            c(theme::MUTED)
        })
        .when(!disabled, |d| {
            d.cursor_pointer().when(!active, |inactive| {
                inactive.hover(|s| s.bg(c(theme::SURFACE_BG)).text_color(c(theme::INK)))
            })
        })
        .child(label.into())
}
