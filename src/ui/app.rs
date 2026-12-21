use crate::config::{
    AdvancedOptions, AppSettings, AudioMode, ImageFormat, MediaInfo, MediaKind, ModelPreset,
    ModelSelection, ProgressEvent, QualityPreset, ResourceIntensity, SystemCaps, TargetFps,
    TargetResolution, ThemeMode, TileSizeOption, UpscaleRequest, VideoCodec,
};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crate::models::{
    cached_models_summary, discover_custom_models, install_custom_model, is_model_cached,
    models_dir,
};
use crate::pipeline;
use crate::pipeline::probe::{detect_system_caps, probe_media};
use crate::ui::theme::{Palette, c};
use crossbeam_channel::{TryRecvError, unbounded};
use gpui::{
    Context, ExternalPaths, FocusHandle, FontWeight, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, ObjectFit, PathPromptOptions, Render, SharedString, Window, WindowControlArea,
    div, img, prelude::*, px, relative,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const FONT_SANS: &str = "Space Grotesk";
const FONT_MONO: &str = "JetBrains Mono";
const COMPARE_VIEW_WIDTH: f32 = 372.0;
const COMPARE_VIEW_LEFT_OFFSET: f32 = 24.0;

#[derive(Debug, Clone)]
enum JobState {
    Idle,
    Notice(String),
    Running {
        status: String,
        batch_label: Option<String>,
        fraction: f32,
        fps: f64,
        current_frame: u64,
        total_frames: u64,
        elapsed_secs: f64,
    },
    Done {
        source_path: Option<PathBuf>,
        output_path: PathBuf,
        is_single_image: bool,
        elapsed_secs: f64,
        avg_fps: Option<f64>,
        completed_count: usize,
    },
    Error(String),
}

pub struct VeloxApp {
    focus_handle: FocusHandle,
    engine: Arc<UpscalerEngine>,
    rife: Arc<RifeInterpolator>,
    caps: SystemCaps,
    theme: ThemeMode,
    queue: Vec<MediaInfo>,
    custom_models: Vec<PathBuf>,
    resolution: TargetResolution,
    image_format: ImageFormat,
    video_codec: VideoCodec,
    target_fps: TargetFps,
    model: ModelSelection,
    advanced: AdvancedOptions,
    model_menu_open: bool,
    model_info_open: bool,
    advanced_open: bool,
    compare_open: bool,
    compare_split: f32,
    job_state: JobState,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl VeloxApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let caps = detect_system_caps();
        let saved = AppSettings::load();
        let custom_models = discover_custom_models();
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle);

        Self {
            focus_handle,
            engine: Arc::new(UpscalerEngine::new()),
            rife: Arc::new(RifeInterpolator::new()),
            caps,
            theme: saved.theme,
            queue: Vec::new(),
            custom_models,
            resolution: saved.resolution,
            image_format: saved.image_format,
            video_codec: saved.video_codec,
            target_fps: saved.target_fps,
            model: saved.model,
            advanced: saved.advanced,
            model_menu_open: false,
            model_info_open: false,
            advanced_open: false,
            compare_open: false,
            compare_split: 0.5,
            job_state: JobState::Idle,
            cancel_flag: None,
        }
    }

    fn palette(&self) -> Palette {
        Palette::for_mode(self.theme)
    }

    fn persist_settings(&self) {
        let settings = AppSettings {
            theme: self.theme,
            resolution: self.resolution,
            image_format: self.image_format,
            video_codec: self.video_codec,
            target_fps: self.target_fps,
            model: self.model.clone(),
            advanced: self.advanced.clone(),
        };
        settings.save();
    }

    fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        self.theme = self.theme.toggle();
        self.persist_settings();
        cx.notify();
    }

    fn is_running(&self) -> bool {
        matches!(self.job_state, JobState::Running { .. })
    }

    fn primary_media(&self) -> Option<&MediaInfo> {
        self.queue.first()
    }

    fn load_paths(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        if self.is_running() || paths.is_empty() {
            return;
        }
        self.model_menu_open = false;
        self.model_info_open = false;
        self.compare_open = false;

        // Check if the user dropped custom `.onnx` model file(s)
        let mut installed_model: Option<PathBuf> = None;
        let mut media_paths = Vec::new();
        for p in paths {
            let is_onnx = p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
            if is_onnx {
                match install_custom_model(p) {
                    Ok(dest) => installed_model = Some(dest),
                    Err(e) => {
                        self.job_state = JobState::Error(format!("{e}"));
                        cx.notify();
                        return;
                    }
                }
            } else {
                media_paths.push(p);
            }
        }

        if let Some(dest) = installed_model {
            self.custom_models = discover_custom_models();
            self.model = ModelSelection::Custom(dest.clone());
            self.persist_settings();
            if media_paths.is_empty() {
                let name = dest
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("custom.onnx");
                self.job_state = JobState::Notice(format!("INSTALLED CUSTOM MODEL · {name}"));
                cx.notify();
                return;
            }
        }

        let mut loaded = Vec::with_capacity(media_paths.len());
        let mut last_err = None;
        for p in media_paths {
            match probe_media(p) {
                Ok(info) => loaded.push(info),
                Err(e) => last_err = Some(e),
            }
        }

        if loaded.is_empty() {
            if let Some(e) = last_err {
                self.job_state = JobState::Error(format!("{e}"));
            }
        } else {
            self.queue = loaded;
            self.job_state = JobState::Idle;
        }
        cx.notify();
    }

    fn browse_files(&mut self, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Select Images, Videos, or Custom .onnx Models".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await
                && !paths.is_empty()
            {
                let _ = this.update(cx, |app, cx| {
                    app.load_paths(&paths, cx);
                });
            }
        })
        .detach();
    }

    fn browse_output_dir(&mut self, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select Output Folder".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await
                && let Some(dir) = paths.into_iter().next()
            {
                let _ = this.update(cx, |app, cx| {
                    app.advanced.output_dir = Some(dir);
                    app.persist_settings();
                    cx.notify();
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
                self.persist_settings();
                cx.notify();
            }
        }
    }

    fn handle_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        match key {
            "escape" => {
                if self.compare_open {
                    self.compare_open = false;
                    cx.notify();
                } else if self.model_menu_open || self.model_info_open {
                    self.model_menu_open = false;
                    self.model_info_open = false;
                    cx.notify();
                } else if self.is_running() {
                    self.cancel_upscale(cx);
                }
            }
            "enter" => {
                if !self.compare_open && !self.is_running() && !self.queue.is_empty() {
                    self.start_upscale(cx);
                }
            }
            "left" => {
                if self.compare_open {
                    self.compare_split = (self.compare_split - 0.05).clamp(0.05, 0.95);
                    cx.notify();
                } else if !self.queue.is_empty() {
                    self.step_resolution(-1, cx);
                }
            }
            "right" => {
                if self.compare_open {
                    self.compare_split = (self.compare_split + 0.05).clamp(0.05, 0.95);
                    cx.notify();
                } else if !self.queue.is_empty() {
                    self.step_resolution(1, cx);
                }
            }
            "t" => {
                self.toggle_theme(cx);
            }
            _ => {}
        }
    }

    fn update_compare_split(&mut self, window_x: f32, cx: &mut Context<Self>) {
        let ratio = ((window_x - COMPARE_VIEW_LEFT_OFFSET) / COMPARE_VIEW_WIDTH).clamp(0.04, 0.96);
        self.compare_split = ratio;
        cx.notify();
    }

    fn handle_progress_event(&mut self, ev: ProgressEvent) -> bool {
        match ev {
            ProgressEvent::BatchItemStarted {
                index,
                total,
                filename,
            } => {
                if let JobState::Running {
                    ref mut batch_label,
                    ref mut status,
                    ref mut fraction,
                    ..
                } = self.job_state
                {
                    *batch_label = Some(format!("[{index}/{total}] {filename}"));
                    *status = format!("[{index}/{total}] {filename}");
                    *fraction = 0.02;
                }
                false
            }
            ProgressEvent::Status(msg) => {
                if let JobState::Running {
                    ref mut status,
                    ref batch_label,
                    ..
                } = self.job_state
                {
                    *status = match batch_label {
                        Some(prefix) => format!("{prefix} · {msg}"),
                        None => msg,
                    };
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
                completed_count,
            } => {
                let single_img = self.queue.len() == 1
                    && self
                        .queue
                        .first()
                        .is_some_and(|m| m.kind == MediaKind::Image);
                let source_path = self.queue.first().map(|m| m.path.clone());
                self.job_state = JobState::Done {
                    source_path,
                    output_path,
                    is_single_image: single_img,
                    elapsed_secs,
                    avg_fps,
                    completed_count,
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
        if self.queue.is_empty() || self.is_running() {
            return;
        }

        self.model_menu_open = false;
        self.model_info_open = false;
        self.compare_open = false;

        let requests: Vec<UpscaleRequest> = self
            .queue
            .iter()
            .cloned()
            .map(|media| UpscaleRequest {
                media,
                resolution: self.resolution,
                image_format: self.image_format,
                video_codec: self.video_codec,
                target_fps: self.target_fps,
                model: self.model.clone(),
                advanced: self.advanced.clone(),
            })
            .collect();

        let first_frames = requests
            .first()
            .and_then(|r| r.media.frame_count)
            .unwrap_or(1);

        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_flag = Some(Arc::clone(&cancel));
        self.job_state = JobState::Running {
            status: "Preparing GPU pipeline...".into(),
            batch_label: None,
            fraction: 0.02,
            fps: 0.0,
            current_frame: 0,
            total_frames: first_frames,
            elapsed_secs: 0.0,
        };
        cx.notify();

        let (tx, rx) = unbounded::<ProgressEvent>();
        let engine = Arc::clone(&self.engine);
        let rife = Arc::clone(&self.rife);
        let caps = self.caps.clone();

        std::thread::spawn(move || {
            pipeline::run_upscale_batch(engine, rife, requests, caps, tx, cancel);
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

    fn render_titlebar(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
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
                    .text_color(c(p.ink))
                    .child("V E L O X"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(2.0))
                    // Paper / Obsidian theme toggle
                    .child(
                        div()
                            .id("theme-toggle-btn")
                            .h(px(26.0))
                            .px(px(8.0))
                            .mr(px(4.0))
                            .rounded(px(4.0))
                            .border_1()
                            .border_color(c(p.hairline))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .font_family(FONT_MONO)
                            .text_size(px(9.5))
                            .text_color(c(p.muted))
                            .hover(|s| {
                                s.bg(c(p.surface_bg))
                                    .border_color(c(p.ink))
                                    .text_color(c(p.ink))
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_theme(cx);
                            }))
                            .child(self.theme.label()),
                    )
                    .child(
                        div()
                            .id("win-minimize-btn")
                            .w(px(40.0))
                            .h(px(36.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(c(p.muted))
                            .hover(|s| s.bg(c(p.surface_bg)).text_color(c(p.ink)))
                            .on_click(|_, window, _| {
                                window.minimize_window();
                            })
                            .child(div().w(px(10.0)).h(px(1.5)).bg(c(p.muted))),
                    )
                    .child(
                        div()
                            .id("win-close-btn")
                            .w(px(40.0))
                            .h(px(36.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .font_family(FONT_SANS)
                            .text_size(px(16.0))
                            .text_color(c(p.muted))
                            .hover(|s| s.bg(c(p.surface_bg)).text_color(c(p.ink)))
                            .on_click(|_, window, _| {
                                window.remove_window();
                            })
                            .child("×"),
                    ),
            )
    }

    fn render_compare_overlay(
        &self,
        p: Palette,
        before_path: &Path,
        after_path: &Path,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let split = self.compare_split;
        let pct = (split * 100.0).round() as u32;
        let before_width = COMPARE_VIEW_WIDTH * split;

        div()
            .flex_1()
            .w_full()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .pt(px(4.0))
            .px(px(24.0))
            .pb(px(20.0))
            // Header bar
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .font_family(FONT_MONO)
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(c(p.muted))
                            .child(format!("BEFORE / AFTER · {pct}%")),
                    )
                    .child(
                        div()
                            .id("close-compare-btn")
                            .px(px(10.0))
                            .py(px(4.0))
                            .rounded(px(4.0))
                            .border_1()
                            .border_color(c(p.ink))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(p.ink))
                            .hover(|s| s.bg(c(p.surface_bg)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.compare_open = false;
                                cx.notify();
                            }))
                            .child("CLOSE (ESC)"),
                    ),
            )
            // Interactive split-slider viewport
            .child(
                div()
                    .id("compare-viewport")
                    .relative()
                    .w(px(COMPARE_VIEW_WIDTH))
                    .flex_1()
                    .rounded(px(4.0))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(p.ink))
                    .bg(c(p.surface_bg))
                    .cursor_ew_resize()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, ev: &MouseDownEvent, _window, cx| {
                            let x: f32 = ev.position.x.into();
                            this.update_compare_split(x, cx);
                        }),
                    )
                    .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _window, cx| {
                        if ev.pressed_button == Some(MouseButton::Left) {
                            let x: f32 = ev.position.x.into();
                            this.update_compare_split(x, cx);
                        }
                    }))
                    // Base layer: AFTER (Enhanced) full width
                    .child(
                        img(after_path.to_path_buf())
                            .w(px(COMPARE_VIEW_WIDTH))
                            .h_full()
                            .object_fit(ObjectFit::Contain),
                    )
                    // Clipped left layer: BEFORE (Original)
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left_0()
                            .bottom_0()
                            .w(px(before_width))
                            .overflow_hidden()
                            .bg(c(p.surface_bg))
                            .child(
                                img(before_path.to_path_buf())
                                    .w(px(COMPARE_VIEW_WIDTH))
                                    .h_full()
                                    .object_fit(ObjectFit::Contain),
                            ),
                    )
                    // Vertical split divider handle
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px(before_width - 1.0))
                            .w(px(2.0))
                            .bg(c(p.ink))
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                div()
                                    .w(px(22.0))
                                    .h(px(34.0))
                                    .rounded(px(4.0))
                                    .bg(c(p.ink))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .font_family(FONT_MONO)
                                    .text_size(px(11.0))
                                    .text_color(c(p.paper_bg))
                                    .child("↔"),
                            ),
                    )
                    // Corner BEFORE / AFTER tags
                    .child(
                        div()
                            .absolute()
                            .top(px(10.0))
                            .left(px(10.0))
                            .px(px(7.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .bg(c(p.paper_bg))
                            .border_1()
                            .border_color(c(p.ink))
                            .font_family(FONT_MONO)
                            .text_size(px(9.5))
                            .text_color(c(p.ink))
                            .child("BEFORE"),
                    )
                    .child(
                        div()
                            .absolute()
                            .top(px(10.0))
                            .right(px(10.0))
                            .px(px(7.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .bg(c(p.ink))
                            .font_family(FONT_MONO)
                            .text_size(px(9.5))
                            .text_color(c(p.paper_bg))
                            .child("AFTER"),
                    ),
            )
            // Hint bar
            .child(
                div()
                    .w_full()
                    .flex()
                    .justify_center()
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(c(p.muted))
                    .child("DRAG OR USE ← / → KEYS TO SCRUB"),
            )
    }

    fn render_drop_zone(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let is_running = self.is_running();

        if let Some(media) = self.primary_media() {
            let is_video = media.kind == MediaKind::Video;
            let extra_count = self.queue.len().saturating_sub(1);
            let (out_w, out_h) = self
                .resolution
                .compute_dims(media.width, media.height, is_video);

            let ext_label = media
                .path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_uppercase)
                .unwrap_or_else(|| if is_video { "VIDEO".into() } else { "IMAGE".into() });
            let mut kind_overline = if is_video {
                match media.duration_secs {
                    Some(d) => format!("VIDEO · {ext_label} · {d:.1}S"),
                    None => format!("VIDEO · {ext_label}"),
                }
            } else {
                format!("IMAGE · {ext_label}")
            };
            if extra_count > 0 {
                kind_overline.push_str(&format!(" · +{extra_count} QUEUED"));
            }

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
                    .w(px(50.0))
                    .h(px(50.0))
                    .flex_shrink_0()
                    .rounded(px(3.0))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(p.ink))
                    .bg(c(p.paper_bg))
                    .child(
                        img(thumb.clone())
                            .w_full()
                            .h_full()
                            .object_fit(ObjectFit::Cover),
                    )
                    .into_any_element()
            } else {
                div()
                    .w(px(50.0))
                    .h(px(50.0))
                    .flex_shrink_0()
                    .rounded(px(3.0))
                    .border_1()
                    .border_color(c(p.ink))
                    .bg(c(p.paper_bg))
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(c(p.muted))
                    .child(if is_video { "VID" } else { "IMG" })
                    .into_any_element()
            };

            div()
                .id("loaded-media-card")
                .relative()
                .w_full()
                .h(px(164.0))
                .flex_shrink_0()
                .bg(c(p.surface_bg))
                .rounded(px(4.0))
                .pt(px(20.0))
                .pb(px(16.0))
                .pl(px(26.0))
                .pr(px(12.0))
                .flex()
                .flex_col()
                .justify_between()
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                    this.load_paths(paths.paths(), cx);
                }))
                .drag_over::<ExternalPaths>(move |style, _, _, _| style.bg(c(p.surface_hover)))
                .child(corner_tl(p))
                .child(corner_bl(p))
                .child(corner_br(p))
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
                                .gap(px(3.0))
                                .child(
                                    div()
                                        .font_family(FONT_MONO)
                                        .text_size(px(10.0))
                                        .text_color(c(p.muted))
                                        .truncate()
                                        .child(kind_overline),
                                )
                                .child(
                                    div()
                                        .text_size(px(17.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(c(p.ink))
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
                                    .text_color(c(p.muted))
                                    .hover(move |s| {
                                        s.bg(c(p.surface_hover)).text_color(c(p.ink))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.queue.clear();
                                        this.model_menu_open = false;
                                        this.model_info_open = false;
                                        this.compare_open = false;
                                        this.job_state = JobState::Idle;
                                        cx.notify();
                                    }))
                                    .child("×"),
                            )
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .mr(px(12.0))
                        .border_t_1()
                        .border_color(c(p.ink))
                        .font_family(FONT_MONO)
                        .text_size(px(11.0))
                        .text_color(c(p.ink))
                        .child(spec_row(
                            p,
                            "Resolution",
                            format!("{} × {}", media.width, media.height),
                            format!("{out_w} × {out_h}"),
                            true,
                        ))
                        .child(spec_row(p, row2_label, row2_left, row2_right, false)),
                )
                .into_any_element()
        } else {
            div()
                .id("empty-drop-zone")
                .relative()
                .w_full()
                .h(px(208.0))
                .flex_shrink_0()
                .bg(c(p.surface_bg))
                .rounded(px(4.0))
                .cursor_pointer()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(10.0))
                .hover(move |s| s.bg(c(p.surface_hover)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.browse_files(cx);
                }))
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                    this.load_paths(paths.paths(), cx);
                }))
                .drag_over::<ExternalPaths>(move |style, _, _, _| style.bg(c(p.surface_hover)))
                .child(corner_tl(p))
                .child(corner_tr(p))
                .child(corner_bl(p))
                .child(corner_br(p))
                .child(
                    div()
                        .text_size(px(24.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(p.ink))
                        .child("Drop files"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(11.0))
                        .text_color(c(p.muted))
                        .child("IMAGE · VIDEO · .ONNX  —  CLICK TO BROWSE"),
                )
                .into_any_element()
        }
    }

    fn render_controls(
        &self,
        p: Palette,
        media: &MediaInfo,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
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
            | TargetResolution::P4K => 72.0,
            TargetResolution::P1080 | TargetResolution::P1440 => 50.0,
        };

        let cached = is_model_cached(&self.model);

        let mut all_models: Vec<ModelSelection> = ModelPreset::ALL
            .into_iter()
            .map(ModelSelection::Preset)
            .collect();
        all_models.extend(
            self.custom_models
                .iter()
                .cloned()
                .map(ModelSelection::Custom),
        );

        div()
            .flex()
            .flex_col()
            .w_full()
            // 01 SCALE — Dial section
            .child(
                div()
                    .flex()
                    .flex_col()
                    .mt(px(14.0))
                    .pb(px(6.0))
                    .border_b_1()
                    .border_color(c(p.hairline))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .font_family(FONT_MONO)
                            .text_size(px(11.0))
                            .child(div().text_color(c(p.muted)).child("01 SCALE"))
                            .child(
                                div()
                                    .text_color(c(p.ink))
                                    .child(format!("{out_w} × {out_h}")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .h(px(80.0))
                            .child(
                                div()
                                    .id("scale-prev-btn")
                                    .w(px(42.0))
                                    .h(px(42.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(c(p.hairline))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(20.0))
                                    .text_color(if can_step_down {
                                        c(p.ink)
                                    } else {
                                        c(p.tick_inactive)
                                    })
                                    .when(can_step_down, |d| {
                                        d.cursor_pointer()
                                            .hover(move |s| {
                                                s.bg(c(p.surface_bg)).border_color(c(p.ink))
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
                                    .text_color(c(p.ink))
                                    .child(dial_text),
                            )
                            .child(
                                div()
                                    .id("scale-next-btn")
                                    .w(px(42.0))
                                    .h(px(42.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(c(p.hairline))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(20.0))
                                    .text_color(if can_step_up {
                                        c(p.ink)
                                    } else {
                                        c(p.tick_inactive)
                                    })
                                    .when(can_step_up, |d| {
                                        d.cursor_pointer()
                                            .hover(move |s| {
                                                s.bg(c(p.surface_bg)).border_color(c(p.ink))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.step_resolution(1, cx);
                                            }))
                                    })
                                    .child("›"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .mt(px(4.0))
                            .font_family(FONT_MONO)
                            .children(TargetResolution::ALL.into_iter().map(|res| {
                                let active = self.resolution == res;
                                let label = res.label().to_ascii_uppercase();
                                div()
                                    .id(SharedString::from(format!("tick-{label}")))
                                    .flex_1()
                                    .h(px(30.0))
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(px(4.0))
                                    .text_size(px(10.5))
                                    .font_weight(if active {
                                        FontWeight::MEDIUM
                                    } else {
                                        FontWeight::NORMAL
                                    })
                                    .text_color(if active { c(p.ink) } else { c(p.muted) })
                                    .when(!is_running, |d| {
                                        d.cursor_pointer()
                                            .hover(move |s| s.text_color(c(p.ink)))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if !this.is_running() {
                                                    this.resolution = res;
                                                    this.persist_settings();
                                                    cx.notify();
                                                }
                                            }))
                                    })
                                    .child(div().w(px(1.5)).h(px(7.0)).bg(if active {
                                        c(p.ink)
                                    } else {
                                        c(p.tick_inactive)
                                    }))
                                    .child(label)
                            })),
                    ),
            )
            // 02 FORMAT (Image) or 02 ENCODER (Video)
            .child(
                div()
                    .h(px(46.0))
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(c(p.hairline))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(11.0))
                            .text_color(c(p.muted))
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
                                    p,
                                    SharedString::from(format!("codec-{}", codec.label())),
                                    codec.label(),
                                    active,
                                    is_running,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        if !this.is_running() {
                                            this.video_codec = codec;
                                            this.persist_settings();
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
                                    p,
                                    SharedString::from(format!("fmt-{label}")),
                                    label,
                                    active,
                                    is_running,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        if !this.is_running() {
                                            this.image_format = fmt;
                                            this.persist_settings();
                                            cx.notify();
                                        }
                                    },
                                ))
                            }))
                            .into_any_element()
                    }),
            )
            // 03 MODEL selector with color-coded intensity dot + external "?" tooltip button
            .child(
                div()
                    .relative()
                    .h(px(46.0))
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(c(p.hairline))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(11.0))
                            .text_color(c(p.muted))
                            .child("03 MODEL"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .id("model-select-btn")
                                    .h(px(30.0))
                                    .min_w(px(176.0))
                                    .max_w(px(210.0))
                                    .pl(px(10.0))
                                    .pr(px(10.0))
                                    .border_1()
                                    .border_color(c(p.ink))
                                    .rounded(px(4.0))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .font_family(FONT_MONO)
                                    .text_size(px(11.0))
                                    .text_color(c(p.ink))
                                    .when(!is_running, |d| {
                                        d.cursor_pointer()
                                            .hover(move |s| s.bg(c(p.surface_bg)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.custom_models = discover_custom_models();
                                                this.model_menu_open = !this.model_menu_open;
                                                if this.model_menu_open {
                                                    this.model_info_open = false;
                                                }
                                                cx.notify();
                                            }))
                                    })
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(7.0))
                                            .overflow_hidden()
                                            .child(intensity_dot(p, self.model.intensity()))
                                            .child(
                                                div()
                                                    .truncate()
                                                    .child(self.model.display_label()),
                                            ),
                                    )
                                    .child(if self.model_menu_open { "▴" } else { "▾" }),
                            )
                            .child(
                                div()
                                    .id("model-info-btn")
                                    .w(px(30.0))
                                    .h(px(30.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(if self.model_info_open {
                                        c(p.ink)
                                    } else {
                                        c(p.hairline)
                                    })
                                    .bg(if self.model_info_open {
                                        c(p.ink)
                                    } else {
                                        c(p.paper_bg)
                                    })
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .font_family(FONT_MONO)
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if self.model_info_open {
                                        c(p.paper_bg)
                                    } else {
                                        c(p.muted)
                                    })
                                    .hover(move |s| {
                                        if self.model_info_open {
                                            s
                                        } else {
                                            s.border_color(c(p.ink))
                                                .bg(c(p.surface_bg))
                                                .text_color(c(p.ink))
                                        }
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.model_info_open = !this.model_info_open;
                                        if this.model_info_open {
                                            this.model_menu_open = false;
                                        }
                                        cx.notify();
                                    }))
                                    .child("?"),
                            ),
                    )
                    // Model dropdown menu (built-in + discovered custom .onnx models)
                    .when(self.model_menu_open && !is_running, |d| {
                        d.child(
                            div()
                                .absolute()
                                .right(px(0.0))
                                .bottom(px(42.0))
                                .w(px(278.0))
                                .bg(c(p.paper_bg))
                                .border_1()
                                .border_color(c(p.ink))
                                .rounded(px(4.0))
                                .p(px(4.0))
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .children(all_models.into_iter().enumerate().map(|(idx, sel)| {
                                    let active = self.model == sel;
                                    let label = sel.display_label();
                                    let tag = sel.tag();
                                    let intensity = sel.intensity();
                                    div()
                                        .id(SharedString::from(format!("model-opt-{idx}")))
                                        .h(px(30.0))
                                        .px(px(10.0))
                                        .rounded(px(3.0))
                                        .cursor_pointer()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(8.0))
                                        .font_family(FONT_MONO)
                                        .bg(if active { c(p.ink) } else { c(p.paper_bg) })
                                        .text_color(if active {
                                            c(p.paper_bg)
                                        } else {
                                            c(p.ink)
                                        })
                                        .when(!active, |item| {
                                            item.hover(move |s| s.bg(c(p.surface_bg)))
                                        })
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.model = sel.clone();
                                            this.model_menu_open = false;
                                            this.persist_settings();
                                            cx.notify();
                                        }))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(7.0))
                                                .overflow_hidden()
                                                .child(intensity_dot(p, intensity))
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .truncate()
                                                        .child(label),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex_shrink_0()
                                                .text_size(px(9.0))
                                                .text_color(if active {
                                                    c(p.surface_bg)
                                                } else {
                                                    c(p.muted)
                                                })
                                                .child(tag),
                                        )
                                })),
                        )
                    })
                    // "?" Resource Intensity & Model Info tooltip card
                    .when(self.model_info_open, |d| {
                        let intensity = self.model.intensity();
                        let cache_badge = if cached {
                            "CACHED LOCALLY"
                        } else {
                            "AUTO-DOWNLOAD ON RUN"
                        };
                        d.child(
                            div()
                                .id("model-info-popover")
                                .absolute()
                                .right(px(0.0))
                                .bottom(px(42.0))
                                .w(px(312.0))
                                .bg(c(p.paper_bg))
                                .border_1()
                                .border_color(c(p.ink))
                                .rounded(px(4.0))
                                .p(px(12.0))
                                .flex()
                                .flex_col()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .font_family(FONT_MONO)
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(6.0))
                                                .text_size(px(11.0))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(c(p.ink))
                                                .child(intensity_dot(p, intensity))
                                                .child(format!(
                                                    "{} · {}",
                                                    self.model.display_label(),
                                                    intensity.label()
                                                )),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.0))
                                                .text_color(c(p.muted))
                                                .child(format!(
                                                    "{:.1} MB",
                                                    self.model.approx_size_mb()
                                                )),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.0))
                                        .text_color(c(p.ink))
                                        .child(self.model.summary()),
                                )
                                .child(
                                    div()
                                        .font_family(FONT_MONO)
                                        .text_size(px(10.0))
                                        .text_color(if cached {
                                            c(p.success)
                                        } else {
                                            c(p.muted)
                                        })
                                        .child(format!(
                                            "{} · {cache_badge}",
                                            intensity.vram_hint()
                                        )),
                                )
                                .child(
                                    div()
                                        .pt(px(6.0))
                                        .border_t_1()
                                        .border_color(c(p.hairline))
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .font_family(FONT_MONO)
                                        .text_size(px(9.5))
                                        .text_color(c(p.muted))
                                        .child(legend_item(p, ResourceIntensity::Light, "Light"))
                                        .child(legend_item(
                                            p,
                                            ResourceIntensity::Balanced,
                                            "Balanced",
                                        ))
                                        .child(legend_item(p, ResourceIntensity::Heavy, "Heavy")),
                                ),
                        )
                    }),
            )
            // 04 INTERPOLATE (Video only — RIFE v4.25 GPU interpolation)
            .when(is_video, |d| {
                d.child(
                    div()
                        .h(px(46.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_between()
                        .border_b_1()
                        .border_color(c(p.hairline))
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(11.0))
                                .text_color(c(p.muted))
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
                                        p,
                                        SharedString::from(format!("fps-{}", fps_opt.label())),
                                        fps_opt.label(),
                                        active,
                                        is_running,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, _, cx| {
                                            if !this.is_running() {
                                                this.target_fps = fps_opt;
                                                this.persist_settings();
                                                cx.notify();
                                            }
                                        },
                                    ))
                                })),
                        ),
                )
            })
            // Collapsible ADVANCED mode toggle + drawer
            .child(self.render_advanced_section(p, is_video, is_running, cx))
    }

    fn render_advanced_section(
        &self,
        p: Palette,
        is_video: bool,
        is_running: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (cache_count, cache_bytes) = cached_models_summary();
        let output_label = self
            .advanced
            .output_dir
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_else(|| "SAME AS INPUT".into());

        div()
            .flex()
            .flex_col()
            .w_full()
            .child(
                div()
                    .id("advanced-toggle-btn")
                    .h(px(36.0))
                    .w_full()
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .font_family(FONT_MONO)
                    .text_size(px(10.5))
                    .text_color(c(p.muted))
                    .hover(move |s| s.text_color(c(p.ink)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.advanced_open = !this.advanced_open;
                        this.model_menu_open = false;
                        this.model_info_open = false;
                        cx.notify();
                    }))
                    .child("ADVANCED")
                    .child(if self.advanced_open { "▴" } else { "▾" }),
            )
            .when(self.advanced_open, |d| {
                d.child(
                    div()
                        .w_full()
                        .px(px(12.0))
                        .py(px(8.0))
                        .rounded(px(4.0))
                        .bg(c(p.surface_bg))
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .font_family(FONT_MONO)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(p.muted))
                                        .child("TILE SIZE"),
                                )
                                .child(div().flex().gap(px(2.0)).children(
                                    TileSizeOption::ALL.into_iter().map(|tile| {
                                        let active = self.advanced.tile_size == tile;
                                        compact_chip(
                                            p,
                                            SharedString::from(format!("tile-{}", tile.label())),
                                            tile.label(),
                                            active,
                                            is_running,
                                        )
                                        .on_click(cx.listener(
                                            move |this, _, _, cx| {
                                                if !this.is_running() {
                                                    this.advanced.tile_size = tile;
                                                    this.persist_settings();
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                    }),
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(p.muted))
                                        .child("QUALITY"),
                                )
                                .child(div().flex().gap(px(2.0)).children(
                                    QualityPreset::ALL.into_iter().map(|q| {
                                        let active = self.advanced.quality == q;
                                        compact_chip(
                                            p,
                                            SharedString::from(format!("qual-{}", q.label())),
                                            q.label(),
                                            active,
                                            is_running,
                                        )
                                        .on_click(cx.listener(
                                            move |this, _, _, cx| {
                                                if !this.is_running() {
                                                    this.advanced.quality = q;
                                                    this.persist_settings();
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                    }),
                                )),
                        )
                        .when(is_video, |row| {
                            row.child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(c(p.muted))
                                            .child("AUDIO"),
                                    )
                                    .child(div().flex().gap(px(2.0)).children(
                                        AudioMode::ALL.into_iter().map(|mode| {
                                            let active = self.advanced.audio == mode;
                                            compact_chip(
                                                p,
                                                SharedString::from(format!("aud-{}", mode.label())),
                                                mode.label(),
                                                active,
                                                is_running,
                                            )
                                            .on_click(cx.listener(
                                                move |this, _, _, cx| {
                                                    if !this.is_running() {
                                                        this.advanced.audio = mode;
                                                        this.persist_settings();
                                                        cx.notify();
                                                    }
                                                },
                                            ))
                                        }),
                                    )),
                            )
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(p.muted))
                                        .child("OUTPUT DIR"),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.0))
                                        .child(
                                            div()
                                                .id("pick-output-dir-btn")
                                                .h(px(24.0))
                                                .px(px(8.0))
                                                .rounded(px(3.0))
                                                .border_1()
                                                .border_color(c(p.hairline))
                                                .bg(c(p.paper_bg))
                                                .flex()
                                                .items_center()
                                                .text_size(px(10.0))
                                                .text_color(c(p.ink))
                                                .when(!is_running, |b| {
                                                    b.cursor_pointer()
                                                        .hover(move |s| s.border_color(c(p.ink)))
                                                        .on_click(cx.listener(|this, _, _, cx| {
                                                            this.browse_output_dir(cx);
                                                        }))
                                                })
                                                .child(output_label),
                                        )
                                        .when(
                                            self.advanced.output_dir.is_some() && !is_running,
                                            |b| {
                                                b.child(
                                                    div()
                                                        .id("reset-output-dir-btn")
                                                        .w(px(24.0))
                                                        .h(px(24.0))
                                                        .rounded(px(3.0))
                                                        .cursor_pointer()
                                                        .flex()
                                                        .items_center()
                                                        .justify_center()
                                                        .text_size(px(12.0))
                                                        .text_color(c(p.muted))
                                                        .hover(move |s| {
                                                            s.bg(c(p.surface_hover))
                                                                .text_color(c(p.ink))
                                                        })
                                                        .on_click(cx.listener(|this, _, _, cx| {
                                                            this.advanced.output_dir = None;
                                                            this.persist_settings();
                                                            cx.notify();
                                                        }))
                                                        .child("×"),
                                                )
                                            },
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .pt(px(4.0))
                                .border_t_1()
                                .border_color(c(p.hairline))
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.0))
                                        .text_color(c(p.muted))
                                        .child(format!(
                                            "CACHE · {cache_count} MODELS ({})",
                                            format_bytes(cache_bytes)
                                        )),
                                )
                                .child(
                                    div()
                                        .id("open-cache-btn")
                                        .px(px(7.0))
                                        .py(px(2.0))
                                        .rounded(px(3.0))
                                        .border_1()
                                        .border_color(c(p.hairline))
                                        .bg(c(p.paper_bg))
                                        .cursor_pointer()
                                        .text_size(px(9.5))
                                        .text_color(c(p.ink))
                                        .hover(move |s| s.border_color(c(p.ink)))
                                        .on_click(|_, _, cx| {
                                            let dir = models_dir();
                                            let _ = std::fs::create_dir_all(&dir);
                                            cx.reveal_path(&dir);
                                        })
                                        .child("OPEN"),
                                ),
                        ),
                )
            })
    }

    fn render_footer(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let status_block = match &self.job_state {
            JobState::Idle => div().into_any_element(),
            JobState::Notice(msg) => div()
                .w_full()
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(4.0))
                .bg(c(p.success_bg))
                .border_1()
                .border_color(c(p.success))
                .font_family(FONT_MONO)
                .text_size(px(10.5))
                .text_color(c(p.success))
                .child(msg.clone())
                .into_any_element(),
            JobState::Running {
                status,
                fraction,
                fps,
                current_frame,
                total_frames,
                elapsed_secs,
                ..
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
                                    .text_color(c(p.muted))
                                    .truncate()
                                    .child(status.clone()),
                            )
                            .child(div().text_color(c(p.ink)).child(telemetry)),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(3.0))
                            .bg(c(p.hairline))
                            .child(
                                div()
                                    .h_full()
                                    .w(relative(fraction.clamp(0.02, 1.0)))
                                    .bg(c(p.ink)),
                            ),
                    )
                    .into_any_element()
            }
            JobState::Done {
                source_path,
                output_path,
                is_single_image,
                elapsed_secs,
                avg_fps,
                completed_count,
            } => {
                let summary = if *completed_count > 1 {
                    format!("DONE · {completed_count} FILES · {elapsed_secs:.2}s")
                } else if let Some(f) = avg_fps {
                    format!("DONE · {elapsed_secs:.2}s · {f:.1} FPS")
                } else {
                    format!("DONE · {:.0} MS", elapsed_secs * 1000.0)
                };
                let reveal_path = output_path.clone();
                let can_compare = *is_single_image && source_path.is_some();

                div()
                    .w_full()
                    .px(px(12.0))
                    .py(px(8.0))
                    .rounded(px(4.0))
                    .bg(c(p.success_bg))
                    .border_1()
                    .border_color(c(p.success))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .font_family(FONT_MONO)
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(c(p.success))
                            .truncate()
                            .child(summary),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .flex_shrink_0()
                            .when(can_compare, |d| {
                                d.child(
                                    div()
                                        .id("compare-output-btn")
                                        .px(px(7.0))
                                        .py(px(3.0))
                                        .rounded(px(3.0))
                                        .border_1()
                                        .border_color(c(p.ink))
                                        .bg(c(p.paper_bg))
                                        .cursor_pointer()
                                        .text_size(px(10.0))
                                        .text_color(c(p.ink))
                                        .hover(move |s| s.bg(c(p.surface_bg)))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.compare_split = 0.5;
                                            this.compare_open = true;
                                            cx.notify();
                                        }))
                                        .child("COMPARE"),
                                )
                            })
                            .child(
                                div()
                                    .id("reveal-output-btn")
                                    .px(px(7.0))
                                    .py(px(3.0))
                                    .rounded(px(3.0))
                                    .bg(c(p.ink))
                                    .cursor_pointer()
                                    .text_size(px(10.0))
                                    .text_color(c(p.paper_bg))
                                    .hover(move |s| s.bg(c(p.ink_hover)))
                                    .on_click(move |_, _, cx| {
                                        cx.reveal_path(&reveal_path);
                                    })
                                    .child("SHOW FILE"),
                            ),
                    )
                    .into_any_element()
            }
            JobState::Error(err) => div()
                .w_full()
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(4.0))
                .bg(c(p.danger_bg))
                .border_1()
                .border_color(c(p.danger))
                .font_family(FONT_MONO)
                .text_size(px(11.0))
                .text_color(c(p.danger))
                .child(err.clone())
                .into_any_element(),
        };

        let cta = if self.is_running() {
            div()
                .id("cancel-btn")
                .w_full()
                .h(px(50.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .bg(c(p.surface_bg))
                .border_1()
                .border_color(c(p.ink))
                .px(px(20.0))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_between()
                .hover(move |s| s.bg(c(p.danger_bg)).border_color(c(p.danger)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.cancel_upscale(cx);
                }))
                .child(
                    div()
                        .text_size(px(15.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(p.ink))
                        .child("Cancel"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(18.0))
                        .text_color(c(p.muted))
                        .child("×"),
                )
        } else if !self.queue.is_empty() {
            let label = if self.queue.len() > 1 {
                format!("Enhance ({} files)", self.queue.len())
            } else {
                "Enhance".to_string()
            };
            div()
                .id("enhance-btn")
                .w_full()
                .h(px(50.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .bg(c(p.ink))
                .px(px(20.0))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_between()
                .hover(move |s| s.bg(c(p.ink_hover)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.start_upscale(cx);
                }))
                .child(
                    div()
                        .text_size(px(15.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(p.paper_bg))
                        .child(label),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(24.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(p.paper_bg))
                        .child("→"),
                )
        } else {
            div()
                .id("enhance-disabled-btn")
                .w_full()
                .h(px(50.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .bg(c(p.disabled_bg))
                .px(px(20.0))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(15.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(p.muted))
                        .child("Enhance"),
                )
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(22.0))
                        .text_color(c(p.muted))
                        .child("→"),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .child(status_block)
            .child(cta)
    }
}

impl Render for VeloxApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = self.palette();
        let primary_snapshot = self.primary_media().cloned();
        let compare_pair = if self.compare_open {
            if let JobState::Done {
                source_path: Some(ref src),
                ref output_path,
                is_single_image: true,
                ..
            } = self.job_state
            {
                Some((src.clone(), output_path.clone()))
            } else {
                None
            }
        } else {
            None
        };

        div()
            .track_focus(&self.focus_handle)
            .size_full()
            .bg(c(p.paper_bg))
            .text_color(c(p.ink))
            .font_family(FONT_SANS)
            .border_1()
            .border_color(c(p.hairline))
            .flex()
            .flex_col()
            .overflow_hidden()
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.load_paths(paths.paths(), cx);
            }))
            .child(self.render_titlebar(p, cx))
            .child(if let Some((before, after)) = compare_pair {
                self.render_compare_overlay(p, &before, &after, cx)
                    .into_any_element()
            } else {
                div()
                    .flex_1()
                    .w_full()
                    .flex()
                    .flex_col()
                    .pt(px(4.0))
                    .px(px(24.0))
                    .pb(px(20.0))
                    .child(self.render_drop_zone(p, cx))
                    .when_some(primary_snapshot, |d, media| {
                        d.child(self.render_controls(p, &media, cx))
                    })
                    .child(div().flex_1().min_h(px(8.0)))
                    .child(self.render_footer(p, cx))
                    .into_any_element()
            })
    }
}

fn intensity_dot(p: Palette, intensity: ResourceIntensity) -> impl IntoElement {
    let color = match intensity {
        ResourceIntensity::Light => p.dot_light,
        ResourceIntensity::Balanced => p.dot_balanced,
        ResourceIntensity::Heavy => p.dot_heavy,
    };
    div()
        .w(px(7.0))
        .h(px(7.0))
        .rounded_full()
        .flex_shrink_0()
        .bg(c(color))
}

fn legend_item(p: Palette, intensity: ResourceIntensity, label: &'static str) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .child(intensity_dot(p, intensity))
        .child(label)
}

fn corner_tl(p: Palette) -> impl IntoElement {
    div()
        .absolute()
        .top(px(12.0))
        .left(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_t(px(1.5))
        .border_l(px(1.5))
        .border_color(c(p.ink))
}

fn corner_tr(p: Palette) -> impl IntoElement {
    div()
        .absolute()
        .top(px(12.0))
        .right(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_t(px(1.5))
        .border_r(px(1.5))
        .border_color(c(p.ink))
}

fn corner_bl(p: Palette) -> impl IntoElement {
    div()
        .absolute()
        .bottom(px(12.0))
        .left(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_b(px(1.5))
        .border_l(px(1.5))
        .border_color(c(p.ink))
}

fn corner_br(p: Palette) -> impl IntoElement {
    div()
        .absolute()
        .bottom(px(12.0))
        .right(px(12.0))
        .w(px(16.0))
        .h(px(16.0))
        .border_b(px(1.5))
        .border_r(px(1.5))
        .border_color(c(p.ink))
}

fn spec_row(
    p: Palette,
    label: &'static str,
    left: String,
    right: String,
    bottom_border: bool,
) -> impl IntoElement {
    div()
        .h(px(26.0))
        .w_full()
        .flex()
        .items_center()
        .when(bottom_border, |d| d.border_b_1().border_color(c(p.hairline)))
        .child(
            div()
                .w(px(84.0))
                .flex_shrink_0()
                .text_color(c(p.muted))
                .child(label),
        )
        .child(
            div()
                .flex_1()
                .flex()
                .justify_end()
                .text_color(c(p.muted))
                .child(left),
        )
        .child(
            div()
                .w(px(26.0))
                .flex_shrink_0()
                .flex()
                .justify_center()
                .text_color(c(p.muted))
                .child("→"),
        )
        .child(
            div()
                .flex_1()
                .flex()
                .justify_end()
                .font_weight(FontWeight::MEDIUM)
                .text_color(c(p.ink))
                .child(right),
        )
}

fn segment_chip(
    p: Palette,
    id: SharedString,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .h(px(26.0))
        .px(px(8.0))
        .rounded(px(4.0))
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(11.5))
        .bg(if active { c(p.ink) } else { c(p.paper_bg) })
        .text_color(if active { c(p.paper_bg) } else { c(p.muted) })
        .when(!disabled, |d| {
            d.cursor_pointer().when(!active, |inactive| {
                inactive.hover(move |s| s.bg(c(p.surface_bg)).text_color(c(p.ink)))
            })
        })
        .child(label.into())
}

fn compact_chip(
    p: Palette,
    id: SharedString,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .h(px(22.0))
        .px(px(7.0))
        .rounded(px(3.0))
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(10.0))
        .bg(if active { c(p.ink) } else { c(p.paper_bg) })
        .text_color(if active { c(p.paper_bg) } else { c(p.muted) })
        .when(!disabled, |d| {
            d.cursor_pointer().when(!active, |inactive| {
                inactive.hover(move |s| s.bg(c(p.surface_hover)).text_color(c(p.ink)))
            })
        })
        .child(label.into())
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
