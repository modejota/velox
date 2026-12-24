use crate::config::{
    AdvancedOptions, AppSettings, CustomResolution, ImageFormat, MediaInfo, MediaKind,
    ModelSelection, ProgressEvent, SavedWindowBounds, SystemCaps, TargetFps, TargetResolution,
    ThemeMode, UpscaleRequest, VideoCodec,
};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crate::models::{discover_custom_models, install_custom_model};
use crate::pipeline;
use crate::pipeline::probe::{detect_system_caps, probe_media};
use crate::ui::theme::{FONT_SANS, Palette, c};
use crossbeam_channel::{TryRecvError, unbounded};
use gpui::{
    Context, ExternalPaths, FocusHandle, KeyDownEvent, PathPromptOptions, Render, ScrollHandle,
    Subscription, Window, div, prelude::*, px,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[derive(Debug, Clone)]
pub(super) enum JobState {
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
    pub(super) scroll_handle: ScrollHandle,
    _bounds_sub: Subscription,
    engine: Arc<UpscalerEngine>,
    rife: Arc<RifeInterpolator>,
    caps: SystemCaps,
    pub(super) theme: ThemeMode,
    pub(super) queue: Vec<MediaInfo>,
    pub(super) custom_models: Vec<PathBuf>,
    pub(super) resolution: TargetResolution,
    pub(super) custom_resolution: CustomResolution,
    pub(super) custom_input_buf: String,
    pub(super) image_format: ImageFormat,
    pub(super) video_codec: VideoCodec,
    pub(super) target_fps: TargetFps,
    pub(super) model: ModelSelection,
    pub(super) advanced: AdvancedOptions,
    window_bounds: Option<SavedWindowBounds>,
    pub(super) model_menu_open: bool,
    pub(super) model_info_open: bool,
    pub(super) advanced_open: bool,
    pub(super) compare_open: bool,
    pub(super) compare_split: f32,
    pub(super) compare_zoom: f32,
    pub(super) compare_pan: (f32, f32),
    pub(super) compare_last_mouse: Option<(f32, f32)>,
    pub(super) job_state: JobState,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl VeloxApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let caps = detect_system_caps();
        let saved = AppSettings::load();
        let custom_models = discover_custom_models();
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle);

        let bounds_sub = cx.observe_window_bounds(window, |this, window, _cx| {
            let wb = window.window_bounds().get_bounds();
            let x: f32 = wb.origin.x.into();
            let y: f32 = wb.origin.y.into();
            let width: f32 = wb.size.width.into();
            let height: f32 = wb.size.height.into();
            if width >= 420.0 && height >= 560.0 && x.is_finite() && y.is_finite() {
                let changed = this.window_bounds.is_none_or(|prev| {
                    (prev.x - x).abs() >= 1.0
                        || (prev.y - y).abs() >= 1.0
                        || (prev.width - width).abs() >= 1.0
                        || (prev.height - height).abs() >= 1.0
                });
                if changed {
                    this.window_bounds = Some(SavedWindowBounds {
                        x,
                        y,
                        width,
                        height,
                    });
                    this.persist_settings();
                }
            }
        });

        let custom_input_buf = saved.custom_resolution.clamped_value().to_string();

        Self {
            focus_handle,
            scroll_handle: ScrollHandle::new(),
            _bounds_sub: bounds_sub,
            engine: Arc::new(UpscalerEngine::new()),
            rife: Arc::new(RifeInterpolator::new()),
            caps,
            theme: saved.theme,
            queue: Vec::new(),
            custom_models,
            resolution: saved.resolution,
            custom_resolution: saved.custom_resolution,
            custom_input_buf,
            image_format: saved.image_format,
            video_codec: saved.video_codec,
            target_fps: saved.target_fps,
            model: saved.model,
            advanced: saved.advanced,
            window_bounds: saved.window_bounds,
            model_menu_open: false,
            model_info_open: false,
            advanced_open: false,
            compare_open: false,
            compare_split: 0.5,
            compare_zoom: 1.0,
            compare_pan: (0.0, 0.0),
            compare_last_mouse: None,
            job_state: JobState::Idle,
            cancel_flag: None,
        }
    }

    pub(super) fn active_provider_badge(&self) -> String {
        if let Some((provider, fp32_fallback)) = self.engine.active_runtime_info() {
            let short = if provider == "DirectML" { "DML" } else { provider };
            if fp32_fallback {
                format!("{short} · FP32")
            } else {
                short.to_string()
            }
        } else {
            let expected = crate::engine::execution_provider_label(self.caps.nvidia_compute_cap);
            if expected == "DirectML" {
                "DML".to_string()
            } else {
                expected.to_string()
            }
        }
    }

    fn palette(&self) -> Palette {
        Palette::for_mode(self.theme)
    }

    pub(super) fn persist_settings(&self) {
        let settings = AppSettings {
            theme: self.theme,
            resolution: self.resolution,
            custom_resolution: self.custom_resolution,
            image_format: self.image_format,
            video_codec: self.video_codec,
            target_fps: self.target_fps,
            model: self.model.clone(),
            advanced: self.advanced.clone(),
            window_bounds: self.window_bounds,
        };
        settings.save();
    }

    pub(super) fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        self.theme = self.theme.toggle();
        self.persist_settings();
        cx.notify();
    }

    pub(super) fn is_running(&self) -> bool {
        matches!(self.job_state, JobState::Running { .. })
    }

    pub(super) fn primary_media(&self) -> Option<&MediaInfo> {
        self.queue.first()
    }

    pub(super) fn load_paths(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        self.ingest_paths(paths, false, cx);
    }

    pub(super) fn append_paths(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        self.ingest_paths(paths, true, cx);
    }

    pub(super) fn remove_queue_item(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.is_running() || idx >= self.queue.len() {
            return;
        }
        self.queue.remove(idx);
        if self.queue.is_empty() {
            self.job_state = JobState::Idle;
        }
        cx.notify();
    }

    fn ingest_paths(&mut self, paths: &[PathBuf], append: bool, cx: &mut Context<Self>) {
        if self.is_running() || paths.is_empty() {
            return;
        }
        self.model_menu_open = false;
        self.model_info_open = false;
        self.compare_open = false;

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
        } else if append {
            for item in loaded {
                if !self.queue.iter().any(|existing| existing.path == item.path) {
                    self.queue.push(item);
                }
            }
            self.job_state = JobState::Idle;
        } else {
            self.queue = loaded;
            self.job_state = JobState::Idle;
        }
        cx.notify();
    }

    pub(super) fn browse_files(&mut self, cx: &mut Context<Self>) {
        self.browse_files_inner(false, cx);
    }

    pub(super) fn browse_more_files(&mut self, cx: &mut Context<Self>) {
        self.browse_files_inner(true, cx);
    }

    fn browse_files_inner(&mut self, append: bool, cx: &mut Context<Self>) {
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
                    if append {
                        app.append_paths(&paths, cx);
                    } else {
                        app.load_paths(&paths, cx);
                    }
                });
            }
        })
        .detach();
    }

    pub(super) fn browse_output_dir(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn step_resolution(&mut self, delta: isize, cx: &mut Context<Self>) {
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

    pub(super) fn set_custom_value(&mut self, value: u32, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        let clamped = value.clamp(CustomResolution::MIN_PX, CustomResolution::MAX_PX);
        self.custom_resolution.value = clamped;
        self.custom_input_buf = clamped.to_string();
        self.persist_settings();
        cx.notify();
    }

    pub(super) fn select_custom_axis(
        &mut self,
        axis: crate::config::CustomAxis,
        current_value: u32,
        cx: &mut Context<Self>,
    ) {
        if self.is_running() {
            return;
        }
        let clamped = current_value.clamp(CustomResolution::MIN_PX, CustomResolution::MAX_PX);
        self.custom_resolution.axis = axis;
        self.custom_resolution.value = clamped;
        self.custom_input_buf = clamped.to_string();
        self.persist_settings();
        cx.notify();
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        // Direct numeric typing when Custom resolution is active.
        if !self.compare_open
            && !self.is_running()
            && !self.queue.is_empty()
            && self.resolution == TargetResolution::Custom
        {
            if key.len() == 1 && key.bytes().all(|b| b.is_ascii_digit()) {
                if self.custom_input_buf.len() >= 5 {
                    self.custom_input_buf.clear();
                }
                self.custom_input_buf.push_str(key);
                if let Ok(parsed) = self.custom_input_buf.parse::<u32>() {
                    self.custom_resolution.value =
                        parsed.clamp(CustomResolution::MIN_PX, CustomResolution::MAX_PX);
                    self.persist_settings();
                }
                cx.notify();
                return;
            }
            if key == "backspace" {
                self.custom_input_buf.pop();
                if let Ok(parsed) = self.custom_input_buf.parse::<u32>() {
                    self.custom_resolution.value =
                        parsed.clamp(CustomResolution::MIN_PX, CustomResolution::MAX_PX);
                    self.persist_settings();
                }
                cx.notify();
                return;
            }
        }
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

    pub(super) fn start_upscale(&mut self, cx: &mut Context<Self>) {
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
                custom_resolution: self.custom_resolution,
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
                        let _ = this.update(cx, |app, cx| {
                            if app.is_running() {
                                crate::debug_log!(
                                    "ERROR",
                                    "Worker channel disconnected without terminal event"
                                );
                                app.job_state = JobState::Error(
                                    "Upscale worker terminated unexpectedly".into(),
                                );
                                app.cancel_flag = None;
                                cx.notify();
                            }
                        });
                        break;
                    }
                    continue;
                }

                let mut done = false;
                let update_res = this.update(cx, |app, cx| {
                    for ev in events.drain(..) {
                        done |= app.handle_progress_event(ev);
                    }
                    if disconnected && !done && app.is_running() {
                        crate::debug_log!(
                            "ERROR",
                            "Worker channel disconnected before completion"
                        );
                        app.job_state =
                            JobState::Error("Upscale worker terminated unexpectedly".into());
                        app.cancel_flag = None;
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

    pub(super) fn clear_media(&mut self, cx: &mut Context<Self>) {
        if self.is_running() {
            return;
        }
        self.queue.clear();
        self.model_menu_open = false;
        self.model_info_open = false;
        self.compare_open = false;
        self.job_state = JobState::Idle;
        cx.notify();
    }

    pub(super) fn cancel_upscale(&mut self, cx: &mut Context<Self>) {
        if let Some(ref flag) = self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
        }
        if let JobState::Running { ref mut status, .. } = self.job_state {
            *status = "Cancelling...".into();
        }
        cx.notify();
    }
}

impl Render for VeloxApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = self.palette();
        let viewport_w: f32 = window.viewport_size().width.into();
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

        // Compute subtle scrollbar thumb metrics when the middle pane overflows.
        let scroll_bounds = self.scroll_handle.bounds();
        let view_h: f32 = scroll_bounds.size.height.into();
        let max_scroll: f32 = self.scroll_handle.max_offset().height.into();
        let scroll_y: f32 = (-self.scroll_handle.offset().y).into();
        let thumb_metrics = if max_scroll > 2.0 && view_h > 40.0 {
            let content_h = view_h + max_scroll;
            let thumb_h = ((view_h / content_h) * view_h).clamp(28.0, view_h - 12.0);
            let frac = (scroll_y / max_scroll).clamp(0.0, 1.0);
            let thumb_top = frac * (view_h - thumb_h - 8.0) + 4.0;
            Some((thumb_top, thumb_h))
        } else {
            None
        };

        // Keep `.track_focus` on the body below the titlebar: GPUI's focus handler calls
        // `window.prevent_default()` on MouseDown, which on Windows swallows `WM_NCLBUTTONDOWN`
        // for `HTCAPTION` (`WindowControlArea::Drag`) and blocks native window dragging.
        div()
            .size_full()
            .bg(c(p.paper_bg))
            .text_color(c(p.ink))
            .font_family(FONT_SANS)
            .border_1()
            .border_color(c(p.hairline))
            .flex()
            .flex_col()
            .overflow_hidden()
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.load_paths(paths.paths(), cx);
            }))
            .child(self.render_titlebar(p, cx))
            .child(
                div()
                    .track_focus(&self.focus_handle)
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .flex_col()
                    .on_key_down(cx.listener(Self::handle_key_down))
                    .child(if let Some((before, after)) = compare_pair {
                        self.render_compare_overlay(p, &before, &after, viewport_w, cx)
                            .into_any_element()
                    } else {
                        div()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .relative()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .child(
                                        div()
                                            .id("main-scroll")
                                            .size_full()
                                            .overflow_y_scroll()
                                            .track_scroll(&self.scroll_handle)
                                            .child(
                                                div()
                                                    .w_full()
                                                    .min_h_full()
                                                    .pt(px(4.0))
                                                    .px(px(24.0))
                                                    .pb(px(12.0))
                                                    .flex()
                                                    .flex_col()
                                                    .child(self.render_drop_zone(p, cx))
                                                    .when_some(primary_snapshot, |d, media| {
                                                        d.child(self.render_controls(p, &media, cx))
                                                    }),
                                            ),
                                    )
                                    .when_some(thumb_metrics, |d, (top, height)| {
                                        d.child(
                                            div()
                                                .absolute()
                                                .right(px(4.0))
                                                .top(px(top))
                                                .w(px(3.0))
                                                .h(px(height))
                                                .rounded(px(2.0))
                                                .bg(c(p.tick_inactive)),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .flex_shrink_0()
                                    .px(px(24.0))
                                    .pt(px(10.0))
                                    .pb(px(20.0))
                                    .border_t_1()
                                    .border_color(c(p.hairline))
                                    .child(self.render_footer(p, cx)),
                            )
                            .into_any_element()
                    }),
            )
    }
}
