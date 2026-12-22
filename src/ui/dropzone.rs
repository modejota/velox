use crate::config::{MediaInfo, MediaKind};
use crate::ui::app::{JobState, VeloxApp};
use crate::ui::components::{Corner, corner_bracket, spec_row};
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{Context, ExternalPaths, FontWeight, ObjectFit, div, img, prelude::*, px};

impl VeloxApp {
    pub(super) fn render_drop_zone(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(media) = self.primary_media() {
            self.render_loaded_media_card(p, media, cx)
                .into_any_element()
        } else {
            self.render_empty_drop_zone(p, cx).into_any_element()
        }
    }

    fn render_loaded_media_card(
        &self,
        p: Palette,
        media: &MediaInfo,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_running = self.is_running();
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
            .child(corner_bracket(p, Corner::TopLeft))
            .child(corner_bracket(p, Corner::BottomLeft))
            .child(corner_bracket(p, Corner::BottomRight))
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
                                .hover(move |s| s.bg(c(p.surface_hover)).text_color(c(p.ink)))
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
    }

    fn render_empty_drop_zone(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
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
            .child(corner_bracket(p, Corner::TopLeft))
            .child(corner_bracket(p, Corner::TopRight))
            .child(corner_bracket(p, Corner::BottomLeft))
            .child(corner_bracket(p, Corner::BottomRight))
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
    }
}
