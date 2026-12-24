use crate::config::{MediaInfo, MediaKind};
use crate::ui::app::VeloxApp;
use crate::ui::components::{Corner, corner_bracket, spec_row};
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{Context, ExternalPaths, FontWeight, ObjectFit, SharedString, div, img, prelude::*, px};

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
        let (out_w, out_h) = self.resolution.compute_dims(
            media.width,
            media.height,
            is_video,
            self.custom_resolution,
        );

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

        let queue_items: Vec<(usize, String)> = if self.queue.len() > 1 {
            self.queue
                .iter()
                .enumerate()
                .map(|(i, m)| (i, m.filename().into_owned()))
                .collect()
        } else {
            Vec::new()
        };

        div()
            .w_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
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
                        this.append_paths(paths.paths(), cx);
                    }))
                    .drag_over::<ExternalPaths>(move |style, _, _, _| style.bg(c(p.surface_hover)))
                    .child(corner_bracket(p, Corner::TopLeft))
                    .child(corner_bracket(p, Corner::BottomLeft))
                    .child(corner_bracket(p, Corner::BottomRight))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(12.0))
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
                                        .flex()
                                        .items_center()
                                        .gap(px(2.0))
                                        .flex_shrink_0()
                                        .child(
                                            div()
                                                .id("add-more-media-btn")
                                                .h(px(28.0))
                                                .px(px(7.0))
                                                .rounded(px(4.0))
                                                .border_1()
                                                .border_color(c(p.hairline))
                                                .cursor_pointer()
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .font_family(FONT_MONO)
                                                .text_size(px(10.0))
                                                .text_color(c(p.muted))
                                                .hover(move |s| {
                                                    s.bg(c(p.surface_hover))
                                                        .border_color(c(p.ink))
                                                        .text_color(c(p.ink))
                                                })
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.browse_more_files(cx);
                                                }))
                                                .child("+ ADD"),
                                        )
                                        .child(
                                            div()
                                                .id("clear-media-btn")
                                                .w(px(32.0))
                                                .h(px(32.0))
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
                                                    this.clear_media(cx);
                                                }))
                                                .child("×"),
                                        ),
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
                    ),
            )
            .when(!queue_items.is_empty(), |d| {
                d.child(
                    div()
                        .w_full()
                        .flex()
                        .flex_wrap()
                        .gap(px(4.0))
                        .font_family(FONT_MONO)
                        .children(queue_items.into_iter().map(|(idx, name)| {
                            div()
                                .max_w(px(176.0))
                                .px(px(7.0))
                                .py(px(3.0))
                                .rounded(px(3.0))
                                .bg(c(p.surface_bg))
                                .border_1()
                                .border_color(c(p.hairline))
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .text_size(px(9.5))
                                .text_color(c(p.muted))
                                .child(div().truncate().child(name))
                                .when(!is_running, |chip| {
                                    chip.child(
                                        div()
                                            .id(SharedString::from(format!("rm-queue-{idx}")))
                                            .cursor_pointer()
                                            .text_color(c(p.muted))
                                            .hover(move |s| s.text_color(c(p.ink)))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.remove_queue_item(idx, cx);
                                            }))
                                            .child("×"),
                                    )
                                })
                        })),
                )
            })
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
