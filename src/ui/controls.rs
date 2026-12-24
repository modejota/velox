use crate::config::{
    CustomAxis, ImageFormat, MediaInfo, MediaKind, ModelPreset, ModelSelection, ResourceIntensity,
    TargetFps, TargetResolution, VideoCodec,
};
use crate::models::{discover_custom_models, is_model_cached};
use crate::ui::app::VeloxApp;
use crate::ui::components::{control_row, intensity_dot, legend_item, segment_chip};
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{Context, FontWeight, SharedString, div, prelude::*, px};

impl VeloxApp {
    pub(super) fn render_controls(
        &self,
        p: Palette,
        media: &MediaInfo,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_video = media.kind == MediaKind::Video;
        let is_running = self.is_running();

        div()
            .flex()
            .flex_col()
            .w_full()
            .child(self.render_scale_section(p, media, is_video, is_running, cx))
            .child(self.render_format_row(p, is_video, is_running, cx))
            .child(self.render_model_row(p, is_running, cx))
            .when(is_video, |d| {
                d.child(self.render_interpolate_row(p, is_running, cx))
            })
            .child(self.render_advanced_section(p, is_video, is_running, cx))
    }

    fn render_scale_section(
        &self,
        p: Palette,
        media: &MediaInfo,
        is_video: bool,
        is_running: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (out_w, out_h) = self.resolution.compute_dims(
            media.width,
            media.height,
            is_video,
            self.custom_resolution,
        );

        let scale_idx = TargetResolution::ALL
            .iter()
            .position(|&r| r == self.resolution)
            .unwrap_or(2);
        let can_step_down = !is_running && scale_idx > 0;
        let can_step_up = !is_running && scale_idx + 1 < TargetResolution::ALL.len();

        let dial_text = if self.resolution == TargetResolution::Custom {
            format!("{out_w}×{out_h}")
        } else {
            self.resolution.label().to_ascii_uppercase()
        };
        let dial_font_size = match self.resolution {
            TargetResolution::Scale1x
            | TargetResolution::Scale2x
            | TargetResolution::Scale4x
            | TargetResolution::P4K => 72.0,
            TargetResolution::P1080 | TargetResolution::P1440 => 50.0,
            TargetResolution::Custom => 34.0,
        };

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
                    .child(div().text_color(c(p.ink)).child(format!("{out_w} × {out_h}"))),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .h(px(80.0))
                    .child(self.render_step_button(p, "scale-prev-btn", "‹", -1, can_step_down, cx))
                    .child(
                        div()
                            .text_size(px(dial_font_size))
                            .font_weight(FontWeight::LIGHT)
                            .text_color(c(p.ink))
                            .child(dial_text),
                    )
                    .child(self.render_step_button(p, "scale-next-btn", "›", 1, can_step_up, cx)),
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
            )
            .when(self.resolution == TargetResolution::Custom, |d| {
                let w_active = self.custom_resolution.axis == CustomAxis::Width;
                let h_active = !w_active;
                let active_val = if w_active { out_w } else { out_h };
                let w_display = if w_active {
                    if self.custom_input_buf.is_empty() {
                        "—".to_string()
                    } else {
                        self.custom_input_buf.clone()
                    }
                } else {
                    out_w.to_string()
                };
                let h_display = if h_active {
                    if self.custom_input_buf.is_empty() {
                        "—".to_string()
                    } else {
                        self.custom_input_buf.clone()
                    }
                } else {
                    out_h.to_string()
                };

                let dim_box = |id: &'static str,
                               axis_tag: &'static str,
                               val_text: String,
                               active: bool| {
                    div()
                        .id(id)
                        .h(px(26.0))
                        .px(px(8.0))
                        .rounded(px(3.0))
                        .border_1()
                        .border_color(if active { c(p.ink) } else { c(p.hairline) })
                        .bg(c(p.paper_bg))
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .when(!is_running, |b| {
                            b.cursor_pointer().hover(move |s| s.border_color(c(p.ink)))
                        })
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(if active { c(p.ink) } else { c(p.muted) })
                                .child(axis_tag),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(if active { c(p.ink) } else { c(p.muted) })
                                .child(val_text),
                        )
                };

                d.child(
                    div()
                        .mt(px(8.0))
                        .px(px(10.0))
                        .py(px(6.0))
                        .rounded(px(4.0))
                        .bg(c(p.surface_bg))
                        .border_1()
                        .border_color(c(p.hairline))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .font_family(FONT_MONO)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    dim_box("custom-w-box", "W", w_display, w_active).on_click(
                                        cx.listener(move |this, _, _, cx| {
                                            this.select_custom_axis(CustomAxis::Width, out_w, cx);
                                        }),
                                    ),
                                )
                                .child(div().text_size(px(11.0)).text_color(c(p.muted)).child("×"))
                                .child(
                                    dim_box("custom-h-box", "H", h_display, h_active).on_click(
                                        cx.listener(move |this, _, _, cx| {
                                            this.select_custom_axis(CustomAxis::Height, out_h, cx);
                                        }),
                                    ),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .id("custom-dim-dec")
                                        .w(px(26.0))
                                        .h(px(26.0))
                                        .rounded(px(3.0))
                                        .border_1()
                                        .border_color(c(p.hairline))
                                        .bg(c(p.paper_bg))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_size(px(12.0))
                                        .text_color(c(p.ink))
                                        .when(!is_running, |b| {
                                            b.cursor_pointer()
                                                .hover(move |s| s.border_color(c(p.ink)))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.set_custom_value(
                                                        active_val.saturating_sub(64),
                                                        cx,
                                                    );
                                                }))
                                        })
                                        .child("−"),
                                )
                                .child(
                                    div()
                                        .id("custom-dim-inc")
                                        .w(px(26.0))
                                        .h(px(26.0))
                                        .rounded(px(3.0))
                                        .border_1()
                                        .border_color(c(p.hairline))
                                        .bg(c(p.paper_bg))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_size(px(12.0))
                                        .text_color(c(p.ink))
                                        .when(!is_running, |b| {
                                            b.cursor_pointer()
                                                .hover(move |s| s.border_color(c(p.ink)))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.set_custom_value(
                                                        active_val.saturating_add(64),
                                                        cx,
                                                    );
                                                }))
                                        })
                                        .child("+"),
                                ),
                        ),
                )
            })
    }

    fn render_step_button(
        &self,
        p: Palette,
        id: &'static str,
        glyph: &'static str,
        delta: isize,
        enabled: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .w(px(42.0))
            .h(px(42.0))
            .rounded(px(4.0))
            .border_1()
            .border_color(c(p.hairline))
            .flex()
            .items_center()
            .justify_center()
            .text_size(px(20.0))
            .text_color(if enabled {
                c(p.ink)
            } else {
                c(p.tick_inactive)
            })
            .when(enabled, |d| {
                d.cursor_pointer()
                    .hover(move |s| s.bg(c(p.surface_bg)).border_color(c(p.ink)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.step_resolution(delta, cx);
                    }))
            })
            .child(glyph)
    }

    fn render_format_row(
        &self,
        p: Palette,
        is_video: bool,
        is_running: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let label = if is_video { "02 ENCODER" } else { "02 FORMAT" };
        let chips = if is_video {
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
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !this.is_running() {
                            this.video_codec = codec;
                            this.persist_settings();
                            cx.notify();
                        }
                    }))
                }))
                .into_any_element()
        } else {
            div()
                .flex()
                .gap(px(2.0))
                .font_family(FONT_MONO)
                .children(ImageFormat::ALL.into_iter().map(|fmt| {
                    let active = self.image_format == fmt;
                    let fmt_label = fmt.label().to_ascii_uppercase();
                    segment_chip(
                        p,
                        SharedString::from(format!("fmt-{fmt_label}")),
                        fmt_label,
                        active,
                        is_running,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !this.is_running() {
                            this.image_format = fmt;
                            this.persist_settings();
                            cx.notify();
                        }
                    }))
                }))
                .into_any_element()
        };

        control_row(p, label).child(chips)
    }

    fn render_model_row(
        &self,
        p: Palette,
        is_running: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        control_row(p, "03 MODEL")
            .relative()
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
                                    .child(div().truncate().child(self.model.display_label())),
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
            .when(self.model_menu_open && !is_running, |d| {
                d.child(self.render_model_dropdown(p, cx))
            })
            .when(self.model_info_open, |d| {
                d.child(self.render_model_info_popover(p))
            })
    }

    fn render_model_dropdown(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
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
                    .text_color(if active { c(p.paper_bg) } else { c(p.ink) })
                    .when(!active, |item| item.hover(move |s| s.bg(c(p.surface_bg))))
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
                            .child(div().text_size(px(10.5)).truncate().child(label)),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .text_size(px(9.0))
                            .text_color(if active { c(p.surface_bg) } else { c(p.muted) })
                            .child(tag),
                    )
            }))
    }

    fn render_model_info_popover(&self, p: Palette) -> impl IntoElement {
        let cached = is_model_cached(&self.model);
        let intensity = self.model.intensity();
        let cache_badge = if cached {
            "CACHED LOCALLY"
        } else {
            "AUTO-DOWNLOAD ON RUN"
        };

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
                            .child(format!("{:.1} MB", self.model.approx_size_mb())),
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
                    .text_color(if cached { c(p.success) } else { c(p.muted) })
                    .child(format!("{} · {cache_badge}", intensity.vram_hint())),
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
                    .child(legend_item(p, ResourceIntensity::Balanced, "Balanced"))
                    .child(legend_item(p, ResourceIntensity::Heavy, "Heavy")),
            )
    }

    fn render_interpolate_row(
        &self,
        p: Palette,
        is_running: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        control_row(p, "04 INTERPOLATE").child(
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
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !this.is_running() {
                            this.target_fps = fps_opt;
                            this.persist_settings();
                            cx.notify();
                        }
                    }))
                })),
        )
    }
}
