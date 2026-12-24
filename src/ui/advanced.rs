use crate::config::{AudioMode, QualityPreset, TileSizeOption};
use crate::models::{cached_models_summary, models_dir};
use crate::ui::app::VeloxApp;
use crate::ui::components::{advanced_row, compact_chip, format_bytes};
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{Context, SharedString, div, prelude::*, px};
use std::path::Path;

impl VeloxApp {
    pub(super) fn render_advanced_section(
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
            .map(str::to_ascii_uppercase)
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
                        if this.advanced_open {
                            this.scroll_handle.scroll_to_bottom();
                        }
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
                        .child(advanced_row(p, "TILE SIZE").child(div().flex().gap(px(2.0)).children(
                            TileSizeOption::ALL.into_iter().map(|tile| {
                                let active = self.advanced.tile_size == tile;
                                compact_chip(
                                    p,
                                    SharedString::from(format!("tile-{}", tile.label())),
                                    tile.label(),
                                    active,
                                    is_running,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.is_running() {
                                        this.advanced.tile_size = tile;
                                        this.persist_settings();
                                        cx.notify();
                                    }
                                }))
                            }),
                        )))
                        .child(advanced_row(p, "QUALITY").child(div().flex().gap(px(2.0)).children(
                            QualityPreset::ALL.into_iter().map(|q| {
                                let active = self.advanced.quality == q;
                                compact_chip(
                                    p,
                                    SharedString::from(format!("qual-{}", q.label())),
                                    q.label(),
                                    active,
                                    is_running,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.is_running() {
                                        this.advanced.quality = q;
                                        this.persist_settings();
                                        cx.notify();
                                    }
                                }))
                            }),
                        )))
                        .when(is_video, |row| {
                            row.child(advanced_row(p, "AUDIO").child(
                                div().flex().gap(px(2.0)).children(
                                    AudioMode::ALL.into_iter().map(|mode| {
                                        let active = self.advanced.audio == mode;
                                        compact_chip(
                                            p,
                                            SharedString::from(format!("aud-{}", mode.label())),
                                            mode.label(),
                                            active,
                                            is_running,
                                        )
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            if !this.is_running() {
                                                this.advanced.audio = mode;
                                                this.persist_settings();
                                                cx.notify();
                                            }
                                        }))
                                    }),
                                ),
                            ))
                        })
                        .child(
                            advanced_row(p, "OUTPUT DIR").child(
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
                                    .when(self.advanced.output_dir.is_some() && !is_running, |b| {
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
                                                    s.bg(c(p.surface_hover)).text_color(c(p.ink))
                                                })
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.advanced.output_dir = None;
                                                    this.persist_settings();
                                                    cx.notify();
                                                }))
                                                .child("×"),
                                        )
                                    }),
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
}
