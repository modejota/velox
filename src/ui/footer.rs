use crate::ui::app::{JobState, VeloxApp};
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{AnyElement, Context, FontWeight, div, prelude::*, px, relative};

impl VeloxApp {
    pub(super) fn render_footer(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .child(self.render_status_banner(p, cx))
            .child(self.render_cta_button(p, cx))
    }

    fn render_status_banner(&self, p: Palette, cx: &mut Context<Self>) -> AnyElement {
        match &self.job_state {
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
                            .child(div().text_color(c(p.muted)).truncate().child(status.clone()))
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
                let is_batch = *completed_count > 1;
                let reveal_path = if is_batch {
                    output_path
                        .parent()
                        .map(std::path::Path::to_path_buf)
                        .unwrap_or_else(|| output_path.clone())
                } else {
                    output_path.clone()
                };
                let reveal_label = if is_batch { "OPEN FOLDER" } else { "SHOW FILE" };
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
                                            this.compare_zoom = 1.0;
                                            this.compare_pan = (0.0, 0.0);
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
                                    .child(reveal_label),
                            ),
                    )
                    .into_any_element()
            }
            JobState::Error(err) => div()
                .id("error-banner-scroll")
                .w_full()
                .max_h(px(110.0))
                .overflow_y_scroll()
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
        }
    }

    fn render_cta_button(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
        if self.is_running() {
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
            let show_clear = matches!(self.job_state, JobState::Done { .. });

            div()
                .id("cta-row")
                .w_full()
                .h(px(50.0))
                .flex_shrink_0()
                .flex()
                .items_center()
                .gap(px(8.0))
                .when(show_clear, |row| {
                    row.child(
                        div()
                            .id("clear-done-btn")
                            .h_full()
                            .px(px(16.0))
                            .flex_shrink_0()
                            .rounded(px(4.0))
                            .bg(c(p.surface_bg))
                            .border_1()
                            .border_color(c(p.hairline))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(14.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(c(p.ink))
                            .hover(move |s| {
                                s.bg(c(p.surface_hover)).border_color(c(p.ink))
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.clear_media(cx);
                            }))
                            .child("Clear"),
                    )
                })
                .child(
                    div()
                        .id("enhance-btn")
                        .flex_1()
                        .h_full()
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
                        ),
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
        }
    }
}
