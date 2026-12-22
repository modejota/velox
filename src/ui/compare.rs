use crate::ui::app::VeloxApp;
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{
    Context, MouseButton, MouseDownEvent, MouseMoveEvent, ObjectFit, div, img, prelude::*, px,
};
use std::path::Path;

const COMPARE_VIEW_WIDTH: f32 = 372.0;
const COMPARE_VIEW_LEFT_OFFSET: f32 = 24.0;

impl VeloxApp {
    pub(super) fn update_compare_split(&mut self, window_x: f32, cx: &mut Context<Self>) {
        let ratio = ((window_x - COMPARE_VIEW_LEFT_OFFSET) / COMPARE_VIEW_WIDTH).clamp(0.04, 0.96);
        self.compare_split = ratio;
        cx.notify();
    }

    pub(super) fn render_compare_overlay(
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
                            .hover(move |s| s.bg(c(p.surface_bg)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.compare_open = false;
                                cx.notify();
                            }))
                            .child("CLOSE (ESC)"),
                    ),
            )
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
                    .child(
                        img(after_path.to_path_buf())
                            .w(px(COMPARE_VIEW_WIDTH))
                            .h_full()
                            .object_fit(ObjectFit::Contain),
                    )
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
}
