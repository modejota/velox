use crate::ui::app::VeloxApp;
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{
    Context, MouseButton, MouseDownEvent, MouseMoveEvent, ObjectFit, ScrollWheelEvent,
    SharedString, div, img, prelude::*, px, relative,
};
use std::path::Path;

const COMPARE_PAD_X: f32 = 24.0;
const ZOOM_LEVELS: [f32; 3] = [1.0, 2.0, 4.0];

impl VeloxApp {
    pub(super) fn set_compare_zoom(&mut self, zoom: f32, cx: &mut Context<Self>) {
        let clamped = zoom.clamp(1.0, 4.0);
        self.compare_zoom = clamped;
        if clamped <= 1.01 {
            self.compare_pan = (0.0, 0.0);
        } else {
            self.clamp_compare_pan();
        }
        cx.notify();
    }

    fn clamp_compare_pan(&mut self) {
        let max_pan = ((self.compare_zoom - 1.0) * 0.5).max(0.0);
        self.compare_pan.0 = self.compare_pan.0.clamp(-max_pan, max_pan);
        self.compare_pan.1 = self.compare_pan.1.clamp(-max_pan, max_pan);
    }

    pub(super) fn update_compare_split(
        &mut self,
        window_x: f32,
        viewport_w: f32,
        cx: &mut Context<Self>,
    ) {
        let ratio = ((window_x - COMPARE_PAD_X) / viewport_w.max(1.0)).clamp(0.04, 0.96);
        self.compare_split = ratio;
        cx.notify();
    }

    pub(super) fn render_compare_overlay(
        &self,
        p: Palette,
        before_path: &Path,
        after_path: &Path,
        viewport_w: f32,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let view_w = (viewport_w - COMPARE_PAD_X * 2.0).max(200.0);
        let split = self.compare_split;
        let zoom = self.compare_zoom;
        let pct = (split * 100.0).round() as u32;
        let before_width = view_w * split;

        // Scaled image layer offset (pan in normalized fraction of viewport).
        let offset_x = -(zoom - 1.0) * 0.5 + self.compare_pan.0;
        let offset_y = -(zoom - 1.0) * 0.5 + self.compare_pan.1;

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .flex()
            .flex_col()
            .gap(px(10.0))
            .pt(px(4.0))
            .px(px(COMPARE_PAD_X))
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
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .children(ZOOM_LEVELS.into_iter().map(|z| {
                                let active = (zoom - z).abs() < 0.05;
                                let label = format!("{z:.0}×");
                                div()
                                    .id(SharedString::from(format!("cmp-zoom-{label}")))
                                    .px(px(6.0))
                                    .py(px(3.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .text_size(px(10.0))
                                    .bg(if active { c(p.ink) } else { c(p.surface_bg) })
                                    .text_color(if active { c(p.paper_bg) } else { c(p.muted) })
                                    .hover(move |s| {
                                        if active { s } else { s.text_color(c(p.ink)) }
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_compare_zoom(z, cx);
                                    }))
                                    .child(label)
                            }))
                            .child(
                                div()
                                    .id("close-compare-btn")
                                    .ml(px(4.0))
                                    .px(px(9.0))
                                    .py(px(3.0))
                                    .rounded(px(3.0))
                                    .border_1()
                                    .border_color(c(p.ink))
                                    .cursor_pointer()
                                    .text_size(px(10.0))
                                    .text_color(c(p.ink))
                                    .hover(move |s| s.bg(c(p.surface_bg)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.compare_open = false;
                                        cx.notify();
                                    }))
                                    .child("CLOSE"),
                            ),
                    ),
            )
            .child(
                div()
                    .id("compare-viewport")
                    .relative()
                    .w(px(view_w))
                    .flex_1()
                    .min_h_0()
                    .rounded(px(4.0))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(p.ink))
                    .bg(c(p.surface_bg))
                    .cursor_ew_resize()
                    .on_scroll_wheel(cx.listener(|this, ev: &ScrollWheelEvent, _window, cx| {
                        let dy: f32 = ev.delta.pixel_delta(px(24.0)).y.into();
                        let next = if dy > 0.0 {
                            this.compare_zoom * 1.25
                        } else if dy < 0.0 {
                            this.compare_zoom / 1.25
                        } else {
                            this.compare_zoom
                        };
                        this.set_compare_zoom(next, cx);
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, ev: &MouseDownEvent, _window, cx| {
                            let x: f32 = ev.position.x.into();
                            let y: f32 = ev.position.y.into();
                            this.compare_last_mouse = Some((x, y));
                            if !ev.modifiers.shift {
                                this.update_compare_split(x, view_w, cx);
                            }
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(|this, ev: &MouseDownEvent, _window, cx| {
                            let x: f32 = ev.position.x.into();
                            let y: f32 = ev.position.y.into();
                            this.compare_last_mouse = Some((x, y));
                            cx.notify();
                        }),
                    )
                    .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _window, cx| {
                        let x: f32 = ev.position.x.into();
                        let y: f32 = ev.position.y.into();
                        let is_pan = ev.pressed_button == Some(MouseButton::Right)
                            || (ev.pressed_button == Some(MouseButton::Left)
                                && ev.modifiers.shift);
                        if is_pan && this.compare_zoom > 1.01 {
                            if let Some((lx, ly)) = this.compare_last_mouse {
                                this.compare_pan.0 += (x - lx) / view_w.max(1.0);
                                this.compare_pan.1 += (y - ly) / view_w.max(1.0);
                                this.clamp_compare_pan();
                                cx.notify();
                            }
                            this.compare_last_mouse = Some((x, y));
                        } else if ev.pressed_button == Some(MouseButton::Left) {
                            this.compare_last_mouse = Some((x, y));
                            this.update_compare_split(x, view_w, cx);
                        }
                    }))
                    .child(
                        div()
                            .absolute()
                            .left(relative(offset_x))
                            .top(relative(offset_y))
                            .w(px(view_w * zoom))
                            .h(relative(zoom))
                            .child(
                                img(after_path.to_path_buf())
                                    .w_full()
                                    .h_full()
                                    .object_fit(ObjectFit::Contain),
                            ),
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
                                div()
                                    .absolute()
                                    .left(px(view_w * offset_x))
                                    .top(relative(offset_y))
                                    .w(px(view_w * zoom))
                                    .h(relative(zoom))
                                    .child(
                                        img(before_path.to_path_buf())
                                            .w_full()
                                            .h_full()
                                            .object_fit(ObjectFit::Contain),
                                    ),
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
                    .text_size(px(9.5))
                    .text_color(c(p.muted))
                    .child("DRAG: SCRUB · WHEEL: ZOOM · RIGHT-DRAG / SHIFT+DRAG: PAN"),
            )
    }
}
