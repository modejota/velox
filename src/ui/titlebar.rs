use crate::ui::app::VeloxApp;
use crate::ui::theme::{FONT_MONO, FONT_SANS, Palette, c};
use gpui::{Context, Div, FontWeight, Stateful, WindowControlArea, div, prelude::*, px};

fn window_control_btn(p: Palette, id: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(40.0))
        .h(px(36.0))
        .rounded(px(4.0))
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .text_color(c(p.muted))
        .hover(move |s| s.bg(c(p.surface_bg)).text_color(c(p.ink)))
}

impl VeloxApp {
    pub(super) fn render_titlebar(&self, p: Palette, cx: &mut Context<Self>) -> impl IntoElement {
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
                            .hover(move |s| {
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
                        window_control_btn(p, "win-minimize-btn")
                            .on_click(|_, window, _| {
                                window.minimize_window();
                            })
                            .child(div().w(px(10.0)).h(px(1.5)).bg(c(p.muted))),
                    )
                    .child(
                        window_control_btn(p, "win-close-btn")
                            .font_family(FONT_SANS)
                            .text_size(px(16.0))
                            .on_click(|_, window, _| {
                                window.remove_window();
                            })
                            .child("×"),
                    ),
            )
    }
}
