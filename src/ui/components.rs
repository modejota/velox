use crate::config::ResourceIntensity;
use crate::ui::theme::{FONT_MONO, Palette, c};
use gpui::{Div, FontWeight, SharedString, Stateful, div, prelude::*, px};

pub(super) fn intensity_dot(p: Palette, intensity: ResourceIntensity) -> impl IntoElement {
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

pub(super) fn legend_item(
    p: Palette,
    intensity: ResourceIntensity,
    label: &'static str,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .child(intensity_dot(p, intensity))
        .child(label)
}

#[derive(Clone, Copy)]
pub(super) enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

pub(super) fn corner_bracket(p: Palette, corner: Corner) -> impl IntoElement {
    let base = div()
        .absolute()
        .w(px(16.0))
        .h(px(16.0))
        .border_color(c(p.ink));

    match corner {
        Corner::TopLeft => base
            .top(px(12.0))
            .left(px(12.0))
            .border_t(px(1.5))
            .border_l(px(1.5)),
        Corner::TopRight => base
            .top(px(12.0))
            .right(px(12.0))
            .border_t(px(1.5))
            .border_r(px(1.5)),
        Corner::BottomLeft => base
            .bottom(px(12.0))
            .left(px(12.0))
            .border_b(px(1.5))
            .border_l(px(1.5)),
        Corner::BottomRight => base
            .bottom(px(12.0))
            .right(px(12.0))
            .border_b(px(1.5))
            .border_r(px(1.5)),
    }
}

pub(super) fn spec_row(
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

pub(super) fn control_row(p: Palette, label: &'static str) -> Div {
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
                .child(label),
        )
}

pub(super) fn advanced_row(p: Palette, label: &'static str) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .text_size(px(10.5))
                .text_color(c(p.muted))
                .child(label),
        )
}

#[derive(Clone, Copy)]
struct ChipStyle {
    height: f32,
    pad_x: f32,
    radius: f32,
    font_size: f32,
    hover_bg: u32,
}

fn styled_chip(
    p: Palette,
    id: SharedString,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    style: ChipStyle,
) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(style.height))
        .px(px(style.pad_x))
        .rounded(px(style.radius))
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(style.font_size))
        .bg(if active { c(p.ink) } else { c(p.paper_bg) })
        .text_color(if active { c(p.paper_bg) } else { c(p.muted) })
        .when(!disabled, |d| {
            d.cursor_pointer().when(!active, |inactive| {
                inactive.hover(move |s| s.bg(c(style.hover_bg)).text_color(c(p.ink)))
            })
        })
        .child(label.into())
}

pub(super) fn segment_chip(
    p: Palette,
    id: SharedString,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
) -> Stateful<Div> {
    styled_chip(
        p,
        id,
        label,
        active,
        disabled,
        ChipStyle {
            height: 26.0,
            pad_x: 8.0,
            radius: 4.0,
            font_size: 11.5,
            hover_bg: p.surface_bg,
        },
    )
}

pub(super) fn compact_chip(
    p: Palette,
    id: SharedString,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
) -> Stateful<Div> {
    styled_chip(
        p,
        id,
        label,
        active,
        disabled,
        ChipStyle {
            height: 22.0,
            pad_x: 7.0,
            radius: 3.0,
            font_size: 10.0,
            hover_bg: p.surface_hover,
        },
    )
}

pub(super) fn format_bytes(bytes: u64) -> String {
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

#[cfg(test)]
mod tests {
    use super::format_bytes;

    #[test]
    fn formats_byte_units_cleanly() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2 KB");
        assert_eq!(format_bytes(3 * 1024 * 1024), "3.0 MB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GB");
    }
}
