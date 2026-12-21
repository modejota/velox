use gpui::{Rgba, rgb};

/// "Paper × Dial" warm tactile light palette
pub const PAPER_BG: u32 = 0xF5F4F0;
pub const SURFACE_BG: u32 = 0xEDEBE5;
pub const SURFACE_HOVER: u32 = 0xE6E3DB;
pub const DISABLED_BG: u32 = 0xE4E2DC;

pub const INK: u32 = 0x111110;
pub const INK_HOVER: u32 = 0x262624;
pub const MUTED: u32 = 0x5C5B57;
pub const HAIRLINE: u32 = 0xDEDCD5;
pub const TICK_INACTIVE: u32 = 0xB9B6AE;

pub const SUCCESS: u32 = 0x166534;
pub const SUCCESS_BG: u32 = 0xE7F1EA;

pub const DANGER: u32 = 0xB91C1C;
pub const DANGER_BG: u32 = 0xF7E8E8;

#[inline]
pub fn c(hex: u32) -> Rgba {
    rgb(hex)
}
