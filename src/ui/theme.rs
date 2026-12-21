use crate::config::ThemeMode;
use gpui::{Rgba, rgb};

/// Full color palette supporting both "Paper" (warm light) and "Obsidian" (crisp dark) modes.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub paper_bg: u32,
    pub surface_bg: u32,
    pub surface_hover: u32,
    pub disabled_bg: u32,
    pub ink: u32,
    pub ink_hover: u32,
    pub muted: u32,
    pub hairline: u32,
    pub tick_inactive: u32,
    pub success: u32,
    pub success_bg: u32,
    pub danger: u32,
    pub danger_bg: u32,
    pub dot_light: u32,
    pub dot_balanced: u32,
    pub dot_heavy: u32,
}

impl Palette {
    pub const PAPER: Self = Self {
        paper_bg: 0xF5F4F0,
        surface_bg: 0xEDEBE5,
        surface_hover: 0xE6E3DB,
        disabled_bg: 0xE4E2DC,
        ink: 0x111110,
        ink_hover: 0x262624,
        muted: 0x5C5B57,
        hairline: 0xDEDCD5,
        tick_inactive: 0xB9B6AE,
        success: 0x166534,
        success_bg: 0xE7F1EA,
        danger: 0xB91C1C,
        danger_bg: 0xF7E8E8,
        dot_light: 0x15803D,
        dot_balanced: 0xB45309,
        dot_heavy: 0xB91C1C,
    };

    pub const OBSIDIAN: Self = Self {
        paper_bg: 0x0D0E11,
        surface_bg: 0x15171C,
        surface_hover: 0x1E2129,
        disabled_bg: 0x1A1D24,
        ink: 0xF2F1EC,
        ink_hover: 0xD8D7D0,
        muted: 0x8F8E88,
        hairline: 0x262932,
        tick_inactive: 0x454954,
        success: 0x4ADE80,
        success_bg: 0x11261B,
        danger: 0xF87171,
        danger_bg: 0x2A1416,
        dot_light: 0x22C55E,
        dot_balanced: 0xF59E0B,
        dot_heavy: 0xEF4444,
    };

    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Paper => Self::PAPER,
            ThemeMode::Obsidian => Self::OBSIDIAN,
        }
    }
}

#[inline]
pub fn c(hex: u32) -> Rgba {
    rgb(hex)
}
