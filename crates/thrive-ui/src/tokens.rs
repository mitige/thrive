#![forbid(unsafe_code)]

//! Strict zero-chroma `OKLab` monochrome design tokens, typography scale, and
//! window/panel geometry for `thrive-ui`.
//!
//! Honors MAGI anchor `magi_0003_f2d65c` and `spec/06-sober-rune-ui.md §2.2–§2.3`:
//! - Pure zero-chroma grayscale `OKLab` (`a = 0.0, b = 0.0`) in both dark and light modes.
//! - Full lowercase everywhere (`lc`).
//! - Zero middle-dot (`·`) separators.

use rune::Color;
use rune::tok::{Family, TextStyle};

pub const VIEWPORT_W: f32 = 1280.0;
pub const VIEWPORT_H: f32 = 760.0;
pub const MIN_W: f32 = 900.0;
pub const MIN_H: f32 = 580.0;
pub const TOP_BAR_H: f32 = 44.0;
pub const PANEL_HEADER_H: f32 = 36.0;
pub const PANEL_RADIUS: f32 = 12.0;
pub const PANEL_PADDING: f32 = 14.0;

/// Strict zero-chroma monochrome `OKLab` palette (`oklab(L, 0.0, 0.0, alpha)`).
#[derive(Clone, Copy, Debug)]
pub struct MonoTheme {
    pub bg: Color,
    pub surface: Color,
    pub surface_alt: Color,
    pub surface_hover: Color,
    pub surface_active: Color,
    pub border: Color,
    pub border_focus: Color,
    pub ink: Color,
    pub ink_secondary: Color,
    pub ink_muted: Color,
    pub ink_inverse: Color,
    pub fill_solid: Color,
    pub track: Color,
    pub grid_faint: Color,
    pub grid_mid: Color,
    pub shadow: Color,
}

impl MonoTheme {
    /// Constructs a pure zero-chroma `OKLab` gray (`a = 0.0, b = 0.0`).
    #[inline]
    pub fn gray(lightness: f32, alpha: f32) -> Color {
        Color::from_oklab([lightness.clamp(0.0, 1.0), 0.0, 0.0, alpha.clamp(0.0, 1.0)])
    }

    /// Returns the exact dark or light palette specified in `spec/06-sober-rune-ui.md §2.2`.
    pub fn for_appearance(dark: bool) -> Self {
        if dark {
            Self {
                bg: Self::gray(0.085, 1.00),
                surface: Self::gray(0.135, 0.84),
                surface_alt: Self::gray(0.180, 0.82),
                surface_hover: Self::gray(0.230, 0.90),
                surface_active: Self::gray(0.280, 0.96),
                border: Self::gray(0.285, 0.62),
                border_focus: Self::gray(0.760, 0.90),
                ink: Self::gray(0.960, 1.00),
                ink_secondary: Self::gray(0.700, 1.00),
                ink_muted: Self::gray(0.470, 1.00),
                ink_inverse: Self::gray(0.095, 1.00),
                fill_solid: Self::gray(0.945, 1.00),
                track: Self::gray(0.240, 0.85),
                grid_faint: Self::gray(0.950, 0.07),
                grid_mid: Self::gray(0.950, 0.16),
                shadow: Self::gray(0.000, 0.48),
            }
        } else {
            Self {
                bg: Self::gray(0.968, 1.00),
                surface: Self::gray(0.992, 0.86),
                surface_alt: Self::gray(0.945, 0.88),
                surface_hover: Self::gray(0.900, 0.94),
                surface_active: Self::gray(0.855, 0.98),
                border: Self::gray(0.820, 0.78),
                border_focus: Self::gray(0.240, 0.88),
                ink: Self::gray(0.110, 1.00),
                ink_secondary: Self::gray(0.400, 1.00),
                ink_muted: Self::gray(0.565, 1.00),
                ink_inverse: Self::gray(0.985, 1.00),
                fill_solid: Self::gray(0.115, 1.00),
                track: Self::gray(0.860, 0.90),
                grid_faint: Self::gray(0.120, 0.07),
                grid_mid: Self::gray(0.120, 0.16),
                shadow: Self::gray(0.000, 0.10),
            }
        }
    }

    /// All 16 palette tokens for automated zero-chroma verification.
    pub fn all_colors(self) -> [Color; 16] {
        [
            self.bg,
            self.surface,
            self.surface_alt,
            self.surface_hover,
            self.surface_active,
            self.border,
            self.border_focus,
            self.ink,
            self.ink_secondary,
            self.ink_muted,
            self.ink_inverse,
            self.fill_solid,
            self.track,
            self.grid_faint,
            self.grid_mid,
            self.shadow,
        ]
    }
}

/// Global typography sanitizer: strict lowercase everywhere and zero middle-dot (`·`) separators.
pub fn lc(s: &str) -> String {
    s.to_lowercase().replace('·', " ")
}

/// Panel header title: `12.5px`, weight `540`, line-height `18`.
pub const FONT_PANEL: TextStyle = TextStyle::new(12.5, 540.0).lh(18.0);
/// Body prose & row labels: `12.5px`, weight `420`, line-height `18`.
pub const FONT_BODY: TextStyle = TextStyle::new(12.5, 420.0).lh(18.0);
/// Compact control labels & chips: `11.5px`, weight `520`, line-height `16`.
pub const FONT_LABEL: TextStyle = TextStyle::new(11.5, 520.0).lh(16.0);
/// Key numeric readouts: `15.5px`, weight `600`, line-height `20`, tabular numerals.
pub const FONT_STAT: TextStyle = TextStyle::new(15.5, 600.0).lh(20.0).features("'tnum' 1");
/// Monospace numeric readouts: `11.0px`, weight `430`, line-height `16`, tabular numerals.
pub const FONT_MONO: TextStyle = TextStyle::new(11.0, 430.0)
    .lh(16.0)
    .family(Family::SystemMono)
    .features("'tnum' 1");
/// Compact tabular/axis indices: `10.5px`, weight `440`, line-height `15`, tabular numerals.
pub const FONT_MICRO: TextStyle = TextStyle::new(10.5, 440.0)
    .lh(15.0)
    .family(Family::SystemMono)
    .features("'tnum' 1");
