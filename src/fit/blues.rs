//! A CFF Private DICT's alignment zones, validated, and how they place
//! stem edges at a size (Adobe Type 1 Font Format, sections 5.3–5.8, to
//! which TN 5176's Private DICT operators refer).
//!
//! | Field | Validation |
//! |---|---|
//! | `BlueValues` | At most 7 pairs; the first a bottom zone (the baseline), the rest top zones |
//! | `OtherBlues` | At most 5 pairs, bottom zones |
//! | Pairs | An odd last value, a pair whose first value exceeds its second, a non-finite value, or a zone overlapping one before it (BlueValues, then OtherBlues) is dropped; values clamped to ±`limit` |
//! | `BlueScale` | Default 0,039625; a value that is not positive and finite takes the default; under 1 ÷ the tallest zone, so overshoots are suppressed only while every zone is under a pixel |
//! | `BlueShift` | Default 7; at least 0 |
//! | `BlueFuzz` | Default 1; at least 0, and at most (g − 1) ÷ 2 for the smallest gap g between zones, which must lie 2 × `BlueFuzz` + 1 apart |
//! | `StdHW`, `StemSnapH` | Finite positive widths up to `limit`, at most 12 from `StemSnapH` plus `StdHW`, sorted ascending and deduplicated |

use super::super::tables::cff::{HintValues, MAX_BLUE_VALUES, MAX_OTHER_BLUES, MAX_STEM_SNAPS};
use super::round;

pub const DEFAULT_BLUE_SCALE: f32 = 0.039625;
pub const DEFAULT_BLUE_SHIFT: f32 = 7.0;
pub const DEFAULT_BLUE_FUZZ: f32 = 1.0;

/// An alignment zone in font units: `low` to `high`, a top zone's flat
/// position its low end and a bottom zone's its high end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zone {
    pub top: bool,
    pub low: f32,
    pub high: f32,
}

impl Zone {
    /// The flat position: where features without overshoot lie.
    pub fn flat(&self) -> f32 {
        if self.top { self.low } else { self.high }
    }
}

/// A Private DICT's validated alignment zones and horizontal stem snap
/// widths, sorted by position and width respectively.
#[derive(Clone, Debug, PartialEq)]
pub struct Blues {
    pub zones: Vec<Zone>,
    pub scale: f32,
    pub shift: f32,
    pub fuzz: f32,
    /// Validated horizontal stem snap widths in font units (`StdHW` and
    /// `StemSnapH`), finite, positive, clamped to `limit`, sorted ascending,
    /// and deduplicated.
    pub stem_snap_h: Vec<f32>,
}

impl Default for Blues {
    fn default() -> Blues {
        Blues {
            zones: Vec::new(),
            scale: DEFAULT_BLUE_SCALE,
            shift: DEFAULT_BLUE_SHIFT,
            fuzz: DEFAULT_BLUE_FUZZ,
            stem_snap_h: Vec::new(),
        }
    }
}

impl Blues {
    /// `values` validated by the rules above, coordinates clamped to
    /// ±`limit` font units. O(z log z + s log s) for z ≤ 12 zones and
    /// s ≤ 13 stem snap widths.
    pub fn new(values: &HintValues, limit: f32) -> Blues {
        let mut zones = Vec::new();
        let pairs = |values: &[f32], max: usize| {
            values[..values.len().min(max)]
                .chunks_exact(2)
                .map(|pair| (pair[0], pair[1]))
                .collect::<Vec<_>>()
        };
        let blue_values = pairs(&values.blue_values, MAX_BLUE_VALUES);
        let other_blues = pairs(&values.other_blues, MAX_OTHER_BLUES);
        let all = blue_values
            .iter()
            .enumerate()
            .map(|(index, &pair)| (index > 0, pair))
            .chain(other_blues.iter().map(|&pair| (false, pair)));
        for (top, (low, high)) in all {
            if low.is_finite() && high.is_finite() && low <= high {
                zones.push(Zone {
                    top,
                    low: low.clamp(-limit, limit),
                    high: high.clamp(-limit, limit),
                });
            }
        }
        // In the order given, BlueValues' baseline first, a zone
        // overlapping one kept is dropped.
        let mut kept: Vec<Zone> = Vec::with_capacity(zones.len());
        for zone in zones {
            if kept.iter().all(|k| zone.low > k.high || zone.high < k.low) {
                kept.push(zone);
            }
        }
        kept.sort_by(|a, b| a.low.total_cmp(&b.low));
        let tallest = kept.iter().map(|z| z.high - z.low).fold(0.0, f32::max);
        let mut scale = values
            .blue_scale
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(DEFAULT_BLUE_SCALE);
        if tallest > 0.0 {
            scale = scale.min((1.0 - f32::EPSILON) / tallest);
        }
        let shift = values
            .blue_shift
            .filter(|s| s.is_finite())
            .unwrap_or(DEFAULT_BLUE_SHIFT)
            .clamp(0.0, limit);
        let mut fuzz = values
            .blue_fuzz
            .filter(|f| f.is_finite())
            .unwrap_or(DEFAULT_BLUE_FUZZ)
            .clamp(0.0, limit);
        for pair in kept.windows(2) {
            fuzz = fuzz.min(((pair[1].low - pair[0].high - 1.0) / 2.0).max(0.0));
        }
        let mut stem_snap_h = Vec::new();
        for &w in values.stem_snap_h.iter().take(MAX_STEM_SNAPS) {
            if w.is_finite() && w > 0.0 {
                stem_snap_h.push(w.min(limit));
            }
        }
        if let Some(hw) = values.std_hw.filter(|w| w.is_finite() && *w > 0.0) {
            let hw = hw.min(limit);
            if stem_snap_h.iter().all(|&s| (s - hw).abs() > 1e-4) {
                stem_snap_h.push(hw);
            }
        }
        stem_snap_h.sort_by(f32::total_cmp);
        stem_snap_h.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);
        Blues {
            zones: kept,
            scale,
            shift,
            fuzz,
            stem_snap_h,
        }
    }

    /// Where a stem edge at `edge` font units lands at `scale` pixels per
    /// font unit when an alignment zone of its side (`top` for a stem's
    /// upper edge) holds it within `BlueFuzz`, in pixels: below
    /// `BlueScale`'s size, the zone's optical midpoint rounded (baseline 0
    /// stays pinned at 0), which suppresses overshoot; above it, an edge
    /// `BlueShift` units or half a pixel or more past the flat position keeps
    /// an overshoot of at least a pixel. `None` outside every zone. O(z).
    #[inline(always)]
    pub fn place(&self, edge: f32, top: bool, scale: f32) -> Option<f32> {
        let mut found = None;
        for zone in &self.zones {
            if zone.low - self.fuzz > edge {
                break;
            }
            if zone.top == top && edge <= zone.high + self.fuzz {
                found = Some(zone);
                break;
            }
        }
        let zone = found?;
        if scale < self.scale {
            let target = if zone.flat() != 0.0 {
                0.5 * (zone.low + zone.high)
            } else {
                0.0
            };
            return Some(round(target * scale));
        }
        let flat = round(zone.flat() * scale);
        let past = if top {
            edge - zone.flat()
        } else {
            zone.flat() - edge
        };
        if past <= 0.0 || (past < self.shift && past * scale < 0.5) {
            return Some(flat);
        }
        let overshoot = round(past * scale).max(1.0);
        Some(if top {
            flat + overshoot
        } else {
            flat - overshoot
        })
    }
}
