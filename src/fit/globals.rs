//! What fitting measures once per face instance: the script of each glyph
//! and, for each script the face covers, its blue zones and standard stem
//! height from its reference characters (`scripts`), as the FreeType
//! auto-hinter's global analysis measures them ("Blue Zones": the median
//! flat and round extrema of a zone's characters give its reference and
//! overshoot), and each CFF Private DICT's validated alignment zones; and
//! what it derives from those at a size.

use super::super::outline::Command;
use super::super::tables::cff::{MAX_BLUE_VALUES, MAX_OTHER_BLUES};
use super::super::unicode::props;
use super::autofit;
use super::blues::{self, Blues};
use super::points::{Points, curve_extrema, next, previous};
use super::round;
use super::scripts::{SCRIPTS, Script};

/// A blue zone in font units: a top zone's overshoot lies at or above its
/// reference, a bottom zone's at or below.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zone {
    pub top: bool,
    pub reference: f32,
    pub overshoot: f32,
}

/// The fitting metrics of one script in a face.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Style {
    pub zones: Vec<Zone>,
    /// The standard stem height in font units.
    pub standard: Option<f32>,
}

/// The style of glyphs of no analysed script: no zones.
const NO_STYLE: u8 = 0;
/// A glyph no character maps to, which takes the face's main style.
const UNSET: u8 = u8::MAX;

/// The most decoder work ([`crate::outline::Work`]) the loads of one face
/// instance's reference glyphs may take together, past which the
/// characters left count as ones the face lacks: 2²⁵ units, at most about
/// 4,3 × 10⁹ instructions with their measuring, 2,3 times the 14.460.012
/// of the heaviest real face measured, Handjet at a corner of its design
/// space.
pub const MAX_REFERENCE_WORK: u64 = 1 << 25;

/// Draws a glyph in font units within a limit of decoder work, giving
/// whether it did and the work it took.
type Load<'a> = dyn FnMut(u16, u64, &mut Vec<Command>) -> (bool, u64) + 'a;

/// A face instance's fitting metrics.
#[derive(Debug, Default)]
pub struct Globals {
    units_per_em: f32,
    styles: Vec<Style>,
    glyph_style: Vec<u8>,
    blues: Vec<Blues>,
    reference_work: u64,
}

/// A zone at a size: in font units, and its reference and overshoot
/// fitted to whole pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledZone {
    pub top: bool,
    pub reference: f32,
    pub overshoot: f32,
    pub fitted_reference: f32,
    pub fitted_overshoot: f32,
}

/// A style at a size: its zones, and its standard stem height in pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScaledStyle {
    pub zones: Vec<ScaledZone>,
    pub standard: Option<f32>,
}

/// A face instance's styles at a size of `scale` pixels per font unit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scaled {
    scale: f32,
    styles: Vec<ScaledStyle>,
}

impl Scaled {
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Style `index`, or no style past them. O(1).
    pub fn style(&self, index: usize) -> &ScaledStyle {
        static NONE: ScaledStyle = ScaledStyle {
            zones: Vec::new(),
            standard: None,
        };
        self.styles.get(index).unwrap_or(&NONE)
    }
}

/// The ISO 15924 code fitting reads `c`'s script as: its Script property,
/// with Georgian's Asomtavruli and Nuskhuri as Khutsuri. O(1).
fn script_code(c: char) -> [u8; 4] {
    if matches!(u32::from(c), 0x10a0..=0x10cf | 0x2d00..=0x2d2f) {
        return *b"Geok";
    }
    props::script_code(props::get(c).script)
}

/// The index in [`SCRIPTS`] of the script coded `code`. O(scripts).
fn script_index(code: [u8; 4]) -> Option<usize> {
    SCRIPTS
        .iter()
        .position(|script| script.codes.contains(&code))
}

impl Globals {
    /// The most bytes the metrics of a face of `glyph_count` glyphs and
    /// `fonts` CFF Private DICTs take: a byte for each glyph, and every
    /// script's style and every DICT's zones. O(1).
    pub fn most_bytes(glyph_count: u16, fonts: usize) -> usize {
        const STYLES: usize = {
            let (mut zones, mut script) = (0, 0);
            while script < SCRIPTS.len() {
                zones += SCRIPTS[script].zones.len();
                script += 1;
            }
            (SCRIPTS.len() + 1) * size_of::<Style>() + zones * size_of::<Zone>()
        };
        const FONT: usize =
            size_of::<Blues>() + (MAX_BLUE_VALUES + MAX_OTHER_BLUES) / 2 * size_of::<blues::Zone>();
        usize::from(glyph_count) + STYLES + fonts * FONT
    }

    /// Measures a face of `units_per_em` and `glyph_count` glyphs:
    /// `mappings` calls its argument with characters and the glyphs the
    /// face's `cmap` maps them to, `glyph` maps a character, `load` draws
    /// a glyph in font units at the instance within a limit of decoder
    /// work, giving whether it did and the work it took, together at most
    /// [`MAX_REFERENCE_WORK`], and `blues` are its CFF Private DICTs'
    /// zones. A glyph takes the script of the first character of a listed
    /// script `mappings` gives it, and a glyph of none the script most
    /// glyphs take. O(n × c + g + Σ (l_r + p_r log p_r)) for n mapped
    /// characters, c ≤ 5 codes of each of the 54 scripts looked up where
    /// the script changes, g glyphs, and each reference glyph's load l_r
    /// and points p_r.
    pub fn new(
        units_per_em: u16,
        glyph_count: u16,
        mappings: impl FnOnce(&mut dyn FnMut(u32, u16)),
        glyph: &dyn Fn(char) -> Option<u16>,
        load: &mut Load,
        blues: Vec<Blues>,
    ) -> Globals {
        let mut script_of_glyph = vec![UNSET; usize::from(glyph_count)];
        let mut counts = vec![0u32; SCRIPTS.len()];
        let mut last: Option<([u8; 4], Option<usize>)> = None;
        mappings(&mut |c, id| {
            let Some(c) = char::from_u32(c) else {
                return;
            };
            let Some(slot) = script_of_glyph.get_mut(usize::from(id)) else {
                return;
            };
            if *slot != UNSET {
                return;
            }
            let code = script_code(c);
            let index = match last {
                Some((last_code, index)) if last_code == code => index,
                _ => {
                    let index = script_index(code);
                    last = Some((code, index));
                    index
                }
            };
            if let Some(index) = index {
                *slot = index as u8;
                counts[index] += 1;
            }
        });
        let units = f32::from(units_per_em);
        let mut measure = Measure {
            units_per_em: units,
            glyph,
            load,
            work: 0,
            commands: Vec::new(),
            points: Points::default(),
            autofit: autofit::Scratch::default(),
        };
        // Style 0 is no script's; then one per script the face covers.
        let covered = counts.iter().filter(|&&count| count > 0).count();
        let mut styles = Vec::with_capacity(1 + covered);
        styles.push(Style::default());
        let mut style_of_script = vec![NO_STYLE; SCRIPTS.len()];
        for (index, script) in SCRIPTS.iter().enumerate() {
            if counts[index] > 0 {
                style_of_script[index] = styles.len() as u8;
                styles.push(measure.style(script));
            }
        }
        let main = (0..SCRIPTS.len())
            .filter(|&index| counts[index] > 0)
            .max_by_key(|&index| (counts[index], std::cmp::Reverse(index)))
            .map_or(NO_STYLE, |index| style_of_script[index]);
        let glyph_style = script_of_glyph
            .into_iter()
            .map(|script| match script {
                UNSET => main,
                index => style_of_script[usize::from(index)],
            })
            .collect();
        Globals {
            units_per_em: units,
            styles,
            glyph_style,
            blues,
            reference_work: measure.work,
        }
    }

    /// The decoder work the reference glyphs' loads took, which passes
    /// [`MAX_REFERENCE_WORK`] by at most the last one's step past its
    /// limit. O(1).
    pub fn reference_work(&self) -> u64 {
        self.reference_work
    }

    pub fn units_per_em(&self) -> f32 {
        self.units_per_em
    }

    /// The style of `glyph`. O(1).
    pub fn style_of(&self, glyph: u16) -> usize {
        usize::from(
            self.glyph_style
                .get(usize::from(glyph))
                .copied()
                .unwrap_or(NO_STYLE),
        )
    }

    /// The styles, the first of no script.
    pub fn styles(&self) -> &[Style] {
        &self.styles
    }

    /// The alignment zones of CFF Private DICT `font`, none past them.
    /// O(1).
    pub fn blues(&self, font: usize) -> &Blues {
        static NONE: Blues = Blues {
            zones: Vec::new(),
            scale: blues::DEFAULT_BLUE_SCALE,
            shift: blues::DEFAULT_BLUE_SHIFT,
            fuzz: blues::DEFAULT_BLUE_FUZZ,
        };
        self.blues.get(font).unwrap_or(&NONE)
    }

    /// The styles at `scale` pixels per font unit: each zone's reference
    /// rounded to a whole pixel, and its overshoot on the same pixel while
    /// the zone is under 3/4 pixel tall, else the zone's height rounded
    /// from it. O(z) for z zones.
    pub fn scaled(&self, scale: f32) -> Scaled {
        let styles = self
            .styles
            .iter()
            .map(|style| ScaledStyle {
                zones: style
                    .zones
                    .iter()
                    .map(|zone| {
                        let fitted_reference = round(zone.reference * scale);
                        let height = (zone.overshoot - zone.reference) * scale;
                        let fitted_overshoot = if height.abs() < 0.75 {
                            fitted_reference
                        } else {
                            fitted_reference + round(height)
                        };
                        ScaledZone {
                            top: zone.top,
                            reference: zone.reference,
                            overshoot: zone.overshoot,
                            fitted_reference,
                            fitted_overshoot,
                        }
                    })
                    .collect(),
                standard: style.standard.map(|standard| standard * scale),
            })
            .collect();
        Scaled { scale, styles }
    }
}

/// What measuring the reference characters reuses.
struct Measure<'a> {
    units_per_em: f32,
    glyph: &'a dyn Fn(char) -> Option<u16>,
    load: &'a mut Load<'a>,
    /// The decoder work the loads took so far.
    work: u64,
    commands: Vec<Command>,
    points: Points,
    autofit: autofit::Scratch,
}

/// The median of `values`, which it sorts. O(n log n).
fn median(values: &mut [f32]) -> Option<f32> {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied()
}

impl Measure<'_> {
    /// Loads the glyph of `c` into the points, `false` without one or
    /// without work left for it. O(its points).
    fn load(&mut self, c: char) -> bool {
        let left = MAX_REFERENCE_WORK.saturating_sub(self.work);
        if left == 0 {
            return false;
        }
        let Some(glyph) = (self.glyph)(c) else {
            return false;
        };
        self.commands.clear();
        let (loaded, work) = (self.load)(glyph, left, &mut self.commands);
        self.work += work;
        if !loaded {
            return false;
        }
        self.points.load(&self.commands);
        !self.points.is_empty()
    }

    /// The zones and standard stem height of `script` in the face. O(Σ
    /// p_r log p_r) over its reference glyphs.
    fn style(&mut self, script: &Script) -> Style {
        let mut style = Style {
            zones: Vec::with_capacity(script.zones.len()),
            standard: None,
        };
        let mut heights = Vec::new();
        for c in script.standard.chars() {
            if self.load(c) {
                autofit::stem_heights(
                    &self.points,
                    self.units_per_em,
                    &mut self.autofit,
                    &mut heights,
                );
            }
        }
        heights.retain(|&height| height > 0.0);
        style.standard = median(&mut heights);
        for zone in script.zones {
            let (mut flats, mut rounds) = (Vec::new(), Vec::new());
            for c in zone.characters.chars() {
                if !self.load(c) {
                    continue;
                }
                if let Some((y, round)) = extremum(&self.points, zone.top, self.units_per_em) {
                    if round && !zone.flat_only {
                        rounds.push(y);
                    } else if !round {
                        flats.push(y);
                    }
                }
            }
            let flat = median(&mut flats);
            let round = median(&mut rounds);
            let Some(reference) = flat.or(round) else {
                continue;
            };
            let overshoot = round.unwrap_or(reference);
            let overshoot = if zone.top {
                overshoot.max(reference)
            } else {
                overshoot.min(reference)
            };
            style.zones.push(Zone {
                top: zone.top,
                reference,
                overshoot,
            });
        }
        style
    }
}

/// The highest y of the outline `points` draws when `top`, else the
/// lowest, and whether it is round: inside a curve, or at on-curve points
/// whose neighbours before and after are both control points. O(p).
fn extremum(points: &Points, top: bool, units_per_em: f32) -> Option<(f32, bool)> {
    let sign = if top { 1.0 } else { -1.0 };
    let on = on_curve_extremum(points, sign, units_per_em);
    let mut inside: Option<f32> = None;
    for contour in &points.contours {
        curve_extrema(points, contour, |y, _, _, _, _| {
            if inside.is_none_or(|best| sign * y > sign * best) {
                inside = Some(y);
            }
        });
    }
    let tolerance = units_per_em / 512.0;
    match (on, inside) {
        (Some((y, _)), Some(curve)) if sign * (curve - y) > tolerance => Some((curve, true)),
        (None, Some(curve)) => Some((curve, true)),
        (on, _) => on,
    }
}

/// [`extremum`] among the on-curve points, `sign` 1 for the highest and −1
/// for the lowest. O(p).
fn on_curve_extremum(points: &Points, sign: f32, units_per_em: f32) -> Option<(f32, bool)> {
    let mut best: Option<(usize, usize)> = None;
    for (contour_index, contour) in points.contours.iter().enumerate() {
        for point in contour.clone() {
            if points.on[point]
                && best.is_none_or(|(_, b)| sign * points.y[point] > sign * points.y[b])
            {
                best = Some((contour_index, point));
            }
        }
    }
    let (contour_index, point) = best?;
    let contour = &points.contours[contour_index];
    let y = points.y[point];
    let tolerance = units_per_em / 512.0;
    let at = |p: usize| points.on[p] && (points.y[p] - y).abs() <= tolerance;
    let (mut first, mut last) = (point, point);
    for _ in 1..contour.len() {
        let before = previous(first, contour);
        if before == last || !at(before) {
            break;
        }
        first = before;
    }
    for _ in 1..contour.len() {
        let after = next(last, contour);
        if after == first || !at(after) {
            break;
        }
        last = after;
    }
    let round = !points.on[previous(first, contour)] && !points.on[next(last, contour)];
    Some((y, round))
}
