//! What fitting measures once for each instance of a face: for each script,
//! when a glyph of its text first needs them, its blue zones and standard stem
//! height from its reference characters (`scripts`), as the FreeType
//! auto-hinter's global analysis measures them ("Blue Zones": the median flat
//! and round extrema of a zone's characters give its reference and overshoot),
//! and each CFF Private DICT's validated alignment zones; and what it derives
//! from those at a size.

use std::sync::OnceLock;

use super::super::tables::cff::{MAX_BLUE_VALUES, MAX_OTHER_BLUES};
use super::super::unicode::props::{self, Script};
use super::autofit;
use super::blues::{self, Blues};
use super::points::{Points, next, previous};
use super::scripts::{self, Characters, KHUTSURI, LATIN, REFERENCES};
use super::{Scratch, round};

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
    /// How far past a zone an edge may lie to align to it: 1/40 em.
    pub reach: f32,
}

/// The characters whose heights and stems, measured in a face, fit a glyph
/// that has no stem hints of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Reference(
    /// Their place in [`REFERENCES`].
    pub(super) u8,
);

/// Each script's place in [`REFERENCES`], by the script's number, and
/// Latin's for one without.
const PLACES: [u8; 256] = {
    let (mut places, mut place) = ([LATIN; 256], 0);
    while place < REFERENCES.len() {
        let mut scripts = REFERENCES[place].scripts;
        while let [script, rest @ ..] = scripts {
            places[*script as usize] = place as u8;
            scripts = rest;
        }
        place += 1;
    }
    places
};

/// A face instance's fitting metrics.
#[derive(Debug, Default)]
pub struct Globals {
    units_per_em: f32,
    blues: Vec<Blues>,
    styles: Styles,
}

/// The styles measured so far: the first, and those after it.
#[derive(Debug, Default)]
struct Styles(OnceLock<Box<(Reference, Style, Styles)>>);

/// A zone at a size. Its positions in font units run outward: up for a top
/// zone, down for a bottom one.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ScaledZone {
    reference: f32,
    overshoot: f32,
    /// The least and the greatest position that a flat edge aligns from,
    /// and a round one.
    flat: [f32; 2],
    round: [f32; 2],
    /// The whole pixels that the reference and the overshoot go to.
    fitted_reference: f32,
    fitted_overshoot: f32,
}

/// A style at a size: its bottom and its top zones, and its standard stem
/// height in pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScaledStyle {
    zones: [Vec<ScaledZone>; 2],
    pub standard: Option<f32>,
}

/// `y` along the outward direction of a top edge or zone, or a bottom one.
/// O(1).
fn outward(y: f32, top: bool) -> f32 {
    if top { y } else { -y }
}

impl Style {
    /// The style at `scale` pixels per font unit: each zone's reference
    /// rounded to a whole pixel, and its overshoot on the same pixel while
    /// the zone is under 3/4 pixel tall, else the zone's height rounded
    /// from it. O(z) for z zones.
    pub fn scaled(&self, scale: f32) -> ScaledStyle {
        let mut zones = [Vec::new(), Vec::new()];
        for zone in &self.zones {
            let fitted_reference = round(zone.reference * scale);
            let height = (zone.overshoot - zone.reference) * scale;
            let fitted_overshoot = if height.abs() < 0.75 {
                fitted_reference
            } else {
                fitted_reference + round(height)
            };
            let [reference, overshoot] =
                [zone.reference, zone.overshoot].map(|y| outward(y, zone.top));
            // A zone measured from round extrema alone holds round edges on
            // both sides of it.
            let below = if overshoot == reference {
                self.reach
            } else {
                0.0
            };
            zones[usize::from(zone.top)].push(ScaledZone {
                reference,
                overshoot,
                flat: [
                    reference - self.reach,
                    overshoot.max(reference + self.reach),
                ],
                round: [reference - below, overshoot + self.reach],
                fitted_reference,
                fitted_overshoot,
            });
        }
        ScaledStyle {
            zones,
            standard: self.standard.map(|standard| standard * scale),
        }
    }
}

impl ScaledStyle {
    /// The whole pixel that the zones move a top or bottom edge at `y`
    /// font units to, `round` or flat, by the zone whose reference is
    /// nearest among those that hold it. O(z).
    pub fn place(&self, y: f32, top: bool, round: bool) -> Option<f32> {
        let (y, mut nearest, mut place) = (outward(y, top), f32::INFINITY, None);
        for zone in &self.zones[usize::from(top)] {
            let [from, to] = if round { zone.round } else { zone.flat };
            let distance = (y - zone.reference).abs();
            if from <= y && y <= to && distance < nearest {
                nearest = distance;
                place = Some(if round && y - zone.reference > zone.overshoot - y {
                    zone.fitted_overshoot
                } else {
                    zone.fitted_reference
                });
            }
        }
        place
    }

    /// Whether `y` font units lies in reach of a zone. O(z).
    pub fn reaches(&self, y: f32) -> bool {
        [false, true].iter().any(|&top| {
            let (y, zones) = (outward(y, top), &self.zones[usize::from(top)]);
            zones
                .iter()
                .any(|zone| zone.flat[0] <= y && y <= zone.round[1])
        })
    }
}

impl Reference {
    /// Latin's, which also fit a glyph that no text names, such as one that a
    /// program has by its number alone.
    pub const LATIN: Reference = Reference(LATIN);

    /// What fits a glyph whose first character is `c` in text of `script`: the
    /// script's own characters; Khutsuri's for its letters, which Unicode
    /// counts as Georgian; and Latin's for a script without any listed, for
    /// text of no script, and for a character that every script uses, such as a
    /// digit or a currency sign, which so looks alike beside each of them. O(1).
    pub fn of(script: Script, c: char) -> Reference {
        match (script, c, props::script_extensions(c)) {
            (_, _, [Script::Common]) => Reference::LATIN,
            (Script::Georgian, '\u{10a0}'..='\u{10cf}' | '\u{2d00}'..='\u{2d2f}', _) => {
                Reference(KHUTSURI)
            }
            _ => Reference(PLACES[script as usize]),
        }
    }
}

impl Globals {
    /// The most bytes the metrics of a face with `fonts` CFF Private DICTs
    /// take: every script's style and every DICT's zones. O(1).
    pub fn most_bytes(fonts: usize) -> usize {
        const STYLES: usize = {
            let (mut zones, mut place) = (0, 0);
            while place < REFERENCES.len() {
                zones += REFERENCES[place].zones.len();
                place += 1;
            }
            REFERENCES.len() * size_of::<(Reference, Style, Styles)>() + zones * size_of::<Zone>()
        };
        const FONT: usize =
            size_of::<Blues>() + (MAX_BLUE_VALUES + MAX_OTHER_BLUES) / 2 * size_of::<blues::Zone>();
        STYLES + fonts * FONT
    }

    /// The metrics of a face of `units_per_em`, its scripts' not measured
    /// yet: `blues` are its CFF Private DICTs' zones. O(1).
    pub fn new(units_per_em: u16, blues: Vec<Blues>) -> Globals {
        Globals {
            units_per_em: f32::from(units_per_em),
            blues,
            styles: Styles::default(),
        }
    }

    pub fn units_per_em(&self) -> f32 {
        self.units_per_em
    }

    /// The style that `reference` gives, measured with `scratch` on the first
    /// call, and without zones where the face has none of its characters:
    /// `load` reads the points of a character's glyph in font units at the
    /// instance, `false` without one. In a face without Latin letters, its
    /// digits give Latin's zones, else the first other listed script that it
    /// has, so that its punctuation, and a script without reference characters,
    /// still stand on common heights. O(r) for r references measured, and once
    /// for each O(Σ (l_c + p_c log p_c)) for its characters' loads l_c and
    /// points p_c, and O(R) loads more for all R references in such a face.
    pub fn style(
        &self,
        reference: Reference,
        scratch: &mut Scratch,
        load: &mut dyn FnMut(char, &mut Points) -> bool,
    ) -> &Style {
        let mut styles = &self.styles;
        loop {
            let (of, style, rest) = &**styles.0.get_or_init(|| {
                let characters = &REFERENCES[usize::from(reference.0)];
                let mut style = measure(characters, self.units_per_em, scratch, load);
                if reference == Reference::LATIN {
                    for other in &REFERENCES[usize::from(LATIN) + 1..] {
                        if !style.zones.is_empty() {
                            break;
                        }
                        // The few characters of its stem tell whether the face
                        // has the script.
                        let mut stem = other.standard.chars();
                        if stem.any(|c| load(c, &mut scratch.points)) {
                            let other = measure(other, self.units_per_em, scratch, load);
                            style.zones = other.zones;
                            style.standard = style.standard.or(other.standard);
                        }
                    }
                }
                Box::new((reference, style, Styles::default()))
            });
            if *of == reference {
                return style;
            }
            styles = rest;
        }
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
}

/// The zones and standard stem height that `characters` give in a face of
/// `units_per_em`, each of them read once by `load`: medians of what the
/// characters measure. O(Σ (l_c + p_c log p_c)) for each one's load l_c and
/// points p_c.
fn measure(
    characters: &Characters,
    units_per_em: f32,
    scratch: &mut Scratch,
    load: &mut dyn FnMut(char, &mut Points) -> bool,
) -> Style {
    let Characters {
        standard, zones, ..
    } = characters;
    // Each use of a character: 0 for the standard stem, or a zone's number
    // from 1 on.
    let of_zone = |(at, zone): (u8, &'static scripts::Zone)| {
        let characters = zone.characters.chars();
        characters.map(move |c| (c, at))
    };
    let of_zones = (1..).zip(*zones).flat_map(of_zone);
    let mut uses: Vec<(char, u8)> = standard.chars().map(|c| (c, 0)).collect();
    uses.extend(of_zones);
    uses.sort_unstable();
    let Scratch {
        points, autofit, ..
    } = scratch;
    // The extrema: each one's zone, whether it is round, and its y.
    let (mut heights, mut extrema) = (Vec::new(), Vec::with_capacity(uses.len()));
    for uses in uses.chunk_by(|a, b| a.0 == b.0) {
        if !load(uses[0].0, points) || points.all.is_empty() {
            continue;
        }
        for &(_, at) in uses {
            if at == 0 {
                autofit::stem_heights(points, units_per_em, autofit, &mut heights);
            } else if let Some((y, round)) =
                extremum(points, zones[usize::from(at) - 1].top, units_per_em)
            {
                extrema.push((at, round, y));
            }
        }
    }
    heights.retain(|&height| height > 0.0);
    heights.sort_unstable_by(f32::total_cmp);
    extrema.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
    let median = |at: u8, round: bool| {
        let mut own = extrema.iter().filter(|e| (e.0, e.1) == (at, round));
        let middle = own.clone().count() / 2;
        own.nth(middle).map(|e| e.2)
    };
    let zone = |(at, zone): (u8, &scripts::Zone)| {
        let flat = median(at, false);
        let round = median(at, true).filter(|_| !zone.flat_only);
        let reference = flat.or(round)?;
        let overshoot = round.unwrap_or(reference);
        Some(Zone {
            top: zone.top,
            reference,
            overshoot: if zone.top {
                overshoot.max(reference)
            } else {
                overshoot.min(reference)
            },
        })
    };
    let mut style = Style {
        zones: Vec::with_capacity(zones.len()),
        standard: heights.get(heights.len() / 2).copied(),
        reach: units_per_em / 40.0,
    };
    style.zones.extend((1..).zip(*zones).filter_map(zone));
    style
}

/// The highest y of the outline `points` draws when `top`, else the
/// lowest, and whether it is round: inside a curve, or at on-curve points
/// whose neighbours before and after are both control points. O(p).
fn extremum(points: &Points, top: bool, units_per_em: f32) -> Option<(f32, bool)> {
    let sign = if top { 1.0 } else { -1.0 };
    let on = on_curve_extremum(points, top, units_per_em);
    let mut inside: Option<f32> = None;
    points.extrema(|extremum| {
        if inside.is_none_or(|best| sign * extremum.y > sign * best) {
            inside = Some(extremum.y);
        }
    });
    let tolerance = units_per_em / 512.0;
    match (on, inside) {
        (Some((y, _)), Some(curve)) if sign * (curve - y) > tolerance => Some((curve, true)),
        (None, Some(curve)) => Some((curve, true)),
        (on, _) => on,
    }
}

/// [`extremum`] among the on-curve points, at the first of those as far out.
/// O(p).
fn on_curve_extremum(points: &Points, top: bool, units_per_em: f32) -> Option<(f32, bool)> {
    let (all, (low, high)) = (&points.all, points.y_bounds(&[])?);
    let y = if top { high } else { low };
    let point = all.iter().position(|point| point.on && point.y == y)?;
    let contour = points.contours.iter().find(|of| of.contains(&point))?;
    let tolerance = units_per_em / 512.0;
    let at = |p: usize| all[p].on && (all[p].y - y).abs() <= tolerance;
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
    let round = !all[previous(first, contour)].on && !all[next(last, contour)].on;
    Some((y, round))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_flat_and_round_edges_within_their_reach_of_a_zone() {
        // At 0,1 pixels per unit the overshoots are two pixels tall.
        let zone = |top, reference, overshoot| Zone {
            top,
            reference,
            overshoot,
        };
        let style = Style {
            zones: vec![zone(true, 500.0, 520.0), zone(false, 0.0, -20.0)],
            standard: None,
            reach: 25.0,
        };
        let scaled = style.scaled(0.1);
        let cases = [
            // Flat, from the reach short of the reference to the farther of
            // the overshoot and the reach past the reference.
            (474.0, false, None),
            (475.0, false, Some(50.0)),
            (525.0, false, Some(50.0)),
            (526.0, false, None),
            // Round, from the reference to the reach past the overshoot, and
            // with the overshoot where that is nearer.
            (499.0, true, None),
            (510.0, true, Some(50.0)),
            (511.0, true, Some(52.0)),
            (545.0, true, Some(52.0)),
            (546.0, true, None),
        ];
        for (y, round, pixel) in cases {
            assert_eq!(scaled.place(y, true, round), pixel, "{y}, round {round}");
            // The bottom zone is the top one's mirror image about 250.
            let mirrored = pixel.map(|pixel| 50.0 - pixel);
            assert_eq!(scaled.place(500.0 - y, false, round), mirrored);
        }
        // A bottom edge takes no top zone.
        assert_eq!(scaled.place(500.0, false, false), None);
        // A zone without an overshoot of its own takes round edges on both
        // sides of it.
        let level = Style {
            zones: vec![zone(true, 500.0, 500.0)],
            ..style
        };
        assert_eq!(level.scaled(0.1).place(475.0, true, true), Some(50.0));
    }
}
