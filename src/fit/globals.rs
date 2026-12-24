//! What fitting measures once: per face, the script of each glyph; per
//! instance of it, for each script, when a glyph of it first needs them, its
//! blue zones and standard stem height from its reference characters
//! (`scripts`), as the FreeType auto-hinter's global analysis measures them
//! ("Blue Zones": the median flat and round extrema of a zone's characters
//! give its reference and overshoot), and each CFF Private DICT's validated
//! alignment zones; and what it derives from those at a size.

use std::cmp::Reverse;
use std::sync::OnceLock;

use super::super::outline::Command;
use super::super::tables::cff::{MAX_BLUE_VALUES, MAX_OTHER_BLUES};
use super::super::unicode::props;
use super::autofit;
use super::blues::{self, Blues};
use super::points::{Points, next, previous};
use super::round;
use super::scripts::{self, SCRIPTS, Script};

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

/// The script of a glyph of no analysed one, past every place among a
/// face's.
const NO_SCRIPT: u8 = u8::MAX;

/// The scripts that a face covers, for outline analysis.
#[derive(Debug)]
pub struct Scripts {
    /// Their indices in [`SCRIPTS`].
    covered: Vec<u8>,
    /// Each glyph's script, by its place among those covered.
    of_glyph: Vec<u8>,
}

/// A face instance's fitting metrics.
#[derive(Debug, Default)]
pub struct Globals {
    units_per_em: f32,
    blues: Vec<Blues>,
    /// One for each script that the face covers, once one is asked for.
    styles: OnceLock<Vec<OnceLock<Style>>>,
}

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

/// The ISO 15924 code fitting reads `c`'s script as: its Script property,
/// with Georgian's Asomtavruli and Nuskhuri as Khutsuri. O(1).
fn script_code(c: char) -> [u8; 4] {
    if matches!(u32::from(c), 0x10a0..=0x10cf | 0x2d00..=0x2d2f) {
        return *b"Geok";
    }
    props::script_code(props::get(c).script)
}

/// The index in [`SCRIPTS`] of the script coded `code`. O(scripts).
fn script_index(code: [u8; 4]) -> Option<u8> {
    let mut scripts = (0..).zip(SCRIPTS);
    let (index, _) = scripts.find(|(_, script)| script.codes.contains(&code))?;
    Some(index)
}

impl Scripts {
    /// The scripts of a face of `glyph_count` glyphs: `mappings` calls its
    /// argument with characters and the glyphs the face's `cmap` maps them
    /// to. A glyph takes the script of the first character of a listed
    /// script `mappings` gives it, and a glyph of none the script most
    /// glyphs take, of two the one listed first. O(n × c + g) for n mapped
    /// characters, c ≤ 5 codes of each of the 54 scripts looked up where the
    /// script changes, and g glyphs.
    pub fn new(glyph_count: u16, mappings: impl FnOnce(&mut dyn FnMut(u32, u16))) -> Scripts {
        let mut of_glyph = vec![NO_SCRIPT; usize::from(glyph_count)];
        // Each script's index in the list, and how many glyphs take it.
        let mut covered: Vec<(u8, u32)> = Vec::new();
        let mut last: Option<([u8; 4], Option<usize>)> = None;
        mappings(&mut |c, id| {
            let Some(c) = char::from_u32(c) else {
                return;
            };
            let Some(slot) = of_glyph.get_mut(usize::from(id)) else {
                return;
            };
            if *slot != NO_SCRIPT {
                return;
            }
            let code = script_code(c);
            let place = match last {
                Some((last_code, place)) if last_code == code => place,
                _ => {
                    let place = script_index(code).map(|script| {
                        let known = covered.iter().position(|&(index, _)| index == script);
                        known.unwrap_or_else(|| {
                            covered.push((script, 0));
                            covered.len() - 1
                        })
                    });
                    last = Some((code, place));
                    place
                }
            };
            if let Some(place) = place {
                *slot = place as u8;
                covered[place].1 += 1;
            }
        });
        let main = (covered.iter().enumerate())
            .max_by_key(|&(_, &(script, glyphs))| (glyphs, Reverse(script)));
        if let Some((main, _)) = main {
            for script in of_glyph.iter_mut().filter(|s| **s == NO_SCRIPT) {
                *script = main as u8;
            }
        }
        Scripts {
            covered: covered.into_iter().map(|(script, _)| script).collect(),
            of_glyph,
        }
    }

    /// The place of `glyph`'s script among those the face covers, `None` for
    /// a glyph of none. O(1).
    pub fn of(&self, glyph: u16) -> Option<usize> {
        let script = *self.of_glyph.get(usize::from(glyph))?;
        (script != NO_SCRIPT).then_some(usize::from(script))
    }
}

impl Globals {
    /// The most bytes the metrics of a face with `fonts` CFF Private DICTs
    /// take: every script's style and every DICT's zones. O(1).
    pub fn most_bytes(fonts: usize) -> usize {
        const STYLES: usize = {
            let (mut zones, mut script) = (0, 0);
            while script < SCRIPTS.len() {
                zones += SCRIPTS[script].zones.len();
                script += 1;
            }
            SCRIPTS.len() * size_of::<OnceLock<Style>>() + zones * size_of::<Zone>()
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
            styles: OnceLock::new(),
        }
    }

    pub fn units_per_em(&self) -> f32 {
        self.units_per_em
    }

    /// The style of the script at place `script` of the face's `scripts`,
    /// no zones for `None`, measured on the first call: `load` draws a
    /// character's glyph in font units at the instance, `false` without one.
    /// O(1), and once a script O(Σ (l_r + p_r log p_r)) for each reference
    /// character's load l_r and points p_r.
    pub fn style(
        &self,
        scripts: &Scripts,
        script: Option<usize>,
        load: &mut dyn FnMut(char, &mut Vec<Command>) -> bool,
    ) -> &Style {
        static NONE: Style = Style {
            zones: Vec::new(),
            standard: None,
            reach: 0.0,
        };
        script.map_or(&NONE, |place| {
            let covered = &scripts.covered;
            let styles = (self.styles).get_or_init(|| vec![OnceLock::new(); covered.len()]);
            let script = &SCRIPTS[usize::from(covered[place])];
            styles[place].get_or_init(|| measure(script, self.units_per_em, load))
        })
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

/// The median of `values`, which it sorts. O(n log n).
fn median(values: &mut [f32]) -> Option<f32> {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied()
}

/// The zones and standard stem height of `script` in a face of
/// `units_per_em`, each of its reference characters drawn once by `load`.
/// O(Σ (l_r + p_r log p_r)) for each one's load l_r and points p_r.
fn measure(
    script: &Script,
    units_per_em: f32,
    load: &mut dyn FnMut(char, &mut Vec<Command>) -> bool,
) -> Style {
    let zones = script.zones.iter().flat_map(|zone| zone.characters.chars());
    let mut characters: Vec<char> = script.standard.chars().chain(zones).collect();
    characters.sort_unstable();
    characters.dedup();
    let (mut commands, mut points) = (Vec::new(), Points::default());
    let mut scratch = autofit::Scratch::default();
    let mut heights = Vec::new();
    // Each zone's flat and round extrema.
    let mut extrema = vec![(Vec::new(), Vec::new()); script.zones.len()];
    for c in characters {
        commands.clear();
        if !load(c, &mut commands) {
            continue;
        }
        points.load(&commands);
        if points.all.is_empty() {
            continue;
        }
        if script.standard.contains(c) {
            autofit::stem_heights(&points, units_per_em, &mut scratch, &mut heights);
        }
        for (zone, (flats, rounds)) in script.zones.iter().zip(&mut extrema) {
            for _ in zone.characters.matches(c) {
                if let Some((y, round)) = extremum(&points, zone.top, units_per_em) {
                    if round && !zone.flat_only {
                        rounds.push(y);
                    } else if !round {
                        flats.push(y);
                    }
                }
            }
        }
    }
    heights.retain(|&height| height > 0.0);
    let zone = |(zone, (flats, rounds)): (&scripts::Zone, &mut (Vec<f32>, Vec<f32>))| {
        let (flat, round) = (median(flats), median(rounds));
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
        zones: Vec::with_capacity(script.zones.len()),
        standard: median(&mut heights),
        reach: units_per_em / 40.0,
    };
    let measured = script.zones.iter().zip(&mut extrema).filter_map(zone);
    style.zones.extend(measured);
    style
}

/// The highest y of the outline `points` draws when `top`, else the
/// lowest, and whether it is round: inside a curve, or at on-curve points
/// whose neighbours before and after are both control points. O(p).
fn extremum(points: &Points, top: bool, units_per_em: f32) -> Option<(f32, bool)> {
    let sign = if top { 1.0 } else { -1.0 };
    let on = on_curve_extremum(points, sign, units_per_em);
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

/// [`extremum`] among the on-curve points, `sign` 1 for the highest and −1
/// for the lowest. O(p).
fn on_curve_extremum(points: &Points, sign: f32, units_per_em: f32) -> Option<(f32, bool)> {
    let all = &points.all;
    let mut best: Option<(usize, usize)> = None;
    for (contour_index, contour) in points.contours.iter().enumerate() {
        for point in contour.clone() {
            if all[point].on && best.is_none_or(|(_, b)| sign * all[point].y > sign * all[b].y) {
                best = Some((contour_index, point));
            }
        }
    }
    let (contour_index, point) = best?;
    let contour = &points.contours[contour_index];
    let y = all[point].y;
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
