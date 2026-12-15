//! `MATH` tables against fontTools 4.68.0's reading of them, which
//! `tools/math-reference.py` writes into `target/data/math/`: STIX Two Math
//! 2.13 b171, Latin Modern Math 1.959, and HarfBuzz's MATH test fonts, one
//! of them variable, read at fontTools' instances of it.
//!
//! **Tables.** At each location the reference lists, at a size of the
//! face's units per em, so that lengths are font units: every constant;
//! for every glyph of the face, its italics correction (0 when it has
//! none), top accent attachment (else half its advance), whether it is an
//! extended shape, each corner's kern list (heights, values, and the kern
//! at each height, a unit either side, and past both ends), and each
//! axis's construction (variants, the assembly's italics correction and
//! parts); and `minConnectorOverlap`. Instanced values are within the
//! half unit fontTools rounds them by, the others exact. Every hinting
//! device table is checked at each size it covers and one either side,
//! its pixels converted to font units as `GPOS`'s are.
//!
//! **Stretch.** Every construction of a parenthesis, bracket, brace,
//! radical, or arrow, at 20 target sizes from 0,4 em growing by a
//! quarter each, gives what is computed here from the reference's
//! construction alone: the first variant that reaches the target; else
//! the assembly whose maximal length, at the minimum overlap, first
//! reaches it, found by trying each repetition count in turn, its glyphs
//! placed one by one with every joint's overlap shrunk alike from its
//! connectors' full overlap, the shrink found by bisection; else the
//! largest variant.
//!
//! A suite whose data is absent prints "not run".

mod common;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::tables::Tag;
use faetype::tables::math::{
    Axis, Constant, Corner, MAX_PARTS, MAX_REPETITIONS, MathTable, Stretched,
};

use common::number;

/// Each font: its reference's set, its path under `target/data/`, and how
/// many constructions of [`STRETCHED`] it has, so that a font that
/// stretches none by mistake fails.
const FONTS: [(&str, &str, usize); 9] = [
    (
        "stix-two",
        "stix-two/fonts/static_otf/STIXTwoMath-Regular.otf",
        23,
    ),
    (
        "lm-math",
        "lm-math/latinmodern-math-1959/otf/latinmodern-math.otf",
        21,
    ),
    ("harfbuzz", "harfbuzz/test/api/fonts/math-variations.ttf", 0),
    (
        "harfbuzz",
        "harfbuzz/test/api/fonts/MathTestFontFull.otf",
        12,
    ),
    (
        "harfbuzz",
        "harfbuzz/test/api/fonts/MathTestFontEmpty.otf",
        0,
    ),
    (
        "harfbuzz",
        "harfbuzz/test/api/fonts/MathTestFontPartial1.otf",
        0,
    ),
    (
        "harfbuzz",
        "harfbuzz/test/api/fonts/MathTestFontPartial2.otf",
        0,
    ),
    (
        "harfbuzz",
        "harfbuzz/test/api/fonts/MathTestFontPartial3.otf",
        0,
    ),
    (
        "harfbuzz",
        "harfbuzz/test/api/fonts/MathTestFontPartial4.otf",
        0,
    ),
];

/// A font without a `MATH` table.
const NO_MATH: &str = "harfbuzz/test/api/fonts/MathTestFontNone.otf";

/// The parentheses, brackets, braces, radicals, and arrows whose
/// constructions are stretched.
const STRETCHED: &str = "()[]{}\u{23de}\u{23df}\u{221a}\u{221b}\u{221c}\
    \u{2190}\u{2191}\u{2192}\u{2193}\u{2194}\u{2195}\u{21d0}\u{21d1}\u{21d2}\u{21d3}\u{21d4}\u{21d5}\
    \u{27f5}\u{27f6}\u{27f7}";

/// The kern corners by the reference's names.
const CORNERS: [(&str, Corner); 4] = [
    ("TopRight", Corner::TopRight),
    ("TopLeft", Corner::TopLeft),
    ("BottomRight", Corner::BottomRight),
    ("BottomLeft", Corner::BottomLeft),
];

struct Report {
    passed: usize,
    failed: Vec<String>,
    not_run: Vec<String>,
}

impl Report {
    /// Records one check's result. O(name).
    fn check(&mut self, name: impl std::fmt::Display, result: Result<(), String>) {
        match result {
            Ok(()) => self.passed += 1,
            Err(reason) => self.failed.push(format!("{name}: {reason}")),
        }
    }
}

/// A part: glyph, start and end connectors, full advance, extender.
type Part = (u16, f64, f64, f64, bool);

/// A construction as the reference lists it.
#[derive(Default)]
struct Construction {
    variants: Vec<(u16, f64)>,
    assembly: Option<(f64, Vec<Part>)>,
}

/// One location's section of a reference.
#[derive(Default)]
struct Section {
    settings: Vec<(Tag, f32)>,
    advances: BTreeMap<u16, f64>,
    constants: Vec<(String, f64)>,
    /// Each hinting device table: its record, first and last ppem, and
    /// its deltas in pixels.
    devices: Vec<(String, u16, u16, Vec<i64>)>,
    italics: BTreeMap<u16, f64>,
    accents: BTreeMap<u16, f64>,
    extended: BTreeSet<u16>,
    kerns: BTreeMap<(u16, usize), (Vec<f64>, Vec<f64>)>,
    overlap: Option<f64>,
    constructions: BTreeMap<(char, u16), Construction>,
}

/// The sections of reference `text`, or the first line that breaks its
/// format. O(n) for n lines.
fn parse(text: &str) -> Result<(u16, Vec<Section>), String> {
    let mut upem = 0;
    let mut sections: Vec<Section> = Vec::new();
    let number = |field: &str| field.parse::<f64>().map_err(|e| format!("{field}: {e}"));
    let glyph = |field: &str| field.parse::<u16>().map_err(|e| format!("{field}: {e}"));
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        // The fewest fields each kind of line has.
        let least = match fields[0] {
            "location" => 1,
            "upem" | "extended" | "overlap" => 2,
            "variants" => 3,
            "kern" | "assembly" => 4,
            "device" => 5,
            _ => 3,
        };
        if fields.len() < least {
            return Err(format!("a short line: {line}"));
        }
        if fields[0] == "upem" {
            upem = glyph(fields[1])?;
            continue;
        }
        if fields[0] == "location" {
            let mut section = Section::default();
            for setting in &fields[1..] {
                let (tag, value) = setting.split_once('=').ok_or("a setting")?;
                let tag: [u8; 4] = tag.as_bytes().try_into().map_err(|_| "an axis tag")?;
                section.settings.push((Tag(tag), number(value)? as f32));
            }
            sections.push(section);
            continue;
        }
        let section = sections.last_mut().ok_or("a line before any location")?;
        match fields[0] {
            "advance" => {
                section
                    .advances
                    .insert(glyph(fields[1])?, number(fields[2])?);
            }
            "constant" => section
                .constants
                .push((fields[1].to_string(), number(fields[2])?)),
            "device" => {
                let deltas = fields[5..]
                    .iter()
                    .map(|d| d.parse::<i64>().map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
                section.devices.push((
                    fields[1].to_string(),
                    glyph(fields[2])?,
                    glyph(fields[3])?,
                    deltas,
                ));
            }
            "italic" => {
                section
                    .italics
                    .insert(glyph(fields[1])?, number(fields[2])?);
            }
            "accent" => {
                section
                    .accents
                    .insert(glyph(fields[1])?, number(fields[2])?);
            }
            "extended" => {
                section.extended.insert(glyph(fields[1])?);
            }
            "kern" => {
                let corner = CORNERS
                    .iter()
                    .position(|(name, _)| *name == fields[2])
                    .ok_or("a kern corner")?;
                let split = fields
                    .iter()
                    .position(|f| *f == ";")
                    .filter(|&split| split >= 3)
                    .ok_or("a kern line")?;
                let heights = fields[3..split]
                    .iter()
                    .map(|f| number(f))
                    .collect::<Result<_, _>>()?;
                let values = fields[split + 1..]
                    .iter()
                    .map(|f| number(f))
                    .collect::<Result<_, _>>()?;
                section
                    .kerns
                    .insert((glyph(fields[1])?, corner), (heights, values));
            }
            "overlap" => section.overlap = Some(number(fields[1])?),
            "variants" => {
                let construction = section
                    .constructions
                    .entry((
                        fields[1].chars().next().ok_or("an axis")?,
                        glyph(fields[2])?,
                    ))
                    .or_default();
                for variant in &fields[3..] {
                    let (g, advance) = variant.split_once(':').ok_or("a variant")?;
                    construction.variants.push((glyph(g)?, number(advance)?));
                }
            }
            "assembly" => {
                let construction = section
                    .constructions
                    .entry((
                        fields[1].chars().next().ok_or("an axis")?,
                        glyph(fields[2])?,
                    ))
                    .or_default();
                let mut parts = Vec::new();
                for part in &fields[4..] {
                    let p: Vec<&str> = part.split(':').collect();
                    if p.len() != 5 {
                        return Err(format!("a part {part}"));
                    }
                    parts.push((
                        glyph(p[0])?,
                        number(p[1])?,
                        number(p[2])?,
                        number(p[3])?,
                        glyph(p[4])? & 1 != 0,
                    ));
                }
                construction.assembly = Some((number(fields[3])?, parts));
            }
            other => return Err(format!("an unknown line {other}")),
        }
    }
    Ok((upem, sections))
}

/// Whether `actual` is `expected` within `tolerance`, or else why not.
/// O(1).
fn close(what: &str, actual: f32, expected: f64, tolerance: f64) -> Result<(), String> {
    if (f64::from(actual) - expected).abs() <= tolerance {
        Ok(())
    } else {
        Err(format!(
            "{what} is {}, not {}",
            number(actual),
            number(expected)
        ))
    }
}

/// The length constants by the reference's names. O(1).
fn constant(name: &str) -> Option<Constant> {
    Constant::ALL
        .into_iter()
        .find(|constant| format!("{constant:?}") == name)
}

/// Checks the constants of `math` against `section`. O(1).
fn constants(math: &MathTable, section: &Section, tolerance: f64) -> Result<(), String> {
    let Some(constants) = math.constants() else {
        return match section.constants.is_empty() {
            true => Ok(()),
            false => Err("no MathConstants".into()),
        };
    };
    if section.constants.len() != 56 {
        return Err(format!(
            "{} constants listed",
            number(section.constants.len())
        ));
    }
    for (name, value) in &section.constants {
        let actual = match name.as_str() {
            "ScriptPercentScaleDown" => f32::from(constants.script_percent_scale_down()),
            "ScriptScriptPercentScaleDown" => {
                f32::from(constants.script_script_percent_scale_down())
            }
            "RadicalDegreeBottomRaisePercent" => {
                f32::from(constants.radical_degree_bottom_raise_percent())
            }
            _ => constants.get(constant(name).ok_or(format!("no constant {name}"))?),
        };
        close(name, actual, *value, tolerance)?;
    }
    Ok(())
}

/// The kern at `height` of a kern list, by counting the heights at or
/// below it. O(h).
fn kern_at(heights: &[f64], values: &[f64], height: f64) -> f64 {
    values[heights.iter().filter(|&&h| h <= height).count()]
}

/// Checks every glyph's italics correction, top accent attachment, the
/// default taking `instance`'s advance, extended shape, and kern lists.
/// O(g log c + k × h²) for g glyphs, c covered glyphs, and k kern lists of
/// h heights.
fn glyph_info(
    math: &MathTable,
    instance: &FaceInstance,
    section: &Section,
    tolerance: f64,
) -> Result<(), String> {
    let info = math.glyph_info();
    let mut scratch = Scratch::default();
    for glyph in 0..instance.face().glyph_count {
        let italic = section.italics.get(&glyph).copied().unwrap_or(0.0);
        close(
            &format!("glyph {glyph}'s italics correction"),
            info.italic_correction(glyph),
            italic,
            tolerance,
        )?;
        let accent = match (section.accents.get(&glyph), section.advances.get(&glyph)) {
            (Some(&accent), _) => accent,
            (None, Some(&advance)) => advance / 2.0,
            (None, None) => return Err(format!("glyph {glyph} has no advance listed")),
        };
        close(
            &format!("glyph {glyph}'s top accent"),
            info.top_accent_attachment(glyph, instance.advance(glyph, &mut scratch)),
            accent,
            tolerance,
        )?;
        if info.is_extended_shape(glyph) != section.extended.contains(&glyph) {
            return Err(format!("glyph {glyph}'s extended shape"));
        }
        for (corner_index, (corner_name, corner)) in CORNERS.iter().enumerate() {
            let what = format!("glyph {glyph}'s {corner_name} kern");
            let (kern, expected) = match (
                info.kern(glyph, *corner),
                section.kerns.get(&(glyph, corner_index)),
            ) {
                (None, None) => continue,
                (Some(kern), Some(expected)) => (kern, expected),
                _ => return Err(format!("{what}: present on one side only")),
            };
            let (heights, values) = expected;
            if kern.height_count() != heights.len() || values.len() != heights.len() + 1 {
                return Err(format!("{what}: {} heights", number(kern.height_count())));
            }
            for (i, &height) in heights.iter().enumerate() {
                close(&what, kern.height(i), height, tolerance)?;
            }
            for (i, &value) in values.iter().enumerate() {
                close(&what, kern.value(i), value, tolerance)?;
            }
            let mut probes = vec![-1e5, 1e5];
            for &height in heights {
                probes.extend([height - 1.0, height, height + 1.0]);
            }
            for probe in probes {
                close(
                    &format!("{what} at {}", number(probe)),
                    info.kern_at(glyph, *corner, probe as f32),
                    kern_at(heights, values, probe),
                    tolerance,
                )?;
            }
        }
    }
    Ok(())
}

/// The reference's axis letter of `axis`.
fn axis_letter(axis: Axis) -> char {
    match axis {
        Axis::Vertical => 'V',
        Axis::Horizontal => 'H',
    }
}

/// Checks every glyph's constructions and the minimum overlap.
/// O(g log c + n) for g glyphs, c glyphs with constructions, and n variant
/// and part records.
fn variants(
    math: &MathTable,
    glyphs: u16,
    section: &Section,
    tolerance: f64,
) -> Result<(), String> {
    let variants = math.variants();
    close(
        "minConnectorOverlap",
        variants.min_connector_overlap(),
        section.overlap.unwrap_or(0.0),
        tolerance,
    )?;
    for glyph in 0..glyphs {
        for axis in [Axis::Vertical, Axis::Horizontal] {
            let letter = axis_letter(axis);
            let what = format!("glyph {glyph}'s {letter} construction");
            let (construction, expected) = match (
                variants.construction(glyph, axis),
                section.constructions.get(&(letter, glyph)),
            ) {
                (None, None) => continue,
                (Some(construction), Some(expected)) => (construction, expected),
                _ => return Err(format!("{what}: present on one side only")),
            };
            let actual: Vec<(u16, f64)> = construction
                .variants()
                .map(|v| (v.glyph, f64::from(v.advance)))
                .collect();
            if actual != expected.variants {
                return Err(format!("{what}: variants {actual:?}"));
            }
            match (construction.assembly(), &expected.assembly) {
                (None, None) => {}
                (Some(assembly), Some((italic, parts))) => {
                    close(&what, assembly.italic_correction(), *italic, tolerance)?;
                    let actual: Vec<Part> = assembly
                        .parts()
                        .map(|p| {
                            (
                                p.glyph,
                                f64::from(p.start_connector),
                                f64::from(p.end_connector),
                                f64::from(p.full_advance),
                                p.extender,
                            )
                        })
                        .collect();
                    if &actual != parts {
                        return Err(format!("{what}: parts {actual:?}"));
                    }
                }
                _ => return Err(format!("{what}: an assembly on one side only")),
            }
        }
    }
    Ok(())
}

/// The value of the `MathValueRecord` a device line names, from `math` of
/// `instance`. O(log n).
fn record_value(math: &MathTable, instance: &FaceInstance, record: &str) -> Result<f32, String> {
    let fields: Vec<&str> = record.split(':').collect();
    let least = match fields[0] {
        "height" | "kern" => 4,
        "assembly" => 3,
        _ => 2,
    };
    if fields.len() < least {
        return Err(format!("a record {record}"));
    }
    let glyph = || fields[1].parse::<u16>().map_err(|e| e.to_string());
    let info = math.glyph_info();
    let kern = |index: &str| -> Result<_, String> {
        let corner = CORNERS
            .iter()
            .find(|(name, _)| *name == fields[2])
            .ok_or("a corner")?
            .1;
        let kern = info.kern(glyph()?, corner).ok_or("no kern list")?;
        Ok((kern, index.parse::<usize>().map_err(|e| e.to_string())?))
    };
    Ok(match fields[0] {
        "constant" => math
            .constants()
            .ok_or("no constants")?
            .get(constant(fields[1]).ok_or("a constant")?),
        "italic" => info.italic_correction(glyph()?),
        "accent" => {
            let advance = instance.advance(glyph()?, &mut Scratch::default());
            info.top_accent_attachment(glyph()?, advance)
        }
        "height" => {
            let (kern, index) = kern(fields[3])?;
            kern.height(index)
        }
        "kern" => {
            let (kern, index) = kern(fields[3])?;
            kern.value(index)
        }
        "assembly" => {
            let axis = match fields[1] {
                "V" => Axis::Vertical,
                _ => Axis::Horizontal,
            };
            let glyph = fields[2].parse::<u16>().map_err(|e| e.to_string())?;
            math.variants()
                .construction(glyph, axis)
                .and_then(|c| c.assembly())
                .ok_or("no assembly")?
                .italic_correction()
        }
        other => return Err(format!("an unknown record {other}")),
    })
}

/// Checks each hinting device table at each size it covers and one
/// either side: the record's value at that size plus its pixels in font
/// units, truncated as `GPOS`'s are, scaled. O(d × s) for d tables of s
/// sizes.
fn devices(instance: &FaceInstance, upem: u16, section: &Section) -> Result<(), String> {
    let unscaled = instance
        .math(f32::from(upem))
        .ok_or("no MATH table at the units per em")?;
    for (record, start, end, deltas) in &section.devices {
        // The value without the device table: a size of units per em is
        // past any table here.
        let value = f64::from(record_value(&unscaled, instance, record)?);
        for ppem in start.saturating_sub(1).max(1)..=end.saturating_add(1) {
            let math = instance.math(f32::from(ppem)).ok_or("no MATH table")?;
            let pixels = match ppem.checked_sub(*start) {
                Some(i) if ppem <= *end => *deltas.get(usize::from(i)).ok_or("too few deltas")?,
                _ => 0,
            };
            let units = (pixels * i64::from(upem) / i64::from(ppem)) as f64;
            let expected = (value + units) * f64::from(ppem) / f64::from(upem);
            close(
                &format!("{record} at {ppem} ppem"),
                record_value(&math, instance, record)?,
                expected,
                1e-4,
            )?;
        }
    }
    Ok(())
}

/// What stretching a construction gives, computed from its data.
#[derive(Debug, PartialEq)]
enum Expected {
    Unchanged,
    Variant(u16, f64),
    Assembly {
        repetitions: u32,
        length: f64,
        glyphs: Vec<(u16, f64)>,
    },
}

/// `parts` with each extender repeated `repetitions` times. O(p × r).
fn sequence(parts: &[Part], repetitions: u32) -> Vec<Part> {
    let mut glyphs = Vec::new();
    for part in parts {
        let count = if part.4 { repetitions } else { 1 };
        for _ in 0..count {
            glyphs.push(*part);
        }
    }
    glyphs
}

/// The assembly of `parts` with `repetitions` built to `target` at
/// overlaps of at least `min`: each joint's overlap is its connectors'
/// shorter length less a shrink common to all, never below `min`, the
/// shrink found by bisection; every joint at `min` when even that falls
/// short, and the full overlaps when they overshoot. O(p × r × 200).
fn build(parts: &[Part], repetitions: u32, min: f64, target: f64) -> Expected {
    let glyphs = sequence(parts, repetitions);
    let full: Vec<f64> = glyphs.windows(2).map(|w| w[0].2.min(w[1].1)).collect();
    let advances: f64 = glyphs.iter().map(|g| g.3).sum();
    let length = |shrink: f64| advances - full.iter().map(|f| (f - shrink).max(min)).sum::<f64>();
    let shrink = if length(f64::INFINITY) < target {
        f64::INFINITY
    } else if length(0.0) >= target {
        0.0
    } else {
        let (mut low, mut high) = (0.0, full.iter().fold(0.0, |a: f64, &b| a.max(b)));
        for _ in 0..200 {
            let middle = (low + high) / 2.0;
            if length(middle) < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        high
    };
    let mut offset = 0.0;
    let mut placed = Vec::new();
    for (i, glyph) in glyphs.iter().enumerate() {
        if i > 0 {
            offset += glyphs[i - 1].3 - (full[i - 1] - shrink).max(min);
        }
        placed.push((glyph.0, offset));
    }
    Expected::Assembly {
        repetitions,
        length: length(shrink),
        glyphs: placed,
    }
}

/// What stretching `construction` to `target` gives, with `min` the
/// minimum connector overlap. O(v + p × r²).
fn expected(construction: &Construction, min: f64, target: f64) -> Expected {
    if let Some(&(glyph, advance)) = construction.variants.iter().find(|v| v.1 >= target) {
        return Expected::Variant(glyph, advance);
    }
    if let Some((_, parts)) = &construction.assembly {
        if !parts.is_empty() && parts.len() <= usize::from(MAX_PARTS) {
            let maximal = |r: u32| {
                let glyphs = sequence(parts, r);
                glyphs.iter().map(|g| g.3).sum::<f64>() - min * (glyphs.len() as f64 - 1.0)
            };
            let least = u32::from(parts.iter().all(|p| p.4));
            let grows = parts.iter().filter(|p| p.4).map(|p| p.3 - min).sum::<f64>() > 0.0;
            // Without growth, more repetitions reach no further.
            let reaches = match grows {
                true => (least..=MAX_REPETITIONS).find(|&r| maximal(r) >= target),
                false => Some(least).filter(|&r| maximal(r) >= target),
            };
            match reaches {
                Some(r) => return build(parts, r, min, target),
                None if grows => return build(parts, MAX_REPETITIONS, min, target),
                None => {}
            }
        }
    }
    let mut largest: Option<(u16, f64)> = None;
    for &(glyph, advance) in &construction.variants {
        if largest.is_none_or(|l| advance > l.1) {
            largest = Some((glyph, advance));
        }
    }
    match largest {
        Some((glyph, advance)) => Expected::Variant(glyph, advance),
        None => Expected::Unchanged,
    }
}

/// Checks `stretched` against `expected`. O(g) for g glyphs.
fn compare(stretched: Stretched, expected: &Expected) -> Result<(), String> {
    match (stretched, expected) {
        (Stretched::Unchanged, Expected::Unchanged) => Ok(()),
        (Stretched::Variant(v), Expected::Variant(glyph, advance))
            if v.glyph == *glyph && f64::from(v.advance) == *advance =>
        {
            Ok(())
        }
        (
            Stretched::Assembly(assembly),
            Expected::Assembly {
                repetitions,
                length,
                glyphs,
            },
        ) => {
            if assembly.repetitions() != *repetitions {
                return Err(format!(
                    "{} repetitions, not {}",
                    number(assembly.repetitions()),
                    number(repetitions)
                ));
            }
            close("the length", assembly.length(), *length, 1e-2)?;
            let actual: Vec<(u16, f32)> = assembly.glyphs().collect();
            if actual.len() != glyphs.len() {
                return Err(format!(
                    "{} glyphs, not {}",
                    number(actual.len()),
                    number(glyphs.len())
                ));
            }
            for (i, (&(glyph, offset), &(expected_glyph, expected_offset))) in
                actual.iter().zip(glyphs).enumerate()
            {
                if glyph != expected_glyph {
                    return Err(format!("glyph {i} is {glyph}, not {expected_glyph}"));
                }
                close(
                    &format!("glyph {i}'s offset"),
                    offset,
                    expected_offset,
                    1e-2,
                )?;
            }
            Ok(())
        }
        (stretched, expected) => Err(format!("{stretched:?}, not {expected:?}")),
    }
}

/// Stretches each construction of [`STRETCHED`] at 20 sizes, and checks
/// that there are `constructions` of them. O(c × 20 × the stretch).
fn stretch(
    name: &str,
    instance: &FaceInstance,
    upem: u16,
    section: &Section,
    constructions: usize,
    report: &mut Report,
) {
    let Some(math) = instance.math(f32::from(upem)) else {
        report.check(name, Err("no MATH table".into()));
        return;
    };
    let mut stretched = 0;
    let min = section.overlap.unwrap_or(0.0);
    for c in STRETCHED.chars() {
        let Some(glyph) = instance.glyph(c) else {
            continue;
        };
        for axis in [Axis::Vertical, Axis::Horizontal] {
            let Some(construction) = section.constructions.get(&(axis_letter(axis), glyph)) else {
                continue;
            };
            stretched += 1;
            for i in 0..20 {
                let target = f64::from(upem) * 0.4 * 1.25f64.powi(i);
                let target = target as f32;
                report.check(
                    format_args!(
                        "{name}: U+{:04X} {} at {}",
                        u32::from(c),
                        axis_letter(axis),
                        number(target)
                    ),
                    compare(
                        math.stretch(glyph, axis, target),
                        &expected(construction, min, f64::from(target)),
                    ),
                );
            }
        }
    }
    report.check(
        format_args!("{name}: stretched constructions"),
        match stretched == constructions {
            true => Ok(()),
            false => Err(format!(
                "{}, not {}",
                number(stretched),
                number(constructions)
            )),
        },
    );
}

fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut report = Report {
        passed: 0,
        failed: Vec::new(),
        not_run: Vec::new(),
    };
    for (set, path, constructions) in FONTS {
        let file = Path::new(path).file_name().unwrap().to_string_lossy();
        let reference = data.join("math").join(set).join(format!("{file}.txt"));
        let (Ok(text), Ok(bytes)) = (fs::read_to_string(&reference), fs::read(data.join(path)))
        else {
            report.not_run.push(format!("{path} or its reference"));
            continue;
        };
        let name = format!("{set}/{file}");
        let (upem, sections) = match parse(&text) {
            Ok(parsed) => parsed,
            Err(reason) => {
                report.check(&name, Err(reason));
                continue;
            }
        };
        let face = match Face::parse(Cow::Owned(bytes), 0) {
            Ok(face) => Arc::new(face),
            Err(error) => {
                report.check(&name, Err(error.to_string()));
                continue;
            }
        };
        for section in &sections {
            let instance = FaceInstance::new(face.clone(), &section.settings);
            let at = format!("{name} at {:?}", section.settings);
            // fontTools rounds instanced values to whole units.
            let tolerance = if section.settings.is_empty() {
                0.0
            } else {
                0.5
            };
            let Some(math) = instance.math(f32::from(upem)) else {
                report.check(&at, Err("no MATH table".into()));
                continue;
            };
            report.check(
                format_args!("{at}: constants"),
                constants(&math, section, tolerance),
            );
            report.check(
                format_args!("{at}: glyph info"),
                glyph_info(&math, &instance, section, tolerance),
            );
            report.check(
                format_args!("{at}: variants"),
                variants(&math, face.glyph_count, section, tolerance),
            );
            report.check(
                format_args!("{at}: device tables"),
                devices(&instance, upem, section),
            );
            if section.settings.is_empty() {
                stretch(&name, &instance, upem, section, constructions, &mut report);
            }
        }
    }
    match fs::read(data.join(NO_MATH)) {
        Ok(bytes) => report.check(NO_MATH, {
            let face = Arc::new(Face::parse(Cow::Owned(bytes), 0).expect("the font opens"));
            match FaceInstance::new(face, &[]).math(16.0) {
                None => Ok(()),
                Some(_) => Err("a MATH table".into()),
            }
        }),
        Err(_) => report.not_run.push(NO_MATH.to_string()),
    }
    for input in &report.not_run {
        println!("math: not run: {input} is absent; tools/fetch-data.sh writes it");
    }
    for failure in &report.failed {
        println!("math: FAILED {failure}");
    }
    println!(
        "math: {} passed, {} failed, {} not run",
        number(report.passed),
        number(report.failed.len()),
        number(report.not_run.len())
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
