//! Light grid fitting of fonts `tools/fetch-data.sh` writes into
//! `target/data/`: KaTeX's TrueType fonts and, of the HarfBuzz test
//! fonts with Latin letters, the CFF fonts Source Sans Pro and Computer
//! Modern Unicode, which their stem hints and Private DICT zones fit,
//! Open Sans, Noto Sans Bold, M+ 1p with its CJK, and variable Selawik.
//!
//! At every size from 9 to 23 ppem:
//!
//! - **Zones:** of the letters of each script's blue zones that a face
//!   has (Latin `xzvuoeHEO`, Cyrillic `хзоеПНО`, Greek `οεικΗΕΟ`, CJK
//!   `王三工田口`, Hangul `한글미음`, Hiragana `てこにえ`, Katakana `エニロユ`),
//!   each top and bottom that lies in one of the face's zones for the
//!   letter's script, within the 1/40 em that fitting reaches, lands on a
//!   whole pixel.
//! - **Every glyph:** fitting keeps the commands and x coordinates, moves
//!   no point more than a pixel, keeps every closed contour free of tears,
//!   places every stem at a positive width with at least one edge on a
//!   whole pixel, and fits alike when loaded again. Fitting the fitted
//!   outline of a glyph with horizontal stem hints again, by its fitted
//!   hints, moves nothing; for an analysed glyph each face reports how
//!   many glyph sizes move when fitted again, where fitting flattened a
//!   curve or closed a counter that analysis then reads anew.
//!
//! A face whose file is absent prints "not run".

mod common;
#[path = "common/references.rs"]
mod references;

use std::borrow::Cow;
use std::fs;
use std::mem::discriminant;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::{self, Mode, Points, Reference};
use faetype::outline::{Command, IDENTITY};
use faetype::unicode::props;

use common::number;

/// The faces, by path under `target/data/`; the CFF ones each have one
/// Private DICT, so their fitted hints refit against font 0.
const FACES: &[&str] = &[
    "harfbuzz/test/api/fonts/SourceSansPro-Regular.otf",
    "harfbuzz/test/api/fonts/cmunrm.otf",
    "harfbuzz/test/api/fonts/OpenSans-Regular.ttf",
    "harfbuzz/test/api/fonts/NotoSans-Bold.ttf",
    "harfbuzz/test/api/fonts/Mplus1p-Regular.ttf",
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf",
    "katex/fonts/KaTeX_AMS-Regular.ttf",
    "katex/fonts/KaTeX_Caligraphic-Bold.ttf",
    "katex/fonts/KaTeX_Caligraphic-Regular.ttf",
    "katex/fonts/KaTeX_Fraktur-Bold.ttf",
    "katex/fonts/KaTeX_Fraktur-Regular.ttf",
    "katex/fonts/KaTeX_Main-Bold.ttf",
    "katex/fonts/KaTeX_Main-BoldItalic.ttf",
    "katex/fonts/KaTeX_Main-Italic.ttf",
    "katex/fonts/KaTeX_Main-Regular.ttf",
    "katex/fonts/KaTeX_Math-BoldItalic.ttf",
    "katex/fonts/KaTeX_Math-Italic.ttf",
    "katex/fonts/KaTeX_SansSerif-Bold.ttf",
    "katex/fonts/KaTeX_SansSerif-Italic.ttf",
    "katex/fonts/KaTeX_SansSerif-Regular.ttf",
    "katex/fonts/KaTeX_Script-Regular.ttf",
    "katex/fonts/KaTeX_Size1-Regular.ttf",
    "katex/fonts/KaTeX_Size2-Regular.ttf",
    "katex/fonts/KaTeX_Size3-Regular.ttf",
    "katex/fonts/KaTeX_Size4-Regular.ttf",
    "katex/fonts/KaTeX_Typewriter-Regular.ttf",
];

/// The letters whose extent fitting puts on whole pixels.
const ZONE_LETTERS: &str = "xzvuoeHEOхзоеПНОοεικΗΕΟ王三工田口한글미음てこにえエニロユ";

#[derive(Default)]
struct Report {
    passed: usize,
    failed: Vec<String>,
}

impl Report {
    fn check(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.passed += 1,
            Err(failure) => self.failed.push(failure),
        }
    }
}

fn points(commands: &[Command]) -> Points {
    let mut points = Points::default();
    points.load(commands);
    points
}

/// The lowest and highest y of the outline `commands` draw.
fn bounds(commands: &[Command]) -> Option<(f32, f32)> {
    let points = points(commands);
    let mut extrema = Vec::new();
    points.extrema(|extremum| extrema.push(extremum));
    points.y_bounds(&extrema)
}

fn whole(value: f32) -> bool {
    (value - value.round()).abs() < 1e-3
}

/// Checks the zone letters of `instance` at `ppem`. O(letters × points log
/// points).
fn zones(
    name: &str,
    instance: &FaceInstance,
    ppem: u32,
    scratch: &mut Scratch,
) -> Result<(), String> {
    let units_per_em = f32::from(instance.face().units_per_em());
    let size = ppem as f32;
    let scale = size / units_per_em;
    let reach = units_per_em / 40.0;
    let (mut plain, mut out) = (Vec::new(), Vec::new());
    for c in ZONE_LETTERS.chars() {
        let Some(glyph) = instance.glyph(c) else {
            continue;
        };
        let reference = Reference::of(props::get(c).script, c);
        plain.clear();
        out.clear();
        let loaded = instance.outline(glyph, IDENTITY, scratch, &mut plain);
        instance
            .fitted_outline(glyph, size, Mode::Light(reference), scratch, &mut out)
            .and(loaded)
            .map_err(|error| format!("{name} {c}: {error}"))?;
        let (Some((low, high)), Some((fitted_low, fitted_high))) = (bounds(&plain), bounds(&out))
        else {
            continue;
        };
        let hinted = !scratch.hints().stems.is_empty();
        let blues = instance.fit_globals().blues(0);
        let zones = &instance.fit_style(reference).zones;
        // Whether an analysed outline's extremal edge at `y` has only off-curve
        // points at its ends (matching `segments.rs`'s `round` definition).
        let plain_pts = points(&plain);
        let is_round_extreme = |y: f32| {
            let mut any_on = false;
            let mut any_off = false;
            for p in &plain_pts.all {
                if (p.y - y).abs() < 1e-2 {
                    if p.on {
                        any_on = true;
                    } else {
                        any_off = true;
                    }
                }
            }
            if !any_on {
                return true;
            }
            // If all on-curve points at y sit strictly between off-curve neighbours at y, it's round.
            any_off
                && plain_pts.contours.iter().all(|c| {
                    let n = c.end - c.start;
                    (0..n).all(|i| {
                        let p = plain_pts.all[c.start + i];
                        if !p.on || (p.y - y).abs() >= 1e-2 {
                            return true;
                        }
                        let prev = plain_pts.all[c.start + (i + n - 1) % n];
                        let next = plain_pts.all[c.start + (i + 1) % n];
                        !prev.on || !next.on
                    })
                })
        };
        let in_zone = |y: f32, top: bool| {
            if hinted {
                blues.zones.iter().any(|zone| {
                    zone.top == top && zone.low - blues.fuzz <= y && y <= zone.high + blues.fuzz
                })
            } else {
                let round = is_round_extreme(y);
                zones.iter().any(|zone| {
                    if zone.top != top {
                        return false;
                    }
                    let (r, o) = (zone.reference, zone.overshoot);
                    if !round {
                        let (lo, hi) = if top {
                            (r - reach, o.max(r + reach))
                        } else {
                            (o.min(r - reach), r + reach)
                        };
                        lo <= y && y <= hi
                    } else if top {
                        let lo = if o > r { r } else { r - reach };
                        lo <= y && y <= o + reach
                    } else {
                        let hi = if o < r { r } else { r + reach };
                        o - reach <= y && y <= hi
                    }
                })
            }
        };
        for (y, fitted, top) in [(low, fitted_low, false), (high, fitted_high, true)] {
            if in_zone(y, top) && !whole(fitted * scale) {
                return Err(format!(
                    "{name} {c} at {ppem} ppem: its {} at {} lands at {} px",
                    if top { "top" } else { "bottom" },
                    number(y),
                    number(fitted * scale)
                ));
            }
        }
    }
    Ok(())
}

/// Checks every glyph of `instance`, fitted by its of `references`, at
/// `ppem`; returns the analysed glyphs
/// whose fitted outline moves when fitted again, and the analysed glyphs.
/// O(g × p log p) for g glyphs of p points.
fn every_glyph(
    name: &str,
    instance: &FaceInstance,
    references: &[Reference],
    ppem: u32,
    scratch: &mut Scratch,
) -> Result<(usize, usize), String> {
    let size = ppem as f32;
    let scale = size / f32::from(instance.face().units_per_em());
    let globals = instance.fit_globals();
    let mut fit_scratch = fit::Scratch::default();
    let (mut plain, mut fitted, mut reloaded) = (Vec::new(), Vec::new(), Vec::new());
    let (mut moved, mut total) = (0, 0);
    for (glyph, &reference) in (0..).zip(references) {
        let light = Mode::Light(reference);
        let at = || format!("{name} glyph {glyph} at {ppem} ppem");
        plain.clear();
        if instance
            .outline(glyph, IDENTITY, scratch, &mut plain)
            .is_err()
        {
            continue;
        }
        fitted.clear();
        instance
            .fitted_outline(glyph, size, light, scratch, &mut fitted)
            .map_err(|error| format!("{}: {error}", at()))?;
        let stems = scratch.fitted_stems().to_vec();
        let hints = scratch.hints().clone();
        reloaded.clear();
        instance
            .fitted_outline(glyph, size, light, scratch, &mut reloaded)
            .map_err(|error| format!("{}: {error}", at()))?;
        if fitted != reloaded {
            return Err(format!("{} fits differently when loaded again", at()));
        }
        let coords = |commands: &[Command]| -> Vec<[f32; 2]> {
            let mut out = Vec::new();
            for command in commands {
                match *command {
                    Command::Move(p) | Command::Line(p) => out.push(p),
                    Command::Quad(c, p) => out.extend([c, p]),
                    Command::Cubic(c0, c1, p) => out.extend([c0, c1, p]),
                    Command::Close => {}
                }
            }
            out
        };
        let (before, after) = (coords(&plain), coords(&fitted));
        let kept = plain
            .iter()
            .map(discriminant)
            .eq(fitted.iter().map(discriminant));
        if !kept || !before.iter().map(|p| p[0]).eq(after.iter().map(|p| p[0])) {
            return Err(format!("{} changed commands or x coordinates", at()));
        }
        // Whether two outlines of these points move one by over `most` pixels.
        let moves = |a: &[[f32; 2]], b: &[[f32; 2]], most: f32| {
            let mut pairs = a.iter().zip(b);
            pairs.any(|(a, b)| ((b[1] - a[1]) * scale).abs() > most)
        };
        if moves(&before, &after, 1.0 + 1e-3) {
            return Err(format!("{} moved a point by over a pixel", at()));
        }
        if let Some([low, high]) = stems.iter().find(|[low, high]| {
            (high - low) * scale <= 0.0 || (!whole(low * scale) && !whole(high * scale))
        }) {
            return Err(format!(
                "{} placed a stem from {} to {} px",
                at(),
                number(low * scale),
                number(high * scale)
            ));
        }
        let end_pt = |cmd: &Command| match *cmd {
            Command::Line(p) | Command::Quad(_, p) | Command::Cubic(_, _, p) => Some(p),
            _ => None,
        };
        let mut start: Option<([f32; 2], f32)> = None;
        let mut last: Option<([f32; 2], f32)> = None;
        for (a, b) in plain.iter().zip(&fitted) {
            match (a, b) {
                (Command::Move(pa), Command::Move(pb)) => {
                    start = Some((*pa, pb[1]));
                    last = None;
                }
                (Command::Close, Command::Close) => {
                    if let (Some((sa, sy)), Some((la, ly))) = (start.take(), last.take())
                        && sa == la
                        && (sy - ly).abs() * scale > 1e-4
                    {
                        return Err(format!(
                            "{} tore a closed contour by {} px",
                            at(),
                            number((sy - ly).abs() * scale)
                        ));
                    }
                }
                _ => {
                    if let (Some(pa), Some(pb)) = (end_pt(a), end_pt(b)) {
                        last = Some((pa, pb[1]));
                    }
                }
            }
        }
        let mut again = fitted.clone();
        let mut hints = hints;
        let blues = globals.blues(0);
        let hinted = fit::by_hints(&mut again, &mut hints, blues, scale, &mut fit_scratch);
        if !hinted {
            let (units, style) = (globals.units_per_em(), instance.fit_style(reference));
            let style = style.scaled(scale);
            fit::by_outline(&mut again, units, &style, scale, &mut fit_scratch);
        }
        let refits = moves(&after, &coords(&again), 1e-3);
        if hinted && refits {
            return Err(format!("{} moves when fitted again by its hints", at()));
        }
        if !hinted {
            total += 1;
            moved += usize::from(refits);
        }
    }
    Ok((moved, total))
}

fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut report = Report::default();
    let mut not_run = Vec::new();
    for name in FACES {
        let Ok(bytes) = fs::read(data.join(name)) else {
            not_run.push(*name);
            continue;
        };
        let face = match Face::parse(Cow::Owned(bytes), 0) {
            Ok(face) => Arc::new(face),
            Err(error) => {
                report.failed.push(format!("{name}: {error}"));
                continue;
            }
        };
        let references = references::of_glyphs(&face);
        let instance = FaceInstance::new(face, &[]);
        // Its own, so a `glyf` face has no stem hints.
        let mut scratch = Scratch::default();
        let (mut moved, mut total) = (0, 0);
        for ppem in 9..=23 {
            report.check(zones(name, &instance, ppem, &mut scratch));
            match every_glyph(name, &instance, &references, ppem, &mut scratch) {
                Ok((m, t)) => {
                    moved += m;
                    total += t;
                    report.passed += 1;
                }
                Err(failure) => report.failed.push(failure),
            }
        }
        println!(
            "fitting: {name}: {} of {} analysed glyph sizes move when fitted again",
            number(moved),
            number(total)
        );
    }
    for name in &not_run {
        println!("fitting: not run: {name} is absent");
    }
    for failure in report.failed.iter().take(60) {
        println!("FAILED: {failure}");
    }
    println!(
        "fitting: {} passed, {} failed, {} not run",
        number(report.passed),
        number(report.failed.len()),
        number(not_run.len())
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
