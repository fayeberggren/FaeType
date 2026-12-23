//! Bitmap glyphs against fontTools 4.68.0's reading of the HarfBuzz test
//! fonts with `CBDT` or `sbix` tables (API test fonts and in-house shaping
//! fonts), which `tools/bitmap-reference.py` writes into
//! `target/data/bitmaps/`.
//!
//! **Tables.** Every glyph below `maxp`'s count in every strike is
//! located: it must have a PNG record exactly where fontTools lists one,
//! with the same image format, metrics, or origin offsets and type, and the
//! same data by SHA-256. (A HarfBuzz subset lists records for glyphs past
//! its `maxp` count, which FæType does not draw.)
//!
//! **Strikes.** In each face that opens (one HarfBuzz subset lacks `head`,
//! which FæType requires), each glyph with PNG records is drawn at each
//! strike's ppem, at half and twice it, and one above it; each must come
//! from the strike the rule picks among the glyph's records, the nearest at
//! or above the size, else the largest: at that strike's own size its image
//! decoded unchanged, otherwise scaled to the size, placed at its bearings
//! and advance, or for `sbix` with its bottom edge at its origin offsets
//! from the pen, or from its `glyf` bounds' lower left when it has
//! contours, with `hmtx`'s advance, scaled likewise.
//!
//! A suite whose data is absent prints "not run".

mod common;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use faetype::bitmap::{Color, color_glyph};
use faetype::compress::sha256;
use faetype::face::Face;
use faetype::image::part::Part;
use faetype::image::{Form, MAX_WORK, Work, png};
use faetype::tables::ebdt::{Ebdt, Image};
use faetype::tables::eblc::Eblc;
use faetype::tables::metrics::{self, Metrics};
use faetype::tables::sbix::{Record, Sbix};
use faetype::tables::{Directory, Font, Tag};

use common::number;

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

/// The SHA-256 of `data` in hex. O(n).
fn hex(data: &[u8]) -> String {
    sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The texture-form pixels of a PNG. O(pixels).
fn texture(data: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let size = png::size(data).map_err(|e| e.to_string())?;
    let mut out = vec![0; size.bytes()];
    let (part, mut work) = (Part::whole(size), Work::new(MAX_WORK));
    png::decode(data, &part, Form::Texture, &mut work, &mut out).map_err(|e| e.to_string())?;
    Ok((size.width, size.height, out))
}

/// A glyph's record in one strike, decoded: what the glyph must draw as
/// when the strike rule picks it.
struct Candidate {
    strike: f32,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    /// Left, top, and advance at the strike's size; for `sbix`, which
    /// anchors the image's bottom edge, the bottom in place of the top.
    placement: [f32; 3],
    bottom_anchored: bool,
}

/// What one font's strikes hold: each glyph's candidates, and the records
/// found where fontTools lists one.
#[derive(Default)]
struct Candidates {
    glyphs: BTreeMap<u16, Vec<Candidate>>,
    records: usize,
}

/// Whether `glyph`, drawn at `ppem`, is `candidate` unchanged at its
/// strike's size, or scaled to `ppem` otherwise, within rounding.
/// O(pixels).
fn placed(glyph: Color, ppem: f32, candidate: &Candidate) -> Result<(), String> {
    let Color::Bitmap(glyph) = glyph else {
        return Err(format!("drawn as {glyph:?}"));
    };
    let scale = ppem / candidate.strike;
    let expected = (
        ((candidate.width as f32 * scale).round() as u32).max(1),
        ((candidate.height as f32 * scale).round() as u32).max(1),
    );
    if (glyph.width, glyph.height) != expected {
        return Err(format!(
            "size {}×{}, expected {}×{} from the {} ppem strike",
            number(glyph.width),
            number(glyph.height),
            number(expected.0),
            number(expected.1),
            number(candidate.strike)
        ));
    }
    if ppem == candidate.strike && glyph.pixels != candidate.pixels {
        return Err("pixels differ from the decoded strike".into());
    }
    let got = [glyph.left, glyph.top, glyph.advance];
    let mut want = candidate.placement.map(|v| v * scale);
    if candidate.bottom_anchored {
        want[1] += expected.1 as f32;
    }
    if got
        .iter()
        .zip(want)
        .any(|(a, b)| (a - b).abs() > 1e-3 * b.abs().max(1.0))
    {
        return Err(format!("placed at {got:?}, expected {want:?}"));
    }
    Ok(())
}

/// Draws each glyph of `candidates` at each strike's size, half and twice
/// it, and one above it, against the candidate the strike rule picks.
/// O(glyphs × strikes² + pixels).
fn draw(name: &str, face: &Face, candidates: &Candidates, report: &mut Report) {
    for (&glyph, list) in &candidates.glyphs {
        let mut sizes: Vec<f32> = list
            .iter()
            .flat_map(|c| [c.strike, c.strike / 2.0, c.strike * 2.0, c.strike + 1.0])
            .collect();
        sizes.sort_by(f32::total_cmp);
        sizes.dedup();
        for size in sizes {
            let above = list
                .iter()
                .filter(|c| c.strike >= size)
                .min_by(|a, b| a.strike.total_cmp(&b.strike));
            let largest = list.iter().max_by(|a, b| a.strike.total_cmp(&b.strike));
            let candidate = above.or(largest).expect("a glyph has candidates");
            report.check(
                format!("{name} glyph {glyph} at {} ppem", number(size)),
                placed(color_glyph(face, glyph, size), size, candidate),
            );
        }
    }
}

/// `maxp`'s glyph count. O(log t) for t tables.
fn glyph_count(font: &Font) -> u16 {
    font.table(Tag::new(b"maxp"))
        .and_then(|maxp| metrics::glyph_count(maxp).ok())
        .unwrap_or(0)
}

/// Compares the reading of one glyph's record with fontTools' and, when
/// they agree, returns the decoded candidate. O(record bytes + pixels).
type Compare<'a> = dyn FnMut(u16) -> Result<Option<Candidate>, String> + 'a;

/// The checks of one strike: every glyph below the count located, each
/// record compared, the candidates collected. O(glyphs + pixels).
fn strike_glyphs(
    label: &str,
    glyphs: u16,
    has_reference: &dyn Fn(u16) -> bool,
    located: &dyn Fn(u16) -> Result<bool, String>,
    compare: &mut Compare,
    candidates: &mut Candidates,
    report: &mut Report,
) {
    for glyph in 0..glyphs {
        let name = format!("{label} glyph {glyph}");
        let result = match (located(glyph), has_reference(glyph)) {
            (Err(error), _) => Err(error),
            (Ok(false), false) => continue,
            (Ok(false), true) => Err("no record where fontTools has one".into()),
            (Ok(true), false) => Err("a record where fontTools has none".into()),
            (Ok(true), true) => {
                candidates.records += 1;
                compare(glyph).map(|candidate| {
                    if let Some(candidate) = candidate {
                        candidates.glyphs.entry(glyph).or_default().push(candidate);
                    }
                })
            }
        };
        report.check(name, result);
    }
}

/// The `CBDT` checks of one font. O(strikes × glyphs + pixels).
fn cbdt(name: &str, font: &Font, face: Option<&Face>, refs: &[Vec<&str>], report: &mut Report) {
    let glyphs = glyph_count(font);
    // (strike, glyph) → ppem x and y, format, width, height, x, y,
    // advance, and SHA-256.
    let expected: BTreeMap<(usize, u16), &[&str]> = refs
        .iter()
        .filter(|f| f[0] == "cbdt")
        .map(|f| ((f[1].parse().unwrap(), f[4].parse().unwrap()), &f[2..]))
        .filter(|&((_, glyph), _)| glyph < glyphs)
        .collect();
    let tables = (
        font.table(Tag::new(b"CBLC")).map(Eblc::parse),
        font.table(Tag::new(b"CBDT")).map(Ebdt::parse),
    );
    let (Some(Ok(cblc)), Some(Ok(cbdt))) = tables else {
        return report.check(name, Err("CBLC or CBDT missing or rejected".into()));
    };
    let mut candidates = Candidates::default();
    for index in 0..cblc.strike_count() {
        let Ok(strike) = cblc.strike(index) else {
            report.check(format!("{name} strike {index}"), Err("rejected".into()));
            continue;
        };
        let locate = |glyph| cblc.locate(&strike, glyph).map_err(|e| e.to_string());
        let mut compare = |glyph: u16| -> Result<Option<Candidate>, String> {
            let fields = expected[&(index, glyph)];
            let location = locate(glyph)?.expect("located");
            let record = cbdt.glyph(&strike, &location).map_err(|e| e.to_string())?;
            let Image::Png(data) = record.image else {
                return Err("not PNG".into());
            };
            let bearing = record.metrics.horizontal.unwrap_or_default();
            let got = [
                strike.ppem_x.to_string(),
                strike.ppem_y.to_string(),
                glyph.to_string(),
                location.image_format.to_string(),
                record.metrics.width.to_string(),
                record.metrics.height.to_string(),
                bearing.x.to_string(),
                bearing.y.to_string(),
                bearing.advance.to_string(),
                hex(data),
            ];
            if got != fields {
                return Err(format!("read {got:?}, fontTools {fields:?}"));
            }
            let (width, height, pixels) = texture(data)?;
            Ok(Some(Candidate {
                strike: f32::from(strike.ppem_y),
                width,
                height,
                pixels,
                placement: [
                    f32::from(bearing.x),
                    f32::from(bearing.y),
                    f32::from(bearing.advance),
                ],
                bottom_anchored: false,
            }))
        };
        strike_glyphs(
            &format!("{name} strike {index}"),
            glyphs,
            &|glyph| expected.contains_key(&(index, glyph)),
            &|glyph| locate(glyph).map(|l| l.is_some()),
            &mut compare,
            &mut candidates,
            report,
        );
    }
    if candidates.records != expected.len() {
        report.check(
            name,
            Err(format!(
                "{} of fontTools' {} records found",
                number(candidates.records),
                number(expected.len())
            )),
        );
    }
    if let Some(face) = face {
        draw(name, face, &candidates, report);
    }
}

/// The `sbix` checks of one font. O(strikes × glyphs + pixels).
fn sbix(name: &str, font: &Font, face: Option<&Face>, refs: &[Vec<&str>], report: &mut Report) {
    let glyphs = glyph_count(font);
    // (ppem, glyph) → type, x, y, and SHA-256.
    let expected: BTreeMap<(u16, u16), &[&str]> = refs
        .iter()
        .filter(|f| f[0] == "sbix")
        .map(|f| ((f[1].parse().unwrap(), f[2].parse().unwrap()), &f[3..]))
        .filter(|&((_, glyph), _)| glyph < glyphs)
        .collect();
    let corners: BTreeMap<u16, [f32; 2]> = refs
        .iter()
        .filter(|f| f[0] == "contours")
        .map(|f| {
            (
                f[1].parse().unwrap(),
                [f[2].parse().unwrap(), f[3].parse().unwrap()],
            )
        })
        .collect();
    let Some(Ok(table)) = font
        .table(Tag::new(b"sbix"))
        .map(|data| Sbix::parse(data, glyphs))
    else {
        return report.check(name, Err("sbix missing or rejected".into()));
    };
    let mut candidates = Candidates::default();
    for index in 0..table.strike_count() {
        let Ok(strike) = table.strike(index) else {
            report.check(format!("{name} strike {index}"), Err("rejected".into()));
            continue;
        };
        let record = |glyph| strike.record(glyph).map_err(|e| e.to_string());
        let mut compare = |glyph: u16| -> Result<Option<Candidate>, String> {
            let fields = expected[&(strike.ppem, glyph)];
            let record = record(glyph)?.expect("located");
            let kind = String::from_utf8_lossy(&record.kind.0).replace(' ', "_");
            let got = [
                kind.clone(),
                record.origin[0].to_string(),
                record.origin[1].to_string(),
                hex(record.data),
            ];
            if got != fields {
                return Err(format!("read {got:?}, fontTools {fields:?}"));
            }
            match face {
                Some(face) if kind == "png_" => {
                    sbix_candidate(face, strike.ppem, glyph, record, &corners).map(Some)
                }
                _ => Ok(None),
            }
        };
        strike_glyphs(
            &format!("{name} strike {}", strike.ppem),
            glyphs,
            &|glyph| expected.contains_key(&(strike.ppem, glyph)),
            &|glyph| record(glyph).map(|r| r.is_some()),
            &mut compare,
            &mut candidates,
            report,
        );
    }
    if candidates.records != expected.len() {
        report.check(
            name,
            Err(format!(
                "{} of fontTools' {} records found",
                number(candidates.records),
                number(expected.len())
            )),
        );
    }
    if let Some(face) = face {
        draw(name, face, &candidates, report);
    }
}

/// An `sbix` PNG record of `glyph` in the strike of `ppem`, decoded and
/// placed at the strike's size by its bottom edge. O(pixels).
fn sbix_candidate(
    face: &Face,
    ppem: u16,
    glyph: u16,
    record: Record,
    corners: &BTreeMap<u16, [f32; 2]>,
) -> Result<Candidate, String> {
    let (width, height, pixels) = texture(record.data)?;
    let font = face.font();
    let hmtx = font
        .table(Tag::new(b"hmtx"))
        .and_then(|hmtx| Metrics::new(hmtx, face.hhea.metrics).ok())
        .ok_or("no hmtx")?;
    let strike = f32::from(ppem);
    // The bounds' corner and the advance convert from font units.
    let units = strike / f32::from(face.head.units_per_em);
    let [x_min, y_min] = corners.get(&glyph).copied().unwrap_or([0.0; 2]);
    let left = f32::from(record.origin[0]) + x_min * units;
    let bottom = f32::from(record.origin[1]) + y_min * units;
    Ok(Candidate {
        strike,
        width,
        height,
        pixels,
        placement: [left, bottom, f32::from(hmtx.advance(glyph)) * units],
        bottom_anchored: true,
    })
}

fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut report = Report {
        passed: 0,
        failed: Vec::new(),
        not_run: Vec::new(),
    };
    let sets = [
        ("harfbuzz", data.join("harfbuzz/test/api/fonts")),
        (
            "shape",
            data.join("harfbuzz/test/shape/data/in-house/fonts"),
        ),
    ];
    let mut faces = 0;
    for (set, fonts) in sets {
        let Ok(entries) = fs::read_dir(data.join("bitmaps").join(set)) else {
            report.not_run.push(format!("bitmaps/{set}"));
            continue;
        };
        let mut files: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        files.sort();
        for reference in files {
            let file = reference
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let name = format!("{set}/{file}");
            let (Ok(text), Ok(bytes)) =
                (fs::read_to_string(&reference), fs::read(fonts.join(&file)))
            else {
                report.check(&name, Err("unreadable".into()));
                continue;
            };
            let refs: Vec<Vec<&str>> = text.lines().map(|l| l.split(' ').collect()).collect();
            let Ok(directory) = Directory::parse(&bytes, 0) else {
                report.check(&name, Err("not an sfnt".into()));
                continue;
            };
            let font = Font::new(&bytes, &directory);
            let face = Face::parse(Cow::Owned(bytes.clone()), 0).ok();
            faces += usize::from(face.is_some());
            if refs.iter().any(|f| f[0] == "cbdt") {
                cbdt(&name, &font, face.as_ref(), &refs, &mut report);
            }
            if refs.iter().any(|f| f[0] == "sbix") {
                sbix(&name, &font, face.as_ref(), &refs, &mut report);
            }
        }
    }
    for input in &report.not_run {
        println!("bitmaps: not run: {input} is absent; tools/fetch-data.sh writes it");
    }
    for failure in &report.failed {
        println!("bitmaps: FAILED {failure}");
    }
    println!(
        "bitmaps: {} passed, {} failed, {} faces drawn",
        number(report.passed),
        number(report.failed.len()),
        number(faces)
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
