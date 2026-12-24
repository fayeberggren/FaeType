//! Converting fonts between TrueType's outlines and CFF's
//! ([`faetype::convert`]): every face of the font files that
//! `tools/fetch-data.sh` writes into `target/data/` and of `tests/fonts/`, or
//! of the files and directories that you name as arguments, goes to the other
//! kind of outlines and back, and so does the `CFF ` table of each alone.
//!
//! The converted file must hold outlines of the kind asked for, and none of
//! the other; every table that says nothing about outlines, byte for byte;
//! the glyph names, or a loss that says they are gone; and the glyphs, which
//! are compared with those of the font as it was, and those of the font that
//! went there and back with the same: each at the default location, and at
//! [`places::INSIDE`] places inside the design space, at each axis's
//! extremes, and at each named instance as many as [`COMPARED`] allows,
//! spread over them. A glyph must keep its advance and a vertical origin that a
//! table states, and its coverage, drawn at each of [`SIZES`] px per em, may
//! change at no pixel by more than the distance its curves may move does, as
//! [`allowed`] says. Lines of text in several scripts must shape alike, but for
//! marks that a font without anchors has placed by the bounds of its outlines.
//!
//! It prints how many glyphs it compared, the greatest change of a pixel at
//! each size, and what the conversions lost. A set whose data is absent
//! prints "not run".

mod common;
#[path = "common/places.rs"]
mod places;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use faetype::container;
use faetype::convert::{Converted, Loss, Outlines, convert};
use faetype::face::{Face, FaceInstance, Scratch};
use faetype::flatten::{Polygons, flatten};
use faetype::overlap::Union;
use faetype::raster::cells::Rasterizer;
use faetype::raster::{FillRule, Raster, Shape, UNIT};
use faetype::shape::{Direction, Run, shape};
use faetype::simd::Kernel;
use faetype::tables::{Error, Tag};
use faetype::unicode::props::Script;

use common::number;

/// The sets under `target/data/`.
const SETS: [&str; 6] = [
    "harfbuzz",
    "katex",
    "color-fonts",
    "noto-emoji",
    "lm-math",
    "stix-two",
];

/// The sizes that glyphs are drawn at, in px per em: of text, of a title,
/// and one at which half a thousandth of an em is an eighth of a pixel.
const SIZES: [f32; 3] = [16.0, 64.0, 256.0];

/// The most glyphs of a face compared away from the default location.
const COMPARED: usize = 20_000;

/// The most pixels compared at once: a glyph of more at a size is compared at
/// the smaller ones alone.
const MAX_PIXELS: i64 = 230_000;

/// How many times as large glyphs are drawn in each direction to be compared,
/// so that the flattening of curves changes little.
const FINE: i32 = 4;

/// The tables that a conversion makes anew, leaves out, or corrects.
const CHANGED: [&[u8; 4]; 27] = [
    b"head", b"hhea", b"hmtx", b"vhea", b"vmtx", b"maxp", b"post", b"VORG", b"HVAR", b"VVAR",
    b"glyf", b"loca", b"gvar", b"CFF ", b"CFF2", b"gasp", b"DSIG", b"cvt ", b"fpgm", b"prep",
    b"cvar", b"hdmx", b"VDMX", b"LTSH", b"GPOS", b"BASE", b"GDEF",
];

/// The tables that a conversion leaves out or cuts down only where it reports
/// the loss beside each.
const REPORTED: [(&[u8; 4], Loss); 5] = [
    (b"VARC", Loss::Parts),
    (b"kerx", Loss::Points),
    (b"lcar", Loss::Points),
    (b"bsln", Loss::Points),
    (b"opbd", Loss::Points),
];

/// Fonts whose glyphs' advances and texts are not compared, or that are refused,
/// each with its reason.
const EXCEPTIONS: [(&str, &str); 3] = [
    (
        "a80ae54f8ad6577653d6bd370d6a81b37bdd7e79.ttf",
        "composites that take a component's metrics have others in hmtx, which count at the \
         default location alone",
    ),
    (
        "fcbaa518d3cce441ed37ae3b1fed6a19e9b54efd.ttf",
        ".notdef has contours of one point each, which draw nothing, but whose bounds place the \
         marks that stand on it",
    ),
    (
        "cff2-large-store.otf",
        "200 regions, of which each glyph has its own few, pass the 65.535 bytes that CFF2 \
         has for them",
    ),
];

/// Lines of text that shape by letters, marks, and features.
const TEXTS: [(&str, Script, Direction); 6] = [
    (
        "AVATAR To fi ffl 1/2 e\u{301}a\u{30a}\u{323} \u{1e69}",
        Script::Latin,
        Direction::LeftToRight,
    ),
    ("Ελλάδα ΑΥΤΟ", Script::Greek, Direction::LeftToRight),
    ("السَّلَامُ عَلَيْكُمْ", Script::Arabic, Direction::RightToLeft),
    ("שָׁלוֹם", Script::Hebrew, Direction::RightToLeft),
    ("क्षत्रिय हिन्दी", Script::Devanagari, Direction::LeftToRight),
    ("「縦書き」、日本。", Script::Han, Direction::LeftToRight),
];

/// The greatest change of a pixel's coverage, of 255, at `size` px per em when
/// a glyph went `ways` ways: that of two edges in it which move by a thousandth
/// of an em each time, as a curve's new shape and the rounding of its points
/// may move them, and 8 for what flattening, rounding points to raster units and
/// uniting contours change. O(1).
fn allowed(size: f32, ways: u32) -> u8 {
    (255.0 * (0.002 * size * ways as f32) + 8.0).min(255.0) as u8
}

/// What the workers found.
#[derive(Default)]
struct Report {
    fonts: usize,
    glyphs: usize,
    texts: usize,
    /// Fonts without outlines or a table they need, or that cannot be read.
    without: usize,
    failed: Vec<String>,
    /// The greatest change of a pixel by the kind converted to, the ways
    /// went, and the size, and where.
    changes: BTreeMap<(&'static str, u32, u32), (u8, String)>,
    /// The fonts that lost something, by what.
    lost: BTreeMap<String, usize>,
}

impl Report {
    /// O(the smaller's entries).
    fn merge(&mut self, other: Report) {
        self.fonts += other.fonts;
        self.glyphs += other.glyphs;
        self.texts += other.texts;
        self.without += other.without;
        self.failed.extend(other.failed);
        for (key, change) in other.changes {
            let greatest = self.changes.entry(key).or_default();
            if change > *greatest {
                *greatest = change;
            }
        }
        for (loss, fonts) in other.lost {
            *self.lost.entry(loss).or_default() += fonts;
        }
    }
}

/// The coverage of a glyph, in the pixels from `corner`.
#[derive(Default)]
struct Drawn {
    polygons: Polygons,
    /// The first and the last pixel of its bounds, none for a blank glyph.
    bounds: Option<[i32; 4]>,
}

/// `glyph` of `instance` at `size` px per em, `None` when it cannot be drawn.
/// O(its outline's cost).
fn draw(instance: &FaceInstance, glyph: u16, size: f32, scratch: &mut Scratch) -> Option<Drawn> {
    let scale = FINE as f32 * size / f32::from(instance.face().units_per_em());
    let mut commands = Vec::new();
    let transform = [scale, 0.0, 0.0, -scale, 0.0, 0.0];
    (instance.outline(glyph, transform, scratch, &mut commands)).ok()?;
    let mut polygons = Polygons::default();
    flatten(&commands, &mut polygons);
    let pixel = UNIT * FINE;
    let bounds = polygons.bounds().map(|[x0, y0, x1, y1]| {
        [
            x0.div_euclid(pixel),
            y0.div_euclid(pixel),
            x1.div_euclid(pixel) + 1,
            y1.div_euclid(pixel) + 1,
        ]
    });
    Some(Drawn { polygons, bounds })
}

/// The greatest change of a pixel's coverage between `a` and `b`, `None`
/// where they pass [`MAX_PIXELS`]. O(p + n) for p pixels and n lines.
fn change(a: &Drawn, b: &Drawn) -> Option<u8> {
    let Some(first) = a.bounds.or(b.bounds) else {
        return Some(0);
    };
    let [of_a, of_b] = [a, b].map(|drawn| drawn.bounds.unwrap_or(first));
    let bounds = [
        of_a[0].min(of_b[0]),
        of_a[1].min(of_b[1]),
        of_a[2].max(of_b[2]),
        of_a[3].max(of_b[3]),
    ];
    let [width, height] = [0, 1].map(|axis| i64::from(bounds[axis + 2] - bounds[axis]));
    if width * height > MAX_PIXELS {
        return None;
    }
    let (a, b) = (coverage(a, bounds), coverage(b, bounds));
    let changes = a.iter().zip(&b).map(|(&a, &b)| a.abs_diff(b));
    changes.max()
}

/// `drawn` in the pixels of `bounds`. O(p + n) for p pixels and n lines.
fn coverage(drawn: &Drawn, [x0, y0, x1, y1]: [i32; 4]) -> Vec<u8> {
    let [x, y, width, height] = [x0, y0, x1 - x0, y1 - y0].map(|v| v * FINE);
    let area = Raster {
        x,
        y,
        width: width as u32,
        height: height as u32,
    };
    let mut shape = Shape::new(&drawn.polygons, FillRule::NonZero, usize::MAX);
    shape.unite(&mut Union::default(), u64::MAX, usize::MAX);
    let [stride, fine] = [width as usize, FINE as usize];
    let mut samples = vec![0; stride * height as usize];
    Rasterizer::default().fill(Kernel::chosen(), &shape, &area, &mut samples, stride);
    let mut out = Vec::with_capacity(samples.len() / (fine * fine));
    for rows in samples.chunks_exact(stride * fine) {
        out.extend((0..stride).step_by(fine).map(|x| {
            let row = |y| rows[y * stride + x..][..fine].iter();
            let sum: u32 = (0..fine).flat_map(row).map(|&v| u32::from(v)).sum();
            (sum / (fine * fine) as u32) as u8
        }));
    }
    out
}

/// The font files under `path`, sorted, or `path` itself. O(f log f) for f
/// files.
fn font_files(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(path) else {
        out.push(path.to_path_buf());
        return;
    };
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase());
        let font = |e: &str| ["ttf", "otf", "ttc", "otc", "woff", "woff2"].contains(&e);
        if path.is_dir() || extension.is_some_and(|extension| font(&extension)) {
            font_files(&path, out);
        }
    }
}

/// The default location and, for a variable face, [`places::INSIDE`] places
/// inside its design space, each axis's extremes, and each named instance.
/// O(a × n) for a axes and n named instances.
fn locations(face: &Face) -> Vec<Vec<(Tag, f32)>> {
    let mut locations = vec![Vec::new()];
    locations.extend(places::inside(face.axes()));
    locations.extend(places::extremes(face));
    locations
}

/// Compares the glyphs of `to` with those of `from`, of which `ways`
/// conversions made it that left `blank` glyphs out and `still` without their
/// variations, all or those along an axis: O(l × c) for l locations and the c
/// cost of the glyphs drawn.
fn compare(
    name: &str,
    [from, to]: [&Arc<Face>; 2],
    (kind, ways): (&'static str, u32),
    [mut blank, still]: [usize; 2],
    report: &mut Report,
) {
    let odd = EXCEPTIONS.iter().any(|(font, _)| name.contains(font));
    let mut stopped = BTreeSet::new();
    if from.glyph_count != to.glyph_count {
        let counts = [from, to].map(|face| number(face.glyph_count));
        (report.failed).push(format!("{name}: {} glyphs became {}", counts[0], counts[1]));
        return;
    }
    let locations = locations(from);
    let away = (locations.len() - 1) * usize::from(from.glyph_count);
    let step = away.div_ceil(COMPARED).max(1);
    // Without anchors a mark is placed by the bounds of the outlines, which
    // move with their points, as is one that the font has no glyph for. Marks
    // in a stack each add their part. The bounds of a glyph that no longer
    // varies say nothing.
    let table = |tag| from.font().table(Tag::new(tag));
    let gpos = table(b"GPOS").unwrap_or_default();
    let placed = gpos.windows(4).any(|tag| tag == b"mark");
    let by_bounds = i32::from(from.units_per_em()) / 50;
    // Where no table has them, the vertical origins come from the control points,
    // which are others.
    let stated = table(b"VORG")
        .or(table(b"glyf").and(table(b"vmtx")))
        .is_some();
    let mut scratch = Scratch::default();
    let mut failures = 0;
    for (place, location) in locations.iter().enumerate() {
        let [a, b] = [from, to].map(|face| FaceInstance::new(Arc::clone(face), location));
        // `from` where one axis, or each, is at its default.
        let mut held: Vec<Vec<(Tag, f32)>> = vec![Vec::new()];
        held.extend((0..location.len()).map(|axis| {
            let mut location = location.clone();
            location.remove(axis);
            location
        }));
        let held = held.iter().filter(|_| still > 0);
        let held = held.map(|location| FaceInstance::new(Arc::clone(from), location));
        let held: Vec<FaceInstance> = held.collect();
        let [first, step] = if place == 0 {
            [0, 1]
        } else {
            [place % step, step]
        };
        for glyph in (first..usize::from(from.glyph_count)).step_by(step) {
            let glyph = glyph as u16;
            let mut fail = |what: String| {
                failures += 1;
                if failures <= 4 {
                    (report.failed).push(format!("{name}: glyph {glyph} at {location:?}: {what}"));
                }
            };
            let advances = [&a, &b].map(|face| face.advance(glyph, &mut scratch));
            if advances[0] != advances[1] && !odd {
                fail(format!("its advance is {advances:?}"));
            }
            let origins = [&a, &b].map(|face| face.vertical_origin(glyph, &mut scratch));
            if stated && origins[0] != origins[1] {
                fail(format!("its vertical origin is {origins:?}"));
            }
            report.glyphs += 1;
            for size in SIZES {
                let [Some(before), after] =
                    [&a, &b].map(|face| draw(face, glyph, size, &mut scratch))
                else {
                    break;
                };
                let Some(after) = after else {
                    fail("it cannot be drawn".into());
                    break;
                };
                if after.bounds.is_none() && before.bounds.is_some() && place == 0 && blank > 0 {
                    blank -= 1;
                    break;
                }
                let Some(change) = change(&before, &after) else {
                    break;
                };
                let as_held = |held: &FaceInstance| {
                    let held = draw(held, glyph, size, &mut scratch);
                    let change = held.and_then(|held| self::change(&held, &after));
                    change.is_some_and(|change| change <= allowed(size, ways))
                };
                if change > allowed(size, ways) && held.iter().any(as_held) {
                    stopped.insert(glyph);
                    break;
                }
                let key = (kind, ways, size as u32);
                let greatest = report.changes.entry(key).or_default();
                if change > greatest.0 {
                    *greatest = (change, format!("glyph {glyph} at {location:?} of {name}"));
                }
                if change > allowed(size, ways) {
                    fail(format!("at {size} px a pixel changes by {change}"));
                    break;
                }
            }
        }
        for (text, script, direction) in TEXTS.into_iter().filter(|_| !odd) {
            let run = Run {
                text,
                range: 0..text.len(),
                script,
                language: "",
                direction,
                size: 16,
            };
            let [mut a, mut b] = [&a, &b].map(|face| shape(face, &run, &[]));
            report.texts += 1;
            for (a, b) in a.glyphs.iter_mut().zip(&mut b.glyphs) {
                let [x, y] = [a.x_offset - b.x_offset, a.y_offset - b.y_offset];
                let near = still > 0 || x.abs() <= by_bounds && y.abs() <= by_bounds;
                if (!placed || a.glyph == 0) && near {
                    (a.x_offset, a.y_offset) = (b.x_offset, b.y_offset);
                }
            }
            if a != b {
                let differ = a.glyphs.iter().zip(&b.glyphs).find(|(a, b)| a != b);
                (report.failed).push(format!(
                    "{name} at {location:?}: {text} shapes differently: {differ:?}"
                ));
            }
        }
    }
    if stopped.len() > still {
        let glyphs = [stopped.len(), still].map(number);
        let [found, said] = glyphs;
        (report.failed).push(format!(
            "{name}: {found} glyphs no longer vary as they did, not {said}"
        ));
    }
}

/// The tables of face `index` of `data`. O(n) for its n bytes.
fn tables(data: &[u8], index: u32) -> Result<BTreeMap<Tag, Vec<u8>>, Error> {
    let opened = container::open(data, index)?;
    let face = container::Sfnt::read(&opened.data, opened.offset)?;
    let tables = face.tables.into_iter();
    Ok(tables
        .map(|(tag, table)| (tag, table.into_owned()))
        .collect())
}

/// Whether face `index` of `to` has the outlines `kind` and the tables of
/// that face of `from`, but for those that `lost` explains. O(n) for their n
/// bytes.
fn check_tables(
    [from, to]: [&[u8]; 2],
    index: u32,
    kind: Outlines,
    lost: &[Loss],
) -> Result<(), String> {
    let [from, to] = [from, to].map(|data| tables(data, index));
    let (from, to) = (from.unwrap(), to.map_err(|error| format!("{error:?}"))?);
    let has = |tag| to.contains_key(&Tag::new(tag));
    let truetype = [has(b"glyf"), has(b"loca")];
    let cff = has(b"CFF ") || has(b"CFF2");
    let right = match kind {
        Outlines::TrueType => truetype == [true; 2] && !cff,
        Outlines::Cff => truetype == [false; 2] && cff,
    };
    if !right {
        return Err(format!("not the outlines of {kind:?}"));
    }
    let reported = REPORTED.iter().filter(|(_, loss)| lost.contains(loss));
    let changed = CHANGED.iter().chain(reported.map(|(tag, _)| tag));
    let changed: Vec<Tag> = changed.map(|tag| Tag::new(tag)).collect();
    let kept = |tables: &BTreeMap<Tag, Vec<u8>>| -> BTreeMap<Tag, Vec<u8>> {
        let mut kept = tables.clone();
        kept.retain(|tag, _| !changed.contains(tag));
        kept
    };
    if kept(&from) != kept(&to) {
        return Err("a table that has nothing to do with outlines changed".into());
    }
    Ok(())
}

/// A glyph of `to` that lost the name it has in `from`, which only one that
/// an earlier glyph has too may, and glyph 0's. O(g) for g glyphs.
fn renamed(from: &Face, to: &Face) -> Option<u16> {
    let names = from.glyph_names()?;
    let new = to.glyph_names();
    (1..from.glyph_count).find(|&glyph| {
        let own = names.name(glyph);
        let first = own.is_some_and(|name| name != b".notdef" && names.glyph(name) == Some(glyph));
        first && new.as_ref().and_then(|new| new.name(glyph)) != own
    })
}

/// The kind of outlines of `data`'s first face, `None` when it has none, or
/// lacks a table that its kind needs. O(n) for n bytes.
fn kind(data: &[u8]) -> Option<Outlines> {
    let tables = tables(data, 0).ok()?;
    let has = |tag| tables.contains_key(&Tag::new(tag));
    let whole = [b"head", b"hhea", b"hmtx", b"maxp"].into_iter().all(has);
    if has(b"glyf") {
        whole.then_some(Outlines::TrueType)
    } else {
        (has(b"CFF ") || whole && has(b"CFF2")).then_some(Outlines::Cff)
    }
}

/// The `CFF ` table that the first face of `data` draws from, `None` where it
/// has none. O(n) for n bytes.
fn cff_table(data: &[u8]) -> Option<Vec<u8>> {
    kind(data).filter(|kind| *kind == Outlines::Cff)?;
    tables(data, 0).ok()?.remove(&Tag::new(b"CFF "))
}

/// Takes the font file `data`, called `name`, to the other kind of outlines and
/// back. O(its conversions' and comparisons' cost).
fn check(name: &str, data: &[u8], report: &mut Report) {
    let Some(from) = kind(data) else {
        report.without += 1;
        return;
    };
    let faces = container::faces(data).unwrap();
    let open = |data: &[u8]| -> Result<Vec<Arc<Face>>, Error> {
        (0..faces)
            .map(|index| Face::parse(Cow::Owned(data.to_vec()), index).map(Arc::new))
            .collect()
    };
    let Ok(before) = open(data) else {
        report.without += 1;
        return;
    };
    let (to, there) = match from {
        Outlines::TrueType => (Outlines::Cff, "CFF"),
        Outlines::Cff => (Outlines::TrueType, "TrueType"),
    };
    report.fonts += 1;
    let mut last = data.to_vec();
    let mut lost = Vec::new();
    let [mut blank, mut still] = [0; 2];
    for (ways, kind) in [(1, to), (2, from)] {
        let Converted { data: made, losses } = match convert(&last, kind) {
            Ok(converted) => converted,
            Err(error) => {
                if !EXCEPTIONS.iter().any(|(font, _)| name.contains(font)) {
                    (report.failed).push(format!("{name}: not converted to {kind:?}: {error:?}"));
                }
                return;
            }
        };
        for loss in losses {
            lost.push(loss);
            match loss {
                Loss::Blank(glyphs) => blank += glyphs,
                Loss::Still(glyphs) => still += glyphs,
                _ => {}
            }
            let said = loss.to_string();
            let said = said.trim_end_matches(|c: char| c.is_ascii_digit() || ": ".contains(c));
            *report.lost.entry(format!("{kind:?}: {said}")).or_default() += 1;
        }
        let after = match open(&made) {
            Ok(after) => after,
            Err(error) => {
                (report.failed).push(format!("{name}: does not open as {kind:?}: {error:?}"));
                return;
            }
        };
        for (index, (before, after)) in before.iter().zip(&after).enumerate() {
            let name = match faces {
                1 => format!("{name} ({ways})"),
                _ => format!("{name}, face {index} ({ways})"),
            };
            if let Err(failure) = check_tables([data, &made], index as u32, kind, &lost) {
                report.failed.push(format!("{name}: {failure}"));
            }
            if let Some(glyph) = renamed(before, after).filter(|_| !lost.contains(&Loss::Names)) {
                (report.failed).push(format!("{name}: glyph {glyph} lost its name unsaid"));
            }
            compare(
                &name,
                [before, after],
                (there, ways),
                [blank, still],
                report,
            );
        }
        last = made;
    }
}

/// O(the files' cost).
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut files = Vec::new();
    let mut not_run = Vec::new();
    let named = std::env::args_os().skip(1).map(PathBuf::from);
    let named: Vec<PathBuf> = named.filter(|path| path.exists()).collect();
    if named.is_empty() {
        for set in SETS {
            match data.join(set) {
                dir if dir.is_dir() => font_files(&dir, &mut files),
                _ => not_run.push(set),
            }
        }
        font_files(&root.join("tests/fonts"), &mut files);
    }
    for path in &named {
        font_files(path, &mut files);
    }
    let next = AtomicUsize::new(0);
    let merged = Mutex::new(Report::default());
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut own = Report::default();
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (name, data) = (path.display().to_string(), fs::read(path).unwrap());
                    let bare = cff_table(&data).filter(|table| *table != data);
                    let bare = bare.map(|table| (format!("{name}, its CFF table alone"), table));
                    for (name, data) in [(name, data)].into_iter().chain(bare) {
                        let run = AssertUnwindSafe(|| check(&name, &data, &mut own));
                        if catch_unwind(run).is_err() {
                            own.failed.push(format!("{name}: panicked"));
                        }
                    }
                }
                merged.lock().unwrap().merge(own);
            });
        }
    });
    let mut report = merged.into_inner().unwrap();
    for set in &not_run {
        println!("convert: not run: target/data/{set} is absent");
    }
    report.failed.sort();
    for failure in report.failed.iter().take(60) {
        println!("FAILED: {failure}");
    }
    for ((kind, ways, size), (change, place)) in &report.changes {
        let went = if *ways == 1 { "" } else { " and back" };
        println!(
            "convert: to {kind}{went}, at {} px a pixel changes by at most {}: {place}",
            number(size),
            number(change)
        );
    }
    for (loss, fonts) in &report.lost {
        println!("convert: {} fonts lost: {loss}", number(fonts));
    }
    println!(
        "convert: {} fonts there and back, {} without outlines, {} glyphs and {} texts compared, \
         {} failed, {} not run",
        number(report.fonts),
        number(report.without),
        number(report.glyphs),
        number(report.texts),
        number(report.failed.len()),
        number(not_run.len())
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
