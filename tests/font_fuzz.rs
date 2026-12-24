//! Seeded mutation fuzzing of font opening, outlines, and rasters: the test
//! fonts in `tests/fonts/`, one built here with a `cmap` of format 2, and
//! when `tools/fetch-data.sh` has fetched them, the HarfBuzz API test
//! fonts, KaTeX's WOFF and WOFF2 fonts, and the COLRv1 test fonts of
//! googlefonts/color-fonts, each at most 64 KiB, and the `CFF ` tables of
//! those that have one, alone. Each of a fixed number of iterations mutates
//! one seed with a generator seeded by the iteration, opens every face of
//! the result (up to four), and at random coordinates loads the outlines,
//! advances, rasters, colour glyphs (COLR pictures and colour bitmaps), and
//! `EBDT` bitmaps of its first glyphs and some random ones, every other
//! glyph grid-fitted, and reads its metrics, names, character mapping,
//! glyph names, codes, and CIDs, `MATH` table (every constant, and the
//! glyph information of random glyphs, stretched to targets from below
//! their variants to past the repetition cap), and `BASE` table (every
//! script's baselines and extents, and the baselines of four scripts),
//! checking that nothing panics, also in drawing the rasters, that every
//! raster and picture stays within the size it reports, that fitting moves no
//! point horizontally and none by more than a pixel vertically, that every
//! glyph assembly holds the glyphs its repetitions give, that a glyph's name or
//! CID leads back to the first glyph that has it, that a WOFF or WOFF2 face
//! that decodes whole also decodes in part, listing its tables at their lengths
//! and giving each one asked for as the whole face holds it, and that what of
//! the result compresses to WOFF or WOFF2 unpacks to as many faces, which open.
//! Every [`CONVERTED`]th input also goes to the other kind of outlines and
//! back, where each face that opened must open, with as many glyphs, all of
//! which draw. A failure prints the iteration, which reproduces its input.
//! Missing fetched corpora print "not run"; the test-font seeds always run.

mod common;
#[path = "common/random.rs"]
mod random;

use std::borrow::Cow;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::bitmap::{self, EmbeddedBitmap};
use faetype::color::{self, Rendered, Style};
use faetype::container::{self, Format};
use faetype::convert::{Outlines, convert};
use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::{Mode, Reference};
use faetype::outline::{Command, IDENTITY};
use faetype::raster::{Raster, UNIT};
use faetype::tables::Tag;
use faetype::tables::base::{self, BaseTable, Baseline};
use faetype::tables::math::{Axis, Constant, Corner, MathTable, Stretched};
use faetype::tables::{Directory, Font};
use faetype::unicode::props::Script;

use common::number;
use random::Random;

/// Mutated inputs in all.
const ITERATIONS: u64 = 20_000;

/// Seeds larger than this are left out, to keep iterations quick.
const MAX_SEED: u64 = 64 << 10;

/// The most pixels a side of a raster whose coverage is drawn, for the same.
const MAX_DRAWN: u32 = 1024;

/// Of how many inputs one is converted.
const CONVERTED: usize = 8;

/// Applies one to eight mutations: a flipped bit, a byte or a 16-bit
/// field set to a boundary or random value, an inserted or deleted byte,
/// a truncation, or a copied span. Fonts are mostly offsets and counts, so
/// field-sized writes reach their checks. O(n).
fn mutate(input: &[u8], random: &mut Random) -> Vec<u8> {
    let mut data = input.to_vec();
    for _ in 0..1 + random.below(8) {
        if data.len() < 2 {
            data.push(random.next() as u8);
            continue;
        }
        let at = random.below(data.len() - 1);
        match random.below(7) {
            0 => data[at] ^= 1 << random.below(8),
            1 => data[at] = [0, 0xff, 0x7f, 0x80, 1, random.next() as u8][random.below(6)],
            2 => {
                let value: u16 =
                    [0, 0xffff, 0x7fff, 0x8000, 1, random.next() as u16][random.below(6)];
                data[at..at + 2].copy_from_slice(&value.to_be_bytes());
            }
            3 => data.insert(at, random.next() as u8),
            4 => {
                data.remove(at);
            }
            5 => data.truncate(at.max(12)),
            _ => {
                let length = 1 + random.below(32.min(data.len() - at));
                let span = data[at..at + length].to_vec();
                let to = random.below(data.len());
                data.splice(to..to, span);
            }
        }
    }
    data
}

/// Checks that `fitted`, `unfitted` grid-fitted at `scale` pixels per font
/// unit, has the same commands and x coordinates, and no y more than a
/// pixel away. O(n) for n commands.
fn moved_within_a_pixel(
    unfitted: &[Command],
    fitted: &[Command],
    scale: f32,
) -> Result<(), String> {
    let points = |command: &Command| -> Vec<[f32; 2]> {
        match *command {
            Command::Move(p) | Command::Line(p) => vec![p],
            Command::Quad(c, p) => vec![c, p],
            Command::Cubic(c0, c1, p) => vec![c0, c1, p],
            Command::Close => Vec::new(),
        }
    };
    if unfitted.len() != fitted.len() {
        return Err("fitting changed the commands".into());
    }
    for (a, b) in unfitted.iter().zip(fitted) {
        if std::mem::discriminant(a) != std::mem::discriminant(b) {
            return Err(format!("fitting changed {a:?} into {b:?}"));
        }
        for (p, q) in points(a).into_iter().zip(points(b)) {
            if p[0] != q[0] || !((q[1] - p[1]) * scale).abs().le(&(1.0 + 1e-3)) {
                return Err(format!("fitting moved {p:?} to {q:?}"));
            }
        }
    }
    Ok(())
}

/// Reads every baseline and the extents of every script of both axes
/// of `table`, for no language and a language and feature no table is
/// likely to name. O(s × (t × log t + log l + log f)) for s scripts, t
/// baseline tags, l language systems, and f features.
fn exercise_base(table: &BaseTable) {
    for axis in [base::Axis::Horizontal, base::Axis::Vertical] {
        let Some(axis) = table.axis(axis) else {
            continue;
        };
        let tags: Vec<Tag> = axis.baseline_tags().collect();
        for script in axis.script_tags() {
            let Some(script) = axis.script(script) else {
                continue;
            };
            let _ = script.default_baseline();
            for &tag in &tags {
                let _ = script.baseline(tag);
            }
            let _ = script.min_max(None, None);
            let _ = script.min_max(Some(Tag(*b"RUS ")), Some(Tag(*b"titl")));
        }
    }
}

/// Reads every constant of `math` of `instance`, with `glyphs` glyphs,
/// and the glyph information of 16 random glyphs, stretching each along
/// both axes to targets from below a variant to past the repetition cap
/// and beyond numbers. O(16 × (log c + v + p² + g)) for c glyphs with
/// information, v variants, p parts, and g glyphs of an assembly.
fn exercise_math(
    math: &MathTable,
    instance: &FaceInstance,
    glyphs: u16,
    random: &mut Random,
) -> Result<(), String> {
    if let Some(constants) = math.constants() {
        for constant in Constant::ALL {
            let _ = constants.get(constant);
        }
        let _ = constants.script_percent_scale_down();
        let _ = constants.script_script_percent_scale_down();
        let _ = constants.radical_degree_bottom_raise_percent();
    }
    let info = math.glyph_info();
    let _ = math.variants().min_connector_overlap();
    let mut scratch = Scratch::default();
    for _ in 0..16 {
        let glyph = random.below(usize::from(glyphs) + 2) as u16;
        let _ = info.italic_correction(glyph);
        let _ = info.top_accent_attachment(glyph, instance.advance(glyph, &mut scratch));
        let _ = info.is_extended_shape(glyph);
        for corner in [
            Corner::TopRight,
            Corner::TopLeft,
            Corner::BottomRight,
            Corner::BottomLeft,
        ] {
            let _ = info.kern_at(glyph, corner, random.below(4000) as f32 - 2000.0);
        }
        for axis in [Axis::Vertical, Axis::Horizontal] {
            for target in [-1.0, 0.0, 500.0, 5000.0, 1e7, f32::INFINITY, f32::NAN] {
                let Stretched::Assembly(assembly) = math.stretch(glyph, axis, target) else {
                    continue;
                };
                let repetitions = assembly.repetitions() as usize;
                let expected: usize = assembly
                    .assembly()
                    .parts()
                    .map(|part| if part.extender { repetitions } else { 1 })
                    .sum();
                let count = assembly.glyphs().count();
                if count != expected || count == 0 {
                    return Err(format!(
                        "glyph {glyph}'s assembly to {} holds {} glyphs, not {}",
                        number(target),
                        number(count),
                        number(expected)
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Whether face `index` of `data`, which opens, has outlines of `kind`. O(n)
/// for n bytes.
fn has(data: &[u8], index: u32, kind: Outlines) -> bool {
    let opened = container::open(data, index).unwrap();
    let face = container::Sfnt::read(&opened.data, opened.offset).unwrap();
    let has = |tag| face.tables.contains_key(&Tag::new(tag));
    match kind {
        Outlines::TrueType => has(b"glyf"),
        Outlines::Cff => has(b"CFF ") || has(b"CFF2"),
    }
}

/// Whether what `data` converts to, and that again, opens as it does, with
/// glyphs that all draw. O(its conversions' cost).
fn check_converted(data: &[u8]) -> Result<(), String> {
    for kinds in [
        [Outlines::Cff, Outlines::TrueType],
        [Outlines::TrueType, Outlines::Cff],
    ] {
        let mut last = Cow::Borrowed(data);
        for kind in kinds {
            let Ok(converted) = convert(&last, kind) else {
                break;
            };
            for index in 0..container::faces(&last).unwrap() {
                let open = |data: &[u8]| Face::parse(Cow::Owned(data.to_vec()), index);
                let Ok(before) = open(&last) else {
                    continue;
                };
                let after = match open(&converted.data) {
                    Ok(after) if after.glyph_count == before.glyph_count => Arc::new(after),
                    other => {
                        let other = other.map(|face| number(face.glyph_count));
                        return Err(format!("as {kind:?}, face {index} opens as {other:?}"));
                    }
                };
                if has(&last, index, kind) {
                    continue;
                }
                let instance = FaceInstance::new(after, &[]);
                let (mut scratch, mut commands) = (Scratch::default(), Vec::new());
                for glyph in 0..before.glyph_count {
                    commands.clear();
                    (instance.outline(glyph, IDENTITY, &mut scratch, &mut commands))
                        .map_err(|error| format!("as {kind:?}, glyph {glyph}: {error:?}"))?;
                }
            }
            last = Cow::Owned(converted.data);
        }
    }
    Ok(())
}

/// The tables a WOFF or WOFF2 face is decoded in part for: those
/// discovery's face records read, and the glyph tables a WOFF2 transform
/// rebuilds.
const PARTS: [&[&[u8; 4]]; 2] = [
    &[
        b"COLR", b"GPOS", b"GSUB", b"OS/2", b"cmap", b"fvar", b"head", b"hhea", b"maxp", b"name",
        b"post",
    ],
    &[b"glyf", b"hmtx"],
];

/// Whether `flavor` is an sfnt version, and so opens a directory, here one
/// of no tables. O(1).
fn is_sfnt(flavor: u32) -> bool {
    let mut empty = [0; 12];
    empty[..4].copy_from_slice(&flavor.to_be_bytes());
    Directory::parse(&empty, 0).is_ok()
}

/// Checks that each of the first `faces` of the WOFF or WOFF2 file `data`
/// that decodes whole to an sfnt decodes in part for each of [`PARTS`], all
/// of them together: listing the whole face's tables, each but `glyf`,
/// which a WOFF2 transform may rebuild at another length, at the whole
/// face's length, and giving each table asked for as the whole face holds
/// it and no other. The seeds' `glyf` tables stay well within a short
/// `loca`'s reach, past which the whole face's `loca` takes longer offsets
/// than a part lists, as its `head` then says. O(output bytes × parts).
fn check_parts(data: &[u8], faces: u32) -> Result<(), String> {
    let opened = (0..faces).map(|index| container::open(data, index).ok());
    let opened: Vec<_> = opened.collect();
    if opened.iter().all(Option::is_none) {
        return Ok(());
    }
    for part in PARTS {
        let wanted: Vec<Tag> = part.iter().map(|tag| Tag::new(tag)).collect();
        let mut stream = Vec::new();
        let decoded = container::tables(data, 0..faces, &wanted, &mut stream)
            .map_err(|error| format!("a face decodes whole but none in part: {error:?}"))?;
        for ((index, decoded), whole) in decoded.enumerate().zip(&opened) {
            let Some(whole) = whole else {
                continue;
            };
            let decoded = decoded.map_err(|error| {
                format!("face {index} decodes whole but not in part: {error:?}")
            })?;
            let directory = match Directory::parse(&whole.data, whole.offset) {
                Ok(directory) => directory,
                // The decoded face starts with the flavor the file gives it,
                // and is refused when mutation made that no sfnt's.
                Err(_) if !is_sfnt(decoded.flavor) => continue,
                Err(error) => {
                    return Err(format!("face {index}'s decoded directory: {error:?}"));
                }
            };
            let font = Font::new(&whole.data, &directory);
            let tags: Vec<Tag> = decoded.tables.iter().map(|table| table.tag).collect();
            let records = directory.records(&whole.data);
            let whole_tags: Vec<Tag> = records.iter().map(|record| record.tag).collect();
            if tags != whole_tags {
                return Err(format!(
                    "face {index} lists {tags:?} in part, {whole_tags:?} whole"
                ));
            }
            for table in &decoded.tables {
                let given = table.data.as_deref();
                let asked = wanted.contains(&table.tag);
                if (asked && given != font.table(table.tag)) || (!asked && given.is_some()) {
                    return Err(format!(
                        "face {index}'s {:?} decoded in part differs from the whole face's",
                        table.tag
                    ));
                }
                // A length is the whole face's, but a WOFF2 glyf not rebuilt
                // keeps its origLength, as does a head not asked for, which the
                // whole face may cut to 54 bytes.
                let length = font.table(table.tag).map(|its| its.len() as u32);
                let kept = [b"glyf", b"head"].map(Tag::new).contains(&table.tag);
                if !kept && Some(table.length) != length {
                    return Err(format!(
                        "face {index}'s {:?} is {} bytes in part, {} whole",
                        table.tag,
                        number(table.length),
                        length.map_or_else(|| "absent".into(), number)
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Checks that the name and CID of each glyph of `face` lead back to the
/// first glyph that has them, and reads its encoding and the `cmap`
/// subtables that PDF asks for. O(g) for g glyphs.
fn exercise_names(face: &Face) -> Result<(), String> {
    let _ = face.encoding();
    for (platform, encoding) in [(3, 0), (3, 1), (1, 0)] {
        let map = face.cmap_subtable(platform, encoding);
        for code in [0, 65, 255, 0x8140, 0xf041, 0x1_f600] {
            let _ = map.and_then(|map| map.glyph(code));
        }
    }
    let (names, cids) = (face.glyph_names(), face.cids());
    for glyph in 0..face.glyph_count {
        if let Some(names) = &names
            && let Some(name) = names.name(glyph)
        {
            let first = names.glyph(name);
            if first.is_none_or(|first| first > glyph || names.name(first) != Some(name)) {
                return Err(format!("glyph {glyph}'s name leads to {first:?}"));
            }
        }
        if let Some(cids) = &cids
            && let Some(cid) = cids.cid(glyph)
        {
            let first = cids.glyph(cid);
            if first.is_none_or(|first| first > glyph || cids.cid(first) != Some(cid)) {
                return Err(format!("glyph {glyph}'s CID leads to {first:?}"));
            }
        }
    }
    Ok(())
}

/// The largest input that is compressed, one in eight, to keep iterations
/// quick.
const MAX_SOURCE: usize = 16 << 10;

/// Checks that what `data` compresses to unpacks to as many faces, which
/// open. O(n) for n bytes, by the encoders' work for each.
fn check_writers(data: &[u8]) -> Result<(), String> {
    let faces = container::faces(data).unwrap_or(0);
    for (file, faces) in [
        (container::to_woff(data, 0), 1),
        (container::to_woff2(data), faces),
    ] {
        let Ok(file) = file else {
            continue;
        };
        let fail = |error| format!("what it compresses to: {error}");
        let font = container::unpack(&file).map_err(fail)?;
        if container::faces(&font) != Ok(faces) {
            return Err("other faces once compressed".into());
        }
        for index in 0..faces {
            container::open(&file, index).map_err(fail)?;
        }
    }
    Ok(())
}

/// Exercises every face of `data`. O(faces × glyphs tried × their cost).
fn exercise(data: &[u8], random: &mut Random) -> Result<(), String> {
    let _ = container::unpack(data);
    if data.len() <= MAX_SOURCE && random.below(8) == 0 {
        check_writers(data)?;
    }
    let faces = container::faces(data).unwrap_or(1).min(4);
    if let Ok(Format::Woff | Format::Woff2) = container::format(data) {
        check_parts(data, faces)?;
    }
    for index in 0..faces {
        let Ok(face) = Face::parse(Cow::Owned(data.to_vec()), index) else {
            continue;
        };
        let face = Arc::new(face);
        let settings: Vec<_> = face
            .axes()
            .iter()
            .map(|axis| {
                let span = (axis.max - axis.min).max(1.0);
                let value =
                    axis.min - 0.1 * span + 1.2 * span * (random.below(1001) as f32 / 1000.0);
                (axis.tag, value)
            })
            .collect();
        let instance = FaceInstance::new(face.clone(), &settings);
        let _ = color::has_color(&face);
        let mut scratch = Scratch::default();
        let mut commands = Vec::new();
        let mut fitted = Vec::new();
        let mut pixels = Vec::new();
        let count = face.glyph_count;
        let random_glyphs: Vec<u16> = (0..8)
            .map(|_| random.below(usize::from(count)) as u16)
            .collect();
        let glyphs = (0..count.min(24)).chain(random_glyphs);
        for glyph in glyphs {
            commands.clear();
            let _ = instance.outline(glyph, IDENTITY, &mut scratch, &mut commands);
            let _ = instance.advance(glyph, &mut scratch);
            let _ = instance.vertical_advance(glyph, &mut scratch);
            let _ = instance.vertical_origin(glyph, &mut scratch);
            let size = [1.0, 7.5, 16.0, 31.25, 120.0][random.below(5)];
            let phase = [random.below(4) as f32 / 4.0, random.below(4) as f32 / 4.0];
            let _ = bitmap::color_glyph(&face, glyph, size);
            let _ = color::has_color_glyph(&face, glyph);
            let style = Style {
                size,
                phase,
                palette: random.below(3) as u16,
                foreground: [0.2, 0.6, 0.9, 0.8],
            };
            if let Ok(Rendered::Picture(p)) = color::render(&instance, glyph, &style, &mut scratch)
            {
                let (width, height) = (p.picture.width as usize, p.picture.height as usize);
                if p.picture.pixels.len() != 4 * width * height {
                    return Err(format!(
                        "glyph {glyph}'s {} × {} picture holds {} bytes",
                        number(width),
                        number(height),
                        number(p.picture.pixels.len())
                    ));
                }
            }
            let _ = bitmap::coverage_glyph(&face, glyph, size, EmbeddedBitmap::default());
            let mode = if glyph % 2 == 0 {
                Mode::Light(Reference::LATIN)
            } else {
                Mode::None
            };
            if mode == Mode::Light(Reference::LATIN) {
                fitted.clear();
                let loaded = instance.fitted_outline(glyph, size, mode, &mut scratch, &mut fitted);
                if loaded.is_ok() {
                    let scale = size / f32::from(face.units_per_em());
                    moved_within_a_pixel(&commands, &fitted, scale).map_err(|error| {
                        format!("glyph {glyph} at {} ppem: {error}", number(size))
                    })?;
                }
            }
            let raster = match glyph % 4 {
                0 | 1 => FaceInstance::raster,
                _ => FaceInstance::turned_raster,
            };
            let drawn = raster(&instance, glyph, size, phase, mode, &mut scratch);
            if let Some(Raster { width, height, .. }) = drawn {
                let shape = scratch.figure().shape();
                let unit = if shape.is_large() { 4 * UNIT } else { UNIT };
                let inside = |&[x, y]: &[i32; 2]| {
                    (0..=width as i32 * unit).contains(&x)
                        && (0..=height as i32 * unit).contains(&y)
                };
                let points = &shape.polylines().points;
                if let Some(point) = points.iter().find(|&point| !inside(point)) {
                    return Err(format!(
                        "glyph {glyph}'s point {point:?} leaves its {} × {} raster",
                        number(width),
                        number(height)
                    ));
                }
                if width <= MAX_DRAWN && height <= MAX_DRAWN {
                    pixels.clear();
                    pixels.resize((width * height) as usize, 0);
                    scratch.fill(&mut pixels, width as usize);
                }
            }
        }
        let _ = instance.metrics();
        if let Some(math) = instance.math([1.0, 16.0, 120.0][random.below(3)]) {
            exercise_math(&math, &instance, count, random)?;
        }
        let size = [1.0, 16.0, 120.0][random.below(3)];
        if let Some(table) = instance.base(size) {
            exercise_base(&table);
        }
        for script in [
            Script::Latin,
            Script::Han,
            Script::Devanagari,
            Script::Common,
        ] {
            let baselines = instance.baselines(script, size);
            let _ = Baseline::ALL.map(|baseline| baselines.get(baseline));
        }
        for c in ['A', 'é', '\u{a0}', '€', '中', '😀', '\u{f041}'] {
            let _ = face.glyph(c);
            let _ = face.variant(c, '\u{fe0f}');
        }
        exercise_names(&face)?;
        let _ = face.name(1);
        let _ = face.stat();
        let _ = face.gasp(12);
        let _ = face.needs_bytecode();
    }
    if random.below(CONVERTED) == 0 {
        check_converted(data)?;
    }
    Ok(())
}

/// A font of four empty glyphs whose `cmap` maps through format 2: the bytes
/// 0x41 to 0x43 alone, and 0x40 to 0x42 after 0x81. O(1).
fn two_byte_font() -> Vec<u8> {
    const GLYPHS: u16 = 4;
    let mut keys = [0; 256];
    keys[0x81] = 8;
    // Each subheader's first low byte, how many, delta, and range offset.
    let subheaders = [[0x41, 3, 0, 10], [0x40, 3, 0xffff, 8]];
    let glyphs = [1, 2, 3, 2, 3, 4];
    let mut subtable = vec![2, 2 * (3 + 256 + 8 + 6), 0];
    subtable.extend(keys);
    subtable.extend(subheaders.as_flattened());
    subtable.extend(glyphs);
    let mut cmap = vec![0, 2, 1, 0, 0, 20, 3, 1, 0, 20];
    cmap.extend(subtable);
    let mut head = vec![1, 0, 1, 0, 0, 0, 0x5f0f, 0x3cf5, 0, 1000];
    head.extend([0; 12]);
    head.extend([0, 8, 2, 0, 0]);
    let mut hhea = vec![1, 0, 800, 0xff38, 0];
    hhea.extend([0; 12]);
    hhea.push(1);
    let mut hmtx = vec![500];
    hmtx.extend([0; GLYPHS as usize]);
    let tables = [
        (b"cmap", cmap),
        (b"glyf", vec![0; 2]),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", vec![0; GLYPHS as usize + 1]),
        (b"maxp", vec![0, 0x5000, GLYPHS]),
    ];
    let mut data: Vec<u8> = [1, 0, tables.len() as u16, 64, 2, 48]
        .map(u16::to_be_bytes)
        .concat();
    let mut at = data.len() + 16 * tables.len();
    for (tag, table) in &tables {
        let length = 2 * table.len();
        data.extend(*tag);
        data.extend([0, at as u32, length as u32].map(u32::to_be_bytes).concat());
        at += length.next_multiple_of(4);
    }
    for (_, table) in &tables {
        data.extend(table.iter().flat_map(|word: &u16| word.to_be_bytes()));
        data.resize(data.len().next_multiple_of(4), 0);
    }
    data
}

/// The fetched files under `dir` with one of `extensions`, at most
/// `MAX_SEED` bytes, or `None` when `dir` is absent. O(f log f).
fn seeds(dir: &Path, extensions: &[&str]) -> Option<Vec<Vec<u8>>> {
    let mut paths: Vec<_> = fs::read_dir(dir)
        .ok()?
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| extensions.contains(&e))
        })
        .filter(|path| fs::metadata(path).is_ok_and(|m| m.len() <= MAX_SEED))
        .collect();
    paths.sort();
    Some(paths.iter().map(|path| fs::read(path).unwrap()).collect())
}

/// O(ITERATIONS × an iteration's cost).
fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut corpus: Vec<Vec<u8>> = [
        include_bytes!("fonts/ComicMono.ttf").as_slice(),
        include_bytes!("fonts/ComicMono-Bold.ttf").as_slice(),
        include_bytes!("fonts/ComicNeue-Regular.ttf").as_slice(),
        include_bytes!("fonts/ComicNeue-Bold.ttf").as_slice(),
    ]
    .iter()
    .map(|font| font.to_vec())
    .collect();
    let own = two_byte_font();
    let face = Face::parse(Cow::Owned(own.clone()), 0).expect("the built font opens");
    let mapped = ['A', 'C', '\u{8140}', '\u{8142}'].map(|c| face.glyph(c));
    assert_eq!(mapped, [Some(1), Some(3), Some(1), Some(3)]);
    corpus.push(own);
    let mut not_run = Vec::new();
    for (dir, extensions) in [
        ("harfbuzz/test/api/fonts", &["ttf", "otf"][..]),
        ("katex/fonts", &["woff", "woff2"][..]),
        ("color-fonts/fonts", &["ttf"][..]),
    ] {
        match seeds(&data.join(dir), extensions) {
            Some(found) => corpus.extend(found),
            None => not_run.push(dir),
        }
    }
    let bare = |font: &Vec<u8>| {
        let face = Face::parse(Cow::Owned(font.clone()), 0).ok()?;
        Some(face.font().table(Tag::new(b"CFF "))?.to_vec())
    };
    let tables: Vec<Vec<u8>> = corpus.iter().filter_map(bare).collect();
    corpus.extend(tables);
    let mut failed = Vec::new();
    for iteration in 0..ITERATIONS {
        let mut random = Random::new(iteration);
        let seed = &corpus[random.below(corpus.len())];
        let input = mutate(seed, &mut random);
        let outcome = catch_unwind(AssertUnwindSafe(|| exercise(&input, &mut random)));
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(failure)) => failed.push(format!("iteration {iteration}: {failure}")),
            Err(_) => failed.push(format!("iteration {iteration}: panicked")),
        }
    }
    for dir in &not_run {
        println!("font_fuzz: not run: target/data/{dir} is absent");
    }
    for failure in failed.iter().take(40) {
        println!("FAILED: {failure}");
    }
    println!(
        "font_fuzz: {} iterations over {} seeds, {} failed",
        number(ITERATIONS),
        number(corpus.len()),
        number(failed.len())
    );
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
