//! Every font file under `tests/fonts/` and, when `tools/fetch-data.sh` has
//! fetched it, `target/data/`, or in the directories given as arguments,
//! compressed to WOFF and WOFF2 and decompressed again.
//!
//! **WOFF.** Each face gives back every table as it is, and a well-formed
//! file of one face (W3C WOFF, section 5) itself, bit for bit.
//!
//! **WOFF2.** The whole file gives back each face with every table but
//! `DSIG`: `glyf` with the same outlines, boxes, instructions, and
//! composites, `loca` for it, `head` with bit 11 of its flags set and the
//! size of that `loca`'s offsets, and any other as it is; and
//! `container::open` gives the same tables. A collection's faces share the
//! tables that they shared.
//!
//! Files past [`MAX_FILE`] bytes run only in directories given as
//! arguments; they, and files with a face that does not open, are counted as
//! not run.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use faetype::container::{self, Format, Sfnt};
use faetype::outline::IDENTITY;
use faetype::tables::glyf::{self, Loca};
use faetype::tables::{Directory, Tag, u16_at};

use common::number;

/// The largest file of the fetched data that runs, to keep the suite quick.
const MAX_FILE: u64 = 1 << 20;

/// The tables of a face by tag.
type Tables = BTreeMap<Tag, Vec<u8>>;

/// The font files under `directories`. O(f log f) for f files there.
fn fonts(directories: &[PathBuf]) -> Vec<PathBuf> {
    let mut pending = directories.to_vec();
    let mut fonts = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            let extension = path.extension().and_then(|extension| extension.to_str());
            if path.is_dir() {
                pending.push(path);
            } else if matches!(extension, Some("ttf" | "otf" | "ttc" | "otc")) {
                fonts.push(path);
            }
        }
    }
    fonts.sort();
    fonts
}

/// Each face of the font file `data`: its version and tables, or an error.
fn read(data: &[u8]) -> Result<Vec<(u32, Tables)>, String> {
    let fail = |error: faetype::tables::Error| error.to_string();
    let faces = (0..container::faces(data).map_err(fail)?).map(|index| {
        let opened = container::open(data, index).map_err(fail)?;
        let face = Sfnt::read(&opened.data, opened.offset).map_err(fail)?;
        let tables = face.tables.into_iter();
        let tables = tables.map(|(tag, table)| (tag, table.into_owned()));
        Ok((face.version, tables.collect()))
    });
    faces.collect()
}

/// Whether the sfnt `data` is well-formed as W3C WOFF, section 5, says: its
/// tables one after another from the directory on, padded with zeros, the
/// checksums and search fields right. O(n) for n bytes.
fn well_formed(data: &[u8]) -> bool {
    let field = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let count = field(4) >> 16;
    let search = 16 << count.max(1).ilog2();
    let right = [search, count.max(1).ilog2() as usize, 16 * count - search];
    let fields = [6, 8, 10].map(|at| usize::from(u16_at(data, at).unwrap()));
    let mut records: Vec<[usize; 5]> = (0..count)
        .map(|i| 12 + 16 * i)
        .map(|at| [field(at + 8), field(at + 12), field(at + 4), field(at), at])
        .collect();
    let sorted = records.is_sorted_by_key(|record| record[3]);
    records.sort();
    let mut end = 12 + 16 * count;
    for [offset, length, sum, tag, _] in records {
        let Some(table) = data.get(offset..offset + length) else {
            return false;
        };
        let mut own = container::checksum(table);
        if tag == u32::from_be_bytes(*b"head") as usize && length >= 12 {
            own = own.wrapping_sub(field(offset + 8) as u32);
        }
        if offset != end || own as usize != sum || length == 0 {
            return false;
        }
        end = (offset + length).next_multiple_of(4);
        let padding = data.get(offset + length..end);
        if padding.is_none_or(|padding| padding.iter().any(|&byte| byte != 0)) {
            return false;
        }
    }
    sorted && fields == right && end == data.len() && container::checksum(data) == 0xb1b0_afba
}

/// Checks that the glyphs of two `glyf` say the same: their contours, boxes,
/// the ends of their contours, their instructions, overlap flags, and
/// components; the points are for the outlines to tell. O(n) for n bytes.
fn same_glyphs(a: &Tables, b: &Tables) -> Result<(), String> {
    let glyphs = |tables: &Tables, index: u16| -> Option<(i16, [i16; 4], Vec<u8>)> {
        let table = |tag| tables.get(&Tag::new(tag)).map(Vec::as_slice);
        let long = u16_at(table(b"head")?, 50).ok()? != 0;
        let loca = Loca::new(table(b"loca")?, long, index + 1).ok()?;
        let glyph = glyf::glyph(table(b"glyf")?, &loca, index).ok()??;
        // A simple glyph's bytes up to its first flag.
        let ends = 2 * usize::try_from(glyph.contours).unwrap_or(0);
        let mut told = glyph.body.to_vec();
        if glyph.contours == 0 {
            return None;
        }
        if glyph.contours > 0 {
            let flags = ends + 2 + usize::from(u16_at(&told, ends).ok()?);
            if let Some(flag) = told.get_mut(flags) {
                *flag &= 0x40;
            }
            told.truncate(flags + 1);
        }
        Some((glyph.contours.max(-1), glyph.bounds, told))
    };
    for index in 0..u16_at(&a[&Tag::new(b"maxp")], 4).unwrap_or(0) {
        let [a, b] = [a, b].map(|tables| glyphs(tables, index));
        let same = match (&a, &b) {
            (Some(a), Some(b)) => {
                // A composite's bytes may have others after them.
                let length = a.2.len().min(b.2.len());
                (a.0, a.1) == (b.0, b.1) && a.2[..length] == b.2[..length]
            }
            (a, b) => a.is_none() && b.is_none(),
        };
        if !same {
            return Err(format!("glyph {index}: {a:?} and {b:?}"));
        }
    }
    Ok(())
}

/// Checks that face `index` of two font files has the same outlines. O(n)
/// for n points.
fn same_outlines(a: &[u8], b: &[u8], index: u32) -> Result<(), String> {
    let faces = [a, b].map(|data| faetype::face::Face::parse(data.to_vec().into(), index));
    let [Ok(a), Ok(b)] = faces else {
        // Neither may open, for want of other tables.
        return Ok(());
    };
    let glyphs = a.glyph_count;
    let instances = [a, b].map(|face| faetype::face::FaceInstance::new(face.into(), &[]));
    let mut scratch = faetype::face::Scratch::default();
    for glyph in 0..glyphs {
        let [a, b] = instances.each_ref().map(|instance| {
            let mut commands = Vec::new();
            let loaded = instance.outline(glyph, IDENTITY, &mut scratch, &mut commands);
            (loaded.is_ok(), format!("{commands:?}"))
        });
        if a != b {
            return Err(format!("the outline of glyph {glyph} differs"));
        }
    }
    Ok(())
}

/// What a file's check found, beside failures.
#[derive(Default)]
struct Counts {
    faces: usize,
    /// Files that came back from WOFF bit for bit.
    identical: usize,
    /// The bytes of the files, and of what WOFF and WOFF2 made of them.
    sizes: [usize; 3],
}

/// Checks one font file. O(n) for n bytes, by the encoders' work for each.
fn check(data: &[u8]) -> Result<Counts, String> {
    let fail = |error: faetype::tables::Error| error.to_string();
    let faces = read(data)?;
    let mut counts = Counts {
        faces: faces.len(),
        ..Counts::default()
    };
    for (index, face) in (0..).zip(&faces) {
        let woff = container::to_woff(data, index).map_err(fail)?;
        let unpacked = container::unpack(&woff).map_err(fail)?;
        let mut expected = face.clone();
        let mut found = read(&unpacked)?.remove(0);
        for (_, tables) in [&mut expected, &mut found] {
            clear_adjustment(tables);
        }
        if expected != found {
            return Err("WOFF: tables differ".into());
        }
        if container::format(data) == Ok(Format::Sfnt) && well_formed(data) {
            if *unpacked != *data {
                return Err("WOFF: a well-formed file differs".into());
            }
            counts.identical += 1;
        }
        counts.sizes[1] += woff.len();
    }
    let woff2 = container::to_woff2(data).map_err(fail)?;
    let unpacked = container::unpack(&woff2).map_err(fail)?;
    counts.sizes[0] = data.len();
    counts.sizes[2] = woff2.len();
    let found = read(&unpacked)?;
    let opened = read(&woff2)?;
    if [&found, &opened].map(Vec::len) != [faces.len(); 2] {
        return Err("WOFF2: another count of faces".into());
    }
    for (index, face) in (0..).zip(faces) {
        let (version, mut expected) = face;
        let (mut found, mut opened) = (found[index].clone(), opened[index].clone());
        if found.0 != version || opened.0 != version {
            return Err("WOFF2: another version".into());
        }
        expected.remove(&Tag::new(b"DSIG"));
        for tables in [&mut expected, &mut found.1, &mut opened.1] {
            clear_adjustment(tables);
        }
        if found != opened {
            return Err(format!("WOFF2: face {index} opens unlike it unpacks"));
        }
        let mut found = found.1;
        let [glyf, loca, head] = [b"glyf", b"loca", b"head"].map(Tag::new);
        if let Some(flags) = expected.get_mut(&head).and_then(|head| head.get_mut(16)) {
            *flags |= 8;
        }
        // Offsets of another size may lead to the same glyphs.
        if [glyf, loca].map(|tag| expected.get(&tag) == found.get(&tag)) != [true; 2] {
            same_glyphs(&expected, &found).map_err(|error| format!("WOFF2: {error}"))?;
            same_outlines(data, &unpacked, index as u32)?;
            for tables in [&mut expected, &mut found] {
                tables.remove(&glyf);
                tables.remove(&loca);
                // `same_glyphs` goes by the size of the offsets.
                tables.get_mut(&head).unwrap()[50..52].fill(0);
            }
        }
        for (tag, table) in &expected {
            if found.get(tag) != Some(table) {
                return Err(format!("WOFF2: face {index}: {tag:?} differs"));
            }
        }
        if expected.len() != found.len() {
            return Err("WOFF2: other tables".into());
        }
    }
    if places(&unpacked) > places(data) {
        return Err("WOFF2: tables that were shared are not".into());
    }
    Ok(counts)
}

/// Sets `head`'s `checkSumAdjustment` to 0. O(1).
fn clear_adjustment(tables: &mut Tables) {
    let head = tables.get_mut(&Tag::new(b"head"));
    if let Some(field) = head.and_then(|head| head.get_mut(8..12)) {
        field.fill(0);
    }
}

/// How many places in the font file `data` its faces' tables lie at.
/// O(t log t) for t tables.
fn places(data: &[u8]) -> usize {
    let faces = 0..container::faces(data).unwrap();
    let mut places: Vec<(Tag, u32)> = Vec::new();
    for index in faces {
        let offset = container::open(data, index).unwrap().offset;
        let directory = Directory::parse(data, offset).unwrap();
        places.extend(directory.records(data).iter().map(|r| (r.tag, r.offset)));
    }
    places.sort();
    places.dedup();
    places.len()
}

fn main() -> ExitCode {
    let given: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (paths, most) = if given.is_empty() {
        let fetched = root.join("target/data");
        let mut directories = vec![root.join("tests/fonts")];
        if fetched.is_dir() {
            directories.push(fetched);
        } else {
            println!("containers: not run: target/data; tools/fetch-data.sh fetches it");
        }
        (fonts(&directories), MAX_FILE)
    } else {
        (fonts(&given), u64::MAX)
    };
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let results = std::thread::scope(|scope| {
        let run = || {
            let mut results = Vec::new();
            while let Some(path) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
                let data = fs::read(path).unwrap();
                if data.len() as u64 > most {
                    results.push((path, None));
                    continue;
                }
                let result = match read(&data) {
                    Ok(_) => Some(check(&data)),
                    Err(_) => None,
                };
                results.push((path, result));
            }
            results
        };
        let threads: Vec<_> = (0..workers).map(|_| scope.spawn(run)).collect();
        let results = threads
            .into_iter()
            .flat_map(|thread| thread.join().unwrap());
        results.collect::<Vec<_>>()
    });
    let mut total = Counts::default();
    let (mut passed, mut failed, mut left_out) = (0, 0, 0);
    for (path, result) in results {
        match result {
            Some(Ok(counts)) => {
                passed += 1;
                total.faces += counts.faces;
                total.identical += counts.identical;
                for (total, size) in total.sizes.iter_mut().zip(counts.sizes) {
                    *total += size;
                }
            }
            Some(Err(failure)) => {
                failed += 1;
                println!("containers: FAILED {}: {failure}", path.display());
            }
            None => left_out += 1,
        }
    }
    println!(
        "containers: {} files of {} faces passed, {} failed, {} not run",
        number(passed),
        number(total.faces),
        number(failed),
        number(left_out)
    );
    println!(
        "containers: {} came back from WOFF bit for bit; {} bytes became {} as WOFF, \
         a file for each face, and {} as WOFF2",
        number(total.identical),
        number(total.sizes[0]),
        number(total.sizes[1]),
        number(total.sizes[2])
    );
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
