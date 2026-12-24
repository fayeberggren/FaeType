//! Golden coverage: the pixels of every glyph of a pinned corpus against the
//! hashes of `tests/data/golden.txt`, which one set serves on every CPU.
//!
//! **Corpus.** The faces of the font files of [`SETS`] and `tests/fonts/`,
//! at the default location, and a variable face also at the least and at the
//! greatest value of all its axes. Each glyph is drawn at each of [`SIZES`],
//! unfitted and grid-fitted, and in colour where the face has a colour
//! presentation of it ([`drawings`]).
//!
//! **Hashes.** One 32-bit hash covers the drawings of [`GROUP`] glyphs. It
//! takes each pixel that is not empty with its place relative to the pen, so
//! the box that a raster is drawn in may change without it.
//!
//! **Instructions.** Each `glyf` face with `fpgm`, `prep`, `cvt `, `cvar`,
//! or glyph instructions must give the same hashes without them
//! ([`instructions`]).
//!
//! Without an argument, the suite compares the corpus with the file. After
//! `cargo test --release --test golden --`, one of these does another thing:
//!
//! | Argument | Does |
//! |---|---|
//! | `record` | Writes the file |
//! | `keep DIR` | Writes every drawing into the directory DIR |
//! | `against DIR` | Prints which glyphs differ from those kept in DIR, by how many pixels, and by how much ([`compare`]) |
//!
//! `tools/golden-compare.sh` runs the last two, on an earlier revision and
//! on this one.
//!
//! A set that is absent prints "not run", and its lines of the file are left
//! out of the comparison.

#[path = "../common/mod.rs"]
mod common;
mod compare;
#[path = "../common/corpus.rs"]
mod corpus;
mod instructions;
#[path = "../common/references.rs"]
mod references;

use std::collections::BTreeMap;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use faetype::color::{self, Rendered, Style};
use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::{Mode, Reference};

use common::number;

/// The sets whose font files the suite draws, within `target/data/`.
const SETS: [&str; 9] = [
    "harfbuzz/test",
    "katex/fonts",
    "stix-two/fonts",
    "lm-math",
    "noto/fonts",
    "noto-cjk/Sans",
    "source-sans/VF",
    "noto-emoji/fonts",
    "color-fonts/fonts/test_glyphs",
];

/// The sizes, in pixels per em, each with its pen's offset right of a whole
/// pixel.
const SIZES: [(f32, f32); 3] = [(12.0, 0.0), (17.0, 0.25), (40.0, 0.5)];

/// The drawings of a glyph at each size.
const KINDS: [&str; 3] = ["unfitted", "fitted", "in colour"];

/// The glyphs of a hash.
const GROUP: u16 = 32;

/// The glyphs of a block, the work that a CPU takes at a time.
const BLOCK: u16 = 64 * GROUP;

/// A drawing: its pixels in rows of `width`, each of `channels` bytes, the
/// first `at` pixels right of and below the pen's whole pixel.
struct Drawing {
    at: [i32; 2],
    width: usize,
    channels: usize,
    pixels: Vec<u8>,
}

impl Drawing {
    /// Its pixels that are not empty, each with its place. O(p) for p
    /// pixels.
    fn inked(&self) -> impl Iterator<Item = ([i32; 2], &[u8])> {
        let pixels = self.pixels.chunks_exact(self.channels).enumerate();
        pixels
            .filter(|(_, pixel)| pixel.iter().any(|&channel| channel != 0))
            .map(|(index, pixel)| {
                let [x, y] = self.at;
                let (column, row) = (index % self.width, index / self.width);
                ([x + column as i32, y + row as i32], pixel)
            })
    }
}

/// Gives `draw` each drawing of `glyph` that covers a pixel, with its index:
/// its size's in [`SIZES`] × 3 + its kind's in [`KINDS`], fitted by
/// `reference`. O(as for [`FaceInstance::raster`], [`Scratch::fill`], and
/// [`color::render`]).
fn drawings(
    instance: &FaceInstance,
    glyph: u16,
    reference: Reference,
    scratch: &mut Scratch,
    mut draw: impl FnMut(usize, Drawing),
) {
    for (index, (size, phase)) in SIZES.into_iter().enumerate() {
        let phase = [phase, 0.0];
        for (kind, mode) in [Mode::None, Mode::Light(reference)].into_iter().enumerate() {
            if let Some(area) = instance.raster(glyph, size, phase, mode, scratch) {
                let (at, width) = ([area.x, area.y], area.width as usize);
                let mut pixels = vec![0; width * area.height as usize];
                scratch.fill(&mut pixels, width);
                draw(
                    3 * index + kind,
                    Drawing {
                        at,
                        width,
                        channels: 1,
                        pixels,
                    },
                );
            }
        }
        let style = Style {
            size,
            phase,
            palette: 0,
            foreground: [0.1, 0.4, 0.7, 1.0],
        };
        let (at, width, pixels) = match color::render(instance, glyph, &style, scratch) {
            Ok(Rendered::Picture(p)) => ([p.x, p.y], p.picture.width, p.picture.pixels),
            Ok(Rendered::Bitmap(b)) => (
                [b.left.floor() as i32, (-b.top).floor() as i32],
                b.width,
                b.pixels,
            ),
            _ => continue,
        };
        draw(
            3 * index + 2,
            Drawing {
                at,
                width: width as usize,
                channels: 4,
                pixels,
            },
        );
    }
}

/// A face of the corpus at one location, drawn as [`Block`]s.
struct Entry {
    /// `<file> <face> <location>`, the file's path within `target/data/`
    /// or the repository.
    name: String,
    instance: FaceInstance,
    /// What fits each glyph.
    references: Arc<[Reference]>,
    /// The same without instructions, for a face that has any.
    bare: Option<FaceInstance>,
}

impl Entry {
    /// O(1).
    fn glyphs(&self) -> u16 {
        self.instance.face().glyph_count
    }
}

/// [`BLOCK`] glyphs of an entry from `first` on, or as many as it has.
struct Block<'a> {
    entry: &'a Entry,
    first: u16,
}

impl Block<'_> {
    /// O(1) for the iterator.
    fn glyphs(&self) -> std::ops::Range<u16> {
        self.first..self.first.saturating_add(BLOCK).min(self.entry.glyphs())
    }

    /// The hash of each [`GROUP`] of its glyphs, as `instance` draws them.
    /// O(as for [`drawings`]).
    fn hashes(&self, instance: &FaceInstance) -> Vec<u32> {
        let (mut scratch, mut hashes) = (Scratch::default(), Vec::new());
        for glyph in self.glyphs() {
            if glyph % GROUP == 0 {
                hashes.push(0xcbf2_9ce4_8422_2325u64);
            }
            let hash = hashes.last_mut().unwrap();
            let mut mix = |value: u64| {
                *hash = (*hash ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                *hash ^= *hash >> 32;
            };
            let reference = self.entry.references[usize::from(glyph)];
            drawings(
                instance,
                glyph,
                reference,
                &mut scratch,
                |index, drawing| {
                    mix(u64::from(glyph) << 8 | index as u64);
                    for ([x, y], pixel) in drawing.inked() {
                        mix(u64::from(x as u32) << 32 | u64::from(y as u32));
                        mix(pixel
                            .iter()
                            .fold(1, |all, &channel| all << 8 | u64::from(channel)));
                    }
                },
            );
        }
        hashes.into_iter().map(|hash| hash as u32).collect()
    }
}

/// The blocks of `entries`, in order. O(b) for b blocks.
fn blocks(entries: &[Entry]) -> Vec<Block<'_>> {
    let split = |entry| {
        let firsts = (0..Entry::glyphs(entry)).step_by(usize::from(BLOCK));
        firsts.map(move |first| Block { entry, first })
    };
    entries.iter().flat_map(split).collect()
}

/// The entries of the font file at `path`, named `name`, none of a face that
/// does not open. O(f × (as for [`Face::parse_shared`] and
/// [`instructions::strip`])) for f faces.
fn entries(path: &Path, name: &str) -> Vec<Entry> {
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let data: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let mut entries = Vec::new();
    for index in 0..faces {
        let Ok(face) = Face::parse_shared(data.clone(), index) else {
            continue;
        };
        let bare = instructions::strip((*data).as_ref(), index)
            .map(|data| Arc::new(Face::parse(data.into(), 0).unwrap()));
        let face = Arc::new(face);
        let axes = face.axes();
        let mut locations = vec![("default", Vec::new())];
        if !axes.is_empty() {
            let least = axes.iter().map(|axis| (axis.tag, axis.min)).collect();
            let greatest = axes.iter().map(|axis| (axis.tag, axis.max)).collect();
            locations.extend([("least", least), ("greatest", greatest)]);
        }
        let references: Arc<[Reference]> = references::of_glyphs(&face).into();
        entries.extend(locations.into_iter().map(|(location, settings)| Entry {
            name: format!("{name} {index} {location}"),
            instance: FaceInstance::new(face.clone(), &settings),
            references: references.clone(),
            bare: bare.clone().map(|face| FaceInstance::new(face, &settings)),
        }));
    }
    entries
}

/// What `tests/data/golden.txt` holds: by entry, its glyphs and its hashes.
type Golden = BTreeMap<String, (u16, Vec<u32>)>;

/// The text of `golden`. O(h) for h hashes.
fn write(golden: &Golden) -> String {
    let mut text = String::from(
        "# The golden coverage of tests/golden/: a line per face and location, with its\n\
         # glyphs, then a hash of each 32 of them. Written by\n\
         # `cargo test --release --test golden -- record`.\n",
    );
    for (name, (glyphs, hashes)) in golden {
        writeln!(text, "{name} {glyphs}").unwrap();
        for row in hashes.chunks(8) {
            for hash in row {
                write!(text, " {hash:08x}").unwrap();
            }
            text.push('\n');
        }
    }
    text
}

/// The golden coverage that `text` holds, as [`write`] writes it. O(b log e)
/// for b bytes and e entries.
fn read(text: &str) -> Golden {
    let mut golden = Golden::new();
    let mut hashes = &mut Vec::new();
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        if let Some(row) = line.strip_prefix(' ') {
            hashes.extend(
                row.split(' ')
                    .map(|hash| u32::from_str_radix(hash, 16).unwrap()),
            );
        } else {
            let (name, glyphs) = line.rsplit_once(' ').unwrap();
            let entry = golden.entry(name.to_string()).or_default();
            entry.0 = glyphs.parse().unwrap();
            hashes = &mut entry.1;
        }
    }
    golden
}

/// Where `recorded` and `drawn`, the coverage of the sets that are present,
/// differ. O(h) for h hashes.
fn differences(recorded: &Golden, drawn: &Golden, absent: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    for (name, (glyphs, hashes)) in drawn {
        let Some((recorded_glyphs, recorded)) = recorded.get(name) else {
            found.push(format!("{name} is not recorded"));
            continue;
        };
        if recorded_glyphs != glyphs {
            found.push(format!("{name} has {glyphs} glyphs, not {recorded_glyphs}"));
            continue;
        }
        let groups = hashes.iter().zip(recorded).enumerate();
        let changed: Vec<String> = groups
            .filter(|(_, (hash, recorded))| hash != recorded)
            .map(|(group, _)| {
                let first = group * usize::from(GROUP);
                let last = (first + usize::from(GROUP)).min(usize::from(*glyphs)) - 1;
                format!("{first} to {last}")
            })
            .collect();
        if !changed.is_empty() {
            let of = changed.len();
            let listed = changed[..of.min(6)].join(", ");
            found.push(format!("{name} changed in {of} groups of glyphs: {listed}"));
        }
    }
    let missing = recorded.keys().filter(|name| {
        !drawn.contains_key(*name) && !absent.iter().any(|set| name.starts_with(set))
    });
    found.extend(missing.map(|name| format!("{name} is recorded, and does not open")));
    found
}

/// O(as for [`drawings`]) a glyph of the corpus.
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut files: Vec<PathBuf> = Vec::new();
    corpus::font_files(&root.join("tests/fonts"), &mut files);
    let mut absent = Vec::new();
    for set in SETS {
        // A set is a directory, or the files of one that begin alike.
        let path = data.join(set);
        let mut own = Vec::new();
        corpus::font_files(
            if path.is_dir() {
                &path
            } else {
                path.parent().unwrap()
            },
            &mut own,
        );
        own.retain(|file| file.to_string_lossy().starts_with(&*path.to_string_lossy()));
        if own.is_empty() {
            println!("golden: not run: {} is absent", path.display());
            absent.push(set);
        }
        files.extend(own);
    }
    let entries: Vec<Entry> = corpus::share(&files, |path| {
        let name = path.strip_prefix(&data).or(path.strip_prefix(root));
        entries(path, &name.unwrap().display().to_string())
    })
    .into_iter()
    .flatten()
    .collect();
    let blocks = blocks(&entries);
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match arguments[..] {
        ["keep", dir] => {
            compare::keep(&blocks, Path::new(dir));
            return ExitCode::SUCCESS;
        }
        ["against", dir] => {
            compare::against(&blocks, Path::new(dir));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }
    let mut drawn = Golden::new();
    let mut failed = Vec::new();
    let mut bare = 0;
    let results = corpus::share(&blocks, |block| {
        let hashes = block.hashes(&block.entry.instance);
        let same = block
            .entry
            .bare
            .as_ref()
            .map(|bare| block.hashes(bare) == hashes);
        (hashes, same)
    });
    for (block, (hashes, same)) in blocks.iter().zip(results) {
        let entry = drawn.entry(block.entry.name.clone()).or_default();
        entry.0 = block.entry.glyphs();
        entry.1.extend(hashes);
        match same {
            Some(true) => bare += block.glyphs().len(),
            Some(false) => failed.push(format!(
                "{} draws other glyphs from {} on without its instructions",
                block.entry.name, block.first
            )),
            None => {}
        }
    }
    let glyphs: usize = drawn.values().map(|(glyphs, _)| usize::from(*glyphs)).sum();
    let path = root.join("tests/data/golden.txt");
    if arguments == ["record"] {
        if !absent.is_empty() {
            println!("golden: not recorded: a set is absent");
            return ExitCode::FAILURE;
        }
        fs::write(&path, write(&drawn)).unwrap();
        println!("golden: {} glyphs recorded", number(glyphs));
    } else {
        let recorded = read(&fs::read_to_string(&path).unwrap());
        let changed = differences(&recorded, &drawn, &absent);
        if !changed.is_empty() {
            println!("golden: tools/golden-compare.sh shows what changed in each glyph");
        }
        failed.extend(changed);
    }
    for failure in failed.iter().take(40) {
        println!("FAILED: {failure}");
    }
    println!(
        "golden: {} glyphs of {} faces and locations drawn, {} of them again without \
         instructions, {} failures",
        number(glyphs),
        number(drawn.len()),
        number(bare),
        number(failed.len())
    );
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
