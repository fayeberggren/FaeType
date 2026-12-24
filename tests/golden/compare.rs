//! What a change of the golden coverage changed: every drawing of an earlier
//! revision, kept in a directory, against this one's.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use faetype::face::Scratch;

use crate::common::number;
use crate::{Block, Drawing, KINDS, SIZES, corpus, drawings};

/// The differences counted together, each up to this many steps of 255.
const STEPS: [u8; 8] = [2, 5, 10, 20, 40, 80, 160, 255];

/// The changed glyphs listed of a face and location, the most changed first.
const LISTED: usize = 8;

/// The file in `dir` that keeps the drawings of `block`.
fn file(dir: &Path, block: &Block) -> PathBuf {
    let name = block.entry.name.replace('/', "%");
    dir.join(format!("{name} {}", block.first))
}

/// Writes the drawings of each of `blocks` into `dir`: each one's glyph,
/// index, place, width, channels, and bytes, then those. O(as for
/// [`drawings`]) a glyph.
pub fn keep(blocks: &[Block], dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    corpus::share(blocks, |block| {
        let (mut scratch, mut out) = (Scratch::default(), Vec::new());
        for glyph in block.glyphs() {
            let own = &block.entry.instance;
            let reference = block.entry.references[usize::from(glyph)];
            drawings(own, glyph, reference, &mut scratch, |index, drawing| {
                let ([x, y], width) = (drawing.at, drawing.width as i32);
                let (channels, bytes) = (drawing.channels as i32, drawing.pixels.len() as i32);
                for value in [i32::from(glyph), index as i32, x, y, width, channels, bytes] {
                    out.extend(value.to_le_bytes());
                }
                out.extend(drawing.pixels);
            });
        }
        fs::write(file(dir, block), out).unwrap();
    });
}

/// The drawings that [`keep`] wrote as `data`, by glyph and index. O(b) for
/// b bytes.
fn kept(mut data: &[u8]) -> BTreeMap<(u16, usize), Drawing> {
    let mut drawings = BTreeMap::new();
    while !data.is_empty() {
        let (head, rest) = data.split_at(28);
        let value = |at: usize| i32::from_le_bytes(head[4 * at..4 * at + 4].try_into().unwrap());
        let (pixels, rest) = rest.split_at(value(6) as usize);
        let drawing = Drawing {
            at: [value(2), value(3)],
            width: value(4) as usize,
            channels: value(5) as usize,
            pixels: pixels.to_vec(),
        };
        drawings.insert((value(0) as u16, value(1) as usize), drawing);
        data = rest;
    }
    drawings
}

/// What changed in some drawings.
#[derive(Clone, Default)]
struct Change {
    pixels: usize,
    /// The changed pixels by [`STEPS`].
    steps: [usize; STEPS.len()],
    /// The greatest difference of a channel, and where it is.
    greatest: u8,
    place: String,
}

impl Change {
    /// Counts the pixel at `place` of the drawing `index`, `was` and now
    /// `is`, where they differ. O(1).
    fn pixel(&mut self, index: usize, place: [i32; 2], was: &[u8], is: &[u8]) {
        let channels = was.iter().zip(is);
        let difference = channels.map(|(was, is)| was.abs_diff(*is)).max().unwrap();
        if difference == 0 {
            return;
        }
        self.pixels += 1;
        self.steps[STEPS.partition_point(|&most| most < difference)] += 1;
        if difference > self.greatest {
            self.greatest = difference;
            let (size, kind) = (number(SIZES[index / 3].0), KINDS[index % 3]);
            self.place = format!("at {size} px, {kind}, pixel {place:?} from {was:?} to {is:?}");
        }
    }

    /// O(1).
    fn merge(&mut self, other: &Change) {
        self.pixels += other.pixels;
        for (all, own) in self.steps.iter_mut().zip(other.steps) {
            *all += own;
        }
        if other.greatest > self.greatest {
            (self.greatest, self.place) = (other.greatest, other.place.clone());
        }
    }
}

/// Counts in `change` the pixels in which the drawing `index` differs
/// between `was` and `is`, an absent one empty. O(p log p) for p pixels.
fn differ(change: &mut Change, index: usize, was: Option<&Drawing>, is: Option<&Drawing>) {
    let mut pixels: BTreeMap<[i32; 2], [&[u8]; 2]> = BTreeMap::new();
    let empty: &[u8] = &[0; 4];
    for (side, drawing) in [was, is].into_iter().enumerate() {
        for (place, pixel) in drawing.into_iter().flat_map(Drawing::inked) {
            pixels.entry(place).or_insert([&empty[..pixel.len()]; 2])[side] = pixel;
        }
    }
    for (place, [was, is]) in pixels {
        change.pixel(index, place, was, is);
    }
}

/// The glyphs of `block` that differ from those kept in `dir`; `None` when
/// they are not kept. O(as for [`drawings`] and [`differ`]) a glyph.
fn changes(block: &Block, dir: &Path) -> Option<Vec<(u16, Change)>> {
    let kept = kept(&fs::read(file(dir, block)).ok()?);
    let (mut scratch, mut changes) = (Scratch::default(), Vec::new());
    for glyph in block.glyphs() {
        let mut change = Change::default();
        let mut drawn = [false; 3 * SIZES.len()];
        let own = &block.entry.instance;
        let reference = block.entry.references[usize::from(glyph)];
        drawings(own, glyph, reference, &mut scratch, |index, drawing| {
            drawn[index] = true;
            let was = kept.get(&(glyph, index));
            if was.is_none_or(|was| was.pixels != drawing.pixels || was.at != drawing.at) {
                differ(&mut change, index, was, Some(&drawing));
            }
        });
        for (&(_, index), was) in kept.range((glyph, 0)..=(glyph, usize::MAX)) {
            if !drawn[index] {
                differ(&mut change, index, Some(was), None);
            }
        }
        if change.pixels > 0 {
            changes.push((glyph, change));
        }
    }
    Some(changes)
}

/// Prints how the drawings of `blocks` differ from those kept in `dir`: for
/// each face and location that changed, the most changed one last, its most
/// changed glyphs, then the changed pixels by [`STEPS`]. O(as for
/// [`changes`], + c log c) for c changed glyphs.
pub fn against(blocks: &[Block], dir: &Path) {
    let mut faces: BTreeMap<&str, Vec<(u16, Change)>> = BTreeMap::new();
    for (block, changes) in blocks
        .iter()
        .zip(corpus::share(blocks, |block| changes(block, dir)))
    {
        match changes {
            Some(changes) => faces.entry(&block.entry.name).or_default().extend(changes),
            None => println!(
                "golden: {} is not kept from {} on",
                block.entry.name, block.first
            ),
        }
    }
    faces.retain(|_, changes| !changes.is_empty());
    let mut faces: Vec<_> = faces.into_iter().collect();
    for (_, changes) in &mut faces {
        changes.sort_by_key(|(_, change)| std::cmp::Reverse((change.greatest, change.pixels)));
    }
    faces.sort_by_key(|(_, changes)| changes[0].1.greatest);
    let (mut all, mut glyphs) = (Change::default(), 0);
    for (name, changes) in faces {
        println!("{name}: {} glyphs changed", number(changes.len()));
        for (glyph, change) in changes.iter().take(LISTED) {
            let (pixels, greatest) = (number(change.pixels), change.greatest);
            println!(
                "    glyph {glyph}: {pixels} pixels, by up to {greatest}, {}",
                change.place
            );
        }
        if changes.len() > LISTED {
            println!("    and {} more", number(changes.len() - LISTED));
        }
        glyphs += changes.len();
        for (_, change) in &changes {
            all.merge(change);
        }
    }
    println!(
        "golden: {} glyphs changed, in {} pixels",
        number(glyphs),
        number(all.pixels)
    );
    let mut least = 1;
    for (most, pixels) in STEPS.into_iter().zip(all.steps) {
        if pixels > 0 {
            println!("    by {least} to {most} of 255: {} pixels", number(pixels));
        }
        least = u16::from(most) + 1;
    }
}
