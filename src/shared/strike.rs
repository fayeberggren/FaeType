//! Strike files (`docs/design.md`, Shared cache, Strike file and Layout):
//! one strike's coverage glyphs, which processes share by mapping them.
//!
//! A file is little-endian: the header, the entry table sorted by glyph ID
//! and subpixel phase, then the coverage arena, each entry's R8 coverage
//! in rows from the top, as the atlas's coverage pages hold it.
//!
//! | Offset | Field |
//! |---|---|
//! | 0 | Magic `FTst` |
//! | 4 | Format, u32 ([`FORMAT`]) |
//! | 8 | Face file device, inode, and size, u64 each |
//! | 32 | Face file modification time in nanoseconds since the Unix epoch, i64 |
//! | 40 | Instance coordinate hash, u64 |
//! | 48 | Face index, u32 |
//! | 52 | Size in 1/4 px per em, u32 |
//! | 56 | Grid-fitting mode, u8: 0 none, 1 light; then three zero bytes |
//! | 60 | Entry count, u32 |
//! | 64 | The entries, [`ENTRY`] bytes each: glyph ID u16, phase u8 (the atlas key's), a zero byte, width and height u16, origin x and y i32 (where the coverage starts from the pen's whole pixel), and the coverage's offset in the arena, u32 |
//!
//! Any process of the user can write a strike, so a file is untrusted
//! input: [`validate`] checks the header against the reader's key and
//! every entry (phase below 16, a zero reserved byte, sides from 1 to
//! [`MAX_ENTRY`], an origin within ±2²³ px, the range of a 24.8 raster
//! coordinate, coverage within the arena, keys strictly increasing, and
//! coverage that, written one entry after another, fits [`MAX_STRIKE`]),
//! and returns the table, read once into the reader's memory, so no later
//! bound depends on bytes another process could change.

use std::hash::{Hash, Hasher};

use super::FaceFile;
use crate::atlas::MAX_ENTRY;
use crate::fit::Mode;

/// The strike format, in the directory name and the header; a change to
/// what a file holds increments it.
pub const FORMAT: u32 = 2;

const MAGIC: &[u8; 4] = b"FTst";

/// The header's size and an entry's.
pub const HEADER: usize = 64;
pub const ENTRY: usize = 20;

/// The largest strike file: 2 MiB.
pub const MAX_STRIKE: usize = 2 << 20;

/// The largest origin magnitude, 2²³ px: what a 24.8 coordinate holds.
const MAX_ORIGIN: i32 = 1 << 23;

/// What a strike file holds: a face file's glyphs at an instance, a size
/// in 1/4 px per em, and a grid-fitting mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrikeKey {
    pub file: FaceFile,
    /// The fixed-seed hash of the instance's normalised coordinates
    /// ([`coordinates`]).
    pub coords: u64,
    pub size: u32,
    pub fit: Mode,
}

/// The FNV-1a offset basis and prime, the fixed seed of every hash here.
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01b3;

/// `bytes` folded into the FNV-1a hash `hash`. O(n) for n bytes.
fn fnv(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// The fixed-seed hash of normalised 2.14 coordinates, the same in every
/// process. O(a) for a axes.
pub fn coordinates(coords: &[i32]) -> u64 {
    coords
        .iter()
        .fold(FNV_BASIS, |hash, coord| fnv(hash, &coord.to_le_bytes()))
}

fn mode_byte(mode: Mode) -> u8 {
    match mode {
        Mode::None => 0,
        Mode::Light => 1,
    }
}

impl Hash for StrikeKey {
    /// Every field folded into one word, which the map's hasher takes in
    /// one write rather than one per field, so a shared-cache hit's
    /// strike lookup stays within its budget. Equal keys fold equally.
    fn hash<H: Hasher>(&self, state: &mut H) {
        let file = &self.file;
        let words = [
            file.device,
            file.inode,
            file.size,
            file.mtime as u64,
            self.coords,
            u64::from(file.index) << 32 | u64::from(self.size),
            u64::from(mode_byte(self.fit)),
        ];
        let folded = words.iter().fold(0u64, |hash, &word| {
            (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95)
        });
        state.write_u64(folded);
    }
}

impl StrikeKey {
    /// The key as the header holds it, from offset 8 to the entry count.
    fn bytes(&self) -> [u8; 52] {
        let mut out = [0; 52];
        out[0..8].copy_from_slice(&self.file.device.to_le_bytes());
        out[8..16].copy_from_slice(&self.file.inode.to_le_bytes());
        out[16..24].copy_from_slice(&self.file.size.to_le_bytes());
        out[24..32].copy_from_slice(&self.file.mtime.to_le_bytes());
        out[32..40].copy_from_slice(&self.coords.to_le_bytes());
        out[40..44].copy_from_slice(&self.file.index.to_le_bytes());
        out[44..48].copy_from_slice(&self.size.to_le_bytes());
        out[48] = mode_byte(self.fit);
        out
    }

    /// The strike's file name: the 64-bit fixed-seed hash of its key, in
    /// hexadecimal.
    pub fn name(&self) -> String {
        format!("{:016x}", fnv(FNV_BASIS, &self.bytes()))
    }
}

/// An entry of the table: a glyph at a phase, its coverage's sides, where
/// that starts from the pen's whole pixel, and where it lies in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub glyph: u16,
    pub phase: u8,
    pub width: u32,
    pub height: u32,
    pub origin: [i32; 2],
    /// The coverage's first byte from the file's start.
    pub start: usize,
}

impl Entry {
    /// The table's order: by glyph ID, then phase.
    pub fn order(glyph: u16, phase: u8) -> u32 {
        u32::from(glyph) << 8 | u32::from(phase)
    }

    pub fn len(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// Whether a glyph's sides and origin are ones an entry holds: sides the
/// atlas holds and an origin within ±2²³ px. O(1).
pub fn storable(width: u32, height: u32, origin: [i32; 2]) -> bool {
    (1..=MAX_ENTRY).contains(&width)
        && (1..=MAX_ENTRY).contains(&height)
        && origin
            .iter()
            .all(|value| value.unsigned_abs() <= MAX_ORIGIN as u32)
}

/// Entry `index` of a file of `count` entries, checked against the file's
/// length. O(1).
fn entry(bytes: &[u8], count: usize, index: usize) -> Option<Entry> {
    let at = HEADER + index * ENTRY;
    let record = bytes.get(at..at + ENTRY)?;
    let width = u32::from(u16_at(record, 4)?);
    let height = u32::from(u16_at(record, 6)?);
    let origin = [u32_at(record, 8)? as i32, u32_at(record, 12)? as i32];
    if record[2] >= 16 || record[3] != 0 || !storable(width, height, origin) {
        return None;
    }
    let start = (HEADER + count * ENTRY).checked_add(u32_at(record, 16)? as usize)?;
    let entry = Entry {
        glyph: u16_at(record, 0)?,
        phase: record[2],
        width,
        height,
        origin,
        start,
    };
    (start.checked_add(entry.len())? <= bytes.len()).then_some(entry)
}

/// A valid file's entry table, read into the reader's memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub entries: Vec<Entry>,
    /// The bytes the entries take written one after another, at most
    /// [`MAX_STRIKE`].
    pub compact: usize,
}

impl Table {
    /// The entry of `glyph` at `phase`, by binary search. O(log g) for g
    /// entries.
    pub fn find(&self, glyph: u16, phase: u8) -> Option<&Entry> {
        let order = Entry::order(glyph, phase);
        let index = self
            .entries
            .binary_search_by_key(&order, |entry| Entry::order(entry.glyph, entry.phase))
            .ok()?;
        self.entries.get(index)
    }
}

/// The entry table of `bytes` when they are a valid strike file of `key`
/// of at most [`MAX_STRIKE`] bytes: the magic, the format, the key, and
/// every entry checked as the module says. O(g) for g entries, at most
/// one per [`ENTRY`] bytes of the file.
pub fn validate(bytes: &[u8], key: &StrikeKey) -> Option<Table> {
    if bytes.len() < HEADER
        || bytes.len() > MAX_STRIKE
        || &bytes[0..4] != MAGIC
        || u32_at(bytes, 4)? != FORMAT
        || bytes[8..60] != key.bytes()
    {
        return None;
    }
    let count = u32_at(bytes, 60)? as usize;
    if count > (bytes.len() - HEADER) / ENTRY {
        return None;
    }
    let mut compact = HEADER + count * ENTRY;
    let mut entries: Vec<Entry> = Vec::with_capacity(count);
    for index in 0..count {
        let entry = entry(bytes, count, index)?;
        let order = Entry::order(entry.glyph, entry.phase);
        if entries
            .last()
            .is_some_and(|last| Entry::order(last.glyph, last.phase) >= order)
        {
            return None;
        }
        // Entries sharing coverage could otherwise claim more than a
        // strike holds, which would refuse every glyph inserted.
        compact += entry.len();
        if compact > MAX_STRIKE {
            return None;
        }
        entries.push(entry);
    }
    Some(Table { entries, compact })
}

/// A glyph to write: its entry, whose `start` is ignored, and its
/// coverage, `width × height` bytes.
pub struct Written<'a> {
    pub entry: Entry,
    pub coverage: &'a [u8],
}

/// The strike file of `key` holding `glyphs`, which are in the table's
/// order with distinct keys, sides and origins the atlas holds, and
/// coverage of their sides' size. O(g + c) for g glyphs and c coverage
/// bytes.
pub fn encode(key: &StrikeKey, glyphs: &[Written]) -> Vec<u8> {
    let table = HEADER + glyphs.len() * ENTRY;
    let arena: usize = glyphs.iter().map(|glyph| glyph.coverage.len()).sum();
    let mut out = Vec::with_capacity(table + arena);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT.to_le_bytes());
    out.extend_from_slice(&key.bytes());
    out.extend_from_slice(&(glyphs.len() as u32).to_le_bytes());
    let mut offset = 0u32;
    for glyph in glyphs {
        let entry = &glyph.entry;
        debug_assert_eq!(glyph.coverage.len(), entry.len());
        out.extend_from_slice(&entry.glyph.to_le_bytes());
        out.extend_from_slice(&[entry.phase, 0]);
        out.extend_from_slice(&(entry.width as u16).to_le_bytes());
        out.extend_from_slice(&(entry.height as u16).to_le_bytes());
        out.extend_from_slice(&entry.origin[0].to_le_bytes());
        out.extend_from_slice(&entry.origin[1].to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += glyph.coverage.len() as u32;
    }
    for glyph in glyphs {
        out.extend_from_slice(glyph.coverage);
    }
    out
}
