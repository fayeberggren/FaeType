//! DEFLATE (RFC 1951) and its zlib (RFC 1950) and gzip (RFC 1952)
//! wrappers.
//!
//! The decoder is given the whole stream, and writes to the caller's buffer
//! behind the output it made before, which matches copy from: it holds no
//! output itself, and can stop wherever the buffer is full. [`quick`] decodes
//! what needs no care, and [`Inflate::codes`] the rest, a symbol at a time.

use std::sync::OnceLock;

use super::checksum::{adler32, crc32};
use super::huffman::{Fill, Lists, SPECIAL, find};
use super::input::Input;
use super::{BLOCK_WORK, Error};

#[cfg(test)]
mod tests;

/// The furthest a DEFLATE match reaches back.
pub const WINDOW: usize = 32 * 1024;

/// RFC 1951 section 3.2.5: the base length and extra bits of each length
/// code from 257.
pub(super) const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
pub(super) const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// The base distance and extra bits of each distance code.
pub(super) const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
pub(super) const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// RFC 1951 section 3.2.7: the order code length code lengths come in.
pub(super) const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// gzip's header flags.
const FHCRC: u32 = 2;
const FEXTRA: u32 = 4;
const FNAME: u32 = 8;
const FCOMMENT: u32 = 16;

/// The bits that index the roots of the tables ([`Lists::build`]).
const LITERAL_ROOT: usize = 11;
const DISTANCE_ROOT: usize = 8;

/// The room of the tables: longer codes take up to 16 entries for each 5 of
/// the 288 literal/length symbols, and 128 for each 8 of the 32 distances.
const LITERAL_ENTRIES: usize = (1 << LITERAL_ROOT) + 1024;
const DISTANCE_ENTRIES: usize = (1 << DISTANCE_ROOT) + 512;

/// The entry of each literal/length and distance symbol: a literal's byte,
/// or a base from bit 16 and its count of extra bits from bit 8, to which a
/// table adds the code's length ([`value`]).
const LITERALS: [u32; 288] = {
    let mut entries = [SPECIAL; 288];
    let mut byte = 0;
    while byte < 256 {
        entries[byte] = LITERAL | (byte as u32) << 16;
        byte += 1;
    }
    entries[256] = END_OF_BLOCK;
    let mut i = 0;
    while i < LENGTH_BASE.len() {
        entries[257 + i] = (LENGTH_BASE[i] as u32) << 16 | (LENGTH_EXTRA[i] as u32) << 8;
        i += 1;
    }
    entries
};
const DISTANCES: [u32; 32] = {
    let mut entries = [SPECIAL; 32];
    let mut i = 0;
    while i < DISTANCE_BASE.len() {
        entries[i] = (DISTANCE_BASE[i] as u32) << 16 | (DISTANCE_EXTRA[i] as u32) << 8;
        i += 1;
    }
    entries
};
const LITERAL: u32 = 1 << 29;
const END_OF_BLOCK: u32 = SPECIAL | 1 << 28;

/// What a base and its extra bits come to: `entry`, sign-extended, has the
/// base from bit 16, the length of the code that `bits` start with in its
/// lowest byte, and that with the extra bits after it in the next. An entry
/// of [`SPECIAL`] gives a number past any length or distance. O(1).
#[inline(always)]
fn value(bits: u64, entry: i64) -> usize {
    let extra = (bits & ((1 << (entry >> 8 & 63)) - 1)) >> (entry & 63);
    ((entry >> 16) as usize).wrapping_add(extra as usize)
}

/// The tables of a block's two codes.
#[derive(Clone)]
struct Tables {
    literals: [u32; LITERAL_ENTRIES],
    distances: [u32; DISTANCE_ENTRIES],
}

impl Tables {
    const EMPTY: Tables = Tables {
        literals: [0; LITERAL_ENTRIES],
        distances: [0; DISTANCE_ENTRIES],
    };

    /// Fills them for a block's codes. zlib's rule for incomplete codes
    /// applies: only a code of one 1-bit length may be incomplete, and a
    /// distance code may be empty. O(s + e) for s symbols and e entries,
    /// fewer than 2^12.
    fn fill(&mut self, literals: &Lists<304>, distances: &Lists<48>) -> Result<(), Error> {
        let literals = literals.build(&mut self.literals, LITERAL_ROOT, |s| LITERALS[s]);
        let distances = distances.build(&mut self.distances, DISTANCE_ROOT, |s| DISTANCES[s]);
        for fill in [literals, distances] {
            match fill {
                Ok(Fill::Complete | Fill::Incomplete { max: 0 | 1 }) => {}
                _ => return Err(Error::Corrupt("invalid literal/length or distance code")),
            }
        }
        Ok(())
    }
}

/// The tables of the fixed codes, made when a block first has them. O(1).
fn fixed_tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut tables = Tables::EMPTY;
        let (literal_lengths, distance_lengths) = fixed_lengths();
        let (mut literals, mut distances) = (Lists::new(), Lists::new());
        for (symbol, length) in literal_lengths.into_iter().enumerate() {
            literals.push(symbol, length.into());
        }
        for (symbol, length) in distance_lengths.into_iter().enumerate() {
            distances.push(symbol, length.into());
        }
        tables
            .fill(&literals, &distances)
            .expect("they are complete");
        tables
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Raw,
    Zlib,
    Gzip,
}

/// What the stream goes on with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Header,
    Block,
    /// The bytes left of a stored block.
    Stored(usize),
    Codes,
    /// What is left of a match.
    Copy {
        length: usize,
        distance: usize,
    },
    Trailer,
    Done,
    Failed(Error),
}

/// A decoder of a DEFLATE, zlib, or gzip stream, which it is given whole, in
/// pieces that follow each other. A gzip decoder reads one member.
#[derive(Clone)]
pub struct Inflate<'a> {
    format: Format,
    state: State,
    input: Input<'a>,
    work: u64,
    /// The running Adler-32 or CRC-32 of the output, and its length modulo
    /// 2³².
    check: u32,
    total: u32,
    /// The current block is the stream's last.
    last: bool,
    /// The current block has the fixed codes, not those of `tables`.
    fixed: bool,
    tables: Tables,
}

impl<'a> Inflate<'a> {
    /// A decoder of raw DEFLATE data, which may take `work` as
    /// [`Limits::work`](super::Limits::work) counts it.
    pub fn raw(pieces: &'a [&'a [u8]], work: u64) -> Self {
        Self::new(Format::Raw, pieces, work)
    }

    /// A decoder of a zlib stream, as WOFF tables and PNG image data are.
    pub fn zlib(pieces: &'a [&'a [u8]], work: u64) -> Self {
        Self::new(Format::Zlib, pieces, work)
    }

    /// A decoder of one gzip member, as compressed SVG documents are.
    pub fn gzip(pieces: &'a [&'a [u8]], work: u64) -> Self {
        Self::new(Format::Gzip, pieces, work)
    }

    #[inline]
    fn new(format: Format, pieces: &'a [&'a [u8]], work: u64) -> Self {
        Inflate {
            format,
            state: State::Header,
            input: Input::new(pieces),
            work,
            check: if format == Format::Zlib { 1 } else { 0 },
            total: 0,
            last: false,
            fixed: false,
            tables: Tables::EMPTY,
        }
    }

    /// What is left of the work it may take.
    pub fn work_left(&self) -> u64 {
        self.work
    }

    /// Allows `work` from here on, for a caller whose limit several streams
    /// share. O(1).
    pub fn allow_work(&mut self, work: u64) {
        self.work = work;
    }

    /// Whether the stream has ended, its checksum the one it states.
    pub fn done(&self) -> bool {
        self.state == State::Done
    }

    /// Decodes into `out` from `at` on, until it is full or the stream ends,
    /// and returns where the output now ends. `out[..at]` ends with the output
    /// of the calls before, the last [`WINDOW`] bytes of it at least. A call
    /// that fills `out` reads on up to what would give more, so one that has
    /// room for the whole output and no more ends the stream too. Bytes after
    /// the output's end may be written. After an error every call returns it.
    /// O(input + output).
    pub fn decompress(&mut self, out: &mut [u8], at: usize) -> Result<usize, Error> {
        assert!(at <= out.len(), "the output so far lies in the buffer");
        let end = self.run(out, at);
        if let Err(error) = end {
            self.state = State::Failed(error);
        }
        end
    }

    /// [`Inflate::decompress`], but for keeping an error.
    fn run(&mut self, out: &mut [u8], from: usize) -> Result<usize, Error> {
        let mut at = from;
        loop {
            match self.state {
                State::Header => {
                    self.header()?;
                    self.state = State::Block;
                }
                State::Block if self.last => self.state = State::Trailer,
                State::Block => self.block()?,
                State::Stored(left) => {
                    let now = left.min(out.len() - at);
                    self.input.copy(&mut out[at..at + now]);
                    at += now;
                    if now < left {
                        self.state = State::Stored(left - now);
                        break;
                    }
                    self.state = State::Block;
                }
                State::Codes => {
                    at = self.codes(out, at)?;
                    if self.state == State::Codes {
                        break;
                    }
                }
                State::Copy { length, distance } => {
                    let now = length.min(out.len() - at);
                    copy(out, at, distance, now);
                    at += now;
                    if now < length {
                        let length = length - now;
                        self.state = State::Copy { length, distance };
                        break;
                    }
                    self.state = State::Codes;
                }
                State::Failed(error) => return Err(error),
                State::Trailer | State::Done => break,
            }
            if self.input.overrun() {
                return Err(ENDS_EARLY);
            }
        }
        let made = &out[from..at];
        self.total = self.total.wrapping_add(made.len() as u32);
        self.check = match self.format {
            Format::Raw => 0,
            Format::Zlib => adler32(self.check, made),
            Format::Gzip => crc32(self.check, made),
        };
        if self.state == State::Trailer {
            self.trailer()?;
            self.state = State::Done;
        }
        Ok(at)
    }

    /// Reads what comes before the first block. O(h) for a header of h bytes.
    fn header(&mut self) -> Result<(), Error> {
        match self.format {
            Format::Raw => Ok(()),
            Format::Zlib => {
                let header = self.input.take(16);
                let (method, flags) = (header & 0xff, header >> 8);
                if method & 0x0f != 8 || method >> 4 > 7 || (method << 8 | flags) % 31 != 0 {
                    return Err(Error::Corrupt("invalid zlib header"));
                }
                if flags & 0x20 != 0 {
                    return Err(Error::Corrupt("zlib preset dictionary"));
                }
                Ok(())
            }
            Format::Gzip => self.gzip_header(),
        }
    }

    /// As [`Inflate::header`].
    fn gzip_header(&mut self) -> Result<(), Error> {
        let mut start = self.input;
        let mut read = 10;
        let fixed = self.input.take(32);
        let flags = fixed >> 24;
        if fixed & 0xff_ffff != 0x08_8b1f || flags & 0xe0 != 0 {
            return Err(Error::Corrupt("invalid gzip header"));
        }
        self.input.skip(48);
        if flags & FEXTRA != 0 {
            let length = self.input.take(16) as usize;
            self.input.skip(8 * length);
            read += 2 + length;
        }
        for text in [FNAME, FCOMMENT] {
            let mut more = flags & text != 0;
            while more {
                more = self.input.take(8) != 0;
                read += 1;
            }
        }
        if flags & FHCRC != 0 {
            let crc = (0..read).fold(0, |crc, _| crc32(crc, &[start.take(8) as u8]));
            if self.input.take(16) != crc & 0xffff {
                return Err(Error::Corrupt("gzip header CRC mismatch"));
            }
        }
        Ok(())
    }

    /// Checks the output against what comes after the last block. O(1).
    fn trailer(&mut self) -> Result<(), Error> {
        self.input.align();
        let check = match self.format {
            Format::Raw => return Ok(()),
            Format::Zlib => self.input.take(32).swap_bytes(),
            Format::Gzip => self.input.take(32),
        };
        let sized = self.format == Format::Zlib || self.input.take(32) == self.total;
        if self.input.overrun() {
            return Err(ENDS_EARLY);
        }
        if check != self.check {
            return Err(Error::Corrupt("checksum mismatch"));
        }
        if !sized {
            return Err(Error::Corrupt("gzip size mismatch"));
        }
        Ok(())
    }

    /// Reads a block's header, taking the work of its codes. O(as for
    /// [`Inflate::read_codes`]).
    fn block(&mut self) -> Result<(), Error> {
        let header = self.input.take(3);
        self.last = header & 1 != 0;
        let kind = header >> 1;
        if kind == 0 {
            self.input.align();
            let lengths = self.input.take(32);
            let (length, complement) = (lengths & 0xffff, lengths >> 16);
            if self.input.overrun() {
                return Err(ENDS_EARLY);
            }
            if length != !complement & 0xffff {
                return Err(Error::Corrupt("stored block length mismatch"));
            }
            self.state = State::Stored(length as usize);
            return Ok(());
        }
        if kind == 3 {
            return Err(Error::Corrupt("invalid block type"));
        }
        let left = self.work.checked_sub(BLOCK_WORK);
        self.work = left.ok_or(Error::LimitExceeded)?;
        self.fixed = kind == 1;
        if !self.fixed {
            self.read_codes()?;
        }
        self.state = State::Codes;
        Ok(())
    }

    /// Reads the code lengths of a dynamic block into its tables (RFC 1951,
    /// 3.2.7). O(s + e) for s symbols and e table entries.
    fn read_codes(&mut self) -> Result<(), Error> {
        /// The bits of the longest code of a code length.
        const ROOT: usize = 7;
        let mut input = self.input;
        let counts = input.take(14) as usize;
        let literal_count = (counts & 0x1f) + 257;
        let total = literal_count + (counts >> 5 & 0x1f) + 1;
        if literal_count > 286 || total - literal_count > 30 {
            return Err(Error::Corrupt("too many length or distance codes"));
        }
        let given = (counts >> 10) + 4;
        let mut lengths = [0; 19];
        let mut bits = input.peek();
        for &symbol in &CODE_LENGTH_ORDER[..given] {
            lengths[symbol] = bits as usize & 7;
            bits >>= 3;
        }
        input.skip(3 * given);
        let mut code = Lists::<35>::new();
        for (symbol, length) in lengths.into_iter().enumerate() {
            if length > 0 {
                code.push(symbol, length);
            }
        }
        let mut table = [0; 1 << ROOT];
        if !matches!(
            code.build(&mut table, ROOT, |s| (s as u32) << 16),
            Ok(Fill::Complete)
        ) {
            return Err(Error::Corrupt("invalid code length code"));
        }

        let (mut literals, mut distances) = (Lists::new(), Lists::new());
        let mut add = |at: usize, length| {
            if at < literal_count {
                literals.push(at, length);
            } else {
                distances.push(at - literal_count, length);
            }
        };
        let (mut at, mut last) = (0, 0);
        while at < total {
            let mut bits = input.peek();
            let mut used = 0;
            // A symbol takes at most 7 + 7 bits.
            while used <= 57 - 14 && at < total {
                let entry = table[bits as usize & ((1 << ROOT) - 1)];
                bits >>= entry & 63;
                used += entry as usize & 63;
                let symbol = (entry >> 16) as usize;
                if symbol < 16 {
                    if symbol > 0 {
                        add(at, symbol);
                    }
                    last = symbol;
                    at += 1;
                    continue;
                }
                let (extra, base) = [(2, 3), (3, 3), (7, 11)][(symbol - 16).min(2)];
                if symbol > 16 {
                    last = 0;
                } else if at == 0 {
                    return Err(Error::Corrupt("repeat with no previous length"));
                }
                let end = at + base + (bits as usize & ((1 << extra) - 1));
                bits >>= extra;
                used += extra;
                if end > total {
                    return Err(Error::Corrupt("code lengths repeat past the end"));
                }
                if last > 0 {
                    (at..end).for_each(|at| add(at, last));
                }
                at = end;
            }
            input.skip(used);
        }
        self.input = input;
        if !literals.has(256) {
            return Err(Error::Corrupt("no end-of-block code"));
        }
        self.tables.fill(&literals, &distances)
    }

    /// Decodes a block's literals and matches into `out` from `at` on until
    /// the block ends or `out` is full, and returns where the output ends.
    /// O(symbols + bytes made).
    fn codes(&mut self, out: &mut [u8], mut at: usize) -> Result<usize, Error> {
        let tables = if self.fixed {
            fixed_tables()
        } else {
            &self.tables
        };
        let mut input = self.input;
        let state = loop {
            if out.len() - at >= BLOCK && input.piece().is_some() {
                at = quick(tables, &mut input, out, at);
            }
            // A literal/length, a distance, and their extra bits take at most
            // 15 + 5 + 15 + 13 bits.
            let bits = input.peek();
            if input.overrun() {
                return Err(ENDS_EARLY);
            }
            let entry = find(&tables.literals, LITERAL_ROOT, bits);
            if entry & LITERAL != 0 {
                if at == out.len() {
                    break State::Codes;
                }
                out[at] = (entry >> 16) as u8;
                at += 1;
                input.skip(entry as usize & 63);
                continue;
            }
            let used = entry as usize >> 8 & 63;
            input.skip(used);
            if entry & SPECIAL != 0 {
                if entry & END_OF_BLOCK != END_OF_BLOCK {
                    return Err(Error::Corrupt("invalid literal/length code"));
                }
                break State::Block;
            }
            let length = value(bits, entry.into());
            let bits = bits >> used;
            let entry = find(&tables.distances, DISTANCE_ROOT, bits);
            if entry & SPECIAL != 0 {
                return Err(Error::Corrupt("invalid distance code"));
            }
            input.skip(entry as usize >> 8 & 63);
            let distance = value(bits, entry.into());
            if distance > at {
                return Err(Error::Corrupt("distance too far back"));
            }
            if length > out.len() - at {
                break State::Copy { length, distance };
            }
            copy(out, at, distance, length);
            at += length;
        };
        self.input = input;
        self.state = state;
        Ok(at)
    }
}

const ENDS_EARLY: Error = Error::Corrupt("the stream ends early");

/// How many bytes [`quick`] copies at once.
const BLOCK: usize = 32;

/// Decodes literals and matches into `out` from `at` on, and returns where the
/// output ends: before a symbol without a value, or whose code is longer than
/// the root's bits, or a match that passes the output's start or its end, and
/// always while 8 bytes of a piece of input and [`BLOCK`] bytes of `out` are
/// left. O(symbols + bytes made).
#[inline(never)]
fn quick(tables: &Tables, input: &mut Input, out: &mut [u8], mut at: usize) -> usize {
    let (Some((piece, from)), Some(mut left)) =
        (input.piece(), (out.len() - at).checked_sub(BLOCK))
    else {
        return at;
    };
    let mut place = from;
    let last = 8 * (piece.len() - 8) + 7;
    let start = out.as_mut_ptr();
    // A turn begins with `at + left + BLOCK` the length of `out`: what one adds
    // to `at` it takes from `left`.
    loop {
        if place > last {
            break;
        }
        // SAFETY: `last` leaves 8 bytes from its byte on.
        let word = unsafe { piece.as_ptr().add(place / 8).cast::<u64>().read_unaligned() };
        let mut bits = u64::from_le(word) >> (place % 8);
        // The sign makes a length or distance of an entry with SPECIAL too
        // large for the checks below.
        let literal = |bits: u64| tables.literals[bits as usize % (1 << LITERAL_ROOT)] as i32;
        let mut entry = i64::from(literal(bits));
        if entry as u32 & LITERAL != 0 {
            // SAFETY: `BLOCK` bytes of `out` at least follow `at`, and nothing
            // else borrows them.
            let to = unsafe { &mut *start.add(at).cast::<[u8; 5]>() };
            to[0] = (entry >> 16) as u8;
            bits >>= entry & 63;
            let next = i64::from(literal(bits));
            if next as u32 & LITERAL != 0 {
                // Five literals take at most 55 bits.
                let (mut used, mut entry, mut made) = (entry as u32, next as u32, 1);
                loop {
                    used += entry;
                    bits >>= entry & 63;
                    to[made] = (entry >> 16) as u8;
                    made += 1;
                    if made == to.len() {
                        break;
                    }
                    entry = literal(bits) as u32;
                    if entry & LITERAL == 0 {
                        break;
                    }
                }
                at += made;
                place += used as usize & 0xff;
                if left < made {
                    break;
                }
                left -= made;
                continue;
            }
            at += 1;
            place += entry as usize & 0xff;
            if left < 1 {
                break;
            }
            left -= 1;
            entry = next;
        }
        // After a literal, a match takes at most 11 + 11 + 5 + 8 + 13 bits.
        let length = value(bits, entry);
        bits >>= entry >> 8 & 63;
        let far = i64::from(tables.distances[bits as usize % (1 << DISTANCE_ROOT)] as i32);
        let distance = value(bits, far);
        if distance > at || length > left {
            break;
        }
        place += (entry + far) as usize >> 8 & 0xff;
        let begin = at;
        at += length;
        left -= length;
        // SAFETY: the match starts at least `distance` after the start of
        // `out` and ends at least `BLOCK` before its end.
        unsafe {
            let (to, end) = (start.add(begin), start.add(at));
            if distance < BLOCK {
                repeat(end, distance, -(length as isize));
            } else {
                to.copy_from_nonoverlapping(to.sub(distance), BLOCK);
                if length > BLOCK {
                    copy_blocks(end, distance, BLOCK as isize - length as isize);
                }
            }
        }
    }
    input.skip(place - from);
    at
}

/// Copies the bytes before `end`, from `at` on, which counts from there, from
/// `distance` before them, in whole blocks. O(length).
///
/// # Safety
///
/// `at` is below 0, `distance` is at least [`BLOCK`], and the bytes from
/// `distance` before `at` to [`BLOCK`] after `end` are of one buffer.
#[inline(always)]
unsafe fn copy_blocks(end: *mut u8, distance: usize, mut at: isize) {
    // SAFETY: each block starts before `end`, so it ends less than `BLOCK`
    // after it.
    unsafe {
        let from = end.sub(distance);
        loop {
            end.offset(at)
                .copy_from_nonoverlapping(from.offset(at), BLOCK);
            at += BLOCK as isize;
            if at >= 0 {
                break;
            }
        }
    }
}

/// [`copy_blocks`] for a `distance` below [`BLOCK`], so of bytes that repeat:
/// twice as far back lie the same ones. O(length).
///
/// # Safety
///
/// As for [`copy_blocks`], but for the least distance.
#[inline(always)]
unsafe fn repeat(end: *mut u8, mut distance: usize, mut at: isize) {
    // SAFETY: as in `copy_blocks`; where `distance` doubles, `at` has come as
    // far as it grows by, so it reaches back to the same byte.
    unsafe {
        while distance < BLOCK {
            end.offset(at)
                .copy_from(end.offset(at).sub(distance), BLOCK);
            at += distance as isize;
            distance *= 2;
            if at >= 0 {
                return;
            }
        }
        copy_blocks(end, distance, at);
    }
}

/// Copies `length` bytes to `at` from `distance` before it, at most `at`,
/// where those already copied lie too. O(length).
#[cold]
fn copy(out: &mut [u8], mut at: usize, mut distance: usize, length: usize) {
    let end = at + length;
    while at < end {
        let now = distance.min(end - at);
        out.copy_within(at - distance..at - distance + now, at);
        at += now;
        distance *= 2;
    }
}

/// The code lengths of RFC 1951 section 3.2.6's fixed literal/length and
/// distance codes. O(1).
pub(super) fn fixed_lengths() -> ([u8; 288], [u8; 32]) {
    let mut literals = [8; 288];
    literals[144..256].fill(9);
    literals[256..280].fill(7);
    (literals, [5; 32])
}
