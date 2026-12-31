//! DEFLATE (RFC 1951) and its zlib (RFC 1950) and gzip (RFC 1952)
//! wrappers.
//!
//! The decoder is given the whole stream, and writes to the caller's buffer
//! behind the output it made before, which matches copy from: it holds no
//! output itself, and can stop wherever the buffer is full. [`quick`] decodes
//! what needs no care, and [`Inflate::codes`] the rest, a symbol at a time.

use std::sync::OnceLock;

use super::checksum::{adler32, adler32_and_be32_sum, crc32};
use super::copy::{BLOCK, copy_match, copy_quickly};
use super::huffman::{Entry, Fill, Lists, room};
use super::input::{ENDS_EARLY, Input, Split};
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
const FHCRC: usize = 2;
const FEXTRA: usize = 4;
const FNAME: usize = 8;
const FCOMMENT: usize = 16;

/// The bits that index the roots of the tables ([`Lists::build`]).
const LITERAL_ROOT: usize = 11;
const DISTANCE_ROOT: usize = 9;

const LITERAL_ENTRIES: usize = room(288, LITERAL_ROOT);
const DISTANCE_ENTRIES: usize = room(32, DISTANCE_ROOT);

/// The bit of an entry that reads as no symbol with a value, its sign: a
/// [`LINK`], [`END_OF_BLOCK`], or bits that no code has.
const SPECIAL: u32 = 1 << 31;

/// The bits of an entry that leads to the entries of longer codes: how many
/// bits after the root's tell those apart, from bit 8, and where they start
/// after the root's entries, from bit 16.
const LINK: u32 = SPECIAL | 1 << 30;

impl Entry for u32 {
    const NONE: u32 = SPECIAL;

    fn link(start: usize, width: usize) -> u32 {
        LINK | (start << 16 | width << 8) as u32
    }
}

/// The entry of the code `bits` start with, in a table with a root of `root`
/// bits. O(1).
#[inline(always)]
fn find(table: &[u32], root: usize, bits: u64) -> u32 {
    let entry = table[bits as usize & ((1 << root) - 1)];
    if entry & LINK != LINK {
        return entry;
    }
    let after = (bits >> root) as usize & ((1 << (entry >> 8 & 15)) - 1);
    table[(1 << root) + (entry >> 16 & 0x3fff) as usize + after]
}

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
        let literals = literals.build(&mut self.literals, LITERAL_ROOT, |symbol, length| {
            LITERALS[symbol] + length as u32 * 0x101
        });
        let distances = distances.build(&mut self.distances, DISTANCE_ROOT, |symbol, length| {
            DISTANCES[symbol] + length as u32 * 0x101
        });
        for fill in [literals, distances] {
            match fill {
                Ok((Fill::Complete | Fill::Incomplete { max: 0 | 1 }, _)) => {}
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

/// The [`Split`] of a stream in one piece. O(1).
fn whole(stream: &[u8]) -> Option<(&[u8], &[u8])> {
    (!stream.is_empty()).then_some((stream, &[]))
}

/// A decoder of a DEFLATE, zlib, or gzip stream, which it is given whole, in
/// one piece or several. A gzip decoder reads one member.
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
    pub fn raw(stream: &'a [u8], work: u64) -> Self {
        Self::new(Format::Raw, stream, work)
    }

    /// A decoder of a zlib stream, as WOFF tables and PNG image data are.
    pub fn zlib(stream: &'a [u8], work: u64) -> Self {
        Self::new(Format::Zlib, stream, work)
    }

    /// A decoder of one gzip member, as compressed SVG documents are.
    pub fn gzip(stream: &'a [u8], work: u64) -> Self {
        Self::new(Format::Gzip, stream, work)
    }

    /// A decoder of the stream whose pieces `split` takes off `data`, as the
    /// chunks of a PNG hold its image data. O(1).
    pub fn in_pieces(mut self, data: &'a [u8], split: Split<'a>) -> Self {
        self.input = Input::new(data, split);
        self
    }

    #[inline]
    fn new(format: Format, stream: &'a [u8], work: u64) -> Self {
        Inflate {
            format,
            state: State::Header,
            input: Input::new(stream, whole),
            work,
            check: if format == Format::Zlib { 1 } else { 0 },
            total: 0,
            last: false,
            fixed: false,
            tables: Tables::EMPTY,
        }
    }

    /// Reinitialises `self` for a new zlib `stream` with `work` allowed,
    /// reusing the internal Huffman table storage. O(1).
    pub(crate) fn reset_zlib(&mut self, stream: &'a [u8], work: u64) {
        self.format = Format::Zlib;
        self.state = State::Header;
        self.input = Input::new(stream, whole);
        self.work = work;
        self.check = 1;
        self.total = 0;
        self.last = false;
        self.fixed = false;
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

    /// Decodes a complete zlib stream into `out` in L2-resident `64 KiB`
    /// chunks, fusing Adler-32 verification and the big-endian `u32` SFNT
    /// table checksum into a single pass while decoded bytes are still hot in
    /// cache. Returns `(bytes_written, be32_checksum)`. O(input + output).
    pub(crate) fn decompress_zlib_with_be32_sum(
        &mut self,
        out: &mut [u8],
    ) -> Result<(usize, u32), Error> {
        const CHUNK: usize = 64 * 1024;
        let mut at = 0usize;
        let mut be_at = 0usize;
        let mut be_sum = 0u32;
        loop {
            let limit = (at + CHUNK).min(out.len());
            let from = at;
            let res = self.decode_step(&mut out[..limit], from);
            match res {
                Ok(end) => {
                    at = end;
                    let finished = self.state == State::Trailer
                        || self.state == State::Done
                        || at == out.len();
                    let made = &out[from..at];
                    self.total = self.total.wrapping_add(made.len() as u32);
                    if from == be_at && (finished || (at - from) & 3 == 0) {
                        let (next_adler, chunk_be) = adler32_and_be32_sum(self.check, made);
                        self.check = next_adler;
                        be_sum = be_sum.wrapping_add(chunk_be);
                        be_at = at;
                    } else {
                        self.check = adler32(self.check, made);
                        let be_end = if finished { at } else { at & !3 };
                        if be_end > be_at {
                            let (_, chunk_be) = adler32_and_be32_sum(1, &out[be_at..be_end]);
                            be_sum = be_sum.wrapping_add(chunk_be);
                            be_at = be_end;
                        }
                    }
                    if self.state == State::Trailer {
                        if let Err(err) = self.trailer() {
                            self.state = State::Failed(err);
                            return Err(err);
                        }
                        self.state = State::Done;
                        return Ok((at, be_sum));
                    }
                    if finished {
                        return Ok((at, be_sum));
                    }
                }
                Err(err) => {
                    self.state = State::Failed(err);
                    return Err(err);
                }
            }
        }
    }

    /// Runs the decode state machine up to `out.len()` without updating the
    /// checksum or trailer. O(input + output).
    fn decode_step(&mut self, out: &mut [u8], from: usize) -> Result<usize, Error> {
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
                    copy_match(out, at, distance, now);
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
        Ok(at)
    }

    /// [`Inflate::decompress`], but for keeping an error.
    fn run(&mut self, out: &mut [u8], from: usize) -> Result<usize, Error> {
        let at = self.decode_step(out, from)?;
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
                let header = self.input.take(16)?;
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
        let fixed = self.input.take(32)?;
        let flags = fixed >> 24;
        if fixed & 0xff_ffff != 0x08_8b1f || flags & 0xe0 != 0 {
            return Err(Error::Corrupt("invalid gzip header"));
        }
        self.input.skip(48);
        if flags & FEXTRA != 0 {
            let length = self.input.take(16)?;
            self.input.skip(8 * length);
            read += 2 + length;
        }
        for text in [FNAME, FCOMMENT] {
            let mut more = flags & text != 0;
            while more {
                more = self.input.take(8)? != 0;
                read += 1;
            }
        }
        if flags & FHCRC != 0 {
            let mut crc = 0;
            for _ in 0..read {
                crc = crc32(crc, &[start.take(8)? as u8]);
            }
            if self.input.take(16)? != crc as usize & 0xffff {
                return Err(Error::Corrupt("gzip header CRC mismatch"));
            }
        }
        Ok(())
    }

    /// Checks the output against what comes after the last block. O(1).
    fn trailer(&mut self) -> Result<(), Error> {
        self.input.align()?;
        let check = match self.format {
            Format::Raw => return Ok(()),
            Format::Zlib => (self.input.take(32)? as u32).swap_bytes(),
            Format::Gzip => self.input.take(32)? as u32,
        };
        let sized = self.format == Format::Zlib || self.input.take(32)? == self.total as usize;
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
        let header = self.input.take(3)?;
        self.last = header & 1 != 0;
        let kind = header >> 1;
        if kind == 0 {
            self.input.align()?;
            let lengths = self.input.take(32)?;
            let (length, complement) = (lengths & 0xffff, lengths >> 16);
            if self.input.overrun() {
                return Err(ENDS_EARLY);
            }
            if length != !complement & 0xffff {
                return Err(Error::Corrupt("stored block length mismatch"));
            }
            self.state = State::Stored(length);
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
        let counts = input.take(14)?;
        let literal_count = (counts & 0x1f) + 257;
        let total = literal_count + (counts >> 5 & 0x1f) + 1;
        if literal_count > 286 || total - literal_count > 30 {
            return Err(Error::Corrupt("too many length or distance codes"));
        }
        let given = (counts >> 10) + 4;
        let mut lengths = [0; 19];
        let mut bits = input.peek()?;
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
            code.build(&mut table, ROOT, |s, length| (s << 16 | length) as u32),
            Ok((Fill::Complete, _))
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
            let mut bits = input.peek()?;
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
            let bits = input.peek()?;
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
            copy_match(out, at, distance, length);
            at += length;
        };
        self.input = input;
        self.state = state;
        Ok(at)
    }
}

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
    let in_base = piece.as_ptr();
    // SAFETY: `input.piece()` guarantees `piece.len() >= 8` and `(from >> 3) <= piece.len() - 8`.
    let in_end = unsafe { in_base.add(piece.len() - 8) };
    // SAFETY: `(from >> 3) <= piece.len() - 8`.
    let mut in_ptr = unsafe { in_base.add(from >> 3) };
    let mut bit_off = (from & 7) as u32;
    let start = out.as_mut_ptr();
    let lit_tab = tables.literals.as_ptr();
    let dist_tab = tables.distances.as_ptr();
    const LIT_MASK: usize = (1 << LITERAL_ROOT) - 1;
    const DIST_MASK: usize = (1 << DISTANCE_ROOT) - 1;

    // SAFETY: every iteration checks `in_ptr <= in_end` before an 8-byte read,
    // and `left` keeps `BLOCK` bytes of slack after `at` in `out`.
    unsafe {
        while in_ptr <= in_end {
            let mut bits = u64::from_le(in_ptr.cast::<u64>().read_unaligned()) >> bit_off;
            let mut used = bit_off;
            let mut entry = i64::from(*lit_tab.add(bits as usize & LIT_MASK) as i32);

            if entry as u32 & LITERAL != 0 {
                // Up to 5 literals (<= 55 bits), then fall straight through if a
                // match follows after 1 literal, or refill and handle the match
                // without looking it up a second time.
                let to = start.add(at);
                *to = (entry >> 16) as u8;
                let n0 = (entry & 63) as u32;
                bits >>= n0;
                used += n0;
                entry = i64::from(*lit_tab.add(bits as usize & LIT_MASK) as i32);
                if entry as u32 & LITERAL != 0 {
                    *to.add(1) = (entry >> 16) as u8;
                    let n1 = (entry & 63) as u32;
                    bits >>= n1;
                    used += n1;
                    entry = i64::from(*lit_tab.add(bits as usize & LIT_MASK) as i32);
                    if entry as u32 & LITERAL != 0 {
                        *to.add(2) = (entry >> 16) as u8;
                        let n2 = (entry & 63) as u32;
                        bits >>= n2;
                        used += n2;
                        entry = i64::from(*lit_tab.add(bits as usize & LIT_MASK) as i32);
                        if entry as u32 & LITERAL != 0 {
                            *to.add(3) = (entry >> 16) as u8;
                            let n3 = (entry & 63) as u32;
                            bits >>= n3;
                            used += n3;
                            entry = i64::from(*lit_tab.add(bits as usize & LIT_MASK) as i32);
                            if entry as u32 & LITERAL != 0 {
                                *to.add(4) = (entry >> 16) as u8;
                                used += (entry & 63) as u32;
                                in_ptr = in_ptr.add((used >> 3) as usize);
                                bit_off = used & 7;
                                at += 5;
                                if left < 5 {
                                    break;
                                }
                                left -= 5;
                                continue;
                            }
                            at += 4;
                            if left < 4 {
                                in_ptr = in_ptr.add((used >> 3) as usize);
                                bit_off = used & 7;
                                break;
                            }
                            left -= 4;
                        } else {
                            at += 3;
                            if left < 3 {
                                in_ptr = in_ptr.add((used >> 3) as usize);
                                bit_off = used & 7;
                                break;
                            }
                            left -= 3;
                        }
                    } else {
                        at += 2;
                        if left < 2 {
                            in_ptr = in_ptr.add((used >> 3) as usize);
                            bit_off = used & 7;
                            break;
                        }
                        left -= 2;
                    }
                    // Refill before decoding the already-looked-up match `entry`
                    // so a full 11+5+9+13 = 38 bits are available.
                    in_ptr = in_ptr.add((used >> 3) as usize);
                    bit_off = used & 7;
                    if in_ptr > in_end {
                        break;
                    }
                    bits = u64::from_le(in_ptr.cast::<u64>().read_unaligned()) >> bit_off;
                    used = bit_off;
                } else {
                    at += 1;
                    if left < 1 {
                        in_ptr = in_ptr.add((used >> 3) as usize);
                        bit_off = used & 7;
                        break;
                    }
                    left -= 1;
                }
            }

            // Decode match: after at most 1 literal (<= 11 bits) + bit_off (<= 7),
            // at least 46 bits remain >= 11 + 5 + 9 + 13 = 38 bits.
            let length = value(bits, entry);
            let len_used = (entry >> 8 & 63) as u32;
            bits >>= len_used;
            let far = i64::from(*dist_tab.add(bits as usize & DIST_MASK) as i32);
            let distance = value(bits, far);
            if distance > at || length > left {
                in_ptr = in_ptr.add((used >> 3) as usize);
                bit_off = used & 7;
                break;
            }
            used += len_used + (far >> 8 & 63) as u32;
            in_ptr = in_ptr.add((used >> 3) as usize);
            bit_off = used & 7;
            let begin = at;
            at += length;
            left -= length;
            copy_quickly(start, begin, distance, length);
        }
    }
    // SAFETY: `in_ptr` stays within `piece` (`in_base <= in_ptr < in_base + piece.len()`).
    let now = unsafe { in_ptr.offset_from(in_base) as usize } * 8 + bit_off as usize;
    input.skip(now - from);
    at
}

/// The code lengths of RFC 1951 section 3.2.6's fixed literal/length and
/// distance codes. O(1).
pub(super) fn fixed_lengths() -> ([u8; 288], [u8; 32]) {
    let mut literals = [8; 288];
    literals[144..256].fill(9);
    literals[256..280].fill(7);
    (literals, [5; 32])
}
