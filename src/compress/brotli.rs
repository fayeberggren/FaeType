//! Brotli (RFC 7932).
//!
//! The decoder is given the whole stream and the whole output, which matches
//! copy from, and holds only the tables of a meta-block's codes, a root of 2⁸
//! entries of two bytes for each and what its longer codes need, and for each
//! context of each block type which table its symbols have.

mod dictionary;
mod encode;
mod reader;
pub use encode::to_brotli;
pub(crate) use encode::to_brotli_with_work;
#[cfg(test)]
mod tests;

use super::Error;
use super::copy::{BLOCK, copy_match, copy_quickly};
use super::huffman::{Entry, Fill, Lists, MAX_LENGTH, room};
use reader::{Reader, Stream};

/// Section 3.5: the order code length code lengths come in.
const CODE_LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Section 3.5: the lengths of the code that code length code lengths are
/// written in, which is canonical like any other, and the one that each four
/// bits start with, with its own length.
const FIXED_CODE_LENGTHS: [u8; 6] = [2, 4, 3, 2, 2, 4];
const LENGTH_LENGTHS: [(usize, usize); 16] = [
    (0, 2),
    (4, 2),
    (3, 2),
    (2, 3),
    (0, 2),
    (4, 2),
    (3, 2),
    (1, 4),
    (0, 2),
    (4, 2),
    (3, 2),
    (2, 3),
    (0, 2),
    (4, 2),
    (3, 2),
    (5, 4),
];

/// The [`Limits::work`](super::Limits::work) of a prefix code besides its
/// alphabet's symbols, of a command that with its literals takes no bits, and
/// of as many literals more than bits as make a unit.
const CODE_WORK: usize = 64;
const FREE_COMMAND_WORK: usize = 4;
const FREE_LITERALS: usize = 4;

/// Section 5: insert lengths, copy lengths, and the insert and copy
/// length codes each 64-symbol cell of the insert-and-copy alphabet
/// starts at.
const INSERT_BASE: [u32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210,
    22594,
];
const INSERT_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];
const COPY_BASE: [u32; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094, 2118,
];
const COPY_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];
const CELLS: [(usize, usize); 11] = [
    (0, 0),
    (0, 8),
    (0, 0),
    (0, 8),
    (8, 0),
    (8, 8),
    (0, 16),
    (16, 0),
    (8, 16),
    (16, 8),
    (16, 16),
];

/// Section 6: block counts.
const BLOCK_COUNT_BASE: [u32; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497, 753, 1265,
    2289, 4337, 8433, 16625,
];
const BLOCK_COUNT_EXTRA: [u32; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];

/// Section 7.1's context lookup tables for the UTF8 and Signed modes.
#[rustfmt::skip]
const LUT0: [u8; 256] = [
     0,  0,  0,  0,  0,  0,  0,  0,  0,  4,  4,  0,  0,  4,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     8, 12, 16, 12, 12, 20, 12, 16, 24, 28, 12, 12, 32, 12, 36, 12,
    44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 32, 32, 24, 40, 28, 12,
    12, 48, 52, 52, 52, 48, 52, 52, 52, 48, 52, 52, 52, 52, 52, 48,
    52, 52, 52, 52, 52, 48, 52, 52, 52, 52, 52, 24, 12, 28, 12, 12,
    12, 56, 60, 60, 60, 56, 60, 60, 60, 56, 60, 60, 60, 60, 60, 56,
    60, 60, 60, 60, 60, 56, 60, 60, 60, 60, 60, 24, 12, 28, 12,  0,
     0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
     0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
     0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
     0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
     2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,
     2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,
     2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,
     2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,
];
#[rustfmt::skip]
const LUT1: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1,
    1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
];
#[rustfmt::skip]
const LUT2: [u8; 256] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7,
];

/// The part of the context of a literal (section 7.1) that the last byte
/// before it gives in each context mode, and the part of the one before that.
static CONTEXTS: [[[u8; 256]; 2]; 4] = {
    let mut contexts = [[[0; 256]; 2]; 4];
    let mut byte = 0;
    while byte < 256 {
        contexts[0][0][byte] = byte as u8 & 0x3f;
        contexts[1][0][byte] = byte as u8 >> 2;
        contexts[2] = [LUT0, LUT1];
        contexts[3][0][byte] = LUT2[byte] << 3;
        contexts[3][1][byte] = LUT2[byte];
        byte += 1;
    }
    contexts
};

/// The context of the next literal in the context `mode` after the bytes `p1`
/// and `p2`, p1 the most recent. O(1).
#[inline(always)]
fn literal_context([first, second]: &[[u8; 256]; 2], p1: u8, p2: u8) -> usize {
    usize::from(first[usize::from(p1)] | second[usize::from(p2)])
}

/// The last four distances (section 4), the latest at `latest` modulo 4, those
/// before it below.
#[derive(Clone, Copy)]
struct Recent {
    distances: [u32; 4],
    latest: usize,
}

impl Recent {
    /// Those at the start of a stream.
    const FIRST: Self = Recent {
        distances: [16, 15, 11, 4],
        latest: 3,
    };

    #[inline(always)]
    fn last(&self) -> u32 {
        self.distances[self.latest % 4]
    }

    #[inline(always)]
    fn push(&mut self, distance: u32) {
        self.latest += 1;
        self.distances[self.latest % 4] = distance;
    }

    /// The distance that the short code `code` < 16 stands for. O(1).
    #[inline]
    fn short(&self, code: usize) -> Result<u32, Error> {
        let (from, more) = SHORT_CODES[code % 16];
        moved(self.distances[self.latest.wrapping_sub(from) % 4], more)
    }
}

/// Which of the last distances each short code starts from, and what it adds.
const SHORT_CODES: [(usize, i32); 16] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, -1),
    (0, 1),
    (0, -2),
    (0, 2),
    (0, -3),
    (0, 3),
    (1, -1),
    (1, 1),
    (1, -2),
    (1, 2),
    (1, -3),
    (1, 3),
];

/// The distance `more` past `distance`, unless it is below 1. O(1).
#[inline]
fn moved(distance: u32, more: i32) -> Result<u32, Error> {
    match distance.checked_add_signed(more) {
        None | Some(0) => Err(Error::Corrupt("distance short code below 1")),
        Some(distance) => Ok(distance),
    }
}

/// The insert-and-copy symbols.
const COMMANDS: usize = 64 * CELLS.len();

/// The first insert-and-copy symbol that does not imply the last distance.
const EXPLICIT: u16 = 128;

/// What an insert-and-copy symbol stands for: its lengths but for their extra
/// bits, how many these are, and the context its distance has (section 7.2).
#[derive(Clone, Copy)]
struct Lengths {
    insert: u16,
    copy: u16,
    insert_extra: u8,
    copy_extra: u8,
    context: u16,
}

static LENGTHS: [Lengths; 1 << 10] = {
    let none = Lengths {
        insert: 0,
        copy: 0,
        insert_extra: 0,
        copy_extra: 0,
        context: 0,
    };
    let mut lengths = [none; 1 << 10];
    let mut symbol = 0;
    while symbol < COMMANDS {
        let (insert, copy) = CELLS[symbol >> 6];
        let (insert, copy) = (insert + (symbol >> 3 & 7), copy + (symbol & 7));
        lengths[symbol] = Lengths {
            insert: INSERT_BASE[insert] as u16,
            copy: COPY_BASE[copy] as u16,
            insert_extra: INSERT_EXTRA[insert] as u8,
            copy_extra: COPY_EXTRA[copy] as u8,
            context: if copy < 3 { copy as u16 } else { 3 },
        };
        symbol += 1;
    }
    lengths
};

/// An entry of a table: a symbol from bit 6, and below it the length of its
/// code. For longer codes, [`LINK`] and how many more bits tell them apart,
/// and from bit 6 where their entries start.
impl Entry for u16 {
    const NONE: u16 = 0;

    fn link(start: usize, width: usize) -> u16 {
        entry(start, width) | LINK
    }
}

const LINK: u16 = 1 << 5;

/// The entry of a table for a `symbol` whose code has `length` bits.
fn entry(symbol: usize, length: usize) -> u16 {
    (symbol << 6 | length) as u16
}

/// The entries that each table ([`Lists::build`]) has in its root, whose log
/// is `ROOT_BITS`, and the most it has in all, which that of the largest
/// alphabet may have.
const ROOT_BITS: usize = 8;
const ROOT: usize = 1 << ROOT_BITS;
const TABLE: usize = room(COMMANDS, ROOT_BITS);
type Table = [u16; TABLE];

/// Tables one after another in the first `used` of `entries`, of which there
/// are at least [`TABLE`] more.
struct Tables {
    entries: Vec<u16>,
    used: usize,
}

impl Tables {
    /// None yet, with room for `most` entries. O(most).
    fn new(most: usize) -> Self {
        Tables {
            entries: vec![0; most + TABLE],
            used: 0,
        }
    }

    /// The table that starts at `at`, and what follows it as far as it may
    /// reach. O(1).
    #[inline]
    fn at(&self, at: usize) -> &Table {
        let table = self.entries[at..].first_chunk();
        table.expect("a table fits after each")
    }
}

/// Reads a symbol of the code that `table` is of, for which there are 15 bits.
/// O(1).
#[inline(always)]
fn symbol(input: &mut Reader, table: &Table) -> usize {
    let mut entry = usize::from(table[input.bits as usize % ROOT]);
    if entry & usize::from(LINK) != 0 {
        let after = input.bits as usize / ROOT % (1 << (entry & 15));
        entry = usize::from(table[ROOT + (entry >> 6) + after]);
    }
    input.bits >>= entry & 63;
    entry >> 6
}

/// The block types of literals, of commands, or of distances in a meta-block
/// (section 6).
#[derive(Clone, Copy)]
struct Blocks {
    types: usize,
    current: usize,
    previous: usize,
    /// The symbols left of the current block, of which `left` come before
    /// [`Blocks::go_on`] is due, and all that were in `left` so far.
    left: usize,
    later: usize,
    counted: usize,
    /// Where the tables of the codes of block types and block counts start.
    type_table: usize,
    count_table: usize,
}

/// The most symbols between two calls of [`Blocks::go_on`].
const PART: usize = 1 << 12;

impl Blocks {
    /// Goes on where none is `left`: in the current block, or after the block
    /// switch that is due at its end. O(1).
    fn go_on(&mut self, input: &mut Reader, tables: &Tables) -> Result<(), Error> {
        if self.later == 0 {
            input.fill()?;
            let next = match symbol(input, tables.at(self.type_table)) {
                0 => self.previous,
                1 => (self.current + 1) % self.types,
                symbol => symbol - 2,
            };
            (self.previous, self.current) = (self.current, next);
            self.later = block_count(input, tables, self.count_table);
        }
        self.left = self.later.min(PART);
        self.later -= self.left;
        self.counted += self.left;
        Ok(())
    }
}

/// Reads a block count of the code whose table starts at `at` in `tables`, for
/// which there are 39 bits. O(1).
fn block_count(input: &mut Reader, tables: &Tables, at: usize) -> usize {
    let symbol = symbol(input, tables.at(at));
    BLOCK_COUNT_BASE[symbol] as usize + input.low(BLOCK_COUNT_EXTRA[symbol] as usize)
}

/// What decoding holds beside the output.
struct Decoder<'a> {
    input: Reader<'a>,
    /// What is left of the work it may take.
    work: u64,
    /// The furthest a match reaches back.
    window: usize,
    recent: Recent,
    /// The symbols of the code being read.
    symbols: Symbols,
}

/// Decodes the Brotli stream that `stream` starts with to the start of `out`,
/// for at most `work` as [`Limits::work`](super::Limits::work) counts it, and
/// returns how many bytes it holds: `None` once `out` is full and the stream
/// goes on. Bytes of `out` after those may change too. O(stream + output).
pub fn from_brotli(stream: &[u8], out: &mut [u8], work: u64) -> Result<Option<usize>, Error> {
    let stream = Stream::new(stream);
    let mut decoder = Decoder {
        input: Reader::new(&stream)?,
        work,
        window: 0,
        recent: Recent::FIRST,
        symbols: Symbols::new(),
    };
    let decoded = decoder.meta_blocks(out);
    // Zeros after the stream's last bit may be read as if they were of it.
    decoder.input.check()?;
    decoded
}

/// Reads section 9.1's window bits, 10 to 24. O(1).
fn window_bits(input: &mut Reader) -> Result<usize, Error> {
    if input.take(1)? == 0 {
        return Ok(16);
    }
    match input.take(3)? {
        0 => match input.take(3)? {
            0 => Ok(17),
            1 => Err(Error::Corrupt("invalid window bits")),
            n => Ok(8 + n),
        },
        n => Ok(17 + n),
    }
}

/// Passes over a meta-block of metadata. O(1).
fn skip_metadata(input: &mut Reader) -> Result<(), Error> {
    if input.take(1)? != 0 {
        return Err(Error::Corrupt("reserved meta-block bit set"));
    }
    let bytes = input.take(2)?;
    let length = input.take(8 * bytes)?;
    if bytes > 1 && length >> (8 * (bytes - 1)) == 0 {
        return Err(Error::Corrupt("metadata length with a zero last byte"));
    }
    input.align("nonzero padding before metadata")?;
    input.bytes(if bytes == 0 { 0 } else { length + 1 })?;
    Ok(())
}

/// Reads section 9.2's 1-to-11-bit count of block types or trees, 1 to 256.
/// O(1).
fn count(input: &mut Reader) -> Result<usize, Error> {
    if input.take(1)? == 0 {
        return Ok(1);
    }
    let bits = input.take(3)?;
    Ok((1 << bits) + 1 + input.take(bits)?)
}

impl Decoder<'_> {
    /// Takes `units` of work, unless they pass the limit. O(1).
    fn charge(&mut self, units: usize) -> Result<(), Error> {
        let left = self.work.checked_sub(units as u64);
        self.work = left.ok_or(Error::LimitExceeded)?;
        Ok(())
    }

    /// Decodes the whole stream. O(as for [`from_brotli`]).
    fn meta_blocks(&mut self, out: &mut [u8]) -> Result<Option<usize>, Error> {
        self.window = (1 << window_bits(&mut self.input)?) - 16;
        let (mut at, mut last) = (0, false);
        // Each turn is a meta-block (section 9.2).
        loop {
            let input = &mut self.input;
            if last {
                input.align("nonzero padding after the last meta-block")?;
                return Ok(Some(at));
            }
            last = input.take(1)? == 1;
            if last && input.take(1)? == 1 {
                continue;
            }
            let nibbles = input.take(2)? + 4;
            if nibbles == 7 {
                skip_metadata(input)?;
                continue;
            }
            let length = input.take(4 * nibbles)?;
            if nibbles > 4 && length >> (4 * (nibbles - 1)) == 0 {
                return Err(Error::Corrupt("meta-block length with a zero last nibble"));
            }
            let stored = !last && input.take(1)? == 1;
            if at == out.len() {
                return Ok(None);
            }
            let end = at + length + 1;
            let room = end.min(out.len());
            if stored {
                input.align("nonzero padding before uncompressed data")?;
                out[at..room].copy_from_slice(input.bytes(room - at)?);
            } else {
                self.meta_block(&mut out[..room], at, end)?;
            }
            at = room;
            if at < end {
                return Ok(None);
            }
        }
    }

    /// Decodes a meta-block that is `out` from `at` on, or would be up to
    /// `end` if `out` had room. O(output + codes).
    fn meta_block(&mut self, out: &mut [u8], mut at: usize, end: usize) -> Result<(), Error> {
        let mut switches = Tables::new(0);
        let mut blocks = [Blocks {
            types: 1,
            current: 0,
            previous: 1,
            left: 0,
            later: usize::MAX,
            counted: 0,
            type_table: 0,
            count_table: 0,
        }; 3];
        for blocks in &mut blocks {
            blocks.types = count(&mut self.input)?;
            if blocks.types > 1 {
                blocks.type_table = self.code(&mut switches, blocks.types + 2)?;
                blocks.count_table = self.code(&mut switches, BLOCK_COUNT_BASE.len())?;
                self.input.fill()?;
                blocks.later = block_count(&mut self.input, &switches, blocks.count_table);
            }
        }
        let [literals, commands, distances] = blocks.map(|blocks| blocks.types);
        let postfix = self.input.take(2)?;
        let direct = self.input.take(4)? << postfix;
        let mut modes = [0; 256];
        for mode in &mut modes[..literals] {
            *mode = self.input.take(2)? as u8;
        }
        let (literal_map, literal_trees) = self.context_map(64 * literals)?;
        let (distance_map, distance_trees) = self.context_map(4 * distances)?;
        let symbols = 16 + direct + (48 << postfix);
        // Few tables have more than their root and half their symbols.
        let most = literal_trees * (ROOT + 256 / 2)
            + commands * (ROOT + COMMANDS / 2)
            + distance_trees * (ROOT + symbols / 2);
        let mut tables = Tables::new(most + TABLE);
        let of_literals = self.codes(&mut tables, literal_trees, 256)?;
        let of_commands = self.codes(&mut tables, commands, COMMANDS)?;
        let of_distances = self.codes(&mut tables, distance_trees, symbols)?;
        let table = |&tree: &u8| tables.at(of_literals[usize::from(tree)]);
        let literals: Vec<_> = literal_map.iter().map(table).collect();
        let table = |&tree: &u8| tables.at(of_distances[usize::from(tree)]);
        let distances: Vec<_> = distance_map.iter().map(table).collect();
        let commands = of_commands[..commands].iter().map(|&at| tables.at(at));
        let codes = Codes {
            literals: literals.as_chunks().0,
            distances: distances.as_chunks().0,
            commands: &commands.collect::<Vec<_>>(),
            switches: &switches,
            modes: &modes,
            bases: bases(postfix, direct),
            postfix,
            window: self.window,
            work: self.work,
            start: self.input.place(),
        };
        while at < out.len() {
            at = codes.quick(&mut self.input, &mut self.recent, &mut blocks, out, at);
            if at < out.len() {
                at = codes.command(&mut self.input, &mut self.recent, &mut blocks, out, at, end)?;
            }
        }
        self.work = codes.work_left(&self.input, &blocks)?;
        Ok(())
    }

    /// Reads a context map of `values` (section 7.3), and how many trees it
    /// names. O(values).
    fn context_map(&mut self, values: usize) -> Result<(Vec<u8>, usize), Error> {
        let trees = count(&mut self.input)?;
        if trees == 1 {
            return Ok((vec![0; values], 1));
        }
        self.charge(2 * values)?;
        // The longest run of zeros that has a symbol, as a power of two.
        let runs = match self.input.take(1)? {
            0 => 0,
            _ => self.input.take(4)? + 1,
        };
        let mut tables = Tables::new(0);
        self.code(&mut tables, runs + trees)?;
        let mut map = Vec::with_capacity(values);
        while map.len() < values {
            self.input.need(31)?;
            let symbol = symbol(&mut self.input, tables.at(0));
            if symbol == 0 || symbol > runs {
                map.push(symbol.saturating_sub(runs) as u8);
                continue;
            }
            let run = (1 << symbol) + self.input.low(symbol);
            if map.len() + run > values {
                return Err(Error::Corrupt("context map run past its end"));
            }
            map.resize(map.len() + run, 0);
        }
        if self.input.take(1)? == 1 {
            inverse_move_to_front(&mut map);
        }
        Ok((map, trees))
    }

    /// Reads `count` codes over `alphabet` symbols into `tables`, and returns
    /// where the table of each starts. O(count × alphabet).
    fn codes(
        &mut self,
        tables: &mut Tables,
        count: usize,
        alphabet: usize,
    ) -> Result<[usize; 256], Error> {
        let mut starts = [0; 256];
        for start in &mut starts[..count] {
            *start = self.code(tables, alphabet)?;
        }
        Ok(starts)
    }

    /// Reads a prefix code over `alphabet` symbols (section 3) into a table,
    /// and returns where in `tables` it starts.
    /// O(alphabet).
    fn code(&mut self, tables: &mut Tables, alphabet: usize) -> Result<usize, Error> {
        self.charge(CODE_WORK + alphabet)?;
        self.symbols.clear(alphabet);
        let only = match self.input.take(2)? {
            1 => simple_code(&mut self.input, alphabet, &mut self.symbols)?,
            skipped => {
                complex_code(&mut self.input, alphabet, skipped, &mut self.symbols)?;
                None
            }
        };
        let start = tables.used;
        let table = &mut tables.entries[start..start + TABLE];
        let length = if let Some(only) = only {
            table[..ROOT].fill(entry(only, 0));
            ROOT
        } else {
            let built = self.symbols.build(table, ROOT_BITS, entry);
            let Ok((Fill::Complete, length)) = built else {
                return Err(Error::Corrupt("code does not fill its space"));
            };
            length
        };
        tables.used += length;
        let length = tables.entries.len().max(tables.used + TABLE);
        tables.entries.resize(length, 0);
        Ok(start)
    }
}

/// What each distance code from 16 on stands for (section 4), with `postfix`
/// bits and `direct` distances: a distance, and how many extra bits, `postfix`
/// places up, add to it. O(codes).
fn bases(postfix: usize, direct: usize) -> [(u32, u32); 1 << 10] {
    let mut bases = [(0, 0); 1 << 10];
    let (direct_bases, others) = bases[16..].split_at_mut(direct);
    for (base, distance) in direct_bases.iter_mut().zip(1..) {
        base.0 = distance;
    }
    for (code, base) in others[..48 << postfix].iter_mut().enumerate() {
        let extra = 1 + (code >> (postfix + 1));
        let offset = ((2 + (code >> postfix & 1)) << extra) - 4;
        let low = code % (1 << postfix);
        *base = (
            ((offset << postfix) + low + direct + 1) as u32,
            extra as u32,
        );
    }
    bases
}

/// The symbols of a code, up to as many as the commands have.
type Symbols = Lists<{ COMMANDS + 16 }>;

/// Reads section 3.4's simple code, after its first two bits: into `symbols`,
/// or the only one, whose code has no bits. O(1).
fn simple_code(
    input: &mut Reader,
    alphabet: usize,
    symbols: &mut Symbols,
) -> Result<Option<usize>, Error> {
    let mut code = [(0, 0); 4];
    let code = &mut code[..input.take(2)? + 1];
    for (_, symbol) in &mut *code {
        *symbol = input.take(alphabet.next_power_of_two().ilog2() as usize)?;
        if *symbol >= alphabet {
            return Err(Error::Corrupt("simple code symbol past the alphabet"));
        }
    }
    let lengths = match code.len() {
        1 => return Ok(Some(code[0].1)),
        2 => [1, 1, 0, 0],
        3 => [1, 2, 2, 0],
        _ if input.take(1)? == 1 => [1, 2, 3, 3],
        _ => [2; 4],
    };
    for ((length, _), given) in code.iter_mut().zip(lengths) {
        *length = given;
    }
    code.sort_unstable();
    for (i, &(length, symbol)) in code.iter().enumerate() {
        if code[..i].iter().any(|&(_, other)| other == symbol) {
            return Err(Error::Corrupt("simple code repeats a symbol"));
        }
        symbols.push(symbol, length);
    }
    Ok(None)
}

/// Reads section 3.5's complex code into `symbols`, after its first two bits,
/// which say how many leading lengths of the code length code are left out.
/// O(alphabet).
fn complex_code(
    from: &mut Reader,
    alphabet: usize,
    skipped: usize,
    symbols: &mut Symbols,
) -> Result<(), Error> {
    /// The bits of the longest code of a code length, and what they index.
    const BITS: usize = 5;
    const ROOT: usize = 1 << BITS;
    let mut input = *from;
    let mut lengths = [0; CODE_LENGTH_ORDER.len()];
    let mut filled = 0;
    for &symbol in &CODE_LENGTH_ORDER[skipped..] {
        if filled >= ROOT {
            break;
        }
        input.need(4)?;
        let (length, bits) = LENGTH_LENGTHS[input.bits as usize % 16];
        input.bits >>= bits;
        lengths[symbol] = length;
        filled += (ROOT >> length) % ROOT;
    }
    let mut code = Lists::<34>::new();
    for (symbol, &length) in lengths.iter().enumerate() {
        if length > 0 {
            code.push(symbol, length);
        }
    }
    let mut table = [0; room(CODE_LENGTH_ORDER.len(), BITS)];
    let mut used = (0..).zip(lengths).filter(|&(_, length)| length > 0);
    if let (Some((only, _)), None) = (used.next(), used.next()) {
        table[..ROOT].fill(entry(only, 0));
    } else if !matches!(code.build(&mut table, BITS, entry), Ok((Fill::Complete, _))) {
        return Err(Error::Corrupt("code length code does not fill its space"));
    }

    const FULL: usize = 1 << MAX_LENGTH;
    // The last length but 0, and the repeat code just before, with its run.
    let (mut last, mut repeat, mut run) = (8, 0, 0);
    let (mut at, mut filled) = (0, 0);
    while at < alphabet && filled < FULL {
        input.need(8)?;
        let entry = usize::from(table[input.bits as usize % ROOT]);
        input.bits >>= entry & 63;
        let length = entry >> 6;
        if length < 16 {
            if length > 0 {
                symbols.push(at, length);
                filled += FULL >> length;
                last = length;
            }
            at += 1;
            repeat = 0;
            continue;
        }
        // 16 repeats the last length but 0, 17 the length 0. A repeat code
        // right after itself makes its run longer.
        let extra = length - 14;
        let before = if length == repeat { run } else { 0 };
        run = ((before.max(2) - 2) << extra) + 3 + input.low(extra);
        repeat = length;
        let end = at + run - before;
        if end > alphabet {
            return Err(Error::Corrupt("code length repeated past the alphabet"));
        }
        if length == 16 {
            (at..end).for_each(|at| symbols.push(at, last));
            filled += (end - at) * (FULL >> last);
        }
        at = end;
    }
    *from = input;
    Ok(())
}

/// What the commands of a meta-block are read with.
struct Codes<'a> {
    /// The tables of the codes for each context of each block type, and those
    /// of the codes that block switches are written in.
    literals: &'a [[&'a Table; 64]],
    distances: &'a [[&'a Table; 4]],
    commands: &'a [&'a Table],
    switches: &'a Tables,
    modes: &'a [u8; 256],
    /// As the function of this name gives them.
    bases: [(u32, u32); 1 << 10],
    postfix: usize,
    window: usize,
    /// What was left of the work before the commands, and the bits read.
    work: u64,
    start: usize,
}

/// The tables of the literals of a block type, and what gives their contexts.
type Modelled<'a> = (&'a [&'a Table; 64], &'a [[u8; 256]; 2]);

impl Codes<'_> {
    /// What is left of the work, unless the commands and literals so far take
    /// more. Those that read a bit are paid for by the stream's length. O(1).
    fn work_left(&self, input: &Reader, blocks: &[Blocks; 3]) -> Result<u64, Error> {
        let [literals, commands, _] = blocks.map(|blocks| blocks.counted - blocks.left);
        let free = (commands + literals).saturating_sub(input.place() - self.start);
        let commands = free.min(commands);
        let units = FREE_COMMAND_WORK * commands + (free - commands) / FREE_LITERALS;
        let left = self.work.checked_sub(units as u64);
        left.ok_or(Error::LimitExceeded)
    }

    /// The block that a symbol of the kind `which` is in, which may be the
    /// next one. O(1).
    fn block<'b>(
        &self,
        input: &mut Reader,
        blocks: &'b mut [Blocks; 3],
        which: usize,
    ) -> Result<&'b mut Blocks, Error> {
        if blocks[which].left == 0 {
            self.work_left(input, blocks)?;
            blocks[which].go_on(input, self.switches)?;
        }
        Ok(&mut blocks[which])
    }

    /// The codes of the literals of the block that `blocks` is at. O(1).
    fn modelled(&self, blocks: &Blocks) -> Modelled<'_> {
        let mode = usize::from(self.modes[blocks.current]);
        (&self.literals[blocks.current], &CONTEXTS[mode])
    }

    /// Carries out commands that decode into `out` from `at` on, and returns
    /// where the output ends: before one that a block switch, an error or the
    /// output's end may be in. O(output).
    #[inline(never)]
    fn quick(
        &self,
        from: &mut Reader,
        last: &mut Recent,
        [literals, commands, distances]: &mut [Blocks; 3],
        out: &mut [u8],
        mut at: usize,
    ) -> usize {
        let Some(room) = out.len().checked_sub(BLOCK) else {
            return at;
        };
        let modelled = self.modelled(literals);
        let distance_trees = &self.distances[distances.current];
        let command_tree = self.commands[commands.current];
        // What is left of each block, but of distances also before the turn.
        let (mut turns, mut left, mut far) = (commands.left, literals.left, distances.left);
        let mut far_before = far;
        let mut recent = *last;
        let mut input = *from;
        while turns > 0 {
            // Up to 15 bits for a command, 12 for an insert up to PART, and 24
            // for a copy; commands with more insert bits break before the copy.
            if !input.load(51) {
                break;
            }
            let command = symbol(&mut input, command_tree);
            let lengths = &LENGTHS[command];
            let insert = usize::from(lengths.insert) + input.low(lengths.insert_extra.into());
            if insert > left {
                break;
            }
            let copy = usize::from(lengths.copy) + input.low(lengths.copy_extra.into());
            let begin = at + insert;
            let mut end = begin + copy;
            if end > room {
                break;
            }
            if insert > 0 && read_literals(&mut input, modelled, &mut out[..begin], at) < begin {
                break;
            }
            let mut code = 0;
            let distance;
            if command < usize::from(EXPLICIT) {
                distance = recent.last();
            } else {
                if far == 0 || !input.load(39) {
                    break;
                }
                far -= 1;
                let tree = distance_trees[usize::from(lengths.context) & 3];
                code = symbol(&mut input, tree);
                if code < 16 {
                    let Ok(short) = recent.short(code) else { break };
                    distance = short;
                } else {
                    let (base, extra) = self.bases[code];
                    distance = base + ((input.low(extra as usize) as u32) << self.postfix);
                }
            }
            let distance = distance as usize;
            if distance > begin || distance > self.window {
                let id = distance - begin.min(self.window) - 1;
                let Ok(after) = write_word(out, begin, out.len(), copy, id) else {
                    break;
                };
                end = after;
            } else {
                if code > 0 {
                    recent.push(distance as u32);
                }
                // SAFETY: `distance` is at most `begin`, and `BLOCK` bytes
                // follow the match, as it ends at most `room` from the start.
                unsafe { copy_quickly(out.as_mut_ptr(), begin, distance, copy) }
            }
            left -= insert;
            at = end;
            turns -= 1;
            far_before = far;
            from.go_to(&input);
        }
        *last = recent;
        (commands.left, literals.left, distances.left) = (turns, left, far_before);
        at
    }

    /// Carries out the next command, of a meta-block that ends at `end`, into
    /// `out` from `at` on, and returns where the output ends. O(output).
    #[inline(never)]
    fn command(
        &self,
        input: &mut Reader,
        recent: &mut Recent,
        blocks: &mut [Blocks; 3],
        out: &mut [u8],
        mut at: usize,
        end: usize,
    ) -> Result<usize, Error> {
        let commands = self.block(input, blocks, 1)?;
        commands.left -= 1;
        input.fill()?;
        let command = symbol(input, self.commands[commands.current]);
        let lengths = &LENGTHS[command];
        let insert = usize::from(lengths.insert) + input.low(lengths.insert_extra.into());
        input.fill()?;
        let copy = usize::from(lengths.copy) + input.low(lengths.copy_extra.into());
        if insert > end - at {
            return Err(Error::Corrupt("more literals than the meta-block holds"));
        }
        let stop = out.len().min(at + insert);
        while at < stop {
            let literals = self.block(input, blocks, 0)?;
            input.need(15)?;
            let part = stop.min(at + literals.left);
            let read = read_literals(input, self.modelled(literals), &mut out[..part], at);
            literals.left -= read - at;
            at = read;
        }
        if at == out.len() {
            // The copy of a meta-block's last command may be left out.
            return Ok(at);
        }
        let mut code = 0;
        let mut distance = recent.last();
        if command >= usize::from(EXPLICIT) {
            let distances = self.block(input, blocks, 2)?;
            distances.left -= 1;
            input.fill()?;
            let trees = &self.distances[distances.current];
            code = symbol(input, trees[usize::from(lengths.context)]);
            distance = if code < 16 {
                recent.short(code)?
            } else {
                let (base, extra) = self.bases[code];
                base + ((input.low(extra as usize) as u32) << self.postfix)
            };
        }
        let reach = at.min(self.window);
        if let Some(word) = (distance as usize).checked_sub(reach + 1) {
            return write_word(out, at, end, copy, word);
        }
        if code > 0 {
            recent.push(distance);
        }
        if copy > end - at {
            return Err(Error::Corrupt("copy past the meta-block's end"));
        }
        let copy = copy.min(out.len() - at);
        copy_match(out, at, distance as usize, copy);
        Ok(at + copy)
    }
}

/// Decodes literals from `at` on to the end of `out`, and returns where it
/// stops: before the end only where [`Reader::load`] fails. O(literals).
#[inline(always)]
fn read_literals(
    input: &mut Reader,
    (trees, [firsts, seconds]): Modelled,
    out: &mut [u8],
    at: usize,
) -> usize {
    let (before, after) = out.split_at_mut(at);
    let (mut p1, p2) = match *before {
        [.., p2, p1] => (usize::from(p1), p2),
        [p1] => (usize::from(p1), 0),
        [] => (0, 0),
    };
    // The part of the next context that the byte before the last gives.
    let mut second = usize::from(seconds[usize::from(p2)]);
    for (i, to) in after.iter_mut().enumerate() {
        if !input.load(15) {
            return at + i;
        }
        let context = usize::from(firsts[p1 & 0xff]) | second;
        second = seconds[p1 & 0xff].into();
        p1 = symbol(input, trees[context & 63]);
        *to = p1 as u8;
    }
    out.len()
}

/// Writes the word of the static dictionary that `id` names for a copy of
/// `length` bytes (section 8), and returns where the output ends. O(1).
#[cold]
fn write_word(
    out: &mut [u8],
    at: usize,
    end: usize,
    length: usize,
    id: usize,
) -> Result<usize, Error> {
    if !(dictionary::MIN_LENGTH..=dictionary::MAX_LENGTH).contains(&length) {
        return Err(Error::Corrupt("dictionary word length out of range"));
    }
    let mut word = [0; dictionary::MAX_TRANSFORMED];
    let length = dictionary::word(length, id as u32, &mut word);
    let length = length.ok_or(Error::Corrupt("dictionary transform out of range"))?;
    if length > end - at {
        return Err(Error::Corrupt("dictionary word past the meta-block's end"));
    }
    let length = length.min(out.len() - at);
    out[at..at + length].copy_from_slice(&word[..length]);
    Ok(at + length)
}

/// Section 7.3's inverse move-to-front transform. O(n × 256) for n values.
fn inverse_move_to_front(values: &mut [u8]) {
    let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
    for value in values {
        let index = usize::from(*value);
        *value = order[index];
        order.copy_within(0..index, 1);
        order[0] = *value;
    }
}
