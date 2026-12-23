//! Brotli (RFC 7932).
//!
//! The decoder is a state machine like [`Inflate`](super::Inflate)'s: each
//! state reads one group of at most 56 bits, a block-switch command, an
//! insert-and-copy length with its insert extra bits, a literal, a distance
//! with its extra bits, a step of a prefix code or context map, and
//! consumes it only once all of it is buffered, so a call can stop at any
//! input byte. The steps of a command run on into each other. Prefix codes
//! decode through tables with an 8-bit primary level; matches copy within
//! the output and reach into the saved history only for output of earlier
//! calls.

mod dictionary;
mod encode;
pub use encode::to_brotli;
#[cfg(test)]
mod tests;

use std::convert::Infallible;

use super::bits::{Bits, Reader};
use super::huffman::{Fill, MAX_LENGTH, Table};
use super::window::{History, copy_match};
use super::{Error, Limits, Progress};

/// The primary table width.
const ROOT_BITS: u32 = 8;

/// Section 3.5: the order code length code lengths come in.
const CODE_LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Section 3.5: the lengths of the code that code length code lengths are
/// written in, which is canonical like any other.
const FIXED_CODE_LENGTHS: [u8; 6] = [2, 4, 3, 2, 2, 4];

/// Section 3.5: what the lengths of a code fill together, each but 0 as
/// [`share`] says.
const CODE_SPACE: usize = 1 << MAX_LENGTH;

/// The [`Limits::work`] of a prefix code besides its alphabet's symbols, and
/// of a command read from no bits.
const CODE_WORK: usize = 64;
const FREE_COMMAND_WORK: usize = 4;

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

/// The context ID of the next literal under context `mode` after the
/// bytes `p1` and `p2`, p1 the most recent.
#[inline]
fn literal_context(mode: u8, p1: u8, p2: u8) -> usize {
    match mode {
        0 => (p1 & 0x3f) as usize,
        1 => (p1 >> 2) as usize,
        2 => (LUT0[p1 as usize] | LUT1[p2 as usize]) as usize,
        _ => ((LUT2[p1 as usize] << 3) | LUT2[p2 as usize]) as usize,
    }
}

/// Section 4: the last four distances at the start of a stream, the latest
/// first.
const FIRST_DISTANCES: [u32; 4] = [4, 11, 15, 16];

/// The literal, insert-and-copy, and distance block categories.
const LITERAL: usize = 0;
const COMMAND: usize = 1;
const DISTANCE: usize = 2;

/// A block category: its block types, its current block, and the prefix
/// codes of its symbols.
struct Category {
    types: usize,
    type_code: Table,
    count_code: Table,
    current: usize,
    previous: usize,
    /// Symbols left in the current block; with one type, never zero.
    left: u32,
    /// For each context of each type, the prefix code its symbols are in;
    /// empty for insert-and-copy lengths, whose types have a code each.
    map: Vec<u8>,
    contexts: usize,
    codes: Vec<Table>,
}

/// How far reading one prefix code has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodeStage {
    Start,
    /// Reading the lengths of a complex code's code length code.
    LengthCode,
    /// Reading a complex code's own lengths.
    Lengths,
}

/// Reads one prefix code (section 3) after another into tables. Each step is
/// a whole simple code, one code length, or one run of repeats.
struct CodeReader {
    stage: CodeStage,
    /// The code the lengths being read are written in.
    code: Table,
    /// What is left of [`Limits::work`].
    work: u64,
    /// The code lengths read so far, and what they fill of `CODE_SPACE`.
    lengths: Vec<u8>,
    filled: usize,
}

/// What the decoder reads next; a number is the block category it is for.
#[derive(Clone, Copy, Debug)]
enum State {
    WindowBits,
    /// The next meta-block's header, or after the last the stream's end.
    Header,
    Metadata,
    Uncompressed,
    BlockTypes(usize),
    TypeCode(usize),
    CountCode(usize),
    FirstCount(usize),
    DistanceParameters,
    ContextModes,
    /// The number of prefix codes.
    Trees(usize),
    /// The context map's longest run of zeros, its code, and its values.
    MapRuns(usize),
    MapCode(usize),
    Map(usize),
    Codes {
        category: usize,
        index: usize,
    },
    Command,
    CopyLength {
        code: usize,
    },
    Literals,
    Distance,
    Copy {
        length: u32,
        distance: u32,
    },
    Word {
        next: u8,
        length: u8,
    },
    Done,
    Failed(Error),
}

/// Why a call stopped.
enum Stop {
    NeedInput,
    OutputFull,
    Done,
    Failed(Error),
}

/// The stop at a malformed stream.
fn corrupt(reason: &'static str) -> Stop {
    Stop::Failed(Error::Corrupt(reason))
}

/// The input, read in groups of at most 56 bits, each consumed only once all
/// of it is there: a group the input ends in is read again from its start.
struct Input<'a> {
    reader: Reader<'a>,
    /// The bits of the current group read so far.
    group: u32,
}

impl Input<'_> {
    /// Reads `n` ≤ 32 bits. O(1).
    #[inline]
    fn bits(&mut self, n: u32) -> Result<u32, Stop> {
        let bits = self.reader.bits_at(self.group, n).ok_or(Stop::NeedInput)?;
        self.group += n;
        Ok(bits)
    }

    /// Reads a symbol of a complete code. O(1). Inlined, it makes
    /// decompressing cost 10 % fewer instructions.
    #[inline(always)]
    fn symbol(&mut self, code: &Table) -> Result<usize, Stop> {
        let read = code.decode_at(&mut self.reader, self.group);
        let (symbol, length) = read.ok_or(Stop::NeedInput)?;
        self.group += length;
        let symbol = symbol.ok_or(corrupt("code matches no symbol"))?;
        Ok(usize::from(symbol))
    }

    /// Consumes the current group, after which the next one starts. O(1).
    #[inline]
    fn consume(&mut self) {
        self.reader.consume(self.group);
        self.group = 0;
    }

    /// Consumes the current group and the bits up to the next byte, an error
    /// for `reason` when one of these is set. O(1).
    fn align(&mut self, reason: &'static str) -> Result<(), Stop> {
        self.consume();
        match self.reader.align() {
            0 => Ok(()),
            _ => Err(corrupt(reason)),
        }
    }
}

/// A Brotli decoder, as WOFF2 fonts use it. [`Brotli::decompress`] takes
/// the stream in pieces of any size and fills the output it is given; a
/// call returns once it needs more input, has filled the output, or has
/// reached the stream's end, which [`Progress::done`] reports.
pub struct Brotli {
    state: State,
    bits: Bits,
    history: History,
    limits: Limits,
    /// Bytes produced by earlier calls.
    total: u64,
    /// The furthest a backward copy reaches, from the window bits.
    window: usize,
    /// The current meta-block is the stream's last.
    last: bool,
    /// Bytes left in the current meta-block.
    remaining: u32,
    categories: [Category; 3],
    postfix: u32,
    direct: u32,
    /// The context mode of each literal block type.
    modes: Vec<u8>,
    /// The longest run of zeros the context map being read has a symbol
    /// for, as a power of two, and the code of its symbols.
    map_runs: usize,
    map_code: Table,
    /// The last four distances, the latest first.
    distances: [u32; 4],
    /// The last two bytes earlier calls produced, `p1` the most recent.
    p1: u8,
    p2: u8,
    /// The current command's literals left, copy length, and whether its
    /// distance is the last one, implied by its insert-and-copy code.
    insert: u32,
    copy: u32,
    implicit_distance: bool,
    codes: CodeReader,
    word: [u8; dictionary::MAX_TRANSFORMED],
}

impl Brotli {
    /// A decoder of one Brotli stream.
    pub fn new(limits: Limits) -> Self {
        let category = |contexts| Category {
            types: 1,
            type_code: Table::new(),
            count_code: Table::new(),
            current: 0,
            previous: 1,
            left: u32::MAX,
            map: Vec::new(),
            contexts,
            codes: Vec::new(),
        };
        Brotli {
            state: State::WindowBits,
            bits: Bits::default(),
            history: History::new(0),
            limits,
            total: 0,
            window: 0,
            last: false,
            remaining: 0,
            categories: [category(64), category(0), category(4)],
            postfix: 0,
            direct: 0,
            modes: Vec::new(),
            map_runs: 0,
            map_code: Table::new(),
            distances: FIRST_DISTANCES,
            p1: 0,
            p2: 0,
            insert: 0,
            copy: 0,
            implicit_distance: false,
            codes: CodeReader::new(limits.work),
            word: [0; dictionary::MAX_TRANSFORMED],
        }
    }

    /// Decodes from `input` into `output`. Every input byte not reported
    /// consumed must be passed again. Unless the stream is done, a call
    /// that leaves output space unfilled has consumed all its input. After
    /// an error every call returns it again. O(input + output).
    pub fn decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<Progress, Error> {
        let mut input = Input {
            reader: Reader::new(self.bits, input),
            group: 0,
        };
        let mut at = 0;
        let Err(mut stop) = self.run(&mut input, output, &mut at);
        let paused = matches!(stop, Stop::NeedInput | Stop::OutputFull);
        // A later call's copies may reach into this output.
        let kept = (self.history.len() + at).min(self.window);
        if paused && kept > self.limits.window {
            stop = Stop::Failed(Error::LimitExceeded);
        }
        if let Stop::Failed(error) = stop {
            self.state = State::Failed(error);
            return Err(error);
        }
        if paused {
            (self.p1, self.p2) = self.last_two(&output[..at]);
            self.history.append(&output[..at]);
        }
        let consumed;
        (consumed, self.bits) = input.reader.finish(!matches!(stop, Stop::NeedInput));
        self.total += at as u64;
        Ok(Progress {
            consumed,
            produced: at,
            done: !paused,
        })
    }

    /// The last two bytes produced, the most recent first, `written` by this
    /// call. O(1).
    fn last_two(&self, written: &[u8]) -> (u8, u8) {
        match written {
            [] => (self.p1, self.p2),
            [only] => (*only, self.p1),
            [.., second, last] => (*last, *second),
        }
    }

    /// Goes from state to state until it stops. A state that reads more than
    /// one group consumes all but its last itself. O(input + output).
    fn run(
        &mut self,
        input: &mut Input,
        output: &mut [u8],
        at: &mut usize,
    ) -> Result<Infallible, Stop> {
        loop {
            let next = match self.state {
                State::WindowBits => {
                    self.window = (1 << window_bits(input)?) - 16;
                    self.history = History::new(self.window);
                    State::Header
                }
                State::Header if self.last => {
                    input.align("nonzero padding after the last meta-block")?;
                    State::Done
                }
                State::Header => self.header(input, *at)?,
                State::Metadata => {
                    self.remaining -= input.reader.skip_bytes(self.remaining as usize) as u32;
                    if self.remaining > 0 {
                        return Err(Stop::NeedInput);
                    }
                    State::Header
                }
                State::Uncompressed | State::Command if self.remaining == 0 => State::Header,
                State::Word { next, length } if next == length => State::Command,
                State::Uncompressed => {
                    if *at == output.len() {
                        return Err(Stop::OutputFull);
                    }
                    let end = output.len().min(*at + self.remaining as usize);
                    let copied = input.reader.copy_bytes(&mut output[*at..end]);
                    if copied == 0 {
                        return Err(Stop::NeedInput);
                    }
                    *at += copied;
                    self.remaining -= copied as u32;
                    State::Uncompressed
                }
                State::BlockTypes(category) => {
                    let types = count(input)?;
                    let entry = &mut self.categories[category];
                    (entry.types, entry.current, entry.previous) = (types, 0, 1);
                    if types == 1 {
                        entry.left = u32::MAX;
                        after_block_types(category)
                    } else {
                        State::TypeCode(category)
                    }
                }
                State::TypeCode(category) => {
                    let entry = &mut self.categories[category];
                    self.codes
                        .read(input, entry.types + 2, &mut entry.type_code)?;
                    State::CountCode(category)
                }
                State::CountCode(category) => {
                    let code = &mut self.categories[category].count_code;
                    self.codes.read(input, BLOCK_COUNT_BASE.len(), code)?;
                    State::FirstCount(category)
                }
                State::FirstCount(category) => {
                    let entry = &mut self.categories[category];
                    entry.left = entry.block_count(input)?;
                    after_block_types(category)
                }
                State::DistanceParameters => {
                    self.postfix = input.bits(2)?;
                    self.direct = input.bits(4)? << self.postfix;
                    self.modes.clear();
                    let commands = &mut self.categories[COMMAND];
                    commands.codes.resize_with(commands.types, Table::new);
                    State::ContextModes
                }
                State::ContextModes => {
                    if self.modes.len() == self.categories[LITERAL].types {
                        State::Trees(LITERAL)
                    } else {
                        self.modes.push(input.bits(2)? as u8);
                        State::ContextModes
                    }
                }
                State::Trees(category) => {
                    let trees = count(input)?;
                    let entry = &mut self.categories[category];
                    entry.codes.resize_with(trees, Table::new);
                    entry.map.clear();
                    if trees > 1 {
                        self.codes.charge(2 * entry.types * entry.contexts)?;
                        State::MapRuns(category)
                    } else {
                        entry.map.resize(entry.types * entry.contexts, 0);
                        after_map(category)
                    }
                }
                State::MapRuns(category) => {
                    self.map_runs = match input.bits(1)? {
                        0 => 0,
                        _ => input.bits(4)? as usize + 1,
                    };
                    State::MapCode(category)
                }
                State::MapCode(category) => {
                    let alphabet = self.map_runs + self.categories[category].codes.len();
                    self.codes.read(input, alphabet, &mut self.map_code)?;
                    State::Map(category)
                }
                State::Map(category) => {
                    let entry = &mut self.categories[category];
                    let size = entry.types * entry.contexts;
                    while entry.map.len() < size {
                        let symbol = input.symbol(&self.map_code)?;
                        if (1..=self.map_runs).contains(&symbol) {
                            let run = (1 << symbol) + input.bits(symbol as u32)? as usize;
                            if entry.map.len() + run > size {
                                return Err(corrupt("context map run past its end"));
                            }
                            entry.map.resize(entry.map.len() + run, 0);
                        } else {
                            entry.map.push(symbol.saturating_sub(self.map_runs) as u8);
                        }
                        input.consume();
                    }
                    if input.bits(1)? == 1 {
                        inverse_move_to_front(&mut entry.map);
                    }
                    after_map(category)
                }
                State::Codes { category, index } => {
                    let alphabet = match category {
                        LITERAL => 256,
                        COMMAND => 64 * CELLS.len(),
                        _ => 16 + self.direct as usize + (48 << self.postfix),
                    };
                    let codes = &mut self.categories[category].codes;
                    if let Some(code) = codes.get_mut(index) {
                        self.codes.read(input, alphabet, code)?;
                        let index = index + 1;
                        State::Codes { category, index }
                    } else if category == DISTANCE {
                        State::Command
                    } else {
                        let category = category + 1;
                        State::Codes { category, index: 0 }
                    }
                }
                State::Command
                | State::CopyLength { .. }
                | State::Literals
                | State::Distance
                | State::Copy { .. } => self.commands(input, output, at)?,
                State::Word { next, length } => {
                    if *at == output.len() {
                        return Err(Stop::OutputFull);
                    }
                    let copied = (output.len() - *at).min(usize::from(length - next));
                    let word = &self.word[usize::from(next)..][..copied];
                    output[*at..*at + copied].copy_from_slice(word);
                    *at += copied;
                    self.remaining -= copied as u32;
                    let next = next + copied as u8;
                    State::Word { next, length }
                }
                State::Done => return Err(Stop::Done),
                State::Failed(error) => return Err(Stop::Failed(error)),
            };
            input.consume();
            self.state = next;
        }
    }

    /// Carries out commands from the state's step on, up to the meta-block's
    /// end or a dictionary word. The state is saved before each step, so a
    /// pause resumes there. O(input + output).
    fn commands(
        &mut self,
        input: &mut Input,
        output: &mut [u8],
        at: &mut usize,
    ) -> Result<State, Stop> {
        while self.remaining > 0 {
            if let State::Command = self.state {
                let commands = &mut self.categories[COMMAND];
                if commands.left == 0 {
                    commands.switch(input)?;
                }
                let symbol = input.symbol(&commands.codes[commands.current])?;
                let (insert_cell, copy_cell) = CELLS[symbol >> 6];
                let insert_code = insert_cell + (symbol >> 3 & 7);
                self.insert = INSERT_BASE[insert_code] + input.bits(INSERT_EXTRA[insert_code])?;
                self.implicit_distance = symbol < 128;
                commands.left -= 1;
                if self.insert > self.remaining {
                    return Err(corrupt("more literals than the meta-block holds"));
                }
                if input.group == 0 {
                    self.codes.charge(FREE_COMMAND_WORK)?;
                }
                input.consume();
                let code = copy_cell + (symbol & 7);
                self.state = State::CopyLength { code };
            }
            if let State::CopyLength { code } = self.state {
                self.copy = COPY_BASE[code] + input.bits(COPY_EXTRA[code])?;
                input.consume();
                self.state = State::Literals;
            }
            if let State::Literals = self.state {
                if self.insert > 0 {
                    self.literals(input, output, at)?;
                }
                if self.remaining == 0 {
                    // The copy length of the meta-block's last command is
                    // ignored.
                    break;
                }
                self.state = State::Distance;
            }
            if let State::Distance = self.state {
                let (distance, new) = if self.implicit_distance {
                    (self.distances[0], false)
                } else {
                    let distances = &mut self.categories[DISTANCE];
                    if distances.left == 0 {
                        distances.switch(input)?;
                    }
                    let context = self.copy.min(5) as usize - 2;
                    let code = input.symbol(distances.code(context))? as u32;
                    let distance = self.distance(code, input)?;
                    self.categories[DISTANCE].left -= 1;
                    (distance, code != 0)
                };
                input.consume();
                self.state = self.resolve(distance, new, *at)?;
            }
            let State::Copy { length, distance } = self.state else {
                return Ok(self.state);
            };
            let (back, most) = (distance as usize, length as usize);
            let copied = copy_match(output, *at, &self.history, back, most) as u32;
            *at += copied as usize;
            self.remaining -= copied;
            if copied < length {
                let length = length - copied;
                self.state = State::Copy { length, distance };
                return Err(Stop::OutputFull);
            }
            self.state = State::Command;
        }
        Ok(State::Header)
    }

    /// Reads a meta-block header (section 9.2) as one group of at most 31
    /// bits, `at` bytes into this call's output. O(1).
    fn header(&mut self, input: &mut Input, at: usize) -> Result<State, Stop> {
        let last = input.bits(1)? == 1;
        if last && input.bits(1)? == 1 {
            self.last = true;
            return Ok(State::Header);
        }
        let nibbles = input.bits(2)? + 4;
        if nibbles == 7 {
            let fields = input.bits(3)?;
            if fields & 1 != 0 {
                return Err(corrupt("reserved meta-block bit set"));
            }
            let bytes = fields >> 1;
            let length = input.bits(8 * bytes)?;
            self.last = last;
            if bytes > 1 && length >> (8 * (bytes - 1)) == 0 {
                return Err(corrupt("metadata length with a zero last byte"));
            }
            input.align("nonzero padding before metadata")?;
            self.remaining = if bytes == 0 { 0 } else { length + 1 };
            return Ok(State::Metadata);
        }
        let length = input.bits(4 * nibbles)?;
        if nibbles > 4 && length >> (4 * (nibbles - 1)) == 0 {
            return Err(corrupt("meta-block length with a zero last nibble"));
        }
        let uncompressed = !last && input.bits(1)? == 1;
        self.last = last;
        self.remaining = length + 1;
        if self.total + (at + self.remaining as usize) as u64 > self.limits.output {
            return Err(Stop::Failed(Error::LimitExceeded));
        }
        if uncompressed {
            input.align("nonzero padding before uncompressed data")?;
            return Ok(State::Uncompressed);
        }
        Ok(State::BlockTypes(LITERAL))
    }

    /// Inserts the command's literals as far as input and output allow.
    /// O(literals).
    fn literals(
        &mut self,
        input: &mut Input,
        output: &mut [u8],
        at: &mut usize,
    ) -> Result<(), Stop> {
        let (mut p1, mut p2) = self.last_two(&output[..*at]);
        let literals = &mut self.categories[LITERAL];
        if let ([code], 1) = (&literals.codes[..], literals.types)
            && let Some(literal) = code.only()
        {
            let run = (self.insert as usize).min(output.len() - *at);
            output[*at..][..run].fill(literal as u8);
            *at += run;
            self.insert -= run as u32;
            self.remaining -= run as u32;
            let done = self.insert == 0;
            return if done { Ok(()) } else { Err(Stop::OutputFull) };
        }
        while self.insert > 0 {
            if *at == output.len() {
                return Err(Stop::OutputFull);
            }
            if literals.left == 0 {
                literals.switch(input)?;
            }
            let context = literal_context(self.modes[literals.current], p1, p2);
            let literal = input.symbol(literals.code(context))? as u8;
            if input.group == 0 {
                self.codes.charge(1)?;
            }
            input.consume();
            literals.left -= 1;
            output[*at] = literal;
            *at += 1;
            (p2, p1) = (p1, literal);
            self.insert -= 1;
            self.remaining -= 1;
        }
        Ok(())
    }

    /// Reads the extra bits of the distance code `code` and gives the
    /// distance they stand for together (section 4). O(1).
    fn distance(&self, code: u32, input: &mut Input) -> Result<u32, Stop> {
        if code < 16 {
            let distance = short_distance(&self.distances, code);
            return distance.ok_or(corrupt("distance short code below 1"));
        }
        let Some(code) = code.checked_sub(16 + self.direct) else {
            return Ok(code - 15);
        };
        let bits = 1 + (code >> (self.postfix + 1));
        let offset = ((2 + (code >> self.postfix & 1)) << bits) - 4 + input.bits(bits)?;
        let low = code & ((1 << self.postfix) - 1);
        Ok((offset << self.postfix) + low + self.direct + 1)
    }

    /// Starts the copy a distance stands for, `at` bytes into this call's
    /// output: a backward copy, which joins the last distances when an
    /// explicit code other than 0 gave it, or past the furthest a copy can
    /// reach, a static dictionary word. O(1).
    fn resolve(&mut self, distance: u32, push: bool, at: usize) -> Result<State, Stop> {
        let reach = (self.total + at as u64).min(self.window as u64);
        let length = self.copy;
        let Some(word) = u64::from(distance).checked_sub(reach + 1) else {
            if push {
                self.distances.rotate_right(1);
                self.distances[0] = distance;
            }
            if length > self.remaining {
                return Err(corrupt("copy past the meta-block's end"));
            }
            return Ok(State::Copy { length, distance });
        };
        let length = length as usize;
        if !(dictionary::MIN_LENGTH..=dictionary::MAX_LENGTH).contains(&length) {
            return Err(corrupt("dictionary word length out of range"));
        }
        let word = u32::try_from(word).ok();
        let length = word.and_then(|word| dictionary::word(length, word, &mut self.word));
        let length = length.ok_or(corrupt("dictionary transform out of range"))?;
        if length as u32 > self.remaining {
            return Err(corrupt("dictionary word past the meta-block's end"));
        }
        let length = length as u8;
        Ok(State::Word { next: 0, length })
    }
}

impl Category {
    /// The prefix code of the current block's symbols under `context`. O(1).
    #[inline]
    fn code(&self, context: usize) -> &Table {
        &self.codes[usize::from(self.map[self.contexts * self.current + context])]
    }

    /// Reads a block-switch command, due when the current block has run out:
    /// a block type code and a block count, one group, which it consumes.
    /// O(1).
    fn switch(&mut self, input: &mut Input) -> Result<(), Stop> {
        let symbol = input.symbol(&self.type_code)?;
        self.left = self.block_count(input)?;
        input.consume();
        let next = match symbol {
            0 => self.previous,
            1 => (self.current + 1) % self.types,
            symbol => symbol - 2,
        };
        (self.previous, self.current) = (self.current, next);
        Ok(())
    }

    /// Reads a block count with its extra bits. O(1).
    fn block_count(&self, input: &mut Input) -> Result<u32, Stop> {
        let symbol = input.symbol(&self.count_code)?;
        Ok(BLOCK_COUNT_BASE[symbol] + input.bits(BLOCK_COUNT_EXTRA[symbol])?)
    }
}

/// The state after `category`'s block types are read.
fn after_block_types(category: usize) -> State {
    if category < DISTANCE {
        State::BlockTypes(category + 1)
    } else {
        State::DistanceParameters
    }
}

/// The state after `category`'s context map is read.
fn after_map(category: usize) -> State {
    if category == LITERAL {
        State::Trees(DISTANCE)
    } else {
        State::Codes {
            category: LITERAL,
            index: 0,
        }
    }
}

/// The distance that the short code `code` < 16 gives after the last four
/// distances, the latest first, unless it is below 1 (section 4). O(1).
#[inline]
fn short_distance(last: &[u32; 4], code: u32) -> Option<u32> {
    const NEAR: [i32; 6] = [-1, 1, -2, 2, -3, 3];
    if code < 4 {
        return Some(last[code as usize]);
    }
    let near = code as usize - 4;
    let distance = last[near / 6].checked_add_signed(NEAR[near % 6]);
    distance.filter(|&distance| distance > 0)
}

/// Reads section 9.1's window bits, 10 to 24. O(1).
fn window_bits(input: &mut Input) -> Result<u32, Stop> {
    if input.bits(1)? == 0 {
        return Ok(16);
    }
    match input.bits(3)? {
        0 => match input.bits(3)? {
            0 => Ok(17),
            1 => Err(corrupt("invalid window bits")),
            n => Ok(8 + n),
        },
        n => Ok(17 + n),
    }
}

/// Reads section 9.2's 1-to-11-bit count of block types or trees, 1 to 256.
/// O(1).
fn count(input: &mut Input) -> Result<usize, Stop> {
    if input.bits(1)? == 0 {
        return Ok(1);
    }
    let bits = input.bits(3)?;
    Ok((1 << bits) + 1 + input.bits(bits)? as usize)
}

/// Section 7.3's inverse move-to-front transform. O(n × 256) for n values.
fn inverse_move_to_front(values: &mut [u8]) {
    let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
    for value in values {
        let index = *value as usize;
        let symbol = order[index];
        *value = symbol;
        order.copy_within(0..index, 1);
        order[0] = symbol;
    }
}

impl CodeReader {
    /// A reader of codes that take at most `work` units.
    fn new(work: u64) -> Self {
        CodeReader {
            stage: CodeStage::Start,
            code: Table::new(),
            work,
            lengths: Vec::new(),
            filled: 0,
        }
    }

    /// Takes `units` of work, unless they pass the limit. O(1).
    fn charge(&mut self, units: usize) -> Result<(), Stop> {
        let left = self.work.checked_sub(units as u64);
        self.work = left.ok_or(Stop::Failed(Error::LimitExceeded))?;
        Ok(())
    }

    /// Continues reading a code over `alphabet` symbols into `table`, up to
    /// its last group. O(alphabet) per code.
    fn read(&mut self, input: &mut Input, alphabet: usize, table: &mut Table) -> Result<(), Stop> {
        if self.stage == CodeStage::Start {
            // 1 marks a simple code; 0, 2, or 3 is how many leading lengths
            // of the code length code are 0 and left out.
            let skipped = input.bits(2)? as usize;
            if skipped == 1 {
                return self.simple(input, alphabet, table);
            }
            self.charge(CODE_WORK + alphabet)?;
            input.consume();
            build(&mut self.code, &FIXED_CODE_LENGTHS);
            self.lengths.clear();
            self.lengths.resize(skipped, 0);
            self.filled = 0;
            self.stage = CodeStage::LengthCode;
        }
        if self.stage == CodeStage::LengthCode {
            self.read_lengths(input, CODE_LENGTH_ORDER.len())?;
            let mut lengths = [0; CODE_LENGTH_ORDER.len()];
            for (&symbol, &length) in CODE_LENGTH_ORDER.iter().zip(&self.lengths) {
                lengths[symbol] = length;
            }
            let mut used = (0..).zip(lengths).filter(|&(_, length)| length > 0);
            if let (Some((only, _)), None) = (used.next(), used.next()) {
                self.code.single(only);
            } else if self.filled != CODE_SPACE {
                return Err(corrupt("code length code does not fill its space"));
            } else {
                build(&mut self.code, &lengths);
            }
            self.lengths.clear();
            self.filled = 0;
            self.stage = CodeStage::Lengths;
        }
        self.read_lengths(input, alphabet)?;
        if self.filled != CODE_SPACE {
            return Err(corrupt("code does not fill its space"));
        }
        build(table, &self.lengths);
        self.stage = CodeStage::Start;
        Ok(())
    }

    /// Continues reading code lengths up to the end of their sequence, where
    /// they fill the code space or are `count`. O(count) for a whole
    /// sequence.
    fn read_lengths(&mut self, input: &mut Input, count: usize) -> Result<(), Stop> {
        while self.filled < CODE_SPACE && self.lengths.len() < count {
            let symbol = input.symbol(&self.code)?;
            if symbol < 16 {
                self.lengths.push(symbol as u8);
                self.filled += share(symbol as u8);
            } else {
                self.repeat(input, symbol, count)?;
            }
            input.consume();
        }
        Ok(())
    }

    /// Reads on in a run of the repeat code `symbol`, 16 or 17, after the
    /// first of them. The sixth in a row at the latest passes the largest
    /// alphabet, so a run is one group of at most 42 bits. O(count) for all
    /// runs of a sequence: only the first 16 after a length of 0 looks past
    /// it.
    fn repeat(&mut self, input: &mut Input, symbol: usize, count: usize) -> Result<(), Stop> {
        // 16 repeats the last length but 0, or 8 when there is none.
        let length = match symbol {
            16 => *self.lengths.iter().rfind(|&&n| n > 0).unwrap_or(&8),
            _ => 0,
        };
        let extra_bits = symbol as u32 - 14;
        // From 2, section 3.5's rule for a later code gives the first's count.
        let mut run = 2;
        loop {
            run = ((run - 2) << extra_bits) + 3 + input.bits(extra_bits)? as usize;
            let end = self.lengths.len() + run;
            let filled = self.filled + run * share(length);
            if end > count {
                return Err(corrupt("code length repeated past the alphabet"));
            }
            // Where the sequence ends, the bits after it are not its own.
            let read = input.group;
            if end == count || filled >= CODE_SPACE || input.symbol(&self.code)? != symbol {
                input.group = read;
                self.lengths.resize(end, length);
                self.filled = filled;
                return Ok(());
            }
        }
    }

    /// Reads on in section 3.4's simple code, a group of at most 45 bits,
    /// after its first two. O(alphabet).
    fn simple(
        &mut self,
        input: &mut Input,
        alphabet: usize,
        table: &mut Table,
    ) -> Result<(), Stop> {
        let last = input.bits(2)? as usize;
        let mut symbols = [0; 4];
        for symbol in &mut symbols[..=last] {
            *symbol = input.bits(alphabet.next_power_of_two().ilog2())? as usize;
        }
        let lengths: &[u8] = match last {
            0 => &[1],
            1 => &[1, 1],
            2 => &[1, 2, 2],
            _ if input.bits(1)? == 1 => &[1, 2, 3, 3],
            _ => &[2, 2, 2, 2],
        };
        self.charge(CODE_WORK + alphabet)?;
        self.lengths.clear();
        self.lengths.resize(alphabet, 0);
        for (&symbol, &length) in symbols.iter().zip(lengths) {
            match self.lengths.get_mut(symbol) {
                Some(unused @ 0) => *unused = length,
                Some(_) => return Err(corrupt("simple code repeats a symbol")),
                None => return Err(corrupt("simple code symbol past the alphabet")),
            }
        }
        if last == 0 {
            table.single(symbols[0] as u16);
        } else {
            build(table, &self.lengths);
        }
        Ok(())
    }
}

/// What a code of `length` bits takes of `CODE_SPACE`. The length 0, which
/// is no code, takes none of it rather than all.
fn share(length: u8) -> usize {
    (CODE_SPACE >> length) % CODE_SPACE
}

/// Rebuilds `table` from code lengths that fill the code space. O(n) for n
/// lengths.
fn build(table: &mut Table, lengths: &[u8]) {
    let fill = table.build(lengths, ROOT_BITS);
    debug_assert_eq!(fill.ok(), Some(Fill::Complete));
}
