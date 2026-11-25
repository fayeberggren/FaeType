//! Brotli (RFC 7932).
//!
//! The decoder is a state machine like [`Inflate`](super::Inflate)'s: each
//! state reads one group of at most 56 bits, a block-switch command, an
//! insert-and-copy length with its insert extra bits, a literal, a distance
//! with its extra bits, a step of a prefix code or context map, and
//! consumes it only once all of it is buffered, so a call can stop at any
//! input byte. Prefix codes decode through tables with an 8-bit primary
//! level, as the reference decoder's are; matches copy within the output
//! and reach into the saved history only for output of earlier calls.

mod dictionary;
#[cfg(test)]
mod tests;

use super::bits::{Bits, Reader};
use super::huffman::{Fill, Table};
use super::window::{History, copy_match};
use super::{Error, Limits, Progress};

/// The primary table width.
const ROOT_BITS: u32 = 8;

/// Section 3.5: the order code length code lengths come in.
const CODE_LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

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

/// The literal, insert-and-copy, and distance block categories.
const LITERAL: usize = 0;
const COMMAND: usize = 1;
const DISTANCE: usize = 2;

/// A block category's types, codes, and current block.
struct Category {
    types: u32,
    type_code: Table,
    count_code: Table,
    current: u32,
    previous: u32,
    /// Symbols left in the current block; with one type, never zero.
    left: u32,
}

/// How far reading one prefix code has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodeStage {
    Start,
    /// A simple code of `count` symbols, `read` read so far.
    Simple {
        count: u8,
        read: u8,
    },
    TreeSelect,
    /// The code length code's lengths, at this index of the order.
    CodeLengths {
        index: u8,
        space: i32,
        codes: u8,
    },
    /// The symbols' code lengths.
    Lengths {
        symbol: u16,
        space: i32,
        previous: u8,
        repeat: u32,
        repeat_length: u8,
    },
}

/// Reads one prefix code (section 3) over an alphabet into a table.
struct CodeReader {
    alphabet: usize,
    stage: CodeStage,
    symbols: [u16; 4],
    code_lengths: [u8; 18],
    code_length_code: Table,
    lengths: [u8; 704],
}

/// How far reading a context map has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapStage {
    RunLengthMax,
    Code,
    Values(usize),
    InverseMoveToFront,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    WindowBits,
    Header,
    Metadata(u32),
    Uncompressed,
    BlockTypes(usize),
    TypeCode(usize),
    CountCode(usize),
    FirstCount(usize),
    DistanceParameters,
    ContextModes(usize),
    LiteralTrees,
    LiteralMap(MapStage),
    DistanceTrees,
    DistanceMap(MapStage),
    /// Reading the prefix codes of group 0 (literals), 1 (insert-and-copy
    /// lengths), or 2 (distances), at this one.
    Codes {
        group: usize,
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
    MetablockDone,
    Done,
    Failed(Error),
}

/// Why a call stopped.
enum Stop {
    NeedInput,
    OutputFull,
    Done,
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
    modes: Vec<u8>,
    literal_trees: usize,
    distance_trees: usize,
    literal_map: Vec<u8>,
    distance_map: Vec<u8>,
    map_trees: usize,
    map_run_length_max: u32,
    map_code: Table,
    codes: [Vec<Table>; 3],
    /// The last four distances, the latest at `distance_index - 1`.
    distances: [u32; 4],
    distance_index: usize,
    /// The last two bytes produced, `p1` the most recent.
    p1: u8,
    p2: u8,
    /// The current command's literals left, copy length, and whether its
    /// distance is the last one, implied by its insert-and-copy code.
    insert: u32,
    copy: u32,
    implicit_distance: bool,
    reader: CodeReader,
    word: [u8; dictionary::MAX_TRANSFORMED],
}

impl Brotli {
    /// A decoder of one Brotli stream.
    pub fn new(limits: Limits) -> Self {
        let category = || Category {
            types: 1,
            type_code: Table::new(),
            count_code: Table::new(),
            current: 0,
            previous: 1,
            left: u32::MAX,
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
            categories: [category(), category(), category()],
            postfix: 0,
            direct: 0,
            modes: Vec::new(),
            literal_trees: 1,
            distance_trees: 1,
            literal_map: Vec::new(),
            distance_map: Vec::new(),
            map_trees: 0,
            map_run_length_max: 0,
            map_code: Table::new(),
            codes: [Vec::new(), Vec::new(), Vec::new()],
            distances: [16, 15, 11, 4],
            distance_index: 4,
            p1: 0,
            p2: 0,
            insert: 0,
            copy: 0,
            implicit_distance: false,
            reader: CodeReader::new(),
            word: [0; dictionary::MAX_TRANSFORMED],
        }
    }

    /// Decodes from `input` into `output`. Every input byte not reported
    /// consumed must be passed again. Unless the stream is done, a call
    /// that leaves output space unfilled has consumed all its input. After
    /// an error every call returns it again. O(input + output).
    pub fn decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<Progress, Error> {
        if let State::Failed(error) = self.state {
            return Err(error);
        }
        let mut reader = Reader::new(self.bits, input);
        let mut at = 0;
        let result = self.run(&mut reader, output, &mut at);
        match result {
            Ok(stop) => {
                let (consumed, bits) = reader.finish(!matches!(stop, Stop::NeedInput));
                self.bits = bits;
                if !matches!(stop, Stop::Done) {
                    // A later call's copies may reach into this output.
                    if (self.history.len() + at).min(self.window) > self.limits.window {
                        self.state = State::Failed(Error::LimitExceeded);
                        return Err(Error::LimitExceeded);
                    }
                    self.history.append(&output[..at]);
                }
                self.total += at as u64;
                Ok(Progress {
                    consumed,
                    produced: at,
                    done: matches!(stop, Stop::Done),
                })
            }
            Err(error) => {
                self.state = State::Failed(error);
                Err(error)
            }
        }
    }

    /// Takes the last two of `written`, the bytes just produced, as the
    /// literal context.
    fn shift_in(&mut self, written: &[u8]) {
        match written {
            [] => {}
            [only] => (self.p2, self.p1) = (self.p1, *only),
            [.., second, last] => (self.p2, self.p1) = (*second, *last),
        }
    }

    /// The state after the meta-block's bytes run out or more remain.
    fn after_output(&self) -> State {
        if self.remaining == 0 {
            State::MetablockDone
        } else {
            State::Command
        }
    }

    /// Runs the state machine until it stops. O(input + output).
    fn run(&mut self, r: &mut Reader, output: &mut [u8], at: &mut usize) -> Result<Stop, Error> {
        loop {
            match self.state {
                State::WindowBits => {
                    let Some(bits) = window_bits(r)? else {
                        return Ok(Stop::NeedInput);
                    };
                    self.window = (1 << bits) - 16;
                    self.history = History::new(self.window);
                    self.state = State::Header;
                }
                State::Header => {
                    if !self.header(r, *at)? {
                        return Ok(Stop::NeedInput);
                    }
                }
                State::Metadata(left) => {
                    let skipped = r.skip_bytes(left as usize) as u32;
                    if skipped < left {
                        self.state = State::Metadata(left - skipped);
                        return Ok(Stop::NeedInput);
                    }
                    self.state = State::MetablockDone;
                }
                State::Uncompressed => {
                    if *at == output.len() {
                        return Ok(Stop::OutputFull);
                    }
                    let end = output.len().min(*at + self.remaining as usize);
                    let copied = r.copy_bytes(&mut output[*at..end]);
                    self.shift_in(&output[*at..*at + copied]);
                    *at += copied;
                    self.remaining -= copied as u32;
                    if self.remaining == 0 {
                        self.state = State::MetablockDone;
                    } else if copied == 0 {
                        return Ok(Stop::NeedInput);
                    }
                }
                State::BlockTypes(category) => {
                    let Some(types) = varlen(r) else {
                        return Ok(Stop::NeedInput);
                    };
                    let entry = &mut self.categories[category];
                    (entry.types, entry.current, entry.previous) = (types, 0, 1);
                    if types == 1 {
                        entry.left = u32::MAX;
                        self.state = next_category(category);
                    } else {
                        self.reader.start(types as usize + 2);
                        self.state = State::TypeCode(category);
                    }
                }
                State::TypeCode(category) => {
                    if !self
                        .reader
                        .read(r, &mut self.categories[category].type_code)?
                    {
                        return Ok(Stop::NeedInput);
                    }
                    self.reader.start(26);
                    self.state = State::CountCode(category);
                }
                State::CountCode(category) => {
                    if !self
                        .reader
                        .read(r, &mut self.categories[category].count_code)?
                    {
                        return Ok(Stop::NeedInput);
                    }
                    self.state = State::FirstCount(category);
                }
                State::FirstCount(category) => {
                    let entry = &mut self.categories[category];
                    let Some((count, used)) = block_count(&entry.count_code, r, 0)? else {
                        return Ok(Stop::NeedInput);
                    };
                    r.consume(used);
                    entry.left = count;
                    self.state = next_category(category);
                }
                State::DistanceParameters => {
                    let Some(bits) = r.take(6) else {
                        return Ok(Stop::NeedInput);
                    };
                    self.postfix = bits & 3;
                    self.direct = (bits >> 2) << self.postfix;
                    self.modes.clear();
                    self.state = State::ContextModes(0);
                }
                State::ContextModes(index) => {
                    if index == self.categories[LITERAL].types as usize {
                        self.state = State::LiteralTrees;
                        continue;
                    }
                    let Some(mode) = r.take(2) else {
                        return Ok(Stop::NeedInput);
                    };
                    self.modes.push(mode as u8);
                    self.state = State::ContextModes(index + 1);
                }
                State::LiteralTrees | State::DistanceTrees => {
                    let Some(trees) = varlen(r) else {
                        return Ok(Stop::NeedInput);
                    };
                    let literal = self.state == State::LiteralTrees;
                    let (category, contexts) = if literal {
                        (LITERAL, 64)
                    } else {
                        (DISTANCE, 4)
                    };
                    let map = if literal {
                        &mut self.literal_map
                    } else {
                        &mut self.distance_map
                    };
                    map.clear();
                    map.resize(contexts * self.categories[category].types as usize, 0);
                    if literal {
                        self.literal_trees = trees as usize;
                    } else {
                        self.distance_trees = trees as usize;
                    }
                    self.map_trees = trees as usize;
                    match (literal, trees >= 2) {
                        (true, true) => self.state = State::LiteralMap(MapStage::RunLengthMax),
                        (true, false) => self.state = State::DistanceTrees,
                        (false, true) => self.state = State::DistanceMap(MapStage::RunLengthMax),
                        (false, false) => self.enter_codes(0, 0),
                    }
                }
                State::LiteralMap(stage) | State::DistanceMap(stage) => {
                    let literal = matches!(self.state, State::LiteralMap(_));
                    match self.context_map(r, literal, stage)? {
                        Some(stage) => {
                            self.state = if literal {
                                State::LiteralMap(stage)
                            } else {
                                State::DistanceMap(stage)
                            };
                            return Ok(Stop::NeedInput);
                        }
                        None if literal => self.state = State::DistanceTrees,
                        None => self.enter_codes(0, 0),
                    }
                }
                State::Codes { group, index } => {
                    if !self.reader.read(r, &mut self.codes[group][index])? {
                        return Ok(Stop::NeedInput);
                    }
                    self.enter_codes(group, index + 1);
                }
                State::Command => {
                    if !self.switch_if_due(COMMAND, r)? {
                        return Ok(Stop::NeedInput);
                    }
                    let tree = &self.codes[1][self.categories[COMMAND].current as usize];
                    let Some((symbol, used)) = decode(tree, r, 0)? else {
                        return Ok(Stop::NeedInput);
                    };
                    let (insert_cell, copy_cell) = CELLS[symbol as usize >> 6];
                    let insert_code = insert_cell + (symbol as usize >> 3 & 7);
                    let copy_code = copy_cell + (symbol as usize & 7);
                    let Some(extra) = r.bits_at(used, INSERT_EXTRA[insert_code]) else {
                        return Ok(Stop::NeedInput);
                    };
                    r.consume(used + INSERT_EXTRA[insert_code]);
                    self.categories[COMMAND].left -= 1;
                    self.insert = INSERT_BASE[insert_code] + extra;
                    self.implicit_distance = symbol < 128;
                    if self.insert > self.remaining {
                        return Err(Error::Corrupt("more literals than the meta-block holds"));
                    }
                    self.state = State::CopyLength { code: copy_code };
                }
                State::CopyLength { code } => {
                    let Some(extra) = r.take(COPY_EXTRA[code]) else {
                        return Ok(Stop::NeedInput);
                    };
                    self.copy = COPY_BASE[code] + extra;
                    self.state = State::Literals;
                }
                State::Literals => {
                    if let Some(stop) = self.literals(r, output, at)? {
                        return Ok(stop);
                    }
                    if self.remaining == 0 {
                        // The copy length of the meta-block's last command is
                        // ignored.
                        self.state = State::MetablockDone;
                    } else if self.implicit_distance {
                        let last = self.distances[(self.distance_index + 3) & 3];
                        self.resolve(last, false, *at)?;
                    } else {
                        self.state = State::Distance;
                    }
                }
                State::Distance => {
                    if !self.switch_if_due(DISTANCE, r)? {
                        return Ok(Stop::NeedInput);
                    }
                    let context = (self.copy.min(5) - 2) as usize;
                    let category = &self.categories[DISTANCE];
                    let tree = self.distance_map[4 * category.current as usize + context] as usize;
                    let Some((code, used)) = decode(&self.codes[2][tree], r, 0)? else {
                        return Ok(Stop::NeedInput);
                    };
                    let code = u32::from(code);
                    let extra_bits = if code < 16 + self.direct {
                        0
                    } else {
                        1 + ((code - self.direct - 16) >> (self.postfix + 1))
                    };
                    let Some(extra) = r.bits_at(used, extra_bits) else {
                        return Ok(Stop::NeedInput);
                    };
                    r.consume(used + extra_bits);
                    self.categories[DISTANCE].left -= 1;
                    let distance = self.distance(code, extra)?;
                    self.resolve(distance, code != 0, *at)?;
                }
                State::Copy { length, distance } => {
                    if *at == output.len() {
                        return Ok(Stop::OutputFull);
                    }
                    let copied = copy_match(
                        output,
                        *at,
                        &self.history,
                        distance as usize,
                        length as usize,
                    );
                    self.shift_in(&output[*at..*at + copied]);
                    *at += copied;
                    self.remaining -= copied as u32;
                    let left = length - copied as u32;
                    self.state = if left > 0 {
                        State::Copy {
                            length: left,
                            distance,
                        }
                    } else {
                        self.after_output()
                    };
                }
                State::Word { next, length } => {
                    if next == length {
                        self.state = self.after_output();
                        continue;
                    }
                    if *at == output.len() {
                        return Ok(Stop::OutputFull);
                    }
                    let n = (output.len() - *at).min((length - next) as usize);
                    output[*at..*at + n]
                        .copy_from_slice(&self.word[next as usize..next as usize + n]);
                    self.shift_in(&output[*at..*at + n]);
                    *at += n;
                    self.remaining -= n as u32;
                    self.state = State::Word {
                        next: next + n as u8,
                        length,
                    };
                }
                State::MetablockDone => {
                    if !self.last {
                        self.state = State::Header;
                        continue;
                    }
                    if r.align() != 0 {
                        return Err(Error::Corrupt("nonzero padding after the last meta-block"));
                    }
                    self.state = State::Done;
                }
                State::Done => return Ok(Stop::Done),
                State::Failed(error) => return Err(error),
            }
        }
    }

    /// Moves on to reading prefix code `index` of `group`, 0 for literals,
    /// 1 for insert-and-copy lengths, and 2 for distances, past groups
    /// that are complete, or to the commands after the last. O(codes).
    fn enter_codes(&mut self, mut group: usize, mut index: usize) {
        loop {
            let count = match group {
                0 => self.literal_trees,
                1 => self.categories[COMMAND].types as usize,
                _ => self.distance_trees,
            };
            if index == 0 {
                self.codes[group].truncate(count);
                self.codes[group].resize_with(count, Table::new);
            }
            if index < count {
                let alphabet = match group {
                    0 => 256,
                    1 => 704,
                    _ => 16 + self.direct as usize + (48 << self.postfix),
                };
                self.reader.start(alphabet);
                self.state = State::Codes { group, index };
                return;
            }
            if group == 2 {
                self.state = State::Command;
                return;
            }
            (group, index) = (group + 1, 0);
        }
    }

    /// Reads a meta-block header (section 9.2) as one group of at most 31
    /// bits, `at` bytes into this call's output; false when the input ends
    /// first. O(1).
    fn header(&mut self, r: &mut Reader, at: usize) -> Result<bool, Error> {
        let Some(last) = r.bits_at(0, 1) else {
            return Ok(false);
        };
        let mut used = 1;
        if last == 1 {
            let Some(empty) = r.bits_at(1, 1) else {
                return Ok(false);
            };
            used = 2;
            if empty == 1 {
                r.consume(used);
                (self.last, self.remaining) = (true, 0);
                self.state = State::MetablockDone;
                return Ok(true);
            }
        }
        let Some(nibbles) = r.bits_at(used, 2) else {
            return Ok(false);
        };
        used += 2;
        if nibbles == 3 {
            // A metadata block.
            let Some(fields) = r.bits_at(used, 3) else {
                return Ok(false);
            };
            used += 3;
            if fields & 1 != 0 {
                return Err(Error::Corrupt("reserved meta-block bit set"));
            }
            let bytes = fields >> 1;
            let Some(length) = r.bits_at(used, 8 * bytes) else {
                return Ok(false);
            };
            used += 8 * bytes;
            if bytes > 1 && length >> (8 * (bytes - 1)) == 0 {
                return Err(Error::Corrupt("metadata length with a zero last byte"));
            }
            r.consume(used);
            if r.align() != 0 {
                return Err(Error::Corrupt("nonzero padding before metadata"));
            }
            self.last = last == 1;
            self.state = State::Metadata(if bytes == 0 { 0 } else { length + 1 });
            return Ok(true);
        }
        let nibbles = nibbles + 4;
        let Some(length) = r.bits_at(used, 4 * nibbles) else {
            return Ok(false);
        };
        used += 4 * nibbles;
        if nibbles > 4 && length >> (4 * (nibbles - 1)) == 0 {
            return Err(Error::Corrupt("meta-block length with a zero last nibble"));
        }
        let uncompressed = if last == 0 {
            let Some(bit) = r.bits_at(used, 1) else {
                return Ok(false);
            };
            used += 1;
            bit == 1
        } else {
            false
        };
        r.consume(used);
        self.last = last == 1;
        self.remaining = length + 1;
        if self.total + (at + self.remaining as usize) as u64 > self.limits.output {
            return Err(Error::LimitExceeded);
        }
        self.state = if uncompressed {
            if r.align() != 0 {
                return Err(Error::Corrupt("nonzero padding before uncompressed data"));
            }
            State::Uncompressed
        } else {
            State::BlockTypes(LITERAL)
        };
        Ok(true)
    }

    /// Reads a block-switch command for `category` when its block has run
    /// out: a block type code and a block count, consumed together. False
    /// when the input ends first. O(1).
    fn switch_if_due(&mut self, category: usize, r: &mut Reader) -> Result<bool, Error> {
        let entry = &mut self.categories[category];
        if entry.left > 0 {
            return Ok(true);
        }
        let Some((symbol, used)) = decode(&entry.type_code, r, 0)? else {
            return Ok(false);
        };
        let Some((count, more)) = block_count(&entry.count_code, r, used)? else {
            return Ok(false);
        };
        r.consume(used + more);
        let next = match symbol {
            0 => entry.previous,
            1 => (entry.current + 1) % entry.types,
            symbol => u32::from(symbol) - 2,
        };
        (entry.previous, entry.current, entry.left) = (entry.current, next, count);
        Ok(true)
    }

    /// Inserts the command's literals as far as input and output allow;
    /// `Some` when the call must stop. O(literals).
    fn literals(
        &mut self,
        r: &mut Reader,
        output: &mut [u8],
        at: &mut usize,
    ) -> Result<Option<Stop>, Error> {
        while self.insert > 0 {
            if *at == output.len() {
                return Ok(Some(Stop::OutputFull));
            }
            if !self.switch_if_due(LITERAL, r)? {
                return Ok(Some(Stop::NeedInput));
            }
            let block = self.categories[LITERAL].current as usize;
            let context = literal_context(self.modes[block], self.p1, self.p2);
            let tree = self.literal_map[64 * block + context] as usize;
            let Some((literal, used)) = decode(&self.codes[0][tree], r, 0)? else {
                return Ok(Some(Stop::NeedInput));
            };
            r.consume(used);
            self.categories[LITERAL].left -= 1;
            let literal = literal as u8;
            output[*at] = literal;
            *at += 1;
            (self.p2, self.p1) = (self.p1, literal);
            self.insert -= 1;
            self.remaining -= 1;
        }
        Ok(None)
    }

    /// The distance a distance code and its extra bits stand for (section
    /// 4). O(1).
    fn distance(&self, code: u32, extra: u32) -> Result<u32, Error> {
        let back = |n: usize| self.distances[(self.distance_index + 4 - n) & 3];
        if code < 16 {
            const DELTA: [i64; 6] = [-1, 1, -2, 2, -3, 3];
            let distance = match code {
                0..=3 => i64::from(back(code as usize + 1)),
                4..=9 => i64::from(back(1)) + DELTA[code as usize - 4],
                _ => i64::from(back(2)) + DELTA[code as usize - 10],
            };
            if distance <= 0 {
                return Err(Error::Corrupt("distance short code below 1"));
            }
            return Ok(distance as u32);
        }
        if code < 16 + self.direct {
            return Ok(code - 15);
        }
        let code = code - self.direct - 16;
        let bits = 1 + (code >> (self.postfix + 1));
        let offset = ((2 + (code >> self.postfix & 1)) << bits) - 4;
        Ok(((offset + extra) << self.postfix)
            + (code & ((1 << self.postfix) - 1))
            + self.direct
            + 1)
    }

    /// Starts the copy a distance stands for, `at` bytes into this call's
    /// output: a backward copy, which joins the last distances when an
    /// explicit code other than 0 gave it, or past the furthest a copy can
    /// reach, a static dictionary word. O(1).
    fn resolve(&mut self, distance: u32, push: bool, at: usize) -> Result<(), Error> {
        let reach = (self.total + at as u64).min(self.window as u64);
        if u64::from(distance) <= reach {
            if push {
                self.distances[self.distance_index & 3] = distance;
                self.distance_index += 1;
            }
            if self.copy > self.remaining {
                return Err(Error::Corrupt("copy past the meta-block's end"));
            }
            self.state = State::Copy {
                length: self.copy,
                distance,
            };
            return Ok(());
        }
        let length = self.copy as usize;
        if !(dictionary::MIN_LENGTH..=dictionary::MAX_LENGTH).contains(&length) {
            return Err(Error::Corrupt("dictionary word length out of range"));
        }
        let word_id = u64::from(distance) - reach - 1;
        let Some(length) = u32::try_from(word_id)
            .ok()
            .and_then(|id| dictionary::word(length, id, &mut self.word))
        else {
            return Err(Error::Corrupt("dictionary transform out of range"));
        };
        if length as u32 > self.remaining {
            return Err(Error::Corrupt("dictionary word past the meta-block's end"));
        }
        self.state = State::Word {
            next: 0,
            length: length as u8,
        };
        Ok(())
    }

    /// Continues reading the literal or distance context map (section
    /// 7.3) from `stage`; `Some` with the stage reached when the input
    /// ends first. O(map size).
    fn context_map(
        &mut self,
        r: &mut Reader,
        literal: bool,
        mut stage: MapStage,
    ) -> Result<Option<MapStage>, Error> {
        loop {
            match stage {
                MapStage::RunLengthMax => {
                    let Some(flag) = r.bits_at(0, 1) else {
                        return Ok(Some(stage));
                    };
                    if flag == 0 {
                        r.consume(1);
                        self.map_run_length_max = 0;
                    } else {
                        let Some(value) = r.bits_at(1, 4) else {
                            return Ok(Some(stage));
                        };
                        r.consume(5);
                        self.map_run_length_max = value + 1;
                    }
                    self.reader
                        .start(self.map_trees + self.map_run_length_max as usize);
                    stage = MapStage::Code;
                }
                MapStage::Code => {
                    if !self.reader.read(r, &mut self.map_code)? {
                        return Ok(Some(stage));
                    }
                    stage = MapStage::Values(0);
                }
                MapStage::Values(mut index) => {
                    let map = if literal {
                        &mut self.literal_map
                    } else {
                        &mut self.distance_map
                    };
                    while index < map.len() {
                        let Some((symbol, used)) = decode(&self.map_code, r, 0)? else {
                            return Ok(Some(MapStage::Values(index)));
                        };
                        let symbol = u32::from(symbol);
                        if symbol == 0 || symbol > self.map_run_length_max {
                            r.consume(used);
                            map[index] = symbol.saturating_sub(self.map_run_length_max) as u8;
                            index += 1;
                            continue;
                        }
                        let Some(extra) = r.bits_at(used, symbol) else {
                            return Ok(Some(MapStage::Values(index)));
                        };
                        r.consume(used + symbol);
                        let run = (1 << symbol) + extra as usize;
                        if index + run > map.len() {
                            return Err(Error::Corrupt("context map run past its end"));
                        }
                        map[index..index + run].fill(0);
                        index += run;
                    }
                    stage = MapStage::InverseMoveToFront;
                }
                MapStage::InverseMoveToFront => {
                    let Some(flag) = r.take(1) else {
                        return Ok(Some(stage));
                    };
                    if flag == 1 {
                        let map = if literal {
                            &mut self.literal_map
                        } else {
                            &mut self.distance_map
                        };
                        inverse_move_to_front(map);
                    }
                    return Ok(None);
                }
            }
        }
    }
}

/// The state after `category`'s block types are read.
fn next_category(category: usize) -> State {
    if category < DISTANCE {
        State::BlockTypes(category + 1)
    } else {
        State::DistanceParameters
    }
}

/// Decodes a symbol of a complete Brotli code at bit `at` without
/// consuming it: `None` when the input ends first.
#[inline]
fn decode(table: &Table, r: &mut Reader, at: u32) -> Result<Option<(u16, u32)>, Error> {
    match table.decode_at(r, at) {
        None => Ok(None),
        Some((Some(symbol), used)) => Ok(Some((symbol, used))),
        Some((None, _)) => Err(Error::Corrupt("code matches no symbol")),
    }
}

/// Decodes a block count at bit `at`, with its extra bits: the count and
/// the bits it used, or `None` when the input ends first. O(1).
fn block_count(table: &Table, r: &mut Reader, at: u32) -> Result<Option<(u32, u32)>, Error> {
    let Some((symbol, used)) = decode(table, r, at)? else {
        return Ok(None);
    };
    let extra = BLOCK_COUNT_EXTRA[symbol as usize];
    let Some(bits) = r.bits_at(at + used, extra) else {
        return Ok(None);
    };
    Ok(Some((
        BLOCK_COUNT_BASE[symbol as usize] + bits,
        used + extra,
    )))
}

/// Section 9.1's window bits, 10 to 24: `None` when the input ends first.
fn window_bits(r: &mut Reader) -> Result<Option<u32>, Error> {
    let Some(first) = r.bits_at(0, 1) else {
        return Ok(None);
    };
    if first == 0 {
        r.consume(1);
        return Ok(Some(16));
    }
    let Some(n) = r.bits_at(1, 3) else {
        return Ok(None);
    };
    if n != 0 {
        r.consume(4);
        return Ok(Some(17 + n));
    }
    let Some(m) = r.bits_at(4, 3) else {
        return Ok(None);
    };
    match m {
        1 => Err(Error::Corrupt("invalid window bits")),
        0 => {
            r.consume(7);
            Ok(Some(17))
        }
        m => {
            r.consume(7);
            Ok(Some(8 + m))
        }
    }
}

/// Reads section 9.2's 1-to-11-bit count of block types or trees, 1 to
/// 256; `None` when the input ends first.
fn varlen(r: &mut Reader) -> Option<u32> {
    if r.bits_at(0, 1)? == 0 {
        r.consume(1);
        return Some(1);
    }
    let n = r.bits_at(1, 3)?;
    if n == 0 {
        r.consume(4);
        return Some(2);
    }
    let extra = r.bits_at(4, n)?;
    r.consume(4 + n);
    Some((1 << n) + 1 + extra)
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
    fn new() -> Self {
        CodeReader {
            alphabet: 0,
            stage: CodeStage::Start,
            symbols: [0; 4],
            code_lengths: [0; 18],
            code_length_code: Table::new(),
            lengths: [0; 704],
        }
    }

    /// Prepares to read a code over `alphabet` symbols.
    fn start(&mut self, alphabet: usize) {
        self.alphabet = alphabet;
        self.stage = CodeStage::Start;
    }

    /// Continues reading the code into `table`: true once it is read,
    /// false when the input ends first. O(alphabet) per code.
    fn read(&mut self, r: &mut Reader, table: &mut Table) -> Result<bool, Error> {
        loop {
            match self.stage {
                CodeStage::Start => {
                    let Some(kind) = r.bits_at(0, 2) else {
                        return Ok(false);
                    };
                    if kind == 1 {
                        let Some(count) = r.bits_at(2, 2) else {
                            return Ok(false);
                        };
                        r.consume(4);
                        self.stage = CodeStage::Simple {
                            count: count as u8 + 1,
                            read: 0,
                        };
                    } else {
                        r.consume(2);
                        self.code_lengths = [0; 18];
                        self.stage = CodeStage::CodeLengths {
                            index: kind as u8,
                            space: 32,
                            codes: 0,
                        };
                    }
                }
                CodeStage::Simple { count, read } => {
                    if read < count {
                        let bits = usize::BITS - (self.alphabet - 1).leading_zeros();
                        let Some(symbol) = r.take(bits) else {
                            return Ok(false);
                        };
                        if symbol as usize >= self.alphabet {
                            return Err(Error::Corrupt("simple code symbol outside its alphabet"));
                        }
                        if self.symbols[..read as usize].contains(&(symbol as u16)) {
                            return Err(Error::Corrupt("simple code repeats a symbol"));
                        }
                        self.symbols[read as usize] = symbol as u16;
                        self.stage = CodeStage::Simple {
                            count,
                            read: read + 1,
                        };
                        continue;
                    }
                    if count == 4 {
                        self.stage = CodeStage::TreeSelect;
                        continue;
                    }
                    self.simple(table, count as usize, false);
                    return Ok(true);
                }
                CodeStage::TreeSelect => {
                    let Some(select) = r.take(1) else {
                        return Ok(false);
                    };
                    self.simple(table, 4, select == 1);
                    return Ok(true);
                }
                CodeStage::CodeLengths {
                    mut index,
                    mut space,
                    mut codes,
                } => {
                    while index < 18 {
                        // Code lengths 0 to 5 as 00, 0111, 011, 10, 01, and
                        // 1111, read from the right.
                        let Some(low) = r.bits_at(0, 2) else { break };
                        let (length, used) = match low {
                            0 => (0, 2),
                            1 => (4, 2),
                            2 => (3, 2),
                            _ => match r.bits_at(2, 1) {
                                None => break,
                                Some(0) => (2, 3),
                                Some(_) => match r.bits_at(3, 1) {
                                    None => break,
                                    Some(0) => (1, 4),
                                    Some(_) => (5, 4),
                                },
                            },
                        };
                        r.consume(used);
                        self.code_lengths[CODE_LENGTH_ORDER[index as usize]] = length;
                        index += 1;
                        if length != 0 {
                            space -= 32 >> length;
                            codes += 1;
                            if space <= 0 {
                                break;
                            }
                        }
                    }
                    let finished = index == 18 || space <= 0;
                    if !finished {
                        self.stage = CodeStage::CodeLengths {
                            index,
                            space,
                            codes,
                        };
                        return Ok(false);
                    }
                    if codes == 1 {
                        let symbol = self
                            .code_lengths
                            .iter()
                            .position(|&length| length != 0)
                            .unwrap();
                        self.code_length_code.single(symbol as u16);
                    } else if space != 0 {
                        return Err(Error::Corrupt("code length code does not fill its space"));
                    } else {
                        let fill = self.code_length_code.build(&self.code_lengths, 5);
                        debug_assert_eq!(fill.ok(), Some(Fill::Complete));
                    }
                    self.lengths[..self.alphabet].fill(0);
                    self.stage = CodeStage::Lengths {
                        symbol: 0,
                        space: 32768,
                        previous: 8,
                        repeat: 0,
                        repeat_length: 0,
                    };
                }
                CodeStage::Lengths {
                    mut symbol,
                    mut space,
                    mut previous,
                    mut repeat,
                    mut repeat_length,
                } => {
                    while (symbol as usize) < self.alphabet && space > 0 {
                        let Some((code, used)) = decode(&self.code_length_code, r, 0)? else {
                            self.stage = CodeStage::Lengths {
                                symbol,
                                space,
                                previous,
                                repeat,
                                repeat_length,
                            };
                            return Ok(false);
                        };
                        if code < 16 {
                            r.consume(used);
                            repeat = 0;
                            self.lengths[symbol as usize] = code as u8;
                            if code != 0 {
                                previous = code as u8;
                                space -= 32768 >> code;
                            }
                            symbol += 1;
                            continue;
                        }
                        let (extra, length) = if code == 16 { (2, previous) } else { (3, 0) };
                        let Some(bits) = r.bits_at(used, extra) else {
                            self.stage = CodeStage::Lengths {
                                symbol,
                                space,
                                previous,
                                repeat,
                                repeat_length,
                            };
                            return Ok(false);
                        };
                        r.consume(used + extra);
                        if repeat_length != length {
                            repeat = 0;
                            repeat_length = length;
                        }
                        let old = repeat;
                        if repeat > 0 {
                            repeat = (repeat - 2) << extra;
                        }
                        repeat += bits + 3;
                        let delta = (repeat - old) as usize;
                        if symbol as usize + delta > self.alphabet {
                            return Err(Error::Corrupt("code lengths repeat past the alphabet"));
                        }
                        self.lengths[symbol as usize..symbol as usize + delta].fill(length);
                        symbol += delta as u16;
                        if length != 0 {
                            space -= (delta as i32) << (15 - length);
                        }
                    }
                    if space != 0 {
                        return Err(Error::Corrupt("code lengths do not fill the code space"));
                    }
                    let fill = table.build(&self.lengths[..self.alphabet], ROOT_BITS);
                    debug_assert_eq!(fill.ok(), Some(Fill::Complete));
                    return Ok(true);
                }
            }
        }
    }

    /// Builds section 3.4's simple code of `count` symbols, the four-symbol
    /// code with lengths 1, 2, 3, 3 when `select` is set. O(alphabet).
    fn simple(&mut self, table: &mut Table, count: usize, select: bool) {
        if count == 1 {
            table.single(self.symbols[0]);
            return;
        }
        let lengths: &[u8] = match (count, select) {
            (2, _) => &[1, 1],
            (3, _) => &[1, 2, 2],
            (_, false) => &[2, 2, 2, 2],
            (_, true) => &[1, 2, 3, 3],
        };
        self.lengths[..self.alphabet].fill(0);
        for (&symbol, &length) in self.symbols.iter().zip(lengths) {
            self.lengths[symbol as usize] = length;
        }
        let fill = table.build(&self.lengths[..self.alphabet], ROOT_BITS);
        debug_assert_eq!(fill.ok(), Some(Fill::Complete));
    }
}
