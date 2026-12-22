//! DEFLATE (RFC 1951) and its zlib (RFC 1950) and gzip (RFC 1952)
//! wrappers.
//!
//! The decoder is a state machine that can stop at any input byte: each
//! state reads one group of at most 56 bits, a literal or a whole length
//! and distance, a block header, a code length, and consumes it only once
//! all of it is buffered, so a group cut short by the input is read again
//! when more arrives. Huffman codes decode through tables with a 10-bit
//! primary level; matches copy within the output, reaching into the saved
//! history only for output of earlier calls.

use super::bits::{Bits, Reader};
use super::checksum::{adler32, crc32};
use super::huffman::{Fill, Table};
use super::window::{History, copy_match};
use super::{Error, Limits, Progress};

#[cfg(test)]
mod tests;

/// The furthest a DEFLATE match reaches back.
const WINDOW: usize = 32 * 1024;

/// The primary table width.
const ROOT_BITS: u32 = 10;

/// RFC 1951 section 3.2.5: the base length and extra bits of each length
/// code from 257.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// The base distance and extra bits of each distance code.
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// RFC 1951 section 3.2.7: the order code length code lengths come in.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// gzip's header flags.
const FHCRC: u8 = 2;
const FEXTRA: u8 = 4;
const FNAME: u8 = 8;
const FCOMMENT: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Raw,
    Zlib,
    Gzip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    ZlibHeader,
    /// The fixed part of the gzip header, at this byte.
    GzipHeader(u8),
    GzipExtraLength,
    GzipExtra(u16),
    GzipName,
    GzipComment,
    GzipHeaderCrc,
    Block,
    StoredLength,
    Stored(u16),
    Dynamic,
    /// Reading code length code lengths, at this index of the order.
    CodeLengthCodes(u8),
    /// Reading the literal/length and distance code lengths, at this one.
    Lengths(u16),
    Codes,
    Copy {
        length: u16,
        distance: u16,
    },
    Trailer,
    GzipSize,
    Done,
    Failed(Error),
}

/// Why a call stopped.
enum Stop {
    NeedInput,
    OutputFull,
    Done,
}

/// A DEFLATE, zlib, or gzip decoder. [`Inflate::decompress`] takes the
/// stream in pieces of any size and fills the output it is given; a call
/// returns once it needs more input, has filled the output, or has reached
/// the stream's end, which [`Progress::done`] reports. A gzip decoder
/// reads one member.
pub struct Inflate {
    format: Format,
    state: State,
    bits: Bits,
    history: History,
    limits: Limits,
    /// The Huffman-coded blocks begun, and the most there may be.
    blocks: u64,
    max_blocks: u64,
    /// Bytes produced by earlier calls.
    total: u64,
    /// The running Adler-32 or CRC-32 of the output.
    check: u32,
    /// gzip's header flags and the CRC-32 of the header so far.
    flags: u8,
    header_crc: u32,
    /// The current block is the stream's last.
    last: bool,
    /// The tables hold the fixed codes.
    fixed: bool,
    literal_count: u16,
    distance_count: u16,
    code_length_count: u8,
    lengths: [u8; 286 + 30],
    code_lengths: [u8; 19],
    code_length_table: Table,
    literal_table: Table,
    distance_table: Table,
}

impl Inflate {
    /// A decoder of raw DEFLATE data.
    pub fn raw(limits: Limits) -> Self {
        Self::new(Format::Raw, State::Block, limits)
    }

    /// A decoder of a zlib stream, as WOFF tables and PNG image data are.
    pub fn zlib(limits: Limits) -> Self {
        Self::new(Format::Zlib, State::ZlibHeader, limits)
    }

    /// A decoder of one gzip member, as compressed SVG documents are.
    pub fn gzip(limits: Limits) -> Self {
        Self::new(Format::Gzip, State::GzipHeader(0), limits)
    }

    fn new(format: Format, state: State, limits: Limits) -> Self {
        Inflate {
            format,
            state,
            bits: Bits::default(),
            history: History::new(WINDOW),
            limits,
            blocks: 0,
            max_blocks: u64::MAX,
            total: 0,
            check: if format == Format::Zlib { 1 } else { 0 },
            flags: 0,
            header_crc: 0,
            last: false,
            fixed: false,
            literal_count: 0,
            distance_count: 0,
            code_length_count: 0,
            lengths: [0; 286 + 30],
            code_lengths: [0; 19],
            code_length_table: Table::new(),
            literal_table: Table::new(),
            distance_table: Table::new(),
        }
    }

    /// The decoder failing with [`Error::LimitExceeded`] at the first
    /// Huffman-coded block, fixed or dynamic, past `most`. Building a
    /// block's code tables takes up to about 59.000 instructions, however
    /// little it holds, so empty blocks cost far more than their bytes.
    pub fn with_max_blocks(mut self, most: u64) -> Self {
        self.max_blocks = most;
        self
    }

    /// The Huffman-coded blocks begun so far.
    pub fn blocks(&self) -> u64 {
        self.blocks
    }

    /// Counts one more Huffman-coded block, unless it passes the most.
    /// O(1).
    fn count_block(&mut self) -> Result<(), Error> {
        if self.blocks == self.max_blocks {
            return Err(Error::LimitExceeded);
        }
        self.blocks += 1;
        Ok(())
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
        match self.run(&mut reader, output) {
            Ok((stop, produced)) => {
                let (consumed, bits) = reader.finish(!matches!(stop, Stop::NeedInput));
                self.bits = bits;
                if !matches!(stop, Stop::Done) {
                    // A later call's matches may reach into this output.
                    let needed = (self.history.len() + produced).min(WINDOW);
                    if needed > self.limits.window {
                        self.state = State::Failed(Error::LimitExceeded);
                        return Err(Error::LimitExceeded);
                    }
                    self.history.append(&output[..produced]);
                }
                self.total += produced as u64;
                Ok(Progress {
                    consumed,
                    produced,
                    done: matches!(stop, Stop::Done),
                })
            }
            Err(error) => {
                self.state = State::Failed(error);
                Err(error)
            }
        }
    }

    /// Updates the running checksum with `data`. O(n) for n bytes.
    fn checksum(&mut self, data: &[u8]) {
        match self.format {
            Format::Raw => {}
            Format::Zlib => self.check = adler32(self.check, data),
            Format::Gzip => self.check = crc32(self.check, data),
        }
    }

    /// Reads one gzip header byte into the header CRC. O(1).
    fn header_byte(&mut self, reader: &mut Reader) -> Option<u8> {
        let byte = reader.take(8)? as u8;
        self.header_crc = crc32(self.header_crc, &[byte]);
        Some(byte)
    }

    /// The gzip header field after `step` that the flags name, in the
    /// header's order: step 0 is the fixed part, then FEXTRA, FNAME, and
    /// FCOMMENT; the header CRC comes last.
    fn gzip_field_after(&self, step: usize) -> State {
        let fields = [
            (FEXTRA, State::GzipExtraLength),
            (FNAME, State::GzipName),
            (FCOMMENT, State::GzipComment),
            (FHCRC, State::GzipHeaderCrc),
        ];
        fields[step..]
            .iter()
            .find(|(flag, _)| self.flags & flag != 0)
            .map_or(State::Block, |&(_, state)| state)
    }

    /// The state after a block ends.
    fn after_block(&self) -> State {
        if self.last {
            State::Trailer
        } else {
            State::Block
        }
    }

    /// Runs the state machine until it stops; returns why and the bytes
    /// produced. O(input + output).
    fn run(&mut self, r: &mut Reader, output: &mut [u8]) -> Result<(Stop, usize), Error> {
        let mut at = 0;
        // How much of this call's output the checksum holds.
        let mut checked = 0;
        let stop = 'run: loop {
            match self.state {
                State::ZlibHeader => {
                    let Some(header) = r.take(16) else {
                        break Stop::NeedInput;
                    };
                    let (cmf, flg) = (header & 0xff, header >> 8);
                    if cmf & 0x0f != 8 || cmf >> 4 > 7 || (cmf << 8 | flg) % 31 != 0 {
                        return Err(Error::Corrupt("invalid zlib header"));
                    }
                    if flg & 0x20 != 0 {
                        return Err(Error::Corrupt("zlib preset dictionary"));
                    }
                    self.state = State::Block;
                }
                State::GzipHeader(index) => {
                    let Some(byte) = self.header_byte(r) else {
                        break Stop::NeedInput;
                    };
                    let valid = match index {
                        0 => byte == 0x1f,
                        1 => byte == 0x8b,
                        2 => byte == 8,
                        3 => {
                            self.flags = byte;
                            byte & 0xe0 == 0
                        }
                        _ => true,
                    };
                    if !valid {
                        return Err(Error::Corrupt("invalid gzip header"));
                    }
                    self.state = if index < 9 {
                        State::GzipHeader(index + 1)
                    } else {
                        self.gzip_field_after(0)
                    };
                }
                State::GzipExtraLength => {
                    let Some(length) = r.take(16) else {
                        break Stop::NeedInput;
                    };
                    self.header_crc = crc32(self.header_crc, &(length as u16).to_le_bytes());
                    self.state = State::GzipExtra(length as u16);
                }
                State::GzipExtra(left) => {
                    if left == 0 {
                        self.state = self.gzip_field_after(1);
                        continue;
                    }
                    if self.header_byte(r).is_none() {
                        break Stop::NeedInput;
                    }
                    self.state = State::GzipExtra(left - 1);
                }
                State::GzipName | State::GzipComment => {
                    let Some(byte) = self.header_byte(r) else {
                        break Stop::NeedInput;
                    };
                    if byte == 0 {
                        let step = if self.state == State::GzipName { 2 } else { 3 };
                        self.state = self.gzip_field_after(step);
                    }
                }
                State::GzipHeaderCrc => {
                    let Some(stored) = r.take(16) else {
                        break Stop::NeedInput;
                    };
                    if stored != self.header_crc & 0xffff {
                        return Err(Error::Corrupt("gzip header CRC mismatch"));
                    }
                    self.state = State::Block;
                }
                State::Block => {
                    let Some(header) = r.take(3) else {
                        break Stop::NeedInput;
                    };
                    self.last = header & 1 != 0;
                    self.state = match header >> 1 {
                        0 => State::StoredLength,
                        1 => {
                            self.count_block()?;
                            if !self.fixed {
                                self.load_fixed_tables();
                            }
                            State::Codes
                        }
                        2 => {
                            self.count_block()?;
                            State::Dynamic
                        }
                        _ => return Err(Error::Corrupt("invalid block type")),
                    };
                }
                State::StoredLength => {
                    r.align();
                    let Some(lengths) = r.take(32) else {
                        break Stop::NeedInput;
                    };
                    let (length, complement) = (lengths & 0xffff, lengths >> 16);
                    if length != !complement & 0xffff {
                        return Err(Error::Corrupt("stored block length mismatch"));
                    }
                    if self.total + (at + length as usize) as u64 > self.limits.output {
                        return Err(Error::LimitExceeded);
                    }
                    self.state = State::Stored(length as u16);
                }
                State::Stored(left) => {
                    if left == 0 {
                        self.state = self.after_block();
                        continue;
                    }
                    if at == output.len() {
                        break Stop::OutputFull;
                    }
                    let end = output.len().min(at + left as usize);
                    let copied = r.copy_bytes(&mut output[at..end]);
                    at += copied;
                    self.state = State::Stored(left - copied as u16);
                    if copied == 0 {
                        break Stop::NeedInput;
                    }
                }
                State::Dynamic => {
                    let Some(counts) = r.take(14) else {
                        break Stop::NeedInput;
                    };
                    self.literal_count = (counts & 0x1f) as u16 + 257;
                    self.distance_count = (counts >> 5 & 0x1f) as u16 + 1;
                    self.code_length_count = (counts >> 10) as u8 + 4;
                    if self.literal_count > 286 || self.distance_count > 30 {
                        return Err(Error::Corrupt("too many length or distance codes"));
                    }
                    self.code_lengths = [0; 19];
                    self.state = State::CodeLengthCodes(0);
                }
                State::CodeLengthCodes(index) => {
                    if index < self.code_length_count {
                        let Some(length) = r.take(3) else {
                            break Stop::NeedInput;
                        };
                        self.code_lengths[CODE_LENGTH_ORDER[index as usize]] = length as u8;
                        self.state = State::CodeLengthCodes(index + 1);
                        continue;
                    }
                    match self.code_length_table.build(&self.code_lengths, 7) {
                        Ok(Fill::Complete) => {}
                        _ => return Err(Error::Corrupt("invalid code length code")),
                    }
                    self.state = State::Lengths(0);
                }
                State::Lengths(start) => {
                    let total = (self.literal_count + self.distance_count) as usize;
                    let mut index = start as usize;
                    while index < total {
                        self.state = State::Lengths(index as u16);
                        let Some((symbol, length)) = self.code_length_table.decode_at(r, 0) else {
                            break 'run Stop::NeedInput;
                        };
                        let symbol = symbol.expect("the code length code is complete");
                        if symbol < 16 {
                            self.lengths[index] = symbol as u8;
                            index += 1;
                            r.consume(length);
                            continue;
                        }
                        let (extra, base, value) = match symbol {
                            16 if index == 0 => {
                                return Err(Error::Corrupt("repeat with no previous length"));
                            }
                            16 => (2, 3, self.lengths[index - 1]),
                            17 => (3, 3, 0),
                            _ => (7, 11, 0),
                        };
                        let Some(repeat) = r.bits_at(length, extra) else {
                            break 'run Stop::NeedInput;
                        };
                        r.consume(length + extra);
                        let repeat = (base + repeat) as usize;
                        if index + repeat > total {
                            return Err(Error::Corrupt("code lengths repeat past the end"));
                        }
                        self.lengths[index..index + repeat].fill(value);
                        index += repeat;
                    }
                    self.build_dynamic_tables()?;
                    self.state = State::Codes;
                }
                State::Codes => match self.codes(r, output, &mut at)? {
                    Some(stop) => break stop,
                    None => self.state = self.after_block(),
                },
                State::Copy { length, distance } => {
                    if at == output.len() {
                        break Stop::OutputFull;
                    }
                    let copied = copy_match(
                        output,
                        at,
                        &self.history,
                        distance as usize,
                        length as usize,
                    );
                    at += copied;
                    let left = length - copied as u16;
                    self.state = if left == 0 {
                        State::Codes
                    } else {
                        State::Copy {
                            length: left,
                            distance,
                        }
                    };
                }
                State::Trailer => {
                    if self.format == Format::Raw {
                        self.state = State::Done;
                        continue;
                    }
                    r.align();
                    let Some(stored) = r.take(32) else {
                        break Stop::NeedInput;
                    };
                    self.checksum(&output[checked..at]);
                    checked = at;
                    let stored = if self.format == Format::Zlib {
                        stored.swap_bytes()
                    } else {
                        stored
                    };
                    if stored != self.check {
                        return Err(Error::Corrupt("checksum mismatch"));
                    }
                    self.state = if self.format == Format::Gzip {
                        State::GzipSize
                    } else {
                        State::Done
                    };
                }
                State::GzipSize => {
                    let Some(size) = r.take(32) else {
                        break Stop::NeedInput;
                    };
                    if size != (self.total + at as u64) as u32 {
                        return Err(Error::Corrupt("gzip size mismatch"));
                    }
                    self.state = State::Done;
                }
                State::Done => break Stop::Done,
                State::Failed(error) => return Err(error),
            }
        };
        self.checksum(&output[checked..at]);
        Ok((stop, at))
    }

    /// Decodes literals and matches until the block ends, returning `None`,
    /// or the call stops. Each step reads a literal/length code, and for a
    /// length its extra bits, distance code, and distance extra bits, at
    /// most 48 bits, consumed together. O(symbols + bytes produced).
    #[inline]
    fn codes(
        &mut self,
        r: &mut Reader,
        output: &mut [u8],
        at: &mut usize,
    ) -> Result<Option<Stop>, Error> {
        loop {
            let Some((symbol, n1)) = self.literal_table.decode_at(r, 0) else {
                return Ok(Some(Stop::NeedInput));
            };
            let Some(symbol) = symbol else {
                return Err(Error::Corrupt("invalid literal/length code"));
            };
            if symbol < 256 {
                if *at == output.len() {
                    return Ok(Some(Stop::OutputFull));
                }
                if self.total + *at as u64 >= self.limits.output {
                    return Err(Error::LimitExceeded);
                }
                output[*at] = symbol as u8;
                *at += 1;
                r.consume(n1);
                continue;
            }
            if symbol == 256 {
                r.consume(n1);
                return Ok(None);
            }
            let code = symbol as usize - 257;
            if code >= LENGTH_BASE.len() {
                return Err(Error::Corrupt("invalid length code"));
            }
            let extra = u32::from(LENGTH_EXTRA[code]);
            let Some(bits) = r.bits_at(n1, extra) else {
                return Ok(Some(Stop::NeedInput));
            };
            let length = u32::from(LENGTH_BASE[code]) + bits;
            let used = n1 + extra;
            let Some((symbol, n2)) = self.distance_table.decode_at(r, used) else {
                return Ok(Some(Stop::NeedInput));
            };
            let code = match symbol {
                Some(code) if (code as usize) < DISTANCE_BASE.len() => code as usize,
                _ => return Err(Error::Corrupt("invalid distance code")),
            };
            let extra = u32::from(DISTANCE_EXTRA[code]);
            let Some(bits) = r.bits_at(used + n2, extra) else {
                return Ok(Some(Stop::NeedInput));
            };
            let distance = u32::from(DISTANCE_BASE[code]) + bits;
            r.consume(used + n2 + extra);
            if distance as usize > self.history.len() + *at {
                return Err(Error::Corrupt("distance too far back"));
            }
            if self.total + (*at + length as usize) as u64 > self.limits.output {
                return Err(Error::LimitExceeded);
            }
            if *at == output.len() {
                self.state = State::Copy {
                    length: length as u16,
                    distance: distance as u16,
                };
                return Ok(Some(Stop::OutputFull));
            }
            let copied = copy_match(
                output,
                *at,
                &self.history,
                distance as usize,
                length as usize,
            );
            *at += copied;
            if copied < length as usize {
                self.state = State::Copy {
                    length: (length as usize - copied) as u16,
                    distance: distance as u16,
                };
                return Ok(Some(Stop::OutputFull));
            }
        }
    }

    /// Loads RFC 1951 section 3.2.6's fixed codes. O(2^9).
    fn load_fixed_tables(&mut self) {
        let mut lengths = [0u8; 288];
        lengths[..144].fill(8);
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        lengths[280..].fill(8);
        self.literal_table
            .build(&lengths, ROOT_BITS)
            .expect("the fixed code is complete");
        self.distance_table
            .build(&[5; 32], ROOT_BITS)
            .expect("the fixed code is complete");
        self.fixed = true;
    }

    /// Builds the tables a dynamic block's code lengths describe. zlib's
    /// rule for incomplete codes applies: only a code of one 1-bit length
    /// may be incomplete, and a distance code may be empty. O(s + e) for s
    /// code lengths and e table entries, fewer than 2^12 in both tables
    /// ([`Table::build`]).
    fn build_dynamic_tables(&mut self) -> Result<(), Error> {
        let literals = self.literal_count as usize;
        let distances = literals + self.distance_count as usize;
        if self.lengths[256] == 0 {
            return Err(Error::Corrupt("no end-of-block code"));
        }
        self.fixed = false;
        for (table, lengths) in [
            (&mut self.literal_table, &self.lengths[..literals]),
            (&mut self.distance_table, &self.lengths[literals..distances]),
        ] {
            match table.build(lengths, ROOT_BITS) {
                Ok(Fill::Complete) => {}
                Ok(Fill::Incomplete { max }) if max <= 1 => {}
                _ => return Err(Error::Corrupt("invalid literal/length or distance code")),
            }
        }
        Ok(())
    }
}
