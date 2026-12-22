//! JPEG's Huffman entropy coding (ITU-T T.81 annexes C, F, and G): the
//! code tables, the bit reader over entropy-coded segments, and the
//! decoding of a block's coefficients, sequential and progressive.

use super::super::Error;

/// Where each position of the zigzag sequence (T.81, figure A.6) lies in a
/// block's rows.
#[rustfmt::skip]
pub(super) const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// A block's quantized coefficients, in rows.
#[derive(Clone)]
pub(super) struct Block {
    pub(super) coefficients: [i16; 64],
    /// Bit k is set while the coefficient at place k of the zigzag sequence
    /// is not 0.
    pub(super) nonzero: u64,
}

impl Default for Block {
    fn default() -> Self {
        Block {
            coefficients: [0; 64],
            nonzero: 0,
        }
    }
}

impl Block {
    /// Sets the coefficient at place `k` of the zigzag sequence, the last one
    /// for a run past the block's end.
    #[inline]
    pub(super) fn set(&mut self, k: usize, value: i16) {
        let k = k.min(63);
        self.coefficients[usize::from(ZIGZAG[k])] = value;
        self.nonzero = self.nonzero & !(1 << k) | u64::from(value != 0) << k;
    }
}

/// Codes up to this many bits decode by one lookup.
const LOOKAHEAD: u32 = 9;

/// A Huffman table (annex C) built for decoding.
pub(super) struct Table {
    /// Indexed by the next 9 bits: the symbol and code length, length 0
    /// for codes that are longer.
    lookup: [(u8, u8); 1 << LOOKAHEAD],
    /// For each length from 1 to 16, the largest code of that length, or
    /// −1, and the offset from a code to its symbol's index.
    max_code: [i32; 17],
    offset: [i32; 17],
    symbols: [u8; 256],
}

impl Table {
    /// Builds a table from a DHT segment's 16 counts of codes per length
    /// and its symbols, rejecting counts that overflow a length or make a
    /// code of all ones, and DC symbols past 15.
    /// O(symbols + 2^9).
    pub(super) fn new(counts: &[u8; 16], symbols: &[u8], dc: bool) -> Result<Table, Error> {
        if counts.iter().map(|&n| n as usize).sum::<usize>() != symbols.len() || symbols.len() > 256
        {
            return Err(Error::Corrupt("invalid Huffman table"));
        }
        if dc && symbols.iter().any(|&symbol| symbol > 15) {
            return Err(Error::Corrupt("invalid Huffman table"));
        }
        let mut table = Table {
            lookup: [(0, 0); 1 << LOOKAHEAD],
            max_code: [-1; 17],
            offset: [0; 17],
            symbols: [0; 256],
        };
        table.symbols[..symbols.len()].copy_from_slice(symbols);
        let mut code = 0i32;
        let mut index = 0;
        for length in 1..=16 {
            let count = counts[length - 1] as i32;
            if count > 0 {
                table.offset[length] = index - code;
                code += count;
                index += count;
                table.max_code[length] = code - 1;
                // No code may be all ones.
                if code >= 1 << length {
                    return Err(Error::Corrupt("invalid Huffman table"));
                }
                if length as u32 <= LOOKAHEAD {
                    for c in code - count..code {
                        let symbol = symbols[(c + table.offset[length]) as usize];
                        let shift = LOOKAHEAD - length as u32;
                        for fill in 0..1 << shift {
                            table.lookup[((c as usize) << shift) | fill] = (symbol, length as u8);
                        }
                    }
                }
            }
            code <<= 1;
        }
        Ok(table)
    }

    /// Decodes a symbol. O(1), or O(16) for codes over 9 bits.
    #[inline]
    pub(super) fn decode(&self, reader: &mut BitReader) -> Result<u8, Error> {
        reader.fill(16);
        let (symbol, length) = self.lookup[reader.peek(LOOKAHEAD) as usize];
        if length > 0 {
            reader.consume(u32::from(length));
            return Ok(symbol);
        }
        self.decode_long(reader)
    }

    /// Decodes a symbol whose code is longer than the lookup's bits. O(16).
    #[inline(never)]
    fn decode_long(&self, reader: &mut BitReader) -> Result<u8, Error> {
        let mut code = reader.peek(LOOKAHEAD) as i32;
        let mut length = LOOKAHEAD as usize;
        loop {
            length += 1;
            if length > 16 {
                return Err(Error::Corrupt("invalid Huffman code"));
            }
            code = code << 1 | (reader.peek(length as u32) & 1) as i32;
            if code <= self.max_code[length] {
                reader.consume(length as u32);
                return Ok(self.symbols[(code + self.offset[length]) as usize]);
            }
        }
    }
}

/// T.81 annex K.3's tables, which stand in slots 0 and 1 for sequential
/// images that define none there, as Motion JPEG frames omit them: DC and
/// AC counts and symbols, luminance then chrominance.
pub(super) const DEFAULT_DC: [([u8; 16], &[u8]); 2] = [
    (
        [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
    (
        [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
];
#[rustfmt::skip]
pub(super) const DEFAULT_AC: [([u8; 16], &[u8]); 2] = [
    ([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d], &[
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
        0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ]),
    ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], &[
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
        0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
        0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
        0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ]),
];

/// Reads an entropy-coded segment most significant bit first, undoing
/// byte stuffing. At a marker it supplies zero bits and counts them, so a
/// read past the segment's data shows as an overrun.
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bits, the next at bit 63.
    buffer: u64,
    count: u32,
    /// Zero bits supplied after the segment's end, the last `padding` of
    /// the buffer's bits.
    padding: u32,
    at_marker: bool,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            buffer: 0,
            count: 0,
            padding: 0,
            at_marker: false,
        }
    }

    /// Where the reader stands in the data: at the marker ending the
    /// segment once it has found it.
    pub(super) fn position(&self) -> usize {
        self.pos
    }

    /// Makes at least `n` ≤ 16 bits available. O(1).
    #[inline]
    fn fill(&mut self, n: u32) {
        if self.count < n {
            self.refill();
        }
    }

    /// Fills the buffer to at least 57 bits. O(1).
    #[inline(never)]
    fn refill(&mut self) {
        while self.count <= 56 {
            let mut byte = 0;
            if !self.at_marker {
                match self.data.get(self.pos) {
                    Some(0xff) if self.data.get(self.pos + 1) == Some(&0) => {
                        byte = 0xff;
                        self.pos += 2;
                    }
                    Some(0xff) | None => self.at_marker = true,
                    Some(&b) => {
                        byte = b;
                        self.pos += 1;
                    }
                }
            }
            if self.at_marker {
                self.padding += 8;
            }
            self.buffer |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
    }

    /// The next `n` ≤ 16 bits, which are available, without consuming them.
    #[inline]
    fn peek(&self, n: u32) -> u32 {
        (self.buffer >> (64 - n)) as u32
    }

    #[inline]
    fn consume(&mut self, n: u32) {
        self.buffer <<= n;
        self.count -= n;
    }

    /// Reads `n` ≤ 16 bits.
    #[inline]
    pub(super) fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.fill(n);
        let value = self.peek(n);
        self.consume(n);
        value
    }

    /// Reads `n` bits as T.81's EXTEND makes them a signed value.
    #[inline]
    pub(super) fn signed(&mut self, n: u32) -> i32 {
        let value = self.bits(n) as i32;
        if n > 0 && value < 1 << (n - 1) {
            value - (1 << n) + 1
        } else {
            value
        }
    }

    /// Fails when reads have gone past the segment's data into the zero
    /// bits supplied after it.
    pub(super) fn check(&self) -> Result<(), Error> {
        if self.count < self.padding {
            Err(Error::Corrupt("entropy-coded data ends early"))
        } else {
            Ok(())
        }
    }

    /// Drops the buffered bits and moves to the next marker, skipping any
    /// stray bytes before it, and returns its code, or `None` at the end of
    /// the data. O(skipped bytes).
    pub(super) fn next_marker(&mut self) -> Option<u8> {
        (self.buffer, self.count, self.padding, self.at_marker) = (0, 0, 0, false);
        loop {
            while *self.data.get(self.pos)? != 0xff {
                self.pos += 1;
            }
            while self.data.get(self.pos + 1) == Some(&0xff) {
                self.pos += 1;
            }
            let code = *self.data.get(self.pos + 1)?;
            self.pos += 2;
            if code != 0 {
                return Some(code);
            }
        }
    }
}

/// Decodes a sequential block's coefficients into `block`, all 0 before,
/// updating the DC prediction. O(64).
pub(super) fn decode_block(
    reader: &mut BitReader,
    dc: &Table,
    ac: &Table,
    prediction: &mut i32,
    block: &mut Block,
) -> Result<(), Error> {
    let size = dc.decode(reader)?;
    *prediction = prediction.wrapping_add(reader.signed(u32::from(size)));
    block.set(0, *prediction as i16);
    let mut k = 1;
    while k < 64 {
        let symbol = ac.decode(reader)?;
        let (run, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
        if size == 0 {
            if run != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += run;
        block.set(k, reader.signed(size) as i16);
        k += 1;
    }
    Ok(())
}

/// A progressive scan's band and successive-approximation bits.
#[derive(Clone, Copy)]
pub(super) struct Band {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) high: u32,
    pub(super) low: u32,
}

/// Decodes a progressive DC scan's contribution to a block: the first
/// scan's value, or a refinement's next bit. O(1).
pub(super) fn decode_dc(
    reader: &mut BitReader,
    dc: Option<&Table>,
    band: Band,
    prediction: &mut i32,
    block: &mut Block,
) -> Result<(), Error> {
    match dc {
        Some(dc) => {
            let size = dc.decode(reader)?;
            // djpeg rejects a prediction that overflows 32 bits.
            let difference = reader.signed(u32::from(size));
            *prediction = prediction
                .checked_add(difference)
                .ok_or(Error::Corrupt("DC coefficient overflow"))?;
            block.set(0, (*prediction << band.low) as i16);
        }
        None => {
            let bit = (reader.bits(1) << band.low) as i16;
            block.set(0, block.coefficients[0] | bit);
        }
    }
    Ok(())
}

/// The length of the end-of-band run a symbol of size 0 starts, `run` its
/// high 4 bits, this block's band included: 2^run and `run` more bits
/// (T.81, table G.1). O(1).
#[inline]
fn end_of_bands(reader: &mut BitReader, run: usize) -> u32 {
    (1 << run) + reader.bits(run as u32)
}

/// Decodes a progressive AC first scan's band of a block (T.81, G.1.2.2), or
/// counts down an end-of-band run. O(c) for the c coefficients it codes.
pub(super) fn decode_ac_first(
    reader: &mut BitReader,
    ac: &Table,
    band: Band,
    end_run: &mut u32,
    block: &mut Block,
) -> Result<(), Error> {
    let mut k = band.start;
    while *end_run == 0 && k <= band.end {
        let symbol = ac.decode(reader)?;
        let (run, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
        k += run;
        if size != 0 {
            block.set(k, (reader.signed(size) << band.low) as i16);
        } else if run != 15 {
            *end_run = end_of_bands(reader, run);
        }
        k += 1;
    }
    *end_run = end_run.saturating_sub(1);
    Ok(())
}

/// Decodes a progressive AC refinement scan's band of a block (T.81,
/// G.1.2.3): a correction bit for each coefficient that is not 0, and new
/// ones of magnitude 1 at the low bit. O(c) for the c coefficients it codes
/// or corrects.
pub(super) fn decode_ac_refine(
    reader: &mut BitReader,
    ac: &Table,
    band: Band,
    end_run: &mut u32,
    block: &mut Block,
) -> Result<(), Error> {
    let unit = 1i16 << band.low;
    // The band's coefficients not yet passed.
    let mut left = u64::MAX >> (63 - band.end) & u64::MAX << band.start;
    while left != 0 {
        // The new coefficient's place, none for the end of the band, and its
        // value, none for a run of 16 zeros.
        let (mut place, mut value) = (0, 0);
        if *end_run == 0 {
            let symbol = ac.decode(reader)?;
            let (run, size) = (usize::from(symbol >> 4), symbol & 15);
            if size == 0 && run != 15 {
                *end_run = end_of_bands(reader, run);
            } else {
                if size != 0 {
                    value = if reader.bits(1) == 1 { unit } else { -unit };
                }
                place = left & !block.nonzero;
                for _ in 0..run {
                    place &= place.wrapping_sub(1);
                }
                place &= place.wrapping_neg();
            }
        }
        // Those before the place, or all when it lies past the band.
        let passed = left & place.wrapping_sub(1);
        let mut corrected = passed & block.nonzero;
        while corrected != 0 {
            let k = corrected.trailing_zeros() as usize;
            corrected &= corrected - 1;
            if reader.bits(1) == 1 {
                let coefficient = &mut block.coefficients[usize::from(ZIGZAG[k])];
                // As djpeg, a scan that codes the bit again changes nothing.
                if *coefficient & unit == 0 {
                    *coefficient = coefficient.wrapping_add(unit * coefficient.signum());
                }
            }
        }
        if value != 0 {
            block.set((place.trailing_zeros() as usize).min(band.end + 1), value);
        }
        left &= !passed & !place;
    }
    *end_run = end_run.saturating_sub(1);
    Ok(())
}
