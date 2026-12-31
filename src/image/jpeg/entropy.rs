//! JPEG's Huffman entropy coding (ITU-T T.81 annexes C, F, and G): the
//! code tables, the bit reader over entropy-coded segments, and the
//! decoding of a block's coefficients, sequential and progressive.

use super::super::Error;

/// Where each position of the zigzag sequence (T.81, figure A.6) lies in a
/// block's rows. Those past the block's end, as far as 255 places from a place
/// in it, count as the last.
pub(super) const ZIGZAG: [u8; 64 + 255] = {
    #[rustfmt::skip]
    let places = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut all = [63; 64 + 255];
    let mut k = 0;
    while k < places.len() {
        all[k] = places[k];
        k += 1;
    }
    all
};

/// A block's quantized coefficients, in rows.
pub(super) type Coefficients = [i16; 64];

/// A block as scans have coded it so far.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) coefficients: Coefficients,
    /// Bit k is set while the coefficient at place k > 0 of the zigzag sequence
    /// is not 0; from [`decode_block`], only the last place's is.
    pub(super) nonzero: u64,
}

/// A block that no scan has coded.
pub(super) const EMPTY: Block = Block {
    coefficients: [0; 64],
    nonzero: 0,
};

impl Block {
    /// Sets the coefficient at place `k` of the zigzag sequence, the last one
    /// for a run past the block's end. O(1).
    #[inline(always)]
    pub(super) fn set(&mut self, k: usize, value: i16) {
        let k = k.min(63);
        self.coefficients[usize::from(ZIGZAG[k] & 63)] = value;
        self.nonzero |= 1 << k;
        if value == 0 {
            self.nonzero ^= 1 << k;
        }
    }

    /// The last place of the zigzag sequence with a coefficient that is not 0,
    /// or 0. O(1).
    #[inline(always)]
    pub(super) fn last(&self) -> usize {
        63 - (self.nonzero | 1).leading_zeros() as usize
    }
}

/// How many bits [`Table::lookup`] resolves in one step.
const LOOKAHEAD: u32 = 9;

/// A Huffman table (annex C) built for decoding, whose symbols are a run and
/// the size of a number.
pub(super) struct Table {
    /// What the next [`LOOKAHEAD`] bits start with: in bits 16 to 31 the number,
    /// in bits 8 to 15 one more than its run, and in bits 0 to 7 the length of it
    /// and its code. Where the number has no bits, or does not fit, it is 0, and
    /// bits 8 to 15 hold the symbol and bits 0 to 7 the code's length. 0 for a
    /// longer code.
    lookup: [u32; 1 << LOOKAHEAD],
    /// For each length from 1 to 16, the largest code of that length, or
    /// −1, and the offset from a code to its symbol's index.
    max_code: [i32; 17],
    offset: [i32; 17],
    symbols: [u8; 256],
}

/// The number that `size` ≤ 15 bits give, as T.81's EXTEND makes it signed.
/// O(1).
#[inline(always)]
pub(super) fn extended(bits: u32, size: u32) -> i32 {
    let below = if bits >> (size - 1) == 0 {
        (1 << size) - 1
    } else {
        0
    };
    bits as i32 - below
}

impl Table {
    /// Builds a table from a DHT segment's 16 counts of codes per length
    /// and its symbols, rejecting counts that overflow a length or make a code
    /// of all ones, and DC symbols past 15. O(symbols + 2^LOOKAHEAD).
    pub(super) fn new(counts: &[u8; 16], symbols: &[u8], dc: bool) -> Result<Table, Error> {
        if counts.iter().map(|&n| n as usize).sum::<usize>() != symbols.len() || symbols.len() > 256
        {
            return Err(Error::Corrupt("invalid Huffman table"));
        }
        if dc && symbols.iter().any(|&symbol| symbol > 15) {
            return Err(Error::Corrupt("invalid Huffman table"));
        }
        let mut table = Table {
            lookup: [0; 1 << LOOKAHEAD],
            max_code: [-1; 17],
            offset: [0; 17],
            symbols: [0; 256],
        };
        table.symbols[..symbols.len()].copy_from_slice(symbols);
        let mut code = 0i32;
        let mut index = 0;
        // The entries filled: codes come in the order of their first bits.
        let mut filled = 0;
        for length in 1..=16 {
            let count = counts[length - 1] as i32;
            if count > 0 {
                table.offset[length] = index - code;
                code += count;
                table.max_code[length] = code - 1;
                // No code may be all ones.
                if code >= 1 << length {
                    return Err(Error::Corrupt("invalid Huffman table"));
                }
                if length as u32 <= LOOKAHEAD {
                    for &symbol in &symbols[index as usize..][..count as usize] {
                        let after = &mut table.lookup[filled..][..1 << (LOOKAHEAD - length as u32)];
                        fill(after, symbol, length as u32);
                        filled += after.len();
                    }
                }
                index += count;
            }
            code <<= 1;
        }
        Ok(table)
    }

    /// The entry, as in `lookup`, of the code of more than [`LOOKAHEAD`] bits
    /// that `word` starts with, 0 when none does. O(16).
    #[inline(never)]
    fn longer(&self, word: u64) -> u32 {
        for length in LOOKAHEAD as usize + 1..=16 {
            let code = (word >> (64 - length)) as i32;
            if code <= self.max_code[length] {
                let symbol = self.symbols[(code + self.offset[length]) as usize];
                return unresolved(symbol, length as u32);
            }
        }
        0
    }

    /// Decodes a symbol: one more than its run, and the number after it, 0 where
    /// that has no bits. Leaves at least 1 bit available. O(1), or O(16) for codes
    /// over [`LOOKAHEAD`] bits.
    #[inline(always)]
    pub(super) fn decode(&self, reader: &mut BitReader) -> Result<(u8, i32), Error> {
        let entry = self.start(reader);
        let (places, number) = resolved(entry);
        if number == 0 {
            return self.finish(entry, reader);
        }
        Ok((places, number))
    }

    /// The entry of `lookup` for the next bits, passing over the length it holds.
    /// O(1).
    #[inline(always)]
    fn start(&self, reader: &mut BitReader) -> u32 {
        reader.need();
        let entry = self.lookup[(reader.word >> (64 - LOOKAHEAD)) as usize];
        reader.consume(entry & 0xff);
        entry
    }

    /// What [`Table::decode`] gives where [`Table::start`] gave an `entry` without
    /// a number. O(16).
    #[inline(always)]
    fn finish(&self, mut entry: u32, reader: &mut BitReader) -> Result<(u8, i32), Error> {
        if entry == 0 {
            entry = self.longer(reader.word);
            if entry == 0 {
                return Err(Error::Corrupt("invalid Huffman code"));
            }
            reader.consume(entry & 0xff);
        }
        let (run, size) = ((entry >> 12) as u8, entry >> 8 & 15);
        let mut number = 0;
        if size != 0 {
            number = extended((reader.word >> (64 - size)) as u32, size);
            reader.consume(size);
        }
        Ok((run + 1, number))
    }
}

/// The places that an entry of [`Table::lookup`] passes and the number at the last
/// of them, or 0 where it holds the symbol instead. O(1).
#[inline(always)]
fn resolved(entry: u32) -> (u8, i32) {
    ((entry >> 8) as u8, entry as i32 >> 16)
}

/// The entry, as in [`Table::lookup`], of `symbol`, whose code has `length`
/// bits, without its number. O(1).
fn unresolved(symbol: u8, length: u32) -> u32 {
    u32::from(symbol) << 8 | length
}

/// Fills the `entries` of [`Table::lookup`] that start with `symbol`'s code of
/// `length` bits. O(entries).
fn fill(entries: &mut [u32], symbol: u8, length: u32) {
    let (run, size) = (u32::from(symbol >> 4), u32::from(symbol & 15));
    if size == 0 || length + size > LOOKAHEAD {
        entries.fill(unresolved(symbol, length));
        return;
    }
    let numbers = entries.chunks_exact_mut(1 << (LOOKAHEAD - length - size));
    for (bits, entries) in numbers.enumerate() {
        let number = extended(bits as u32, size) as u32;
        entries.fill(number << 16 | (run + 1) << 8 | (length + size));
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
#[derive(Clone, Copy)]
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bits, the next at bit 63, `count` of them.
    word: u64,
    count: u32,
    /// Zero bits supplied after the segment's end, the last `padding` of
    /// those.
    padding: u32,
}

/// Bit 7 of each byte.
const HIGH_BITS: u64 = u64::from_ne_bytes([0x80; 8]);

/// Whether a byte of `word` is 0xff. O(1).
#[inline(always)]
fn holds_ff(word: u64) -> bool {
    // Bit 7 of a byte that adding 1 clears, or of one after it.
    word & !word.wrapping_add(HIGH_BITS >> 7) & HIGH_BITS != 0
}

impl<'a> BitReader<'a> {
    pub(super) fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            word: 0,
            count: 0,
            padding: 0,
        }
    }

    /// Where the reader stands in the data: at the marker ending the
    /// segment once it has found it.
    pub(super) fn position(&self) -> usize {
        self.pos
    }

    /// Makes at least 32 bits available. O(1).
    #[inline(always)]
    fn need(&mut self) {
        if self.count < 32 {
            if let Some(next) = self.data.get(self.pos..self.pos.wrapping_add(8))
                && let next = u64::from_be_bytes(next.try_into().unwrap())
                && !holds_ff(next)
            {
                self.word |= next >> self.count;
                self.pos += (63 - self.count as usize) / 8;
                // Whole bytes more, 56 to 63 in all.
                self.count |= 56;
            } else {
                *self = self.crawled();
            }
        }
    }

    /// The reader with at least 57 bits, read byte by byte. O(1).
    #[inline(never)]
    fn crawled(mut self) -> Self {
        while self.count <= 56 {
            let mut byte = 0;
            match self.data.get(self.pos..).unwrap_or_default() {
                [0xff, 0, ..] => {
                    byte = 0xff;
                    self.pos += 2;
                }
                [0xff, ..] | [] => self.padding += 8,
                [next, ..] => {
                    byte = *next;
                    self.pos += 1;
                }
            }
            self.word |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
        self
    }

    /// Passes over the next `n` bits, which are available. O(1).
    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.word <<= n;
        self.count -= n;
    }

    /// Reads `n` ≤ 16 bits. O(1).
    #[inline(always)]
    pub(super) fn bits(&mut self, n: u32) -> u32 {
        self.need();
        let value = (self.word >> 32) as u32;
        self.consume(n);
        (u64::from(value) >> (32 - n)) as u32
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
        (self.word, self.count, self.padding) = (0, 0, 0);
        loop {
            // Eight bytes at a time while they hold no marker's first.
            while let Some(&bytes) = self.data.get(self.pos..)?.first_chunk()
                && !holds_ff(u64::from_ne_bytes(bytes))
            {
                self.pos += 8;
            }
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

/// Decodes a sequential `block`, updating the DC prediction. Expects
/// `block.coefficients[1..64]` to be zero beforehand (preserved by sparse
/// zeroing for DC-only blocks). Uses an inline EOB fast exit. O(64).
#[inline(always)]
pub(super) fn decode_block(
    reader: &mut BitReader,
    dc: &Table,
    ac: &Table,
    prediction: &mut i32,
    block: &mut Block,
) -> Result<(), Error> {
    let mut bits = *reader;
    let (_, difference) = dc.decode(&mut bits)?;
    *prediction = prediction.wrapping_add(difference);
    block.coefficients[0] = *prediction as i16;
    let mut last = 0;
    while last < 63 {
        let entry = ac.start(&mut bits);
        let (mut places, mut number) = resolved(entry);
        if number == 0 {
            if entry != 0 && (entry >> 8) == 0 {
                break;
            }
            (places, number) = ac.finish(entry, &mut bits)?;
            if number == 0 && places != 16 {
                break;
            }
        }
        // At the end of a run of zeros stands one more.
        last += usize::from(places);
        block.coefficients[usize::from(ZIGZAG[last] & 63)] = number as i16;
    }
    *reader = bits;
    block.nonzero = 1 << last.min(63);
    Ok(())
}

/// Decodes a sequential block keeping only its DC coefficient, parsing and
/// discarding AC symbols without touching `block.coefficients[1..64]`. Leaves
/// `block.nonzero == 0` so sparse zeroing skips it. O(64).
#[inline(always)]
pub(super) fn decode_block_dc_only(
    reader: &mut BitReader,
    dc: &Table,
    ac: &Table,
    prediction: &mut i32,
    block: &mut Block,
) -> Result<(), Error> {
    let mut bits = *reader;
    let (_, difference) = dc.decode(&mut bits)?;
    *prediction = prediction.wrapping_add(difference);
    block.coefficients[0] = *prediction as i16;
    let mut last = 0;
    while last < 63 {
        let entry = ac.start(&mut bits);
        let (mut places, mut number) = resolved(entry);
        if number == 0 {
            if entry != 0 && (entry >> 8) == 0 {
                break;
            }
            (places, number) = ac.finish(entry, &mut bits)?;
            if number == 0 && places != 16 {
                break;
            }
        }
        last += usize::from(places);
    }
    *reader = bits;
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

/// Decodes what a progressive DC scan codes of a block's first coefficient: the
/// value whose lowest bit is bit `low`, or with no table, bit `low` alone. O(1).
#[inline(always)]
pub(super) fn decode_dc(
    reader: &mut BitReader,
    dc: Option<&Table>,
    low: u32,
    prediction: &mut i32,
    coefficient: &mut i16,
) -> Result<(), Error> {
    if let Some(dc) = dc {
        let (_, difference) = dc.decode(reader)?;
        // djpeg rejects a prediction that overflows 32 bits.
        *prediction = prediction
            .checked_add(difference)
            .ok_or(Error::Corrupt("DC coefficient overflow"))?;
        *coefficient = (*prediction << low) as i16;
    } else {
        *coefficient |= (reader.bits(1) << low) as i16;
    }
    Ok(())
}

/// The length of the end-of-band run that a symbol without a number starts,
/// `places` one more than its high 4 bits r, this block's band included: 2^r and r
/// more bits (T.81, table G.1). O(1).
#[inline(always)]
fn end_of_bands(reader: &mut BitReader, places: u8) -> u32 {
    let run = u32::from(places) - 1;
    (1 << run) + reader.bits(run)
}

/// Decodes a progressive AC first scan's band of `blocks` (T.81, G.1.2.2), the
/// first `end_run` of which it codes nothing of, and leaves how many follow of
/// which that is so. O(b + c) for the b blocks and the c coefficients it codes.
pub(super) fn decode_ac_first(
    reader: &mut BitReader,
    ac: &Table,
    band: Band,
    end_run: &mut u32,
    blocks: &mut [Block],
) -> Result<(), Error> {
    let mut bits = *reader;
    let mut next = *end_run as usize;
    while let Some(block) = blocks.get_mut(next) {
        next += 1;
        // The last place of the band that is known.
        let mut last = band.start - 1;
        while last < band.end {
            let entry = ac.start(&mut bits);
            let (mut places, mut number) = resolved(entry);
            if number == 0 {
                (places, number) = ac.finish(entry, &mut bits)?;
                if number == 0 && places != 16 {
                    next += end_of_bands(&mut bits, places) as usize - 1;
                    break;
                }
            }
            last += usize::from(places);
            if number != 0 {
                block.set(last, (number << band.low) as i16);
            }
        }
    }
    *end_run = (next - blocks.len()) as u32;
    *reader = bits;
    Ok(())
}

/// Reads the bit below the known ones, `unit`, of each coefficient whose place in
/// the zigzag sequence is set in `places`, none of them 0. O(`places` set).
#[inline(always)]
fn correct(coefficients: &mut Coefficients, mut places: u64, unit: i16, reader: &mut BitReader) {
    while places != 0 {
        let k = places.trailing_zeros() as usize;
        places &= places - 1;
        reader.need();
        let bit = reader.word >> 63;
        reader.consume(1);
        if bit == 1 {
            let coefficient = &mut coefficients[usize::from(ZIGZAG[k] & 63)];
            // As djpeg, a scan that codes the bit again changes nothing.
            if *coefficient & unit == 0 {
                let away = if *coefficient < 0 { -unit } else { unit };
                *coefficient = coefficient.wrapping_add(away);
            }
        }
    }
}

/// Decodes a progressive AC refinement scan's band of `blocks` (T.81, G.1.2.3):
/// a correction bit for each coefficient that is not 0, and new ones of magnitude
/// 1 at the low bit, none in the first `end_run` blocks; and leaves how many follow
/// without new ones. O(b + c) for the b blocks and the c coefficients it codes or
/// corrects.
pub(super) fn decode_ac_refine(
    reader: &mut BitReader,
    ac: &Table,
    band: Band,
    end_run: &mut u32,
    blocks: &mut [Block],
) -> Result<(), Error> {
    let unit = 1i16 << band.low;
    // Where a coefficient past the band lands.
    let past = (band.end + 1).min(63);
    let mut bits = *reader;
    let mut without = *end_run;
    for block in blocks {
        // The band's coefficients not yet passed.
        let mut left = u64::MAX >> (63 - band.end) & u64::MAX << band.start;
        while without == 0 && left != 0 {
            let entry = ac.start(&mut bits);
            let (mut places, mut number) = resolved(entry);
            if number == 0 {
                (places, number) = ac.finish(entry, &mut bits)?;
                if number == 0 && places != 16 {
                    without = end_of_bands(&mut bits, places);
                    break;
                }
            }
            // The first of these is the new coefficient's place, or the last of
            // the 16 zeros'; none is left when it lies past the band.
            let mut zeros = left & !block.nonzero;
            for _ in 1..places {
                zeros &= zeros.wrapping_sub(1);
            }
            let passed = zeros ^ zeros.wrapping_sub(1);
            let corrected = left & passed & block.nonzero;
            correct(&mut block.coefficients, corrected, unit, &mut bits);
            left &= !passed;
            if number != 0 {
                let k = past.min(zeros.trailing_zeros() as usize);
                let value = if number < 0 { -unit } else { unit };
                block.coefficients[usize::from(ZIGZAG[k] & 63)] = value;
                block.nonzero |= 1 << k;
            }
        }
        if without > 0 {
            let corrected = left & block.nonzero;
            correct(&mut block.coefficients, corrected, unit, &mut bits);
            without -= 1;
        }
    }
    *end_run = without;
    *reader = bits;
    Ok(())
}
