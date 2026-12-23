//! The DEFLATE encoder (RFC 1951), in a zlib stream (RFC 1950).
//!
//! The input is parsed 128 KiB at a time into literals and copies, as the
//! shortest path from its start to its end, where a step costs the bits that
//! its symbols take. Neighbouring pieces with alike statistics form a block,
//! which is parsed again by what its own codes cost, and written with these
//! or the fixed ones.

use std::ops::Range;

use super::bits::Writer;
use super::checksum::adler32;
use super::entropy::{FINE, add, price, smoothed, symbol_costs};
use super::huffman::{Code, MAX_LENGTH, code_lengths};
use super::inflate::{
    CODE_LENGTH_ORDER, DISTANCE_BASE, DISTANCE_EXTRA, LENGTH_BASE, LENGTH_EXTRA, WINDOW,
    fixed_lengths,
};
use super::matches::Matches;

/// The input bytes parsed at once.
const PART: usize = 128 << 10;

/// The literals and copies that a block has at least, but for the last.
const PIECE: usize = 1024;

/// The shortest and the longest copy.
const COPIES: Range<u32> = 3..259;
const LONGEST: u32 = COPIES.end - 1;

/// The literal/length symbols, and the distance symbols.
const ALPHABETS: [usize; 2] = [286, 30];

/// The symbol that ends a block; those of lengths follow it.
const END: usize = 256;

/// A literal byte or a copy; one past [`LONGEST`] is written as several.
#[derive(Clone, Copy)]
enum Step {
    Literal(u8),
    Copy { length: u32, distance: u32 },
}

/// Compresses `data` into a zlib stream. Data that nothing shortens grows
/// by a few bytes in a thousand. O(n) for n bytes: at each, up to 32 earlier
/// positions are compared, and copies of up to 258 bytes weighed.
pub fn to_zlib(data: &[u8]) -> Vec<u8> {
    let mut out = Writer::default();
    // DEFLATE with its largest window, no dictionary, the slowest level.
    out.bits(0xda78, 16);
    let mut matches = Matches::new(data, WINDOW);
    let parts = data.len().div_ceil(PART).max(1);
    for part in 0..parts {
        let range = part * PART..data.len().min((part + 1) * PART);
        matches.find(range.clone());
        // At first a literal costs 6 bits, a length or a distance 5.
        let mut costs = ALPHABETS.map(|symbols| vec![5 * FINE; symbols]);
        costs[0][..END].fill(6 * FINE);
        let steps = parse(data, range.clone(), &matches, &costs);
        for (block, counts) in blocks(range.start, &steps) {
            let costs = counts.map(|counts| symbol_costs(&counts));
            let last = block.end == data.len();
            let steps = parse(data, block, &matches, &costs);
            write_block(&mut out, &steps, last);
        }
    }
    let mut out = std::mem::take(out.align());
    out.extend(adler32(1, data).to_be_bytes());
    out
}

/// A length or distance as its place among the symbols that start at
/// `bases`, and the rest, for its extra bits. O(1).
fn symbol(bases: &[u16], value: u32) -> (usize, u32) {
    let symbol = bases.partition_point(|&base| u32::from(base) <= value) - 1;
    (symbol, value - u32::from(bases[symbol]))
}

/// The steps that cost the least for `range` of `data`, by the costs of the
/// literal/length and distance symbols in [`FINE`]s. O(n) for n bytes, each
/// with copies of up to 258 bytes.
fn parse(data: &[u8], range: Range<usize>, matches: &Matches, costs: &[Vec<u32>; 2]) -> Vec<Step> {
    let block = &data[range.clone()];
    let lengths = COPIES.map(|length| {
        let (symbol, _) = symbol(&LENGTH_BASE, length);
        costs[0][END + 1 + symbol] + u32::from(LENGTH_EXTRA[symbol]) * FINE
    });
    let lengths: Vec<u32> = lengths.collect();
    // The least that each position costs, and the length and distance of
    // the step to it: a literal's 1 and 0.
    let mut nodes = vec![(u32::MAX, 1, 0); block.len() + 1];
    nodes[0].0 = 0;
    let mut at = 0;
    while at < block.len() {
        let (cost, ..) = nodes[at];
        let mut step = |length: u32, distance: u32, more: u32| {
            let next = &mut nodes[at + length as usize];
            if cost + more < next.0 {
                *next = (cost + more, length, distance);
            }
        };
        step(1, 0, costs[0][usize::from(block[at])]);
        let mut shortest = COPIES.start;
        let mut passed = 1;
        for found in matches.at(range.start + at) {
            // A copy ends with the block.
            let longest = found.length.min((block.len() - at) as u32);
            let (symbol, _) = symbol(&DISTANCE_BASE, found.distance);
            let distance = costs[1][symbol] + u32::from(DISTANCE_EXTRA[symbol]) * FINE;
            for length in shortest..COPIES.end.min(longest + 1) {
                let cost = lengths[(length - COPIES.start) as usize];
                step(length, found.distance, cost + distance);
            }
            shortest = longest + 1;
            if longest > LONGEST {
                // Taken whole, as several copies.
                let copies = longest.div_ceil(LONGEST);
                let cost = lengths[lengths.len() - 1] + distance;
                step(longest, found.distance, copies * cost);
                passed = longest as usize;
            }
        }
        at += passed;
    }
    // Back from the end.
    let mut steps = Vec::new();
    let mut at = block.len();
    while at > 0 {
        let (_, length, distance) = nodes[at];
        at -= length as usize;
        steps.push(match distance {
            0 => Step::Literal(block[at]),
            _ => Step::Copy { length, distance },
        });
    }
    steps.reverse();
    steps
}

/// The lengths of the copies that a copy of `length` bytes is written as.
/// O(c) for c copies.
fn copies(mut length: u32) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        // Leaves none or enough for another copy.
        let mut part = length.min(LONGEST);
        if (1..COPIES.start).contains(&(length - part)) {
            part -= COPIES.start;
        }
        length -= part;
        (part > 0).then_some(part)
    })
}

/// How often the literal/length and the distance symbols of `steps` occur.
/// O(n) for n steps and copies.
fn count(steps: &[Step]) -> [Vec<u32>; 2] {
    let mut counts = ALPHABETS.map(|symbols| vec![0; symbols]);
    for step in steps {
        match *step {
            Step::Literal(byte) => counts[0][usize::from(byte)] += 1,
            Step::Copy { length, distance } => {
                for length in copies(length) {
                    counts[0][END + 1 + symbol(&LENGTH_BASE, length).0] += 1;
                    counts[1][symbol(&DISTANCE_BASE, distance).0] += 1;
                }
            }
        }
    }
    counts
}

/// The bytes from `start` on that `steps` give, cut into blocks wherever two
/// cost less than one, and how often each block's symbols occur. O(n) for n
/// steps.
fn blocks(start: usize, steps: &[Step]) -> Vec<(Range<usize>, [Vec<u32>; 2])> {
    let price = |counts: &[Vec<u32>; 2]| price(&counts[0]) + price(&counts[1]);
    let mut blocks = vec![(start..start, count(&[]))];
    for piece in steps.chunks(PIECE) {
        let own = count(piece);
        let bytes = piece.iter().map(|step| match *step {
            Step::Literal(_) => 1,
            Step::Copy { length, .. } => length as usize,
        });
        let bytes: usize = bytes.sum();
        let (block, counts) = blocks.last_mut().expect("a block");
        let mut both = own.clone();
        for (both, counts) in both.iter_mut().zip(&*counts) {
            add(both, counts);
        }
        let end = block.end + bytes;
        if price(&both) > price(counts) + price(&own) {
            let start = block.end;
            blocks.push((start..end, own));
        } else {
            (block.end, *counts) = (end, both);
        }
    }
    blocks
}

/// Writes one block of `steps`, the stream's last or not, with codes of its
/// own or the fixed ones, whichever takes less. O(n) for n steps.
fn write_block(out: &mut Writer, steps: &[Step], last: bool) {
    let mut counts = count(steps);
    counts[0][END] = 1;
    let mut own = (counts.each_ref()).map(|counts| code_lengths(&smoothed(counts), MAX_LENGTH));
    if counts[1].iter().all(|&count| count == 0) {
        // One distance code at least is written.
        own[1][0] = 1;
    }
    for lengths in &mut own {
        let last = lengths.iter().rposition(|&length| length > 0);
        lengths.truncate(last.expect("a length") + 1);
    }
    // The lengths of both codes, as symbols with a code of their own.
    let symbols = length_symbols(&own.concat());
    let mut each = [0; 19];
    for &(symbol, ..) in &symbols {
        each[symbol] += 1;
    }
    let lengths = code_lengths(&each, 7);
    let order = CODE_LENGTH_ORDER;
    let end = order.iter().rposition(|&symbol| lengths[symbol] > 0);
    let order = &order[..(end.expect("a length") + 1).max(4)];
    let header = symbols
        .iter()
        .map(|&(symbol, _, bits)| u32::from(lengths[symbol]) + bits);
    let header = 5 + 5 + 4 + 3 * order.len() as u32 + header.sum::<u32>();
    let bits = |code: &[Vec<u8>; 2]| -> u32 {
        let pairs = code.iter().zip(&counts);
        let pairs = pairs.flat_map(|(lengths, counts)| lengths.iter().zip(counts));
        pairs
            .map(|(&length, &count)| u32::from(length) * count)
            .sum()
    };
    let (literals, distances) = fixed_lengths();
    let fixed = [literals.to_vec(), distances.to_vec()];
    out.bits(last.into(), 1);
    let codes = if bits(&fixed) <= header + bits(&own) {
        out.bits(1, 2);
        fixed
    } else {
        out.bits(2, 2);
        out.bits(own[0].len() as u32 - 257, 5);
        out.bits(own[1].len() as u32 - 1, 5);
        out.bits(order.len() as u32 - 4, 4);
        for &symbol in order {
            out.bits(lengths[symbol].into(), 3);
        }
        let code = Code::new(lengths);
        for (symbol, extra, bits) in symbols {
            code.write(out, symbol);
            out.bits(extra, bits);
        }
        own
    };
    let [literals, distances] = codes.map(Code::new);
    for step in steps {
        match *step {
            Step::Literal(byte) => literals.write(out, byte.into()),
            Step::Copy { length, distance } => {
                for length in copies(length) {
                    let (length, extra) = symbol(&LENGTH_BASE, length);
                    literals.write(out, END + 1 + length);
                    out.bits(extra, LENGTH_EXTRA[length].into());
                    let (distance, extra) = symbol(&DISTANCE_BASE, distance);
                    distances.write(out, distance);
                    out.bits(extra, DISTANCE_EXTRA[distance].into());
                }
            }
        }
    }
    literals.write(out, END);
}

/// Code lengths as the symbols that stand for them, each with its extra
/// bits and how many they are (section 3.2.7). O(n) for n lengths.
fn length_symbols(lengths: &[u8]) -> Vec<(usize, u32, u32)> {
    let mut symbols = Vec::new();
    for run in lengths.chunk_by(|a, b| a == b) {
        let length = usize::from(run[0]);
        let mut left = run.len() as u32;
        if length > 0 {
            symbols.push((length, 0, 0));
            left -= 1;
        }
        while left > 0 {
            let (symbol, least, bits) = match (length, left) {
                (_, ..3) => (length, 1, 0),
                (0, 11..) => (18, 11, 7),
                (0, _) => (17, 3, 3),
                _ => (16, 3, 2),
            };
            let part = left.min(least + (1 << bits) - 1);
            symbols.push((symbol, part - least, bits));
            left -= part;
        }
    }
    symbols
}

#[cfg(test)]
mod tests {
    use super::super::matches::tests::{random, samples};
    use super::super::{Inflate, Limits};
    use super::*;

    #[test]
    fn writes_streams_that_inflate_reads() {
        for data in samples() {
            let stream = to_zlib(&data);
            let mut read = vec![0; data.len() + 1];
            let progress = Inflate::zlib(Limits::font(stream.len())).decompress(&stream, &mut read);
            let progress = progress.unwrap();
            assert!(progress.done && progress.consumed == stream.len());
            assert!(read[..progress.produced] == data, "{} bytes", data.len());
            assert!(stream.len() <= data.len() * 1005 / 1000 + 50);
        }
    }

    #[test]
    fn cuts_blocks_where_the_bytes_change() {
        // Two halves of 16 bytes of their own, of four bits each.
        let half = |seed, first| random(seed, 16, 30_000).into_iter().map(move |b| b + first);
        let data: Vec<u8> = half(1, 0).chain(half(2, 100)).collect();
        // One code for both takes five bits a byte, 37.500 bytes in all.
        assert!(to_zlib(&data).len() < 34_000);
    }

    #[test]
    fn cuts_no_block_within_a_long_copy() {
        // 1.000 literals and 384 copies of the longest length: more than a
        // block has at least, and none of what is copied is matched itself.
        let data = random(4, 256, 1000).repeat(100);
        assert!(to_zlib(&data).len() < 1_700);
    }

    #[test]
    fn writes_code_lengths_as_repeats() {
        let lengths = [&[3; 9][..], &[0; 2], &[4], &[0; 150], &[5; 3]].concat();
        let expected = [
            (3, 0, 0),
            (16, 3, 2),
            (3, 0, 0),
            (3, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (4, 0, 0),
            (18, 127, 7),
            (18, 1, 7),
            (5, 0, 0),
            (5, 0, 0),
            (5, 0, 0),
        ];
        assert_eq!(length_symbols(&lengths), expected);
    }
}
