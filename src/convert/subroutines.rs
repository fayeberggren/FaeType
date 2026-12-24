//! Charstrings with what repeats among them as subroutines.
//!
//! A subroutine may hold any numbers and operators that follow each other, so
//! each of these is a symbol here. In rounds, two neighbours become one new
//! symbol wherever they occur, if they do more than once, and no less often than
//! the pairs that overlap them. Copies of a stretch are joined alike but near
//! their ends, and a round halves what repeats as often all along, so that in a
//! few rounds they are one symbol each. What is known to repeat, whole contours,
//! is one symbol from the start, and its own are joined once. Then the new symbols
//! that save bytes become subroutines, and the others are written out.

use std::cmp::Reverse;
use std::collections::HashMap;

use super::charstrings::{MAX_BYTES, number, size};

/// A number is [`NUMBER`] and its value, in units of 2^−grid, an operator
/// [`OPERATOR`] and its code, and a pair of symbols [`PAIR`] and its place.
pub const NUMBER: u32 = 1 << 26;
pub const OPERATOR: u32 = 1 << 27;
const PAIR: u32 = 1 << 28;

/// The symbol that stands for those that several charstrings share is this and
/// their place among such.
pub const SHARED: u32 = 1 << 29;

/// Added to a symbol that is with the next nowhere else, nor will be, and to one
/// of [`SHARED`] ones and the one before that.
pub const ALONE: u32 = 1 << 31;

/// Stands for no symbol.
pub const NOTHING: u32 = u32::MAX;

const RETURN: u8 = 11;
const ENDCHAR: u8 = 14;
const CALLGSUBR: u8 = 29;

/// The most rounds. Fonts take about ten.
const ROUNDS: usize = 32;

/// How deep the calls in a pair that is a subroutine may go. One that a long
/// charstring is cut into may have one more, and a second one within it, as one
/// that has only calls has room for 2^29 bytes: 10 for the 10 that there may be
/// (TN 5177, appendix B).
const DEPTH: u8 = 8;

/// The same of a pair within what charstrings share, so that the whole of that can
/// be a subroutine wherever it is, and isn't written out for each of them.
const INNER: u8 = 6;

/// The most bytes of a charstring and a subroutine, were each call [`CALL`]
/// bytes. With up to four each, they keep to [`MAX_BYTES`].
const LONG: u32 = MAX_BYTES as u32 / 2;
const CALL: u32 = 2;

/// The most subroutines that save bytes. Those that long charstrings are cut into
/// are four for each [`LONG`] bytes at most, and so 32.768 in the room of a font,
/// for the 65.535 that an INDEX holds.
const MANY: usize = 32_000;

/// Objects of an INDEX, one after another, and where each ends.
#[derive(Debug, Default)]
pub struct Objects {
    pub bytes: Vec<u8>,
    pub ends: Vec<usize>,
}

/// Two symbols that follow each other.
#[derive(Debug)]
struct Pair {
    parts: [u32; 2],
    /// How often they occur in the charstrings and in the other subroutines.
    uses: u32,
    /// Its bytes, with each subroutine in it as a call, or the most that fit here.
    bytes: u16,
    /// Whether it is a subroutine, and how deep the calls in it go.
    called: bool,
    depth: u8,
}

/// The place of the pair that `symbol` is.
fn place(symbol: u32) -> Option<usize> {
    symbol.checked_sub(PAIR).map(|place| place as usize)
}

/// The pairs in `glyphs`' symbols and what they are made of, and the bits of a
/// number below the font unit.
struct Pairs {
    list: Vec<Pair>,
    /// Where those end that repeat within what charstrings share, and after them those
    /// that only join these to the wholes.
    inner: [usize; 2],
    /// The subroutine that long charstrings have for a pair that is none.
    others: HashMap<u32, u32>,
    grid: u32,
}

impl Pairs {
    fn add(&mut self, parts: [u32; 2], uses: u32, bytes: u32) -> u32 {
        let count = self.list.len();
        if count == self.list.capacity() {
            self.list.reserve_exact(count / 4 + 64);
        }
        self.list.push(Pair {
            parts,
            uses,
            bytes: bytes as u16,
            called: false,
            depth: 0,
        });
        PAIR + count as u32
    }

    /// Joins what repeats in the symbols of `glyphs`. Each pair comes after
    /// those that it is made of. O(s) for s symbols, in [`ROUNDS`] at most.
    fn join(&mut self, glyphs: &mut [Vec<u32>]) {
        // By a pair's hash, how often it occurs, and then the symbol it became.
        // Pairs that meet are counted together, and all but one of them wait.
        let mut many = glyphs.iter().map(Vec::len).sum::<usize>();
        let bits = many.max(2).ilog2();
        let mut table = vec![0u32; 1 << bits];
        let slot = |[a, b]: [u32; 2]| {
            let hash = (u64::from(a).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b))
                .wrapping_mul(0xd6e8_feb8_6659_fd93);
            (hash >> (64 - bits)) as usize
        };
        for _ in 0..ROUNDS {
            table.fill(0);
            for symbols in &*glyphs {
                for pair in symbols.windows(2).filter(|pair| pair[0] < ALONE) {
                    table[slot([pair[0], pair[1] & !ALONE])] += 1;
                }
            }
            let mut left = 0;
            for symbols in &mut *glyphs {
                // The pair at a place, its slot, and its count.
                let look = |symbols: &[u32], table: &[u32], list: &[Pair], at: usize| match symbols
                    [at..]
                {
                    [a, b, ..] if a < ALONE => {
                        let parts = [a, b & !ALONE];
                        let slot = slot(parts);
                        let count = table[slot];
                        let count = place(count).map_or(count, |pair| list[pair].uses);
                        (parts, slot, count)
                    }
                    _ => ([0; 2], 0, 0),
                };
                let (mut at, mut end, mut before) = (0, 0, 0);
                let mut here = look(symbols, &table, &self.list, 0);
                while at < symbols.len() {
                    let after = look(symbols, &table, &self.list, at + 1);
                    let (parts, slot, count) = here;
                    symbols[end] = symbols[at] | if count == 1 { ALONE } else { 0 };
                    end += 1;
                    if count >= 2.max(before).max(after.2) {
                        if place(table[slot]).is_none() {
                            table[slot] = self.add(parts, count, 0);
                        }
                        if self.list[(table[slot] - PAIR) as usize].parts == parts {
                            symbols[end - 1] = table[slot] | symbols[at + 1] & ALONE;
                            (at, before) = (at + 2, after.2);
                            here = look(symbols, &table, &self.list, at);
                            continue;
                        }
                    }
                    (at, before, here) = (at + 1, count, after);
                }
                symbols.truncate(end);
                if symbols.capacity() > 2 * end {
                    symbols.shrink_to_fit();
                }
                left += end;
            }
            // The little that goes is not worth another round.
            if many - left <= left / 256 {
                break;
            }
            many = left;
        }
    }

    /// The bytes of `symbols`, with each subroutine as a call. O(s) for s symbols.
    fn bytes(&self, symbols: &[u32]) -> u32 {
        let bytes = |&symbol: &u32| match place(symbol).map(|at| &self.list[at]) {
            Some(pair) if pair.called => CALL,
            Some(pair) => pair.bytes.into(),
            None if symbol < OPERATOR => size(symbol as i32 - NUMBER as i32, self.grid),
            None => 1,
        };
        symbols.iter().map(bytes).sum()
    }

    /// Counts the uses of each pair. O(s + p) for s symbols and p pairs.
    fn count(&mut self, glyphs: &[Vec<u32>]) {
        self.list.iter_mut().for_each(|pair| pair.uses = 0);
        for at in glyphs.iter().flatten().filter_map(|&symbol| place(symbol)) {
            self.list[at].uses += 1;
        }
        for at in (0..self.list.len()).rev() {
            let pair = &self.list[at];
            let uses = if pair.called {
                pair.uses.min(1)
            } else {
                pair.uses
            };
            for part in pair.parts.into_iter().filter_map(place) {
                self.list[part].uses += uses;
            }
        }
    }

    /// Has the pairs called that save bytes so, or the [`MANY`] or fewer that save
    /// more than a bar, but those of more than [`LONG`] bytes. O(s + p) for s symbols
    /// and p pairs, each time that the bar is put up by its height.
    fn choose(&mut self, glyphs: &[Vec<u32>]) {
        // One takes an offset too, of two bytes or more, and CFF's last operator.
        let mut bar = 3;
        // The uses hang on what is called, and that on the uses.
        for round in 1.. {
            self.count(glyphs);
            let mut many = 0;
            for at in 0..self.list.len() {
                let parts = self.list[at].parts;
                let bytes = self.bytes(&parts);
                let depths = parts.into_iter().filter_map(place).map(|part| {
                    let part = &self.list[part];
                    part.depth + u8::from(part.called)
                });
                let depth = depths.max().unwrap_or(0);
                let most = match self.inner {
                    [end, _] if at < end => INNER,
                    [_, end] if at < end => 0,
                    _ => DEPTH,
                };
                let pair = &mut self.list[at];
                let [uses, own] = [pair.uses, bytes].map(u64::from);
                let saves = uses * own > own + 3 * uses + bar;
                pair.bytes = bytes.min(u16::MAX.into()) as u16;
                pair.depth = depth;
                pair.called = saves && depth < most && bytes <= LONG;
                many += usize::from(pair.called);
            }
            if round >= 3 {
                if many <= MANY {
                    break;
                }
                bar *= 2;
            }
        }
    }

    /// Joins neighbours of `symbols` for as long as two take `most` bytes or fewer.
    /// O(s) for s symbols.
    fn fold(&mut self, symbols: &mut Vec<u32>, most: u32) {
        let mut before = usize::MAX;
        while symbols.len() < before {
            before = symbols.len();
            let mut end = 0;
            for at in (0..before).step_by(2) {
                let own = &symbols[at..before.min(at + 2)];
                let bytes = self.bytes(own);
                let joined = match *own {
                    [a, b] if bytes <= most => [self.add([a, b], 1, bytes)].to_vec(),
                    _ => own.to_vec(),
                };
                symbols[end..end + joined.len()].copy_from_slice(&joined);
                end += joined.len();
            }
            symbols.truncate(end);
        }
    }

    /// `symbol` as a subroutine for the long charstrings: where it is a pair that is
    /// none, another one like it, the same each time. Calls in others go no deeper so.
    /// O(1).
    fn called(&mut self, symbol: u32) -> u32 {
        let Some(at) = place(symbol).filter(|&at| !self.list[at].called) else {
            return symbol;
        };
        if let Some(&other) = self.others.get(&symbol) {
            return other;
        }
        let Pair { parts, bytes, .. } = self.list[at];
        let other = self.add(parts, 0, bytes.into());
        self.list.last_mut().expect("the pair").called = true;
        self.others.insert(symbol, other);
        other
    }

    /// Appends `symbol`, or where it takes more than [`LONG`] bytes, the largest parts
    /// of it that don't, as subroutines. O(p) for the p pairs in it that do.
    fn open(&mut self, symbol: u32, out: &mut Vec<u32>) {
        let long = |at: &usize| u32::from(self.list[*at].bytes) > LONG;
        let Some(at) = place(symbol).filter(long) else {
            return out.push(symbol);
        };
        for part in self.list[at].parts {
            let start = out.len();
            self.open(part, out);
            if out.len() == start + 1 {
                out[start] = self.called(part);
            }
        }
    }

    /// Cuts the symbols of a charstring that takes more than [`LONG`] bytes into
    /// subroutines. O(s + p) for s symbols and the p pairs in them that do too.
    fn cut(&mut self, symbols: &mut Vec<u32>) {
        if self.bytes(symbols) <= LONG {
            return;
        }
        let mut opened = Vec::new();
        for &symbol in &*symbols {
            self.open(symbol, &mut opened);
        }
        *symbols = opened;
        if self.bytes(symbols) > LONG {
            self.fold(symbols, LONG);
            for symbol in symbols {
                *symbol = self.called(*symbol);
            }
        }
    }

    /// Appends `symbol`'s bytes, `calls` having the number of each pair that is a
    /// subroutine. O(b) for b bytes, as deep as there were rounds.
    fn put(&self, out: &mut Vec<u8>, symbol: u32, calls: &[i32]) {
        match place(symbol) {
            Some(at) if calls[at] != i32::MIN => {
                number(out, calls[at], 0);
                out.push(CALLGSUBR);
            }
            Some(at) => {
                for part in self.list[at].parts {
                    self.put(out, part, calls);
                }
            }
            None if symbol < OPERATOR => number(out, symbol as i32 - NUMBER as i32, self.grid),
            None => out.push((symbol - OPERATOR) as u8),
        }
    }
}

/// The charstrings of the symbols of `glyphs`, and of those that they have
/// `shared` out, and the global subroutines that they call, for CFF with the
/// operator that ends each. O(s + c log c) for s symbols and c subroutines.
pub fn write(
    mut glyphs: Vec<Vec<u32>>,
    shared: Vec<Vec<u32>>,
    grid: u32,
    cff2: bool,
) -> [Objects; 2] {
    let mut pairs = Pairs {
        list: Vec::new(),
        inner: [0; 2],
        others: HashMap::new(),
        grid,
    };
    let count = glyphs.len();
    if !shared.is_empty() {
        glyphs
            .iter_mut()
            .for_each(|symbols| symbols.retain(|symbol| *symbol != NOTHING));
        glyphs.extend(shared);
    }
    pairs.join(&mut glyphs);
    if glyphs.len() > count {
        let shared = glyphs.split_off(count);
        pairs.inner[0] = pairs.list.len();
        let whole = |mut symbols: Vec<u32>| {
            symbols.iter_mut().for_each(|symbol| *symbol &= !ALONE);
            pairs.fold(&mut symbols, u32::MAX);
            symbols[0]
        };
        let mut shared: Vec<u32> = shared.into_iter().map(whole).collect();
        pairs.inner[1] = pairs.list.len();
        // Subroutines from the start, so that what is within them counts once.
        shared
            .iter_mut()
            .for_each(|symbol| *symbol = pairs.called(*symbol));
        pairs.others.clear();
        for symbols in &mut glyphs {
            for at in 1..symbols.len() {
                if let Some(place) = (symbols[at] & !ALONE).checked_sub(SHARED) {
                    symbols[at] = shared[place as usize];
                    symbols[at - 1] &= !ALONE;
                }
            }
        }
        pairs.join(&mut glyphs);
    }
    glyphs
        .iter_mut()
        .flatten()
        .for_each(|symbol| *symbol &= !ALONE);
    pairs.choose(&glyphs);
    let known = pairs.list.len();
    for symbols in &mut glyphs {
        pairs.cut(symbols);
    }
    pairs.count(&glyphs);
    let called = |&at: &usize| pairs.list[at].called && pairs.list[at].uses > 0;
    let mut chosen: Vec<usize> = (0..pairs.list.len()).filter(called).collect();
    // Those called most have the shortest numbers, after those that must be.
    chosen.sort_by_key(|&at| (at < known, Reverse(pairs.list[at].uses)));
    let bias = match chosen.len() {
        ..1240 => 107,
        1240..33_900 => 1131,
        _ => 32_768,
    };
    // The numbers near 0 take one byte, and those up to 1.131 two.
    let mut numbers: Vec<i32> = (0..chosen.len() as i32).map(|at| at - bias).collect();
    numbers.sort_by_key(|number| number.unsigned_abs());
    // A pair without a number is written out.
    let mut calls = vec![i32::MIN; pairs.list.len()];
    let mut by_number = vec![0; chosen.len()];
    for (at, number) in chosen.into_iter().zip(numbers) {
        calls[at] = number;
        by_number[(number + bias) as usize] = at;
    }
    let mut subroutines = Objects::default();
    for at in by_number {
        for part in pairs.list[at].parts {
            pairs.put(&mut subroutines.bytes, part, &calls);
        }
        if !cff2 {
            subroutines.bytes.push(RETURN);
        }
        subroutines.ends.push(subroutines.bytes.len());
    }
    let mut charstrings = Objects::default();
    for symbols in glyphs {
        for symbol in symbols {
            pairs.put(&mut charstrings.bytes, symbol, &calls);
        }
        if !cff2 {
            charstrings.bytes.push(ENDCHAR);
        }
        charstrings.ends.push(charstrings.bytes.len());
    }
    [charstrings, subroutines]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes of charstring `code` with each call replaced by the
    /// subroutine's own, but its last if that is `end`, up to `depth` in each other.
    fn flat(code: &[u8], subroutines: &[&[u8]], end: Option<u8>, depth: u8, out: &mut Vec<u8>) {
        let bias = match subroutines.len() {
            ..1240 => 107,
            1240..33_900 => 1131,
            _ => 32_768,
        };
        let (mut at, mut last) = (0, 0);
        while at < code.len() {
            let size = match code[at] {
                247..=254 => 2,
                28 => 3,
                255 => 5,
                _ => 1,
            };
            if code[at] == CALLGSUBR {
                assert!(depth > 0, "calls too deep");
                out.truncate(out.len() - last);
                let own = subroutines[(value_of(&code[at - last..at]) + bias) as usize];
                let own = &own[..own.len() - usize::from(end.is_some())];
                flat(own, subroutines, end, depth - 1, out);
            } else {
                out.extend(&code[at..at + size]);
            }
            (at, last) = (at + size, size);
        }
    }

    fn value_of(number: &[u8]) -> i32 {
        match *number {
            [byte] => i32::from(byte) - 139,
            [byte @ 247..=250, low] => i32::from(byte - 247) * 256 + i32::from(low) + 108,
            [byte, low] => -i32::from(byte - 251) * 256 - i32::from(low) - 108,
            [_, high, low] => i32::from(i16::from_be_bytes([high, low])),
            _ => panic!("no number of a subroutine"),
        }
    }

    fn all(objects: &Objects) -> Vec<&[u8]> {
        let starts = [0].into_iter().chain(objects.ends.iter().copied());
        starts
            .zip(&objects.ends)
            .map(|(start, end)| &objects.bytes[start..*end])
            .collect()
    }

    /// Writes `glyphs` with what they have `shared` out, checks that they come back,
    /// and returns the bytes with subroutines and without.
    fn check(glyphs: &[Vec<u32>], shared: &[Vec<u32>], cff2: bool) -> [usize; 2] {
        let writer = Pairs {
            list: Vec::new(),
            inner: [0; 2],
            others: HashMap::new(),
            grid: 0,
        };
        let made = write(glyphs.to_vec(), shared.to_vec(), 0, cff2);
        let [charstrings, subroutines] = made.each_ref().map(all);
        assert_eq!(charstrings.len(), glyphs.len());
        let mut plain = 0;
        for (code, symbols) in charstrings.iter().zip(glyphs) {
            let (mut own, mut out) = (Vec::new(), Vec::new());
            for symbol in symbols.iter().map(|symbol| symbol & !ALONE) {
                match symbol.checked_sub(SHARED) {
                    Some(at) => (shared[at as usize].iter())
                        .for_each(|&symbol| writer.put(&mut own, symbol, &[])),
                    None => writer.put(&mut own, symbol, &[]),
                }
            }
            own.extend((!cff2).then_some(ENDCHAR));
            plain += own.len();
            let end = (!cff2).then_some(RETURN);
            flat(code, &subroutines, end, 10, &mut out);
            assert!(out == own, "another charstring");
        }
        let longest = charstrings
            .iter()
            .chain(&subroutines)
            .map(|own| own.len())
            .max();
        assert!(longest.unwrap_or(0) <= MAX_BYTES);
        [made.iter().map(|own| own.bytes.len()).sum(), plain]
    }

    /// `count` numbers and operators that hang on `seed`.
    fn stretch(seed: u32, count: u32) -> impl Iterator<Item = u32> {
        (0..count).map(move |at| {
            let by = seed
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add(at)
                .wrapping_mul(0x85eb_ca6b);
            let by = (by ^ by >> 13).wrapping_mul(0xc2b2_ae35) >> 16;
            if at % 5 == 4 {
                OPERATOR + 5 + by % 4
            } else {
                NUMBER + by % 2000 - 1000
            }
        })
    }

    #[test]
    fn what_repeats_is_written_once() {
        // 40 stretches, of which each glyph has three, and something of its own.
        let glyphs: Vec<Vec<u32>> = (0..400)
            .map(|glyph| {
                let parts = [1, 7, 31].map(|by| stretch(glyph * by % 40, 20 + glyph * by % 40));
                parts
                    .into_iter()
                    .flatten()
                    .chain(stretch(1000 + glyph, 4))
                    .collect()
            })
            .collect();
        for cff2 in [false, true] {
            let [made, plain] = check(&glyphs, &[], cff2);
            assert!(5 * made < plain, "{made} of {plain}");
        }
    }

    #[test]
    fn what_repeats_within_itself_is_written_once() {
        // As the boxes that a glyph of a pixel font has in rows.
        let glyphs: Vec<Vec<u32>> = (0..40)
            .map(|glyph| (0..1000 + glyph).flat_map(|_| stretch(1, 5)).collect())
            .collect();
        let [made, plain] = check(&glyphs, &[], false);
        assert!(500 * made < plain, "{made} of {plain}");
    }

    #[test]
    fn calls_go_no_deeper_than_they_may() {
        // Each glyph is the one before and more, all of them twice.
        let glyphs: Vec<Vec<u32>> = (0..120)
            .map(|glyph| (0..=glyph / 2).flat_map(|part| stretch(part, 10)).collect())
            .collect();
        let [made, plain] = check(&glyphs, &[], true);
        assert!(4 * made < plain, "{made} of {plain}");
    }

    #[test]
    fn what_is_shared_is_written_once_however_deep_its_calls_go() {
        // Of each of 32 rows, all that it begins with occurs by itself, so that each
        // is a subroutine in the next, and many glyphs share what has the longest.
        let row = |row: u32, length| (0..length).flat_map(move |at| stretch(32 * at + row, 2));
        let mut glyphs: Vec<Vec<u32>> = (0..32 * 10)
            .map(|at| (0..3).flat_map(|_| row(at % 32, at / 32 + 1)).collect())
            .collect();
        let shared: Vec<u32> = (0..500)
            .flat_map(|at| row(at % 32, 10).chain([NUMBER + 2000 + at * 7]))
            .collect();
        let glyph = |by| vec![NUMBER + by, (OPERATOR + 22) | ALONE, SHARED | ALONE];
        glyphs.extend((0..500).map(glyph));
        for cff2 in [false, true] {
            let [made, plain] = check(&glyphs, std::slice::from_ref(&shared), cff2);
            assert!(500 * made < plain, "{made} of {plain}");
        }
    }

    #[test]
    fn long_charstrings_are_cut() {
        let long: Vec<u32> = stretch(3, 150_000).collect();
        let twice = [&long[..], &long[40_000..]].concat();
        let [made, plain] = check(&[long.clone(), twice, long, Vec::new()], &[], false);
        assert!(3 * made < plain, "{made} of {plain}");
    }

    #[test]
    fn little_or_nothing_is_written_as_it_is() {
        assert_eq!(check(&[], &[], true), [0, 0]);
        assert_eq!(check(&[Vec::new(), Vec::new()], &[], false), [2, 2]);
        assert_eq!(
            check(&[vec![NUMBER; 3], vec![NUMBER; 9]], &[], true),
            [12, 12]
        );
    }
}
