//! The Brotli encoder.
//!
//! The input goes into meta-blocks of 1 MiB. Each is parsed into commands,
//! literals and then a copy, twice: as the shortest path from its start to
//! its end, where a step costs the bits that the codes of the first parse
//! give it. Since a copy from one of the last distances takes fewer bits, a
//! parse keeps several ways to each position, each with another last
//! distance. Then the literals, commands, and distances are each cut into
//! blocks of alike statistics, and the literals' and distances' contexts put
//! into groups that share a code.
//!
//! It never writes words of the static dictionary, direct distance codes,
//! context modes but [`MODE`], or uncompressed meta-blocks
//! (`docs/codecs.md`, Compression).

use std::array::from_fn;
use std::ops::Range;

use super::super::bits::Writer;
use super::super::entropy::{BIT, FINE, Tally, add, price, smoothed, symbol_costs};
use super::super::huffman::{Code, code_lengths};
use super::super::matches::{LONG, Matches, common};
use super::*;

/// The input bytes of a meta-block.
const META_BLOCK: usize = 1 << 20;

/// The literal, insert-and-copy, and distance block categories.
const LITERAL: usize = 0;
const COMMAND: usize = 1;
const DISTANCE: usize = 2;

/// The context mode of the literals: the one for signed numbers (section
/// 7.1). No other makes fonts smaller; text would shrink by 1 % with the one
/// for it.
const MODE: u8 = 3;

/// Compresses `data` into one Brotli stream. Data that nothing shortens grows
/// by up to 70 bytes, and 16 for each MiB. O(n) for n bytes. Memory beside the
/// stream is 8 bytes for each byte of the last 16 MiB, and up to some 100 MiB.
pub fn to_brotli(data: &[u8]) -> Vec<u8> {
    let mut out = Writer::default();
    // The smallest window that holds all, or the largest.
    let bits = (16..24).find(|&bits| data.len() <= window(bits));
    let bits = bits.unwrap_or(24);
    match bits {
        16 => out.bits(0, 1),
        17 => out.bits(1, 7),
        _ => out.bits((bits - 17) << 1 | 1, 4),
    }
    if data.is_empty() {
        // The last meta-block, and empty.
        out.bits(0b11, 2);
    }
    let window = window(bits);
    let mut matches = Matches::new(data, window);
    let mut recent = [4, 11, 15, 16];
    for start in (0..data.len()).step_by(META_BLOCK) {
        let range = start..data.len().min(start + META_BLOCK);
        matches.find(range.clone());
        let plan = |commands| Plan::new(data, range.clone(), commands, recent);
        let costs = Costs::first(&data[range.clone()]);
        // With one way some fonts end up 4 % larger.
        let first = parse::<2>(data, range.clone(), window, &matches, &costs, recent);
        let costs = plan(first).costs();
        let second = parse::<WAYS>(data, range.clone(), window, &matches, &costs, recent);
        let plan = plan(second);
        plan.write(&mut out);
        recent = plan.recent;
    }
    std::mem::take(out.align())
}

/// The furthest a copy reaches back with `bits` window bits (section 9.1).
fn window(bits: u32) -> usize {
    (1 << bits) - 16
}

/// Literals, and a copy after them, which the last command of a meta-block
/// may leave out: its length is 0.
#[derive(Clone, Copy, Debug, Default)]
struct Command {
    insert: u32,
    copy: u32,
    distance: u32,
}

impl Command {
    /// The insert and the copy length code. Without a copy any will do.
    /// O(1).
    fn codes(&self) -> [usize; 2] {
        [
            length_code(&INSERT_BASE, self.insert),
            length_code(&COPY_BASE, self.copy.max(2)),
        ]
    }
}

/// The code of `length` by the first length of each code. O(1).
fn length_code(bases: &[u32], length: u32) -> usize {
    bases.partition_point(|&base| base <= length) - 1
}

/// The insert-and-copy symbol of two length codes, of those that imply the
/// last distance or of those that do not, if there is one. O(1).
fn command_symbol([insert, copy]: [usize; 2], implicit: bool) -> Option<usize> {
    let mut cells = (0..CELLS.len()).filter(|&cell| (cell < 2) == implicit);
    let cell = cells.find(|&cell| CELLS[cell] == (insert & !7, copy & !7))?;
    Some(cell << 6 | (insert & 7) << 3 | copy & 7)
}

/// A distance as a symbol and its extra bits.
#[derive(Clone, Copy, Debug, Default)]
struct Distance {
    symbol: u32,
    extra: u32,
    bits: u32,
}

impl Distance {
    /// `distance` as no short code, with `postfix` postfix bits (section 4).
    /// O(1).
    fn new(distance: u32, postfix: u32) -> Distance {
        let low = (distance - 1) & ((1 << postfix) - 1);
        let high = ((distance - 1) >> postfix) + 4;
        // The highest bit follows from the symbol, as does the next one.
        let bits = high.ilog2() - 1;
        let code = (bits - 1) << 1 | high >> bits & 1;
        Distance {
            symbol: 16 + (code << postfix | low),
            extra: high & ((1 << bits) - 1),
            bits,
        }
    }

    /// The distance symbols with `postfix` postfix bits.
    fn symbols(postfix: u32) -> usize {
        16 + (48 << postfix)
    }
}

/// What the parser takes symbols to cost, in [`FINE`]s, their extra bits
/// included unless said otherwise.
struct Costs {
    /// Each byte of the meta-block as a literal.
    literals: Vec<u32>,
    /// By whether the distance is implied, insert code, and copy code.
    commands: [[[u32; 24]; 24]; 2],
    /// Without extra bits.
    distances: Vec<u32>,
    postfix: u32,
}

impl Costs {
    /// Costs before the first parse of `block`: a literal's by how often its
    /// byte occurs, and 5 bits for any command and any distance. O(n) for n
    /// bytes.
    fn first(block: &[u8]) -> Costs {
        let mut counts = [0; 256];
        for &byte in block {
            counts[usize::from(byte)] += 1;
        }
        let costs = symbol_costs(&counts);
        let literals = block.iter().map(|&byte| costs[usize::from(byte)]);
        let distances = vec![5 * FINE; Distance::symbols(0)];
        Costs::new(literals.collect(), &[5 * FINE; COMMANDS], distances, 0)
    }

    /// Costs with the insert-and-copy symbols' given without extra bits.
    /// O(1).
    fn new(literals: Vec<u32>, symbols: &[u32], distances: Vec<u32>, postfix: u32) -> Costs {
        // More than any way through a meta-block that avoids it.
        let mut commands = [[[u32::MAX / 4; 24]; 24]; 2];
        for (implicit, commands) in commands.iter_mut().enumerate() {
            for (insert, commands) in commands.iter_mut().enumerate() {
                for (copy, command) in commands.iter_mut().enumerate() {
                    if let Some(symbol) = command_symbol([insert, copy], implicit == 1) {
                        let bits = INSERT_EXTRA[insert] + COPY_EXTRA[copy];
                        *command = symbols[symbol] + bits * FINE;
                    }
                }
            }
        }
        Costs {
            literals,
            commands,
            distances,
            postfix,
        }
    }
}

/// The ways that the second parse keeps to each position. Fonts take 0,1 %
/// less with 12, and 0,4 % more with 4.
const WAYS: usize = 8;

/// What a better last distance is worth at most.
const WORTH: u32 = 16 * FINE;

/// A way to a position.
#[derive(Clone, Copy)]
struct Way {
    cost: u32,
    /// Its last command, whose copy ends here, or is yet to come and 0.
    insert: u32,
    copy: u32,
    /// The place of the command before that among those of all ways.
    before: u32,
    /// The last four distances.
    recent: [u32; 4],
}

impl Way {
    /// No way, dearer than any.
    const NONE: Way = Way {
        cost: u32::MAX,
        insert: 0,
        copy: 0,
        before: u32::MAX,
        recent: [0; 4],
    };

    /// This way and then a copy, for `cost` more. O(1).
    #[inline]
    fn and_copy(mut self, length: u32, distance: u32, cost: u32) -> Way {
        self.cost += cost;
        self.copy = length;
        if distance != self.recent[0] {
            push(&mut self.recent, distance);
        }
        self
    }
}

/// Puts `way` among the cheapest `ways` to a position, which are in order,
/// each with another last distance, unless it is dearer than they are. O(w)
/// for w ways.
#[inline]
fn offer(ways: &mut [Way], mut way: Way) {
    let out = |kept: &Way| kept.recent[0] == way.recent[0] || kept.cost == u32::MAX;
    let same = ways.iter().position(out).unwrap_or(ways.len() - 1);
    if way.cost < ways[same].cost {
        for kept in &mut ways[..=same] {
            if way.cost <= kept.cost {
                std::mem::swap(kept, &mut way);
            }
        }
    }
}

/// The short codes, as bits, of the distances up to `reach` at which the two
/// bytes at `at` occur, found eight bytes at a time and so not next to the
/// input's ends. O(1).
#[inline]
fn short_codes(data: &[u8], at: usize, recent: &[u32; 4], reach: usize) -> u32 {
    // Those of 3 more than each last distance to 3 less (section 4).
    const CODES: [[u32; 8]; 4] = [
        [9, 7, 5, 0, 4, 6, 8, 16],
        [15, 13, 11, 1, 10, 12, 14, 16],
        [16, 16, 16, 2, 16, 16, 16, 16],
        [16, 16, 16, 3, 16, 16, 16, 16],
    ];
    const ONES: u64 = u64::MAX / 255;
    let mut found = 0;
    let Some(&[first, second]) = data[at..].first_chunk() else {
        return found;
    };
    for (&last, codes) in recent.iter().zip(&CODES) {
        let most = last as usize + 3;
        if most > reach {
            continue;
        }
        let Some(there) = data[at - most..].first_chunk::<8>() else {
            continue;
        };
        let there = u64::from_le_bytes(*there);
        // Bytes that are 0 where both are alike. The next line finds them
        // all, and at times one more, at which a copy then has no length.
        let differ =
            (there ^ (ONES * u64::from(first))) | ((there >> 8) ^ (ONES * u64::from(second)));
        let mut alike = differ.wrapping_sub(ONES) & !differ & (ONES << 7);
        while alike > 0 {
            found |= 1 << codes[alike.trailing_zeros() as usize / 8];
            alike &= alike - 1;
        }
    }
    found & 0xffff
}

/// The copy length codes of copies longer than `least` and up to `longest`,
/// from the longest down, each with the longest length of it. O(1).
fn lengths(longest: u32, least: u32) -> impl Iterator<Item = (usize, u32)> {
    let codes = 0..=length_code(&COPY_BASE, longest.max(2));
    let each = codes
        .rev()
        .map(move |code| (code, longest.min(COPY_BASE[code + 1] - 1)));
    each.take_while(move |&(_, length)| length > least)
}

/// The commands that cost the least for the meta-block `range` of `data`,
/// before which the last four distances are `recent`, as far as the `W`
/// cheapest ways to each position tell. A copy goes to the longest length of
/// each length code alone, since a longer one for the same bits leaves less
/// to code, and only from the first distance that reaches it, a short code's
/// before a match's. O(n × W × (s × l + W × c + m)) for n bytes, s = 16 short
/// codes, compared over up to l = [`LONG`] bytes, c = 24 length codes, and up
/// to m = 32 matches at a position; memory is O(n × W), some 13 bytes for
/// each byte of a font with 8 ways.
fn parse<const W: usize>(
    data: &[u8],
    range: Range<usize>,
    window: usize,
    matches: &Matches,
    costs: &Costs,
    recent: [u32; 4],
) -> Vec<Command> {
    let [explicit, implicit] = &costs.commands;
    // The last distance is implied or written, whichever costs less.
    let again: [[u32; 24]; 24] = from_fn(|insert| {
        let written = |copy| explicit[insert][copy] + costs.distances[0];
        from_fn(|copy| implicit[insert][copy].min(written(copy)))
    });
    // The ways to the next positions, each at its place modulo `LONG`.
    let mut ahead = [[Way::NONE; W]; LONG];
    ahead[range.start % LONG][0] = Way {
        cost: 0,
        recent,
        ..Way::NONE
    };
    // The commands of all ways, each with the place of the one before it.
    let mut commands: Vec<(Command, u32)> = Vec::new();
    // The end and the cost of the cheapest copy past this position.
    let mut leader = (0, u32::MAX);
    // The end and the distance of the last match of `LONG` or more.
    let mut long = (0, 0);
    let mut at = range.start;
    while at < range.end {
        if leader.0 <= at {
            leader.1 = u32::MAX;
        }
        let mut ways = std::mem::replace(&mut ahead[at % LONG], [Way::NONE; W]);
        // A way that costs more than one that is further on is of no use.
        let most = leader.1.min(ways[0].cost.saturating_add(WORTH));
        let count = ways.partition_point(|way| way.cost < most);
        let ways = &mut ways[..count];
        for way in ways.iter_mut().filter(|way| way.copy > 0) {
            let command = Command {
                insert: way.insert,
                copy: way.copy,
                distance: way.recent[0],
            };
            commands.push((command, way.before));
            (way.insert, way.copy) = (0, 0);
            way.before = commands.len() as u32 - 1;
        }
        let found = matches.at(at);
        if let Some(last) = found.last().filter(|last| last.length as usize >= LONG) {
            long = (at + last.length as usize, last.distance);
        }
        if ways.is_empty() {
            at += 1;
            continue;
        }
        if at + 1 < long.0 {
            // Taken whole, and nothing else.
            let (end, distance) = long;
            let length = (end - at) as u32;
            let code = length_code(&COPY_BASE, length);
            ahead.fill([Way::NONE; W]);
            leader.1 = u32::MAX;
            for way in ways {
                let cost = explicit[length_code(&INSERT_BASE, way.insert)][code];
                offer(&mut ahead[end % LONG], way.and_copy(length, distance, cost));
            }
            at = end;
            continue;
        }
        let mut step = |way: &Way, length: u32, distance: u32, cost: u32| {
            let end = at + length as usize;
            let way = way.and_copy(length, distance, cost);
            if end < leader.0 && way.cost >= leader.1 {
                return;
            }
            if way.cost <= leader.1 {
                leader = (end, way.cost);
            }
            offer(&mut ahead[end % LONG], way);
        };
        let inserts = from_fn::<_, W, _>(|i| {
            ways.get(i)
                .map_or(0, |way| length_code(&INSERT_BASE, way.insert))
        });
        let here = &data[at..range.end.min(at + LONG - 1)];
        let mut reached = [1; W];
        for ((way, insert), reached) in ways.iter().zip(inserts).zip(&mut reached) {
            let mut codes = short_codes(data, at, &way.recent, at.min(window));
            while codes > 0 {
                let code = codes.trailing_zeros();
                codes &= codes - 1;
                let Ok(distance) = short_distance(&way.recent, code as usize) else {
                    continue;
                };
                let longest = common(&data[at - distance as usize..], here) as u32;
                let (costs, more) = match code {
                    0 => (&again[insert], 0),
                    _ => (&explicit[insert], costs.distances[code as usize]),
                };
                for (code, length) in lengths(longest, *reached) {
                    step(way, length, distance, costs[code] + more);
                }
                *reached = longest.max(*reached);
            }
        }
        let mut reached = reached[0];
        for found in found {
            let distance = Distance::new(found.distance, costs.postfix);
            let more = costs.distances[distance.symbol as usize] + distance.bits * FINE;
            for (code, length) in lengths(found.length, reached) {
                // All ways would end with this distance, so only one is kept.
                let each = ways.iter().zip(inserts);
                let best = each.min_by_key(|(way, insert)| way.cost + explicit[*insert][code]);
                let (way, insert) = best.expect("a way");
                step(way, length, found.distance, explicit[insert][code] + more);
            }
            reached = reached.max(found.length);
        }
        let literal = costs.literals[at - range.start];
        at += 1;
        for way in ways {
            way.cost += literal;
            way.insert += 1;
            offer(&mut ahead[at % LONG], *way);
        }
    }
    // Back from the end by the cheapest way.
    let way = ahead[at % LONG][0];
    let mut chosen = vec![Command {
        insert: way.insert,
        copy: way.copy,
        distance: way.recent[0],
    }];
    let mut before = way.before;
    while let Some(&(command, earlier)) = commands.get(before as usize) {
        chosen.push(command);
        before = earlier;
    }
    chosen.reverse();
    chosen
}

/// The distance that the short code `code` < 16 stands for after the last four
/// distances, the latest first. O(1).
#[inline]
fn short_distance(recent: &[u32; 4], code: usize) -> Result<u32, Error> {
    let (from, more) = SHORT_CODES[code];
    moved(recent[from], more)
}

/// Makes `distance` the last of the last four distances. O(1).
fn push(recent: &mut [u32; 4], distance: u32) {
    recent.rotate_right(1);
    recent[0] = distance;
}

/// Groups `counts`, how often symbols occur, by which are cheaper to code
/// together, the most frequent first: each count's group, and what each
/// group counts in all. Counts of nothing join the group before them.
/// O(c × (s + g × u)) for c counts of s symbols, of which up to u occur in
/// one, and g ≤ 256 groups.
fn group(counts: &[Vec<u32>]) -> (Vec<u8>, Vec<Vec<u32>>) {
    let total = |counts: &[u32]| counts.iter().sum::<u32>();
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.retain(|&at| total(&counts[at]) > 0);
    order.sort_by_key(|&at| std::cmp::Reverse(total(&counts[at])));
    let mut map = vec![0; counts.len()];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut tallies: Vec<Tally> = Vec::new();
    for at in order {
        // The symbols that occur, which alone change what a group's price
        // follows from.
        let mut own: Vec<(usize, u32)> = counts[at].iter().copied().enumerate().collect();
        own.retain(|&(_, count)| count > 0);
        let join = |group: &[u32], mut tally: Tally| {
            for &(symbol, count) in &own {
                tally.add(group[symbol], count);
            }
            tally
        };
        let joined = groups.iter().zip(&tallies).map(|(group, &tally)| {
            // A price is a little rounded, so more symbols can seem cheaper.
            join(group, tally).price().saturating_sub(tally.price())
        });
        let alone = price(&counts[at]);
        let best = joined.zip(0..).min();
        let best = best.filter(|&(more, _)| more <= alone || groups.len() == 256);
        let group = best.map_or(groups.len(), |(_, group)| group);
        if group == groups.len() {
            groups.push(vec![0; counts[at].len()]);
            tallies.push(Tally::default());
        }
        tallies[group] = join(&groups[group], tallies[group]);
        add(&mut groups[group], &counts[at]);
        map[at] = group as u8;
    }
    for at in 1..map.len() {
        if total(&counts[at]) == 0 {
            map[at] = map[at - 1];
        }
    }
    if groups.is_empty() {
        groups.push(counts[0].clone());
    }
    (map, groups)
}

/// The symbols that get their block type together at first.
const PIECE: usize = 256;

/// About what one more block takes, with a code, beside its symbols.
const BLOCK: i64 = 64 * FINE as i64;

/// Gives each of `symbols` a block type so that those of one type are
/// alike, the types numbered as they come. O(n × (1 + s / p)) for n symbols
/// of an `alphabet` of s in pieces of p = [`PIECE`], beside the [`group`]ing
/// of up to n / p counts.
fn split(symbols: &[u16], alphabet: usize) -> Vec<u8> {
    if symbols.is_empty() {
        return Vec::new();
    }
    // How often the symbols occur in each stretch of pieces that take less
    // with one code than with two.
    let mut stretches: Vec<Vec<u32>> = Vec::new();
    for piece in symbols.chunks(PIECE) {
        let mut own = vec![0; alphabet];
        for &symbol in piece {
            own[usize::from(symbol)] += 1;
        }
        if let Some(before) = stretches.last_mut() {
            let mut both = own.clone();
            add(&mut both, before);
            if price(&both) <= price(before) + price(&own) {
                *before = both;
                continue;
            }
        }
        stretches.push(own);
    }
    let (types, groups) = group(&stretches);
    let costs: Vec<Vec<u32>> = groups.iter().map(|counts| symbol_costs(counts)).collect();
    // Moves the border between each stretch and what the one before it kept
    // to where the symbols on its left cost the least by the left type and
    // those on its right by the right one. At either end it saves a block.
    let mut kinds: Vec<u8> = Vec::with_capacity(symbols.len());
    let mut start = 0;
    for (&right, counts) in types.iter().zip(&stretches) {
        let middle = kinds.len();
        let end = middle + counts.iter().sum::<u32>() as usize;
        let left = *kinds.last().unwrap_or(&right);
        let [by_left, by_right] = [left, right].map(|kind| &costs[usize::from(kind)]);
        // What the left type costs more than the right one so far.
        let (mut more, mut least, mut border) = (0, -BLOCK, start);
        for (&symbol, at) in symbols[start..end].iter().zip(start + 1..) {
            let symbol = usize::from(symbol);
            more += i64::from(by_left[symbol]) - i64::from(by_right[symbol]);
            if more < least {
                (least, border) = (more, at);
            }
        }
        if more - BLOCK < least {
            border = end;
        }
        kinds.resize(end, right);
        kinds[start..border].fill(left);
        kinds[border..].fill(right);
        start = if border == end {
            middle
        } else {
            border.max(middle)
        };
    }
    let (mut numbers, mut free) = ([None; 256], 0..=255);
    for kind in &mut kinds {
        let number = &mut numbers[usize::from(*kind)];
        *kind = *number.get_or_insert_with(|| free.next().expect("one of 256"));
    }
    kinds
}

/// The symbols of a block category, in blocks, and the codes for them.
struct Coded {
    symbols: Vec<u16>,
    /// Each symbol's block type.
    kinds: Vec<u8>,
    types: usize,
    contexts: usize,
    /// The code of each context of each type.
    map: Vec<u8>,
    /// How often each code's symbols occur.
    counts: Vec<Vec<u32>>,
}

impl Coded {
    /// `symbols` of an `alphabet` of so many, in blocks of the types `kinds`,
    /// each in one of `contexts` contexts, which `context` gives by the
    /// symbol's place. O(n) for n symbols, beside the [`group`]ing of the
    /// contexts.
    fn new(
        symbols: Vec<u16>,
        alphabet: usize,
        kinds: Vec<u8>,
        contexts: usize,
        context: impl Fn(usize) -> usize,
    ) -> Coded {
        let types = kinds.iter().max().map_or(1, |&last| usize::from(last) + 1);
        let mut counts = vec![vec![0; alphabet]; types * contexts];
        for (at, (&symbol, &kind)) in symbols.iter().zip(&kinds).enumerate() {
            counts[contexts * usize::from(kind) + context(at)][usize::from(symbol)] += 1;
        }
        let (map, counts) = match contexts {
            1 => ((0..types as u8).collect(), counts),
            _ => group(&counts),
        };
        Coded {
            symbols,
            kinds,
            types,
            contexts,
            map,
            counts,
        }
    }
}

/// How a meta-block is written.
struct Plan<'a> {
    data: &'a [u8],
    range: Range<usize>,
    commands: Vec<Command>,
    /// Each command's distance.
    distances: Vec<Distance>,
    postfix: u32,
    /// The last distances after it.
    recent: [u32; 4],
    /// Where its literals lie.
    literals: Vec<usize>,

    /// Literals, commands, and distances.
    coded: [Coded; 3],
}

impl<'a> Plan<'a> {
    /// The plan for the meta-block `range` of `data`, with `recent` the last
    /// distances before it. O(n) for n bytes, beside the [`split`]ting and
    /// [`group`]ing of its symbols.
    fn new(
        data: &'a [u8],
        range: Range<usize>,
        commands: Vec<Command>,
        mut recent: [u32; 4],
    ) -> Plan<'a> {
        let mut literals = Vec::new();
        let mut at = range.start;
        // Each command's short code, if its distance has one.
        let mut short: Vec<Option<u32>> = Vec::with_capacity(commands.len());
        for command in &commands {
            literals.extend(at..at + command.insert as usize);
            at += (command.insert + command.copy) as usize;
            let mut codes = 0..16;
            let code = codes.find(|&code| {
                command.copy == 0 || short_distance(&recent, code as usize) == Ok(command.distance)
            });
            if code != Some(0) {
                push(&mut recent, command.distance);
            }
            short.push(code);
        }
        let symbols = commands.iter().zip(&short).map(|(command, short)| {
            let codes = command.codes();
            let implicit = (*short == Some(0) && command.copy > 0).then_some(true);
            let implicit = implicit.and_then(|implicit| command_symbol(codes, implicit));
            let symbol = implicit.or_else(|| command_symbol(codes, false));
            symbol.expect("a symbol for any two codes") as u16
        });
        let symbols: Vec<u16> = symbols.collect();
        // The commands whose distances are written.
        let mut explicit: Vec<usize> = (0..commands.len()).collect();
        explicit.retain(|&at| symbols[at] >= EXPLICIT && commands[at].copy > 0);
        // The distances with the postfix that makes them the shortest.
        let postfixes = (0..4).map(|postfix| {
            let each = commands.iter().zip(&short);
            let distances = each.map(|(command, short)| match short {
                Some(symbol) => Distance {
                    symbol: *symbol,
                    ..Distance::default()
                },
                None => Distance::new(command.distance, postfix),
            });
            let distances: Vec<Distance> = distances.collect();
            let mut counts = vec![0; Distance::symbols(postfix)];
            let mut bits = 0;
            for &at in &explicit {
                counts[distances[at].symbol as usize] += 1;
                bits += u64::from(distances[at].bits);
            }
            (price(&counts) + bits * u64::from(BIT), postfix, distances)
        });
        let shortest = postfixes.min_by_key(|(price, ..)| *price);
        let (_, postfix, distances) = shortest.expect("four");
        let bytes: Vec<u16> = literals.iter().map(|&at| data[at].into()).collect();
        let kinds = split(&bytes, 256);
        let bytes = Coded::new(bytes, 256, kinds, 64, |at| context(data, literals[at]));
        let kinds = split(&symbols, COMMANDS);
        let symbols = Coded::new(symbols, COMMANDS, kinds, 1, |_| 0);
        let codes = explicit.iter().map(|&at| distances[at].symbol as u16);
        let codes: Vec<u16> = codes.collect();
        let alphabet = Distance::symbols(postfix);
        let kinds = split(&codes, alphabet);
        let context = |at: usize| distance_context(commands[explicit[at]].copy);
        let codes = Coded::new(codes, alphabet, kinds, 4, context);
        Plan {
            data,
            range,
            commands,
            distances,
            postfix,
            recent,
            literals,
            coded: [bytes, symbols, codes],
        }
    }

    /// What symbols cost by this plan's codes: a literal as in its context,
    /// and the block type that it would come in; any other symbol as with
    /// one code for all types and contexts. O(n) for n bytes.
    fn costs(&self) -> Costs {
        let [literals, commands, distances] = &self.coded;
        let costs = literals.counts.iter().map(|counts| symbol_costs(counts));
        let costs: Vec<Vec<u32>> = costs.collect();
        let mut passed = 0;
        let bytes = self.range.clone().map(|at| {
            let kind = literals.kinds.get(passed).or(literals.kinds.last());
            let kind = usize::from(*kind.unwrap_or(&0));
            passed += usize::from(self.literals.get(passed) == Some(&at));
            let context = context(self.data, at);
            let code = literals.map[literals.contexts * kind + context];
            costs[usize::from(code)][usize::from(self.data[at])]
        });
        let whole = |coded: &Coded| {
            let mut total = vec![0; coded.counts[0].len()];
            for counts in &coded.counts {
                add(&mut total, counts);
            }
            symbol_costs(&total)
        };
        Costs::new(
            bytes.collect(),
            &whole(commands),
            whole(distances),
            self.postfix,
        )
    }

    /// Writes the meta-block (section 9.2). O(n) for n bytes.
    fn write(&self, out: &mut Writer) {
        let last = self.range.end == self.data.len();
        // Whether it is the last one, and then that it is not empty.
        out.bits(last.into(), 1 + u32::from(last));
        let length = self.range.len() as u32 - 1;
        let nibbles = (length | 1).ilog2() / 4 + 1;
        let nibbles = nibbles.max(4);
        out.bits(nibbles - 4, 2);
        out.bits(length, 4 * nibbles);
        if !last {
            // Compressed.
            out.bits(0, 1);
        }
        let mut switches = self
            .coded
            .each_ref()
            .map(|coded| Switches::write(out, coded));
        // The postfix bits, and no direct distances.
        out.bits(self.postfix, 2 + 4);
        for _ in 0..self.coded[LITERAL].types {
            out.bits(MODE.into(), 2);
        }
        write_map(out, &self.coded[LITERAL]);
        write_map(out, &self.coded[DISTANCE]);
        let codes = self.coded.each_ref().map(|coded| {
            let codes = coded.counts.iter().map(|counts| write_code(out, counts));
            codes.collect::<Vec<Code>>()
        });
        let mut put = |out: &mut Writer, category: usize, context: usize| {
            let coded = &self.coded[category];
            let at = switches[category].next(out);
            let kind = usize::from(coded.kinds[at]);
            let code = coded.map[coded.contexts * kind + context];
            codes[category][usize::from(code)].write(out, coded.symbols[at].into());
            coded.symbols[at]
        };
        let mut at = self.range.start;
        for (command, distance) in self.commands.iter().zip(&self.distances) {
            let symbol = put(out, COMMAND, 0);
            let [insert, copy] = command.codes();
            out.bits(command.insert - INSERT_BASE[insert], INSERT_EXTRA[insert]);
            out.bits(command.copy.max(2) - COPY_BASE[copy], COPY_EXTRA[copy]);
            for at in at..at + command.insert as usize {
                put(out, LITERAL, context(self.data, at));
            }
            at += (command.insert + command.copy) as usize;
            if symbol >= EXPLICIT && command.copy > 0 {
                put(out, DISTANCE, distance_context(command.copy));
                out.bits(distance.extra, distance.bits);
            }
        }
    }
}

/// The context of the byte at `at` as a literal. O(1).
fn context(data: &[u8], at: usize) -> usize {
    let before = |back| at.checked_sub(back).map_or(0, |at| data[at]);
    literal_context(&CONTEXTS[usize::from(MODE)], before(1), before(2))
}

/// The context of the distance of a copy of `length` bytes (section 7.2).
/// O(1).
fn distance_context(length: u32) -> usize {
    length.min(5) as usize - 2
}

/// The block switches of a category, as they are written.
struct Switches<'a> {
    coded: &'a Coded,
    /// The codes of block types and of block counts, for two types or more.
    codes: Option<[Code; 2]>,
    /// The symbols passed.
    passed: usize,
    /// The types of this block and the one before.
    last: [usize; 2],
}

impl<'a> Switches<'a> {
    /// Section 6: the first block is of type 0, as if after one of type 1.
    const FIRST: [usize; 2] = [0, 1];

    /// Writes a category's number of block types, the codes for its block
    /// switches, and its first block's count. O(n) for n symbols.
    fn write(out: &mut Writer, coded: &'a Coded) -> Self {
        write_number(out, coded.types);
        let codes = (coded.types > 1).then(|| {
            let mut types = vec![0; coded.types + 2];
            let mut counts = [0; BLOCK_COUNT_BASE.len()];
            let mut last = Self::FIRST;
            for (index, run) in coded.kinds.chunk_by(|a, b| a == b).enumerate() {
                counts[length_code(&BLOCK_COUNT_BASE, run.len() as u32)] += 1;
                if index > 0 {
                    types[type_symbol(&mut last, run[0], coded.types)] += 1;
                }
            }
            let codes = [write_code(out, &types), write_code(out, &counts)];
            write_count(out, &codes[1], &coded.kinds);
            codes
        });
        Switches {
            coded,
            codes,
            passed: 0,
            last: Self::FIRST,
        }
    }

    /// The place of the category's next symbol, before which a block switch
    /// is written where one is due. O(1), the block's symbols counted once.
    fn next(&mut self, out: &mut Writer) -> usize {
        let at = self.passed;
        self.passed += 1;
        let rest = &self.coded.kinds[at..];
        if let Some([types, counts]) = &self.codes
            && at > 0
            && self.coded.kinds[at - 1] != rest[0]
        {
            types.write(out, type_symbol(&mut self.last, rest[0], self.coded.types));
            write_count(out, counts, rest);
        }
        at
    }
}

/// The symbol of the block type `kind` after the `last` two, this one's and
/// the one's before it, which it moves on (section 6). O(1).
fn type_symbol(last: &mut [usize; 2], kind: u8, types: usize) -> usize {
    let kind = usize::from(kind);
    let [current, before] = std::mem::replace(last, [kind, last[0]]);
    match kind {
        _ if kind == before => 0,
        _ if kind == (current + 1) % types => 1,
        _ => kind + 2,
    }
}

/// Writes the count of the block that `kinds`, each symbol's type, starts
/// with. O(n) for a block of n symbols.
fn write_count(out: &mut Writer, code: &Code, kinds: &[u8]) {
    let count = kinds.iter().take_while(|&&kind| kind == kinds[0]).count() as u32;
    let symbol = length_code(&BLOCK_COUNT_BASE, count);
    code.write(out, symbol);
    out.bits(count - BLOCK_COUNT_BASE[symbol], BLOCK_COUNT_EXTRA[symbol]);
}

/// Writes a number of block types or codes, 1 to 256 (section 9.2). O(1).
fn write_number(out: &mut Writer, n: usize) {
    let rest = n as u32 - 1;
    match rest.checked_ilog2() {
        None => out.bits(0, 1),
        Some(bits) => {
            out.bits(bits << 1 | 1, 4);
            out.bits(rest - (1 << bits), bits);
        }
    }
}

/// Writes a category's number of codes and its context map (section 7.3),
/// moved to front, zeros in runs. O(m) for a map of m codes, each looked
/// for among 256.
fn write_map(out: &mut Writer, coded: &Coded) {
    let codes = coded.counts.len();
    write_number(out, codes);
    if codes == 1 {
        return;
    }
    let mut order: Vec<u8> = (0..=255).collect();
    let values = coded.map.iter().map(|&code| {
        let at = order.iter().position(|&other| other == code);
        let at = at.expect("every byte is there");
        order[..=at].rotate_right(1);
        at
    });
    let values: Vec<usize> = values.collect();
    let runs = || values.chunk_by(|a, b| a == b);
    let zeros = runs().filter(|run| run[0] == 0).map(<[usize]>::len);
    // A run of 2^p zeros or more, up to twice that, is the symbol p.
    let most = zeros.max().unwrap_or(1).ilog2();
    let mut symbols: Vec<(usize, u32)> = Vec::new();
    for run in runs() {
        if run[0] == 0 {
            let power = run.len().ilog2();
            symbols.push((power as usize, run.len() as u32 - (1 << power)));
        } else {
            symbols.extend(run.iter().map(|&value| (value + most as usize, 0)));
        }
    }
    let mut counts = vec![0; most as usize + codes];
    for &(symbol, _) in &symbols {
        counts[symbol] += 1;
    }
    match most {
        0 => out.bits(0, 1),
        _ => out.bits((most - 1) << 1 | 1, 5),
    }
    let code = write_code(out, &counts);
    for (symbol, extra) in symbols {
        code.write(out, symbol);
        if symbol <= most as usize {
            out.bits(extra, symbol as u32);
        }
    }
    // Moved to front.
    out.bits(1, 1);
}

/// Writes a prefix code for symbols that occur `counts` times (section 3),
/// and returns it to write them with. O(s log s) for s symbols.
fn write_code(out: &mut Writer, counts: &[u32]) -> Code {
    let mut lengths = code_lengths(&smoothed(counts), MAX_LENGTH);
    let mut used: Vec<usize> = (0..lengths.len()).collect();
    used.retain(|&symbol| lengths[symbol] > 0);
    if used.len() <= 4 {
        // A simple code, for no symbols that of the first.
        used.sort_by_key(|&symbol| lengths[symbol]);
        if used.len() < 2 {
            // A single symbol takes no bits.
            lengths.fill(0);
            used.resize(1, 0);
        }
        out.bits(1, 2);
        out.bits(used.len() as u32 - 1, 2);
        let bits = lengths.len().next_power_of_two().ilog2();
        for &symbol in &used {
            out.bits(symbol as u32, bits);
        }
        if used.len() == 4 {
            // Whether the lengths are 1, 2, 3, 3 or all 2.
            out.bits((lengths[used[0]] == 1).into(), 1);
        }
        return Code::new(lengths);
    }
    let end = used[used.len() - 1] + 1;
    let symbols = length_symbols(&lengths[..end]);
    let mut counts = [0; 18];
    for &(symbol, _) in &symbols {
        counts[symbol] += 1;
    }
    let mut own = code_lengths(&counts, 5);
    let ordered = CODE_LENGTH_ORDER.map(|symbol| own[symbol]);
    let skipped = match ordered {
        [0, 0, 0, ..] => 3,
        [0, 0, ..] => 2,
        _ => 0,
    };
    let last = ordered.iter().rposition(|&length| length > 0);
    let mut end = last.expect("a length") + 1;
    if own.iter().filter(|&&length| length > 0).count() == 1 {
        // The lengths do not fill the code, so all are written; and a
        // single symbol takes no bits.
        end = ordered.len();
        own.fill(0);
    }
    out.bits(skipped as u32, 2);
    let fixed = Code::new(FIXED_CODE_LENGTHS.to_vec());
    for &length in &ordered[skipped..end] {
        fixed.write(out, length.into());
    }
    let own = Code::new(own);
    for (symbol, extra) in symbols {
        own.write(out, symbol);
        if symbol >= 16 {
            out.bits(extra, symbol as u32 - 14);
        }
    }
    Code::new(lengths)
}

/// Code lengths as the symbols that stand for them, each with its extra
/// bits (section 3.5). O(n) for n lengths.
fn length_symbols(lengths: &[u8]) -> Vec<(usize, u32)> {
    let mut symbols: Vec<(usize, u32)> = Vec::new();
    // What a repeat repeats.
    let mut previous = 8;
    for run in lengths.chunk_by(|a, b| a == b) {
        let length = run[0];
        let mut count = run.len();
        if length > 0 && length != previous {
            symbols.push((length.into(), 0));
            previous = length;
            count -= 1;
        }
        if count < 3 {
            symbols.extend(std::iter::repeat_n((length.into(), 0), count));
            continue;
        }
        // Each repeat after another multiplies what came before by 4 or 8,
        // so the digits of the count, the last one found first.
        let (symbol, bits) = if length == 0 { (17, 3) } else { (16, 2) };
        let first = symbols.len();
        let mut rest = count as u32 - 2;
        while rest > 0 {
            symbols.push((symbol, (rest - 1) & ((1 << bits) - 1)));
            rest = (rest - 1) >> bits;
        }
        symbols[first..].reverse();
    }
    symbols
}

#[cfg(test)]
mod tests {
    use super::super::super::matches::tests::{random, samples};
    use super::super::super::{Limits, from_brotli};
    use super::*;

    #[test]
    fn writes_streams_that_the_decoder_reads() {
        for data in samples() {
            let stream = to_brotli(&data);
            let mut read = vec![0; data.len() + 1];
            let length = from_brotli(&stream, &mut read, Limits::font(stream.len()).work);
            assert_eq!(length, Ok(Some(data.len())));
            assert!(read[..data.len()] == data, "{} bytes", data.len());
            assert!(stream.len() <= data.len() * 1005 / 1000 + 100);
        }
    }

    #[test]
    fn codes_literals_by_block_and_by_context() {
        // Two halves of 16 bytes of their own, of four bits each; one code
        // for both takes five bits a byte.
        let half = |seed, first| random(seed, 16, 30_000).into_iter().map(move |b| b + first);
        let data: Vec<u8> = half(1, 0).chain(half(2, 100)).collect();
        assert!(to_brotli(&data).len() < 31_000);
        // Bytes of 16 that the byte before tells from 16 others.
        let turns = random(3, 16, 60_000)
            .into_iter()
            .zip([0, 128].into_iter().cycle());
        let data: Vec<u8> = turns.map(|(byte, turn)| byte + turn).collect();
        assert!(to_brotli(&data).len() < 31_000);
    }

    #[test]
    fn copies_runs_of_a_byte_that_would_take_a_bit_each() {
        // One byte in 20 is a 1; as literals, all take an eighth.
        let bytes = random(4, 20, 100_000).into_iter();
        let data: Vec<u8> = bytes.map(|byte| u8::from(byte == 0)).collect();
        assert!(to_brotli(&data).len() < 100_000 / 18);
    }

    #[test]
    fn cuts_blocks_where_the_bytes_change() {
        // Three kinds of bytes, of which the last occurs the most. The types
        // are numbered as they come.
        let stretch = |first, length| {
            let bytes = random(length as u32, 16, length);
            bytes.into_iter().map(move |byte| u16::from(byte + first))
        };
        let stretches = [(0, 3000), (100, 5000), (0, 4000), (200, 10_000)];
        let symbols = stretches.map(|(first, length)| stretch(first, length));
        let symbols: Vec<u16> = symbols.into_iter().flatten().collect();
        let kinds = split(&symbols, 256);
        let blocks: Vec<&[u8]> = kinds.chunk_by(|a, b| a == b).collect();
        assert_eq!(blocks.len(), 4);
        for ((block, kind), (_, length)) in blocks.iter().zip([0, 1, 0, 2]).zip(stretches) {
            assert_eq!(block[0], kind);
            assert!(block.len().abs_diff(length) < 5, "{}", block.len());
        }
    }

    #[test]
    fn groups_counts_whose_rounded_price_falls() {
        // One more of a symbol among many costs less than rounding takes off.
        let falls = |n: u32| price(&[n + 1, 1]) < price(&[n, 1]);
        let many = (10_000..).find(|&n| falls(n)).unwrap();
        let (map, groups) = group(&[vec![many, 1], vec![1, 0]]);
        assert_eq!((map, groups), (vec![0, 0], vec![vec![many + 1, 1]]));
    }

    #[test]
    fn resolves_distances_as_the_decoder_does() {
        // Section 4's formula for the distance of a symbol above 15.
        for postfix in 0..4 {
            for distance in (1..5000).chain([1 << 20, (1 << 24) - 16]) {
                let Distance {
                    symbol,
                    extra,
                    bits,
                } = Distance::new(distance, postfix);
                let code = symbol - 16;
                assert_eq!(bits, 1 + (code >> (postfix + 1)));
                let high = code >> postfix;
                let low = code & ((1 << postfix) - 1);
                let offset = ((2 + (high & 1)) << bits) - 4;
                assert_eq!(((offset + extra) << postfix) + low + 1, distance);
                assert!((symbol as usize) < Distance::symbols(postfix));
            }
        }
    }
}
