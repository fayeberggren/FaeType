//! The Brotli encoder.
//!
//! Splits input into meta-blocks of 1 MiB. Each meta-block is parsed in a
//! single pass with an epoch-free 4-byte hash chain, recent-distance short-code
//! matching, and 1-step lazy lookahead scored against the meta-block's average
//! literal entropy. Literals, commands, and distances are split into blocks
//! where statistics change, literal and distance contexts are clustered into
//! shared prefix codes, and codes are written with stack-allocated length-limited
//! Huffman coding (`docs/codecs.md`, Compression).

use std::ops::Range;

use super::super::bits::BitWriter;
use super::super::entropy::{BIT, FINE, Tally, add, price, symbol_costs};
use super::super::huffman::{MAX_ALPHABET, MAX_LENGTH, canonical_codes, fast_code_lengths};
use super::*;

/// The input bytes of a meta-block.
const META_BLOCK: usize = 1 << 20;

/// The literal, insert-and-copy, and distance block categories.
const LITERAL: usize = 0;
const COMMAND: usize = 1;
const DISTANCE: usize = 2;

/// The context mode of the literals: signed numbers (section 7.1).
const MODE: u8 = 3;

/// Maximum hash-chain links inspected per position.
const MAX_CHAIN: usize = 16;

/// Hash-chain links inspected during 1-step lazy lookahead.
const LAZY_CHAIN: usize = 8;

/// Stop searching once a match reaches at least this length.
const NICE_LEN: usize = 48;

/// Skip lazy lookahead when the current match is at least this long.
const LAZY_MAX: usize = 20;

/// Insert every position of a match up to this length; longer matches insert
/// only boundary positions.
const INSERT_LIMIT: usize = 24;

/// Maximum chain window size (2 MiB -> 8 MiB `prev` on large inputs).
const MAX_CHAIN_WIN: usize = 1 << 21;

/// Sentinel for an empty hash slot.
const NONE: u32 = u32::MAX;

/// Maximum number of literal Huffman trees clustered per meta-block.
const MAX_LIT_TREES: usize = 16;

/// Precomputed insert length codes for `insert < 256`.
const INSERT_CODE_LO: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut c = 0usize;
    let mut i = 0usize;
    while i < 256 {
        while c + 1 < INSERT_BASE.len() && INSERT_BASE[c + 1] as usize <= i {
            c += 1;
        }
        t[i] = c as u8;
        i += 1;
    }
    t
};

/// Precomputed copy length codes for `copy <= 258`.
const COPY_CODE_LO: [u8; 259] = {
    let mut t = [0u8; 259];
    let mut c = 0usize;
    let mut i = 2usize;
    while i <= 258 {
        while c + 1 < COPY_BASE.len() && COPY_BASE[c + 1] as usize <= i {
            c += 1;
        }
        t[i] = c as u8;
        i += 1;
    }
    t
};

/// Precomputed insert-and-copy symbol `[implicit][insert_code][copy_code]`,
/// or `u16::MAX` when no implicit-distance cell covers that pair.
const CMD_SYM: [[[u16; 24]; 24]; 2] = {
    let mut t = [[[u16::MAX; 24]; 24]; 2];
    let mut cell = 0usize;
    while cell < CELLS.len() {
        let (ib, cb) = CELLS[cell];
        let imp = if cell < 2 { 1 } else { 0 };
        let mut io = 0usize;
        while io < 8 {
            let mut co = 0usize;
            while co < 8 {
                let sym = (cell << 6) | (io << 3) | co;
                if t[imp][ib + io][cb + co] == u16::MAX {
                    t[imp][ib + io][cb + co] = sym as u16;
                }
                co += 1;
            }
            io += 1;
        }
        cell += 1;
    }
    t
};

/// Precomputed canonical codes for RFC 7932 section 3.5's fixed code-length
/// code lengths (`FIXED_CODE_LENGTHS = [2, 4, 3, 2, 2, 4]`).
const FIXED_CL_CODES: [u16; 6] = {
    let mut codes = [0u16; 6];
    let mut bl_count = [0u32; 6];
    let mut i = 0;
    while i < 6 {
        bl_count[FIXED_CODE_LENGTHS[i] as usize] += 1;
        i += 1;
    }
    let mut next_code = [0u32; 6];
    let mut code = 0u32;
    let mut bits = 1;
    while bits <= 5 {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
        bits += 1;
    }
    let mut i = 0;
    while i < 6 {
        let len = FIXED_CODE_LENGTHS[i] as u32;
        let c = next_code[len as usize];
        next_code[len as usize] = c + 1;
        codes[i] = (c as u16).reverse_bits() >> (16 - len);
        i += 1;
    }
    codes
};

/// Compresses `data` into one Brotli stream. Data that nothing shortens grows
/// by up to 70 bytes, and 16 for each MiB. O(n) for n bytes.
pub fn to_brotli(data: &[u8]) -> Vec<u8> {
    to_brotli_with_work(data).0
}

/// Compresses `data` into one Brotli stream and returns `(stream, work)`, where
/// `work` is the exact [`Limits::work`](super::super::Limits::work) unit count
/// that [`from_brotli`] will charge to decode `stream`. O(n) for n bytes.
pub(crate) fn to_brotli_with_work(data: &[u8]) -> (Vec<u8>, u64) {
    assert!(
        data.len() <= u32::MAX as usize - 4,
        "Brotli input exceeds 4 GiB"
    );
    let mut out = Vec::with_capacity((data.len() / 2).max(64));
    let mut bw = BitWriter::new(&mut out);
    let mut work = 0u64;

    // The smallest window that holds all, or the largest.
    let bits = (16..24).find(|&bits| data.len() <= window(bits));
    let bits = bits.unwrap_or(24);
    match bits {
        16 => bw.bits(0, 1),
        17 => bw.bits(1, 7),
        _ => bw.bits((bits - 17) << 1 | 1, 4),
    }
    if data.is_empty() {
        // The last meta-block, and empty.
        bw.bits(0b11, 2);
        bw.align();
        return (out, 0);
    }

    let win = window(bits);
    let mut matcher = Matcher::new(data.len());
    let mut recent = [4u32, 11, 15, 16];
    let mut commands = Vec::new();
    for start in (0..data.len()).step_by(META_BLOCK) {
        let range = start..data.len().min(start + META_BLOCK);
        commands.clear();
        matcher.parse(data, range.clone(), win, recent, &mut commands);
        let plan = Plan::new(data, range, &commands, recent);
        recent = plan.recent;
        work += plan.write(&mut bw);
    }
    bw.align();
    (out, work)
}

/// The furthest a copy reaches back with `bits` window bits (section 9.1).
#[inline]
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
    /// The insert and the copy length code. Without a copy any will do. O(1).
    #[inline(always)]
    fn codes(&self) -> [usize; 2] {
        [insert_code(self.insert), copy_code(self.copy.max(2))]
    }
}

/// Insert length code for `length`. O(1).
#[inline(always)]
fn insert_code(length: u32) -> usize {
    if (length as usize) < INSERT_CODE_LO.len() {
        usize::from(INSERT_CODE_LO[length as usize])
    } else {
        length_code(&INSERT_BASE, length)
    }
}

/// Copy length code for `length >= 2`. O(1).
#[inline(always)]
fn copy_code(length: u32) -> usize {
    if (length as usize) < COPY_CODE_LO.len() {
        usize::from(COPY_CODE_LO[length as usize])
    } else {
        length_code(&COPY_BASE, length)
    }
}

/// The code of `length` by the first length of each code. O(1).
#[inline]
fn length_code(bases: &[u32], length: u32) -> usize {
    bases.partition_point(|&base| base <= length) - 1
}

/// The insert-and-copy symbol of two length codes, of those that imply the
/// last distance or of those that do not, if there is one. O(1).
#[inline(always)]
fn command_symbol([insert, copy]: [usize; 2], implicit: bool) -> Option<usize> {
    let sym = CMD_SYM[usize::from(implicit)][insert][copy];
    (sym != u16::MAX).then_some(usize::from(sym))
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
    #[inline(always)]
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
    #[inline]
    fn symbols(postfix: u32) -> usize {
        16 + (48 << postfix)
    }
}

/// Reads a little-endian `u32` at `ptr.add(at)`.
///
/// # Safety
/// `at + 4` must lie within the backing allocation of `ptr`.
#[inline(always)]
unsafe fn read_u32_unchecked(ptr: *const u8, at: usize) -> u32 {
    // SAFETY: caller guarantees `at + 4` lies within `ptr`'s allocation.
    unsafe { ptr.add(at).cast::<u32>().read_unaligned().to_le() }
}

/// Reads a little-endian `u16` at `ptr.add(at)`.
///
/// # Safety
/// `at + 2` must lie within the backing allocation of `ptr`.
#[inline(always)]
unsafe fn read_u16_unchecked(ptr: *const u8, at: usize) -> u16 {
    // SAFETY: caller guarantees `at + 2` lies within `ptr`'s allocation.
    unsafe { ptr.add(at).cast::<u16>().read_unaligned().to_le() }
}

/// Counts matching bytes starting at `a` and `b`, up to `max_len`. O(length).
///
/// # Safety
/// Both `a` and `b` must be valid for reads of `max_len` bytes.
#[inline(always)]
unsafe fn common_unchecked(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 0usize;
    while len + 8 <= max_len {
        // SAFETY: `len + 8 <= max_len`, so `a.add(len)` is valid for 8 bytes.
        let va = unsafe { a.add(len).cast::<u64>().read_unaligned().to_le() };
        // SAFETY: `len + 8 <= max_len`, so `b.add(len)` is valid for 8 bytes.
        let vb = unsafe { b.add(len).cast::<u64>().read_unaligned().to_le() };
        let diff = va ^ vb;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    // SAFETY: `len < max_len`, so both byte reads lie in bounds.
    while len < max_len && unsafe { *a.add(len) == *b.add(len) } {
        len += 1;
    }
    len
}

/// Multiplicative hash of four bytes into `32 - shift` bits. O(1).
#[inline(always)]
fn hash4(v: u32, shift: u32) -> usize {
    (v.wrapping_mul(0x1e35_a7bd) >> shift) as usize
}

/// Estimates the average literal bit cost of `block` in 1/16th-bits (clamped
/// to `16..=128`, i.e. 1,0 to 8,0 bits/byte) so the matcher avoids taking far
/// matches that cost more than literals on low-entropy data. O(n) for n bytes.
fn avg_literal_cost(block: &[u8]) -> i32 {
    if block.len() < 64 {
        return 112;
    }
    let mut counts = [0u32; 256];
    let step = if block.len() > 8192 { 4 } else { 1 };
    let mut i = 0;
    let mut total = 0u32;
    while i < block.len() {
        counts[usize::from(block[i])] += 1;
        total += 1;
        i += step;
    }
    // `price` returns entropy + header in `BIT` (1 << 16) units.
    let entropy_bits = price(&counts);
    // Subtract approximate header cost (~60 bits) to keep average per symbol.
    // Clamp at 16 (1,0 bit/byte, Huffman's minimum) up to 128 (8,0 bits/byte).
    let avg_16 = (entropy_bits.saturating_sub(60 * u64::from(BIT)) * 16)
        / (u64::from(total) * u64::from(BIT));
    (avg_16 as i32).clamp(16, 128)
}

/// The short codes (other than 0), as bits, of the distances up to `reach` at
/// which the two bytes at `at` occur, found eight bytes at a time. O(1).
#[inline]
fn short_codes(data: &[u8], at: usize, recent: &[u32; 4], reach: usize) -> u32 {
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
        if most > reach || at < most {
            continue;
        }
        let Some(there) = data[at - most..].first_chunk::<8>() else {
            continue;
        };
        let there = u64::from_le_bytes(*there);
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

/// Single-pass hash-chain and recent-distance lazy matcher for Brotli.
struct Matcher {
    head: Vec<u32>,
    prev: Vec<u32>,
    hash_shift: u32,
    win_mask: usize,
    max_chain_dist: usize,
}

impl Matcher {
    /// Allocates hash and chain buffers sized for an input of `len` bytes.
    /// O(min(len, MAX_CHAIN_WIN)).
    fn new(len: usize) -> Self {
        let hash_bits = if len <= 4096 {
            12
        } else if len <= 16_384 {
            13
        } else if len <= 65_536 {
            14
        } else if len <= 262_144 {
            15
        } else {
            16
        };
        let win_size = len
            .clamp(64, MAX_CHAIN_WIN)
            .next_power_of_two()
            .min(MAX_CHAIN_WIN);
        Matcher {
            head: vec![NONE; 1 << hash_bits],
            prev: vec![NONE; win_size],
            hash_shift: 32 - hash_bits,
            win_mask: win_size - 1,
            max_chain_dist: win_size - 1,
        }
    }

    /// Parses `range` of `data` into Brotli commands appended to `commands`,
    /// using 4-byte hash chains, recent-distance short codes, and 1-step lazy
    /// matching scored by the meta-block's average literal entropy.
    /// O(n) for n bytes in `range`.
    fn parse(
        &mut self,
        data: &[u8],
        range: Range<usize>,
        window: usize,
        mut recent: [u32; 4],
        commands: &mut Vec<Command>,
    ) {
        let end = range.end;
        let lit_cost = avg_literal_cost(&data[range.clone()]);
        let ptr = data.as_ptr();
        let hash_shift = self.hash_shift;
        let win_mask = self.win_mask;
        let max_chain_dist = self.max_chain_dist.min(window);

        let mut at = range.start;
        let mut insert = 0u32;
        let mut misses = 0u32;
        // Pending match from previous byte `(len, dist, score)`.
        let mut pending: Option<(usize, u32, i32)> = None;

        while at < end {
            let is_lazy = pending.is_some();
            let chain_limit = if is_lazy {
                LAZY_CHAIN
            } else if misses >= 64 {
                4
            } else {
                MAX_CHAIN
            };

            let cand = self
                .find_match(
                    data,
                    at,
                    end,
                    window,
                    max_chain_dist,
                    &recent,
                    lit_cost,
                    hash_shift,
                    win_mask,
                    chain_limit,
                )
                .filter(|&(clen, cdist, _)| {
                    if recent[0] == 1 && cdist > 1 {
                        let dist_bits = 31 - cdist.leading_zeros() as i32;
                        if at + 2 < end && data[at] == data[at + 1] {
                            let b = data[at];
                            let run = data[at + 1..end].iter().take_while(|&&x| x == b).count();
                            if run + 1 >= clen && lit_cost + 40 < 176 + dist_bits * 16 {
                                return false;
                            }
                        } else if at + 3 < end && data[at + 1] == data[at + 2] {
                            let b = data[at + 1];
                            let run = data[at + 2..end].iter().take_while(|&&x| x == b).count();
                            if run + 2 >= clen && 2 * lit_cost + 40 < 176 + dist_bits * 16 {
                                return false;
                            }
                        }
                        // On low-entropy byte-run data (`lit_cost <= 32`), any run
                        // of repeated bytes compresses in ~0,25 bits/byte via `dist = 1`.
                        // Reject far matches unless they are long enough to pay both
                        // their explicit distance and the cost of evicting `recent[0] = 1`.
                        if lit_cost <= 32 && (clen as i32) * 4 < 256 + dist_bits * 16 {
                            return false;
                        }
                    }
                    true
                });

            let mut commit: Option<(usize, usize, u32)> = None; // (mstart, mlen, mdist)
            if let Some((plen, pdist, pscore)) = pending {
                if let Some((clen, cdist, cscore)) = cand
                    && cscore > pscore + lit_cost - 8
                {
                    // Lazy match at `at` wins: emit `at - 1` as literal.
                    insert += 1;
                    if clen >= LAZY_MAX || at + 1 >= end {
                        pending = None;
                        commit = Some((at, clen, cdist));
                    } else {
                        pending = Some((clen, cdist, cscore));
                        at += 1;
                    }
                } else {
                    pending = None;
                    commit = Some((at - 1, plen, pdist));
                }
            } else if let Some((clen, cdist, cscore)) = cand {
                misses = 0;
                if clen >= LAZY_MAX || at + 1 >= end {
                    commit = Some((at, clen, cdist));
                } else {
                    pending = Some((clen, cdist, cscore));
                    at += 1;
                }
            } else {
                misses = misses.saturating_add(1);
                insert += 1;
                at += 1;
            }

            if let Some((mstart, mlen, mdist)) = commit {
                let already_inserted_to = at + 1;
                commands.push(Command {
                    insert,
                    copy: mlen as u32,
                    distance: mdist,
                });
                insert = 0;
                if mdist != recent[0] {
                    push(&mut recent, mdist);
                }
                let match_end = mstart + mlen;
                let ins_start = (mstart + 1).max(already_inserted_to);
                let limit4 = end.saturating_sub(3);
                let ins_end = match_end.min(limit4);
                if ins_start < ins_end {
                    self.insert_skipped(ptr, ins_start, ins_end, hash_shift, win_mask);
                }
                at = match_end;
            }
        }

        if let Some((plen, pdist, _)) = pending {
            commands.push(Command {
                insert,
                copy: plen as u32,
                distance: pdist,
            });
            insert = 0;
            let match_end = (at - 1) + plen;
            if match_end < end {
                insert = (end - match_end) as u32;
            }
        }
        if insert > 0 || commands.is_empty() {
            commands.push(Command {
                insert,
                copy: 0,
                distance: 0,
            });
        }
    }

    /// Inserts position `at` (when `at + 4 <= end`) and returns the highest-
    /// scoring match `(len, dist, score)` with `score > 0`, or `None`.
    /// O(chain_limit).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn find_match(
        &mut self,
        data: &[u8],
        at: usize,
        end: usize,
        window: usize,
        max_chain_dist: usize,
        recent: &[u32; 4],
        lit_cost: i32,
        hash_shift: u32,
        win_mask: usize,
        chain_limit: usize,
    ) -> Option<(usize, u32, i32)> {
        let max_len = end - at;
        if max_len < 2 {
            return None;
        }
        let ptr = data.as_ptr();
        let reach = at.min(window);

        let mut best_len = 0usize;
        let mut best_dist = 0u32;
        let mut best_score = 0i32;

        // 1. Check `recent[0]` (implicit distance: zero distance bits).
        let r0 = recent[0] as usize;
        if r0 <= reach && r0 > 0 {
            // SAFETY: `at >= r0` and `at + 2 <= end <= data.len()`.
            if unsafe { read_u16_unchecked(ptr, at - r0) == read_u16_unchecked(ptr, at) } {
                // SAFETY: `at - r0 + max_len <= data.len()` and `at + max_len <= data.len()`.
                let len = 2 + unsafe {
                    common_unchecked(ptr.add(at - r0 + 2), ptr.add(at + 2), max_len - 2)
                };
                // Implicit distance costs only command bits (~40 in 1/16-bit units).
                let score = (len as i32) * lit_cost - 40;
                if score > best_score {
                    best_len = len;
                    best_dist = recent[0];
                    best_score = score;
                }
            }
        }

        // 1b. Check RLE distance 1 directly when not already `recent[0]`.
        if r0 != 1 && reach >= 1 && max_len >= 3 {
            // SAFETY: `at >= 1` and `at + 2 < end <= data.len()`.
            let (prev_byte, b0, b1) = unsafe { (*ptr.add(at - 1), *ptr.add(at), *ptr.add(at + 1)) };
            if b0 == prev_byte && b1 == prev_byte {
                // SAFETY: `at + max_len <= end <= data.len()`.
                let len =
                    2 + unsafe { common_unchecked(ptr.add(at + 1), ptr.add(at + 2), max_len - 2) };
                // Distance 1 uses the smallest distance symbol and primes `recent[0] = 1`.
                let score = (len as i32) * lit_cost - 80;
                if score > best_score {
                    best_len = len;
                    best_dist = 1;
                    best_score = score;
                }
            }
        }

        // Insert `at` into the 4-byte hash chain whenever 4 bytes remain.
        let mut chain_head = NONE;
        let mut cur4 = 0u32;
        if max_len >= 4 {
            // SAFETY: `at + 4 <= end <= data.len()`.
            cur4 = unsafe { read_u32_unchecked(ptr, at) };
            let h = hash4(cur4, hash_shift);
            // SAFETY: `h < self.head.len()` and `at & win_mask < self.prev.len()`.
            unsafe {
                chain_head = *self.head.get_unchecked(h);
                *self.head.get_unchecked_mut(h) = at as u32;
                *self.prev.get_unchecked_mut(at & win_mask) = chain_head;
            }
        }

        if best_len >= NICE_LEN || (best_dist == 1 && best_len >= 3 && lit_cost <= 32) {
            return Some((best_len, best_dist, best_score));
        }

        // 2. Check other recent-distance short codes (1..16).
        if max_len >= 3 {
            let mut codes = short_codes(data, at, recent, reach) & !1;
            while codes > 0 {
                let code = codes.trailing_zeros() as usize;
                codes &= codes - 1;
                let Ok(dist) = short_distance(recent, code) else {
                    continue;
                };
                let d = dist as usize;
                if d > reach {
                    continue;
                }
                // SAFETY: `at >= d` and `at + max_len <= data.len()`.
                let len = unsafe { common_unchecked(ptr.add(at - d), ptr.add(at), max_len) };
                if len >= 3 {
                    // Explicit short code costs ~6 bits (~96 in 1/16-bit units).
                    let score = (len as i32) * lit_cost - 96;
                    if score > best_score {
                        best_len = len;
                        best_dist = dist;
                        best_score = score;
                        if best_len >= NICE_LEN {
                            return Some((best_len, best_dist, best_score));
                        }
                    }
                }
            }
        }

        // 3. Search 4-byte hash chain.
        if max_len < 4 || chain_head == NONE {
            return (best_score > 0).then_some((best_len, best_dist, best_score));
        }

        let prev = self.prev.as_ptr();
        let mut cand_u32 = chain_head;
        let mut remaining = chain_limit;
        let mut use_sentinel = best_len >= 4 && best_len < max_len;
        let mut check_off = if use_sentinel { best_len - 1 } else { 0 };
        let mut check_u16 = if use_sentinel {
            // SAFETY: `check_off + 2 <= best_len + 1 <= max_len`.
            unsafe { read_u16_unchecked(ptr, at + check_off) }
        } else {
            0
        };

        while remaining > 0 && cand_u32 != NONE {
            remaining -= 1;
            let cand = cand_u32 as usize;
            let dist = at - cand;
            if dist > max_chain_dist {
                break;
            }
            let matched = if use_sentinel {
                // SAFETY: `cand < at` and `cand + check_off + 2 <= cand + max_len <= data.len()`.
                unsafe {
                    read_u16_unchecked(ptr, cand + check_off) == check_u16
                        && read_u32_unchecked(ptr, cand) == cur4
                }
            } else {
                // SAFETY: `cand < at` and `cand + 4 <= data.len()`.
                unsafe { read_u32_unchecked(ptr, cand) == cur4 }
            };
            if matched {
                // SAFETY: `cand + max_len <= data.len()` and `at + max_len <= data.len()`.
                let len = 4 + unsafe {
                    common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_len - 4)
                };
                let dist_bits = 31 - (dist as u32).leading_zeros();
                // Command + distance symbol + extra bits ≈ 11 + log2(dist) bits.
                let score = (len as i32) * lit_cost - (176 + (dist_bits as i32) * 16);
                if score > best_score {
                    best_len = len;
                    best_dist = dist as u32;
                    best_score = score;
                    if best_len >= NICE_LEN || best_len == max_len {
                        break;
                    }
                    use_sentinel = true;
                    check_off = best_len - 1;
                    // SAFETY: `at + check_off + 2 <= at + max_len <= data.len()`.
                    check_u16 = unsafe { read_u16_unchecked(ptr, at + check_off) };
                    if best_len >= 16 && remaining > 4 {
                        remaining = 4;
                    }
                }
            }
            // SAFETY: `cand & win_mask < self.prev.len()`.
            cand_u32 = unsafe { *prev.add(cand & win_mask) };
        }

        (best_score > 0).then_some((best_len, best_dist, best_score))
    }

    /// Inserts intermediate positions covered by an accepted match into the
    /// 4-byte hash chain. O(min(end - start, INSERT_LIMIT)).
    #[inline]
    fn insert_skipped(
        &mut self,
        ptr: *const u8,
        start: usize,
        end: usize,
        hash_shift: u32,
        win_mask: usize,
    ) {
        let insert_one = |pos: usize, head: &mut [u32], prev: &mut [u32]| {
            // SAFETY: `pos < end <= data.len() - 3`, so `pos + 4 <= data.len()`.
            let v = unsafe { read_u32_unchecked(ptr, pos) };
            let h = hash4(v, hash_shift);
            // SAFETY: `h < head.len()` and `pos & win_mask < prev.len()`.
            unsafe {
                let old = *head.get_unchecked(h);
                *head.get_unchecked_mut(h) = pos as u32;
                *prev.get_unchecked_mut(pos & win_mask) = old;
            }
        };
        if end - start <= INSERT_LIMIT {
            for pos in start..end {
                insert_one(pos, &mut self.head, &mut self.prev);
            }
        } else {
            for pos in start..(start + 3).min(end) {
                insert_one(pos, &mut self.head, &mut self.prev);
            }
            for pos in end.saturating_sub(2)..end {
                insert_one(pos, &mut self.head, &mut self.prev);
            }
        }
    }
}

/// The distance that the short code `code` < 16 stands for after the last four
/// distances, the latest first. O(1).
#[inline]
fn short_distance(recent: &[u32; 4], code: usize) -> Result<u32, Error> {
    let (from, more) = SHORT_CODES[code];
    moved(recent[from], more)
}

/// Makes `distance` the last of the last four distances. O(1).
#[inline]
fn push(recent: &mut [u32; 4], distance: u32) {
    recent.rotate_right(1);
    recent[0] = distance;
}

/// Groups `counts`, how often symbols occur, by which are cheaper to code
/// together, the most frequent first, capped at `max_groups`: each count's
/// group, and what each group counts in all. Counts of nothing join the group
/// before them. O(c × (s + g × u)) for c counts of s symbols, u non-zero, and
/// g ≤ `max_groups`.
fn group_capped(counts: &[Vec<u32>], max_groups: usize) -> (Vec<u8>, Vec<Vec<u32>>) {
    let total = |counts: &[u32]| counts.iter().sum::<u32>();
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.retain(|&at| total(&counts[at]) > 0);
    order.sort_by_key(|&at| std::cmp::Reverse(total(&counts[at])));
    let mut map = vec![0u8; counts.len()];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut tallies: Vec<Tally> = Vec::new();
    let mut own: Vec<(usize, u32)> = Vec::new();
    for at in order {
        own.clear();
        for (sym, &c) in counts[at].iter().enumerate() {
            if c > 0 {
                own.push((sym, c));
            }
        }
        let join = |group: &[u32], mut tally: Tally, own: &[(usize, u32)]| {
            for &(symbol, count) in own {
                tally.add(group[symbol], count);
            }
            tally
        };
        let mut best: Option<(u64, usize)> = None;
        for (idx, (group, &tally)) in groups.iter().zip(&tallies).enumerate() {
            let more = join(group, tally, &own)
                .price()
                .saturating_sub(tally.price());
            if best.is_none_or(|(b, _)| more < b) {
                best = Some((more, idx));
            }
        }
        let alone = price(&counts[at]);
        let best = best.filter(|&(more, _)| more <= alone || groups.len() == max_groups);
        let group = best.map_or(groups.len(), |(_, g)| g);
        if group == groups.len() {
            groups.push(vec![0; counts[at].len()]);
            tallies.push(Tally::default());
        }
        tallies[group] = join(&groups[group], tallies[group], &own);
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

/// [`group_capped`] with Brotli's full 256-group limit. O(c × (s + g × u)).
#[cfg_attr(not(test), allow(dead_code))]
fn group(counts: &[Vec<u32>]) -> (Vec<u8>, Vec<Vec<u32>>) {
    group_capped(counts, 256)
}

/// Flat-histogram version of [`group_capped`] avoiding per-context `Vec`
/// allocations. O(c × (s + g × u)) for c contexts of `alphabet` symbols.
fn group_flat(
    counts: &[u32],
    num_contexts: usize,
    alphabet: usize,
    max_groups: usize,
) -> (Vec<u8>, Vec<Vec<u32>>) {
    let mut totals = vec![0u32; num_contexts];
    let mut order: Vec<usize> = Vec::with_capacity(num_contexts);
    for c in 0..num_contexts {
        let sum: u32 = counts[c * alphabet..(c + 1) * alphabet].iter().sum();
        totals[c] = sum;
        if sum > 0 {
            order.push(c);
        }
    }
    order.sort_unstable_by_key(|&c| std::cmp::Reverse(totals[c]));
    let mut map = vec![0u8; num_contexts];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut tallies: Vec<Tally> = Vec::new();
    let mut own: Vec<(usize, u32)> = Vec::with_capacity(alphabet);
    for at in order {
        let slice = &counts[at * alphabet..(at + 1) * alphabet];
        own.clear();
        let mut alone_tally = Tally::default();
        for (sym, &cnt) in slice.iter().enumerate() {
            if cnt > 0 {
                own.push((sym, cnt));
                alone_tally.add(0, cnt);
            }
        }
        let alone = alone_tally.price();
        let mut best: Option<(u64, usize)> = None;
        for (idx, (grp, &tally)) in groups.iter().zip(&tallies).enumerate() {
            let mut merged = tally;
            for &(sym, cnt) in &own {
                merged.add(grp[sym], cnt);
            }
            let more = merged.price().saturating_sub(tally.price());
            if best.is_none_or(|(b, _)| more < b) {
                best = Some((more, idx));
            }
        }
        let best = best.filter(|&(more, _)| more <= alone || groups.len() == max_groups);
        let g = best.map_or(groups.len(), |(_, g)| g);
        if g == groups.len() {
            groups.push(vec![0; alphabet]);
            tallies.push(Tally::default());
        }
        for &(sym, cnt) in &own {
            tallies[g].add(groups[g][sym], cnt);
            groups[g][sym] += cnt;
        }
        map[at] = g as u8;
    }
    for at in 1..map.len() {
        if totals[at] == 0 {
            map[at] = map[at - 1];
        }
    }
    if groups.is_empty() {
        groups.push(vec![0; alphabet]);
    }
    (map, groups)
}

/// The symbols that get their block type together at first.
const PIECE: usize = 1024;

/// About what one more block takes, with a code, beside its symbols.
const BLOCK: i64 = 64 * FINE as i64;

/// Gives each of `symbols` a block type so that those of one type are alike,
/// numbered as they come. For short streams (`<= 2 * PIECE`), returns a single
/// block type `0`. O(n × (1 + s / p)) for n symbols of `alphabet` size s in
/// pieces of p = [`PIECE`].
fn split(symbols: &[u16], alphabet: usize) -> Vec<u8> {
    if symbols.is_empty() {
        return Vec::new();
    }
    if symbols.len() <= 2 * PIECE {
        return vec![0u8; symbols.len()];
    }
    let mut stretches: Vec<Vec<u32>> = Vec::new();
    let mut stretch_prices: Vec<u64> = Vec::new();
    let mut own = vec![0u32; alphabet];
    for piece in symbols.chunks(PIECE) {
        own.fill(0);
        for &symbol in piece {
            own[usize::from(symbol)] += 1;
        }
        let own_price = price(&own);
        if let (Some(before), Some(&before_price)) = (stretches.last_mut(), stretch_prices.last()) {
            let mut both = own.clone();
            add(&mut both, before);
            let both_price = price(&both);
            if both_price <= before_price + own_price {
                *before = both;
                *stretch_prices.last_mut().unwrap() = both_price;
                continue;
            }
        }
        stretches.push(own.clone());
        stretch_prices.push(own_price);
    }
    if stretches.len() == 1 {
        return vec![0u8; symbols.len()];
    }
    let (types, groups) = group_capped(&stretches, 32);
    if groups.len() == 1 {
        return vec![0u8; symbols.len()];
    }
    let costs: Vec<Vec<u32>> = groups.iter().map(|counts| symbol_costs(counts)).collect();
    let mut kinds: Vec<u8> = Vec::with_capacity(symbols.len());
    let mut start = 0;
    for (&right, counts) in types.iter().zip(&stretches) {
        let middle = kinds.len();
        let end = middle + counts.iter().sum::<u32>() as usize;
        let left = *kinds.last().unwrap_or(&right);
        if left == right {
            kinds.resize(end, right);
            start = middle;
            continue;
        }
        let [by_left, by_right] = [left, right].map(|kind| &costs[usize::from(kind)]);
        let (mut more, mut least, mut border) = (0i64, -BLOCK, start);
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
    let (mut numbers, mut free) = ([None; 256], 0..=255u8);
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
    /// `symbols` of an `alphabet` of so many, in blocks of types `kinds`,
    /// each in one of `contexts` contexts, clustered to at most `max_trees`
    /// prefix codes. O(n) for n symbols, beside context clustering.
    fn new(
        symbols: Vec<u16>,
        alphabet: usize,
        kinds: Vec<u8>,
        contexts: usize,
        max_trees: usize,
        context: impl Fn(usize) -> usize,
    ) -> Coded {
        let types = kinds.iter().max().map_or(1, |&last| usize::from(last) + 1);
        if contexts == 1 || (types == 1 && symbols.len() < 1024) {
            let mut counts = vec![vec![0u32; alphabet]; types];
            for (&sym, &kind) in symbols.iter().zip(&kinds) {
                counts[usize::from(kind)][usize::from(sym)] += 1;
            }
            let map = if contexts == 1 {
                (0..types as u8).collect()
            } else {
                vec![0u8; types * contexts]
            };
            return Coded {
                symbols,
                kinds,
                types,
                contexts,
                map,
                counts,
            };
        }
        let num_ctx = types * contexts;
        let mut flat = vec![0u32; num_ctx * alphabet];
        for (at, (&symbol, &kind)) in symbols.iter().zip(&kinds).enumerate() {
            let c = contexts * usize::from(kind) + context(at);
            flat[c * alphabet + usize::from(symbol)] += 1;
        }
        let (map, counts) = group_flat(&flat, num_ctx, alphabet, max_trees);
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
    commands: &'a [Command],
    /// Each explicit command's distance.
    distances: Vec<Distance>,
    postfix: u32,
    /// The last distances after this meta-block.
    recent: [u32; 4],
    /// Literals, commands, and distances.
    coded: [Coded; 3],
}

impl<'a> Plan<'a> {
    /// Builds the coding plan for `range` of `data` from `commands`.
    /// O(n) for n bytes, beside block splitting and context clustering.
    fn new(
        data: &'a [u8],
        range: Range<usize>,
        commands: &'a [Command],
        mut recent: [u32; 4],
    ) -> Plan<'a> {
        let mut lit_positions: Vec<u32> = Vec::with_capacity(range.len() / 2);
        let mut cmd_symbols: Vec<u16> = Vec::with_capacity(commands.len());
        let mut short: Vec<u8> = Vec::with_capacity(commands.len());
        let mut explicit: Vec<usize> = Vec::with_capacity(commands.len());

        let mut at = range.start;
        for (idx, command) in commands.iter().enumerate() {
            let ins = command.insert as usize;
            for p in at..at + ins {
                lit_positions.push(p as u32);
            }
            at += ins + command.copy as usize;
            let code = if command.copy == 0 {
                0u8
            } else {
                let mut found = 16u8;
                for c in 0..16usize {
                    if short_distance(&recent, c) == Ok(command.distance) {
                        found = c as u8;
                        break;
                    }
                }
                if found != 0 {
                    push(&mut recent, command.distance);
                }
                found
            };
            short.push(code);

            let codes = command.codes();
            let sym = if code == 0 && command.copy > 0 {
                command_symbol(codes, true)
                    .or_else(|| command_symbol(codes, false))
                    .expect("a symbol for any two codes") as u16
            } else {
                command_symbol(codes, false).expect("a symbol for any two codes") as u16
            };
            cmd_symbols.push(sym);
            if sym >= EXPLICIT && command.copy > 0 {
                explicit.push(idx);
            }
        }

        // Choose postfix in 0..=3 using stack histograms.
        let mut best_postfix = 0u32;
        if !explicit.is_empty() {
            let mut best_cost = u64::MAX;
            let mut counts = [0u32; 400];
            for postfix in 0..4u32 {
                let syms = Distance::symbols(postfix);
                counts[..syms].fill(0);
                let mut extra_bits = 0u64;
                for &idx in &explicit {
                    let s = short[idx];
                    if s < 16 {
                        counts[usize::from(s)] += 1;
                    } else {
                        let d = Distance::new(commands[idx].distance, postfix);
                        counts[d.symbol as usize] += 1;
                        extra_bits += u64::from(d.bits);
                    }
                }
                let cost = price(&counts[..syms]) + extra_bits * u64::from(BIT);
                if cost < best_cost {
                    best_cost = cost;
                    best_postfix = postfix;
                }
            }
        }

        let mut distances = Vec::with_capacity(commands.len());
        for (command, &s) in commands.iter().zip(&short) {
            if s < 16 {
                distances.push(Distance {
                    symbol: u32::from(s),
                    ..Distance::default()
                });
            } else {
                distances.push(Distance::new(command.distance, best_postfix));
            }
        }

        let lit_bytes: Vec<u16> = lit_positions
            .iter()
            .map(|&p| u16::from(data[p as usize]))
            .collect();
        let lit_kinds = split(&lit_bytes, 256);
        let lit_coded = Coded::new(lit_bytes, 256, lit_kinds, 64, MAX_LIT_TREES, |i| {
            context(data, lit_positions[i] as usize)
        });

        let cmd_kinds = split(&cmd_symbols, COMMANDS);
        let cmd_coded = Coded::new(cmd_symbols, COMMANDS, cmd_kinds, 1, 32, |_| 0);

        let dist_codes: Vec<u16> = explicit
            .iter()
            .map(|&idx| distances[idx].symbol as u16)
            .collect();
        let dist_alpha = Distance::symbols(best_postfix);
        let dist_kinds = split(&dist_codes, dist_alpha);
        let dist_coded = Coded::new(dist_codes, dist_alpha, dist_kinds, 4, 16, |i| {
            distance_context(commands[explicit[i]].copy)
        });

        Plan {
            data,
            range,
            commands,
            distances,
            postfix: best_postfix,
            recent,
            coded: [lit_coded, cmd_coded, dist_coded],
        }
    }

    /// Writes the meta-block (section 9.2) into `bw` and returns the exact
    /// [`Limits::work`](super::super::Limits::work) units charged by the
    /// decoder. O(n) for n bytes.
    fn write(&self, bw: &mut BitWriter<'_>) -> u64 {
        let mut work = 0u64;
        let last = self.range.end == self.data.len();
        bw.bits(last.into(), 1 + u32::from(last));
        let length = self.range.len() as u32 - 1;
        let nibbles = ((length | 1).ilog2() / 4 + 1).max(4);
        bw.bits(nibbles - 4, 2);
        bw.bits(length, 4 * nibbles);
        if !last {
            bw.bits(0, 1);
        }
        let mut switches = self
            .coded
            .each_ref()
            .map(|coded| Switches::write(bw, coded, &mut work));
        // Postfix bits and no direct distances.
        bw.bits(self.postfix, 2 + 4);
        for _ in 0..self.coded[LITERAL].types {
            bw.bits(MODE.into(), 2);
        }
        work += write_map(bw, &self.coded[LITERAL]);
        work += write_map(bw, &self.coded[DISTANCE]);

        let codes = self.coded.each_ref().map(|coded| {
            coded
                .counts
                .iter()
                .map(|counts| {
                    work += (CODE_WORK + counts.len()) as u64;
                    write_code(bw, counts)
                })
                .collect::<Vec<PackedCode>>()
        });

        let payload_start_bits = bw.bytes.len() * 8 + bw.count as usize;
        let mut put = |bw: &mut BitWriter<'_>, category: usize, ctx: usize| -> u16 {
            let coded = &self.coded[category];
            let at = switches[category].next(bw);
            let kind = usize::from(coded.kinds[at]);
            let code_idx = usize::from(coded.map[coded.contexts * kind + ctx]);
            let sym = coded.symbols[at];
            codes[category][code_idx].write(bw, usize::from(sym));
            sym
        };

        let mut at = self.range.start;
        let mut cmds_done = 0usize;
        let mut lits_done = 0usize;
        let mut peak_free_work = 0u64;
        let mut check_peak = |bw: &BitWriter<'_>, cmds: usize, lits: usize| {
            let bits = (bw.bytes.len() * 8 + bw.count as usize) - payload_start_bits;
            let free = (cmds + lits).saturating_sub(bits);
            let free_cmds = free.min(cmds);
            let fw = (FREE_COMMAND_WORK * free_cmds + (free - free_cmds) / FREE_LITERALS) as u64;
            if fw > peak_free_work {
                peak_free_work = fw;
            }
        };
        for (command, distance) in self.commands.iter().zip(&self.distances) {
            let sym = put(bw, COMMAND, 0);
            cmds_done += 1;
            let [insert, copy] = command.codes();
            bw.bits(command.insert - INSERT_BASE[insert], INSERT_EXTRA[insert]);
            bw.bits(command.copy.max(2) - COPY_BASE[copy], COPY_EXTRA[copy]);
            for p in at..at + command.insert as usize {
                put(bw, LITERAL, context(self.data, p));
                lits_done += 1;
                if lits_done & 4095 == 0 {
                    check_peak(bw, cmds_done, lits_done);
                }
            }
            at += (command.insert + command.copy) as usize;
            if sym >= EXPLICIT && command.copy > 0 {
                put(bw, DISTANCE, distance_context(command.copy));
                bw.bits(distance.extra, distance.bits);
            }
            if cmds_done & 4095 == 0 {
                check_peak(bw, cmds_done, lits_done);
            }
        }

        check_peak(bw, cmds_done, lits_done);
        work + peak_free_work
    }
}

/// Compact prefix code with packed `(len << 16) | code` per symbol.
struct PackedCode {
    packed: Vec<u32>,
}

impl PackedCode {
    /// Builds canonical packed codes from `lengths`. O(s) for s symbols.
    fn from_lengths(lengths: &[u8]) -> Self {
        let mut codes = [0u16; MAX_ALPHABET];
        canonical_codes(lengths, &mut codes[..lengths.len()]);
        let packed = lengths
            .iter()
            .zip(&codes[..lengths.len()])
            .map(|(&l, &c)| (u32::from(l) << 16) | u32::from(c))
            .collect();
        PackedCode { packed }
    }

    /// Writes `symbol` to `bw`. O(1).
    #[inline(always)]
    fn write(&self, bw: &mut BitWriter<'_>, symbol: usize) {
        let p = self.packed[symbol];
        bw.bits(p & 0xffff, p >> 16);
    }
}

/// The context of the byte at `at` as a literal. O(1).
#[inline(always)]
fn context(data: &[u8], at: usize) -> usize {
    let p1 = if at >= 1 { data[at - 1] } else { 0 };
    let p2 = if at >= 2 { data[at - 2] } else { 0 };
    literal_context(&CONTEXTS[usize::from(MODE)], p1, p2)
}

/// The context of the distance of a copy of `length` bytes (section 7.2). O(1).
#[inline(always)]
fn distance_context(length: u32) -> usize {
    length.min(5) as usize - 2
}

/// The block switches of a category, as they are written.
struct Switches<'a> {
    coded: &'a Coded,
    codes: Option<[PackedCode; 2]>,
    passed: usize,
    last: [usize; 2],
}

impl<'a> Switches<'a> {
    const FIRST: [usize; 2] = [0, 1];

    /// Writes a category's number of block types, switch codes, and first
    /// block's count. O(n) for n symbols.
    fn write(bw: &mut BitWriter<'_>, coded: &'a Coded, work: &mut u64) -> Self {
        write_number(bw, coded.types);
        let codes = (coded.types > 1).then(|| {
            let mut types = vec![0u32; coded.types + 2];
            let mut counts = [0u32; BLOCK_COUNT_BASE.len()];
            let mut last = Self::FIRST;
            for (index, run) in coded.kinds.chunk_by(|a, b| a == b).enumerate() {
                counts[length_code(&BLOCK_COUNT_BASE, run.len() as u32)] += 1;
                if index > 0 {
                    types[type_symbol(&mut last, run[0], coded.types)] += 1;
                }
            }
            *work += (CODE_WORK + types.len() + CODE_WORK + counts.len()) as u64;
            let codes = [write_code(bw, &types), write_code(bw, &counts)];
            write_count(bw, &codes[1], &coded.kinds);
            codes
        });
        Switches {
            coded,
            codes,
            passed: 0,
            last: Self::FIRST,
        }
    }

    /// Returns the next symbol index, writing a block switch when due. O(1)
    /// amortized.
    #[inline(always)]
    fn next(&mut self, bw: &mut BitWriter<'_>) -> usize {
        let at = self.passed;
        self.passed += 1;
        if let Some([types, counts]) = &self.codes
            && at > 0
            && self.coded.kinds[at - 1] != self.coded.kinds[at]
        {
            let rest = &self.coded.kinds[at..];
            types.write(bw, type_symbol(&mut self.last, rest[0], self.coded.types));
            write_count(bw, counts, rest);
        }
        at
    }
}

/// The symbol of the block type `kind` after `last`. O(1).
#[inline]
fn type_symbol(last: &mut [usize; 2], kind: u8, types: usize) -> usize {
    let kind = usize::from(kind);
    let [current, before] = std::mem::replace(last, [kind, last[0]]);
    match kind {
        _ if kind == before => 0,
        _ if kind == (current + 1) % types => 1,
        _ => kind + 2,
    }
}

/// Writes the run length starting at `kinds[0]`. O(run).
fn write_count(bw: &mut BitWriter<'_>, code: &PackedCode, kinds: &[u8]) {
    let count = kinds.iter().take_while(|&&k| k == kinds[0]).count() as u32;
    let symbol = length_code(&BLOCK_COUNT_BASE, count);
    code.write(bw, symbol);
    bw.bits(count - BLOCK_COUNT_BASE[symbol], BLOCK_COUNT_EXTRA[symbol]);
}

/// Writes a number of block types or codes, 1 to 256 (section 9.2). O(1).
fn write_number(bw: &mut BitWriter<'_>, n: usize) {
    let rest = n as u32 - 1;
    match rest.checked_ilog2() {
        None => bw.bits(0, 1),
        Some(bits) => {
            bw.bits(bits << 1 | 1, 4);
            bw.bits(rest - (1 << bits), bits);
        }
    }
}

/// Writes a category's number of codes and its context map (section 7.3),
/// returning the decoder work units charged for it. O(m) for a map of m codes.
fn write_map(bw: &mut BitWriter<'_>, coded: &Coded) -> u64 {
    let codes = coded.counts.len();
    write_number(bw, codes);
    if codes == 1 {
        return 0;
    }
    let mut order = [0u8; 256];
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut values = Vec::with_capacity(coded.map.len());
    for &code in &coded.map {
        let at = order.iter().position(|&other| other == code).unwrap();
        order[..=at].rotate_right(1);
        values.push(at);
    }
    let zeros = values
        .chunk_by(|a, b| a == b)
        .filter(|run| run[0] == 0)
        .map(<[usize]>::len);
    let most = zeros.max().unwrap_or(1).ilog2();
    let mut symbols: Vec<(usize, u32)> = Vec::with_capacity(values.len());
    for run in values.chunk_by(|a, b| a == b) {
        if run[0] == 0 {
            let power = run.len().ilog2();
            symbols.push((power as usize, run.len() as u32 - (1 << power)));
        } else {
            symbols.extend(run.iter().map(|&value| (value + most as usize, 0)));
        }
    }
    let alphabet = most as usize + codes;
    let mut counts = vec![0u32; alphabet];
    for &(symbol, _) in &symbols {
        counts[symbol] += 1;
    }
    match most {
        0 => bw.bits(0, 1),
        _ => bw.bits((most - 1) << 1 | 1, 5),
    }
    let code = write_code(bw, &counts);
    for (symbol, extra) in symbols {
        code.write(bw, symbol);
        if symbol <= most as usize {
            bw.bits(extra, symbol as u32);
        }
    }
    // Moved to front.
    bw.bits(1, 1);
    (2 * coded.map.len() + CODE_WORK + alphabet) as u64
}

/// Exact RFC 7932 bit cost (header + payload) of encoding symbols with
/// `orig_counts` using `lengths`. O(s) for alphabet size s.
fn eval_brotli_tree_cost(orig_counts: &[u32], lengths: &[u8]) -> u64 {
    let alpha = orig_counts.len();
    let mut used_n = 0usize;
    let mut last_used = 0usize;
    let mut pay_bits = 0u64;
    for (s, (&c, &l)) in orig_counts.iter().zip(lengths).enumerate() {
        if l > 0 {
            used_n += 1;
            last_used = s;
            pay_bits += u64::from(c) * u64::from(l);
        } else if c > 0 {
            return u64::MAX / 2;
        }
    }
    if used_n <= 4 {
        let bits = u64::from(alpha.next_power_of_two().ilog2());
        let nsym = used_n.max(1) as u64;
        let hdr = 2 + 2 + nsym * bits + u64::from(used_n == 4);
        return hdr + if used_n <= 1 { 0 } else { pay_bits };
    }
    let end = last_used + 1;
    let mut rle = [(0u8, 0u8); MAX_ALPHABET];
    let rle_len = length_symbols_into(&lengths[..end], &mut rle);
    let mut cl_counts = [0u32; 18];
    for &(sym, _) in &rle[..rle_len] {
        cl_counts[usize::from(sym)] += 1;
    }
    let mut own = [0u8; 18];
    fast_code_lengths(&cl_counts, 5, &mut own);
    let ordered = CODE_LENGTH_ORDER.map(|sym| own[sym]);
    let skipped = match ordered {
        [0, 0, 0, ..] => 3,
        [0, 0, ..] => 2,
        _ => 0,
    };
    let last = ordered.iter().rposition(|&l| l > 0).expect("a length") + 1;
    let single_cl = own.iter().filter(|&&l| l > 0).count() == 1;
    let ord_end = if single_cl { ordered.len() } else { last };
    let mut hdr = 2u64;
    for &l in &ordered[skipped..ord_end] {
        hdr += u64::from(FIXED_CODE_LENGTHS[usize::from(l)]);
    }
    if single_cl {
        own.fill(0);
    }
    for &(sym, _) in &rle[..rle_len] {
        let s = usize::from(sym);
        hdr += u64::from(own[s]);
        if s >= 16 {
            hdr += (s - 14) as u64;
        }
    }
    hdr + pay_bits
}

/// Zopfli-style RLE count smoother that bridges non-locked zero gaps
/// (`run < zero_lock`) when `0` lies within the running tolerance of a
/// low-count stride, producing longer equal-length code runs. O(s) for
/// alphabet size s.
fn smooth_rle_bridged(
    counts: &[u32],
    out: &mut [u32],
    zero_lock: usize,
    tol_shift: u32,
    min_tol: u32,
    min_stride: usize,
) {
    debug_assert_eq!(counts.len(), out.len());
    debug_assert!(counts.len() <= MAX_ALPHABET);
    out.copy_from_slice(counts);
    let mut len = out.len();
    while len > 0 && out[len - 1] == 0 {
        len -= 1;
    }
    if len < 5 {
        return;
    }
    let mut good = [false; MAX_ALPHABET];
    let mut i = 0;
    while i < len {
        let v = out[i];
        let mut run = 1;
        while i + run < len && out[i + run] == v {
            run += 1;
        }
        if (v == 0 && run >= zero_lock) || (v != 0 && run >= 7) {
            good[i..i + run].fill(true);
        }
        i += run;
    }
    let mut i = 0;
    while i < len {
        if good[i] {
            i += 1;
            continue;
        }
        let start = i;
        let mut sum = u64::from(out[i]);
        let mut stride = 1usize;
        let mut has_nonzero = out[i] > 0;
        i += 1;
        while i < len && !good[i] {
            let avg = (sum / stride as u64) as u32;
            let limit = (avg >> tol_shift).max(min_tol);
            if out[i].abs_diff(avg) > limit {
                break;
            }
            sum += u64::from(out[i]);
            has_nonzero |= out[i] > 0;
            stride += 1;
            i += 1;
        }
        if stride >= min_stride && has_nonzero {
            let avg = ((sum + (stride as u64 / 2)) / stride as u64) as u32;
            out[start..start + stride].fill(avg.max(1));
        }
    }
}

/// Exact-MDL RFC 7932 Huffman code lengths across raw counts and up to three
/// Kraft-friendly zero-gap-bridged RLE candidates. O(s log s) for alphabet
/// size s.
fn mdl_code_lengths(orig_counts: &[u32], out: &mut [u8]) {
    let alpha = orig_counts.len();
    debug_assert_eq!(alpha, out.len());
    debug_assert!(alpha <= MAX_ALPHABET);
    let mut used_n = 0usize;
    let mut total = 0u64;
    let mut first_nz = usize::MAX;
    let mut last_nz = 0usize;
    for (s, &c) in orig_counts.iter().enumerate() {
        if c > 0 {
            used_n += 1;
            total += u64::from(c);
            if first_nz == usize::MAX {
                first_nz = s;
            }
            last_nz = s;
        }
    }
    if used_n <= 4 {
        fast_code_lengths(orig_counts, MAX_LENGTH, out);
        return;
    }
    let mut best_lens = [0u8; MAX_ALPHABET];
    let mut cand_lens = [0u8; MAX_ALPHABET];
    let mut buf = [0u32; MAX_ALPHABET];

    fast_code_lengths(orig_counts, MAX_LENGTH, &mut best_lens[..alpha]);
    let mut best_cost = eval_brotli_tree_cost(orig_counts, &best_lens[..alpha]);

    let mut try_candidate = |pseudo: &[u32], limit: usize| {
        let nz = pseudo.iter().filter(|&&c| c > 0).count();
        let req = (nz.next_power_of_two().ilog2() as usize).max(1);
        let lim = limit.max(req).min(MAX_LENGTH);
        fast_code_lengths(pseudo, lim, &mut cand_lens[..alpha]);
        let cost = eval_brotli_tree_cost(orig_counts, &cand_lens[..alpha]);
        if cost < best_cost {
            best_cost = cost;
            best_lens[..alpha].copy_from_slice(&cand_lens[..alpha]);
        }
    };

    // Candidate 1: zero-bridging RLE smooth.
    smooth_rle_bridged(orig_counts, &mut buf[..alpha], 5, 1, 4, 3);
    try_candidate(&buf[..alpha], MAX_LENGTH);

    // Candidate 2: wider zero-bridging with tight depth clamp on small/medium trees.
    if total < 8192 {
        smooth_rle_bridged(orig_counts, &mut buf[..alpha], 8, 0, 6, 2);
        let nz = buf[..alpha].iter().filter(|&&c| c > 0).count();
        let req = (nz.next_power_of_two().ilog2() as usize).max(1);
        try_candidate(&buf[..alpha], req + 1);
    }

    // Candidate 3: dense support on small trees (< 2048 symbols).
    if total < 2048 {
        buf[..alpha].copy_from_slice(orig_counts);
        for v in &mut buf[first_nz..=last_nz] {
            if *v == 0 {
                *v = 1;
            }
        }
        let span = last_nz + 1 - first_nz;
        let span_lim = (span.next_power_of_two().ilog2() as usize).clamp(1, MAX_LENGTH);
        try_candidate(&buf[..alpha], span_lim + 1);
    }

    out.copy_from_slice(&best_lens[..alpha]);
}

/// Writes a prefix code for symbols that occur `counts` times (section 3),
/// using exact-MDL length-limited Huffman coding with Kraft-friendly zero-gap
/// bridging, and returns its packed encoding table. O(s log s) for s symbols.
fn write_code(bw: &mut BitWriter<'_>, counts: &[u32]) -> PackedCode {
    let alpha = counts.len();
    debug_assert!(alpha <= MAX_ALPHABET);
    let mut lengths = [0u8; MAX_ALPHABET];
    mdl_code_lengths(counts, &mut lengths[..alpha]);

    let mut used = [0usize; MAX_ALPHABET];
    let mut used_n = 0usize;
    for (sym, &l) in lengths[..alpha].iter().enumerate() {
        if l > 0 {
            used[used_n] = sym;
            used_n += 1;
        }
    }

    if used_n <= 4 {
        let used = &mut used[..used_n.max(1)];
        if used_n < 2 {
            lengths[..alpha].fill(0);
            if used_n == 0 {
                used[0] = 0;
            }
        } else {
            used.sort_by_key(|&sym| lengths[sym]);
        }
        bw.bits(1, 2);
        bw.bits((used.len() - 1) as u32, 2);
        let bits = alpha.next_power_of_two().ilog2();
        for &sym in used.iter() {
            bw.bits(sym as u32, bits);
        }
        if used.len() == 4 {
            bw.bits(u32::from(lengths[used[0]] == 1), 1);
        }
        return PackedCode::from_lengths(&lengths[..alpha]);
    }

    let end = used[used_n - 1] + 1;
    let mut rle = [(0u8, 0u8); MAX_ALPHABET];
    let rle_len = length_symbols_into(&lengths[..end], &mut rle);

    let mut cl_counts = [0u32; 18];
    for &(sym, _) in &rle[..rle_len] {
        cl_counts[usize::from(sym)] += 1;
    }
    let mut own = [0u8; 18];
    fast_code_lengths(&cl_counts, 5, &mut own);
    let ordered = CODE_LENGTH_ORDER.map(|sym| own[sym]);
    let skipped = match ordered {
        [0, 0, 0, ..] => 3,
        [0, 0, ..] => 2,
        _ => 0,
    };
    let last = ordered.iter().rposition(|&l| l > 0);
    let mut ord_end = last.expect("a length") + 1;
    if own.iter().filter(|&&l| l > 0).count() == 1 {
        ord_end = ordered.len();
        own.fill(0);
    }
    bw.bits(skipped as u32, 2);
    for &l in &ordered[skipped..ord_end] {
        let li = usize::from(l);
        bw.bits(
            u32::from(FIXED_CL_CODES[li]),
            u32::from(FIXED_CODE_LENGTHS[li]),
        );
    }
    let mut own_codes = [0u16; 18];
    canonical_codes(&own, &mut own_codes);
    for &(sym, extra) in &rle[..rle_len] {
        let s = usize::from(sym);
        bw.bits(u32::from(own_codes[s]), u32::from(own[s]));
        if s >= 16 {
            bw.bits(u32::from(extra), (s - 14) as u32);
        }
    }
    PackedCode::from_lengths(&lengths[..alpha])
}

/// Encodes `lengths` into section 3.5 `(symbol, extra)` pairs in `out`,
/// returning the count written. O(n) for n lengths.
fn length_symbols_into(lengths: &[u8], out: &mut [(u8, u8)]) -> usize {
    let mut n = 0usize;
    let mut previous = 8u8;
    let mut i = 0usize;
    while i < lengths.len() {
        let length = lengths[i];
        let mut count = 1usize;
        while i + count < lengths.len() && lengths[i + count] == length {
            count += 1;
        }
        i += count;
        if length > 0 && length != previous {
            out[n] = (length, 0);
            n += 1;
            previous = length;
            count -= 1;
        }
        if count < 3 {
            for _ in 0..count {
                out[n] = (length, 0);
                n += 1;
            }
            continue;
        }
        let (symbol, bits) = if length == 0 {
            (17u8, 3u32)
        } else {
            (16u8, 2u32)
        };
        let first = n;
        let mut rest = count as u32 - 2;
        while rest > 0 {
            out[n] = (symbol, ((rest - 1) & ((1 << bits) - 1)) as u8);
            n += 1;
            rest = (rest - 1) >> bits;
        }
        out[first..n].reverse();
    }
    n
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
