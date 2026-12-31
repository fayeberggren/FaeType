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

use super::super::bits::{BitWriter, FastBitWriter};
use super::super::entropy::{BIT, FINE, Tally, nlog2n, price, symbol_costs_into};
use super::super::huffman::{MAX_ALPHABET, MAX_LENGTH, canonical_codes, fast_code_lengths};
use super::*;

/// The input bytes of a meta-block.
const META_BLOCK: usize = 1 << 20;

/// The literal, insert-and-copy, and distance block categories.
const LITERAL: usize = 0;
const COMMAND: usize = 1;
const DISTANCE: usize = 2;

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
const MAX_LIT_TREES: usize = 160;

/// Calibrated complex-tree header overhead (bits) used when splitting
/// 704-symbol command streams (matching RFC 7932 header cost).
const SPLIT_HDR_CMD: u32 = 280;

/// Precomputed `(insert_code, copy_code)` decoded from each insert-and-copy
/// command symbol `0..704`.
const CMD_DECODE: [(u8, u8); 704] = {
    let mut t = [(0u8, 0u8); 704];
    let mut sym = 0usize;
    while sym < 704 {
        let (ib, cb) = CELLS[sym >> 6];
        let io = (sym >> 3) & 7;
        let co = sym & 7;
        t[sym] = ((ib + io) as u8, (cb + co) as u8);
        sym += 1;
    }
    t
};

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

/// [`group_capped`] with Brotli's full 256-group limit. O(c × (s + g × u)).
#[cfg(test)]
fn group(counts: &[Vec<u32>]) -> (Vec<u8>, Vec<Vec<u32>>) {
    group_capped(counts, 256, 60, 5)
}

/// Groups `counts`, how often symbols occur, by which are cheaper to code
/// together, the most frequent first, capped at `max_groups`: each count's
/// group, and what each group counts in all. Counts of nothing join the group
/// before them. O(c × (s + g × u)) for c counts of s symbols, u non-zero, and
/// g ≤ `max_groups`.
fn group_capped(
    counts: &[Vec<u32>],
    max_groups: usize,
    hdr_base: u32,
    hdr_per_half: u32,
) -> (Vec<u8>, Vec<Vec<u32>>) {
    let total = |counts: &[u32]| counts.iter().sum::<u32>();
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.retain(|&at| total(&counts[at]) > 0);
    order.sort_unstable_by_key(|&at| std::cmp::Reverse(total(&counts[at])));
    let mut map = vec![0u8; counts.len()];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut tallies: Vec<Tally> = Vec::new();
    let mut group_prices: Vec<u64> = Vec::new();
    let mut own: Vec<(usize, u32, u64)> = Vec::new();
    for at in order {
        own.clear();
        let mut alone_tally = Tally::default();
        for (sym, &c) in counts[at].iter().enumerate() {
            if c > 0 {
                let nl = nlog2n(c);
                own.push((sym, c, nl));
                alone_tally.add_pre(0, c, nl);
            }
        }
        let join = |group: &[u32], mut tally: Tally, own: &[(usize, u32, u64)]| {
            for &(symbol, count, nl) in own {
                tally.add_pre(group[symbol], count, nl);
            }
            tally
        };
        let mut best: Option<(u64, usize)> = None;
        for (idx, ((group, &tally), &gprice)) in
            groups.iter().zip(&tallies).zip(&group_prices).enumerate()
        {
            let more = join(group, tally, &own)
                .price_with_header(hdr_base, hdr_per_half)
                .saturating_sub(gprice);
            if best.is_none_or(|(b, _)| more < b) {
                best = Some((more, idx));
            }
        }
        let alone = alone_tally.price_with_header(hdr_base, hdr_per_half);
        let best = best.filter(|&(more, _)| more <= alone || groups.len() == max_groups);
        let group = best.map_or(groups.len(), |(_, g)| g);
        if group == groups.len() {
            groups.push(vec![0; counts[at].len()]);
            tallies.push(Tally::default());
            group_prices.push(0);
        }
        tallies[group] = join(&groups[group], tallies[group], &own);
        group_prices[group] = tallies[group].price_with_header(hdr_base, hdr_per_half);
        for &(sym, c, _) in &own {
            groups[group][sym] += c;
        }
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

/// Sparse-histogram context clustering with 16-bin coarse pre-filtering for
/// 256-symbol alphabets. O(n + c × (u + k)) for n entries, c contexts, u
/// distinct symbols per context, and k candidate groups checked.
fn group_sparse(
    entries: &[u16],
    offsets: &[usize],
    totals: &[u32],
    alphabet: usize,
    max_groups: usize,
    hdr_base: u32,
    hdr_per_half: u32,
) -> (Vec<u8>, Vec<Vec<u32>>) {
    let num_contexts = totals.len();
    let mut order: Vec<usize> = Vec::with_capacity(num_contexts);
    for (c, &sum) in totals.iter().enumerate() {
        if sum > 0 {
            order.push(c);
        }
    }
    order.sort_unstable_by_key(|&c| std::cmp::Reverse(totals[c]));
    let mut map = vec![0u8; num_contexts];
    let mut flat_groups: Vec<u32> =
        Vec::with_capacity(max_groups.min(order.len()).max(1) * alphabet);
    let mut num_groups = 0usize;
    let mut tallies: Vec<Tally> = Vec::with_capacity(max_groups.min(order.len()).max(1));
    let mut group_prices: Vec<u64> = Vec::with_capacity(max_groups.min(order.len()).max(1));
    let mut scratch = vec![0u32; alphabet];
    let mut own: Vec<(u16, u32, u64)> = Vec::with_capacity(alphabet);
    for at in order {
        own.clear();
        let mut alone_tally = Tally::default();
        for &sym in &entries[offsets[at]..offsets[at + 1]] {
            let s = usize::from(sym);
            if scratch[s] == 0 {
                own.push((sym, 0, 0));
            }
            scratch[s] += 1;
        }
        for &mut (sym, ref mut cnt, ref mut nl) in &mut own {
            let s = usize::from(sym);
            let c = scratch[s];
            scratch[s] = 0;
            let c_nl = nlog2n(c);
            *cnt = c;
            *nl = c_nl;
            alone_tally.add_pre(0, c, c_nl);
        }
        let alone = alone_tally.price_with_header(hdr_base, hdr_per_half);
        let allow_new = num_groups < max_groups && (num_groups == 0 || totals[at] >= 24);
        let mut best: Option<(u64, usize)> = None;
        let scan = if totals[at] < 8 && num_groups > 4 {
            4
        } else {
            num_groups
        };
        for idx in 0..scan {
            let grp = &flat_groups[idx * alphabet..(idx + 1) * alphabet];
            let mut merged = tallies[idx];
            for &(sym, cnt, nl) in &own {
                merged.add_pre(grp[usize::from(sym)], cnt, nl);
            }
            let more = merged
                .price_with_header(hdr_base, hdr_per_half)
                .saturating_sub(group_prices[idx]);
            if best.is_none_or(|(b, _)| more < b) {
                best = Some((more, idx));
            }
        }
        let best = best.filter(|&(more, _)| more <= alone || !allow_new);
        let g = best.map_or(num_groups, |(_, g)| g);
        if g == num_groups {
            flat_groups.resize((num_groups + 1) * alphabet, 0);
            tallies.push(Tally::default());
            group_prices.push(0);
            num_groups += 1;
        }
        let grp = &mut flat_groups[g * alphabet..(g + 1) * alphabet];
        for &(sym, cnt, nl) in &own {
            let slot = &mut grp[usize::from(sym)];
            tallies[g].add_pre(*slot, cnt, nl);
            *slot += cnt;
        }
        group_prices[g] = tallies[g].price_with_header(hdr_base, hdr_per_half);
        map[at] = g as u8;
    }
    for at in 1..map.len() {
        if totals[at] == 0 {
            map[at] = map[at - 1];
        }
    }
    let groups = if num_groups == 0 {
        vec![vec![0; alphabet]]
    } else {
        (0..num_groups)
            .map(|g| flat_groups[g * alphabet..(g + 1) * alphabet].to_vec())
            .collect()
    };
    (map, groups)
}

/// Fast ASCII-ratio literal context mode selector: chooses `UTF8` (2) for
/// printable ASCII blocks and `Signed` (3) for binary blocks, avoiding
/// `LSB6`/`MSB6` overfitting on small blocks. O(n) for n sampled literals.
fn choose_literal_modes_fast(
    data: &[u8],
    lit_positions: &[u32],
    lit_kinds: &[u8],
    types: usize,
) -> Vec<u8> {
    let mut modes = vec![3u8; types];
    if lit_positions.len() < 256 {
        return modes;
    }
    let mut ascii_cnt = vec![0u32; types];
    let mut tot_cnt = vec![0u32; types];
    let step = (lit_positions.len() / (types * 256).max(1)).max(1);
    let mut i = 0usize;
    while i < lit_positions.len() {
        let t = usize::from(lit_kinds[i]);
        let b = data[lit_positions[i] as usize];
        tot_cnt[t] += 1;
        if (0x20..=0x7e).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t' {
            ascii_cnt[t] += 1;
        }
        i += step;
    }
    for t in 0..types {
        if tot_cnt[t] >= 32 && ascii_cnt[t] * 4 >= tot_cnt[t] * 3 {
            modes[t] = 2; // UTF8
        }
    }
    modes
}

/// About what one more block takes, with a code, beside its symbols.
const BLOCK: i64 = 64 * FINE as i64;

/// Fast literal block splitter using flat `[u32; 256]` histograms, a 16-bin
/// coarse pre-filter during stretch clustering, and optional segment hints.
/// O(n + k × g) for n literals, k stretches, and g ≤ `max_types` groups.
fn split_literals_fast(
    symbols: &[u8],
    segments: &[usize],
    max_types: usize,
    split_hdr: u32,
) -> Vec<u8> {
    const PIECE: usize = 512;
    if symbols.is_empty() {
        return Vec::new();
    }
    let piece = if symbols.len() > 262_144 { 1024 } else { PIECE };
    let min_seg = 384usize;
    let mut ranges: Vec<Range<usize>> =
        Vec::with_capacity(symbols.len() / piece + segments.len() + 2);
    if segments.is_empty() {
        if symbols.len() <= 2 * piece {
            return vec![0u8; symbols.len()];
        }
        for start in (0..symbols.len()).step_by(piece) {
            ranges.push(start..(start + piece).min(symbols.len()));
        }
    } else {
        let mut prev = 0usize;
        for &seg in segments.iter().chain(std::iter::once(&symbols.len())) {
            let end = seg.min(symbols.len());
            if end <= prev {
                continue;
            }
            if end < symbols.len() && end - prev < min_seg {
                continue;
            }
            let mut s = prev;
            while s < end {
                let next = if end - s <= piece + piece / 2 {
                    end
                } else {
                    s + piece
                };
                ranges.push(s..next);
                s = next;
            }
            prev = end;
        }
        if prev < symbols.len() {
            if let Some(last) = ranges.last_mut()
                && symbols.len() - prev < min_seg
            {
                last.end = symbols.len();
            } else {
                ranges.push(prev..symbols.len());
            }
        }
        if ranges.len() <= 1 {
            return vec![0u8; symbols.len()];
        }
    }

    let mut stretch_hists: Vec<u32> = Vec::with_capacity(ranges.len().min(64) * 256);
    let mut stretch_lens: Vec<usize> = Vec::new();
    let mut stretch_tallies: Vec<Tally> = Vec::new();
    let mut stretch_prices: Vec<u64> = Vec::new();
    let mut own = [0u32; 256];
    let mut used = [0u8; 256];
    for r in ranges {
        let rlen = r.len();
        let mut nu = 0usize;
        for &b in &symbols[r] {
            let idx = usize::from(b);
            if own[idx] == 0 {
                used[nu] = b;
                nu += 1;
            }
            own[idx] += 1;
        }
        let mut own_tally = Tally::default();
        for &b in &used[..nu] {
            own_tally.add(0, own[usize::from(b)]);
        }
        let own_price = own_tally.price();
        let n_st = stretch_lens.len();
        let merged = if n_st > 0 {
            let base = (n_st - 1) * 256;
            let before = &mut stretch_hists[base..base + 256];
            let mut both_tally = stretch_tallies[n_st - 1];
            for &b in &used[..nu] {
                let idx = usize::from(b);
                both_tally.add(before[idx], own[idx]);
            }
            let both_price = both_tally.price();
            if both_price <= stretch_prices[n_st - 1] + own_price {
                for &b in &used[..nu] {
                    let idx = usize::from(b);
                    before[idx] += own[idx];
                }
                stretch_lens[n_st - 1] += rlen;
                stretch_tallies[n_st - 1] = both_tally;
                stretch_prices[n_st - 1] = both_price;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !merged {
            let base = stretch_hists.len();
            stretch_hists.resize(base + 256, 0);
            for &b in &used[..nu] {
                let idx = usize::from(b);
                stretch_hists[base + idx] = own[idx];
            }
            stretch_lens.push(rlen);
            stretch_tallies.push(own_tally);
            stretch_prices.push(own_price);
        }
        for &b in &used[..nu] {
            own[usize::from(b)] = 0;
        }
    }
    let n_st = stretch_lens.len();
    if n_st <= 1 {
        return vec![0u8; symbols.len()];
    }

    let mut order: Vec<usize> = (0..n_st).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(stretch_lens[i]));
    let mut types = vec![0u8; n_st];
    let mut g_hists: Vec<u32> = Vec::with_capacity(max_types.min(n_st) * 256);
    let mut g_tallies: Vec<Tally> = Vec::with_capacity(max_types.min(n_st));
    let mut g_prices: Vec<u64> = Vec::with_capacity(max_types.min(n_st));
    let mut g_coarse: Vec<[u32; 16]> = Vec::with_capacity(max_types.min(n_st));
    let mut g_ctally: Vec<Tally> = Vec::with_capacity(max_types.min(n_st));
    let mut g_cprice: Vec<u64> = Vec::with_capacity(max_types.min(n_st));
    let mut ng = 0usize;
    let mut own_nz: Vec<(usize, u32, u64)> = Vec::with_capacity(256);
    for at in order {
        let h = &stretch_hists[at * 256..(at + 1) * 256];
        own_nz.clear();
        let mut own_c = [0u32; 16];
        for (sym, &c) in h.iter().enumerate() {
            if c > 0 {
                own_nz.push((sym, c, nlog2n(c)));
                own_c[sym >> 4] += c;
            }
        }
        let alone = stretch_tallies[at].price_with_header(split_hdr, 5);
        let mut best: Option<(u64, usize)> = None;
        if ng > 6 {
            let mut top = [(u64::MAX, 0usize); 3];
            let mut own_c_nz = [(0usize, 0u32, 0u64); 16];
            let mut nc = 0usize;
            for (b, &cnt) in own_c.iter().enumerate() {
                if cnt > 0 {
                    own_c_nz[nc] = (b, cnt, nlog2n(cnt));
                    nc += 1;
                }
            }
            for idx in 0..ng {
                let cgrp = &g_coarse[idx];
                let mut m = g_ctally[idx];
                for &(b, cnt, nl) in &own_c_nz[..nc] {
                    m.add_pre(cgrp[b], cnt, nl);
                }
                let mc = m
                    .price_with_header(split_hdr, 5)
                    .saturating_sub(g_cprice[idx]);
                if mc < top[2].0 {
                    top[2] = (mc, idx);
                    let mut j = 2;
                    while j > 0 && top[j].0 < top[j - 1].0 {
                        top.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let mut cands = [usize::MAX; 4];
            let mut ncand = 0usize;
            let mut has0 = false;
            for &(sc, idx) in &top {
                if sc != u64::MAX {
                    cands[ncand] = idx;
                    ncand += 1;
                    if idx == 0 {
                        has0 = true;
                    }
                }
            }
            if !has0 {
                cands[ncand] = 0;
                ncand += 1;
            }
            for &idx in &cands[..ncand] {
                let grp = &g_hists[idx * 256..(idx + 1) * 256];
                let mut m = g_tallies[idx];
                for &(s, c, nl) in &own_nz {
                    m.add_pre(grp[s], c, nl);
                }
                let more = m
                    .price_with_header(split_hdr, 5)
                    .saturating_sub(g_prices[idx]);
                if best.is_none_or(|(b, _)| more < b) {
                    best = Some((more, idx));
                }
            }
        } else {
            for idx in 0..ng {
                let grp = &g_hists[idx * 256..(idx + 1) * 256];
                let mut m = g_tallies[idx];
                for &(s, c, nl) in &own_nz {
                    m.add_pre(grp[s], c, nl);
                }
                let more = m
                    .price_with_header(split_hdr, 5)
                    .saturating_sub(g_prices[idx]);
                if best.is_none_or(|(b, _)| more < b) {
                    best = Some((more, idx));
                }
            }
        }
        let best = best.filter(|&(more, _)| more <= alone || ng == max_types);
        let g = best.map_or(ng, |(_, g)| g);
        if g == ng {
            g_hists.resize((ng + 1) * 256, 0);
            g_tallies.push(Tally::default());
            g_prices.push(0);
            g_coarse.push([0u32; 16]);
            g_ctally.push(Tally::default());
            g_cprice.push(0);
            ng += 1;
        }
        let grp = &mut g_hists[g * 256..(g + 1) * 256];
        for &(s, c, nl) in &own_nz {
            g_tallies[g].add_pre(grp[s], c, nl);
            grp[s] += c;
        }
        g_prices[g] = g_tallies[g].price_with_header(split_hdr, 5);
        let cgrp = &mut g_coarse[g];
        for (b, &cnt) in own_c.iter().enumerate() {
            if cnt > 0 {
                g_ctally[g].add(cgrp[b], cnt);
                cgrp[b] += cnt;
            }
        }
        g_cprice[g] = g_ctally[g].price_with_header(split_hdr, 5);
        types[at] = g as u8;
    }
    if ng <= 1 {
        return vec![0u8; symbols.len()];
    }

    let mut costs = vec![0u32; ng * 256];
    for g in 0..ng {
        symbol_costs_into(
            &g_hists[g * 256..(g + 1) * 256],
            &mut costs[g * 256..(g + 1) * 256],
        );
    }
    let mut kinds: Vec<u8> = Vec::with_capacity(symbols.len());
    let mut start = 0usize;
    for (&right, &slen) in types.iter().zip(&stretch_lens) {
        let middle = kinds.len();
        let end = middle + slen;
        let left = *kinds.last().unwrap_or(&right);
        if left == right {
            kinds.resize(end, right);
            start = middle;
            continue;
        }
        let by_left = &costs[usize::from(left) * 256..(usize::from(left) + 1) * 256];
        let by_right = &costs[usize::from(right) * 256..(usize::from(right) + 1) * 256];
        let (mut more, mut least, mut border) = (0i64, -BLOCK, start);
        for (&symbol, at) in symbols[start..end].iter().zip(start + 1..) {
            let s = usize::from(symbol);
            more += i64::from(by_left[s]) - i64::from(by_right[s]);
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

/// Zero-loss fast literal context clustering: accumulates per-type into a
/// reusable 64 KiB histogram, clusters major contexts (`tot >= 24`) in exact
/// descending-total order with a 16-bin coarse pre-filter, and assigns minor
/// contexts (`tot < 24`) by integer cross-entropy. O(n + c × u × g) for n
/// literals, c contexts, u non-zero symbols per context, and g ≤ `max_trees`.
fn cluster_literals_fast_exact(
    data: &[u8],
    lit_positions: &[u32],
    lit_kinds: Vec<u8>,
    lit_modes: &[u8],
    max_trees: usize,
    hdr_base: u32,
    hdr_per_half: u32,
) -> Coded {
    let types = lit_modes.len();
    let n = lit_positions.len();
    if types == 1 && n < 768 {
        let mut counts = vec![0u32; 256];
        for &p in lit_positions {
            counts[usize::from(data[p as usize])] += 1;
        }
        return Coded {
            symbols: Vec::new(),
            kinds: lit_kinds,
            types,
            map: vec![0u8; 64],
            counts: vec![counts],
        };
    }
    let mut runs_by_type: Vec<Vec<(usize, usize)>> = vec![Vec::new(); types];
    {
        let mut i = 0;
        while i < n {
            let k = lit_kinds[i];
            let start = i;
            i += 1;
            while i < n && lit_kinds[i] == k {
                i += 1;
            }
            runs_by_type[usize::from(k)].push((start, i));
        }
    }
    let num_ctx = types * 64;
    let mut local_hist = vec![0u32; 64 * 256];
    let mut ctx_tot = [0u32; 64];
    let mut totals = vec![0u32; num_ctx];
    let mut pool_sym: Vec<u8> = Vec::with_capacity(num_ctx * 16);
    let mut pool_cnt: Vec<u32> = Vec::with_capacity(num_ctx * 16);
    let mut ctx_span: Vec<(u32, u32)> = vec![(0, 0); num_ctx];

    for t in 0..types {
        ctx_tot.fill(0);
        let lut = &CONTEXTS[usize::from(lit_modes[t])];
        for &(r_start, r_end) in &runs_by_type[t] {
            for &p32 in &lit_positions[r_start..r_end] {
                let p = p32 as usize;
                let p1 = if p >= 1 { data[p - 1] } else { 0 };
                let p2 = if p >= 2 { data[p - 2] } else { 0 };
                let c = literal_context(lut, p1, p2);
                let b = usize::from(data[p]);
                local_hist[c * 256 + b] += 1;
                ctx_tot[c] += 1;
            }
        }
        for c in 0..64 {
            if ctx_tot[c] == 0 {
                continue;
            }
            let gid = t * 64 + c;
            totals[gid] = ctx_tot[c];
            let s0 = pool_sym.len() as u32;
            let h = &mut local_hist[c * 256..(c + 1) * 256];
            for (s, v) in h.iter_mut().enumerate() {
                if *v > 0 {
                    pool_sym.push(s as u8);
                    pool_cnt.push(*v);
                    *v = 0;
                }
            }
            ctx_span[gid] = (s0, pool_sym.len() as u32);
        }
    }

    let mut order: Vec<usize> = Vec::with_capacity(num_ctx);
    for (c, &tot) in totals.iter().enumerate() {
        if tot > 0 {
            order.push(c);
        }
    }
    order.sort_unstable_by_key(|&c| std::cmp::Reverse(totals[c]));

    let mut map = vec![0u8; num_ctx];
    let cap = max_trees.min(order.len()).max(1);
    let mut flat_groups: Vec<u32> = Vec::with_capacity(cap * 256);
    let mut tallies: Vec<Tally> = Vec::with_capacity(cap);
    let mut group_prices: Vec<u64> = Vec::with_capacity(cap);
    let mut coarse: Vec<[u32; 16]> = Vec::new();
    let mut c_tallies: Vec<Tally> = Vec::new();
    let mut c_prices: Vec<u64> = Vec::new();
    let mut num_groups = 0usize;

    let mut g_costs: Vec<[u16; 256]> = Vec::new();
    let mut costs_built = false;
    let mut own_nl: Vec<u64> = Vec::with_capacity(256);

    for at in order {
        let (s0, s1) = ctx_span[at];
        let syms = &pool_sym[s0 as usize..s1 as usize];
        let cnts = &pool_cnt[s0 as usize..s1 as usize];
        let tot = totals[at];

        if tot < 24 && num_groups > 0 {
            if !costs_built {
                g_costs.resize(num_groups, [0u16; 256]);
                let mut tmp = [0u32; 256];
                for (gi, dst) in g_costs.iter_mut().enumerate() {
                    symbol_costs_into(&flat_groups[gi * 256..(gi + 1) * 256], &mut tmp);
                    for s in 0..256 {
                        dst[s] = tmp[s] as u16;
                    }
                }
                costs_built = true;
            }
            let mut best_g = 0usize;
            let mut best_ce = u64::MAX;
            let scan_g = if tot < 6 {
                num_groups.min(12)
            } else {
                num_groups
            };
            for (gi, ctab) in g_costs.iter().enumerate().take(scan_g) {
                let mut ce = 0u64;
                for (&s, &c) in syms.iter().zip(cnts) {
                    ce += u64::from(c) * u64::from(ctab[usize::from(s)]);
                }
                if ce < best_ce {
                    best_ce = ce;
                    best_g = gi;
                }
            }
            let grp = &mut flat_groups[best_g * 256..(best_g + 1) * 256];
            for (&s, &c) in syms.iter().zip(cnts) {
                grp[usize::from(s)] += c;
            }
            map[at] = best_g as u8;
            continue;
        }

        own_nl.clear();
        let mut alone_tally = Tally::default();
        let mut own_coarse = [0u32; 16];
        for (&s, &c) in syms.iter().zip(cnts) {
            let nl = nlog2n(c);
            own_nl.push(nl);
            alone_tally.add_pre(0, c, nl);
            own_coarse[usize::from(s) >> 4] += c;
        }
        let alone = alone_tally.price_with_header(hdr_base, hdr_per_half);
        let allow_new = num_groups < max_trees;
        let mut best: Option<(u64, usize)> = None;

        if num_groups > 6 {
            let mut top = [(u64::MAX, 0usize); 3];
            let mut own_c_nz = [(0usize, 0u32, 0u64); 16];
            let mut nc = 0usize;
            for (b, &cnt) in own_coarse.iter().enumerate() {
                if cnt > 0 {
                    own_c_nz[nc] = (b, cnt, nlog2n(cnt));
                    nc += 1;
                }
            }
            for idx in 0..num_groups {
                let cgrp = &coarse[idx];
                let mut m = c_tallies[idx];
                for &(b, cnt, nl) in &own_c_nz[..nc] {
                    m.add_pre(cgrp[b], cnt, nl);
                }
                let mc = m
                    .price_with_header(hdr_base, hdr_per_half)
                    .saturating_sub(c_prices[idx]);
                if mc < top[2].0 {
                    top[2] = (mc, idx);
                    let mut j = 2;
                    while j > 0 && top[j].0 < top[j - 1].0 {
                        top.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let mut cands = [usize::MAX; 4];
            let mut ncand = 0usize;
            let mut has0 = false;
            for &(sc, idx) in &top {
                if sc != u64::MAX {
                    cands[ncand] = idx;
                    ncand += 1;
                    if idx == 0 {
                        has0 = true;
                    }
                }
            }
            if !has0 {
                cands[ncand] = 0;
                ncand += 1;
            }
            for &idx in &cands[..ncand] {
                let grp = &flat_groups[idx * 256..(idx + 1) * 256];
                let mut m = tallies[idx];
                for ((&s, &c), &nl) in syms.iter().zip(cnts).zip(&own_nl) {
                    m.add_pre(grp[usize::from(s)], c, nl);
                }
                let more = m
                    .price_with_header(hdr_base, hdr_per_half)
                    .saturating_sub(group_prices[idx]);
                if best.is_none_or(|(b, _)| more < b) {
                    best = Some((more, idx));
                }
            }
        } else {
            for idx in 0..num_groups {
                let grp = &flat_groups[idx * 256..(idx + 1) * 256];
                let mut m = tallies[idx];
                for ((&s, &c), &nl) in syms.iter().zip(cnts).zip(&own_nl) {
                    m.add_pre(grp[usize::from(s)], c, nl);
                }
                let more = m
                    .price_with_header(hdr_base, hdr_per_half)
                    .saturating_sub(group_prices[idx]);
                if best.is_none_or(|(b, _)| more < b) {
                    best = Some((more, idx));
                }
            }
        }

        let best = best.filter(|&(more, _)| more <= alone || !allow_new);
        let g = best.map_or(num_groups, |(_, g)| g);
        if g == num_groups {
            flat_groups.resize((num_groups + 1) * 256, 0);
            tallies.push(Tally::default());
            group_prices.push(0);
            coarse.push([0u32; 16]);
            c_tallies.push(Tally::default());
            c_prices.push(0);
            num_groups += 1;
        }
        let grp = &mut flat_groups[g * 256..(g + 1) * 256];
        for ((&s, &c), &nl) in syms.iter().zip(cnts).zip(&own_nl) {
            let slot = &mut grp[usize::from(s)];
            tallies[g].add_pre(*slot, c, nl);
            *slot += c;
        }
        group_prices[g] = tallies[g].price_with_header(hdr_base, hdr_per_half);
        let cgrp = &mut coarse[g];
        for (b, &cnt) in own_coarse.iter().enumerate() {
            if cnt > 0 {
                c_tallies[g].add(cgrp[b], cnt);
                cgrp[b] += cnt;
            }
        }
        c_prices[g] = c_tallies[g].price_with_header(hdr_base, hdr_per_half);
        map[at] = g as u8;
    }

    for at in 1..map.len() {
        if totals[at] == 0 {
            map[at] = map[at - 1];
        }
    }
    let counts = if num_groups == 0 {
        vec![vec![0u32; 256]]
    } else {
        (0..num_groups)
            .map(|g| flat_groups[g * 256..(g + 1) * 256].to_vec())
            .collect()
    };
    Coded {
        symbols: Vec::new(),
        kinds: lit_kinds,
        types,
        map,
        counts,
    }
}

/// Gives each of `symbols` a block type so that those of one type are alike,
/// numbered as they come, using `split_hdr` as the complex-tree header cost
/// estimate. O(n × (1 + s / p)) for n symbols of `alphabet` size s in pieces
/// of 512.
fn split_symbols(symbols: &[u16], alphabet: usize, split_hdr: u32) -> Vec<u8> {
    const PIECE: usize = 512;
    if symbols.len() <= 2 * PIECE {
        return vec![0u8; symbols.len()];
    }
    let mut stretches: Vec<Vec<u32>> = Vec::new();
    let mut stretch_tallies: Vec<Tally> = Vec::new();
    let mut stretch_prices: Vec<u64> = Vec::new();
    let mut own = vec![0u32; alphabet];
    let mut used: Vec<u16> = Vec::with_capacity(alphabet);
    for piece in symbols.chunks(PIECE) {
        used.clear();
        for &symbol in piece {
            let idx = usize::from(symbol);
            if own[idx] == 0 {
                used.push(symbol);
            }
            own[idx] += 1;
        }
        let mut own_tally = Tally::default();
        for &sym in &used {
            own_tally.add(0, own[usize::from(sym)]);
        }
        let own_price = own_tally.price();
        let merged = if let (Some(before), Some(&before_tally), Some(&before_price)) = (
            stretches.last_mut(),
            stretch_tallies.last(),
            stretch_prices.last(),
        ) {
            let mut both_tally = before_tally;
            for &sym in &used {
                let idx = usize::from(sym);
                both_tally.add(before[idx], own[idx]);
            }
            let both_price = both_tally.price();
            if both_price <= before_price + own_price {
                for &sym in &used {
                    let idx = usize::from(sym);
                    before[idx] += own[idx];
                }
                *stretch_tallies.last_mut().unwrap() = both_tally;
                *stretch_prices.last_mut().unwrap() = both_price;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !merged {
            let mut v = vec![0u32; alphabet];
            for &sym in &used {
                let idx = usize::from(sym);
                v[idx] = own[idx];
            }
            stretches.push(v);
            stretch_tallies.push(own_tally);
            stretch_prices.push(own_price);
        }
        for &sym in &used {
            own[usize::from(sym)] = 0;
        }
    }
    if stretches.len() == 1 {
        return vec![0u8; symbols.len()];
    }
    let (types, groups) = group_capped(&stretches, 32, split_hdr, 5);
    if groups.len() == 1 {
        return vec![0u8; symbols.len()];
    }
    let mut costs: Vec<Vec<u32>> = vec![vec![0u32; alphabet]; groups.len()];
    for (dst, counts) in costs.iter_mut().zip(&groups) {
        symbol_costs_into(counts, dst);
    }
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
                map,
                counts,
            };
        }
        let num_ctx = types * contexts;
        let mut ctx_of = Vec::with_capacity(symbols.len());
        let mut totals = vec![0u32; num_ctx];
        for (at, &kind) in kinds.iter().enumerate() {
            let c = contexts * usize::from(kind) + context(at);
            ctx_of.push(c as u16);
            totals[c] += 1;
        }
        let mut offsets = vec![0usize; num_ctx + 1];
        for c in 0..num_ctx {
            offsets[c + 1] = offsets[c] + totals[c] as usize;
        }
        let mut entries = vec![0u16; symbols.len()];
        let mut write_at = offsets[..num_ctx].to_vec();
        for (&sym, &c) in symbols.iter().zip(&ctx_of) {
            let slot = &mut write_at[usize::from(c)];
            entries[*slot] = sym;
            *slot += 1;
        }
        let (map, counts) = group_sparse(&entries, &offsets, &totals, alphabet, max_trees, 60, 5);
        Coded {
            symbols,
            kinds,
            types,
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
    /// Per-literal-block-type context mode (`UTF8` = 2 or `Signed` = 3).
    lit_modes: Vec<u8>,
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

        let lit_bytes: Vec<u8> = lit_positions.iter().map(|&p| data[p as usize]).collect();
        let max_lit_types = if range.len() > 262_144 { 64 } else { 32 };
        let lit_kinds = split_literals_fast(&lit_bytes, &[], max_lit_types, 80);
        let lit_types = lit_kinds.iter().max().map_or(1, |&m| usize::from(m) + 1);
        let lit_modes = choose_literal_modes_fast(data, &lit_positions, &lit_kinds, lit_types);
        let max_lit_trees = (lit_positions.len() / 256).clamp(1, MAX_LIT_TREES);
        let lit_coded = cluster_literals_fast_exact(
            data,
            &lit_positions,
            lit_kinds,
            &lit_modes,
            max_lit_trees,
            60,
            5,
        );

        let cmd_kinds = if cmd_symbols.len() <= 1024 {
            vec![0u8; cmd_symbols.len()]
        } else {
            split_symbols(&cmd_symbols, COMMANDS, SPLIT_HDR_CMD)
        };
        let cmd_coded = Coded::new(cmd_symbols, COMMANDS, cmd_kinds, 1, 32, |_| 0);

        let dist_codes: Vec<u16> = explicit
            .iter()
            .map(|&idx| distances[idx].symbol as u16)
            .collect();
        let dist_alpha = Distance::symbols(best_postfix);
        let dist_kinds = if dist_codes.len() <= 1024 {
            vec![0u8; dist_codes.len()]
        } else {
            split_symbols(&dist_codes, dist_alpha, 90)
        };
        let max_dist_trees = (dist_codes.len() / 256).clamp(1, 32);
        let dist_coded = Coded::new(dist_codes, dist_alpha, dist_kinds, 4, max_dist_trees, |i| {
            distance_context(commands[explicit[i]].copy)
        });

        Plan {
            data,
            range,
            commands,
            distances,
            postfix: best_postfix,
            lit_modes,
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
        for &mode in &self.lit_modes {
            bw.bits(u32::from(mode), 2);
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

        let lit_coded = &self.coded[LITERAL];
        let cmd_coded = &self.coded[COMMAND];
        let dist_coded = &self.coded[DISTANCE];

        // Flatten literal tables into one contiguous array for single-indirection access.
        let n_lit_trees = codes[LITERAL].len();
        let mut flat_lit = vec![0u32; n_lit_trees * 256];
        for (i, pc) in codes[LITERAL].iter().enumerate() {
            flat_lit[i * 256..(i + 1) * 256].copy_from_slice(&pc.packed);
        }
        let mut single_tree: Vec<i16> = vec![-1; lit_coded.types];
        for (k, slot) in single_tree.iter_mut().enumerate() {
            let first = lit_coded.map[64 * k];
            if lit_coded.map[64 * k..64 * (k + 1)]
                .iter()
                .all(|&x| x == first)
            {
                *slot = i16::from(first);
            }
        }

        let payload_start_bits = bw.bytes.len() * 8 + bw.count as usize;
        let est_bytes = self.range.len() * 2 + self.commands.len() * 8 + 256;
        let mut fw = bw.fast(est_bytes);

        let mut cmds_done = 0usize;
        let mut lits_done = 0usize;
        let mut peak_free_work = 0u64;
        let mut check_peak = |fw: &FastBitWriter<'_>, cmds: usize, lits: usize| {
            let bits = fw.bit_len() - payload_start_bits;
            let free = (cmds + lits).saturating_sub(bits);
            let free_cmds = free.min(cmds);
            let fwork = (FREE_COMMAND_WORK * free_cmds + (free - free_cmds) / FREE_LITERALS) as u64;
            if fwork > peak_free_work {
                peak_free_work = fwork;
            }
        };

        let mut at = self.range.start;
        let mut lit_at = 0usize;
        let mut lit_rem = switches[LITERAL].first_run();
        let mut lit_kind = usize::from(*lit_coded.kinds.first().unwrap_or(&0));
        let mut lit_mode_lut = &CONTEXTS[usize::from(self.lit_modes[lit_kind])];
        let mut lit_map_base = 64 * lit_kind;
        let mut lit_single = single_tree[lit_kind];
        let flat_ptr = flat_lit.as_ptr();
        let map_ptr = lit_coded.map.as_ptr();
        let data_ptr = self.data.as_ptr();

        fw.ensure();
        fw.flush();
        for (command, distance) in self.commands.iter().zip(&self.distances) {
            let c_at = switches[COMMAND].next_fast(&mut fw);
            if fw.bits > 7 {
                fw.ensure();
                fw.flush();
            }
            fw.ensure();
            let c_kind = usize::from(cmd_coded.kinds[c_at]);
            let sym = cmd_coded.symbols[c_at];
            let cp = codes[COMMAND][usize::from(cmd_coded.map[c_kind])].packed[usize::from(sym)];
            let (insert_c, copy_c) = CMD_DECODE[usize::from(sym)];
            let ic = usize::from(insert_c);
            let cc = usize::from(copy_c);
            // `bits <= 7`, `cp <= 15`, `insert_extra <= 24` => at most 46 < 64 bits.
            fw.buf |= u64::from(cp & 0xffff) << fw.bits;
            fw.bits += cp >> 16;
            fw.buf |= u64::from(command.insert - INSERT_BASE[ic]) << fw.bits;
            fw.bits += INSERT_EXTRA[ic];
            fw.flush();
            fw.buf |= u64::from(command.copy.max(2) - COPY_BASE[cc]) << fw.bits;
            fw.bits += COPY_EXTRA[cc];
            fw.flush();
            cmds_done += 1;

            let ins = command.insert as usize;
            let mut p = at;
            let p_end = at + ins;
            while p < p_end {
                if lit_rem == 0 {
                    lit_rem = switches[LITERAL].emit_switch_fast(lit_at, &mut fw);
                    lit_kind = usize::from(lit_coded.kinds[lit_at]);
                    lit_mode_lut = &CONTEXTS[usize::from(self.lit_modes[lit_kind])];
                    lit_map_base = 64 * lit_kind;
                    lit_single = single_tree[lit_kind];
                    fw.ensure();
                    fw.flush();
                }
                let step = lit_rem.min(p_end - p);
                // SAFETY: `p + rem_s <= p_end <= self.data.len()`, `flat_ptr` has
                // `n_lit_trees * 256` entries, and every context maps to a valid tree.
                unsafe {
                    if lit_single >= 0 {
                        let tbase = flat_ptr.add((lit_single as usize) << 8);
                        let mut rem_s = step;
                        while rem_s >= 3 {
                            fw.ensure();
                            let lp0 = *tbase.add(usize::from(*data_ptr.add(p)));
                            let lp1 = *tbase.add(usize::from(*data_ptr.add(p + 1)));
                            let lp2 = *tbase.add(usize::from(*data_ptr.add(p + 2)));
                            fw.buf |= u64::from(lp0 & 0xffff) << fw.bits;
                            fw.bits += lp0 >> 16;
                            fw.buf |= u64::from(lp1 & 0xffff) << fw.bits;
                            fw.bits += lp1 >> 16;
                            fw.buf |= u64::from(lp2 & 0xffff) << fw.bits;
                            fw.bits += lp2 >> 16;
                            fw.flush();
                            p += 3;
                            rem_s -= 3;
                        }
                        while rem_s > 0 {
                            let lp = *tbase.add(usize::from(*data_ptr.add(p)));
                            fw.buf |= u64::from(lp & 0xffff) << fw.bits;
                            fw.bits += lp >> 16;
                            p += 1;
                            rem_s -= 1;
                        }
                        fw.ensure();
                        fw.flush();
                    } else {
                        let l0 = lit_mode_lut[0].as_ptr();
                        let l1 = lit_mode_lut[1].as_ptr();
                        let mp = map_ptr.add(lit_map_base);
                        let mut p1 = if p >= 1 { *data_ptr.add(p - 1) } else { 0 };
                        let mut p2 = if p >= 2 { *data_ptr.add(p - 2) } else { 0 };
                        let mut rem_s = step;
                        while rem_s >= 3 {
                            fw.ensure();
                            let b0 = *data_ptr.add(p);
                            let c0 =
                                usize::from(*l0.add(usize::from(p1)) | *l1.add(usize::from(p2)));
                            let lp0 =
                                *flat_ptr.add((usize::from(*mp.add(c0)) << 8) | usize::from(b0));
                            fw.buf |= u64::from(lp0 & 0xffff) << fw.bits;
                            fw.bits += lp0 >> 16;
                            let b1 = *data_ptr.add(p + 1);
                            let c1 =
                                usize::from(*l0.add(usize::from(b0)) | *l1.add(usize::from(p1)));
                            let lp1 =
                                *flat_ptr.add((usize::from(*mp.add(c1)) << 8) | usize::from(b1));
                            fw.buf |= u64::from(lp1 & 0xffff) << fw.bits;
                            fw.bits += lp1 >> 16;
                            let b2 = *data_ptr.add(p + 2);
                            let c2 =
                                usize::from(*l0.add(usize::from(b1)) | *l1.add(usize::from(b0)));
                            let lp2 =
                                *flat_ptr.add((usize::from(*mp.add(c2)) << 8) | usize::from(b2));
                            fw.buf |= u64::from(lp2 & 0xffff) << fw.bits;
                            fw.bits += lp2 >> 16;
                            fw.flush();
                            p2 = b1;
                            p1 = b2;
                            p += 3;
                            rem_s -= 3;
                        }
                        while rem_s > 0 {
                            let b = *data_ptr.add(p);
                            let c =
                                usize::from(*l0.add(usize::from(p1)) | *l1.add(usize::from(p2)));
                            let lp = *flat_ptr.add((usize::from(*mp.add(c)) << 8) | usize::from(b));
                            fw.buf |= u64::from(lp & 0xffff) << fw.bits;
                            fw.bits += lp >> 16;
                            p2 = p1;
                            p1 = b;
                            p += 1;
                            rem_s -= 1;
                        }
                        fw.ensure();
                        fw.flush();
                    }
                }
                lit_at += step;
                lit_rem -= step;
                lits_done += step;
                if lits_done & 4095 == 0 {
                    check_peak(&fw, cmds_done, lits_done);
                }
            }
            at = p_end + command.copy as usize;
            if sym >= EXPLICIT && command.copy > 0 {
                let d_at = switches[DISTANCE].next_fast(&mut fw);
                if fw.bits > 7 {
                    fw.ensure();
                    fw.flush();
                }
                fw.ensure();
                let d_kind = usize::from(dist_coded.kinds[d_at]);
                let d_ctx = distance_context(command.copy);
                let d_code = usize::from(dist_coded.map[4 * d_kind + d_ctx]);
                let d_sym = usize::from(dist_coded.symbols[d_at]);
                let dp = codes[DISTANCE][d_code].packed[d_sym];
                fw.buf |= u64::from(dp & 0xffff) << fw.bits;
                fw.bits += dp >> 16;
                fw.buf |= u64::from(distance.extra) << fw.bits;
                fw.bits += distance.bits;
                fw.flush();
            }
            if cmds_done & 4095 == 0 {
                check_peak(&fw, cmds_done, lits_done);
            }
        }

        check_peak(&fw, cmds_done, lits_done);
        fw.finish();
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
    rem: usize,
    last: [usize; 2],
}

impl<'a> Switches<'a> {
    const FIRST: [usize; 2] = [0, 1];

    /// Writes a category's number of block types, switch codes, and first
    /// block's count. O(n) for n symbols.
    fn write(bw: &mut BitWriter<'_>, coded: &'a Coded, work: &mut u64) -> Self {
        write_number(bw, coded.types);
        let mut first_run = coded.kinds.len().max(1);
        let codes = (coded.types > 1).then(|| {
            let mut types = vec![0u32; coded.types + 2];
            let mut counts = [0u32; BLOCK_COUNT_BASE.len()];
            let mut last = Self::FIRST;
            for (index, run) in coded.kinds.chunk_by(|a, b| a == b).enumerate() {
                counts[length_code(&BLOCK_COUNT_BASE, run.len() as u32)] += 1;
                if index == 0 {
                    first_run = run.len();
                } else {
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
            rem: first_run,
            last: Self::FIRST,
        }
    }

    /// Length of the initial block run. O(1).
    #[inline(always)]
    fn first_run(&self) -> usize {
        self.rem
    }

    /// Emits a block switch starting at `at` through `fw`, returning the new
    /// run length. O(run).
    #[inline]
    fn emit_switch_fast(&mut self, at: usize, fw: &mut FastBitWriter<'_>) -> usize {
        let rest = &self.coded.kinds[at..];
        let run = rest.iter().take_while(|&&k| k == rest[0]).count();
        if let Some([types, counts]) = &self.codes {
            let ts = type_symbol(&mut self.last, rest[0], self.coded.types);
            let tp = types.packed[ts];
            fw.put(tp & 0xffff, tp >> 16);
            let csym = length_code(&BLOCK_COUNT_BASE, run as u32);
            let cp = counts.packed[csym];
            fw.put(cp & 0xffff, cp >> 16);
            let extra = run as u32 - BLOCK_COUNT_BASE[csym];
            fw.put(extra, BLOCK_COUNT_EXTRA[csym]);
        }
        run
    }

    /// Returns the next symbol index, emitting a block switch through `fw` when
    /// the current run expires. O(1) amortized.
    #[inline(always)]
    fn next_fast(&mut self, fw: &mut FastBitWriter<'_>) -> usize {
        let at = self.passed;
        self.passed += 1;
        if self.rem == 0 {
            self.rem = self.emit_switch_fast(at, fw);
        }
        self.rem -= 1;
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
        let symbols: Vec<u8> = stretches
            .into_iter()
            .flat_map(|(first, length)| stretch(first, length))
            .map(|s| s as u8)
            .collect();
        let kinds = split_literals_fast(&symbols, &[], 32, 80);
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
