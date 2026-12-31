//! The Brotli encoder.
//!
//! Splits input into meta-blocks of 1 MiB. Each meta-block is parsed with
//! `SingleDpBigFast`: a cache-line-aligned `BigPacked` SIMD matcher
//! (`32k × 16-way` 4-byte + `64k × 8-way` 6-byte packed buckets, with scalar
//! fallback) populates a 2-match cache and an O(1) prefix-scored greedy pass
//! whose actual unmatched literals, exact `Distance::new(d, postfix, direct)`
//! symbols, and factored+empirical commands calibrate one L1d-resident forward
//! DP pass over `recent[0..4]`. Literals, commands, and distances are split
//! into blocks, contexts are clustered into shared prefix codes, and trees use
//! exact-MDL Kraft-bridged RLE Huffman coding (`docs/codecs.md`, Compression).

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

/// Stop probing once a match reaches at least this length.
const NICE_LEN: usize = 64;

/// Maximum distance searched in the 3-byte hash table.
const MAX_DIST_3: usize = 4_096;

/// Maximum match span whose interior positions are all inserted.
const INSERT_ALL_MAX: usize = 12;

/// Super-block size for Pass-1 cache + calibration and Pass-2 DP.
const SUPER_BLOCK: usize = 65_536;

/// Chunk size for the L1d-resident `dp_cost` array (4097 × 4 B ≈ 16 KiB).
const DP_CHUNK: usize = 4_096;

/// Sentinel for an empty packed bucket or 3-byte table slot.
const NONE: u32 = u32::MAX;

/// Candidate `(postfix, direct_steps)` distance-coding presets.
const DIST_PARAMS: [(u32, u32); 4] = [(0, 0), (0, 15), (1, 0), (2, 0)];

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
    to_brotli_with_work(data, &[]).0
}

/// Compresses `data` into one Brotli stream with optional segment boundary
/// byte offsets `hints` (sorted ascending) for literal block splitting,
/// returning `(stream, work)` where `work` is the exact
/// [`Limits::work`](super::super::Limits::work) unit count that
/// [`from_brotli`] will charge to decode `stream`. O(n) for n bytes.
pub(crate) fn to_brotli_with_work(data: &[u8], hints: &[usize]) -> (Vec<u8>, u64) {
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
        let plan = Plan::new(data, range, &commands, recent, hints);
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
    /// `distance` as no short code, with `postfix` postfix bits and `direct`
    /// direct distance codes (section 4). O(1).
    #[inline(always)]
    fn new(distance: u32, postfix: u32, direct: u32) -> Distance {
        if distance <= direct {
            return Distance {
                symbol: 15 + distance,
                extra: 0,
                bits: 0,
            };
        }
        let d = distance - direct - 1;
        let low = d & ((1 << postfix) - 1);
        let high = (d >> postfix) + 4;
        // The highest bit follows from the symbol, as does the next one.
        let bits = high.ilog2() - 1;
        let code = (bits - 1) << 1 | (high >> bits & 1);
        Distance {
            symbol: 16 + direct + (code << postfix | low),
            extra: high & ((1 << bits) - 1),
            bits,
        }
    }

    /// The distance symbols with `postfix` postfix bits and `direct` direct
    /// distance codes. O(1).
    #[inline(always)]
    fn symbols(postfix: u32, direct: u32) -> usize {
        16 + direct as usize + (48 << postfix)
    }
}

/// Reads a little-endian `u64` at `ptr.add(at)`.
///
/// # Safety
/// `at + 8` must lie within the backing allocation of `ptr`.
#[inline(always)]
unsafe fn read_u64_unchecked(ptr: *const u8, at: usize) -> u64 {
    // SAFETY: caller guarantees `at + 8` lies within `ptr`'s allocation.
    unsafe { ptr.add(at).cast::<u64>().read_unaligned().to_le() }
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

/// Returns the short distance code `0..16` for `dist` relative to `recent`,
/// or `16` when no short code applies. O(1).
#[inline(always)]
fn find_short_code(recent: &[u32; 4], dist: u32) -> u8 {
    let r0 = recent[0];
    if dist == r0 {
        return 0;
    }
    let r1 = recent[1];
    if dist == r1 {
        return 1;
    }
    if dist == recent[2] {
        return 2;
    }
    if dist == recent[3] {
        return 3;
    }
    let d0 = i64::from(dist) - i64::from(r0);
    if (-3..=3).contains(&d0) {
        return match d0 {
            -1 => 4,
            1 => 5,
            -2 => 6,
            2 => 7,
            -3 => 8,
            _ => 9,
        };
    }
    let d1 = i64::from(dist) - i64::from(r1);
    if (-3..=3).contains(&d1) {
        return match d1 {
            -1 => 10,
            1 => 11,
            -2 => 12,
            2 => 13,
            -3 => 14,
            _ => 15,
        };
    }
    16
}

/// Pushes `dist` into `recent` when it is an explicit valid window distance.
/// O(1).
#[inline(always)]
fn push_recent_if_needed(mut recent: [u32; 4], dist: u32, sc: u8, reach: usize) -> [u32; 4] {
    if sc != 0 && (dist as usize) <= reach {
        recent.rotate_right(1);
        recent[0] = dist;
    }
    recent
}

/// Returns `(symbol, extra_bits)` for an explicit Brotli distance under
/// `(postfix, direct)`. O(1).
#[inline(always)]
fn brotli_dist_sym(distance: u32, postfix: u32, direct: u32) -> (usize, u32) {
    let d = Distance::new(distance, postfix, direct);
    (d.symbol as usize, d.bits)
}

/// Multiplicative hash and tag bits for a 4-byte key. O(1).
#[inline(always)]
fn hash4_and_tag(v: u32, h_shift: u32, pos_bits: u32) -> (usize, u32) {
    let prod = v.wrapping_mul(0x1e35_a7bd);
    let idx = (prod >> h_shift) as usize;
    let tag_mask = !((1u32 << pos_bits) - 1);
    let tag = prod.rotate_left(13) & tag_mask;
    (idx, tag)
}

/// Multiplicative hash and tag bits for a 6-byte key (low 48 bits of `v`). O(1).
#[inline(always)]
fn hash6_and_tag(v: u64, h_shift: u32, pos_bits: u32) -> (usize, u32) {
    let prod = (v & 0x0000_ffff_ffff_ffff).wrapping_mul(0xcf1b_bcdc_b7a5_6463);
    let idx = (prod >> h_shift) as usize;
    let tag_mask = !((1u32 << pos_bits) - 1);
    let tag = ((prod >> 20) as u32) & tag_mask;
    (idx, tag)
}

/// Resolves a packed bucket slot's distance from `at`, returning `None`
/// when stale or out of reach. O(1).
#[inline(always)]
fn resolve_dist(at: usize, entry: u32, pos_mask: u32, reach: usize) -> Option<usize> {
    let delta = (at as u32).wrapping_sub(entry & pos_mask) & pos_mask;
    if delta == 0 || delta as usize > reach {
        None
    } else {
        Some(delta as usize)
    }
}

/// Multiplicative hash for a 3-byte key (low 24 bits of `v`). O(1).
#[inline(always)]
fn hash3(v: u32, shift: u32) -> usize {
    ((v & 0x00ff_ffff).wrapping_mul(0x1e35_a7bd) >> shift) as usize
}

/// 32-byte-aligned 8-way packed `(tag | pos)` bucket.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct PackedBucket8 {
    entries: [u32; 8],
}

impl PackedBucket8 {
    const EMPTY: Self = PackedBucket8 { entries: [NONE; 8] };

    #[inline(always)]
    fn insert(&mut self, entry: u32) {
        self.entries.copy_within(0..7, 1);
        self.entries[0] = entry;
    }
}

/// 64-byte-aligned 16-way packed `(tag | pos)` bucket (one Zen/x86 cache line).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PackedBucket16 {
    entries: [u32; 16],
}

impl PackedBucket16 {
    const EMPTY: Self = PackedBucket16 {
        entries: [NONE; 16],
    };

    #[inline(always)]
    fn insert(&mut self, entry: u32) {
        self.entries.copy_within(0..15, 1);
        self.entries[0] = entry;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_packed8_avx2(entries: &[u32; 8], tag: u32, tag_mask: u32) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: `entries` is 32-byte aligned and holds 8 `u32` values.
    let v = unsafe { _mm256_load_si256(entries.as_ptr().cast::<__m256i>()) };
    let eq = _mm256_cmpeq_epi32(
        _mm256_and_si256(v, _mm256_set1_epi32(tag_mask as i32)),
        _mm256_set1_epi32(tag as i32),
    );
    let not_none = _mm256_cmpeq_epi32(v, _mm256_set1_epi32(-1));
    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_andnot_si256(not_none, eq))) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_packed16_avx2(entries: &[u32; 16], tag: u32, tag_mask: u32) -> u32 {
    use std::arch::x86_64::*;
    let tmask = _mm256_set1_epi32(tag_mask as i32);
    let tval = _mm256_set1_epi32(tag as i32);
    let ones = _mm256_set1_epi32(-1);
    // SAFETY: `entries` is 64-byte aligned and holds 16 `u32` values.
    let v0 = unsafe { _mm256_load_si256(entries.as_ptr().cast::<__m256i>()) };
    // SAFETY: `entries.as_ptr().add(8)` is 32-byte aligned and holds 8 `u32` values.
    let v1 = unsafe { _mm256_load_si256(entries.as_ptr().add(8).cast::<__m256i>()) };
    let eq0 = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(v0, ones),
        _mm256_cmpeq_epi32(_mm256_and_si256(v0, tmask), tval),
    );
    let eq1 = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(v1, ones),
        _mm256_cmpeq_epi32(_mm256_and_si256(v1, tmask), tval),
    );
    (_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u32)
        | ((_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u32) << 8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_packed4_sse(entries: &[u32; 4], tag: u32, tag_mask: u32) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: `entries` holds 4 `u32` values (16 bytes).
    let v = unsafe { _mm_loadu_si128(entries.as_ptr().cast::<__m128i>()) };
    let eq = _mm_cmpeq_epi32(
        _mm_and_si128(v, _mm_set1_epi32(tag_mask as i32)),
        _mm_set1_epi32(tag as i32),
    );
    let not_none = _mm_cmpeq_epi32(v, _mm_set1_epi32(-1));
    _mm_movemask_ps(_mm_castsi128_ps(_mm_andnot_si128(not_none, eq))) as u32
}

/// Scalar lane match over a packed bucket of `N` entries. O(N).
#[inline(always)]
fn match_packed_scalar<const N: usize>(entries: &[u32; N], tag: u32, tag_mask: u32) -> u32 {
    let mut mask = 0u32;
    for (i, &e) in entries.iter().enumerate() {
        if e != NONE && (e & tag_mask) == tag {
            mask |= 1u32 << i;
        }
    }
    mask
}

/// Brotli cost model calibrated from Pass-1's actual unmatched literals,
/// exact `Distance::new(d, postfix, direct)` symbols across [`DIST_PARAMS`],
/// and factored+empirical command costs.
struct TrueCostModel {
    lit_ctx: [[u16; 256]; 8],
    cmd_net: [[[u32; 24]; 24]; 2],
    ins_ov: [u32; 24],
    dist_sym_cost: [u16; 520],
    postfix: u32,
    direct: u32,
}

impl TrueCostModel {
    /// Returns initial conservative bit-cost estimates before Pass-1 calibration.
    fn initial() -> Self {
        let mut ins_ov = [0u32; 24];
        for (ic, slot) in ins_ov.iter_mut().enumerate() {
            *slot = INSERT_EXTRA[ic] * FINE;
        }
        let mut cmd_net = [[[0u32; 24]; 24]; 2];
        for ic in 0..24 {
            for cc in 0..24 {
                let cext = COPY_EXTRA[cc] * FINE;
                cmd_net[0][ic][cc] = 6 * FINE + cext;
                cmd_net[1][ic][cc] = if ic < 8 && cc < 16 {
                    5 * FINE + cext
                } else {
                    8 * FINE + cext
                };
            }
        }
        let mut dist_sym_cost = [(6 * FINE) as u16; 520];
        dist_sym_cost[0] = (2 * FINE) as u16;
        for slot in &mut dist_sym_cost[1..4] {
            *slot = (4 * FINE) as u16;
        }
        for slot in &mut dist_sym_cost[4..16] {
            *slot = (6 * FINE) as u16;
        }
        for slot in &mut dist_sym_cost[16..31] {
            *slot = (5 * FINE) as u16;
        }
        TrueCostModel {
            lit_ctx: [[(6 * FINE) as u16; 256]; 8],
            cmd_net,
            ins_ov,
            dist_sym_cost,
            postfix: 0,
            direct: 15,
        }
    }

    /// Fits literal, distance, and command costs from Pass-1 commands over
    /// `range` of `data`. O(n + c) for n bytes in `range` and c commands.
    fn fit_from_unmatched(
        &mut self,
        data: &[u8],
        range: Range<usize>,
        cmds: &[Command],
        mut recent: [u32; 4],
    ) {
        let mut lit_freq = [[0u32; 256]; 8];
        let mut lit_global = [0u32; 256];
        let mut cmd_freq = [0u32; 704];
        let mut ic_freq = [0u32; 24];
        let mut cc_freq = [0u32; 24];
        let mut imp_cnt = 0u32;
        let mut exp_cnt = 0u32;
        let mut exp_dists: Vec<(u8, u32)> = Vec::with_capacity(cmds.len());

        let mut at = range.start;
        for c in cmds {
            let ins = c.insert as usize;
            for p in at..at + ins {
                let b = usize::from(data[p]);
                let p1 = if p >= 1 {
                    usize::from(LUT2[usize::from(data[p - 1])])
                } else {
                    0
                };
                lit_freq[p1][b] += 1;
                lit_global[b] += 1;
            }
            at += ins + c.copy as usize;
            let sc = if c.copy == 0 {
                0u8
            } else {
                let s = find_short_code(&recent, c.distance);
                if s != 0 {
                    push(&mut recent, c.distance);
                }
                s
            };
            let ic = insert_code(c.insert);
            let cc = copy_code(c.copy.max(2));
            ic_freq[ic] += 1;
            cc_freq[cc] += 1;
            let s1 = CMD_SYM[1][ic][cc];
            let sym = if sc == 0 && c.copy > 0 && s1 != u16::MAX {
                imp_cnt += 1;
                usize::from(s1)
            } else {
                exp_cnt += 1;
                usize::from(CMD_SYM[0][ic][cc])
            };
            cmd_freq[sym] += 1;
            if sym >= usize::from(EXPLICIT) && c.copy > 0 {
                exp_dists.push((sc, c.distance));
            }
        }

        // 1. Unmatched literal costs per `LUT2[p1]` context.
        let mut g_costs = [6 * FINE; 256];
        let g_tot: u32 = lit_global.iter().sum();
        if g_tot >= 64 {
            symbol_costs_into(&lit_global, &mut g_costs);
            for v in &mut g_costs {
                *v = (*v).clamp(FINE, 12 * FINE);
            }
        }
        let mut r_costs = [0u32; 256];
        for r in 0..8 {
            let rtot: u32 = lit_freq[r].iter().sum();
            if rtot >= 256 {
                let distinct = lit_freq[r].iter().filter(|&&c| c > 0).count();
                symbol_costs_into(&lit_freq[r], &mut r_costs);
                for b in 0..256 {
                    let c = if distinct == 1 && lit_freq[r][b] > 0 {
                        0
                    } else if lit_freq[r][b] == 0 {
                        r_costs[b].min(g_costs[b] + 2 * FINE)
                    } else {
                        r_costs[b]
                    };
                    self.lit_ctx[r][b] = c.min(12 * FINE) as u16;
                }
            } else {
                for b in 0..256 {
                    self.lit_ctx[r][b] = g_costs[b] as u16;
                }
            }
        }

        // 2. Exact `Distance::new(d, postfix, direct)` symbol costs across 4 presets.
        if exp_dists.len() >= 32 {
            let mut best_pf = 0u32;
            let mut best_direct = 15u32;
            let mut best_syms = 16 + 15 + 48;
            let mut best_total = u64::MAX;
            let mut best_dcounts = [0u32; 520];
            let mut counts = [0u32; 520];
            for &(pf, dsteps) in &DIST_PARAMS {
                let direct = dsteps << pf;
                let syms = Distance::symbols(pf, direct);
                counts[..syms].fill(0);
                let mut ebits = 0u64;
                for &(sc, dist) in &exp_dists {
                    if sc < 16 {
                        counts[usize::from(sc)] += 1;
                    } else {
                        let (dsym, eb) = brotli_dist_sym(dist, pf, direct);
                        if dsym < syms {
                            counts[dsym] += 1;
                        }
                        ebits += u64::from(eb);
                    }
                }
                let tot = price(&counts[..syms]) + ebits * u64::from(BIT);
                if tot < best_total {
                    best_total = tot;
                    best_pf = pf;
                    best_direct = direct;
                    best_syms = syms;
                    best_dcounts[..syms].copy_from_slice(&counts[..syms]);
                }
            }
            let mut dcosts = [7 * FINE; 520];
            symbol_costs_into(&best_dcounts[..best_syms], &mut dcosts[..best_syms]);
            for s in 0..best_syms {
                let c = if best_dcounts[s] == 0 {
                    dcosts[s].min(10 * FINE)
                } else {
                    dcosts[s]
                };
                self.dist_sym_cost[s] = c.clamp(FINE, 12 * FINE) as u16;
            }
            self.postfix = best_pf;
            self.direct = best_direct;
        }

        // 3. Factored + empirical command costs (avoids 14-bit unseen-symbol cliffs).
        if cmds.len() >= 32 {
            let mut emp_c = [7 * FINE; 704];
            symbol_costs_into(&cmd_freq, &mut emp_c);
            let mut ic_c = [3 * FINE; 24];
            let mut cc_c = [3 * FINE; 24];
            symbol_costs_into(&ic_freq, &mut ic_c);
            symbol_costs_into(&cc_freq, &mut cc_c);
            let f2 = [exp_cnt.max(1), imp_cnt.max(1)];
            let mut c2 = [FINE; 2];
            symbol_costs_into(&f2, &mut c2);
            for ic in 0..24 {
                for cc in 0..24 {
                    let cext = COPY_EXTRA[cc] * FINE;
                    let s0 = usize::from(CMD_SYM[0][ic][cc]);
                    let fact0 = (ic_c[ic] + cc_c[cc] + c2[0]).clamp(2 * FINE, 13 * FINE);
                    let base0 = if cmd_freq[s0] >= 4 {
                        emp_c[s0].clamp(2 * FINE, 13 * FINE)
                    } else if cmd_freq[s0] > 0 {
                        (emp_c[s0] + fact0) / 2
                    } else {
                        fact0.min(emp_c[s0])
                    };
                    self.cmd_net[0][ic][cc] = base0 + cext;

                    let s1 = CMD_SYM[1][ic][cc];
                    self.cmd_net[1][ic][cc] = if s1 != u16::MAX {
                        let s1u = usize::from(s1);
                        let fact1 = (ic_c[ic] + cc_c[cc] + c2[1]).clamp(2 * FINE, 13 * FINE);
                        let base1 = if cmd_freq[s1u] >= 4 {
                            emp_c[s1u].clamp(2 * FINE, 13 * FINE)
                        } else if cmd_freq[s1u] > 0 {
                            (emp_c[s1u] + fact1) / 2
                        } else {
                            fact1.min(emp_c[s1u])
                        };
                        base1 + cext
                    } else {
                        base0 + u32::from(self.dist_sym_cost[0]) + cext
                    };
                }
            }
        }
    }

    /// Cost of distance `dist` coded with short code `sc` (`16` if explicit). O(1).
    #[inline(always)]
    fn dist_cost(&self, dist: u32, sc: u8) -> u32 {
        if sc == 0 {
            0
        } else if sc < 16 {
            u32::from(self.dist_sym_cost[usize::from(sc)])
        } else {
            let (dsym, eb) = brotli_dist_sym(dist, self.postfix, self.direct);
            let scost = if dsym < 520 {
                u32::from(self.dist_sym_cost[dsym])
            } else {
                11 * FINE
            };
            scost + eb * FINE
        }
    }
}

/// Two Pareto match slots packed per position (`len` in top 7 bits, `dist` in
/// low 25 bits).
#[derive(Clone, Copy, Default)]
struct CachedPos {
    m0: u32,
    m1: u32,
}

#[inline(always)]
fn pack_cache(len: usize, dist: u32) -> u32 {
    ((len.min(127) as u32) << 25) | (dist & 0x01ff_ffff)
}

#[inline(always)]
fn unpack_cache(v: u32) -> (usize, u32) {
    ((v >> 25) as usize, v & 0x01ff_ffff)
}

/// Cold SoA DP state paired with the hot 16 KiB `dp_cost` array.
#[derive(Clone, Copy)]
struct DpMeta {
    prev_len: u16,
    insert_run: u16,
    prev_dist: u32,
    recent: [u32; 4],
}

impl DpMeta {
    const INIT: Self = DpMeta {
        prev_len: 0,
        insert_run: 0,
        prev_dist: 0,
        recent: [4, 11, 15, 16],
    };
}

/// Per-position Pass-1 lazy-selector state for `SingleDpBigFast`.
struct Pass1State {
    rec: [u32; 4],
    ins: u32,
    next_emit: usize,
    pend: Option<(usize, usize, u32, i64)>,
}

/// `SingleDpBigFast`: `BigPacked` zero-pointer-chase SIMD matcher +
/// single-DP-pass unmatched-literal calibration over a 16 KiB L1d `dp_cost`
/// array.
struct Matcher {
    buckets16: Vec<PackedBucket16>,
    long6: Vec<[u32; 4]>,
    long6_8: Vec<PackedBucket8>,
    head3: Vec<[u32; 2]>,
    h3_shift: u32,
    h4_shift: u32,
    h6_shift: u32,
    pos_bits: u32,
    pos_mask: u32,
    tag_mask: u32,
    use_long6: bool,
    use_long6_8: bool,
    dp_cost: Vec<u32>,
    dp_meta: Vec<DpMeta>,
    cache_buf: Vec<CachedPos>,
    #[cfg(target_arch = "x86_64")]
    has_avx2: bool,
}

impl Matcher {
    /// Allocates `BigPacked` bucket tables sized for `len` bytes.
    /// O(min(len, 4 MiB)).
    fn new(len: usize) -> Self {
        let use_long6_8 = len > 65_536;
        let pos_bits = if len < (1 << 18) {
            18u32
        } else if len < (1 << 21) {
            21u32
        } else {
            24u32
        };
        let pos_mask = (1u32 << pos_bits) - 1;
        let tag_mask = !pos_mask;
        let (h3_bits, h4_bits, h6_bits, use_long6) = if len <= 8_192 {
            (10u32, 10u32, 0u32, false)
        } else if len <= 65_536 {
            (11u32, 12u32, 12u32, true)
        } else if len <= 524_288 {
            (12u32, 14u32, 14u32, true)
        } else {
            // 32k × 16-way (2 MiB, 1 cache line/probe) + 64k × 8-way 6-byte (2 MiB).
            (12u32, 15u32, 16u32, true)
        };
        Matcher {
            buckets16: vec![PackedBucket16::EMPTY; 1 << h4_bits],
            long6: if use_long6 && !use_long6_8 {
                vec![[NONE; 4]; 1 << h6_bits]
            } else {
                Vec::new()
            },
            long6_8: if use_long6 && use_long6_8 {
                vec![PackedBucket8::EMPTY; 1 << h6_bits]
            } else {
                Vec::new()
            },
            head3: vec![[NONE; 2]; 1 << h3_bits],
            h3_shift: 32 - h3_bits,
            h4_shift: 32 - h4_bits,
            h6_shift: if use_long6 { 64 - h6_bits } else { 0 },
            pos_bits,
            pos_mask,
            tag_mask,
            use_long6,
            use_long6_8,
            dp_cost: Vec::with_capacity(DP_CHUNK + 1),
            dp_meta: Vec::with_capacity(DP_CHUNK + 1),
            cache_buf: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            has_avx2: std::arch::is_x86_feature_detected!("avx2"),
        }
    }

    /// Parses `range` of `data` into Brotli commands appended to `out`.
    /// O(n) for n bytes in `range`.
    fn parse(
        &mut self,
        data: &[u8],
        range: Range<usize>,
        window: usize,
        recent_init: [u32; 4],
        out: &mut Vec<Command>,
    ) {
        if range.is_empty() {
            out.push(Command {
                insert: 0,
                copy: 0,
                distance: 0,
            });
            return;
        }
        // Build O(1) per-region 0-order literal cost prefix sums for Pass-1 calibration.
        const REGION_CHUNK: usize = 8_192;
        let mut lit_prefix: Vec<u32> = Vec::with_capacity(range.len() + 1);
        lit_prefix.push(0);
        let mut acc = 0u32;
        let mut freq = [0u32; 256];
        let mut r_start = range.start;
        while r_start < range.end {
            let r_end = (r_start + REGION_CHUNK).min(range.end);
            let sub = &data[r_start..r_end];
            let mut lits = [6 * FINE; 256];
            if sub.len() >= 64 {
                freq.fill(0);
                for &b in sub {
                    freq[usize::from(b)] += 1;
                }
                symbol_costs_into(&freq, &mut lits);
                for c in &mut lits {
                    *c = (*c).clamp(FINE, 11 * FINE);
                }
            }
            for &b in sub {
                acc = acc.wrapping_add(lits[usize::from(b)]);
                lit_prefix.push(acc);
            }
            r_start = r_end;
        }

        let mut costs = TrueCostModel::initial();
        let mut recent = recent_init;
        let mut meta_carry = 0u32;
        let mut pass1_cmds: Vec<Command> = Vec::with_capacity(SUPER_BLOCK / 4);
        let ptr = data.as_ptr();
        let limit4 = range.end.saturating_sub(3);
        let limit8 = range.end.saturating_sub(7);

        for sb_start in (range.start..range.end).step_by(SUPER_BLOCK) {
            let sb_end = (sb_start + SUPER_BLOCK).min(range.end);
            let sb_len = sb_end - sb_start;
            // On binary (<= 2 distinct byte values) super-blocks, distance-1
            // RLE beats far LZ matching and collapses unmatched literals into
            // single-symbol 0-bit Huffman trees.
            if sb_len >= 64 {
                let first = data[sb_start];
                let mut second: Option<u8> = None;
                let mut is_binary = true;
                for &b in &data[sb_start + 1..sb_end] {
                    if b != first {
                        if let Some(s) = second {
                            if b != s {
                                is_binary = false;
                                break;
                            }
                        } else {
                            second = Some(b);
                        }
                    }
                }
                if is_binary {
                    let mut at = sb_start;
                    let mut ins = meta_carry;
                    while at < sb_end {
                        let reach = at.min(window);
                        let rem = sb_end - at;
                        let min_run = if recent[0] == 1 { 4 } else { 6 };
                        if reach >= 1 && rem >= min_run {
                            // SAFETY: `at >= 1` and `at + rem <= sb_end <= data.len()`.
                            let pb = unsafe { *ptr.add(at - 1) };
                            let pair = u16::from(pb) * 0x0101;
                            // SAFETY: `at + 2 <= sb_end <= data.len()`.
                            if unsafe { read_u16_unchecked(ptr, at) } == pair {
                                // SAFETY: `at + rem <= sb_end <= data.len()`.
                                let rlen = 2 + unsafe {
                                    common_unchecked(ptr.add(at + 1), ptr.add(at + 2), rem - 2)
                                };
                                if rlen >= min_run {
                                    out.push(Command {
                                        insert: ins,
                                        copy: rlen as u32,
                                        distance: 1,
                                    });
                                    if recent[0] != 1 {
                                        push(&mut recent, 1);
                                    }
                                    ins = 0;
                                    // SAFETY: `limit4` and `limit8` bound reads to `data`.
                                    unsafe {
                                        self.insert_skipped(ptr, at, at + rlen, limit4, limit8)
                                    };
                                    at += rlen;
                                    continue;
                                }
                            }
                        }
                        let min_run2 = if recent[0] == 2 { 4 } else { 6 };
                        if reach >= 2 && rem >= min_run2 {
                            // SAFETY: `at >= 2` and `at + rem <= sb_end <= data.len()`.
                            if unsafe {
                                read_u16_unchecked(ptr, at - 2) == read_u16_unchecked(ptr, at)
                            } {
                                // SAFETY: `at >= 2` and `at + rem <= sb_end <= data.len()`.
                                let rlen = 2 + unsafe {
                                    common_unchecked(ptr.add(at), ptr.add(at + 2), rem - 2)
                                };
                                if rlen >= min_run2 {
                                    out.push(Command {
                                        insert: ins,
                                        copy: rlen as u32,
                                        distance: 2,
                                    });
                                    if recent[0] != 2 {
                                        push(&mut recent, 2);
                                    }
                                    ins = 0;
                                    // SAFETY: `limit4` and `limit8` bound reads to `data`.
                                    unsafe {
                                        self.insert_skipped(ptr, at, at + rlen, limit4, limit8)
                                    };
                                    at += rlen;
                                    continue;
                                }
                            }
                        }
                        ins += 1;
                        at += 1;
                    }
                    meta_carry = ins;
                    continue;
                }
            }
            self.cache_buf.clear();
            self.cache_buf.resize(sb_len, CachedPos::default());
            pass1_cmds.clear();

            #[cfg(target_arch = "x86_64")]
            if self.has_avx2 {
                // SAFETY: runtime detection verified AVX2 support above.
                unsafe {
                    self.pass1_avx2(
                        ptr,
                        sb_start,
                        sb_end,
                        limit4,
                        limit8,
                        window,
                        range.start,
                        &lit_prefix,
                        recent,
                        &mut pass1_cmds,
                    );
                }
            } else {
                self.pass1_scalar(
                    ptr,
                    sb_start,
                    sb_end,
                    limit4,
                    limit8,
                    window,
                    range.start,
                    &lit_prefix,
                    recent,
                    &mut pass1_cmds,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.pass1_scalar(
                ptr,
                sb_start,
                sb_end,
                limit4,
                limit8,
                window,
                range.start,
                &lit_prefix,
                recent,
                &mut pass1_cmds,
            );

            // Calibrate exact costs strictly from Pass-1's unmatched literals.
            costs.fit_from_unmatched(data, sb_start..sb_end, &pass1_cmds, recent);

            // Pass 2: single L1d-resident Forward DP pass over cached matches.
            let mut p2_rec = recent;
            let mut p2_carry = meta_carry;
            let mut c_start = sb_start;
            while c_start < sb_end {
                let c_end = (c_start + DP_CHUNK).min(sb_end);
                let (nr, nc) = self.run_fast_dp_chunk(
                    ptr, c_start, c_end, window, sb_start, p2_rec, p2_carry, &costs, out,
                );
                p2_rec = nr;
                p2_carry = nc;
                c_start = c_end;
            }
            recent = p2_rec;
            meta_carry = p2_carry;
        }
        if meta_carry > 0 || out.is_empty() {
            out.push(Command {
                insert: meta_carry,
                copy: 0,
                distance: 0,
            });
        }
    }

    /// Inserts position `pos` into the 4-byte and optional 6-byte packed tables.
    /// O(1).
    ///
    /// # Safety
    /// `pos < limit8` when `use_long6` is true, and `pos + 4 <= data.len()`.
    #[inline(always)]
    unsafe fn insert_one(&mut self, ptr: *const u8, pos: usize, limit8: usize) {
        let pm = self.pos_mask;
        // SAFETY: caller guarantees `pos + 4 <= data.len()`.
        let v = unsafe { read_u32_unchecked(ptr, pos) };
        let (h4, tag4) = hash4_and_tag(v, self.h4_shift, self.pos_bits);
        let entry4 = tag4 | ((pos as u32) & pm);
        // SAFETY: `h4 < self.buckets16.len()`.
        unsafe { self.buckets16.get_unchecked_mut(h4) }.insert(entry4);
        if self.use_long6 && pos < limit8 {
            // SAFETY: `pos < limit8` ensures `pos + 8 <= data.len()`.
            let v8 = unsafe { read_u64_unchecked(ptr, pos) };
            let (h6, tag6) = hash6_and_tag(v8, self.h6_shift, self.pos_bits);
            let entry6 = tag6 | ((pos as u32) & pm);
            if self.use_long6_8 {
                // SAFETY: `h6 < self.long6_8.len()`.
                unsafe { self.long6_8.get_unchecked_mut(h6) }.insert(entry6);
            } else {
                // SAFETY: `h6 < self.long6.len()`.
                let slot = unsafe { self.long6.get_unchecked_mut(h6) };
                *slot = [entry6, slot[0], slot[1], slot[2]];
            }
        }
    }

    /// Inserts boundary positions of a long skipped match into the packed tables.
    /// O(min(end - start, INSERT_ALL_MAX)).
    ///
    /// # Safety
    /// `limit4 <= data.len() - 3` and `limit8 <= data.len() - 7`.
    #[inline]
    unsafe fn insert_skipped(
        &mut self,
        ptr: *const u8,
        start: usize,
        end: usize,
        limit4: usize,
        limit8: usize,
    ) {
        let ins_end = end.min(limit4);
        if start >= ins_end {
            return;
        }
        // SAFETY: `pos < ins_end <= limit4`.
        unsafe {
            if ins_end - start <= INSERT_ALL_MAX {
                for pos in start..ins_end {
                    self.insert_one(ptr, pos, limit8);
                }
            } else {
                for pos in start..(start + 2).min(ins_end) {
                    self.insert_one(ptr, pos, limit8);
                }
                for pos in ins_end.saturating_sub(2).max(start + 2)..ins_end {
                    self.insert_one(ptr, pos, limit8);
                }
            }
        }
    }

    /// Scans the 3-byte hash table when no match of length >= 5 was found. O(1).
    ///
    /// # Safety
    /// `at + 4 <= end <= data.len()` and `reach <= at`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn probe3(
        &mut self,
        ptr: *const u8,
        at: usize,
        cur4: u32,
        max_len: usize,
        reach: usize,
        best_len: &mut usize,
        best_dist: &mut u32,
        alt_len: &mut usize,
        alt_dist: &mut u32,
    ) {
        let h3 = hash3(cur4, self.h3_shift);
        // SAFETY: `h3 < self.head3.len()`.
        let [p3a, p3b] = unsafe {
            let slot = self.head3.get_unchecked_mut(h3);
            let prev = *slot;
            *slot = [at as u32, prev[0]];
            prev
        };
        if *best_len >= 5 {
            return;
        }
        for p3 in [p3a, p3b] {
            if p3 == NONE {
                break;
            }
            let cand = p3 as usize;
            if cand >= at {
                continue;
            }
            let d = at - cand;
            if d <= MAX_DIST_3
                && d <= reach
                // SAFETY: `d <= reach <= at` and `at + 4 <= data.len()`.
                && ((unsafe { read_u32_unchecked(ptr, cand) } ^ cur4) & 0x00ff_ffff) == 0
            {
                // SAFETY: `cand + max_len <= data.len()` and `at + max_len <= data.len()`.
                let len = 3 + unsafe {
                    common_unchecked(ptr.add(cand + 3), ptr.add(at + 3), max_len - 3)
                };
                if len > *best_len {
                    if *best_len > 0 && *best_dist < d as u32 {
                        *alt_len = *best_len;
                        *alt_dist = *best_dist;
                    }
                    *best_len = len;
                    *best_dist = d as u32;
                } else if len >= 3
                    && (*alt_len == 0 || (d as u32) < *alt_dist)
                    && (d as u32) < *best_dist
                {
                    *alt_len = len;
                    *alt_dist = d as u32;
                }
                break;
            }
        }
    }

    /// Pass-1 greedy step shared by AVX2 and scalar probing paths. O(1) amortized.
    ///
    /// # Safety
    /// `ptr` must be valid for `sb_end` bytes, `at < sb_end`, `limit4 <= sb_end - 3`
    /// (relative to meta-block end), and `at >= pref_base`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass1_step(
        &mut self,
        ptr: *const u8,
        at: usize,
        sb_start: usize,
        sb_end: usize,
        limit4: usize,
        limit8: usize,
        reach: usize,
        pref_base: usize,
        lit_prefix: &[u32],
        h_len: usize,
        h_dist: u32,
        a_len: usize,
        a_dist: u32,
        st: &mut Pass1State,
        pass1_cmds: &mut Vec<Command>,
    ) -> usize {
        let ci = at - sb_start;
        // SAFETY: `ci < self.cache_buf.len() == sb_end - sb_start`.
        unsafe {
            *self.cache_buf.get_unchecked_mut(ci) = CachedPos {
                m0: if h_len >= 3 {
                    pack_cache(h_len, h_dist)
                } else {
                    0
                },
                m1: if a_len >= 3 {
                    pack_cache(a_len, a_dist)
                } else {
                    0
                },
            };
        }
        if at >= st.next_emit {
            let rem = sb_end - at;
            // SAFETY: `at - pref_base < lit_prefix.len()`.
            let p_at = unsafe { *lit_prefix.get_unchecked(at - pref_base) };
            let r0 = st.rec[0] as usize;
            let mut best_l = 0usize;
            let mut best_d = 0u32;
            let mut best_g = 0i64;
            if rem >= 2
                && r0 > 0
                && r0 <= reach
                // SAFETY: `at >= r0` and `at + 2 <= sb_end <= data.len()`.
                && unsafe { read_u16_unchecked(ptr, at - r0) == read_u16_unchecked(ptr, at) }
            {
                // SAFETY: `at - r0 + rem <= data.len()` and `at + rem <= data.len()`.
                let rl =
                    2 + unsafe { common_unchecked(ptr.add(at - r0 + 2), ptr.add(at + 2), rem - 2) };
                // SAFETY: `at + rl - pref_base < lit_prefix.len()`.
                let lc =
                    unsafe { *lit_prefix.get_unchecked(at + rl - pref_base) }.wrapping_sub(p_at);
                let mc = 5 * FINE + COPY_EXTRA[copy_code(rl as u32)] * FINE;
                let g = i64::from(lc) - i64::from(mc);
                if g > best_g {
                    best_l = rl;
                    best_d = st.rec[0];
                    best_g = g;
                }
            }
            if h_len >= 3 {
                // SAFETY: `at + h_len - pref_base < lit_prefix.len()`.
                let lc =
                    unsafe { *lit_prefix.get_unchecked(at + h_len - pref_base) }.wrapping_sub(p_at);
                let sc = find_short_code(&st.rec, h_dist);
                let dc = if sc == 0 {
                    0
                } else if sc < 16 {
                    5 * FINE
                } else if h_dist <= 15 {
                    6 * FINE
                } else {
                    (6 + (h_dist - 12).ilog2() - 1) * FINE
                };
                let mc = 6 * FINE + COPY_EXTRA[copy_code(h_len as u32)] * FINE + dc;
                let g = i64::from(lc) - i64::from(mc);
                if g > best_g {
                    best_l = h_len;
                    best_d = h_dist;
                    best_g = g;
                }
            }
            if let Some((pat, pl, pd, pg)) = st.pend.take() {
                if best_l > 0 && best_g > pg + (FINE as i64 / 2) {
                    st.ins += 1;
                    if best_l >= 24 {
                        pass1_cmds.push(Command {
                            insert: st.ins,
                            copy: best_l as u32,
                            distance: best_d,
                        });
                        if best_d != st.rec[0] {
                            push(&mut st.rec, best_d);
                        }
                        st.ins = 0;
                        st.next_emit = at + best_l;
                    } else {
                        st.pend = Some((at, best_l, best_d, best_g));
                        st.next_emit = at + 1;
                    }
                } else {
                    pass1_cmds.push(Command {
                        insert: st.ins,
                        copy: pl as u32,
                        distance: pd,
                    });
                    if pd != st.rec[0] {
                        push(&mut st.rec, pd);
                    }
                    st.ins = 0;
                    st.next_emit = pat + pl;
                }
            } else if best_l >= 24 {
                pass1_cmds.push(Command {
                    insert: st.ins,
                    copy: best_l as u32,
                    distance: best_d,
                });
                if best_d != st.rec[0] {
                    push(&mut st.rec, best_d);
                }
                st.ins = 0;
                st.next_emit = at + best_l;
                if best_l >= NICE_LEN {
                    if best_l > h_len {
                        self.cache_buf[ci].m0 = pack_cache(best_l, best_d);
                    }
                    // SAFETY: `limit4` and `limit8` bound reads to `data`.
                    unsafe { self.insert_skipped(ptr, at + 1, at + best_l, limit4, limit8) };
                    return at + best_l;
                }
            } else if best_l > 0 {
                st.pend = Some((at, best_l, best_d, best_g));
                st.next_emit = at + 1;
            } else {
                st.ins += 1;
                st.next_emit = at + 1;
            }
        }
        at + 1
    }

    /// Finalizes Pass-1 trailing pending match or literal run. O(1).
    #[inline]
    fn finish_pass1(sb_end: usize, st: Pass1State, pass1_cmds: &mut Vec<Command>) {
        if let Some((pat, pl, pd, _)) = st.pend {
            pass1_cmds.push(Command {
                insert: st.ins,
                copy: pl as u32,
                distance: pd,
            });
            let tail = sb_end - (pat + pl);
            if tail > 0 {
                pass1_cmds.push(Command {
                    insert: tail as u32,
                    copy: 0,
                    distance: 0,
                });
            }
        } else if st.ins > 0 {
            pass1_cmds.push(Command {
                insert: st.ins,
                copy: 0,
                distance: 0,
            });
        }
    }

    /// AVX2 Pass-1 full-position `BigPacked` scan populating `cache_buf` and
    /// `pass1_cmds`. O(sb_end - sb_start).
    ///
    /// # Safety
    /// Caller guarantees AVX2 is available and `ptr` is valid for at least
    /// `sb_end` bytes.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass1_avx2(
        &mut self,
        ptr: *const u8,
        sb_start: usize,
        sb_end: usize,
        limit4: usize,
        limit8: usize,
        window: usize,
        pref_base: usize,
        lit_prefix: &[u32],
        recent: [u32; 4],
        pass1_cmds: &mut Vec<Command>,
    ) {
        let mut st = Pass1State {
            rec: recent,
            ins: 0,
            next_emit: sb_start,
            pend: None,
        };
        let pm = self.pos_mask;
        let tm = self.tag_mask;
        let wrap_pos = self.pos_bits == 24;
        let mut at = sb_start;
        while at < sb_end {
            let reach = at.min(window);
            let max_len = sb_end - at;
            let mut best_len = 0usize;
            let mut best_dist = 0u32;
            let mut alt_len = 0usize;
            let mut alt_dist = 0u32;
            if at < limit4 && max_len >= 4 {
                // SAFETY: `at + 4 <= sb_end <= data.len()`.
                let cur4 = unsafe { read_u32_unchecked(ptr, at) };
                let (h4, tag4) = hash4_and_tag(cur4, self.h4_shift, self.pos_bits);
                let entry4 = tag4 | ((at as u32) & pm);
                let mut check_u16 = 0u16;
                // SAFETY: `h4 < self.buckets16.len()`.
                let bucket = unsafe { self.buckets16.get_unchecked_mut(h4) };
                // SAFETY: AVX2 is enabled on this function.
                let mut mask = unsafe { match_packed16_avx2(&bucket.entries, tag4, tm) };
                while mask != 0 {
                    let k = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let Some(dist) = resolve_dist(at, bucket.entries[k], pm, reach) else {
                        if !wrap_pos && bucket.entries[k] != NONE {
                            let d = (at as u32).wrapping_sub(bucket.entries[k] & pm) & pm;
                            if d as usize > reach {
                                break;
                            }
                        }
                        continue;
                    };
                    let cand = at - dist;
                    if best_len >= 4
                        // SAFETY: `cand + best_len + 1 <= at + max_len <= data.len()`.
                        && unsafe { read_u16_unchecked(ptr, cand + best_len - 1) } != check_u16
                    {
                        continue;
                    }
                    // SAFETY: `cand + 4 <= data.len()`.
                    if unsafe { read_u32_unchecked(ptr, cand) } != cur4 {
                        continue;
                    }
                    // SAFETY: `cand + max_len <= data.len()` and `at + max_len <= data.len()`.
                    let len = 4 + unsafe {
                        common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_len - 4)
                    };
                    if len > best_len {
                        if best_len > 0 && best_dist < dist as u32 {
                            alt_len = best_len;
                            alt_dist = best_dist;
                        }
                        best_len = len;
                        best_dist = dist as u32;
                        if best_len >= NICE_LEN || best_len == max_len {
                            break;
                        }
                        // SAFETY: `at + best_len + 1 <= at + max_len <= data.len()`.
                        check_u16 = unsafe { read_u16_unchecked(ptr, at + best_len - 1) };
                    }
                }
                bucket.insert(entry4);

                if self.use_long6 && at < limit8 && max_len >= 6 {
                    // SAFETY: `at < limit8` guarantees `at + 8 <= data.len()`.
                    let cur8 = unsafe { read_u64_unchecked(ptr, at) };
                    let (h6, tag6) = hash6_and_tag(cur8, self.h6_shift, self.pos_bits);
                    let entry6 = tag6 | ((at as u32) & pm);
                    let hi16 = (cur8 >> 32) as u16;
                    if self.use_long6_8 {
                        // SAFETY: `h6 < self.long6_8.len()`.
                        let b6 = unsafe { self.long6_8.get_unchecked_mut(h6) };
                        if best_len < NICE_LEN {
                            // SAFETY: AVX2 is enabled on this function.
                            let mut mask = unsafe { match_packed8_avx2(&b6.entries, tag6, tm) };
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let Some(dist) = resolve_dist(at, b6.entries[k], pm, reach) else {
                                    if !wrap_pos && b6.entries[k] != NONE {
                                        let d = (at as u32).wrapping_sub(b6.entries[k] & pm) & pm;
                                        if d as usize > reach {
                                            break;
                                        }
                                    }
                                    continue;
                                };
                                let cand = at - dist;
                                // SAFETY: `cand + 6 <= at + 6 <= sb_end <= data.len()`.
                                if unsafe {
                                    read_u32_unchecked(ptr, cand) == cur4
                                        && read_u16_unchecked(ptr, cand + 4) == hi16
                                } {
                                    // SAFETY: `cand + max_len <= data.len()`.
                                    let len = 6 + unsafe {
                                        common_unchecked(
                                            ptr.add(cand + 6),
                                            ptr.add(at + 6),
                                            max_len - 6,
                                        )
                                    };
                                    if len > best_len {
                                        if best_len > 0 && best_dist < dist as u32 {
                                            alt_len = best_len;
                                            alt_dist = best_dist;
                                        }
                                        best_len = len;
                                        best_dist = dist as u32;
                                        if best_len >= NICE_LEN || best_len == max_len {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        b6.insert(entry6);
                    } else {
                        // SAFETY: `h6 < self.long6.len()`.
                        let slot = unsafe { self.long6.get_unchecked_mut(h6) };
                        let prev6 = *slot;
                        *slot = [entry6, prev6[0], prev6[1], prev6[2]];
                        if best_len < NICE_LEN {
                            // SAFETY: AVX2 implies SSE2.
                            let mut mask = unsafe { match_packed4_sse(&prev6, tag6, tm) };
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let Some(dist) = resolve_dist(at, prev6[k], pm, reach) else {
                                    if !wrap_pos && prev6[k] != NONE {
                                        let d = (at as u32).wrapping_sub(prev6[k] & pm) & pm;
                                        if d as usize > reach {
                                            break;
                                        }
                                    }
                                    continue;
                                };
                                let cand = at - dist;
                                // SAFETY: `cand + 6 <= at + 6 <= sb_end <= data.len()`.
                                if unsafe {
                                    read_u32_unchecked(ptr, cand) == cur4
                                        && read_u16_unchecked(ptr, cand + 4) == hi16
                                } {
                                    // SAFETY: `cand + max_len <= data.len()`.
                                    let len = 6 + unsafe {
                                        common_unchecked(
                                            ptr.add(cand + 6),
                                            ptr.add(at + 6),
                                            max_len - 6,
                                        )
                                    };
                                    if len > best_len {
                                        if best_len > 0 && best_dist < dist as u32 {
                                            alt_len = best_len;
                                            alt_dist = best_dist;
                                        }
                                        best_len = len;
                                        best_dist = dist as u32;
                                        if best_len >= NICE_LEN || best_len == max_len {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // SAFETY: `at + 4 <= sb_end <= data.len()`.
                unsafe {
                    self.probe3(
                        ptr,
                        at,
                        cur4,
                        max_len,
                        reach,
                        &mut best_len,
                        &mut best_dist,
                        &mut alt_len,
                        &mut alt_dist,
                    );
                }
            }
            // SAFETY: bounds checked by caller.
            at = unsafe {
                self.pass1_step(
                    ptr, at, sb_start, sb_end, limit4, limit8, reach, pref_base, lit_prefix,
                    best_len, best_dist, alt_len, alt_dist, &mut st, pass1_cmds,
                )
            };
        }
        Self::finish_pass1(sb_end, st, pass1_cmds);
    }

    /// Scalar fallback Pass-1 full-position `BigPacked` scan for ARM64 and
    /// x86-64 CPUs without AVX2. O(sb_end - sb_start).
    #[allow(clippy::too_many_arguments)]
    fn pass1_scalar(
        &mut self,
        ptr: *const u8,
        sb_start: usize,
        sb_end: usize,
        limit4: usize,
        limit8: usize,
        window: usize,
        pref_base: usize,
        lit_prefix: &[u32],
        recent: [u32; 4],
        pass1_cmds: &mut Vec<Command>,
    ) {
        let mut st = Pass1State {
            rec: recent,
            ins: 0,
            next_emit: sb_start,
            pend: None,
        };
        let pm = self.pos_mask;
        let tm = self.tag_mask;
        let wrap_pos = self.pos_bits == 24;
        let mut at = sb_start;
        while at < sb_end {
            let reach = at.min(window);
            let max_len = sb_end - at;
            let mut best_len = 0usize;
            let mut best_dist = 0u32;
            let mut alt_len = 0usize;
            let mut alt_dist = 0u32;
            if at < limit4 && max_len >= 4 {
                // SAFETY: `at + 4 <= sb_end <= data.len()`.
                let cur4 = unsafe { read_u32_unchecked(ptr, at) };
                let (h4, tag4) = hash4_and_tag(cur4, self.h4_shift, self.pos_bits);
                let entry4 = tag4 | ((at as u32) & pm);
                let mut check_u16 = 0u16;
                let bucket = &mut self.buckets16[h4];
                let mut mask = match_packed_scalar(&bucket.entries, tag4, tm);
                while mask != 0 {
                    let k = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let Some(dist) = resolve_dist(at, bucket.entries[k], pm, reach) else {
                        if !wrap_pos && bucket.entries[k] != NONE {
                            let d = (at as u32).wrapping_sub(bucket.entries[k] & pm) & pm;
                            if d as usize > reach {
                                break;
                            }
                        }
                        continue;
                    };
                    let cand = at - dist;
                    // SAFETY: `cand < at` and `cand + max_len <= data.len()`.
                    unsafe {
                        if best_len >= 4
                            && read_u16_unchecked(ptr, cand + best_len - 1) != check_u16
                        {
                            continue;
                        }
                        if read_u32_unchecked(ptr, cand) != cur4 {
                            continue;
                        }
                        let len =
                            4 + common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_len - 4);
                        if len > best_len {
                            if best_len > 0 && best_dist < dist as u32 {
                                alt_len = best_len;
                                alt_dist = best_dist;
                            }
                            best_len = len;
                            best_dist = dist as u32;
                            if best_len >= NICE_LEN || best_len == max_len {
                                break;
                            }
                            check_u16 = read_u16_unchecked(ptr, at + best_len - 1);
                        }
                    }
                }
                bucket.insert(entry4);

                if self.use_long6 && at < limit8 && max_len >= 6 {
                    // SAFETY: `at < limit8` guarantees `at + 8 <= data.len()`.
                    let cur8 = unsafe { read_u64_unchecked(ptr, at) };
                    let (h6, tag6) = hash6_and_tag(cur8, self.h6_shift, self.pos_bits);
                    let entry6 = tag6 | ((at as u32) & pm);
                    let hi16 = (cur8 >> 32) as u16;
                    if self.use_long6_8 {
                        let b6 = &mut self.long6_8[h6];
                        if best_len < NICE_LEN {
                            let mut mask = match_packed_scalar(&b6.entries, tag6, tm);
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let Some(dist) = resolve_dist(at, b6.entries[k], pm, reach) else {
                                    if !wrap_pos && b6.entries[k] != NONE {
                                        let d = (at as u32).wrapping_sub(b6.entries[k] & pm) & pm;
                                        if d as usize > reach {
                                            break;
                                        }
                                    }
                                    continue;
                                };
                                let cand = at - dist;
                                // SAFETY: `cand + max_len <= data.len()`.
                                unsafe {
                                    if read_u32_unchecked(ptr, cand) == cur4
                                        && read_u16_unchecked(ptr, cand + 4) == hi16
                                    {
                                        let len = 6 + common_unchecked(
                                            ptr.add(cand + 6),
                                            ptr.add(at + 6),
                                            max_len - 6,
                                        );
                                        if len > best_len {
                                            if best_len > 0 && best_dist < dist as u32 {
                                                alt_len = best_len;
                                                alt_dist = best_dist;
                                            }
                                            best_len = len;
                                            best_dist = dist as u32;
                                            if best_len >= NICE_LEN || best_len == max_len {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        b6.insert(entry6);
                    } else {
                        let slot = &mut self.long6[h6];
                        let prev6 = *slot;
                        *slot = [entry6, prev6[0], prev6[1], prev6[2]];
                        if best_len < NICE_LEN {
                            let mut mask = match_packed_scalar(&prev6, tag6, tm);
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let Some(dist) = resolve_dist(at, prev6[k], pm, reach) else {
                                    if !wrap_pos && prev6[k] != NONE {
                                        let d = (at as u32).wrapping_sub(prev6[k] & pm) & pm;
                                        if d as usize > reach {
                                            break;
                                        }
                                    }
                                    continue;
                                };
                                let cand = at - dist;
                                // SAFETY: `cand + max_len <= data.len()`.
                                unsafe {
                                    if read_u32_unchecked(ptr, cand) == cur4
                                        && read_u16_unchecked(ptr, cand + 4) == hi16
                                    {
                                        let len = 6 + common_unchecked(
                                            ptr.add(cand + 6),
                                            ptr.add(at + 6),
                                            max_len - 6,
                                        );
                                        if len > best_len {
                                            if best_len > 0 && best_dist < dist as u32 {
                                                alt_len = best_len;
                                                alt_dist = best_dist;
                                            }
                                            best_len = len;
                                            best_dist = dist as u32;
                                            if best_len >= NICE_LEN || best_len == max_len {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // SAFETY: `at + 4 <= sb_end <= data.len()`.
                unsafe {
                    self.probe3(
                        ptr,
                        at,
                        cur4,
                        max_len,
                        reach,
                        &mut best_len,
                        &mut best_dist,
                        &mut alt_len,
                        &mut alt_dist,
                    );
                }
            }
            // SAFETY: `at < sb_end` and `lit_prefix` spans the meta-block.
            at = unsafe {
                self.pass1_step(
                    ptr, at, sb_start, sb_end, limit4, limit8, reach, pref_base, lit_prefix,
                    best_len, best_dist, alt_len, alt_dist, &mut st, pass1_cmds,
                )
            };
        }
        Self::finish_pass1(sb_end, st, pass1_cmds);
    }

    /// L1d-resident SoA Forward DP over cached matches (`dp_cost: 16 KiB` hot
    /// array + gated short-distance probes). O(c_end - c_start).
    #[allow(clippy::too_many_arguments)]
    fn run_fast_dp_chunk(
        &mut self,
        ptr: *const u8,
        c_start: usize,
        c_end: usize,
        window: usize,
        cache_base: usize,
        recent_init: [u32; 4],
        carry_ins_init: u32,
        costs: &TrueCostModel,
        out: &mut Vec<Command>,
    ) -> ([u32; 4], u32) {
        let clen = c_end - c_start;
        self.dp_cost.clear();
        self.dp_cost.resize(clen + 1, u32::MAX / 2);
        self.dp_meta.resize(clen + 1, DpMeta::INIT);
        self.dp_cost[0] = 0;
        self.dp_meta[0] = DpMeta {
            prev_len: 0,
            insert_run: carry_ins_init.min(60_000) as u16,
            prev_dist: 0,
            recent: recent_init,
        };

        let cost_ptr = self.dp_cost.as_mut_ptr();
        let meta_ptr = self.dp_meta.as_mut_ptr();
        let cptr = self.cache_buf.as_ptr();

        let mut i = 0usize;
        let mut furthest = 0usize;
        // SAFETY: `0 <= i < clen`, `dp_cost`/`dp_meta` have length `clen + 1`,
        // every `target <= clen`, `at - cache_base < cache_buf.len()`, and all
        // `ptr` offsets stay within `[0, c_end) <= data.len()`.
        unsafe {
            while i < clen {
                let c0 = *cost_ptr.add(i);
                let m0 = *meta_ptr.add(i);
                let at = c_start + i;
                let rem = clen - i;
                let reach = at.min(window);

                // 1. Literal edge i -> i + 1.
                let b = *ptr.add(at);
                let prev_b = if at >= 1 { *ptr.add(at - 1) } else { 0 };
                let p1 = usize::from(LUT2[usize::from(prev_b)]);
                let old_ins = u32::from(m0.insert_run);
                let new_ins = old_ins + 1;
                let ins_delta =
                    costs.ins_ov[insert_code(new_ins)] - costs.ins_ov[insert_code(old_ins)];
                let l_cost = c0 + u32::from(costs.lit_ctx[p1][usize::from(b)]) + ins_delta;
                if l_cost < *cost_ptr.add(i + 1) {
                    *cost_ptr.add(i + 1) = l_cost;
                    *meta_ptr.add(i + 1) = DpMeta {
                        prev_len: 0,
                        insert_run: new_ins.min(60_000) as u16,
                        prev_dist: 0,
                        recent: m0.recent,
                    };
                }
                if rem < 2 {
                    i += 1;
                    continue;
                }

                let cp = *cptr.add(at - cache_base);
                let (mut h_len, h_dist) = if cp.m0 != 0 {
                    unpack_cache(cp.m0)
                } else {
                    (0, 0)
                };
                if h_len == 127 && rem > 127 {
                    let cand = at - h_dist as usize;
                    h_len =
                        127 + common_unchecked(ptr.add(cand + 127), ptr.add(at + 127), rem - 127);
                }
                h_len = h_len.min(rem);
                let (mut a_len, a_dist) = if cp.m1 != 0 {
                    unpack_cache(cp.m1)
                } else {
                    (0, 0)
                };
                a_len = a_len.min(rem);

                let cur2 = read_u16_unchecked(ptr, at);
                let r0 = m0.recent[0] as usize;
                let mut r0_len = 0usize;
                if r0 > 0 && r0 <= reach && read_u16_unchecked(ptr, at - r0) == cur2 {
                    r0_len = 2 + common_unchecked(ptr.add(at - r0 + 2), ptr.add(at + 2), rem - 2);
                }

                if i >= furthest && (r0_len >= 32 || (h_len >= 48 && !(r0 == 1 && r0_len >= 8))) {
                    let (slen, sdist, ssc) = if r0_len >= h_len {
                        (r0_len, m0.recent[0], 0u8)
                    } else {
                        (h_len, h_dist, find_short_code(&m0.recent, h_dist))
                    };
                    let ic = insert_code(old_ins);
                    let imp = usize::from(ssc == 0);
                    let m_cost = c0
                        + costs.cmd_net[imp][ic][copy_code(slen as u32)]
                        + costs.dist_cost(sdist, ssc);
                    let target = i + slen;
                    if m_cost < *cost_ptr.add(target) {
                        *cost_ptr.add(target) = m_cost;
                        *meta_ptr.add(target) = DpMeta {
                            prev_len: slen as u16,
                            insert_run: 0,
                            prev_dist: sdist,
                            recent: push_recent_if_needed(m0.recent, sdist, ssc, reach),
                        };
                    }
                    furthest = target;
                    i = target;
                    continue;
                }

                let mut cands: [(usize, u32, u8); 8] = [(0, 0, 16); 8];
                let mut nc = 0usize;
                if r0_len >= 2 {
                    cands[nc] = (r0_len, m0.recent[0], 0);
                    nc += 1;
                }
                let mut best_short = r0_len;
                // Always probe RLE distance 1 on runs so `recent[0] = 1` survives
                // long zero/byte-run stretches even when a far hash match exists.
                if r0 != 1 && reach >= 1 && rem >= 3 && cur2 == u16::from(prev_b) * 0x0101 {
                    let d1_len = 2 + common_unchecked(ptr.add(at + 1), ptr.add(at + 2), rem - 2);
                    if d1_len >= 3 && nc < 8 {
                        if d1_len > best_short {
                            best_short = d1_len;
                        }
                        cands[nc] = (d1_len, 1, find_short_code(&m0.recent, 1));
                        nc += 1;
                    }
                }
                for (ri, &rd) in m0.recent.iter().enumerate().skip(1) {
                    let d = rd as usize;
                    if d > 0 && d <= reach && read_u16_unchecked(ptr, at - d) == cur2 {
                        let len =
                            2 + common_unchecked(ptr.add(at - d + 2), ptr.add(at + 2), rem - 2);
                        if len > r0_len && nc < 8 {
                            if len > best_short {
                                best_short = len;
                            }
                            cands[nc] = (len, rd, ri as u8);
                            nc += 1;
                        }
                    }
                }
                // Gate short-offset checks: only when neither recent nor hash found a >= 6 match.
                if best_short < 3 && h_len < 6 {
                    for &(delta, sc) in &[(-1i64, 4u8), (1, 5), (-2, 6), (2, 7)] {
                        let d = r0 as i64 + delta;
                        if d > 0
                            && (d as usize) <= reach
                            && read_u16_unchecked(ptr, at - d as usize) == cur2
                        {
                            let len = 2 + common_unchecked(
                                ptr.add(at - d as usize + 2),
                                ptr.add(at + 2),
                                rem - 2,
                            );
                            if len > best_short && nc < 8 {
                                best_short = len;
                                cands[nc] = (len, d as u32, sc);
                                nc += 1;
                            }
                        }
                    }
                    for &d in &[1usize, 2, 4] {
                        if d <= reach && d != r0 && read_u16_unchecked(ptr, at - d) == cur2 {
                            let len =
                                2 + common_unchecked(ptr.add(at - d + 2), ptr.add(at + 2), rem - 2);
                            if len > best_short && nc < 8 {
                                best_short = len;
                                let sc = find_short_code(&m0.recent, d as u32);
                                cands[nc] = (len, d as u32, sc);
                                nc += 1;
                            }
                        }
                    }
                }
                if a_len >= 3 && a_len > r0_len && nc < 8 {
                    cands[nc] = (a_len, a_dist, find_short_code(&m0.recent, a_dist));
                    nc += 1;
                }
                if h_len >= 3 && h_len > r0_len && nc < 8 {
                    cands[nc] = (h_len, h_dist, find_short_code(&m0.recent, h_dist));
                    nc += 1;
                }

                if nc > 0 {
                    let ic = insert_code(old_ins);
                    for &(mlen, dist, sc) in &cands[..nc] {
                        let imp = usize::from(sc == 0);
                        let base_c = c0 + costs.dist_cost(dist, sc);
                        let cmd_row = &costs.cmd_net[imp][ic];
                        let next_rec = push_recent_if_needed(m0.recent, dist, sc, reach);
                        let min_k = if sc < 16 || dist <= 16 {
                            2
                        } else if dist <= MAX_DIST_3 as u32 {
                            3
                        } else {
                            4
                        };
                        if mlen <= 10 {
                            for k in min_k..=mlen {
                                let m_cost = base_c + cmd_row[copy_code(k as u32)];
                                let target = i + k;
                                if m_cost < *cost_ptr.add(target) {
                                    *cost_ptr.add(target) = m_cost;
                                    *meta_ptr.add(target) = DpMeta {
                                        prev_len: k as u16,
                                        insert_run: 0,
                                        prev_dist: dist,
                                        recent: next_rec,
                                    };
                                    if target > furthest {
                                        furthest = target;
                                    }
                                }
                            }
                        } else {
                            let mut ks = [mlen, mlen - 1, mlen - 2, 8, 4, 0];
                            let mut nk = 5usize;
                            if sc == 0 {
                                ks[nk] = 2;
                                nk += 1;
                            }
                            for &k in &ks[..nk] {
                                if k < min_k || k > mlen {
                                    continue;
                                }
                                let m_cost = base_c + cmd_row[copy_code(k as u32)];
                                let target = i + k;
                                if m_cost < *cost_ptr.add(target) {
                                    *cost_ptr.add(target) = m_cost;
                                    *meta_ptr.add(target) = DpMeta {
                                        prev_len: k as u16,
                                        insert_run: 0,
                                        prev_dist: dist,
                                        recent: next_rec,
                                    };
                                    if target > furthest {
                                        furthest = target;
                                    }
                                }
                            }
                        }
                    }
                }
                i += 1;
            }
        }

        let mut rev: Vec<(usize, u16, u32)> = Vec::with_capacity(clen / 4);
        let mut pos = clen;
        while pos > 0 {
            let n = self.dp_meta[pos];
            if n.prev_len == 0 {
                pos -= 1;
            } else {
                let len = usize::from(n.prev_len);
                rev.push((pos - len, n.prev_len, n.prev_dist));
                pos -= len;
            }
        }
        let mut cur = 0usize;
        let mut pending_ins = carry_ins_init;
        for &(m_start, m_len, m_dist) in rev.iter().rev() {
            pending_ins += (m_start - cur) as u32;
            out.push(Command {
                insert: pending_ins,
                copy: u32::from(m_len),
                distance: m_dist,
            });
            pending_ins = 0;
            cur = m_start + usize::from(m_len);
        }
        pending_ins += (clen - cur) as u32;
        (self.dp_meta[clen].recent, pending_ins)
    }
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
        let own_price = own_tally.price_with_header(split_hdr, 5);
        let n_st = stretch_lens.len();
        let merged = if n_st > 0 {
            let base = (n_st - 1) * 256;
            let before = &mut stretch_hists[base..base + 256];
            let mut both_tally = stretch_tallies[n_st - 1];
            for &b in &used[..nu] {
                let idx = usize::from(b);
                both_tally.add(before[idx], own[idx]);
            }
            let both_price = both_tally.price_with_header(split_hdr, 5);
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
        let own_price = own_tally.price_with_header(split_hdr, 5);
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
            let both_price = both_tally.price_with_header(split_hdr, 5);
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
    direct_steps: u32,
    /// Per-literal-block-type context mode (`UTF8` = 2 or `Signed` = 3).
    lit_modes: Vec<u8>,
    /// The last distances after this meta-block.
    recent: [u32; 4],
    /// Literals, commands, and distances.
    coded: [Coded; 3],
}

impl<'a> Plan<'a> {
    /// Builds the coding plan for `range` of `data` from `commands`, using
    /// optional raw-stream boundary offsets `hints` for literal splitting.
    /// O(n) for n bytes, beside block splitting and context clustering.
    fn new(
        data: &'a [u8],
        range: Range<usize>,
        commands: &'a [Command],
        mut recent: [u32; 4],
        hints: &[usize],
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
                let found = find_short_code(&recent, command.distance);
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

        // Choose `(postfix, direct_steps)` across the 4 exact presets.
        let mut best_postfix = 0u32;
        let mut best_direct_steps = 0u32;
        if !explicit.is_empty() {
            let mut best_cost = u64::MAX;
            let mut counts = [0u32; 520];
            let eval_step = (explicit.len() / 8192).max(1);
            let params = if explicit.len() < 512 {
                &DIST_PARAMS[..2]
            } else {
                &DIST_PARAMS[..]
            };
            for &(postfix, dsteps) in params {
                let direct = dsteps << postfix;
                let syms = Distance::symbols(postfix, direct);
                counts[..syms].fill(0);
                let mut extra_bits = 0u64;
                let mut i = 0;
                while i < explicit.len() {
                    let idx = explicit[i];
                    let s = short[idx];
                    if s < 16 {
                        counts[usize::from(s)] += 1;
                    } else {
                        let d = Distance::new(commands[idx].distance, postfix, direct);
                        counts[d.symbol as usize] += 1;
                        extra_bits += u64::from(d.bits);
                    }
                    i += eval_step;
                }
                let cost = price(&counts[..syms]) + extra_bits * u64::from(BIT);
                if cost < best_cost {
                    best_cost = cost;
                    best_postfix = postfix;
                    best_direct_steps = dsteps;
                }
            }
        }

        let direct = best_direct_steps << best_postfix;
        let mut distances = Vec::with_capacity(commands.len());
        for (command, &s) in commands.iter().zip(&short) {
            if s < 16 {
                distances.push(Distance {
                    symbol: u32::from(s),
                    ..Distance::default()
                });
            } else {
                distances.push(Distance::new(command.distance, best_postfix, direct));
            }
        }

        let lit_bytes: Vec<u8> = lit_positions.iter().map(|&p| data[p as usize]).collect();
        let mut lit_segments = Vec::new();
        for &h in hints {
            if h > range.start && h < range.end {
                let idx = lit_positions.partition_point(|&p| (p as usize) < h);
                if idx > 0 && idx < lit_bytes.len() && lit_segments.last() != Some(&idx) {
                    lit_segments.push(idx);
                }
            }
        }
        let max_lit_types = if range.len() > 262_144 { 64 } else { 32 };
        let lit_kinds = split_literals_fast(&lit_bytes, &lit_segments, max_lit_types, 80);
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
        let dist_alpha = Distance::symbols(best_postfix, direct);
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
            direct_steps: best_direct_steps,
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
        bw.bits(self.postfix | (self.direct_steps << 2), 2 + 4);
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
        let est_bytes = (self.range.len() / 2).max(1024) + 256;
        let mut fw = bw.fast(est_bytes);

        let mut cmds_done = 0usize;
        let mut lits_done = 0usize;
        let mut next_lit_check = 4096usize;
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
                if lits_done >= next_lit_check {
                    check_peak(&fw, cmds_done, lits_done);
                    next_lit_check = (lits_done + 4096) & !4095;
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
        let got = to_brotli(&data).len();
        assert!(got < 100_000 / 18, "got {got} >= {}", 100_000 / 18);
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
    fn peak_free_work_samples_long_single_symbol_runs() {
        // Long constant run whose `step` jumps past 4096, followed by random
        // bytes so end-of-block `bits` catches up before the final check.
        let mut data = vec![0u8; 4_203];
        data.extend(random(19, 256, 2_000));
        let commands = [Command {
            insert: data.len() as u32,
            copy: 0,
            distance: 0,
        }];
        let plan = Plan::new(&data, 0..data.len(), &commands, [4, 11, 15, 16], &[]);
        let mut out = Vec::new();
        let mut bw = BitWriter::new(&mut out);
        bw.bits(0, 1); // 16-bit window
        let work = plan.write(&mut bw);
        bw.align();

        let mut dec = vec![0u8; data.len()];
        assert_eq!(from_brotli(&out, &mut dec, work), Ok(Some(data.len())));
        assert_eq!(dec, data);

        // Two literal blocks: 10.000 identical 0-bytes (0 bits/sym) then 4.000
        // random bytes (8 bits/sym). At lits_done = 10.000, free peaks mid-run,
        // whereas by end-of-block (bits >= 32.000), free drops back to 0.
        let mut data2 = vec![0u8; 10_000];
        data2.extend(random(23, 256, 4_000));
        let commands2 = [Command {
            insert: data2.len() as u32,
            copy: 0,
            distance: 0,
        }];
        let plan2 = Plan::new(&data2, 0..data2.len(), &commands2, [4, 11, 15, 16], &[]);
        let mut out2 = Vec::new();
        let mut bw2 = BitWriter::new(&mut out2);
        bw2.bits(0, 1);
        let work2 = plan2.write(&mut bw2);
        bw2.align();
        let mut dec2 = vec![0u8; data2.len()];
        assert_eq!(from_brotli(&out2, &mut dec2, work2), Ok(Some(data2.len())));
        assert_eq!(dec2, data2);
        // If mid-run sampling skipped 4096 and 8192 (step = 10_000 >= 4096),
        // peak_free_work would stay 0 and `from_brotli` would fail with Limit!
        assert!(
            work2 > CODE_WORK as u64 + 256,
            "work2={work2} did not record mid-run peak_free_work"
        );
        // Also confirm alternating period-2 binary data compresses tightly via d=2.
        let alt: Vec<u8> = [0x00u8, 0xffu8].into_iter().cycle().take(65_536).collect();
        let alt_br = to_brotli(&alt);
        assert!(
            alt_br.len() < 256,
            "alternating binary bloated to {}",
            alt_br.len()
        );
        let mut alt_dec = vec![0u8; alt.len()];
        assert_eq!(
            from_brotli(&alt_br, &mut alt_dec, Limits::font(alt_br.len()).work),
            Ok(Some(alt.len()))
        );
        assert_eq!(alt_dec, alt);
    }

    #[test]
    fn resolves_distances_as_the_decoder_does() {
        // Section 4's formula for the distance of a symbol above `15 + direct`.
        for (postfix, direct) in [(0, 0), (1, 0), (2, 0), (3, 0), (0, 15), (1, 30)] {
            for distance in (1..5000).chain([1 << 20, (1 << 24) - 16]) {
                let Distance {
                    symbol,
                    extra,
                    bits,
                } = Distance::new(distance, postfix, direct);
                if distance <= direct {
                    assert_eq!((symbol, extra, bits), (15 + distance, 0, 0));
                } else {
                    let code = symbol - 16 - direct;
                    assert_eq!(bits, 1 + (code >> (postfix + 1)));
                    let high = code >> postfix;
                    let low = code & ((1 << postfix) - 1);
                    let offset = ((2 + (high & 1)) << bits) - 4;
                    assert_eq!(((offset + extra) << postfix) + low + 1 + direct, distance);
                }
                assert!((symbol as usize) < Distance::symbols(postfix, direct));
            }
        }
    }
}
