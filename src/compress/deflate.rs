//! The DEFLATE encoder (RFC 1951), in a zlib stream (RFC 1950).
//!
//! Implements `Chain64 1DP(GreedyCalib)`: an epoch-free L2-resident `192 KiB`
//! 4-byte `u16`-delta hash chain (`32k` head + `32k` delta links) plus a 2-way
//! 3-byte hash table reused across tables without clearing, populating a
//! 3-match Pareto cache (`DefCache3`) per 64 KiB super-block. An inline greedy
//! pass calibrates Huffman costs for one forward DP pass, followed by
//! entropy-driven block splitting, exact-MDL RLE-smoothed Huffman coding, and
//! branchless 64-bit emission through [`FastBitWriter`](super::bits::FastBitWriter).

use super::bits::BitWriter;
use super::checksum::adler32;
use super::entropy::{BIT, FINE, add, price, symbol_costs_into};
use super::huffman::{MAX_LENGTH, canonical_codes, fast_code_lengths};
use super::inflate::{
    CODE_LENGTH_ORDER, DISTANCE_BASE, DISTANCE_EXTRA, LENGTH_BASE, LENGTH_EXTRA, WINDOW,
};

/// Super-block size for DP parsing and entropy block splitting (64 KiB).
const SUPER_BLOCK: usize = 65_536;

/// Minimum estimated bit savings required to split a DEFLATE block, accounting
/// for the real RFC 1951 dynamic header overhead beyond `entropy::price`.
const MIN_SPLIT_GAIN: u64 = 64 * BIT as u64;

/// Token piece size checked when merging/splitting DEFLATE blocks.
const SPLIT_PIECE: usize = 1_024;

/// Maximum tokens accumulated in one merged DEFLATE block (`64 KiB`).
const MAX_BLOCK_TOKENS: usize = 16_384;

/// Maximum 4-byte hash-chain links inspected per position.
const MAX_CHAIN: usize = 64;

/// Skip probing interior positions of matches at least this long.
const SKIP_LEN: usize = 48;

/// Stop chain search once a match reaches at least this length.
const NICE_LEN: usize = 128;

/// Maximum distance searched in the 3-byte hash table.
const MAX_DIST_3: usize = 4_096;

/// End-of-block literal/length symbol.
const END: usize = 256;

/// Token tag bit marking a match `(len - 3, dist - 1)` vs a literal byte.
const MATCH_BIT: u32 = 0x8000_0000;

/// Maps copy length `3..=258` to its RFC 1951 length code `0..29`.
const LENGTH_SYM: [u8; 259] = {
    let mut table = [0u8; 259];
    let mut sym = 0usize;
    let mut len = 3usize;
    while len <= 258 {
        while sym + 1 < LENGTH_BASE.len() && LENGTH_BASE[sym + 1] as usize <= len {
            sym += 1;
        }
        table[len] = sym as u8;
        len += 1;
    }
    table
};

/// Maps `distance - 1` in `0..512` to its RFC 1951 distance code.
const DIST_SYM_LO: [u8; 512] = {
    let mut table = [0u8; 512];
    let mut sym = 0usize;
    let mut d = 0usize;
    while d < 512 {
        let dist = d + 1;
        while sym + 1 < DISTANCE_BASE.len() && DISTANCE_BASE[sym + 1] as usize <= dist {
            sym += 1;
        }
        table[d] = sym as u8;
        d += 1;
    }
    table
};

/// Maps `(distance - 1) >> 7` in `0..256` (for `distance > 512`) to its RFC
/// 1951 distance code.
const DIST_SYM_HI: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut sym = 0usize;
    let mut hi = 0usize;
    while hi < 256 {
        let dist = (hi << 7) + 1;
        while sym + 1 < DISTANCE_BASE.len() && DISTANCE_BASE[sym + 1] as usize <= dist {
            sym += 1;
        }
        table[hi] = sym as u8;
        hi += 1;
    }
    table
};

/// Fixed literal/length code lengths, precomputed at compile time.
const FIXED_LIT_LEN: [u8; 288] = {
    let mut l = [8u8; 288];
    let mut i = 144;
    while i < 256 {
        l[i] = 9;
        i += 1;
    }
    let mut i = 256;
    while i < 280 {
        l[i] = 7;
        i += 1;
    }
    l
};

/// Precomputed packed `(bits << 16) | code` for fixed literal/length symbols.
const FIXED_LIT_PACKED: [u32; 288] = {
    let mut packed = [0u32; 288];
    let mut bl_count = [0u32; 16];
    let mut i = 0;
    while i < 288 {
        bl_count[FIXED_LIT_LEN[i] as usize] += 1;
        i += 1;
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    let mut bits = 1;
    while bits <= 15 {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
        bits += 1;
    }
    let mut i = 0;
    while i < 288 {
        let len = FIXED_LIT_LEN[i] as u32;
        let c = next_code[len as usize];
        next_code[len as usize] = c + 1;
        let rev = (c as u16).reverse_bits() >> (16 - len);
        packed[i] = (len << 16) | rev as u32;
        i += 1;
    }
    packed
};

/// Precomputed packed `(5 << 16) | code` for fixed distance symbols.
const FIXED_DIST_PACKED: [u32; 32] = {
    let mut packed = [0u32; 32];
    let mut i = 0;
    while i < 32 {
        let rev = (i as u16).reverse_bits() >> 11;
        packed[i] = (5 << 16) | rev as u32;
        i += 1;
    }
    packed
};

/// Distance code for `dist` in `1..=32768`. O(1).
#[inline(always)]
fn dist_sym(dist: usize) -> usize {
    let d = dist - 1;
    if d < 512 {
        usize::from(DIST_SYM_LO[d])
    } else {
        usize::from(DIST_SYM_HI[d >> 7])
    }
}

/// Reads a little-endian `u32` at `ptr.add(at)`.
///
/// # Safety
/// `at + 4` must be within the backing allocation of `ptr`.
#[inline(always)]
unsafe fn read_u32_unchecked(ptr: *const u8, at: usize) -> u32 {
    // SAFETY: caller guarantees `at + 4` lies within `ptr`'s allocation.
    unsafe { ptr.add(at).cast::<u32>().read_unaligned().to_le() }
}

/// Reads a little-endian `u16` at `ptr.add(at)`.
///
/// # Safety
/// `at + 2` must be within the backing allocation of `ptr`.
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
        // SAFETY: `len + 8 <= max_len`, so both 8-byte reads lie in bounds.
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

/// Multiplicative hash of three low bytes into `32 - shift` bits. O(1).
#[inline(always)]
fn hash3(v: u32, shift: u32) -> usize {
    ((v & 0x00ff_ffff).wrapping_mul(0x1e35_a7bd) >> shift) as usize
}

/// Packs `(len, dist)` into one `u32` (`len` in high 16 bits, `dist - 1` in low 16).
#[inline(always)]
fn pack_dc(len: usize, dist: usize) -> u32 {
    ((len as u32) << 16) | ((dist - 1) as u32)
}

/// Unpacks `(len, dist)` stored by [`pack_dc`].
#[inline(always)]
fn unpack_dc(v: u32) -> (usize, usize) {
    ((v >> 16) as usize, (v & 0xffff) as usize + 1)
}

/// Three Pareto-optimal matches cached at one input position (`m[0]` longest).
#[derive(Clone, Copy, Default)]
struct DefCache3 {
    m: [u32; 3],
}

/// Per-symbol bit-cost model in [`FINE`] (1/128-bit) units for DEFLATE DP.
#[derive(Clone, Copy)]
struct DefCost {
    lit: [u16; 256],
    len: [u16; 259],
    dist: [u16; 30],
}

impl DefCost {
    /// Estimates initial bit costs from a sample of `data`. O(min(n, 8192)).
    fn initial(data: &[u8]) -> Self {
        let mut lit32 = [6 * FINE; 256];
        if data.len() >= 128 {
            let mut freq = [0u32; 256];
            let step = (data.len() / 8192).max(1);
            let mut i = 0;
            while i < data.len() {
                freq[usize::from(data[i])] += 1;
                i += step;
            }
            symbol_costs_into(&freq, &mut lit32);
        }
        let mut lit = [0u16; 256];
        for (dst, &c) in lit.iter_mut().zip(&lit32) {
            *dst = c.clamp(FINE, 13 * FINE) as u16;
        }
        let mut len = [0u16; 259];
        for (l, slot) in len.iter_mut().enumerate().skip(3) {
            let s = usize::from(LENGTH_SYM[l]);
            *slot = ((7 + u32::from(LENGTH_EXTRA[s])) * FINE) as u16;
        }
        let mut dist = [0u16; 30];
        for (d, slot) in dist.iter_mut().enumerate() {
            *slot = ((4 + u32::from(DISTANCE_EXTRA[d])) * FINE) as u16;
        }
        DefCost { lit, len, dist }
    }

    /// Fits literal, length, and distance costs from the inline greedy pass
    /// counts, blending actual Huffman lengths with smoothed symbol entropy.
    /// O(1) (fixed RFC 1951 alphabet sizes).
    fn fit_from_counts(&mut self, lit_counts: &[u32; 286], dist_counts: &[u32; 30]) {
        let mut ll = [0u8; 286];
        let mut dl = [0u8; 30];
        let mut lc = *lit_counts;
        lc[END] = 1;
        fast_code_lengths(&lc, MAX_LENGTH, &mut ll);
        fast_code_lengths(dist_counts, MAX_LENGTH, &mut dl);
        let mut sc_lit = [0u32; 286];
        let mut sc_dist = [0u32; 30];
        symbol_costs_into(&lc, &mut sc_lit);
        symbol_costs_into(dist_counts, &mut sc_dist);
        for b in 0..256 {
            let c = if ll[b] > 0 {
                (u32::from(ll[b]) * FINE + sc_lit[b]) / 2
            } else {
                sc_lit[b].min(13 * FINE)
            };
            self.lit[b] = c.clamp(FINE, 14 * FINE) as u16;
        }
        for (l, slot) in self.len.iter_mut().enumerate().skip(3) {
            let s = usize::from(LENGTH_SYM[l]);
            let hl = ll[END + 1 + s];
            let base = if hl > 0 {
                (u32::from(hl) * FINE + sc_lit[END + 1 + s]) / 2
            } else {
                sc_lit[END + 1 + s].min(12 * FINE)
            };
            *slot = (base + u32::from(LENGTH_EXTRA[s]) * FINE) as u16;
        }
        for (d, slot) in self.dist.iter_mut().enumerate() {
            let hd = dl[d];
            let base = if hd > 0 {
                (u32::from(hd) * FINE + sc_dist[d]) / 2
            } else {
                sc_dist[d].min(10 * FINE)
            };
            *slot = (base + u32::from(DISTANCE_EXTRA[d]) * FINE) as u16;
        }
    }
}

/// Reusable `Chain64 1DP(GreedyCalib)` DEFLATE compressor state. Uses an epoch
/// counter so compressing successive tables (as in WOFF) needs no hash-table
/// clearing between calls.
pub(crate) struct Deflate {
    head4: Vec<u32>,
    prev4: Vec<u16>,
    head3: Vec<[u32; 2]>,
    h4_shift: u32,
    h3_shift: u32,
    win_mask: usize,
    base: u32,
    dp_cost: Vec<u32>,
    dp_len: Vec<u16>,
    dp_dist: Vec<u16>,
    cache: Vec<DefCache3>,
    tokens: Vec<u32>,
}

impl Deflate {
    /// Allocates compressor state sized for inputs up to `max_len` bytes.
    /// Caps the chain tables at `192 KiB` (`32k × u32` head + `32k × u16` prev)
    /// so they stay L2-resident on modern CPUs. O(min(max_len, 32 KiB)).
    pub(crate) fn new(max_len: usize) -> Self {
        let h4_bits = if max_len <= 2048 {
            10u32
        } else if max_len <= 16_384 {
            12u32
        } else {
            15u32
        };
        let h3_bits = if max_len <= 4096 { 10u32 } else { 12u32 };
        let win_size = max_len.clamp(64, WINDOW).next_power_of_two().min(WINDOW);
        let sb_cap = max_len.min(SUPER_BLOCK);
        Deflate {
            head4: vec![0; 1 << h4_bits],
            prev4: vec![0; win_size],
            head3: vec![[0; 2]; 1 << h3_bits],
            h4_shift: 32 - h4_bits,
            h3_shift: 32 - h3_bits,
            win_mask: win_size - 1,
            base: 1,
            dp_cost: Vec::with_capacity(sb_cap + 1),
            dp_len: Vec::with_capacity(sb_cap + 1),
            dp_dist: Vec::with_capacity(sb_cap + 1),
            cache: Vec::with_capacity(sb_cap),
            tokens: Vec::with_capacity(sb_cap),
        }
    }

    /// Advances the table epoch, clearing hash tables only when the `u32` epoch
    /// counter would otherwise wrap. O(1) amortized.
    fn begin_table(&mut self, len: usize) -> u32 {
        if u64::from(self.base) + len as u64 + 2 >= u64::from(u32::MAX - 4) {
            self.head4.fill(0);
            self.head3.fill([0; 2]);
            self.base = 1;
        }
        let b = self.base;
        self.base = b + len as u32 + 1;
        b
    }

    /// Compresses `data` as a zlib stream directly onto `out`, returning the
    /// number of Huffman-coded DEFLATE blocks emitted (for [`super::Limits::work`]).
    /// O(n) for n bytes.
    pub(crate) fn compress_zlib_into(&mut self, data: &[u8], out: &mut Vec<u8>) -> u64 {
        assert!(
            data.len() <= u32::MAX as usize - 4,
            "DEFLATE input exceeds 4 GiB"
        );
        let mut bw = BitWriter::new(out);
        // DEFLATE with 32 KiB window, no preset dictionary, default level.
        bw.bits(0x9c78, 16);
        let blocks = if data.is_empty() {
            bw.bits(1, 1);
            bw.bits(0, 2);
            bw.align();
            bw.write_bytes(&[0, 0, 0xff, 0xff]);
            0
        } else if data.len() < 16 {
            self.tokens.clear();
            let mut lit_counts = [0u32; 286];
            for &b in data {
                self.tokens.push(u32::from(b));
                lit_counts[usize::from(b)] += 1;
            }
            emit_block_fast(
                &mut bw,
                &self.tokens,
                data,
                &mut lit_counts,
                &[0u32; 30],
                true,
            )
        } else {
            self.compress_deflate(data, &mut bw)
        };
        bw.align();
        bw.write_bytes(&adler32(1, data).to_be_bytes());
        blocks
    }

    /// Inserts position `pos` into `head4`/`prev4`. O(1).
    ///
    /// # Safety
    /// `pos + 4 <= data.len()`.
    #[inline(always)]
    unsafe fn insert_one(&mut self, ptr: *const u8, pos: usize, base: u32) {
        let max_dist = WINDOW.min(self.win_mask + 1);
        // SAFETY: caller guarantees `pos + 4 <= data.len()`.
        let v = unsafe { read_u32_unchecked(ptr, pos) };
        let epoch = base + pos as u32;
        let h4 = hash4(v, self.h4_shift);
        // SAFETY: `h4 < self.head4.len()` and `pos & self.win_mask < self.prev4.len()`.
        unsafe {
            let prev = *self.head4.get_unchecked(h4);
            *self.head4.get_unchecked_mut(h4) = epoch;
            let d = epoch.wrapping_sub(prev) as usize;
            *self.prev4.get_unchecked_mut(pos & self.win_mask) = if prev >= base && d <= max_dist {
                d as u16
            } else {
                0
            };
        }
    }

    /// Probes up to [`MAX_CHAIN`] 4-byte chain links and a 2-way 3-byte table,
    /// returning up to 3 Pareto matches (`m[0]` longest). O(MAX_CHAIN).
    ///
    /// # Safety
    /// `ptr` must be valid for `end` bytes, and `at <= end`.
    #[inline]
    unsafe fn probe3_pareto(
        &mut self,
        ptr: *const u8,
        at: usize,
        end: usize,
        base: u32,
    ) -> [u32; 3] {
        let max_len = (end - at).min(258);
        let mut res = [0u32; 3];
        if max_len < 4 {
            return res;
        }
        let max_dist = WINDOW.min(self.win_mask + 1);
        let win_mask = self.win_mask;
        // SAFETY: `max_len >= 4` ensures `at + 4 <= end <= data.len()`.
        let cur4 = unsafe { read_u32_unchecked(ptr, at) };
        let epoch = base + at as u32;

        // Strictly-increasing-length Pareto list `[short_near, mid, longest]`.
        let mut p_len = [0usize; 3];
        let mut p_dist = [0usize; 3];
        let mut np = 0usize;
        let mut best_len = 0usize;
        let mut check_u16 = 0u16;

        let mut push_pareto = |len: usize, dist: usize| {
            if np < 3 {
                p_len[np] = len;
                p_dist[np] = dist;
                np += 1;
            } else {
                p_len[1] = p_len[2];
                p_dist[1] = p_dist[2];
                p_len[2] = len;
                p_dist[2] = dist;
            }
        };

        let h4 = hash4(cur4, self.h4_shift);
        // SAFETY: `h4 < self.head4.len()` and `at & win_mask < self.prev4.len()`.
        let prev_ep = unsafe { *self.head4.get_unchecked(h4) };
        // SAFETY: `h4 < self.head4.len()`.
        unsafe { *self.head4.get_unchecked_mut(h4) = epoch };
        let d0 = epoch.wrapping_sub(prev_ep) as usize;
        // SAFETY: `at & win_mask < self.prev4.len()`.
        unsafe {
            *self.prev4.get_unchecked_mut(at & win_mask) = if prev_ep >= base && d0 <= max_dist {
                d0 as u16
            } else {
                0
            };
        }
        if prev_ep >= base && d0 <= max_dist {
            let mut dist = d0;
            let mut rem_s = MAX_CHAIN;
            let prev4 = self.prev4.as_ptr();
            while rem_s > 0 {
                rem_s -= 1;
                let cand = at - dist;
                // SAFETY: `cand < at`, `cand + max_len <= data.len()`, and `at + max_len <= data.len()`.
                unsafe {
                    if (best_len < 4 || read_u16_unchecked(ptr, cand + best_len - 1) == check_u16)
                        && read_u32_unchecked(ptr, cand) == cur4
                    {
                        let len =
                            4 + common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_len - 4);
                        if len > best_len {
                            best_len = len;
                            push_pareto(len, dist);
                            if best_len >= NICE_LEN || best_len == max_len {
                                break;
                            }
                            check_u16 = read_u16_unchecked(ptr, at + best_len - 1);
                        }
                    }
                    let step = usize::from(*prev4.add(cand & win_mask));
                    if step == 0 || dist + step > max_dist || dist + step > at {
                        break;
                    }
                    dist += step;
                }
            }
        }

        // 2-way 3-byte hash probe for nearby 3-byte matches (`<= 4096`).
        let h3 = hash3(cur4, self.h3_shift);
        // SAFETY: `h3 < self.head3.len()`.
        let [p3a, p3b] = unsafe {
            let slot = self.head3.get_unchecked_mut(h3);
            let prev = *slot;
            *slot = [epoch, prev[0]];
            prev
        };
        if best_len < 8 {
            for p3 in [p3a, p3b] {
                if p3 < base || p3 >= epoch {
                    break;
                }
                let d = (epoch - p3) as usize;
                if d <= MAX_DIST_3 && d <= max_dist && (np == 0 || d < p_dist[0]) {
                    let cand = at - d;
                    // SAFETY: `cand < at` and `cand + max_len <= data.len()`.
                    unsafe {
                        if ((read_u32_unchecked(ptr, cand) ^ cur4) & 0x00ff_ffff) == 0 {
                            let len = 3 + common_unchecked(
                                ptr.add(cand + 3),
                                ptr.add(at + 3),
                                max_len - 3,
                            );
                            if np == 0 {
                                p_len[0] = len;
                                p_dist[0] = d;
                                np = 1;
                            } else if len > best_len {
                                if np < 3 {
                                    p_len[np] = len;
                                    p_dist[np] = d;
                                    np += 1;
                                } else {
                                    p_len[1] = p_len[2];
                                    p_dist[1] = p_dist[2];
                                    p_len[2] = len;
                                    p_dist[2] = d;
                                }
                            } else if np < 3 {
                                p_len[np] = len;
                                p_dist[np] = d;
                                np += 1;
                            } else {
                                p_len[0] = len;
                                p_dist[0] = d;
                            }
                            break;
                        }
                    }
                }
            }
        }

        // Store longest match first in `res[0]`.
        if np == 1 {
            res[0] = pack_dc(p_len[0], p_dist[0]);
        } else if np == 2 {
            res[0] = pack_dc(p_len[1], p_dist[1]);
            res[1] = pack_dc(p_len[0], p_dist[0]);
        } else if np == 3 {
            res[0] = pack_dc(p_len[2], p_dist[2]);
            res[1] = pack_dc(p_len[1], p_dist[1]);
            res[2] = pack_dc(p_len[0], p_dist[0]);
        }
        res
    }

    /// Runs one forward DP pass over `data[bstart..bend]` using cached Pareto
    /// matches and full sub-length relaxation for short matches (`<= 14`).
    /// Backtracks tokens in-place into `self.tokens`. O(bend - bstart).
    fn run_dp_pass(&mut self, data: &[u8], bstart: usize, bend: usize, costs: &DefCost) {
        let blen = bend - bstart;
        self.dp_cost.clear();
        self.dp_cost.resize(blen + 1, u32::MAX / 2);
        self.dp_len.resize(blen + 1, 0);
        self.dp_dist.resize(blen + 1, 0);
        self.dp_cost[0] = 0;

        let dptr = data.as_ptr();
        let cptr = self.cache.as_ptr();
        let cost_ptr = self.dp_cost.as_mut_ptr();
        let len_ptr = self.dp_len.as_mut_ptr();
        let dist_ptr = self.dp_dist.as_mut_ptr();

        // SAFETY: `i < blen`, `dp_*` have length `blen + 1`, `cache` has length
        // `blen`, `t = i + k <= blen`, and `bstart + i < bend <= data.len()`.
        unsafe {
            for i in 0..blen {
                let c0 = *cost_ptr.add(i);
                let b = usize::from(*dptr.add(bstart + i));
                let lc = c0 + u32::from(*costs.lit.get_unchecked(b));
                if lc < *cost_ptr.add(i + 1) {
                    *cost_ptr.add(i + 1) = lc;
                    *len_ptr.add(i + 1) = 0;
                }
                let cp = *cptr.add(i);
                if cp.m[0] == 0 {
                    continue;
                }
                let rem = blen - i;
                for &raw_m in &cp.m {
                    if raw_m == 0 {
                        break;
                    }
                    let (mlen_raw, dist) = unpack_dc(raw_m);
                    let mlen = mlen_raw.min(rem);
                    if mlen < 3 {
                        continue;
                    }
                    let base = c0 + u32::from(*costs.dist.get_unchecked(dist_sym(dist)));
                    if mlen <= 14 {
                        for k in 3..=mlen {
                            let mc = base + u32::from(*costs.len.get_unchecked(k));
                            let t = i + k;
                            if mc < *cost_ptr.add(t) {
                                *cost_ptr.add(t) = mc;
                                *len_ptr.add(t) = k as u16;
                                *dist_ptr.add(t) = (dist - 1) as u16;
                            }
                        }
                    } else {
                        for &k in &[mlen, mlen - 1, mlen - 2, mlen - 3, 8, 4] {
                            if k < 3 || k > mlen {
                                continue;
                            }
                            let mc = base + u32::from(*costs.len.get_unchecked(k));
                            let t = i + k;
                            if mc < *cost_ptr.add(t) {
                                *cost_ptr.add(t) = mc;
                                *len_ptr.add(t) = k as u16;
                                *dist_ptr.add(t) = (dist - 1) as u16;
                            }
                        }
                    }
                }
            }
        }

        // Backtrack in-place into `self.tokens` to avoid a second 256 KiB buffer.
        self.tokens.clear();
        let mut pos = blen;
        while pos > 0 {
            let l = usize::from(self.dp_len[pos]);
            if l == 0 {
                self.tokens.push(u32::from(data[bstart + pos - 1]));
                pos -= 1;
            } else {
                let d_m1 = self.dp_dist[pos];
                self.tokens
                    .push(MATCH_BIT | (((l - 3) as u32) << 16) | u32::from(d_m1));
                pos -= l;
            }
        }
        self.tokens.reverse();
    }

    /// Compresses non-empty `data` (`len >= 16`) as raw DEFLATE blocks into
    /// `bw`, returning the number of Huffman-coded blocks emitted. O(n) for n
    /// bytes.
    fn compress_deflate(&mut self, data: &[u8], bw: &mut BitWriter<'_>) -> u64 {
        let len = data.len();
        let base = self.begin_table(len);
        let ptr = data.as_ptr();
        let limit4 = len.saturating_sub(3);
        let mut costs = DefCost::initial(&data[..len.min(SUPER_BLOCK)]);
        let mut splitter = BlockSplitter::new();

        let mut bstart = 0usize;
        let mut pending_m: Option<[u32; 3]> = None;
        while bstart < len {
            let mut bend = (bstart + SUPER_BLOCK).min(len);
            let blen = bend - bstart;
            self.cache.clear();
            self.cache.resize(blen, DefCache3::default());

            // Single probe pass populating `DefCache3` + inline greedy calibration.
            let mut g_lits = [0u32; 286];
            let mut g_dists = [0u32; 30];
            let mut next_g = bstart;
            let mut at = bstart;
            let mut cont_dist = 0usize;
            while at < bend {
                // Allow matching past `bend` so a long copy is never chopped at
                // a super-block boundary; carry its probe into the next block.
                // SAFETY: `ptr` is valid for `len` bytes.
                let mut m = pending_m
                    .take()
                    .unwrap_or_else(|| unsafe { self.probe3_pareto(ptr, at, len, base) });
                // Preserve the exact repeat distance when chaining consecutive
                // 258-byte copies whose interior positions were skipped.
                if cont_dist > 0 && cont_dist <= at && at + 4 <= len {
                    let max_l = (len - at).min(258);
                    let cand = at - cont_dist;
                    // SAFETY: `cand < at` and `at + 4 <= len`.
                    if unsafe { read_u32_unchecked(ptr, cand) == read_u32_unchecked(ptr, at) } {
                        // SAFETY: `cand + max_l <= at + max_l <= len`.
                        let cl = 4 + unsafe {
                            common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_l - 4)
                        };
                        let cur_hl = if m[0] != 0 { (m[0] >> 16) as usize } else { 0 };
                        let cur_hd = if m[0] != 0 {
                            (m[0] & 0xffff) as usize + 1
                        } else {
                            usize::MAX
                        };
                        if cl > cur_hl || (cl == cur_hl && cont_dist < cur_hd) {
                            m[2] = m[1];
                            m[1] = m[0];
                            m[0] = pack_dc(cl, cont_dist);
                        }
                    }
                }
                let h_len = if m[0] != 0 { (m[0] >> 16) as usize } else { 0 };
                let h_dist = if m[0] != 0 {
                    (m[0] & 0xffff) as usize + 1
                } else {
                    0
                };
                if at > bstart && bend < len && at + h_len > bend {
                    pending_m = Some(m);
                    bend = at;
                    break;
                }
                // SAFETY: `at - bstart < blen == self.cache.len()`.
                unsafe { *self.cache.get_unchecked_mut(at - bstart) = DefCache3 { m } };

                if at >= next_g {
                    if h_len >= 4 || (h_len == 3 && ((m[0] & 0xffff) as usize) < 512) {
                        g_lits[END + 1 + usize::from(LENGTH_SYM[h_len])] += 1;
                        g_dists[dist_sym(h_dist)] += 1;
                        next_g = at + h_len;
                    } else {
                        // SAFETY: `at < bend <= data.len()`.
                        g_lits[usize::from(unsafe { *ptr.add(at) })] += 1;
                        next_g = at + 1;
                    }
                }
                if h_len >= SKIP_LEN {
                    cont_dist = if h_len == 258 { h_dist } else { 0 };
                    let jump = h_len;
                    let ins_e = (at + jump).min(limit4);
                    // SAFETY: `p < ins_e <= limit4`, so `p + 4 <= data.len()`.
                    unsafe {
                        for p in (at + 1)..(at + 3).min(ins_e) {
                            self.insert_one(ptr, p, base);
                        }
                        for p in ins_e.saturating_sub(2).max(at + 3)..ins_e {
                            self.insert_one(ptr, p, base);
                        }
                    }
                    at += jump;
                } else {
                    cont_dist = 0;
                    at += 1;
                }
            }

            costs.fit_from_counts(&g_lits, &g_dists);
            self.run_dp_pass(data, bstart, bend, &costs);
            splitter.push(bw, &self.tokens, data);
            bstart = bend;
        }
        splitter.finish(bw, data)
    }
}

/// Compresses `data` into a zlib stream. Data that nothing shortens grows
/// by at most a few bytes per 64 KiB. O(n) for n bytes.
pub fn to_zlib(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((data.len() / 2).max(32));
    let mut deflate = Deflate::new(data.len());
    deflate.compress_zlib_into(data, &mut out);
    out
}

/// Merges 1.024-token pieces across super-block boundaries into entropy-optimal
/// DEFLATE blocks capped at [`MAX_BLOCK_TOKENS`] tokens (`64 KiB`).
struct BlockSplitter {
    toks: Vec<u32>,
    byte_start: usize,
    byte_end: usize,
    lits: [u32; 286],
    dists: [u32; 30],
    price: u64,
    emitted: u64,
}

impl BlockSplitter {
    fn new() -> Self {
        BlockSplitter {
            toks: Vec::new(),
            byte_start: 0,
            byte_end: 0,
            lits: [0u32; 286],
            dists: [0u32; 30],
            price: 0,
            emitted: 0,
        }
    }

    /// Feeds `tokens` covering the next contiguous bytes of `data`, emitting
    /// completed non-final blocks as entropy shifts or [`MAX_BLOCK_TOKENS`] is
    /// reached. O(t) for t tokens.
    fn push(&mut self, bw: &mut BitWriter<'_>, tokens: &[u32], data: &[u8]) {
        let mut pos = 0usize;
        while pos < tokens.len() {
            let p_end = (pos + SPLIT_PIECE).min(tokens.len());
            let piece = &tokens[pos..p_end];
            let mut p_lits = [0u32; 286];
            let mut p_dists = [0u32; 30];
            let mut p_bytes = 0usize;
            for &tok in piece {
                if tok & MATCH_BIT == 0 {
                    p_lits[tok as usize] += 1;
                    p_bytes += 1;
                } else {
                    let l = ((tok >> 16) & 0xff) as usize + 3;
                    let d = (tok & 0x7fff) as usize + 1;
                    p_lits[END + 1 + usize::from(LENGTH_SYM[l])] += 1;
                    p_dists[dist_sym(d)] += 1;
                    p_bytes += l;
                }
            }
            let p_price = price(&p_lits) + price(&p_dists);
            if self.toks.is_empty() {
                self.toks.extend_from_slice(piece);
                self.lits = p_lits;
                self.dists = p_dists;
                self.price = p_price;
                self.byte_end += p_bytes;
            } else {
                let too_big = self.toks.len() + piece.len() > MAX_BLOCK_TOKENS;
                let mut both_l = self.lits;
                let mut both_d = self.dists;
                add(&mut both_l, &p_lits);
                add(&mut both_d, &p_dists);
                let comb = price(&both_l) + price(&both_d);
                if too_big
                    || (piece.len() == SPLIT_PIECE && comb > self.price + p_price + MIN_SPLIT_GAIN)
                {
                    self.emitted += emit_block_fast(
                        bw,
                        &self.toks,
                        &data[self.byte_start..self.byte_end],
                        &mut self.lits,
                        &self.dists,
                        false,
                    );
                    self.toks.clear();
                    self.toks.extend_from_slice(piece);
                    self.byte_start = self.byte_end;
                    self.byte_end += p_bytes;
                    self.lits = p_lits;
                    self.dists = p_dists;
                    self.price = p_price;
                } else {
                    self.toks.extend_from_slice(piece);
                    self.byte_end += p_bytes;
                    self.lits = both_l;
                    self.dists = both_d;
                    self.price = comb;
                }
            }
            pos = p_end;
        }
    }

    /// Emits the final buffered block and returns the total Huffman block count.
    /// O(t) for buffered tokens.
    fn finish(mut self, bw: &mut BitWriter<'_>, data: &[u8]) -> u64 {
        self.emitted
            + emit_block_fast(
                bw,
                &self.toks,
                &data[self.byte_start..self.byte_end],
                &mut self.lits,
                &self.dists,
                true,
            )
    }
}

/// Zopfli-style RLE count smoother for DEFLATE literal/distance histograms,
/// bridging non-locked zero gaps when they fit within tolerance. O(s).
fn smooth_rle_deflate(counts: &[u32], out: &mut [u32]) {
    debug_assert_eq!(counts.len(), out.len());
    debug_assert!(counts.len() <= 286);
    out.copy_from_slice(counts);
    let mut len = out.len();
    while len > 0 && out[len - 1] == 0 {
        len -= 1;
    }
    if len < 6 {
        return;
    }
    let mut good = [false; 286];
    let mut i = 0;
    while i < len {
        let v = out[i];
        let mut run = 1;
        while i + run < len && out[i + run] == v {
            run += 1;
        }
        if (v == 0 && run >= 5) || (v != 0 && run >= 7) {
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
        let mut has_nz = out[i] > 0;
        i += 1;
        while i < len && !good[i] {
            let avg = (sum / stride as u64) as u32;
            let lim = (avg >> 1).max(3);
            if out[i].abs_diff(avg) > lim {
                break;
            }
            sum += u64::from(out[i]);
            has_nz |= out[i] > 0;
            stride += 1;
            i += 1;
        }
        if stride >= 3 && has_nz {
            let avg = ((sum + (stride as u64 / 2)) / stride as u64) as u32;
            out[start..start + stride].fill(avg.max(1));
        }
    }
}

/// Evaluates the exact RFC 1951 dynamic-block bit cost (header + payload) for
/// `lit_len` / `dist_len` against `lit_counts` / `dist_counts`. O(1) (fixed
/// alphabet sizes).
fn eval_deflate_dyn_bits(
    lit_counts: &[u32; 286],
    dist_counts: &[u32; 30],
    lit_len: &[u8; 286],
    dist_len: &[u8; 30],
    rle_buf: &mut [(u8, u8, u8); 316],
    cl_len: &mut [u8; 19],
) -> (u64, usize, usize, usize, usize) {
    let hlit = lit_len
        .iter()
        .rposition(|&l| l > 0)
        .map_or(257, |p| (p + 1).max(257));
    let hdist = dist_len.iter().rposition(|&l| l > 0).map_or(1, |p| p + 1);
    let mut combined = [0u8; 316];
    combined[..hlit].copy_from_slice(&lit_len[..hlit]);
    combined[hlit..hlit + hdist].copy_from_slice(&dist_len[..hdist]);
    let rle_len = encode_length_symbols(&combined[..hlit + hdist], rle_buf);
    let mut cl_counts = [0u32; 19];
    for &(sym, _, _) in &rle_buf[..rle_len] {
        cl_counts[usize::from(sym)] += 1;
    }
    fast_code_lengths(&cl_counts, 7, cl_len);
    if cl_len.iter().filter(|&&l| l > 0).count() == 1 {
        cl_len[usize::from(cl_len[0] > 0)] = 1;
    }
    let hclen = CODE_LENGTH_ORDER
        .iter()
        .rposition(|&sym| cl_len[sym] > 0)
        .map_or(4, |p| (p + 1).max(4));
    let mut bits = 3 + 5 + 5 + 4 + 3 * hclen as u64;
    for &(sym, _, eb) in &rle_buf[..rle_len] {
        bits += u64::from(cl_len[usize::from(sym)]) + u64::from(eb);
    }
    for (sym, &c) in lit_counts[..hlit].iter().enumerate() {
        if c > 0 {
            let extra = if sym > END {
                u64::from(LENGTH_EXTRA[sym - END - 1])
            } else {
                0
            };
            bits += u64::from(c) * (u64::from(lit_len[sym]) + extra);
        }
    }
    for (sym, &c) in dist_counts[..hdist].iter().enumerate() {
        if c > 0 {
            bits += u64::from(c) * (u64::from(dist_len[sym]) + u64::from(DISTANCE_EXTRA[sym]));
        }
    }
    (bits, hlit, hdist, hclen, rle_len)
}

/// Emits one DEFLATE block (smallest of stored, fixed, or exact-MDL dynamic
/// Huffman) into `bw` using [`FastBitWriter`](super::bits::FastBitWriter), returning `1` for Huffman blocks
/// or `0` for stored blocks. O(t) for t tokens.
fn emit_block_fast(
    bw: &mut BitWriter<'_>,
    tokens: &[u32],
    raw: &[u8],
    lit_counts: &mut [u32; 286],
    dist_counts: &[u32; 30],
    last: bool,
) -> u64 {
    lit_counts[END] = 1;
    let mut fixed_bits = 3u64;
    for (sym, &count) in lit_counts.iter().enumerate() {
        if count > 0 {
            let extra = if sym > END {
                u64::from(LENGTH_EXTRA[sym - END - 1])
            } else {
                0
            };
            fixed_bits += u64::from(count) * (u64::from(FIXED_LIT_LEN[sym]) + extra);
        }
    }
    for (sym, &count) in dist_counts.iter().enumerate() {
        if count > 0 {
            fixed_bits += u64::from(count) * (5 + u64::from(DISTANCE_EXTRA[sym]));
        }
    }
    let stored_bits = if raw.len() <= 65_535 {
        3 + u64::from((bw.pad_bits() + 5) & 7) + 32 + 8 * raw.len() as u64
    } else {
        u64::MAX
    };

    let mut lit_len = [0u8; 286];
    let mut dist_len = [0u8; 30];
    let mut cl_len = [0u8; 19];
    let mut rle_buf = [(0u8, 0u8, 0u8); 316];
    let mut rle_len = 0usize;
    let mut hlit = 257usize;
    let mut hdist = 1usize;
    let mut hclen = 4usize;
    let mut dyn_bits = u64::MAX;

    if tokens.len() >= 24 {
        let no_dists = dist_counts.iter().all(|&c| c == 0);
        fast_code_lengths(lit_counts, MAX_LENGTH, &mut lit_len);
        fast_code_lengths(dist_counts, MAX_LENGTH, &mut dist_len);
        if no_dists {
            dist_len[0] = 1;
        }
        (dyn_bits, hlit, hdist, hclen, rle_len) = eval_deflate_dyn_bits(
            lit_counts,
            dist_counts,
            &lit_len,
            &dist_len,
            &mut rle_buf,
            &mut cl_len,
        );

        let mut sm_lit = [0u32; 286];
        let mut sm_dist = [0u32; 30];
        smooth_rle_deflate(lit_counts, &mut sm_lit);
        smooth_rle_deflate(dist_counts, &mut sm_dist);
        let mut lit_len1 = [0u8; 286];
        let mut dist_len1 = [0u8; 30];
        fast_code_lengths(&sm_lit, MAX_LENGTH, &mut lit_len1);
        fast_code_lengths(&sm_dist, MAX_LENGTH, &mut dist_len1);
        if no_dists {
            dist_len1[0] = 1;
        }
        let mut cl1 = [0u8; 19];
        let mut rle1 = [(0u8, 0u8, 0u8); 316];
        let (b1, hl1, hd1, hc1, rl1) = eval_deflate_dyn_bits(
            lit_counts,
            dist_counts,
            &lit_len1,
            &dist_len1,
            &mut rle1,
            &mut cl1,
        );
        if b1 < dyn_bits {
            dyn_bits = b1;
            hlit = hl1;
            hdist = hd1;
            hclen = hc1;
            rle_len = rl1;
            lit_len = lit_len1;
            dist_len = dist_len1;
            cl_len = cl1;
            rle_buf = rle1;
        }
    }

    if stored_bits <= fixed_bits && stored_bits <= dyn_bits {
        bw.bits(u32::from(last), 1);
        bw.bits(0, 2);
        bw.align();
        let n = raw.len() as u16;
        bw.write_bytes(&n.to_le_bytes());
        bw.write_bytes(&(!n).to_le_bytes());
        bw.write_bytes(raw);
        return 0;
    }

    bw.bits(u32::from(last), 1);
    let mut dyn_lit_packed = [0u32; 288];
    let mut dyn_dist_packed = [0u32; 32];
    let (lit_packed, dist_packed, payload_bits): (&[u32], &[u32], u64) = if fixed_bits <= dyn_bits {
        bw.bits(1, 2);
        (&FIXED_LIT_PACKED, &FIXED_DIST_PACKED, fixed_bits)
    } else {
        bw.bits(2, 2);
        bw.bits((hlit - 257) as u32, 5);
        bw.bits((hdist - 1) as u32, 5);
        bw.bits((hclen - 4) as u32, 4);
        for &sym in &CODE_LENGTH_ORDER[..hclen] {
            bw.bits(u32::from(cl_len[sym]), 3);
        }
        let mut cl_codes = [0u16; 19];
        canonical_codes(&cl_len, &mut cl_codes);
        for &(sym, extra, eb) in &rle_buf[..rle_len] {
            let s = usize::from(sym);
            bw.bits(
                u32::from(cl_codes[s]) | (u32::from(extra) << cl_len[s]),
                u32::from(cl_len[s]) + u32::from(eb),
            );
        }
        let mut lit_codes = [0u16; 286];
        let mut dist_codes = [0u16; 30];
        canonical_codes(&lit_len[..hlit], &mut lit_codes[..hlit]);
        canonical_codes(&dist_len[..hdist], &mut dist_codes[..hdist]);
        for i in 0..hlit {
            dyn_lit_packed[i] = (u32::from(lit_len[i]) << 16) | u32::from(lit_codes[i]);
        }
        for i in 0..hdist {
            dyn_dist_packed[i] = (u32::from(dist_len[i]) << 16) | u32::from(dist_codes[i]);
        }
        (&dyn_lit_packed[..hlit], &dyn_dist_packed[..hdist], dyn_bits)
    };

    let mut fw = bw.fast((payload_bits as usize / 8) + 64);
    fw.ensure();
    fw.flush();
    for &tok in tokens {
        fw.ensure();
        if tok & MATCH_BIT == 0 {
            let p = lit_packed[tok as usize];
            fw.buf |= u64::from(p & 0xffff) << fw.bits;
            fw.bits += p >> 16;
            fw.flush();
        } else {
            let length = ((tok >> 16) & 0xff) as usize + 3;
            let dist = (tok & 0x7fff) as usize + 1;
            let lsym = usize::from(LENGTH_SYM[length]);
            let lp = lit_packed[END + 1 + lsym];
            let lbits = lp >> 16;
            let lextra = (length - usize::from(LENGTH_BASE[lsym])) as u64;
            fw.buf |= (u64::from(lp & 0xffff) | (lextra << lbits)) << fw.bits;
            fw.bits += lbits + u32::from(LENGTH_EXTRA[lsym]);
            let dsym = dist_sym(dist);
            let dp = dist_packed[dsym];
            let dbits = dp >> 16;
            let dextra = (dist - usize::from(DISTANCE_BASE[dsym])) as u64;
            fw.buf |= (u64::from(dp & 0xffff) | (dextra << dbits)) << fw.bits;
            fw.bits += dbits + u32::from(DISTANCE_EXTRA[dsym]);
            fw.flush();
        }
    }
    fw.ensure();
    let ep = lit_packed[END];
    fw.buf |= u64::from(ep & 0xffff) << fw.bits;
    fw.bits += ep >> 16;
    fw.flush();
    fw.finish();
    1
}

/// Encodes `lengths` into RFC 1951 section 3.2.7 `(symbol, extra, extra_bits)`
/// triples in `out`, returning the number of triples written. O(n) for n
/// lengths.
fn encode_length_symbols(lengths: &[u8], out: &mut [(u8, u8, u8)]) -> usize {
    let mut n = 0usize;
    let mut i = 0usize;
    while i < lengths.len() {
        let len = lengths[i];
        let mut run = 1usize;
        while i + run < lengths.len() && lengths[i + run] == len {
            run += 1;
        }
        i += run;
        let mut left = run;
        if len > 0 {
            out[n] = (len, 0, 0);
            n += 1;
            left -= 1;
        }
        while left > 0 {
            let (sym, least, bits) = match (len, left) {
                (_, ..3) => (len, 1, 0),
                (0, 11..) => (18, 11, 7),
                (0, _) => (17, 3, 3),
                _ => (16, 3, 2),
            };
            let part = left.min(least + (1 << bits) - 1);
            out[n] = (sym, (part - least) as u8, bits);
            n += 1;
            left -= part;
        }
    }
    n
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
            let mut inflate = Inflate::zlib(&stream, Limits::font(stream.len()).work);
            let end = inflate.decompress(&mut read, 0).unwrap();
            assert!(inflate.done());
            assert!(read[..end] == data, "{} bytes", data.len());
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
        let mut buf = [(0u8, 0u8, 0u8); 64];
        let n = encode_length_symbols(&lengths, &mut buf);
        assert_eq!(&buf[..n], &expected);
    }

    #[test]
    fn round_trips_incompressible_block_boundary_sizes() {
        for &n in &[SUPER_BLOCK, SUPER_BLOCK * 2, SUPER_BLOCK * 3] {
            let data = random(n as u32 + 7, 256, n);
            let zlib = to_zlib(&data);
            let mut read = vec![0; n + 1];
            let mut inflate = Inflate::zlib(&zlib, Limits::font(zlib.len()).work);
            let end = inflate.decompress(&mut read, 0).unwrap();
            assert!(inflate.done(), "incomplete at {n}");
            assert_eq!(read[..end], data, "failed at incompressible length {n}");
        }
    }
}
