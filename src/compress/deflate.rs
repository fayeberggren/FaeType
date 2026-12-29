//! The DEFLATE encoder (RFC 1951), in a zlib stream (RFC 1950).
//!
//! Uses a compact epoch-indexed 4-byte hash chain plus a direct 3-byte hash
//! table with distance-aware lazy matching, writing blocks directly into the
//! caller's output buffer with stack-allocated canonical Huffman codes.

use super::bits::BitWriter;
use super::checksum::adler32;
use super::entropy::{add, price};
use super::huffman::{MAX_LENGTH, canonical_codes, fast_code_lengths};
use super::inflate::{
    CODE_LENGTH_ORDER, DISTANCE_BASE, DISTANCE_EXTRA, LENGTH_BASE, LENGTH_EXTRA, WINDOW,
};

/// Maximum tokens buffered in one DEFLATE block (16.384 tokens = 64 KiB).
const BLOCK_TOKENS: usize = 16_384;

/// Check whether to start a new block every `SPLIT_PIECE` tokens.
const SPLIT_PIECE: usize = 4_096;

/// Maximum chain links inspected per position.
const MAX_CHAIN: usize = 16;

/// Chain links inspected during 1-step lazy lookahead.
const LAZY_CHAIN: usize = 8;

/// Stop chain search once a match reaches at least this length.
const NICE_LEN: usize = 48;

/// Skip lazy lookahead when the current match is at least this long.
const LAZY_MAX: usize = 20;

/// Insert every position of a match up to this length; longer matches insert
/// only boundary positions.
const INSERT_LIMIT: usize = 24;

/// Maximum distance for a 3-byte match from `head3`.
const MAX_DIST_3: usize = 1024;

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

/// Reusable DEFLATE compressor state. Uses an epoch counter so compressing
/// successive tables (as in WOFF) needs no hash-table clearing between calls.
pub(crate) struct Deflate {
    head4: Vec<u32>,
    head3: Vec<u32>,
    prev4: Vec<u16>,
    tokens: Vec<u32>,
    hash4_shift: u32,
    hash3_shift: u32,
    win_mask: usize,
    base: u32,
}

impl Deflate {
    /// Allocates compressor state sized for inputs up to `max_len` bytes.
    /// O(min(max_len, 32 KiB)).
    pub(crate) fn new(max_len: usize) -> Self {
        let hash4_bits = if max_len <= 1024 {
            10
        } else if max_len <= 4096 {
            12
        } else if max_len <= 262_144 {
            14
        } else {
            15
        };
        let hash3_bits = if max_len <= 4096 { 10 } else { 12 };
        let win_size = max_len.clamp(64, WINDOW).next_power_of_two().min(WINDOW);
        let tok_cap = max_len.min(BLOCK_TOKENS);
        Deflate {
            head4: vec![0; 1 << hash4_bits],
            head3: vec![0; 1 << hash3_bits],
            prev4: vec![0; win_size],
            tokens: Vec::with_capacity(tok_cap),
            hash4_shift: 32 - hash4_bits,
            hash3_shift: 32 - hash3_bits,
            win_mask: win_size - 1,
            base: 1,
        }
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
            emit_block(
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

    /// Compresses non-empty `data` (`len >= 16`) as raw DEFLATE blocks into
    /// `bw`, returning the number of Huffman-coded blocks emitted. O(n) for n
    /// bytes.
    fn compress_deflate(&mut self, data: &[u8], bw: &mut BitWriter<'_>) -> u64 {
        let len = data.len();
        if u64::from(self.base) + len as u64 + 2 >= u64::from(u32::MAX) {
            self.head4.fill(0);
            self.head3.fill(0);
            self.base = 1;
        }
        let base = self.base;
        self.base = base.wrapping_add(len as u32 + 1);

        let hash4_shift = self.hash4_shift;
        let hash3_shift = self.hash3_shift;
        let win_mask = self.win_mask;
        let max_dist = WINDOW.min(win_mask + 1);

        self.tokens.clear();
        let mut block_lits = [0u32; 286];
        let mut block_dists = [0u32; 30];
        let mut piece_lits = [0u32; 286];
        let mut piece_dists = [0u32; 30];
        let mut block_start = 0usize;
        let mut piece_tok_start = 0usize;
        let mut piece_byte_start = 0usize;
        let mut blocks_emitted = 0u64;
        let mut wrote_final = false;

        let mut at = 0usize;
        let limit4 = len.saturating_sub(3);
        let mut prev_match: Option<(usize, usize)> = None;
        let mut misses = 0u32;
        let ptr = data.as_ptr();

        while at < len {
            let (cur_len, cur_dist) = if at < limit4 {
                let is_lazy = prev_match.is_some();
                let chain = if is_lazy {
                    LAZY_CHAIN
                } else if misses >= 64 {
                    6
                } else {
                    MAX_CHAIN
                };
                self.find_match(
                    data,
                    at,
                    base,
                    hash4_shift,
                    hash3_shift,
                    win_mask,
                    max_dist,
                    chain,
                    !is_lazy,
                )
            } else {
                (0, 0)
            };

            let mut committed: Option<(usize, usize, usize)> = None;
            if let Some((plen, pdist)) = prev_match {
                let lazy_wins = cur_len >= plen + 2
                    || (cur_len == plen + 1
                        && (cur_dist <= 2048 || cur_dist <= (pdist << 2) || plen == 3));
                if lazy_wins {
                    let lit = data[at - 1];
                    self.tokens.push(u32::from(lit));
                    piece_lits[usize::from(lit)] += 1;
                    if cur_len >= LAZY_MAX || at + 1 >= limit4 {
                        prev_match = None;
                        committed = Some((at, cur_len, cur_dist));
                    } else {
                        prev_match = Some((cur_len, cur_dist));
                        at += 1;
                    }
                } else {
                    prev_match = None;
                    committed = Some((at - 1, plen, pdist));
                }
            } else if cur_len >= 3 {
                misses = 0;
                if cur_len >= LAZY_MAX || at + 1 >= limit4 {
                    committed = Some((at, cur_len, cur_dist));
                } else {
                    prev_match = Some((cur_len, cur_dist));
                    at += 1;
                }
            } else {
                misses = misses.saturating_add(1);
                let lit = data[at];
                self.tokens.push(u32::from(lit));
                piece_lits[usize::from(lit)] += 1;
                at += 1;
            }

            if let Some((mstart, mlen, mdist)) = committed {
                let already_inserted_to = at + 1;
                let mut pos = mstart;
                let mut cur_m = mlen;
                loop {
                    self.tokens
                        .push(MATCH_BIT | (((cur_m - 3) as u32) << 16) | (mdist - 1) as u32);
                    piece_lits[END + 1 + usize::from(LENGTH_SYM[cur_m])] += 1;
                    piece_dists[dist_sym(mdist)] += 1;
                    pos += cur_m;
                    if cur_m == 258 && pos + 3 <= len {
                        let avail = (len - pos).min(258);
                        // SAFETY: `pos - mdist >= 0` and `pos + avail <= len`.
                        let ext =
                            unsafe { common_unchecked(ptr.add(pos - mdist), ptr.add(pos), avail) };
                        if ext >= 3 {
                            cur_m = ext;
                            continue;
                        }
                    }
                    break;
                }
                let ins_start = (mstart + 1).max(already_inserted_to);
                if pos > ins_start {
                    self.insert_skipped(
                        data,
                        ins_start,
                        pos - ins_start,
                        limit4,
                        base,
                        hash4_shift,
                        win_mask,
                    );
                }
                at = pos;
            }

            if prev_match.is_none() && self.tokens.len() - piece_tok_start >= SPLIT_PIECE {
                if piece_tok_start > 0 {
                    let mut both_lits = block_lits;
                    let mut both_dists = block_dists;
                    add(&mut both_lits, &piece_lits);
                    add(&mut both_dists, &piece_dists);
                    let combined = price(&both_lits) + price(&both_dists);
                    let separate = price(&block_lits)
                        + price(&block_dists)
                        + price(&piece_lits)
                        + price(&piece_dists);
                    if combined > separate {
                        blocks_emitted += emit_block(
                            bw,
                            &self.tokens[..piece_tok_start],
                            &data[block_start..piece_byte_start],
                            &mut block_lits,
                            &block_dists,
                            false,
                        );
                        self.tokens.drain(..piece_tok_start);
                        block_lits = piece_lits;
                        block_dists = piece_dists;
                        piece_lits.fill(0);
                        piece_dists.fill(0);
                        block_start = piece_byte_start;
                        piece_tok_start = self.tokens.len();
                        piece_byte_start = at;
                    } else {
                        block_lits = both_lits;
                        block_dists = both_dists;
                        piece_lits.fill(0);
                        piece_dists.fill(0);
                        piece_tok_start = self.tokens.len();
                        piece_byte_start = at;
                    }
                } else {
                    block_lits = piece_lits;
                    block_dists = piece_dists;
                    piece_lits.fill(0);
                    piece_dists.fill(0);
                    piece_tok_start = self.tokens.len();
                    piece_byte_start = at;
                }
                if self.tokens.len() >= BLOCK_TOKENS {
                    let last = at == len;
                    blocks_emitted += emit_block(
                        bw,
                        &self.tokens,
                        &data[block_start..at],
                        &mut block_lits,
                        &block_dists,
                        last,
                    );
                    wrote_final = last;
                    self.tokens.clear();
                    block_lits.fill(0);
                    block_dists.fill(0);
                    block_start = at;
                    piece_tok_start = 0;
                    piece_byte_start = at;
                }
            }
        }

        if let Some((plen, pdist)) = prev_match {
            self.tokens
                .push(MATCH_BIT | (((plen - 3) as u32) << 16) | (pdist - 1) as u32);
            piece_lits[END + 1 + usize::from(LENGTH_SYM[plen])] += 1;
            piece_dists[dist_sym(pdist)] += 1;
        }

        if !wrote_final {
            add(&mut block_lits, &piece_lits);
            add(&mut block_dists, &piece_dists);
            blocks_emitted += emit_block(
                bw,
                &self.tokens,
                &data[block_start..len],
                &mut block_lits,
                &block_dists,
                true,
            );
        }
        blocks_emitted
    }

    /// Inserts position `at` (`at + 4 <= data.len()`) into `head4`/`prev4` and
    /// `head3`, and searches for the best match at `at` up to `chain_limit`
    /// links. O(chain_limit).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn find_match(
        &mut self,
        data: &[u8],
        at: usize,
        base: u32,
        hash4_shift: u32,
        hash3_shift: u32,
        win_mask: usize,
        max_dist: usize,
        chain_limit: usize,
        probe3: bool,
    ) -> (usize, usize) {
        debug_assert!(at + 4 <= data.len());
        let ptr = data.as_ptr();
        // SAFETY: `at + 4 <= data.len()`.
        let cur4 = unsafe { read_u32_unchecked(ptr, at) };
        let epoch_at = base + at as u32;

        // 3-byte direct hash probe for nearby 3-byte matches (skipped during
        // lazy lookahead or incompressible stretches where a 3-byte match
        // cannot win).
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if probe3 {
            let h3 = hash3(cur4, hash3_shift);
            // SAFETY: `hash3` masks into `self.head3.len()`.
            let prev3 = unsafe { *self.head3.get_unchecked(h3) };
            // SAFETY: `hash3` masks into `self.head3.len()`.
            unsafe { *self.head3.get_unchecked_mut(h3) = epoch_at };
            if prev3 >= base {
                let d3 = (epoch_at - prev3) as usize;
                if d3 <= MAX_DIST_3 && d3 <= max_dist {
                    // SAFETY: `at >= d3` and `at - d3 + 4 <= data.len()`.
                    let v3 = unsafe { read_u32_unchecked(ptr, at - d3) };
                    if ((v3 ^ cur4) & 0x00ff_ffff) == 0 {
                        best_len = 3;
                        best_dist = d3;
                    }
                }
            }
        }

        // 4-byte hash chain insert & search.
        let h4 = hash4(cur4, hash4_shift);
        // SAFETY: `hash4` masks into `self.head4.len()`.
        let prev_epoch = unsafe { *self.head4.get_unchecked(h4) };
        // SAFETY: `hash4` masks into `self.head4.len()`.
        unsafe { *self.head4.get_unchecked_mut(h4) = epoch_at };
        let first_delta = epoch_at.wrapping_sub(prev_epoch) as usize;
        // SAFETY: `at & win_mask < self.prev4.len()`.
        unsafe {
            *self.prev4.get_unchecked_mut(at & win_mask) =
                if prev_epoch >= base && first_delta <= max_dist {
                    first_delta as u16
                } else {
                    0
                };
        }

        if prev_epoch < base || first_delta > max_dist {
            return (best_len, best_dist);
        }

        let max_len = (data.len() - at).min(258);
        let mut cand_epoch = prev_epoch;
        let mut dist = first_delta;
        let mut remaining = chain_limit;
        let prev4 = self.prev4.as_ptr();

        // Phase 1: find first 4+ byte match (compare `cur4` directly).
        while remaining > 0 {
            remaining -= 1;
            let cand = at - dist;
            // SAFETY: `cand < at` and `cand + max_len <= data.len()`.
            if unsafe { read_u32_unchecked(ptr, cand) } == cur4 {
                // SAFETY: `cand + max_len <= data.len()` and `at + max_len <= data.len()`.
                let len = 4 + unsafe {
                    common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_len - 4)
                };
                if best_dist == 0 || len > 4 || dist <= 2048 || dist <= (best_dist << 3) {
                    best_len = len;
                    best_dist = dist;
                    if best_len >= NICE_LEN || best_len == max_len {
                        return (best_len, best_dist);
                    }
                    // SAFETY: `cand & win_mask < self.prev4.len()`.
                    let step = unsafe { usize::from(*prev4.add(cand & win_mask)) };
                    if step == 0 || dist + step > max_dist {
                        return (best_len, best_dist);
                    }
                    cand_epoch -= step as u32;
                    if cand_epoch < base {
                        return (best_len, best_dist);
                    }
                    dist += step;
                    break;
                }
            }
            // SAFETY: `cand & win_mask < self.prev4.len()`.
            let step = unsafe { usize::from(*prev4.add(cand & win_mask)) };
            if step == 0 || dist + step > max_dist {
                return (best_len, best_dist);
            }
            cand_epoch -= step as u32;
            if cand_epoch < base {
                return (best_len, best_dist);
            }
            dist += step;
        }

        if best_len < 4 {
            return (best_len, best_dist);
        }

        // Phase 2: already have a >= 4 byte match; reject with 2-byte tail sentinel.
        let mut check_off = best_len - 1;
        // SAFETY: `at + check_off + 2 <= at + max_len <= data.len()`.
        let mut check_u16 = unsafe { read_u16_unchecked(ptr, at + check_off) };
        if best_len >= 16 && remaining > 6 {
            remaining = 6;
        }
        while remaining > 0 {
            remaining -= 1;
            let cand = at - dist;
            // SAFETY: `cand + check_off + 2 <= cand + max_len <= data.len()`.
            if unsafe { read_u16_unchecked(ptr, cand + check_off) } == check_u16
                // SAFETY: `cand + 4 <= cand + max_len <= data.len()`.
                && unsafe { read_u32_unchecked(ptr, cand) } == cur4
            {
                // SAFETY: `cand + max_len <= data.len()` and `at + max_len <= data.len()`.
                let len = 4 + unsafe {
                    common_unchecked(ptr.add(cand + 4), ptr.add(at + 4), max_len - 4)
                };
                let better = len > best_len + 1
                    || (len == best_len + 1 && (dist <= 2048 || dist <= (best_dist << 3)));
                if better {
                    best_len = len;
                    best_dist = dist;
                    if best_len >= NICE_LEN || best_len == max_len {
                        break;
                    }
                    check_off = best_len - 1;
                    // SAFETY: `at + check_off + 2 <= at + max_len <= data.len()`.
                    check_u16 = unsafe { read_u16_unchecked(ptr, at + check_off) };
                    if best_len >= 16 && remaining > 4 {
                        remaining = 4;
                    }
                }
            }
            // SAFETY: `cand & win_mask < self.prev4.len()`.
            let step = unsafe { usize::from(*prev4.add(cand & win_mask)) };
            if step == 0 || dist + step > max_dist {
                break;
            }
            cand_epoch -= step as u32;
            if cand_epoch < base {
                break;
            }
            dist += step;
        }

        (best_len, best_dist)
    }

    /// Inserts intermediate positions covered by an accepted match into `head4`
    /// and `prev4`. O(min(count, INSERT_LIMIT)).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn insert_skipped(
        &mut self,
        data: &[u8],
        start: usize,
        count: usize,
        limit4: usize,
        base: u32,
        hash4_shift: u32,
        win_mask: usize,
    ) {
        let end = (start + count).min(limit4);
        if start >= end {
            return;
        }
        let max_dist = WINDOW.min(win_mask + 1);
        let ptr = data.as_ptr();
        let insert_one = |pos: usize, head4: &mut [u32], prev4: &mut [u16]| {
            // SAFETY: `pos < limit4`, so `pos + 4 <= data.len()`.
            let v = unsafe { read_u32_unchecked(ptr, pos) };
            let epoch = base + pos as u32;
            let h4 = hash4(v, hash4_shift);
            // SAFETY: `h4 < head4.len()` and `pos & win_mask < prev4.len()`.
            unsafe {
                let prev = *head4.get_unchecked(h4);
                *head4.get_unchecked_mut(h4) = epoch;
                let d = epoch.wrapping_sub(prev) as usize;
                *prev4.get_unchecked_mut(pos & win_mask) = if prev >= base && d <= max_dist {
                    d as u16
                } else {
                    0
                };
            }
        };
        if end - start <= INSERT_LIMIT {
            for pos in start..end {
                insert_one(pos, &mut self.head4, &mut self.prev4);
            }
        } else {
            for pos in start..(start + 3).min(end) {
                insert_one(pos, &mut self.head4, &mut self.prev4);
            }
            for pos in end.saturating_sub(2)..end {
                insert_one(pos, &mut self.head4, &mut self.prev4);
            }
        }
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

/// Emits one DEFLATE block (choosing the smallest of stored, fixed, or dynamic
/// Huffman coding) into `bw`, returning `1` if a Huffman block was written or
/// `0` for a stored block. O(t) for t tokens.
fn emit_block(
    bw: &mut BitWriter<'_>,
    tokens: &[u32],
    raw: &[u8],
    lit_counts: &mut [u32; 286],
    dist_counts: &[u32; 30],
    last: bool,
) -> u64 {
    lit_counts[END] = 1;

    // Cost of fixed Huffman coding (including the 3-bit block header).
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

    // Cost of stored block if `raw` fits in one 65.535-byte stored block.
    let stored_bits = if raw.len() <= 65_535 {
        let pad_after_header = (bw.pad_bits() + 5) & 7;
        3 + u64::from(pad_after_header) + 32 + 8 * raw.len() as u64
    } else {
        u64::MAX
    };

    // For tiny blocks (< 24 tokens), fixed/stored coding beats a dynamic header.
    let try_dynamic = tokens.len() >= 24;
    let mut lit_len = [0u8; 286];
    let mut dist_len = [0u8; 30];
    let mut cl_len = [0u8; 19];
    let mut rle_buf = [(0u8, 0u8, 0u8); 286 + 30];
    let mut rle_len = 0usize;
    let mut hlit = 257usize;
    let mut hdist = 1usize;
    let mut hclen = 4usize;
    let mut dyn_bits = u64::MAX;

    if try_dynamic {
        fast_code_lengths(lit_counts, MAX_LENGTH, &mut lit_len);
        fast_code_lengths(dist_counts, MAX_LENGTH, &mut dist_len);
        if dist_counts.iter().all(|&c| c == 0) {
            dist_len[0] = 1;
        }
        hlit = lit_len
            .iter()
            .rposition(|&l| l > 0)
            .map_or(257, |p| (p + 1).max(257));
        hdist = dist_len.iter().rposition(|&l| l > 0).map_or(1, |p| p + 1);

        let mut combined = [0u8; 286 + 30];
        combined[..hlit].copy_from_slice(&lit_len[..hlit]);
        combined[hlit..hlit + hdist].copy_from_slice(&dist_len[..hdist]);

        rle_len = encode_length_symbols(&combined[..hlit + hdist], &mut rle_buf);
        let rle = &rle_buf[..rle_len];

        let mut cl_counts = [0u32; 19];
        for &(sym, _, _) in rle {
            cl_counts[usize::from(sym)] += 1;
        }
        fast_code_lengths(&cl_counts, 7, &mut cl_len);
        if cl_len.iter().filter(|&&l| l > 0).count() == 1 {
            let other = usize::from(cl_len[0] > 0);
            cl_len[other] = 1;
        }
        hclen = CODE_LENGTH_ORDER
            .iter()
            .rposition(|&sym| cl_len[sym] > 0)
            .map_or(4, |p| (p + 1).max(4));

        dyn_bits = 3 + 5 + 5 + 4 + 3 * hclen as u64;
        for &(sym, _, extra_bits) in rle {
            dyn_bits += u64::from(cl_len[usize::from(sym)]) + u64::from(extra_bits);
        }
        for (sym, &count) in lit_counts[..hlit].iter().enumerate() {
            if count > 0 {
                let extra = if sym > END {
                    u64::from(LENGTH_EXTRA[sym - END - 1])
                } else {
                    0
                };
                dyn_bits += u64::from(count) * (u64::from(lit_len[sym]) + extra);
            }
        }
        for (sym, &count) in dist_counts[..hdist].iter().enumerate() {
            if count > 0 {
                dyn_bits +=
                    u64::from(count) * (u64::from(dist_len[sym]) + u64::from(DISTANCE_EXTRA[sym]));
            }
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
        for &(sym, extra, extra_bits) in &rle_buf[..rle_len] {
            let s = usize::from(sym);
            let combined_val = u32::from(cl_codes[s]) | (u32::from(extra) << cl_len[s]);
            bw.bits(combined_val, u32::from(cl_len[s]) + u32::from(extra_bits));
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

    // Reserve worst-case bytes for the token stream so the hot emission loop
    // writes 32-bit words directly into spare capacity without Vec checks.
    let reserve = (payload_bits as usize / 8) + 32;
    bw.bytes.reserve(reserve);
    let mut buf = bw.buffer;
    let mut bits = bw.count;
    // SAFETY: `reserve` bytes are available starting at `bw.bytes.len()`.
    let mut dst = unsafe { bw.bytes.as_mut_ptr().add(bw.bytes.len()) };

    for &tok in tokens {
        if tok & MATCH_BIT == 0 {
            // SAFETY: literal byte `tok < 256 < lit_packed.len()`.
            let p = unsafe { *lit_packed.get_unchecked(tok as usize) };
            buf |= u64::from(p & 0xffff) << bits;
            bits += p >> 16;
        } else {
            let length = ((tok >> 16) & 0xff) as usize + 3;
            let dist = (tok & 0x7fff) as usize + 1;
            // SAFETY: `length <= 258` lies within `LENGTH_SYM`.
            let lsym = unsafe { usize::from(*LENGTH_SYM.get_unchecked(length)) };
            // SAFETY: `END + 1 + lsym < lit_packed.len()`.
            let lp = unsafe { *lit_packed.get_unchecked(END + 1 + lsym) };
            let lbits = lp >> 16;
            let lextra = (length - usize::from(LENGTH_BASE[lsym])) as u64;
            buf |= (u64::from(lp & 0xffff) | (lextra << lbits)) << bits;
            bits += lbits + u32::from(LENGTH_EXTRA[lsym]);
            if bits >= 32 {
                // SAFETY: reserved spare capacity covers every 4-byte flush.
                unsafe {
                    dst.cast::<u32>().write_unaligned((buf as u32).to_le());
                    dst = dst.add(4);
                }
                buf >>= 32;
                bits -= 32;
            }
            let dsym = dist_sym(dist);
            // SAFETY: `dsym < dist_packed.len()`.
            let dp = unsafe { *dist_packed.get_unchecked(dsym) };
            let dbits = dp >> 16;
            let dextra = (dist - usize::from(DISTANCE_BASE[dsym])) as u64;
            buf |= (u64::from(dp & 0xffff) | (dextra << dbits)) << bits;
            bits += dbits + u32::from(DISTANCE_EXTRA[dsym]);
        }
        if bits >= 32 {
            // SAFETY: reserved spare capacity covers every 4-byte flush.
            unsafe {
                dst.cast::<u32>().write_unaligned((buf as u32).to_le());
                dst = dst.add(4);
            }
            buf >>= 32;
            bits -= 32;
        }
    }
    let ep = lit_packed[END];
    buf |= u64::from(ep & 0xffff) << bits;
    bits += ep >> 16;
    if bits >= 32 {
        // SAFETY: reserved spare capacity covers the end-of-block flush.
        unsafe {
            dst.cast::<u32>().write_unaligned((buf as u32).to_le());
            dst = dst.add(4);
        }
        buf >>= 32;
        bits -= 32;
    }
    // SAFETY: `dst` stayed within `bw.bytes.as_ptr()..bw.bytes.as_ptr().add(cap)`.
    let new_len = unsafe { dst.offset_from(bw.bytes.as_ptr()) as usize };
    debug_assert!(new_len <= bw.bytes.capacity());
    // SAFETY: every byte up to `new_len` was written above and `new_len <= capacity`.
    unsafe { bw.bytes.set_len(new_len) };
    bw.buffer = buf;
    bw.count = bits;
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
        for &n in &[BLOCK_TOKENS, BLOCK_TOKENS * 2, BLOCK_TOKENS * 3] {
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
