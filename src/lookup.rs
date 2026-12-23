//! Lookup for the in-memory caches (the atlas and the shaping cache): a
//! seeded hash, and a table that holds each entry within a bounded probe
//! of its home. Standard maps elsewhere in the crate take the hash alone
//! ([`Seed`] as a `BuildHasher`).
//!
//! The caches' keys come from untrusted text and fonts, so their lookups
//! stay correct and bounded whatever the keys' hashes are:
//!
//! - A table finds an entry by its hash and the caller's comparison of the
//!   full key, so a collision is a miss, never another key's entry.
//! - An entry lies at most [`PROBES`] − 1 buckets past its home, so a
//!   lookup compares at most [`PROBES`] keys however many share a hash.
//!   Where an insertion would carry an entry further, the entry of the same
//!   home that the window's last bucket holds is dropped, which the caches
//!   treat as evicted: keys that collide cost misses, their own and, while
//!   their window is full, those of keys whose homes lie in it, never
//!   longer lookups.
//! - A table doubles only when it would pass half full, so past its first
//!   16 buckets it holds at most four per entry it has held at once,
//!   colliding or not.
//! - Each table's seed comes from the standard library's `RandomState`, so
//!   which keys share a home differs between tables and processes and
//!   cannot be chosen without the seed. Only a key part hashed without it, a
//!   path's points, a face instance's coordinates, or bytes taken through
//!   CRC-32C or NEON ([`Mix::bytes`]), can be made to collide; then only the
//!   probe bound limits it. A standard map has no such bound, so it takes
//!   bytes through seeded folds ([`Mix::fold_bytes`]). No hash leaves the
//!   process, so each CPU may take bytes its own way.
//!
//! A caller compares a key's bytes with [`same_bytes`].

use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};

/// The buckets past its home an entry may lie, plus one: the most keys a
/// lookup compares. At a load of at most a half, Robin Hood placement
/// leaves random hashes a few buckets from home, 200.000 of them all under
/// 8 (`random_hashes_lie_near_their_homes`), so a window fills, and drops
/// an entry, almost only near keys that collide.
pub const PROBES: usize = 16;

/// The 128-bit product of `a` and `b`, its halves xored, so that the
/// product's high half carries the inputs' high bits into the low bits a
/// 64-bit product would leave them out of.
fn fold(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    product as u64 ^ (product >> 64) as u64
}

/// `state` folded once more, by the odd constant nearest 2⁶⁴ over the
/// golden ratio, so that every bit of it moves the low bits a table's
/// homes are taken from: a fold of keys that differ in a few bits leaves
/// those bits close to an arithmetic progression xored with a slowly
/// growing one, which crowds homes (`structured_words_spread_under_every_seed`).
/// O(1).
fn spread(state: u64) -> u64 {
    fold(state, 0x9E37_79B9_7F4A_7C15)
}

/// `bytes`, eight, little-endian.
fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("eight bytes"))
}

/// `rest`, at most 15 bytes, as two words that tell apart every `rest` of
/// its length: the first and last eight bytes, overlapping, of 8 or more,
/// and as one word ([`short`]) of fewer. O(1).
fn tail(rest: &[u8]) -> [u64; 2] {
    let n = rest.len();
    if n >= 8 {
        [word(&rest[..8]), word(&rest[n - 8..])]
    } else {
        [short(rest), 0]
    }
}

/// At most 8 `bytes` as a word, alike only for alike bytes of one length:
/// the first and last four, overlapping, of 4 to 8, and of 1 to 3, the
/// first, middle, and last. O(1).
fn short(bytes: &[u8]) -> u64 {
    let n = bytes.len();
    let half = |at: usize| {
        u64::from(u32::from_le_bytes(
            bytes[at..at + 4].try_into().expect("four bytes"),
        ))
    };
    if n >= 4 {
        half(0) | half(n - 4) << 32
    } else if n > 0 {
        let byte = |at: usize| u64::from(bytes[at]);
        byte(0) | byte(n / 2) << 8 | byte(n - 1) << 16
    } else {
        0
    }
}

/// The CRC-32C of `bytes` read as words, eight bytes each, through SSE4.2's
/// CRC32 instruction: of 64 bytes or more, 64 a step, the last step
/// overlapping the one before when their length is not a multiple of 64,
/// so that a step's own instructions are few and a tail costs at most one
/// step; of 8 to 63, a word a step, the last word overlapping the one
/// before when their length is not a multiple of 8; and of fewer than 8,
/// one word ([`short`]). With the length, the words tell every byte apart,
/// eight bytes an instruction, under half a fold's instructions per byte.
/// CRC is linear, so an adversary can make texts collide whatever the
/// seed; the table's bound on probes makes that cost them misses, as for
/// any key part that holds a fixed-seed hash. O(n) for n bytes.
#[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
#[target_feature(enable = "sse4.2")]
fn crc32c(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::_mm_crc32_u64 as crc;
    let n = bytes.len();
    let step = |mut state, step: &[u8]| {
        for at in (0..64).step_by(8) {
            state = crc(state, word(&step[at..at + 8]));
        }
        state
    };
    let mut state = 0;
    if n >= 64 {
        let mut steps = bytes.chunks_exact(64);
        for chunk in &mut steps {
            state = step(state, chunk);
        }
        if !steps.remainder().is_empty() {
            state = step(state, &bytes[n - 64..]);
        }
    } else if n >= 8 {
        let mut words = bytes.chunks_exact(8);
        for chunk in &mut words {
            state = crc(state, word(chunk));
        }
        if !words.remainder().is_empty() {
            state = crc(state, word(&bytes[n - 8..]));
        }
    } else {
        state = crc(state, short(bytes));
    }
    state
}

/// The factor of [`neon_hash`]'s rounds that take a text's vectors in, 2³²
/// over the golden ratio, and that of those that join its four states, 2³²
/// times √2 − 1: odd, so that a product by either keeps a change of a lane a
/// change.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const FACTORS: [u32; 2] = [0x9E37_79B9, 0x6A09_E667];

/// `bytes` and their length hashed in NEON, four 32-bit lanes apart from one
/// another, into two words. A round takes the next vector of 16 bytes into a
/// state: the state plus itself shifted down by 15 bits, times a factor, plus
/// the vector, modulo 2³². Of 64 bytes or more, four vectors a step, each into
/// a state of its own, which rounds then join; of 16 to 63, a vector a round;
/// the second step or vector overlaps the first, by which the others end with
/// the bytes, when their length is not a multiple of its size; of fewer than
/// 16, one vector of two words ([`tail`]). The last round takes the length, a
/// word in each half.
///
/// The shift brings a lane's top bits down before the product, which would
/// else carry them out of the lane: a change of a top bit would leave a
/// change of that bit alone, which the same change of a later vector cancels.
/// The joins have a factor of their own, as a change in one state goes
/// through as many rounds by joins as one in another goes through by steps,
/// and two such changes would cancel by one factor. So the edits that people
/// make, such as a change of two letters' case or two bytes swapped, collide
/// no more often than chance has it. The hash is unseeded, though, so texts
/// can be made to collide whatever the seed.
///
/// O(n) for n bytes.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn neon_hash(bytes: &[u8]) -> [u64; 2] {
    use std::arch::aarch64::*;
    let n = bytes.len();
    // SAFETY: the build enables NEON, as the `cfg` above checks, so every
    // CPU it runs on has it, and each load reads the 16 or 64 bytes of the
    // array it is given, at any alignment.
    unsafe {
        let [step, join] = FACTORS.map(|factor| vdupq_n_u32(factor));
        let round =
            |state, vector, factor| vmlaq_u32(vector, vsraq_n_u32::<15>(state, state), factor);
        let load16 = |x: &[u8; 16]| vreinterpretq_u32_u8(vld1q_u8(x.as_ptr()));
        let load64 = |x: &[u8; 64]| {
            let x = vld1q_u8_x4(x.as_ptr());
            [x.0, x.1, x.2, x.3].map(|x| vreinterpretq_u32_u8(x))
        };
        let state = if let Some(first) = bytes.first_chunk::<64>() {
            let mut states = load64(first);
            let mut take = |x: &[u8; 64]| {
                for (state, vector) in states.iter_mut().zip(load64(x)) {
                    *state = round(*state, vector, step);
                }
            };
            // Two steps a turn, which costs a third less than one.
            let (steps, _) = bytes[(n - 1) % 64 + 1..].as_chunks();
            let (pairs, single) = steps.as_chunks();
            for [a, b] in pairs {
                take(a);
                take(b);
            }
            if let [x] = single {
                take(x);
            }
            let [a, b, c, d] = states;
            round(round(round(a, b, join), c, join), d, join)
        } else if let Some(first) = bytes.first_chunk::<16>() {
            let (vectors, _) = bytes[(n - 1) % 16 + 1..].as_chunks();
            (vectors.iter()).fold(load16(first), |state, x| round(state, load16(x), step))
        } else {
            let [a, b] = tail(bytes);
            vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b)))
        };
        let length = vreinterpretq_u32_u64(vdupq_n_u64(n as u64));
        let words = vreinterpretq_u64_u32(round(state, length, step));
        [vgetq_lane_u64::<0>(words), vgetq_lane_u64::<1>(words)]
    }
}

/// Whether `a` and `b` hold the same bytes, as `a == b` tells: on AArch64
/// in NEON (`same_bytes_neon`), where the C library's comparison, which
/// `==` calls, takes more instructions a byte. O(n) for n bytes.
#[inline]
pub fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        a.len() == b.len() && same_bytes_neon(a, b)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        a == b
    }
}

/// [`same_bytes`] of `a` and `b` of one length in NEON: 64 bytes a step,
/// or, of fewer than 64, 16, the last step overlapping the one before
/// when the length is not a multiple of the step, each step's differences
/// ORed into one vector that is tested once, at the end, as equal keys, a
/// cache hit's, must be read whole anyway; fewer than 16 bytes as two
/// words ([`tail`]) each. O(n) for n bytes.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn same_bytes_neon(a: &[u8], b: &[u8]) -> bool {
    use std::arch::aarch64::*;
    let n = a.len();
    if n < 16 {
        return tail(a) == tail(b);
    }
    let b = &b[..n];
    // SAFETY: the build enables NEON, as the `cfg` above checks, so every
    // CPU it runs on has it, and each load reads the 16 or 64 bytes of the
    // array it is given, at any alignment.
    unsafe {
        // The differences of 16 bytes, and of 64, lane by lane.
        let differ16 = |x: &[u8], y: &[u8]| {
            let (x, y): (&[u8; 16], &[u8; 16]) =
                (x.try_into().expect("16"), y.try_into().expect("16"));
            veorq_u8(vld1q_u8(x.as_ptr()), vld1q_u8(y.as_ptr()))
        };
        let differ64 = |x: &[u8], y: &[u8]| {
            let (x, y): (&[u8; 64], &[u8; 64]) =
                (x.try_into().expect("64"), y.try_into().expect("64"));
            let (x, y) = (vld1q_u8_x4(x.as_ptr()), vld1q_u8_x4(y.as_ptr()));
            let low = vorrq_u8(veorq_u8(x.0, y.0), veorq_u8(x.1, y.1));
            vorrq_u8(low, vorrq_u8(veorq_u8(x.2, y.2), veorq_u8(x.3, y.3)))
        };
        let mut differ = vdupq_n_u8(0);
        if n >= 64 {
            for (x, y) in a.chunks_exact(64).zip(b.chunks_exact(64)) {
                differ = vorrq_u8(differ, differ64(x, y));
            }
            if !n.is_multiple_of(64) {
                differ = vorrq_u8(differ, differ64(&a[n - 64..], &b[n - 64..]));
            }
        } else {
            for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
                differ = vorrq_u8(differ, differ16(x, y));
            }
            if !n.is_multiple_of(16) {
                differ = vorrq_u8(differ, differ16(&a[n - 16..], &b[n - 16..]));
            }
        }
        // The greater of each pair of words, the low two lanes, as one word.
        let words = vreinterpretq_u32_u8(differ);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u32(vpmaxq_u32(words, words))) == 0
    }
}

/// A table's random seed. Its `Debug` form leaves the seed out, so that a
/// log of a cache does not tell which keys collide.
#[derive(Clone, Copy)]
pub struct Seed([u64; 2]);

impl Seed {
    /// A seed from a new `RandomState`, whose keys the standard library
    /// draws from the system's random source once per thread and varies
    /// per state. O(1).
    pub fn new() -> Seed {
        let state = RandomState::new();
        Seed([state.hash_one(0u64), state.hash_one(1u64)])
    }

    /// The seed `words`, for tests: a second word equal to the `b` of a
    /// hash's last [`Mix::pair`] makes that hash 0, whatever came before.
    #[cfg(test)]
    pub fn fixed(words: [u64; 2]) -> Seed {
        Seed(words)
    }

    /// A hash under this seed, nothing folded in yet.
    pub fn mix(&self) -> Mix {
        Mix {
            state: self.0[0],
            key: self.0[1],
        }
    }
}

impl Default for Seed {
    fn default() -> Seed {
        Seed::new()
    }
}

impl fmt::Debug for Seed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Seed(..)")
    }
}

/// A seed builds a [`Mix`] for each key a standard map hashes.
impl BuildHasher for Seed {
    type Hasher = Mix;

    fn build_hasher(&self) -> Mix {
        self.mix()
    }
}

/// A hash being taken: each step folds the state, xored with one word,
/// into the seed's key, xored with another, through a 128-bit product, and
/// the hash is the state spread.
pub struct Mix {
    state: u64,
    key: u64,
}

impl Mix {
    /// Folds in `a` and `b`. O(1).
    pub fn pair(&mut self, a: u64, b: u64) {
        self.state = fold(self.state ^ a, self.key ^ b);
    }

    /// Folds in `bytes` and their length: through `crc32c` on x86-64 with
    /// SSE4.2, through `neon_hash` on AArch64 with NEON, else through folds
    /// ([`Mix::fold_bytes`]). O(n) for n bytes.
    #[inline(always)]
    pub fn bytes(&mut self, bytes: &[u8]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
        {
            // SAFETY: the build enables SSE4.2, as the `cfg` above checks,
            // so every CPU it runs on has the CRC32 instruction.
            let crc = unsafe { crc32c(bytes) };
            self.pair(crc, bytes.len() as u64);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            let [a, b] = neon_hash(bytes);
            self.pair(a, b);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse4.2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        self.fold_bytes(bytes);
    }

    /// Folds in `bytes` and their length, so that which bytes collide
    /// depends on the seed: the length, then 16 bytes a fold, the last one to
    /// 15 read as two words ([`tail`]), which with the length tell every byte
    /// apart. O(n) for n bytes.
    fn fold_bytes(&mut self, bytes: &[u8]) {
        let key = self.key;
        let mut state = fold(self.state ^ bytes.len() as u64, key);
        let mut chunks = bytes.chunks_exact(16);
        for chunk in &mut chunks {
            let (a, b) = chunk.split_at(8);
            state = fold(state ^ word(a), key ^ word(b));
        }
        let [a, b] = tail(chunks.remainder());
        self.state = fold(state ^ a, key ^ b);
    }

    /// The hash. O(1).
    pub fn finish(&self) -> u64 {
        spread(self.state)
    }
}

/// A [`Mix`] as a standard map's hasher: each word or byte written a fold,
/// more bytes as [`Mix::fold_bytes`] takes them. O(n) for n bytes written.
impl Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        self.fold_bytes(bytes);
    }

    fn write_u8(&mut self, value: u8) {
        self.pair(value.into(), 0);
    }

    fn write_u64(&mut self, value: u64) {
        self.pair(value, 0);
    }

    fn finish(&self) -> u64 {
        Mix::finish(self)
    }
}

/// Entries by hash, each within [`PROBES`] buckets of its home, the bucket
/// its hash's low bits name: Robin Hood linear probing, whose entries lie
/// in order of their homes, over a power of two of buckets at most half
/// full. The caller compares keys, so the table holds any entry type and
/// never hashes one itself.
pub struct Table<T> {
    /// A power of two of buckets, or none before the first insertion.
    buckets: Vec<Option<(u64, T)>>,
    len: usize,
}

/// The table's length and buckets only, as [`Seed`]'s leaves the seed out:
/// its entries' hashes would tell which keys collide.
impl<T> fmt::Debug for Table<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Table")
            .field("len", &self.len)
            .field("buckets", &self.buckets.len())
            .finish_non_exhaustive()
    }
}

impl<T> Default for Table<T> {
    fn default() -> Table<T> {
        Table {
            buckets: Vec::new(),
            len: 0,
        }
    }
}

impl<T> Table<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    /// The bytes of its buckets, with room for `more` entries, 0 or 1. O(1).
    pub fn bytes(&self, more: usize) -> usize {
        let mut buckets = self.buckets.len();
        if (self.len + more) * 2 > buckets {
            buckets = (buckets * 2).max(PROBES);
        }
        buckets * size_of::<Option<(u64, T)>>()
    }

    /// How far bucket `at` lies past the home of `hash`, under `mask`, the
    /// buckets less one.
    fn distance(at: usize, hash: u64, mask: usize) -> usize {
        at.wrapping_sub(hash as usize) & mask
    }

    /// The bucket of the entry of `hash` that `eq` accepts: from its home
    /// on, up to an empty bucket, which no entry lies past from its home,
    /// for at most [`PROBES`] buckets. A miss could stop sooner, at an entry
    /// nearer its home than the bucket is to the hash's, but that test would
    /// cost a hit past its home more than it saves a miss, which the caches
    /// follow with a rasterisation or a shaping. O(PROBES) calls of `eq`,
    /// only on entries of `hash`.
    #[inline]
    fn position(&self, hash: u64, mut eq: impl FnMut(&T) -> bool) -> Option<usize> {
        let mask = self.buckets.len().wrapping_sub(1);
        let mut at = hash as usize & mask;
        for _ in 0..PROBES {
            let (stored, value) = self.buckets.get(at)?.as_ref()?;
            if *stored == hash && eq(value) {
                return Some(at);
            }
            at = (at + 1) & mask;
        }
        None
    }

    /// The entry of `hash` that `eq` accepts. O(PROBES) calls of `eq`.
    #[inline]
    pub fn find(&self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<&T> {
        let at = self.position(hash, eq)?;
        self.buckets[at].as_ref().map(|(_, value)| value)
    }

    /// The entry of `hash` that `eq` accepts, to change. O(PROBES) calls of
    /// `eq`.
    pub fn find_mut(&mut self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<&mut T> {
        let at = self.position(hash, eq)?;
        self.buckets[at].as_mut().map(|(_, value)| value)
    }

    /// Inserts `value` of `hash`, which the caller has found absent; the
    /// entry its home's full window dropped, if any. O(PROBES + c)
    /// amortised for the c entries of its cluster, O(n) for n entries when
    /// it doubles the table.
    pub fn insert(&mut self, hash: u64, value: T) -> Option<T> {
        if (self.len + 1) * 2 > self.buckets.len() {
            self.grow();
        }
        let dropped = self.place(hash, value);
        self.len += usize::from(dropped.is_none());
        dropped
    }

    /// Places `value` of `hash` by Robin Hood: past each entry at least as
    /// far from its home, taking the bucket of the first one nearer and
    /// carrying that one on in turn. A carried entry that reaches
    /// [`PROBES`] buckets from its home has passed only entries of homes no
    /// later than its own, the last of them [`PROBES`] − 1 buckets out, so
    /// of its very home: it takes that bucket, still in home order, and
    /// that entry is dropped. The entry dropped. O(c) for the c entries of
    /// its cluster.
    fn place(&mut self, hash: u64, value: T) -> Option<T> {
        let mask = self.buckets.len() - 1;
        let mut carried = (hash, value);
        let mut at = hash as usize & mask;
        let mut distance = 0;
        loop {
            let theirs = match &self.buckets[at] {
                Some((stored, _)) => Table::<T>::distance(at, *stored, mask),
                None => {
                    self.buckets[at] = Some(carried);
                    return None;
                }
            };
            if theirs < distance {
                let occupant = self.buckets[at].as_mut().expect("an occupant");
                std::mem::swap(occupant, &mut carried);
                distance = theirs;
            }
            at = (at + 1) & mask;
            distance += 1;
            if distance == PROBES {
                let last = at.wrapping_sub(1) & mask;
                let occupant = self.buckets[last].as_mut().expect("a full window");
                std::mem::swap(occupant, &mut carried);
                return Some(carried.1);
            }
        }
    }

    /// Doubles the buckets, to at least [`PROBES`], and places every entry
    /// again. Doubling drops none: a table drops an entry exactly when some
    /// run of l homes, round the end or not, holds l + [`PROBES`] entries
    /// or more, and an old home is a new one less the new top bit, so such
    /// a run of fewer new homes than the old table's buckets would be a run
    /// of l old homes holding as many, which the old table, holding them
    /// all, could not; a longer run holds at most half as many entries as
    /// homes. O(n) for n entries.
    fn grow(&mut self) {
        let size = (self.buckets.len() * 2).max(PROBES);
        let old = std::mem::replace(
            &mut self.buckets,
            std::iter::repeat_with(|| None).take(size).collect(),
        );
        for (hash, value) in old.into_iter().flatten() {
            let dropped = self.place(hash, value);
            debug_assert!(dropped.is_none(), "doubling drops no entry");
        }
    }

    /// Removes the entry of `hash` that `eq` accepts, moving each following
    /// entry that lies past its home back one bucket, so that no lookup
    /// meets an empty bucket before its entry. O(PROBES + c) for the c
    /// entries of its cluster after it.
    pub fn remove(&mut self, hash: u64, eq: impl FnMut(&T) -> bool) -> Option<T> {
        let mut at = self.position(hash, eq)?;
        let mask = self.buckets.len() - 1;
        let (_, value) = self.buckets[at].take()?;
        loop {
            let next = (at + 1) & mask;
            match &self.buckets[next] {
                Some((stored, _)) if Table::<T>::distance(next, *stored, mask) > 0 => {
                    self.buckets[at] = self.buckets[next].take();
                    at = next;
                }
                _ => break,
            }
        }
        self.len -= 1;
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::HashMap;

    /// A deterministic sequence of 64-bit values (SplitMix64).
    fn values(seed: u64) -> impl Iterator<Item = u64> {
        let mut state = seed;
        std::iter::repeat_with(move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
    }

    /// The keys a lookup of `key` under `hash` compares, and what it finds.
    fn lookup(table: &Table<(u64, u32)>, hash: u64, key: u64) -> (usize, Option<(u64, u32)>) {
        let compared = Cell::new(0);
        let found = table.find(hash, |&(k, _)| {
            compared.set(compared.get() + 1);
            k == key
        });
        (compared.get(), found.copied())
    }

    /// The distance of each entry from its home, by bucket.
    fn distances<T>(table: &Table<T>) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mask = table.buckets.len().wrapping_sub(1);
        let buckets = table.buckets.iter().enumerate();
        buckets.filter_map(move |(at, bucket)| {
            let (hash, _) = bucket.as_ref()?;
            Some((at, Table::<T>::distance(at, *hash, mask)))
        })
    }

    /// The table holds exactly `reference`'s entries, each found by its
    /// key within [`PROBES`] comparisons, in home order and within
    /// [`PROBES`] buckets of home.
    fn check(table: &Table<(u64, u32)>, reference: &HashMap<u64, (u64, u32)>) {
        assert_eq!(table.len(), reference.len());
        assert_eq!(table.buckets.iter().flatten().count(), reference.len());
        for (&key, &(hash, value)) in reference {
            let (compared, found) = lookup(table, hash, key);
            assert_eq!(found, Some((key, value)));
            assert!(compared <= PROBES);
        }
        let mask = table.buckets.len().wrapping_sub(1);
        for (at, distance) in distances(table) {
            assert!(distance < PROBES);
            // The entry before it lies at most one bucket further from its
            // home: entries lie in order of their homes.
            if distance > 0 {
                let before = at.wrapping_sub(1) & mask;
                let (previous, _) = table.buckets[before].as_ref().expect("no gap before");
                assert!(Table::<(u64, u32)>::distance(before, *previous, mask) + 1 >= distance);
            }
        }
    }

    /// The greatest distance of an entry from its home.
    fn max_distance<T>(table: &Table<T>) -> usize {
        distances(table)
            .map(|(_, distance)| distance)
            .max()
            .unwrap_or(0)
    }

    /// The distances of a table's entries from their homes, summed.
    fn total_distance<T>(table: &Table<T>) -> usize {
        distances(table).map(|(_, distance)| distance).sum()
    }

    #[test]
    fn finds_inserts_and_removes_like_a_map() {
        let mut table = Table::default();
        let mut reference = HashMap::new();
        let mut random = values(1);
        for round in 0..20_000u32 {
            let key = random.next().unwrap() % 4096;
            // Four keys per hash, so that keys share homes and windows.
            let hash = (key / 4).wrapping_mul(0x2545_F491_4F6C_DD1D);
            if round % 3 == 2 {
                let removed = table.remove(hash, |&(k, _)| k == key);
                assert_eq!(
                    removed,
                    reference.remove(&key).map(|(_, value)| (key, value))
                );
            } else if round % 7 == 3 && lookup(&table, hash, key).1.is_some() {
                let entry = table.find_mut(hash, |&(k, _)| k == key).unwrap();
                entry.1 = round;
                reference.insert(key, (hash, round));
            } else if lookup(&table, hash, key).1.is_none() {
                if let Some((dropped, _)) = table.insert(hash, (key, round)) {
                    assert!(reference.remove(&dropped).is_some());
                }
                reference.insert(key, (hash, round));
            }
        }
        check(&table, &reference);
        for (&key, &(hash, _)) in &reference {
            assert!(table.remove(hash, |&(k, _)| k == key).is_some());
        }
        assert_eq!(table.len(), 0);
        assert!(table.buckets.iter().all(Option::is_none));
    }

    #[test]
    fn random_hashes_lie_near_their_homes() {
        let mut table = Table::default();
        let mut reference = HashMap::new();
        for (key, hash) in values(2).take(200_000).enumerate() {
            assert!(table.insert(hash, (key as u64, key as u32)).is_none());
            reference.insert(key as u64, (hash, key as u32));
            assert!(table.buckets.len() <= 4 * table.len().max(PROBES / 4));
        }
        check(&table, &reference);
        assert!(max_distance(&table) < PROBES / 2);
    }

    /// Words that differ in a field of a few bits, low, middle, or high, as
    /// an atlas key's glyph ID, size, and phase do, lie as near their homes
    /// as random hashes, each table filled to its greatest load, under
    /// seeds as [`Seed::new`] makes them. Without [`spread`] they lie 40 %
    /// further from home on average, and the furthest several times as far
    /// as any random hash.
    #[test]
    fn structured_words_spread_under_every_seed() {
        let mut words = values(5);
        let mut random = values(6);
        let (mut structured, mut baseline, mut worst) = (0, 0, 0);
        for round in 0..256 {
            let seed = Seed::fixed([words.next().unwrap(), words.next().unwrap()]);
            for shift in [0, 16, 40, 48, 50] {
                let mut table = Table::default();
                let mut control = Table::default();
                for field in 0..4096u64 {
                    let mut mix = seed.mix();
                    mix.pair(1 << 62 | field << shift, 0);
                    let dropped = table.insert(mix.finish(), (field, 0u32));
                    assert!(dropped.is_none(), "seed {round}, field at bit {shift}");
                    control.insert(random.next().unwrap(), ());
                }
                assert_eq!(table.buckets.len(), 8192);
                structured += total_distance(&table);
                baseline += total_distance(&control);
                worst = worst.max(max_distance(&table));
            }
        }
        assert!(
            structured * 10 < baseline * 11,
            "{structured} against {baseline}"
        );
        assert!(worst < PROBES);
    }

    /// The adversary's case: a thousand keys of random hashes, then twenty
    /// thousand of one hash. Each lookup still compares at most [`PROBES`]
    /// keys, each newly inserted key is found, the table holds at most
    /// [`PROBES`] keys of the one hash, and it grows by its entries only.
    #[test]
    fn colliding_keys_cost_misses_never_longer_lookups() {
        let mut table = Table::default();
        let mut reference = HashMap::new();
        for (key, hash) in values(3).take(1000).enumerate() {
            table.insert(hash, (key as u64, 0));
            reference.insert(key as u64, (hash, 0));
        }
        let colliding = 0xDEAD_BEEF;
        for key in 1000..21_000u64 {
            let dropped = table.insert(colliding, (key, 1));
            reference.insert(key, (colliding, 1));
            if let Some((dropped, _)) = dropped {
                assert!(reference.remove(&dropped).is_some());
            }
            assert_eq!(lookup(&table, colliding, key).1, Some((key, 1)));
        }
        check(&table, &reference);
        let held = reference.values().filter(|&&(hash, _)| hash == colliding);
        assert!(held.count() <= PROBES);
        assert!(table.buckets.len() <= 4 * 1016);
        for key in 1000..21_000 {
            assert!(lookup(&table, colliding, key).0 <= PROBES);
        }
    }

    /// Removal moves back a cluster that wraps round the end of the
    /// buckets, and lookups still find each entry after it.
    #[test]
    fn removes_from_a_cluster_round_the_end() {
        let mut table = Table::default();
        let mut reference = HashMap::new();
        let random = values(4).take(3000);
        // Two entries at each of the last four homes, so that a cluster
        // wraps round the end.
        let wrapping = (0..8).map(|i| u64::MAX - i / 2);
        for (key, hash) in random.chain(wrapping).enumerate() {
            table.insert(hash, (key as u64, 0u32));
            reference.insert(key as u64, (hash, 0u32));
        }
        let (first, _) = table.buckets[0].as_ref().expect("a wrapped cluster");
        assert!(Table::<(u64, u32)>::distance(0, *first, table.buckets.len() - 1) > 0);
        for key in 3000..3004u64 {
            let (hash, _) = reference.remove(&key).unwrap();
            assert!(table.remove(hash, |&(k, _)| k == key).is_some());
            check(&table, &reference);
        }
    }

    /// A standard map under a seed finds, replaces, and removes keys as one
    /// under SipHash does, words written as a fold each and bytes taken as
    /// [`Mix::fold_bytes`] takes them.
    #[test]
    fn a_map_under_a_seed_keeps_every_key() {
        let mut seeded: HashMap<(u64, String), u64, Seed> = HashMap::default();
        let mut reference = HashMap::new();
        for (round, value) in values(7).take(20_000).enumerate() {
            let key = (value % 3000, format!("{}", value % 7));
            match round % 4 {
                3 => assert_eq!(seeded.remove(&key), reference.remove(&key)),
                _ => assert_eq!(
                    seeded.insert(key.clone(), value),
                    reference.insert(key, value)
                ),
            }
        }
        assert_eq!(seeded.len(), reference.len());
        for (key, value) in &reference {
            assert_eq!(seeded.get(key), Some(value));
        }
        let seed = Seed::new();
        let mut mix = seed.mix();
        mix.pair(5, 0);
        assert_eq!(seed.hash_one(5u64), mix.finish());
        let mut mix = seed.mix();
        mix.fold_bytes(b"abc");
        let mut hasher = seed.build_hasher();
        hasher.write(b"abc");
        assert_eq!(hasher.finish(), mix.finish());
    }

    /// A standard map tells apart bytes that CRC-32C hashes alike under every
    /// seed, as its polynomial divides their difference.
    #[test]
    fn a_map_under_a_seed_tells_apart_what_a_crc_does_not() {
        const POLYNOMIAL: u64 = 1 | 0x82F6_3B78 << 1;
        let seed = Seed::new();
        let of = |word: u64| {
            let mut hasher = seed.build_hasher();
            hasher.write(&word.to_le_bytes());
            hasher.finish()
        };
        assert_ne!(of(0), of(POLYNOMIAL));
    }

    /// Every slice of a text hashes apart from every other, through the
    /// CRC32 instruction or NEON where the build has them and through
    /// folds, slices of 64 bytes and more included, which the CRC and NEON
    /// take a step at a time.
    #[test]
    fn mixes_tell_lengths_and_bytes_apart() {
        mix_tells_bytes_apart(|mix, bytes| mix.bytes(bytes));
        mix_tells_bytes_apart(|mix, bytes| mix.fold_bytes(bytes));
    }

    fn mix_tells_bytes_apart(take: impl Fn(&mut Mix, &[u8])) {
        let seed = Seed::new();
        let of = |bytes: &[u8]| {
            let mut mix = seed.mix();
            take(&mut mix, bytes);
            mix.finish()
        };
        let text = b"the quick brown fox jumps over the lazy dog, twice over; pack my box with \
                     five dozen liquor jugs, and how vexingly quick daft zebras jump";
        let mut seen = HashMap::new();
        for end in 0..=text.len() {
            for start in 0..=end {
                let bytes = &text[start..end];
                if let Some(other) = seen.insert(of(bytes), bytes) {
                    assert_eq!(other, bytes);
                }
            }
        }
        // A zero byte at the end is not the length's.
        assert_ne!(of(b"ab"), of(b"ab\0"));
        assert_ne!(of(b""), of(b"\0"));
        // Another seed hashes otherwise.
        let mut mix = Seed::new().mix();
        take(&mut mix, text);
        assert_ne!(mix.finish(), of(text));
    }

    /// The edits that people make most, two letters' case changed, two bytes
    /// swapped, or two bytes' top bits flipped, at any two places of a text,
    /// change its hash, whether read a vector at a time or in steps, and with
    /// the last ones overlapping or not.
    #[test]
    fn mixes_tell_edits_of_two_places_apart() {
        let seed = Seed::new();
        let of = |bytes: &[u8]| {
            let mut mix = seed.mix();
            mix.bytes(bytes);
            mix.finish()
        };
        let mut text =
            *b"The Quick brown Fox jumps over the lazy Dog, twice over; Pack my box With \
                          five dozen liquor Jugs, and how vexingly Quick daft zebras jump. The \
                          Quick brown fox Jumps over the lazy dog";
        for n in [40, 64, 105, 128, 180] {
            let hash = of(&text[..n]);
            for i in 0..n {
                for j in 0..i {
                    for change in [0x20, 0x80, text[i] ^ text[j]] {
                        text[i] ^= change;
                        text[j] ^= change;
                        assert!(
                            change == 0 || of(&text[..n]) != hash,
                            "{n} bytes, {change:#x} at {j} and {i}"
                        );
                        text[i] ^= change;
                        text[j] ^= change;
                    }
                }
            }
        }
    }

    /// The CRC32 instructions take every word of [`crc32c`] once, in order:
    /// their hash of bytes of every length to 300 is the bitwise CRC-32C,
    /// reflected and without inversions, of the bytes of its steps, the
    /// last overlapping the one before.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
    #[test]
    fn crc_takes_every_word_in_order() {
        let reference = |words: &[u64]| {
            let mut crc = 0u32;
            for byte in words.iter().flat_map(|word| word.to_le_bytes()) {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    crc = crc >> 1 ^ 0x82F6_3B78 & (crc & 1).wrapping_neg();
                }
            }
            u64::from(crc)
        };
        let bytes: Vec<u8> = values(8).take(300).map(|value| value as u8).collect();
        for n in 0..=bytes.len() {
            let bytes = &bytes[..n];
            let (step, last) = if n >= 64 {
                (64, n - 64)
            } else {
                (8, n.max(8) - 8)
            };
            let words: Vec<u64> = if n < 8 {
                vec![short(bytes)]
            } else {
                let mut steps: Vec<&[u8]> = bytes.chunks_exact(step).collect();
                if !n.is_multiple_of(step) {
                    steps.push(&bytes[last..]);
                }
                steps.concat().chunks_exact(8).map(word).collect()
            };
            // SAFETY: the build enables SSE4.2, as the `cfg` above checks.
            assert_eq!(unsafe { crc32c(bytes) }, reference(&words), "{n} bytes");
        }
    }

    /// NEON takes every vector of [`neon_hash`] in, in order: its words of
    /// bytes of every length to 300 are those of its rounds taken a lane at a
    /// time in scalar arithmetic; and a change of any one byte, by 1 or of its
    /// top bit, changes them.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn neon_takes_every_vector_in_order() {
        type Lanes = [u32; 4];
        let round = |state: Lanes, vector: Lanes, factor: u32| -> Lanes {
            std::array::from_fn(|at| {
                let mixed = state[at].wrapping_add(state[at] >> 15);
                mixed.wrapping_mul(factor).wrapping_add(vector[at])
            })
        };
        let lanes = |bytes: &[u8]| -> Lanes {
            std::array::from_fn(|at| {
                u32::from_le_bytes(bytes[4 * at..4 * at + 4].try_into().expect("4"))
            })
        };
        let [step, join] = FACTORS;
        let reference = |bytes: &[u8]| {
            let n = bytes.len();
            let size = if n < 64 { 16 } else { 64 };
            let words = tail(&bytes[..n.min(15)]).map(u64::to_le_bytes).concat();
            let mut pieces = vec![&words[..]];
            if n >= 16 {
                pieces = vec![&bytes[..size]];
                pieces.extend(bytes[(n - 1) % size + 1..].chunks(size));
            }
            let states = (0..size).step_by(16).map(|at| {
                let vectors = pieces.iter().map(|piece| lanes(&piece[at..at + 16]));
                vectors.reduce(|state, vector| round(state, vector, step))
            });
            let state = states.map(Option::unwrap);
            let state = state.reduce(|state, next| round(state, next, join));
            let [a, b, c, d] = round(state.unwrap(), [n as u32, 0, n as u32, 0], step);
            [[a, b], [c, d]].map(|[a, b]| u64::from(a) | u64::from(b) << 32)
        };
        let mut bytes: Vec<u8> = values(10).take(300).map(|value| value as u8).collect();
        for n in 0..=bytes.len() {
            let words = neon_hash(&bytes[..n]);
            assert_eq!(words, reference(&bytes[..n]), "{n} bytes");
            for at in 0..n {
                for change in [1, 0x80] {
                    bytes[at] ^= change;
                    assert_ne!(neon_hash(&bytes[..n]), words, "{n} bytes, {at}");
                    bytes[at] ^= change;
                }
            }
        }
    }

    /// Bytes are the same only as `==` tells: copies at every length to 300
    /// and at unaligned starts, and each with any one byte changed, or one
    /// byte shorter.
    #[test]
    fn same_bytes_agrees_with_equality() {
        let bytes: Vec<u8> = values(9).take(304).map(|value| value as u8).collect();
        let copy = bytes[2..].to_vec();
        for n in 0..=300 {
            let (a, b) = (&bytes[3..3 + n], &copy[1..1 + n]);
            assert!(same_bytes(a, b), "{n} bytes");
            for at in 0..n {
                let mut changed = b.to_vec();
                changed[at] ^= 1 << (at % 8);
                assert!(!same_bytes(a, &changed), "{n} bytes, byte {at} changed");
            }
            if n > 0 {
                assert!(!same_bytes(a, &b[..n - 1]), "{n} bytes and one fewer");
            }
        }
    }
}
