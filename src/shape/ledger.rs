//! What keeps answers from run to run: a [`Ledger`] by keys of 4 bytes, and
//! [`Sets`], each by its number.
//!
//! What a table doesn't keep is asked anew, so it may refuse an answer, but
//! it never gives a wrong one, and never forgets one that it took.

use crate::lookup::Seed;

/// How many places a key may stand behind its own, its own counted. Ledgers
/// of up to 2.000 random keys come out 0 to 6 % larger than with 64.
const REACH: usize = 32;

/// The default places of a ledger's first size.
const FIRST: usize = 16;

/// Answers of 4 bytes by keys of 4 bytes, by open addressing with linear
/// probing. Key 0 stands for a free place and is never kept, so store a key
/// that can be 0 inverted.
#[derive(Debug)]
pub(super) struct Ledger {
    /// Keys and values, at most three quarters full.
    places: Vec<[u32; 2]>,
    held: usize,
    /// Initial slot count when first allocated (power/multiple tuned to expected load).
    first: u16,
    /// Odd and random, so that no text can crowd its keys together.
    multiplier: u64,
}

impl Ledger {
    /// An empty ledger, which allocates at the first put.
    pub fn new(seed: Seed) -> Ledger {
        Ledger::with_first(seed, FIRST)
    }

    /// An empty ledger whose first allocation holds `first` slots.
    pub fn with_first(seed: Seed, first: usize) -> Ledger {
        Ledger {
            places: Vec::new(),
            held: 0,
            first: first.max(FIRST) as u16,
            multiplier: seed.mix().finish() | 1,
        }
    }

    /// The bytes that it holds.
    pub fn bytes(&self) -> usize {
        size_of_val(self.places.as_slice())
    }

    /// The value of `key`. O(1).
    pub fn get(&self, key: u32) -> Option<u32> {
        let [found, value] = self.places[self.seek(key)?];
        (found != 0).then_some(value)
    }

    /// Keeps `value` for `key`, in place of the one that it has; whether it
    /// found room. O(1), and O(n) for n places when it grows.
    pub fn put(&mut self, key: u32, value: u32) -> bool {
        if key == 0 {
            return false;
        }
        loop {
            if let Some(at) = self.seek(key) {
                let new = self.places[at][0] == 0;
                if !new || 4 * self.held < 3 * self.places.len() {
                    self.places[at] = [key, value];
                    self.held += usize::from(new);
                    return true;
                }
            }
            if !self.grow() {
                return false;
            }
        }
    }

    /// Gives `key` another value, if it has one. O(1).
    pub fn change(&mut self, key: u32, value: u32) {
        if let Some(at) = self.seek(key)
            && self.places[at][0] != 0
        {
            self.places[at][1] = value;
        }
    }

    /// Iterates over all occupied `(key, value)` entries. O(places).
    pub(super) fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.places
            .iter()
            .filter(|entry| entry[0] != 0)
            .map(|&[key, value]| (key, value))
    }

    /// Where `key` stands, or else the free place for it, if one is within
    /// reach. The second product parts keys that lie at even distances, such
    /// as neighbouring glyphs, which a single one crowds for some
    /// multipliers. O(REACH).
    fn seek(&self, key: u32) -> Option<usize> {
        let len = self.places.len();
        if len == 0 {
            return None;
        }
        let product = u64::from(key).wrapping_mul(self.multiplier);
        let hash = (product ^ product >> 32).wrapping_mul(self.multiplier) >> 32;
        let mut at = ((hash * len as u64) >> 32) as usize;
        for _ in 0..REACH.min(len) {
            let found = self.places[at][0];
            if found == key || found == 0 {
                return Some(at);
            }
            at += 1;
            if at == len {
                at = 0;
            }
        }
        None
    }

    /// Makes it larger by half; false if it isn't a quarter full, since then
    /// its keys collide, or if a key would lose its place. O(n) for n places.
    fn grow(&mut self) -> bool {
        let size = self.places.len();
        if 4 * self.held < size {
            return false;
        }
        let mut grown = Ledger {
            places: vec![[0; 2]; usize::from(self.first).max(size + size / 2)],
            ..*self
        };
        for entry in self.places.iter().filter(|entry| entry[0] != 0) {
            let Some(at) = grown.seek(entry[0]) else {
                return false;
            };
            grown.places[at] = *entry;
        }
        *self = grown;
        true
    }
}

/// Rows of words, such as sets of numbers with a bit for each: each different one
/// once, by the order in which they came.
///
/// A ledger has the number of a row by its hash. Of two with one hash only the first
/// is kept.
#[derive(Debug)]
pub(super) struct Sets {
    seed: Seed,
    numbers: Ledger,
    /// Where each begins, and the last one ends.
    starts: Vec<u32>,
    words: Vec<u32>,
}

impl Sets {
    pub fn new(seed: Seed) -> Sets {
        Sets {
            seed,
            numbers: Ledger::new(seed),
            starts: Vec::new(),
            words: Vec::new(),
        }
    }

    /// The bytes that it holds.
    pub fn bytes(&self) -> usize {
        let words = self.starts.capacity() + self.words.capacity();
        self.numbers.bytes() + size_of::<u32>() * words
    }

    /// Row `number`. O(1).
    #[inline(always)]
    pub fn get(&self, number: u16) -> &[u32] {
        let place = usize::from(number);
        &self.words[self.starts[place] as usize..self.starts[place + 1] as usize]
    }

    /// Keeps `set`, unless it is there already; its number, or `None` if there
    /// is no room for it. O(words of it), as [`Ledger::put`] besides.
    pub fn keep(&mut self, set: &[u32]) -> Option<u16> {
        let hash = self.hash(set);
        if let Some(number) = self.numbers.get(hash) {
            return Some(number as u16).filter(|&number| self.get(number) == set);
        }
        let number = u16::try_from(self.numbers.held).ok()?;
        if !self.numbers.put(hash, number.into()) {
            return None;
        }
        if self.starts.is_empty() {
            self.starts.push(0);
        }
        make_room(&mut self.words, set.len());
        self.words.extend_from_slice(set);
        make_room(&mut self.starts, 1);
        self.starts.push(self.words.len() as u32);
        Some(number)
    }

    /// The hash of `set`, never 0. O(words of it).
    fn hash(&self, set: &[u32]) -> u32 {
        let mut mix = self.seed.mix();
        for four in set.chunks(4) {
            let word = |i: usize| u64::from(four.get(i).copied().unwrap_or(0));
            mix.pair(word(0) | word(1) << 32, word(2) | word(3) << 32);
        }
        (mix.finish() as u32).max(1)
    }
}

/// Room for as many `more` in `list`, which grows by a quarter at least, so that little of
/// what is kept stands empty. O(1) for each that is put in, over all of them.
pub(super) fn make_room<T>(list: &mut Vec<T>, more: usize) {
    if list.capacity() - list.len() < more {
        list.reserve_exact(more.max(list.len() / 4));
    }
}

#[cfg(test)]
impl Ledger {
    /// Forgets the keys for which `forgets` says so. O(places).
    pub fn forget(&mut self, mut forgets: impl FnMut() -> bool) {
        let places = std::mem::take(&mut self.places);
        self.held = 0;
        for [key, value] in places {
            if key != 0 && !forgets() {
                self.put(key, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seed that `n` alone decides.
    fn seed(n: u64) -> Seed {
        Seed::fixed([n.wrapping_mul(0x9E37_79B9_7F4A_7C15), n ^ 0x5851_F42D])
    }

    /// Under this seed every set of one or two words has one hash.
    fn colliding() -> Seed {
        Seed::fixed([1, 0])
    }

    /// The places that a look-up of `key` reads. O(REACH).
    fn read(ledger: &Ledger, key: u32) -> usize {
        let size = ledger.places.len();
        let empty = Ledger {
            places: vec![[0; 2]; size],
            ..*ledger
        };
        let own = empty.seek(key).expect("a free place");
        ledger
            .seek(key)
            .map_or(REACH, |at| (at + size - own) % size + 1)
    }

    /// The places read for a key on average, when `keys` are put and then
    /// looked up.
    fn cost(keys: &[u32], seed: Seed) -> f64 {
        let mut ledger = Ledger::new(seed);
        for &key in keys {
            assert!(ledger.put(key, !key), "{key:x} is kept");
        }
        for &key in keys {
            assert_eq!(ledger.get(key), Some(!key));
        }
        let read: usize = keys.iter().map(|&key| read(&ledger, key)).sum();
        read as f64 / keys.len() as f64
    }

    /// The first `count` characters that share the first place of a ledger
    /// of `seed` with 1.024 places or fewer.
    fn crowded(seed: Seed, count: usize) -> Vec<u32> {
        let ledger = Ledger {
            places: vec![[0; 2]; 1024],
            ..Ledger::new(seed)
        };
        let keys = (1..=0x10_FFFF).filter(|&key| ledger.seek(key) == Some(0));
        let keys: Vec<u32> = keys.take(count).collect();
        assert_eq!(keys.len(), count);
        keys
    }

    #[test]
    fn a_ledger_gives_back_what_it_took() {
        let mut ledger = Ledger::new(seed(1));
        assert_eq!(
            (ledger.get(7), ledger.get(0), ledger.bytes()),
            (None, None, 0)
        );
        ledger.change(7, 1);
        assert_eq!(ledger.get(7), None);
        assert!(ledger.put(7, 1));
        assert!(ledger.put(u32::MAX, 0));
        assert_eq!(ledger.bytes(), 16 * 8);
        assert_eq!(ledger.get(u32::MAX), Some(0));
        ledger.change(7, 2);
        assert_eq!(ledger.get(7), Some(2));
        assert!(ledger.put(7, 3));
        assert_eq!((ledger.get(7), ledger.held), (Some(3), 2));
        ledger.change(8, 9);
        assert_eq!(ledger.get(8), None);
        // Key 0 is a free place.
        assert!(!ledger.put(0, 5));
        assert_eq!((ledger.get(0), ledger.held), (None, 2));
    }

    #[test]
    fn a_ledger_grows_by_half_when_three_quarters_are_full() {
        let mut ledger = Ledger::new(seed(2));
        let mut sizes = vec![];
        for key in 1..=2000u32 {
            assert!(ledger.put(key << 16, key));
            assert!(4 * (ledger.held - 1) < 3 * ledger.places.len());
            if sizes.last() != Some(&ledger.places.len()) {
                sizes.push(ledger.places.len());
            }
        }
        assert_eq!(sizes[..5], [16, 24, 36, 54, 81]);
        assert!(sizes.windows(2).all(|pair| pair[1] == pair[0] * 3 / 2));
        assert!((1..=2000).all(|key| ledger.get(key << 16) == Some(key)));
        assert_eq!(ledger.get(2001 << 16), None);
    }

    #[test]
    fn keys_at_even_distances_are_all_kept_whatever_the_seed() {
        let mut most = 0.0f64;
        for n in 1..200 {
            for step in [1, 3, 1 << 16] {
                let keys: Vec<u32> = (1..=700).map(|key| key * step).collect();
                most = most.max(cost(&keys, seed(n)));
            }
        }
        assert!(most < 4.0, "{most}");
    }

    /// Test 19 of the design, for the ledger alone.
    #[test]
    fn characters_chosen_to_collide_cost_no_more_than_others() {
        let crowd = crowded(seed(3), 1000);
        let plain: Vec<u32> = (0x4E00..0x4E00 + 1000).collect();
        for n in 4..40 {
            assert!(cost(&crowd, seed(n)) <= 2.0 * cost(&plain, seed(n)));
        }
    }

    #[test]
    fn keys_of_one_place_cost_time_and_never_an_answer() {
        let crowd = crowded(seed(3), 1000);
        let mut ledger = Ledger::new(seed(3));
        let kept: Vec<bool> = crowd.iter().map(|&key| ledger.put(key, !key)).collect();
        assert_eq!(kept.iter().filter(|&&kept| kept).count(), REACH);
        assert!(crowd.iter().all(|&key| read(&ledger, key) <= REACH));
        // It stops growing below a quarter full.
        assert_eq!(ledger.places.len(), 181);
        for (&key, kept) in crowd.iter().zip(kept) {
            assert_eq!(ledger.get(key), kept.then_some(!key));
        }
        // Another key still finds room.
        let other = (1..).find(|key| !crowd.contains(key) && ledger.put(*key, 1));
        assert_eq!(other.and_then(|key| ledger.get(key)), Some(1));
    }

    #[test]
    fn equal_sets_have_one_number() {
        let mut sets = Sets::new(seed(5));
        let set = |n: u16| [n % 200, 7, n % 3].map(u32::from);
        for n in 0..1200 {
            assert_eq!(sets.keep(&set(n)), Some(n % 600));
            assert_eq!(sets.get(n % 600), set(n));
        }
        assert_eq!(sets.words.len(), 3 * 600);
        assert!(sets.bytes() >= size_of_val(sets.words.as_slice()) + sets.numbers.bytes());
        // Without entries there is one set, and others can be longer.
        assert_eq!((sets.keep(&[]), sets.keep(&[])), (Some(600), Some(600)));
        assert_eq!(sets.keep(&[8; 5]), Some(601));
        assert_eq!((sets.get(600), sets.get(601)), (&[][..], &[8; 5][..]));
    }

    #[test]
    fn of_two_sets_with_one_hash_the_first_is_kept() {
        let mut sets = Sets::new(colliding());
        assert_eq!(sets.hash(&[1, 2]), sets.hash(&[3, 0]));
        assert_eq!(sets.keep(&[1, 2]), Some(0));
        assert_eq!(sets.keep(&[3, 0]), None);
        assert_eq!(sets.keep(&[1, 2]), Some(0));
    }

    #[test]
    fn no_more_sets_are_kept_than_numbers_there_are() {
        let mut sets = Sets::new(seed(6));
        for n in 0..=65_535 {
            assert_eq!(sets.keep(&[n]), Some(n as u16));
        }
        assert_eq!(sets.keep(&[65_536]), None);
        assert_eq!(sets.keep(&[65_535]), Some(65_535));
    }
}
