//! The two kinds of table that keep answers: a [`Ledger`] for keys of 4
//! bytes, and [`Words`] for any others.
//!
//! What a table doesn't keep is asked anew, so it may refuse an answer, but
//! it never gives a wrong one, and never forgets one that it took.

use crate::lookup::Seed;

/// How many places a key may stand behind its own, its own counted. Ledgers
/// of up to 2.000 random keys come out 0 to 6 % larger than with 64.
const REACH: usize = 32;

/// The places of a ledger's first size.
const FIRST: usize = 64;

/// Answers of 4 bytes by keys of 4 bytes, by open addressing with linear
/// probing. Key 0 stands for a free place and is never kept, so store a key
/// that can be 0 inverted.
#[derive(Debug)]
pub(super) struct Ledger {
    /// Keys and values, at most three quarters full.
    places: Vec<[u32; 2]>,
    held: usize,
    /// Odd and random, so that no text can crowd its keys together.
    multiplier: u64,
}

impl Ledger {
    /// An empty ledger, which allocates at the first put.
    pub fn new(seed: Seed) -> Ledger {
        Ledger {
            places: Vec::new(),
            held: 0,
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

    /// Where `key` stands, or else the free place for it, if one is within
    /// reach. The second product parts keys that lie at even distances, such
    /// as neighbouring glyphs, which a single one crowds for some
    /// multipliers. O(REACH).
    fn seek(&self, key: u32) -> Option<usize> {
        let product = u64::from(key).wrapping_mul(self.multiplier);
        let hash = (product ^ product >> 32).wrapping_mul(self.multiplier) >> 32;
        let mut at = ((hash * self.places.len() as u64) >> 32) as usize;
        for _ in 0..REACH {
            let found = self.places.get(at)?[0];
            if found == key || found == 0 {
                return Some(at);
            }
            at += 1;
            if at == self.places.len() {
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
            places: vec![[0; 2]; FIRST.max(size + size / 2)],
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

/// Answers of any length by questions of any length, and one number for each
/// different content: a row of words beside a ledger.
///
/// The ledger holds a question's hash, and the number of the entry that has
/// the whole question. Of two questions with one hash only the first is kept.
#[derive(Debug)]
pub(super) struct Words {
    seed: Seed,
    numbers: Ledger,
    /// Entry after entry: the lengths of its question and its answer, 16
    /// bits each, then the two.
    words: Vec<u32>,
}

impl Words {
    pub fn new(seed: Seed) -> Words {
        Words {
            seed,
            numbers: Ledger::new(seed),
            words: Vec::new(),
        }
    }

    /// The bytes that it holds.
    pub fn bytes(&self) -> usize {
        self.numbers.bytes() + size_of::<u32>() * self.words.capacity()
    }

    /// The answer to `question`. O(question).
    pub fn find(&self, question: &[u32]) -> Option<&[u32]> {
        let [kept, answer] = self.entry(self.numbers.get(self.hash(question))?);
        (kept == question).then_some(answer)
    }

    /// Keeps `answer` to `question`, unless it has one already; the number of
    /// the question's entry, or `None` if there is no room for one. The
    /// number is the place of the entry's first word, so entries of one size
    /// have even distances. O(question + answer), as [`Ledger::put`] besides.
    pub fn keep(&mut self, question: &[u32], answer: &[u32]) -> Option<u32> {
        let hash = self.hash(question);
        if let Some(number) = self.numbers.get(hash) {
            return (self.entry(number)[0] == question).then_some(number);
        }
        let number = u32::try_from(self.words.len()).ok()?;
        let lengths = [question, answer].map(|words| u16::try_from(words.len()));
        let [Ok(asked), Ok(answered)] = lengths else {
            return None;
        };
        if !self.numbers.put(hash, number) {
            return None;
        }
        self.words
            .push(u32::from(asked) << 16 | u32::from(answered));
        self.words.extend_from_slice(question);
        self.words.extend_from_slice(answer);
        Some(number)
    }

    /// The question and the answer of the entry that [`Words::keep`] gave
    /// `number`. O(1).
    pub fn entry(&self, number: u32) -> [&[u32]; 2] {
        let (lengths, rest) = self.words[number as usize..]
            .split_first()
            .expect("the number of an entry");
        let (question, rest) = rest.split_at((lengths >> 16) as usize);
        [question, &rest[..(lengths & 0xFFFF) as usize]]
    }

    /// Word `at` of the question that has the entry `number`. O(1).
    pub fn asked(&self, number: u32, at: usize) -> u32 {
        self.words[number as usize + 1 + at]
    }

    /// The hash of `question`, never 0. O(question).
    fn hash(&self, question: &[u32]) -> u32 {
        let mut mix = self.seed.mix();
        mix.pair(question.len() as u64, 0);
        for four in question.chunks(4) {
            let word = |i: usize| u64::from(four.get(i).copied().unwrap_or(0));
            mix.pair(word(0) | word(1) << 32, word(2) | word(3) << 32);
        }
        (mix.finish() as u32).max(1)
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

    /// Under this seed every question of one or two words has one hash.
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
        assert_eq!(ledger.bytes(), 64 * 8);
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
        assert_eq!(sizes[..5], [64, 96, 144, 216, 324]);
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
        assert_eq!(ledger.places.len(), 144);
        for (&key, kept) in crowd.iter().zip(kept) {
            assert_eq!(ledger.get(key), kept.then_some(!key));
        }
        // Another key still finds room.
        let other = (1..).find(|key| !crowd.contains(key) && ledger.put(*key, 1));
        assert_eq!(other.and_then(|key| ledger.get(key)), Some(1));
    }

    #[test]
    fn words_give_equal_questions_one_number() {
        let mut words = Words::new(seed(5));
        assert_eq!(words.find(&[]), None);
        let questions: Vec<Vec<u32>> = (0..300)
            .map(|n| (0..n % 9).map(|i| i * n).collect())
            .collect();
        let numbers: Vec<_> = questions
            .iter()
            .map(|q| words.keep(q, &[q.len() as u32, 7]))
            .collect();
        for (question, number) in questions.iter().zip(&numbers) {
            let answer = [question.len() as u32, 7];
            assert_eq!(words.find(question), Some(&answer[..]));
            assert_eq!(words.entry(number.expect("kept")), [&question[..], &answer]);
            // The first answer stays.
            assert_eq!(words.keep(question, &[1]), *number);
        }
        let different: std::collections::HashSet<_> = questions.iter().collect();
        let given: std::collections::HashSet<_> = numbers.iter().collect();
        assert_eq!(given.len(), different.len());
        // A question that another begins with is another question.
        assert!(words.keep(&[1, 2, 3], &[4]).is_some());
        assert_eq!(words.find(&[1, 2]), None);
        assert!(words.bytes() >= size_of_val(words.words.as_slice()) + words.numbers.bytes());
    }

    #[test]
    fn words_of_one_size_lie_at_even_distances() {
        let mut sets = Words::new(seed(6));
        for n in 0..50 {
            assert_eq!(sets.keep(&[n, n, n, n], &[]), Some(5 * n));
        }
    }

    #[test]
    fn of_two_questions_with_one_hash_the_first_is_kept() {
        let mut words = Words::new(colliding());
        assert_eq!(words.hash(&[1, 2]), words.hash(&[3]));
        assert_eq!(words.keep(&[1, 2], &[10]), Some(0));
        assert_eq!(words.keep(&[3], &[11]), None);
        assert_eq!(words.keep(&[1], &[12]), None);
        assert_eq!(words.find(&[1, 2]), Some(&[10][..]));
        assert_eq!((words.find(&[3]), words.find(&[1])), (None, None));
    }

    #[test]
    fn words_refuse_what_is_longer_than_a_length_tells() {
        let mut words = Words::new(seed(7));
        let long = vec![1; 1 << 16];
        assert_eq!(words.keep(&long, &[]), None);
        assert_eq!(words.keep(&[1], &long), None);
        assert_eq!(words.find(&[1]), None);
        assert!(words.keep(&long[1..], &long[1..]).is_some());
        assert_eq!(words.find(&long[1..]), Some(&long[1..]));
    }
}
