//! `src/unicode/tables/words.bin` and `src/unicode/tables/words_cj.bin`: how
//! much speaks for a word's start at the places where the spelling of Thai,
//! Lao, Khmer, Myanmar, Chinese, and Japanese allows one, which
//! `src/unicode/complex.rs` sums and compares with a bound.
//!
//! Each file is 2^bits rows (2^18 for Southeast Asian scripts, 2^19 for
//! Chinese and Japanese) of a little-endian `u16`, each four weights of 4
//! bits, 7 more than their value. The weights are those of a logistic
//! regression whose features are the rows that `src/unicode/complex/units.rs`
//! names, learnt from marked texts by FTRL: each weight follows the errors of
//! the places it takes part in, by steps that shrink as they add up, and stays
//! 0 until they have pulled it far enough one way. That leaves most rows
//! empty, so scripts or characters can share them. The regression sums the
//! weights as rounded for the file, so it learns around the rounding and the
//! shared rows, and takes only operations that IEEE 754 defines exactly, so it
//! gives the same file everywhere.

#[path = "../../../src/unicode/complex/units.rs"]
mod units;

use units::{Rows, Script, Units};

/// The largest weight.
const MOST: f32 = 7.0;
/// What the odds of a word's start are multiplied by for each step a weight
/// falls: e^-0,3.
const STEP: f32 = 0.740_818_2;
/// What a weight is in steps of the log-odds.
const STEPS: f32 = 1.0 / 0.3;
/// How far a weight follows its errors.
const RATE: f32 = 0.15;
/// How far the errors must pull a weight from 0 before it leaves it.
const REST: f32 = 3.0;
/// How often each text is learnt from.
const ROUNDS: usize = 3;

/// A text, and where its words start.
#[derive(Clone, Default)]
pub struct Marked {
    pub text: String,
    /// The offsets where a word starts, in order, and how likely.
    pub starts: Vec<(usize, f32)>,
}

impl Marked {
    /// Adds a word that starts at the text's end with a chance of `start`.
    /// O(1) amortised, and the word's length.
    pub fn push(&mut self, word: &str, start: f32) {
        self.starts.push((self.text.len(), start));
        self.text.push_str(word);
    }
}

/// A run of letters to learn from: for each unit, and the two empty ones
/// after them, its rows, and for each unit the chance that a word starts there.
struct Run {
    rows: Vec<[u32; 3]>,
    starts: Vec<f32>,
    weight: f32,
}

/// The runs of `marked` that hold more than one unit, matching `han_kana`
/// (Han and kana only when true, Southeast Asian scripts when false).
/// O(n log n) for its n bytes.
fn runs(marked: &Marked, weight: f32, han_kana: bool) -> Vec<Run> {
    let bytes = marked.text.as_bytes();
    let (mut runs, mut at) = (Vec::new(), 0);
    while at < bytes.len() {
        let Some(script) =
            Script::of(&bytes[at..], han_kana).filter(|&s| (s == Script::HanKana) == han_kana)
        else {
            at += 1;
            continue;
        };
        let mut units = Units::new(bytes, at, script);
        let (mut run, mut rows) = (
            Run {
                rows: Vec::new(),
                starts: Vec::new(),
                weight,
            },
            Rows::new(script),
        );
        for (place, key) in &mut units {
            run.rows.push(rows.next(key));
            let start = marked.starts.binary_search_by_key(&place, |start| start.0);
            run.starts
                .push(start.map_or(0.0, |start| marked.starts[start].1));
        }
        run.rows.extend([rows.next(0), rows.next(0)]);
        if run.starts.len() > 1 {
            runs.push(run);
        }
        at = units.place();
    }
    runs
}

/// The table of 2^`bits` rows learnt from `texts`, each set with what its
/// errors count for. O(n log n) for texts of n bytes.
pub fn table(texts: &[(Vec<Marked>, f32)], bits: u32, han_kana: bool) -> Vec<u8> {
    let sets = texts
        .iter()
        .flat_map(|(set, weight)| set.iter().map(move |text| (text, *weight)));
    let mut runs: Vec<Run> = sets
        .flat_map(|(text, weight)| runs(text, weight, han_kana))
        .collect();
    let chances: Vec<f32> = (0..=2 * 12 * MOST as i32)
        .map(|sum| 1.0 / (1.0 + power(sum - 12 * MOST as i32)))
        .collect();
    let mut weights = vec![Weight::default(); 4 << bits];
    let mut random = Random(1);
    for _ in 0..ROUNDS {
        random.shuffle(&mut runs);
        for run in &runs {
            // No word starts anywhere but at the first unit's place for sure.
            for (k, &start) in run.starts.iter().enumerate().skip(1) {
                // The units from one before a place to two after weigh on it.
                let near = || {
                    (0..4).flat_map(|lane| {
                        run.rows[k + 2 - lane].map(|row| (row >> (32 - bits)) as usize * 4 + lane)
                    })
                };
                let sum: i32 = near().map(|weight| weights[weight].rounded).sum();
                let error = (chances[(sum + 12 * MOST as i32) as usize] - start) * run.weight;
                for weight in near() {
                    weights[weight].learn(error);
                }
            }
        }
    }
    let rows = weights.chunks_exact(4);
    // The reader spreads the weights over bytes in the order of their places by
    // one shift.
    let rows = rows.map(|row| {
        [3, 1, 2, 0].iter().fold(0, |rest, &lane| {
            rest << 4 | (row[lane].rounded + MOST as i32) as u16
        })
    });
    rows.flat_map(u16::to_le_bytes).collect()
}

/// A weight being learnt.
#[derive(Clone, Copy, Default)]
struct Weight {
    /// Its value as the file will hold it, and exactly.
    rounded: i32,
    value: f32,
    /// How far the errors have pulled it, and the root of the sum of their
    /// squares.
    pull: f32,
    root: f32,
}

impl Weight {
    /// Follows the `error` of a place it was summed for. O(1).
    fn learn(&mut self, error: f32) {
        let root = (self.root * self.root + error * error).sqrt();
        self.pull += error - (root - self.root) / RATE * self.value;
        self.root = root;
        let far = (self.pull.abs() - REST).max(0.0).copysign(-self.pull);
        self.value = far * RATE / (0.3 + root);
        self.rounded = (self.value * STEPS).round().clamp(-MOST, MOST) as i32;
    }
}

/// [`STEP`] to the power of `n`. O(n).
fn power(n: i32) -> f32 {
    let product: f32 = (0..n.abs()).map(|_| STEP).product();
    if n < 0 { 1.0 / product } else { product }
}

/// A generator of numbers that look random, the same each time.
pub struct Random(pub u64);

impl Random {
    /// Steps the generator once. O(1).
    fn step(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// A number below `bound`, which is not 0. O(1).
    pub fn below(&mut self, bound: u64) -> u64 {
        (self.step() >> 24) % bound
    }

    /// A uniform float in `[0, 1)`. O(1).
    pub fn unit(&mut self) -> f64 {
        (self.step() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Puts `items` in another order. O(n) for n items.
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i as u64 + 1) as usize);
        }
    }
}
