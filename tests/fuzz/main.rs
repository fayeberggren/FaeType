//! Random texts in random fonts, shaped ([`shaping`]) and laid out
//! ([`layout`]), and random outlines about their limits ([`outlines`]), all
//! through the public API. [`text`] makes the texts, features, and styles.
//!
//! The fonts of the texts are those of `tests/fonts/` and `tests/data/shaping/`,
//! and when `tools/fetch-data.sh` has fetched them, HarfBuzz's test fonts and
//! Noto Color Emoji, some of them with damaged tables. An iteration's number
//! seeds all that it does, so with the same fonts it reproduces a failure:
//!
//! ```sh
//! FAETYPE_FUZZ=layout:17..18 cargo test --release --test fuzz
//! ```
//!
//! runs iteration 17 of the layouts, and a wider range past the suite's own
//! looks for new failures.

#[path = "../common/again.rs"]
mod again;
/// Fonts of tables made in code, of which outlines need a part.
#[allow(dead_code)]
#[path = "../hostile/font.rs"]
mod built;
#[path = "../common/mod.rs"]
mod common;
#[path = "../common/corpus.rs"]
mod corpus;
#[path = "../common/counter.rs"]
mod counter;
mod fonts;
#[path = "../common/invariants.rs"]
mod invariants;
mod layout;
mod outlines;
#[path = "../common/random.rs"]
mod random;
mod shaping;
mod text;

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

use common::number;
use counter::Counter;
use fonts::Fonts;
use random::Random;

/// What an iteration checks, by panicking where it does not hold.
type Check = fn(&Fonts, &mut Random);

/// Each fuzzer with the iterations of the suite.
const FUZZERS: [(&str, u64, Check); 3] = [
    ("shaping", 100_000, shaping::check),
    ("layout", 40_000, layout::check),
    ("outlines", 1_000, outlines::check),
];

/// The iterations that `FAETYPE_FUZZ` asks of fuzzer `name`: `name:first..end`.
/// Without the variable `None`, and none where it names another.
fn asked(name: &str) -> Option<Range<u64>> {
    let asked = std::env::var("FAETYPE_FUZZ").ok()?;
    let range = asked.strip_prefix(name).and_then(|rest| {
        let (first, end) = rest.strip_prefix(':')?.split_once("..")?;
        Some(first.parse().ok()?..end.parse().ok()?)
    });
    Some(range.unwrap_or(0..0))
}

/// O(iterations × what one costs).
fn main() -> ExitCode {
    let fonts = Fonts::open();
    println!("fuzz: texts in {} fonts", number(fonts.len()));
    if let Err(why) = Counter::open() {
        println!("fuzz: shaping's work is not measured: {why}");
    }
    let (mut ran, mut failed) = (0, 0);
    for (name, count, check) in FUZZERS {
        let iterations: Vec<u64> = asked(name).unwrap_or(0..count).collect();
        let sound = corpus::share(&iterations, |&iteration| {
            let mut random = Random::new(iteration);
            let sound = catch_unwind(AssertUnwindSafe(|| check(&fonts, &mut random))).is_ok();
            if !sound {
                println!("fuzz: FAILED: {name}:{iteration}..{}", iteration + 1);
            }
            sound
        });
        let failures = sound.iter().filter(|&&sound| !sound).count();
        println!(
            "fuzz: {name}: {} iterations, {} failed",
            number(iterations.len()),
            number(failures)
        );
        ran += iterations.len();
        failed += failures;
    }
    if ran == 0 {
        println!("fuzz: FAILED: FAETYPE_FUZZ names no iterations, as shaping:17..18 does");
    }
    if ran > 0 && failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
