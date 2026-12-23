//! Seeded mutation fuzzing of SVG parsing and drawing: each of a fixed
//! number of iterations mutates a seed document, as bytes or by splicing
//! SVG tokens (elements, references, units, filters, path commands) into
//! it, with a generator seeded by the iteration, then parses it and draws
//! it at a random transform into a 64 × 64 picture. A document must parse
//! or be rejected, and draw or be abandoned, without panicking, a picture
//! must have its requested size and come out alike in the form an atlas
//! keeps, and the shapes of a document that draws must be listed; the suite
//! prints how many of the mutated documents drew. The seeds are the
//! documents below, which exercise every feature, and, when
//! `tools/fetch-data.sh` has fetched them, resvg's test documents of at most
//! 16 KiB. A failure prints the iteration, which reproduces its input.

mod common;

use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use faetype::raster::Raster;
use faetype::svg::{Limits, SvgDocument};

use common::number;

/// Mutated documents drawn.
const ITERATIONS: u64 = 4000;

/// Corpus documents larger than this are left out, to keep iterations
/// quick.
const MAX_SEED: u64 = 16 << 10;

/// The built-in seeds: every feature the renderer draws.
const SEEDS: &[&str] = &[
    r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 64 64" width="64" height="64">
  <defs>
    <linearGradient id="g" x1="0" x2="1" spreadMethod="reflect" gradientTransform="rotate(20)">
      <stop offset="0" stop-color="red"/><stop offset=".5" stop-color="#0f08" stop-opacity=".5"/>
      <stop offset="1" stop-color="hsl(200, 50%, 50%)"/></linearGradient>
    <radialGradient id="r" href="#g" cx="30%" fx="10%" fr="5%" spreadMethod="repeat"/>
    <pattern id="p" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="skewX(10)">
      <circle cx="4" cy="4" r="3" fill="url(#g)"/></pattern>
    <clipPath id="c" clipPathUnits="objectBoundingBox"><circle cx=".5" cy=".5" r=".4"/>
      <rect x=".1" width=".2" height="1" clip-path="url(#c2)"/></clipPath>
    <clipPath id="c2"><path d="M0 0 L64 64 L0 64 z" clip-rule="evenodd"/></clipPath>
    <mask id="m" mask-type="alpha"><rect width="64" height="32" fill="white" opacity=".5"/></mask>
    <filter id="f" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="1.5" result="b"/><feOffset dx="2" dy="-1"/>
      <feFlood flood-color="blue" flood-opacity=".3"/><feComposite in2="b" operator="arithmetic" k1=".2" k2=".5" k3=".5"/>
      <feColorMatrix type="hueRotate" values="40"/><feBlend mode="screen" in2="SourceGraphic"/>
      <feMerge><feMergeNode in="b"/><feMergeNode/></feMerge>
      <feDropShadow dx="1" dy="1" stdDeviation="0.5" flood-color="black"/></filter>
    <symbol id="s" viewBox="0 0 10 10"><path d="M1 1h8v8z"/></symbol>
  </defs>
  <g opacity=".8" style="mix-blend-mode: multiply; isolation: isolate">
    <rect x="2" y="2" width="30" height="30" rx="4" fill="url(#p)" stroke="url(#r)" stroke-width="3"
          stroke-dasharray="4 2 1" stroke-linejoin="round" stroke-linecap="square"/>
    <ellipse cx="44" cy="20" rx="12" ry="8" fill="url(#r)" clip-path="url(#c)" filter="url(#f)"/>
    <path d="M10 40 C 20 30 30 60 40 40 S 60 50 50 60 Q 40 64 30 60 T 10 60 A 10 6 30 1 0 10 40 z"
          fill="none" stroke="currentColor" color="green" vector-effect="non-scaling-stroke"/>
    <polygon points="40,40 60,44 52,60" fill-rule="evenodd" mask="url(#m)"/>
    <polyline points="2,62 10,50 20,62" stroke="black" fill="none"/>
    <line x1="0" y1="0" x2="64" y2="64" stroke="red" stroke-width="0.5"/>
    <use href="#s" x="40" y="2" width="20" height="20"/>
    <svg x="0" y="32" width="16" height="16" viewBox="0 0 4 4" preserveAspectRatio="xMinYMax slice">
      <circle cx="2" cy="2" r="3"/></svg>
    <switch><g systemLanguage="xx"/><rect width="4" height="4"/></switch>
    <a><rect x="60" y="60" width="4" height="4"/></a>
    <image x="20" y="20" width="8" height="4" preserveAspectRatio="none"
           href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="/>
  </g>
</svg>"##,
    r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
  <g id="a"><rect width="4" height="4"/><use href="#b" x="4"/></g>
  <g id="b"><use href="#a" y="4"/></g>
  <filter id="x" filterUnits="userSpaceOnUse" x="0" y="0" width="64" height="64">
    <feGaussianBlur stdDeviation="3 0.5"/></filter>
  <circle cx="32" cy="32" r="20" filter="url(#x)" transform="rotate(30 32 32)"/>
</svg>"##,
];

/// Tokens spliced into documents after a tag's end.
const ELEMENTS: &[&str] = &[
    "<rect width='10' height='10'/>",
    "<g transform='scale(-1 1e9)'>",
    "</g>",
    "<use href='#a'/>",
    "<use href='#g'/>",
    "<circle r='1e30'/>",
    "<rect width='9' height='9' fill='url(#p)' clip-path='url(#c)' mask='url(#m)' filter='url(#f)'/>",
    "<path stroke='red' stroke-width='1e9' stroke-dasharray='0.001' d='M0 0L9 9'/>",
    "<g opacity='-1' style='mix-blend-mode: hue'><rect x='NaN' width='100%' height='1'/></g>",
    "<svg viewBox='0 0 0 0'><rect width='1' height='1'/></svg>",
    "<feGaussianBlur stdDeviation='1e6'/>",
    "<feOffset dx='1e9'/>",
    "<feFlood/>",
    "<pattern id='p' width='1e-9' height='1'><rect width='1' height='1'/></pattern>",
    "&#x0;",
    "<![CDATA[",
];

/// Tokens spliced into attribute values.
const VALUES: &[&str] = &[
    "1e38",
    "-0",
    "%",
    "em",
    "inherit",
    "currentColor",
    "var(--color0)",
    "url(#c)",
    "url(#f)",
    "url(#g)",
    "M 0 0 A 1e9 1 90 1 1 1 1",
    "C 0 0 0 0 0 0",
    "rotate(1e9)",
    "NaN",
    "é",
    "xMiéMid",
    "\u{1F600}",
    "-1",
    "0",
    "1e-30",
    ",",
    " ",
    "#",
    ")",
    "(",
];

/// A xorshift generator.
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// O(1).
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value below `bound`, at least 1. O(1).
    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

/// The positions just inside attribute values, after a quote that
/// follows `=`, and just after tags' ends. O(n).
fn places(data: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let mut values = Vec::new();
    let mut tags = Vec::new();
    for i in 1..data.len() {
        if matches!(data[i], b'"' | b'\'') && data[i - 1] == b'=' {
            values.push(i + 1);
        } else if data[i - 1] == b'>' {
            tags.push(i);
        }
    }
    (values, tags)
}

/// Applies one to four mutations: most splice a value token into an
/// attribute value, or an element after a tag, keeping the XML whole;
/// the rest flip a bit, set a byte, delete, copy, or truncate. O(n).
fn mutate(input: &[u8], random: &mut Random) -> Vec<u8> {
    let mut data = input.to_vec();
    for _ in 0..1 + random.below(4) {
        if data.is_empty() {
            data.push(random.next() as u8);
            continue;
        }
        let (values, tags) = places(&data);
        match random.below(10) {
            0..=4 if !values.is_empty() => {
                let at = values[random.below(values.len())];
                let token = VALUES[random.below(VALUES.len())].as_bytes();
                data.splice(at..at, token.iter().copied());
                continue;
            }
            5..=6 if !tags.is_empty() => {
                let at = tags[random.below(tags.len())];
                let token = ELEMENTS[random.below(ELEMENTS.len())].as_bytes();
                data.splice(at..at, token.iter().copied());
                continue;
            }
            _ => {}
        }
        let at = random.below(data.len());
        match random.below(7) {
            0 => data[at] ^= 1 << random.below(8),
            1 => data[at] = random.next() as u8,
            2 => {
                data.remove(at);
            }
            3 => data.truncate(at),
            4 => {
                let length = 1 + random.below(32.min(data.len() - at));
                let span = data[at..at + length].to_vec();
                let to = random.below(data.len());
                data.splice(to..to, span);
            }
            _ => {
                let token = ELEMENTS[random.below(ELEMENTS.len())].as_bytes();
                data.splice(at..at, token.iter().copied());
            }
        }
    }
    data
}

/// The corpus documents below `dir`, up to [`MAX_SEED`] bytes each,
/// sorted. O(f log f) for f files.
fn corpus(dir: &Path) -> Vec<Vec<u8>> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "svg")
                && path.metadata().is_ok_and(|m| m.len() <= MAX_SEED)
            {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths
        .iter()
        .filter_map(|path| fs::read(path).ok())
        .collect()
}

/// Parses and draws `input` at a transform `random` picks, as a picture and in
/// the form an atlas keeps, and lists its shapes, returning whether it drew.
/// O(the document's drawing).
fn check(input: &[u8], random: &mut Random) -> bool {
    let Ok(document) = SvgDocument::parse(input, &Limits::DEFAULT) else {
        return false;
    };
    let [w, h] = document.size();
    let scale = [0.25, 1.0, 3.0][random.below(3)];
    let angle: f64 = [0.0, 0.5, 2.0][random.below(3)];
    let (sin, cos) = angle.sin_cos();
    let (sx, sy) = (64.0 / w.max(1e-9) * scale, 64.0 / h.max(1e-9) * scale);
    let transform = [sx * cos, sx * sin, -sy * sin, sy * cos, 0.0, 0.0];
    let area = Raster {
        x: -8,
        y: -8,
        width: 64,
        height: 64,
    };
    let shapes = document.shapes(&transform);
    let image = document.image(&transform, area);
    match document.render(&transform, area) {
        Ok(picture) => {
            assert!(shapes.is_ok(), "{shapes:?}");
            assert_eq!((picture.width, picture.height), (64, 64));
            assert_eq!(picture.pixels.len(), 64 * 64 * 4);
            let (image, color) = image.unwrap();
            let pixels = match color {
                Some(_) => picture.pixels.into_iter().skip(3).step_by(4).collect(),
                None => picture.pixels,
            };
            assert!(image.pixels == pixels, "{color:?}");
            true
        }
        Err(error) => {
            assert_eq!(image.unwrap_err(), error);
            false
        }
    }
}

fn main() -> ExitCode {
    let mut seeds: Vec<Vec<u8>> = SEEDS.iter().map(|s| s.as_bytes().to_vec()).collect();
    let resvg =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/resvg/crates/resvg/tests/tests");
    let corpus = corpus(&resvg);
    let from_corpus = corpus.len();
    seeds.extend(corpus);
    // Every seed draws unmutated first.
    let mut failures = Vec::new();
    let mut drawn = 0;
    for (index, seed) in seeds.iter().enumerate() {
        let mut random = Random::new(index as u64);
        if catch_unwind(AssertUnwindSafe(|| check(seed, &mut random))).is_err() {
            failures.push(format!("seed {index}"));
        }
    }
    for iteration in 0..ITERATIONS {
        let mut random = Random::new(iteration);
        let seed = &seeds[random.below(seeds.len())];
        let input = mutate(seed, &mut random);
        let outcome = catch_unwind(AssertUnwindSafe(|| check(&input, &mut random)));
        if let Ok(true) = outcome {
            drawn += 1;
        }
        if let Err(panic) = outcome {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            failures.push(format!("iteration {iteration}: {message}"));
        }
    }
    for failure in &failures {
        println!("svg_fuzz: failed: {failure}");
    }
    println!(
        "svg_fuzz: {} iterations over {} seeds ({} from resvg), {} drawn, {} failed",
        number(ITERATIONS),
        number(seeds.len()),
        number(from_corpus),
        number(drawn),
        number(failures.len())
    );
    if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
