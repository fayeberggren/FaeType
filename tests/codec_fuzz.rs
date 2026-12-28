//! Seeded mutation fuzzing of every decoder of `src/compress/` and
//! `src/image/` over the corpora `tools/fetch-data.sh` writes into
//! `target/data/`: zlib and gzip streams, Brotli streams, PngSuite, and
//! the JPEG test images. Each of a fixed number of iterations per decoder
//! mutates one corpus file with a generator seeded by the iteration, half
//! the PNG ones then repairing the chunk CRCs the mutations break, and
//! checks that the decoder returns without panicking, produces no more
//! than its limits allow, and gives the same result for a zlib or gzip
//! stream whole and in pieces, and for a Brotli stream in room for all of
//! its output and for a part. A failure prints the
//! decoder and iteration, which reproduce its input. Both encoders write
//! streams of mutated files that decode to these. A corpus that is absent
//! prints "not run".

mod common;
#[path = "common/random.rs"]
mod random;

use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use faetype::compress::{Error, Inflate, crc32, from_brotli, to_brotli, to_zlib};
use faetype::image::part::Part;
use faetype::image::{self, Form, MAX_WORK, Size, Work, jpeg, png};

use common::number;
use random::Random;

/// Mutated inputs per decoder.
const ITERATIONS: u64 = 3000;

/// The output any one stream may produce here.
const MAX_OUTPUT: usize = 1 << 20;

/// Corpus files larger than this are left out, to keep iterations quick.
const MAX_SEED: u64 = 32 << 10;

/// Applies one to four mutations: a flipped bit, a byte set to a boundary
/// or random value, an inserted or deleted byte, a truncation, or a copied
/// span. O(n).
fn mutate(input: &[u8], random: &mut Random) -> Vec<u8> {
    let mut data = input.to_vec();
    for _ in 0..1 + random.below(4) {
        if data.is_empty() {
            data.push(random.next() as u8);
            continue;
        }
        let at = random.below(data.len());
        match random.below(6) {
            0 => data[at] ^= 1 << random.below(8),
            1 => data[at] = [0, 0xff, 0x7f, 0x80, 1, random.next() as u8][random.below(6)],
            2 => data.insert(at, random.next() as u8),
            3 => {
                data.remove(at);
            }
            4 => data.truncate(at),
            _ => {
                let length = 1 + random.below(16.min(data.len() - at));
                let span = data[at..at + length].to_vec();
                let to = random.below(data.len());
                data.splice(to..to, span);
            }
        }
    }
    data
}

/// A stream's outcome: the output produced and whether it ended, or the error.
type Outcome = Result<(Vec<u8>, bool), Error>;

/// Decodes `input` into room for `room` bytes. O(input + room).
fn brotli(input: &[u8], room: usize) -> Outcome {
    let mut output = vec![0; room];
    let length = from_brotli(input, &mut output, u64::MAX)?;
    output.truncate(length.unwrap_or(room));
    Ok((output, length.is_some()))
}

/// What decodes must start with what less room for it holds. O(input +
/// output).
fn check_brotli(input: &[u8], random: &mut Random) {
    let whole = brotli(input, MAX_OUTPUT);
    let room = whole
        .as_ref()
        .map_or(MAX_OUTPUT, |(output, _)| output.len() + 1);
    let part = brotli(input, random.below(room));
    match (&whole, &part) {
        (Ok((whole, ended)), Ok((part, all))) => {
            assert!(whole.starts_with(part), "the part differs");
            assert_eq!(*all, *ended && part.len() == whole.len());
        }
        (Err(_), _) => {}
        (Ok(_), Err(error)) => panic!("only the part fails: {error}"),
    }
}

/// The corpus files under `dirs` that `keep` accepts, up to `MAX_SEED`
/// bytes each, sorted. O(f log f) for f files.
fn corpus(data: &Path, dirs: &[&str], keep: impl Fn(&Path) -> bool) -> Option<Vec<Vec<u8>>> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut pending: Vec<PathBuf> = dirs.iter().map(|dir| data.join(dir)).collect();
    if pending.iter().any(|dir| !dir.is_dir()) {
        return None;
    }
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if keep(&path) && path.metadata().unwrap().len() <= MAX_SEED {
                paths.push(path);
            }
        }
    }
    paths.sort();
    Some(paths.iter().map(|path| fs::read(path).unwrap()).collect())
}

/// The concatenated `IDAT` data of a PNG file. O(n).
fn image_data(png: &[u8]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut at = 8;
    while at + 8 <= png.len() {
        let length = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        if &png[at + 4..at + 8] == b"IDAT" && at + 8 + length <= png.len() {
            data.extend_from_slice(&png[at + 8..at + 8 + length]);
        }
        at += 12 + length;
    }
    data
}

/// Rewrites the CRC of every whole chunk after a PNG's signature, so
/// mutations inside chunks reach the decoder past its CRC checks. O(n).
fn fix_crcs(png: &mut [u8]) {
    let mut at = 8;
    while at + 12 <= png.len() {
        let length = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        let end = at + 8 + length;
        if end + 4 > png.len() {
            break;
        }
        let crc = crc32(crc32(0, &png[at + 4..at + 8]), &png[at + 8..end]);
        png[end..end + 4].copy_from_slice(&crc.to_be_bytes());
        at = end + 4;
    }
}

/// Runs `check` on `ITERATIONS` mutations of the seeds, catching panics.
/// Returns the failures. O(iterations × input).
fn fuzz(name: &str, seeds: &[Vec<u8>], check: impl Fn(&[u8], &mut Random)) -> Vec<String> {
    let mut failures = Vec::new();
    for iteration in 0..ITERATIONS {
        let mut random = Random::new(iteration);
        let seed = &seeds[random.below(seeds.len())];
        let input = mutate(seed, &mut random);
        if let Err(panic) = catch_unwind(AssertUnwindSafe(|| check(&input, &mut random))) {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            failures.push(format!("{name} iteration {iteration}: {message}"));
        }
    }
    failures
}

/// [`Inflate::zlib`] or [`Inflate::gzip`].
type New = for<'a> fn(&'a [u8], u64) -> Inflate<'a>;

/// Takes a piece off the start of `held`: its length in four bytes, then it.
fn split(held: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, rest) = held.split_first_chunk()?;
    Some(rest.split_at(u32::from_le_bytes(*length) as usize))
}

/// Inflates `input` cut into pieces chosen by `random`, or whole without one,
/// up to the output limit. O(input + output + calls).
fn inflate(new: New, input: &[u8], mut random: Option<&mut Random>) -> Outcome {
    let mut pieces = Vec::new();
    let mut rest = input;
    while !rest.is_empty() {
        let length = match random.as_deref_mut() {
            Some(random) => random.below(64).min(rest.len()),
            None => rest.len(),
        };
        let (piece, after) = rest.split_at(length);
        pieces.extend((length as u32).to_le_bytes());
        pieces.extend(piece);
        rest = after;
    }
    let mut decoder = new(&[], u64::MAX).in_pieces(&pieces, split);
    let mut output = vec![0; MAX_OUTPUT];
    let mut end = 0;
    while end < output.len() && !decoder.done() {
        let room = match random.as_deref_mut() {
            Some(random) => 1 + random.below(4096),
            None => output.len(),
        };
        let room = output.len().min(end + room);
        end = decoder.decompress(&mut output[..room], end)?;
        assert!(end == room || decoder.done(), "output left");
    }
    output.truncate(end);
    Ok((output, decoder.done()))
}

/// The inflater must decode alike whole and in pieces: to the same, or to
/// errors. O(input + output + calls).
fn check_inflate(new: New, input: &[u8], random: &mut Random) {
    let whole = inflate(new, input, None);
    let pieces = inflate(new, input, Some(random));
    match (&whole, &pieces) {
        (Ok(a), Ok(b)) if a == b => {}
        (Err(_), Err(_)) => {}
        _ => panic!(
            "whole and pieces differ: {:?} and {:?}",
            whole.as_ref().map(|(output, done)| (output.len(), done)),
            pieces.as_ref().map(|(output, done)| (output.len(), done))
        ),
    }
}

/// An image decoder's result.
type Decoded = Result<Size, image::Error>;

/// An image decoder must report a size within the limits, and decode a part
/// of the image as it decodes the whole of it, here reduced to at most 256
/// pixels a side, and up to three times further, as the input's length picks.
/// O(input + pixels).
fn check_image(
    input: &[u8],
    size: fn(&[u8]) -> Decoded,
    decode: fn(&[u8], &Part, Form, &mut Work, &mut [u8]) -> Decoded,
) {
    if let Ok(found) = size(input) {
        let side = found.width.max(found.height);
        assert!((1..=65_535).contains(&side), "{found:?}");
        let further = input.len() as u32;
        let factor = [
            found.width.div_ceil(256) * (1 + further % 3),
            found.height.div_ceil(256) * (1 + further % 2),
        ];
        let whole = Part::reduced(found, factor);
        let pixels = |part: &Part| {
            let mut output = vec![0; part.size.bytes()];
            let mut work = Work::new(MAX_WORK);
            let decoded = decode(input, part, Form::Straight, &mut work, &mut output);
            decoded.map(|size| (size, output))
        };
        let all = pixels(&whole);
        let from = [whole.size.width / 3, whole.size.height / 3];
        let size = Size {
            width: (whole.size.width - from[0]).div_ceil(2),
            height: (whole.size.height - from[1]).div_ceil(2),
        };
        let some = pixels(&Part {
            from,
            size,
            ..whole
        });
        let (Ok((decoded, all)), Ok((_, some))) = (&all, &some) else {
            assert_eq!(all.err(), some.err());
            return;
        };
        assert_eq!(*decoded, found);
        let [left, top] = from.map(|from| from as usize);
        let rows = all.chunks(4 * whole.size.width as usize).skip(top);
        for (row, part) in rows.zip(some.chunks(4 * size.width as usize)) {
            assert_eq!(&row[4 * left..][..part.len()], part);
        }
    }
}

/// The most of an input that is compressed, to keep iterations quick.
const MAX_SOURCE: usize = 4 << 10;

/// What the encoders write of `input` decodes to it. O(input).
fn check_encoders(input: &[u8]) {
    let input = &input[..input.len().min(MAX_SOURCE)];
    let decoded = [
        inflate(|p, w| Inflate::zlib(p, w), &to_zlib(input), None),
        brotli(&to_brotli(input), MAX_OUTPUT),
    ];
    for decoded in decoded {
        let (output, done) = decoded.unwrap();
        assert!(done && output == input);
    }
}

/// Fuzzes every decoder, and the encoders together. O(iterations × input) for
/// each.
fn main() -> ExitCode {
    // Panics are caught and reported with their iteration.
    std::panic::set_hook(Box::new(|_| {}));
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut failures = Vec::new();
    let mut not_run = Vec::new();
    let mut runs = 0;

    let gzip = corpus(&data, &["gzip"], |path| {
        path.to_str()
            .is_some_and(|p| p.ends_with(".1.gz") || p.ends_with(".9.gz"))
    });
    match gzip {
        Some(seeds) if !seeds.is_empty() => {
            failures.extend(fuzz("gzip", &seeds, |input, random| {
                check_inflate(|p, w| Inflate::gzip(p, w), input, random)
            }));
            runs += 1;
        }
        _ => not_run.push("target/data/gzip"),
    }
    let pngs = corpus(&data, &["pngsuite"], |path| {
        path.extension().is_some_and(|e| e == "png")
    });
    match pngs {
        Some(seeds) => {
            let streams: Vec<Vec<u8>> = seeds
                .iter()
                .map(|png| image_data(png))
                .filter(|s| !s.is_empty())
                .collect();
            failures.extend(fuzz("zlib", &streams, |input, random| {
                check_inflate(|p, w| Inflate::zlib(p, w), input, random)
            }));
            // Half the iterations repair the CRCs their mutations break.
            failures.extend(fuzz("png", &seeds, |input, random| {
                let mut input = input.to_vec();
                if random.next() % 2 == 0 {
                    fix_crcs(&mut input);
                }
                check_image(&input, png::size, png::decode)
            }));
            runs += 2;
        }
        None => not_run.push("target/data/pngsuite"),
    }
    let brotli = corpus(&data, &["brotli/tests/testdata"], |path| {
        path.to_str().is_some_and(|p| p.contains(".compressed"))
    });
    match brotli {
        Some(seeds) => {
            failures.extend(fuzz("encoders", &seeds, |input, _| check_encoders(input)));
            failures.extend(fuzz("brotli", &seeds, check_brotli));
            runs += 2;
        }
        None => not_run.push("target/data/brotli"),
    }
    let jpegs = corpus(
        &data,
        &[
            "libjpeg-turbo/testimages",
            "jpeg-decoder/tests/reftest/images",
        ],
        |path| path.extension().is_some_and(|e| e == "jpg"),
    );
    match jpegs {
        Some(seeds) => {
            failures.extend(fuzz("jpeg", &seeds, |input, _| {
                check_image(input, jpeg::size, jpeg::decode)
            }));
            runs += 1;
        }
        None => not_run.push("target/data/libjpeg-turbo or jpeg-decoder"),
    }

    for input in &not_run {
        println!("codec_fuzz: not run: {input} is absent; tools/fetch-data.sh fetches it");
    }
    for failure in &failures {
        println!("codec_fuzz: FAILED {failure}");
    }
    println!(
        "codec_fuzz: {} checks, {} iterations each, {} failed",
        number(runs),
        number(ITERATIONS),
        number(failures.len())
    );
    if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
