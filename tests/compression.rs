//! The codecs of `src/compress/` against the corpora that
//! `tools/fetch-data.sh` writes into `target/data/`: the zlib streams of
//! PngSuite's compression-level images, `gzip -1` to `-9` of the other
//! fetched files, and google/brotli's `tests/testdata`. Each stream decodes
//! whole; those of zlib and gzip with their input cut into pieces too, of one
//! byte for streams up to 64 KiB, and their output offered in pieces, and those
//! of Brotli into only a part of the output. The encoders compress
//! those files again, to no more than `gzip -9` gives, and Brotli to less
//! than zlib. A corpus that is absent prints "not run".

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use faetype::compress::{Inflate, from_brotli, to_brotli, to_zlib};

use common::number;

/// Streams up to this size are also cut into single bytes.
const BYTEWISE: usize = 64 << 10;

/// A xorshift generator for the piece sizes, seeded per stream.
struct Random(u64);

impl Random {
    /// The next value below `bound`. O(1).
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }
}

/// How a stream is fed: its pieces of input and the output offered per call.
#[derive(Clone, Copy, Debug)]
enum Feed {
    Whole,
    Bytewise,
    Pieces(u64),
}

/// Takes a piece off the start of `held`: its length in four bytes, then it.
fn split(held: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, rest) = held.split_first_chunk()?;
    Some(rest.split_at(u32::from_le_bytes(*length) as usize))
}

/// Decodes `input`, a stream that `new` makes a decoder of, fed as `feed`
/// says, with `capacity` bytes of output in all. O(input + output + calls).
fn inflate(
    new: for<'a> fn(&'a [u8], u64) -> Inflate<'a>,
    input: &[u8],
    capacity: usize,
    feed: Feed,
) -> Result<Vec<u8>, String> {
    let mut random = Random(match feed {
        Feed::Pieces(seed) => seed | 1,
        _ => 1,
    });
    let mut pieces = Vec::new();
    let mut rest = input;
    while !rest.is_empty() {
        let length = match feed {
            Feed::Whole => rest.len(),
            Feed::Bytewise => 1,
            Feed::Pieces(_) => random.below(4096).min(rest.len()),
        };
        let (piece, after) = rest.split_at(length);
        pieces.extend((length as u32).to_le_bytes());
        pieces.extend(piece);
        rest = after;
    }
    let mut decoder = new(&[], u64::MAX).in_pieces(&pieces, split);
    let mut output = vec![0; capacity];
    let mut written = 0;
    while !decoder.done() {
        if written == capacity {
            return Err("more output than expected".into());
        }
        let room = match feed {
            Feed::Whole => capacity,
            Feed::Bytewise => 1,
            Feed::Pieces(_) => 1 + random.below(65536),
        };
        let end = capacity.min(written + room);
        written = decoder
            .decompress(&mut output[..end], written)
            .map_err(|error| error.to_string())?;
        if written < end && !decoder.done() {
            return Err("stopped with output left".into());
        }
    }
    output.truncate(written);
    Ok(output)
}

/// Decodes `stream` into `capacity` bytes of output, and as far as only `room`
/// of them go, which must give the same. O(input + output).
fn brotli(stream: &[u8], capacity: usize, room: usize) -> Result<Vec<u8>, String> {
    let mut output = vec![0; capacity];
    let length = from_brotli(stream, &mut output, u64::MAX).map_err(|error| error.to_string())?;
    output.truncate(length.ok_or("more output than expected")?);
    let mut start = vec![0; room.min(output.len())];
    match from_brotli(stream, &mut start, u64::MAX) {
        Ok(_) if output.starts_with(&start) => Ok(output),
        other => Err(format!("{other:?} in room for {}", number(room))),
    }
}

/// Every feed a stream of `len` bytes is decoded with. O(1).
fn feeds(len: usize, seed: u64) -> Vec<Feed> {
    let mut feeds = vec![Feed::Whole, Feed::Pieces(seed)];
    if len <= BYTEWISE {
        feeds.push(Feed::Bytewise);
    }
    feeds
}

/// The regular files under `dir`, sorted. O(f log f) for f files.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut dirs = vec![dir.to_owned()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// The concatenated `IDAT` data of a PNG file. O(n).
fn image_data(png: &[u8]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut at = 8;
    while at + 8 <= png.len() {
        let length = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        if &png[at + 4..at + 8] == b"IDAT" {
            data.extend_from_slice(&png[at + 8..at + 8 + length]);
        }
        at += 12 + length;
    }
    data
}

struct Report {
    passed: usize,
    failed: Vec<String>,
    not_run: Vec<String>,
}

impl Report {
    /// Records one check's result. O(name).
    fn check(&mut self, name: impl std::fmt::Display, result: Result<(), String>) {
        match result {
            Ok(()) => self.passed += 1,
            Err(reason) => self.failed.push(format!("{name}: {reason}")),
        }
    }
}

/// PngSuite's four compression levels of one image: zlib streams that
/// decode to the same filtered rows, 32 of 1 + 32 × 3 bytes. O(n) for n
/// stream bytes.
fn zlib_streams(data: &Path, report: &mut Report) {
    let dir = data.join("pngsuite");
    if !dir.is_dir() {
        report.not_run.push("target/data/pngsuite".into());
        return;
    }
    let mut first: Option<Vec<u8>> = None;
    for level in ["z00n2c08", "z03n2c08", "z06n2c08", "z09n2c08"] {
        let stream = image_data(&fs::read(dir.join(format!("{level}.png"))).unwrap());
        for (index, feed) in feeds(stream.len(), 7).into_iter().enumerate() {
            let result =
                inflate(|p, w| Inflate::zlib(p, w), &stream, 3104, feed).and_then(|rows| {
                    if rows.len() != 3104 {
                        return Err(format!("{} bytes", number(rows.len())));
                    }
                    match &first {
                        Some(expected) if *expected != rows => Err("differs from z00n2c08".into()),
                        Some(_) => Ok(()),
                        None => {
                            first = Some(rows);
                            Ok(())
                        }
                    }
                });
            report.check(format!("{level} {feed:?} {index}"), result);
        }
    }
}

/// `gzip -1` to `-9` of the fetched files, each against its source. O(n)
/// for n bytes of streams and sources.
fn gzip_streams(data: &Path, report: &mut Report) {
    let dir = data.join("gzip");
    if !dir.join(".done").is_file() {
        report.not_run.push("target/data/gzip".into());
        return;
    }
    for (seed, path) in files(&dir).into_iter().enumerate() {
        let Some(name) = path.to_str().and_then(|name| name.strip_suffix(".gz")) else {
            continue;
        };
        let source = data.join(&name[dir.to_str().unwrap().len() + 1..name.len() - 2]);
        let expected = fs::read(&source).unwrap();
        let stream = fs::read(&path).unwrap();
        for feed in feeds(stream.len(), seed as u64) {
            let decoded = inflate(
                |p, w| Inflate::gzip(p, w),
                &stream,
                expected.len() + 1,
                feed,
            );
            let result = decoded.and_then(|output| match output == expected {
                true => Ok(()),
                false => Err("output differs".into()),
            });
            report.check(format!("{} {feed:?}", path.display()), result);
        }
    }
}

/// google/brotli's test streams, each `name.compressed` or
/// `name.compressed.NN` beside its source `name`. O(n) for n bytes of
/// streams and sources.
fn brotli_streams(data: &Path, report: &mut Report) {
    let dir = data.join("brotli/tests/testdata");
    if !dir.is_dir() {
        report.not_run.push("target/data/brotli".into());
        return;
    }
    for (seed, path) in files(&dir).into_iter().enumerate() {
        let name = path.file_name().unwrap().to_str().unwrap();
        let Some((source, _)) = name.split_once(".compressed") else {
            continue;
        };
        let expected = fs::read(dir.join(source)).unwrap();
        let stream = fs::read(&path).unwrap();
        let room = Random(seed as u64 + 1).below(expected.len() + 1);
        let decoded = brotli(&stream, expected.len() + 1, room);
        let result = decoded.and_then(|output| match output == expected {
            true => Ok(()),
            false => Err("output differs".into()),
        });
        report.check(path.display(), result);
    }
}

/// The largest file that is compressed, to keep the suite quick.
const MAX_SOURCE: usize = 1 << 20;

/// The sources of the `gzip -9` streams, compressed by both encoders: each
/// decodes to itself, and all together take no more than those streams, less
/// with Brotli. O(n) for n bytes of sources, by the encoders' work for each.
fn encoders(data: &Path, report: &mut Report) {
    let dir = data.join("gzip");
    if !dir.join(".done").is_file() {
        return;
    }
    let mut sizes = [0; 3];
    for path in files(&dir) {
        let Some(name) = path.to_str().and_then(|name| name.strip_suffix(".9.gz")) else {
            continue;
        };
        let source = fs::read(data.join(&name[dir.to_str().unwrap().len() + 1..])).unwrap();
        if source.len() > MAX_SOURCE {
            continue;
        }
        let streams = [to_zlib(&source), to_brotli(&source)];
        let capacity = source.len() + 1;
        let decoded = [
            inflate(
                |p, w| Inflate::zlib(p, w),
                &streams[0],
                capacity,
                Feed::Whole,
            ),
            brotli(&streams[1], capacity, source.len() / 2),
        ];
        for (decoded, encoder) in decoded.into_iter().zip(["to_zlib", "to_brotli"]) {
            let same = decoded.and_then(|output| match output == source {
                true => Ok(()),
                false => Err("output differs".into()),
            });
            report.check(format!("{encoder} of {name}"), same);
        }
        sizes[0] += fs::metadata(&path).unwrap().len() as usize;
        sizes[1] += streams[0].len();
        sizes[2] += streams[1].len();
    }
    let smaller = match sizes.is_sorted_by(|a, b| a > b) {
        true => Ok(()),
        false => Err(format!("gzip -9, zlib, and Brotli: {sizes:?} bytes")),
    };
    report.check("the encoders' sizes", smaller);
}

/// Runs every corpus. O(n) for n bytes of the corpora.
fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut report = Report {
        passed: 0,
        failed: Vec::new(),
        not_run: Vec::new(),
    };
    zlib_streams(&data, &mut report);
    gzip_streams(&data, &mut report);
    brotli_streams(&data, &mut report);
    encoders(&data, &mut report);
    for input in &report.not_run {
        println!("compression: not run: {input} is absent; tools/fetch-data.sh fetches it");
    }
    for failure in &report.failed {
        println!("compression: FAILED {failure}");
    }
    println!(
        "compression: {} passed, {} failed",
        number(report.passed),
        number(report.failed.len())
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
