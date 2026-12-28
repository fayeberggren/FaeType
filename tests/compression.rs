//! The codecs of `src/compress/` against the corpora that
//! `tools/fetch-data.sh` writes into `target/data/`: the zlib streams of
//! PngSuite's compression-level images, `gzip -1` to `-9` of the other
//! fetched files, and google/brotli's `tests/testdata`. Each stream decodes
//! whole, with its input cut into pieces, of one byte for streams up to
//! 64 KiB, and with its output offered in pieces. The encoders compress
//! those files again, to no more than `gzip -9` gives, and Brotli to less
//! than zlib. A corpus that is absent prints "not run".

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use faetype::compress::{Brotli, Error, Inflate, Limits, Progress, to_brotli, to_zlib};

use common::number;

const UNLIMITED: Limits = Limits {
    output: u64::MAX,
    window: usize::MAX,
    work: u64::MAX,
};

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

/// Decodes `input`, a stream that `new` makes a decoder of, fed as `feed`
/// says, with `capacity` bytes of output in all. O(input + output + calls).
fn inflate(
    new: for<'a> fn(&'a [&'a [u8]], u64) -> Inflate<'a>,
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
        pieces.push(piece);
        rest = after;
    }
    let mut decoder = new(&pieces, u64::MAX);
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

/// Decodes `input` with a decoder that takes it by calls, as [`inflate`] does.
fn decode(
    mut decompress: impl FnMut(&[u8], &mut [u8]) -> Result<Progress, Error>,
    input: &[u8],
    capacity: usize,
    feed: Feed,
) -> Result<Vec<u8>, String> {
    let mut output = vec![0; capacity];
    let (mut read, mut written) = (0, 0);
    let mut random = Random(match feed {
        Feed::Pieces(seed) => seed | 1,
        _ => 1,
    });
    loop {
        let (step, room) = match feed {
            Feed::Whole => (input.len(), capacity),
            Feed::Bytewise => (1, capacity),
            Feed::Pieces(_) => (1 + random.below(4096), 1 + random.below(65536)),
        };
        let end_in = input.len().min(read + step);
        let end_out = capacity.min(written + room);
        let progress = decompress(&input[read..end_in], &mut output[written..end_out])
            .map_err(|error| error.to_string())?;
        read += progress.consumed;
        written += progress.produced;
        if progress.done {
            if read != input.len() {
                return Err(format!(
                    "{} bytes after the end",
                    number(input.len() - read)
                ));
            }
            output.truncate(written);
            return Ok(output);
        }
        if written < end_out && read < end_in {
            return Err("stopped with input and output left".into());
        }
        if progress.consumed == 0 && progress.produced == 0 {
            let reason = if read == input.len() {
                "the stream ended unfinished"
            } else {
                "more output than expected"
            };
            return Err(reason.into());
        }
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
        for feed in feeds(stream.len(), seed as u64) {
            let mut decoder = Brotli::new(UNLIMITED);
            let result = decode(
                |i, o| decoder.decompress(i, o),
                &stream,
                expected.len() + 1,
                feed,
            )
            .and_then(|output| {
                if output == expected {
                    Ok(())
                } else {
                    Err("output differs".into())
                }
            });
            report.check(format!("{} {feed:?}", path.display()), result);
        }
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
        let mut brotli = Brotli::new(UNLIMITED);
        let capacity = source.len() + 1;
        let decoded = [
            inflate(
                |p, w| Inflate::zlib(p, w),
                &streams[0],
                capacity,
                Feed::Whole,
            ),
            decode(
                |i, o| brotli.decompress(i, o),
                &streams[1],
                capacity,
                Feed::Whole,
            ),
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
