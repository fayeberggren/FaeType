//! The decoders of `src/image/` against the corpora that
//! `tools/fetch-data.sh` writes into `target/data/`.
//!
//! PngSuite decodes against reference pixels committed in
//! `tests/data/pngsuite-rgba.gz`: libpng 1.6.59's decoding of every image
//! it accepts, with `png_set_expand`, `png_set_scale_16`,
//! `png_set_gray_to_rgb`, `png_set_add_alpha(0xff)`, and
//! `png_set_interlace_handling` and no gamma correction, stored as one
//! record per image: the name's length in a byte, the name, the width and
//! height as little-endian `u32`s, and the RGBA8 pixels. Images with
//! `gAMA` or `cHRM` and no sRGB marking are expected to differ from them by
//! those chunks' formulas, computed here; images libpng rejects must fail.
//!
//! libjpeg-turbo's test images and image-rs/jpeg-decoder's reference-test
//! images decode against `djpeg -dct int`'s output, which the fetch script
//! writes into `target/data/djpeg/`, each sample within 1. djpeg's PNM
//! writer converts four-component output by R = C·K / 255 on the stored
//! values, FæType's conversion for the Adobe-marked files there.
//! Files of processes the decoder does not implement must fail as
//! unsupported, and the files listed in `JPEG_FAILURES` must fail.
//!
//! A corpus that is absent prints "not run".

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use faetype::compress::{Inflate, Limits};
use faetype::image::part::Part;
use faetype::image::{Error, Form, MAX_WORK, Work, jpeg, png};

use common::number;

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

/// The committed PngSuite references: name to width, height, and pixels.
/// O(n).
fn png_references() -> BTreeMap<String, (u32, u32, Vec<u8>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pngsuite-rgba.gz");
    let stream = fs::read(path).unwrap();
    let mut data = vec![0; 1 << 20];
    let progress = Inflate::gzip(Limits {
        output: 1 << 20,
        ..Limits::FONT
    })
    .decompress(&stream, &mut data)
    .unwrap();
    assert!(progress.done);
    data.truncate(progress.produced);
    let mut references = BTreeMap::new();
    let mut at = 0;
    while at < data.len() {
        let length = data[at] as usize;
        let name = String::from_utf8(data[at + 1..at + 1 + length].to_vec()).unwrap();
        at += 1 + length;
        let width = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        let height = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap());
        at += 8;
        let bytes = (width * height * 4) as usize;
        references.insert(name, (width, height, data[at..at + bytes].to_vec()));
        at += bytes;
    }
    references
}

/// The chunks of a PNG file before its image data, by type. O(n).
fn color_chunks(png: &[u8]) -> BTreeMap<[u8; 4], Vec<u8>> {
    let mut chunks = BTreeMap::new();
    let mut at = 8;
    while at + 8 <= png.len() {
        let length = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = png[at + 4..at + 8].try_into().unwrap();
        if &kind == b"IDAT" {
            break;
        }
        chunks.insert(kind, png[at + 8..at + 8 + length].to_vec());
        at += 12 + length;
    }
    chunks
}

/// sRGB's decoding and encoding, on 0 to 1.
fn srgb_decode(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode(v: f64) -> f64 {
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// The reference pixels after the color chunks' conversion: the `gAMA`
/// exponent's decoding, else the sRGB curve's, then sRGB encoding, unless
/// `sRGB` or a `cICP` naming sRGB marks the file sRGB. PngSuite's only
/// `cHRM` chunks give sRGB's own chromaticities, whose matrix is the
/// identity. O(pixels).
fn expected_pixels(png: &[u8], reference: &[u8]) -> Result<Vec<u8>, String> {
    let chunks = color_chunks(png);
    let srgb =
        chunks.contains_key(b"sRGB") || chunks.get(b"cICP").is_some_and(|c| c == &[1, 13, 0, 1]);
    let gamma = chunks
        .get(b"gAMA")
        .map(|g| f64::from(u32::from_be_bytes(g[..4].try_into().unwrap())) / 100_000.0);
    if let Some(chromaticities) = chunks.get(b"cHRM") {
        let srgb_chromaticities: Vec<u8> =
            [31270u32, 32900, 64000, 33000, 30000, 60000, 15000, 6000]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect();
        if *chromaticities != srgb_chromaticities {
            return Err("cHRM other than sRGB's chromaticities".into());
        }
    }
    if srgb || (gamma.is_none() && !chunks.contains_key(b"cHRM")) {
        return Ok(reference.to_vec());
    }
    let convert = |sample: u8| {
        let value = f64::from(sample) / 255.0;
        let linear = match gamma {
            Some(gamma) => value.powf(1.0 / gamma),
            None => srgb_decode(value),
        };
        (srgb_encode(linear) * 255.0).round() as u8
    };
    Ok(reference
        .chunks_exact(4)
        .flat_map(|pixel| {
            [
                convert(pixel[0]),
                convert(pixel[1]),
                convert(pixel[2]),
                pixel[3],
            ]
        })
        .collect())
}

/// Straight pixels in the texture form, `encode(decode(c) × a)`. O(pixels).
fn texture(straight: &[u8]) -> Vec<u8> {
    straight
        .chunks_exact(4)
        .flat_map(|pixel| {
            let alpha = f64::from(pixel[3]) / 255.0;
            let premultiply = |c: u8| {
                (srgb_encode(srgb_decode(f64::from(c) / 255.0) * alpha) * 255.0).round() as u8
            };
            [
                premultiply(pixel[0]),
                premultiply(pixel[1]),
                premultiply(pixel[2]),
                pixel[3],
            ]
        })
        .collect()
}

/// Every PngSuite image against its reference, in both forms. O(p) for
/// p pixels.
fn pngsuite(data: &Path, report: &mut Report) {
    let dir = data.join("pngsuite");
    if !dir.is_dir() {
        report.not_run.push("target/data/pngsuite".into());
        return;
    }
    let references = png_references();
    let mut names: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".png"))
        .collect();
    names.sort();
    for name in names {
        let file = fs::read(dir.join(&name)).unwrap();
        let result = match references.get(&name) {
            None => match png::size(&file).and_then(|size| {
                let mut output = vec![0; size.bytes()];
                let (part, mut work) = (Part::whole(size), Work::new(MAX_WORK));
                png::decode(&file, &part, Form::Straight, &mut work, &mut output)
            }) {
                Ok(_) => Err("libpng rejects it, but it decoded".into()),
                Err(_) => Ok(()),
            },
            Some((width, height, reference)) => (|| {
                let size = png::size(&file).map_err(|error| error.to_string())?;
                if (size.width, size.height) != (*width, *height) {
                    return Err(format!(
                        "size {} × {}",
                        number(size.width),
                        number(size.height)
                    ));
                }
                let expected = expected_pixels(&file, reference)?;
                for (form, expected) in [
                    (Form::Straight, expected.clone()),
                    (Form::Texture, texture(&expected)),
                ] {
                    let mut output = vec![0; size.bytes()];
                    let (part, mut work) = (Part::whole(size), Work::new(MAX_WORK));
                    png::decode(&file, &part, form, &mut work, &mut output)
                        .map_err(|error| error.to_string())?;
                    if let Some(at) = (0..output.len()).find(|&i| output[i] != expected[i]) {
                        return Err(format!(
                            "{form:?} byte {at} is {}, not {}",
                            output[at], expected[at]
                        ));
                    }
                }
                Ok(())
            })(),
        };
        report.check(&name, result);
    }
}

/// JPEG files that must fail, with the reason.
const JPEG_FAILURES: &[(&str, &str)] = &[
    (
        "jpeg-decoder/tests/reftest/images/mozilla/jpg-size-6x6.jpg",
        "a PNG file",
    ),
    (
        "jpeg-decoder/tests/reftest/images/partial_progressive.jpg",
        "entropy-coded data ends before its last block; djpeg pads it with zeros",
    ),
];

/// Whether a JPEG's frame uses a process or precision the decoder does not
/// implement: lossless, hierarchical, or arithmetic coding, or other than
/// 8 bits. O(n).
fn unsupported_jpeg(file: &[u8]) -> bool {
    let mut at = 2;
    while at + 4 <= file.len() {
        if file[at] != 0xff {
            at += 1;
            continue;
        }
        let marker = file[at + 1];
        let length = usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
        if (0xc0..=0xcf).contains(&marker) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
            return !matches!(marker, 0xc0..=0xc2) || file.get(at + 4) != Some(&8);
        }
        at += 2 + length;
    }
    false
}

/// A binary PGM or PPM file's width, height, and RGB samples. O(n).
fn read_pnm(file: &[u8]) -> (usize, usize, Vec<u8>) {
    let mut fields = Vec::new();
    let mut at = 0;
    while fields.len() < 4 {
        while file[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while !file[at].is_ascii_whitespace() {
            at += 1;
        }
        fields.push(std::str::from_utf8(&file[start..at]).unwrap().to_owned());
    }
    let pixels = &file[at + 1..];
    let (width, height): (usize, usize) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    assert_eq!(fields[3], "255");
    let rgb = match fields[0].as_str() {
        "P5" => pixels.iter().flat_map(|&v| [v, v, v]).collect(),
        "P6" => pixels.to_vec(),
        other => panic!("PNM type {other}"),
    };
    (width, height, rgb)
}

/// Every fetched JPEG against djpeg's decoding. O(n + p) for n bytes
/// and p pixels.
fn jpegs(data: &Path, report: &mut Report) {
    let roots = [
        "libjpeg-turbo/testimages",
        "jpeg-decoder/tests/reftest/images",
    ];
    if roots.iter().any(|root| !data.join(root).is_dir()) || !data.join("djpeg/.done").is_file() {
        report
            .not_run
            .push("target/data/libjpeg-turbo, jpeg-decoder, or djpeg".into());
        return;
    }
    let mut files = Vec::new();
    let mut dirs: Vec<_> = roots.iter().map(|root| data.join(root)).collect();
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|extension| extension == "jpg") {
                files.push(path);
            }
        }
    }
    files.sort();
    for path in files {
        let name = path
            .strip_prefix(data)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let file = fs::read(&path).unwrap();
        let decoded = jpeg::size(&file).and_then(|size| {
            let mut output = vec![0; size.bytes()];
            let (part, mut work) = (Part::whole(size), Work::new(MAX_WORK));
            jpeg::decode(&file, &part, Form::Straight, &mut work, &mut output)
                .map(|_| (size, output))
        });
        let result =
            if let Some((_, reason)) = JPEG_FAILURES.iter().find(|(failing, _)| *failing == name) {
                match decoded {
                    Ok(_) => Err(format!("decoded, though {reason}")),
                    Err(_) => Ok(()),
                }
            } else if unsupported_jpeg(&file) {
                match decoded {
                    Err(Error::Unsupported(_)) => Ok(()),
                    other => Err(format!(
                        "unsupported, yet {:?}",
                        other.map(|(size, _)| size)
                    )),
                }
            } else {
                match decoded {
                    Err(error) => Err(error.to_string()),
                    Ok((size, output)) => {
                        let reference =
                            fs::read(data.join("djpeg").join(format!("{name}.pnm"))).unwrap();
                        let (width, height, rgb) = read_pnm(&reference);
                        if (width, height) != (size.width as usize, size.height as usize) {
                            Err(format!(
                                "size {} × {}, djpeg {} × {}",
                                number(size.width),
                                number(size.height),
                                number(width),
                                number(height)
                            ))
                        } else {
                            let worst = output
                                .chunks_exact(4)
                                .zip(rgb.chunks_exact(3))
                                .flat_map(|(ours, theirs)| {
                                    (0..3).map(move |c| ours[c].abs_diff(theirs[c]))
                                })
                                .max()
                                .unwrap_or(0);
                            if worst <= 1 {
                                Ok(())
                            } else {
                                Err(format!("a sample differs from djpeg's by {worst}"))
                            }
                        }
                    }
                }
            };
        report.check(&name, result);
    }
}

/// Runs every corpus. O(n + p) for n bytes and p pixels of the corpora.
fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let mut report = Report {
        passed: 0,
        failed: Vec::new(),
        not_run: Vec::new(),
    };
    pngsuite(&data, &mut report);
    jpegs(&data, &mut report);
    for input in &report.not_run {
        println!("images: not run: {input} is absent; tools/fetch-data.sh fetches it");
    }
    for failure in &report.failed {
        println!("images: FAILED {failure}");
    }
    println!(
        "images: {} passed, {} failed",
        number(report.passed),
        number(report.failed.len())
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
