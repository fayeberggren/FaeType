//! Instances of a variable font against the static fonts that its makers
//! build of the same weights: Source Sans 3 in TrueType and in CFF2
//! outlines, at each of its named instances ([`WEIGHTS`]).
//!
//! Every character that both map is drawn from both at [`SIZE`] px, unfitted.
//! The static builds round every point to a whole unit and cut and convert
//! curves anew, so their edges lie up to [`UNITS`] units apart, which moves a
//! pixel by as many times 255 × [`SIZE`] / 1.000 steps. Advances are rounded
//! to a whole unit alike.
//!
//! [`OTHERWISE`] lists the characters that the variable font itself draws
//! farther from the static fonts: fontTools' instances of it agree with
//! FæType's.
//!
//! The suite prints "not run" without `target/data/source-sans/`.

mod common;
#[path = "common/corpus.rs"]
#[allow(dead_code)]
mod corpus;

use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::Mode;
use faetype::raster::{self, FillRule, Line, Raster};
use faetype::tables::Tag;

use common::number;

const SIZE: f32 = 48.0;

/// How far apart, in units of 1/1.000 em, the two builds' edges may lie.
const UNITS: f32 = 3.0;

/// The named instances, and the weight of each.
const WEIGHTS: [(&str, f32); 7] = [
    ("ExtraLight", 200.0),
    ("Light", 300.0),
    ("Regular", 400.0),
    ("Medium", 500.0),
    ("Semibold", 600.0),
    ("Bold", 700.0),
    ("Black", 900.0),
];

/// The outlines' file extension, and the characters that the variable font
/// draws otherwise.
const OTHERWISE: [(&str, &str); 2] = [
    ("ttf", "ʨҙ"),
    (
        "otf",
        "ªÑàáâãäåèéêëāăĐēĕėěŃŅŇŴŵǎǝǣǸǻǽǾǿȁȅȧɉɨʍʙʝʨΜΝέЍЙМаейѐёћѝѳҙӑӕӗә\
         ӢӣөḗḾṀṂṄṆṈẀẁẂẃẄẅạảấầẩẫậắằẳẵặẹẻẽếềểễệἐἑἒἓἔἕὲέ",
    ),
];

/// The face at `path`.
fn open(path: &Path) -> Arc<Face> {
    Arc::new(Face::parse(fs::read(path).unwrap().into(), 0).unwrap())
}

/// The coverage of `glyph`, and the pixels it takes.
/// O(as for [`FaceInstance::raster`] and [`raster::rasterize`]).
fn draw(
    instance: &FaceInstance,
    glyph: u16,
    scratch: &mut Scratch,
    lines: &mut Vec<Line>,
) -> (Raster, Vec<u8>) {
    lines.clear();
    let drawn = instance.raster(glyph, SIZE, [0.0; 2], Mode::None, scratch, lines);
    let Some(drawn) = drawn else {
        let nothing = Raster {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
        return (nothing, Vec::new());
    };
    let (area, rule) = (drawn.raster, FillRule::NonZero);
    let pixels = raster::rasterize(area.width, area.height, rule, drawn.overlap, lines);
    (area, pixels)
}

/// The most that a pixel differs between two drawings. O(p) for p pixels of
/// both.
fn differ(a: &(Raster, Vec<u8>), b: &(Raster, Vec<u8>)) -> u8 {
    let pixel = |(area, pixels): &(Raster, Vec<u8>), x: i32, y: i32| {
        let (x, y) = (x - area.x, y - area.y);
        let inside = (0..area.width as i32).contains(&x) && (0..area.height as i32).contains(&y);
        if inside {
            pixels[y as usize * area.width as usize + x as usize]
        } else {
            0
        }
    };
    let mut most = 0;
    for (area, _) in [a, b] {
        for y in area.y..area.y + area.height as i32 {
            for x in area.x..area.x + area.width as i32 {
                most = most.max(pixel(a, x, y).abs_diff(pixel(b, x, y)));
            }
        }
    }
    most
}

/// The characters that `variable` at `weight` draws or spaces otherwise than
/// `built`, the static font of that weight; the characters compared, all but
/// `otherwise`; and the most that a pixel differs. O(c) drawings for c
/// characters.
fn compare(
    variable: Arc<Face>,
    built: Arc<Face>,
    weight: f32,
    otherwise: &str,
) -> (Vec<String>, usize, u8) {
    let varied = FaceInstance::new(variable, &[(Tag::new(b"wght"), weight)]);
    let fixed = FaceInstance::new(built, &[]);
    let (mut scratch, mut lines) = (Scratch::default(), Vec::new());
    let (mut failed, mut compared, mut most) = (Vec::new(), 0, 0);
    for character in '\0'..=char::MAX {
        let (Some(a), Some(b)) = (varied.glyph(character), fixed.glyph(character)) else {
            continue;
        };
        if otherwise.contains(character) {
            continue;
        }
        compared += 1;
        let [here, there] = [(&varied, a), (&fixed, b)]
            .map(|(instance, glyph)| draw(instance, glyph, &mut scratch, &mut lines));
        let pixel = differ(&here, &there);
        most = most.max(pixel);
        let advance = varied.advance(a, &mut scratch) - fixed.advance(b, &mut scratch);
        if f32::from(pixel) > UNITS * 255.0 * SIZE / 1000.0 || advance.abs() > 1.0 {
            failed.push(format!(
                "{character:?}: a pixel is off by {pixel}, and the advance by {advance}"
            ));
        }
    }
    (failed, compared, most)
}

/// O(w × c) drawings for w weights and c characters.
fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/source-sans");
    if !data.is_dir() {
        println!("masters: not run: {} is absent", data.display());
        return ExitCode::SUCCESS;
    }
    let pairs: Vec<_> = OTHERWISE
        .into_iter()
        .flat_map(|format| WEIGHTS.map(|weight| (format, weight)))
        .collect();
    let mut failures = 0;
    let results = corpus::share(&pairs, |&((format, otherwise), (name, weight))| {
        let variable = open(&data.join(format!("VF/SourceSans3VF-Upright.{format}")));
        let folder = format.to_uppercase();
        let built = open(&data.join(format!("{folder}/SourceSans3-{name}.{format}")));
        compare(variable, built, weight, otherwise)
    });
    for (((format, _), (name, _)), (failed, compared, most)) in pairs.iter().zip(results) {
        for failure in failed.iter().take(40) {
            println!("FAILED: {name}.{format}: {failure}");
        }
        println!(
            "masters: {name}.{format}: {} characters compared, {} failed; no pixel is off by \
             more than {most} of 255",
            number(compared),
            number(failed.len())
        );
        failures += failed.len();
    }
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
