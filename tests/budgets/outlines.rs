//! The outline rows: `glyf` and CFF2 loads, light grid fitting, and the
//! atlas's hit.

use std::path::Path;

use faetype::atlas::{GlyphCache, Key, Kind};
use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::{Mode, Reference};
use faetype::outline::IDENTITY;
use faetype::tables::{Tag, glyf, i16_at, metrics, u16_at};

use crate::common::number;
use crate::counter::Counter;
use crate::face;
use crate::samples::{Measured, Recorder};
use crate::text::LATIN;

const REPETITIONS: usize = 10;

/// Real `glyf` faces without variations.
const GLYF_FACES: [&str; 3] = [
    "harfbuzz/test/api/fonts/NotoSans-Bold.ttf",
    "harfbuzz/test/api/fonts/OpenSans-Regular.ttf",
    "katex/fonts/KaTeX_Main-Regular.ttf",
];

/// The variable CFF2 faces of the test data, each a subset of a real
/// face: the Adobe Variable Font Prototype's a, b, c and W, A, V, and the
/// Arabic glyphs of a `rvrn` test face.
const CFF2_FACES: [&str; 3] = [
    "harfbuzz/test/api/fonts/AdobeVFPrototype.abc.otf",
    "harfbuzz/test/api/fonts/AdobeVFPrototype.WAV.gpos.otf",
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/TestRVRN-CFF2.otf",
];

/// A `glyf` face (Noto Sans Bold, fitted by outline analysis) and a CFF
/// face (Source Sans Pro, fitted by its stem hints).
const FIT_FACES: [&str; 2] = [
    "harfbuzz/test/api/fonts/NotoSans-Bold.ttf",
    "harfbuzz/test/api/fonts/SourceSansPro-Regular.otf",
];

/// The face fitted and rasterised for the atlas row.
pub const ATLAS_FACE: &str = "harfbuzz/test/api/fonts/OpenSans-Regular.ttf";

/// The glyph count of `face`'s `maxp`. O(1).
pub fn glyph_count(face: &Face) -> u16 {
    face.font()
        .table(Tag::new(b"maxp"))
        .and_then(|maxp| metrics::glyph_count(maxp).ok())
        .unwrap_or(0)
}

/// The distinct glyphs of `sentences` in `face`, in first use. O(c × g)
/// for c characters and g distinct glyphs.
pub fn glyphs(face: &Face, sentences: &[&str]) -> Vec<u16> {
    let mut glyphs = Vec::new();
    for c in sentences.iter().flat_map(|sentence| sentence.chars()) {
        if let Some(glyph) = face.glyph(c).filter(|glyph| !glyphs.contains(glyph)) {
            glyphs.push(glyph);
        }
    }
    glyphs
}

/// The simple glyphs of `face`'s `glyf` table with exactly `points`
/// points: one more than the last of their contours' end points. O(g) for
/// g glyphs.
fn glyphs_of_points(face: &Face, points: usize) -> Vec<u16> {
    let font = face.font();
    let (Some(head), Some(loca), Some(table)) = (
        font.table(Tag::new(b"head")),
        font.table(Tag::new(b"loca")),
        font.table(Tag::new(b"glyf")),
    ) else {
        return Vec::new();
    };
    let long = i16_at(head, 50).is_ok_and(|format| format == 1);
    let Ok(loca) = glyf::Loca::new(loca, long, glyph_count(face)) else {
        return Vec::new();
    };
    (0..glyph_count(face))
        .filter(|&glyph| {
            let Ok(Some(header)) = glyf::glyph(table, &loca, glyph) else {
                return false;
            };
            let contours = header.contours;
            contours > 0
                && u16_at(header.body, 2 * (contours as usize - 1))
                    .is_ok_and(|last| usize::from(last) + 1 == points)
        })
        .collect()
}

/// `FaceInstance::outline` of every simple glyph of 40 points of three real
/// `glyf` faces, in font units. O(f × g + n × r) for f faces of g glyphs
/// each and n glyphs of 40 points loaded r times.
pub fn outline_glyf(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let (mut scratch, mut commands) = (Scratch::default(), Vec::new());
    let mut count = 0;
    for path in GLYF_FACES {
        let instance = FaceInstance::new(face(data, path)?, &[]);
        for glyph in glyphs_of_points(instance.face(), 40) {
            loads(&mut recorder, &instance, glyph, &mut scratch, &mut commands)
                .map_err(|error| format!("{path} glyph {glyph}: {error}"))?;
            count += 1;
        }
    }
    if count == 0 {
        return Err("no glyph of 40 points".into());
    }
    Ok(recorder.finish(format!(
        "{} glyphs of 40 points of {}, {REPETITIONS} loads each",
        number(count),
        GLYF_FACES.join(", ")
    )))
}

/// [`REPETITIONS`] samples of loading `glyph` of `instance` in font units,
/// after a load that warms the instance's caches. O(r) loads for r
/// repetitions.
fn loads(
    recorder: &mut Recorder,
    instance: &FaceInstance,
    glyph: u16,
    scratch: &mut Scratch,
    commands: &mut Vec<faetype::outline::Command>,
) -> faetype::tables::Result<()> {
    instance.outline(glyph, IDENTITY, scratch, commands)?;
    for _ in 0..REPETITIONS {
        commands.clear();
        recorder.part("load", || {
            instance.outline(glyph, IDENTITY, scratch, commands)
        })?;
        recorder.end(1.0);
    }
    Ok(())
}

/// The user coordinates of each named instance of `face`, and of each
/// axis's minimum and maximum with the others at their defaults. O(n × a)
/// for n named instances and a axes.
fn locations(face: &Face) -> Vec<Vec<(Tag, f32)>> {
    let axes = face.axes();
    let mut out: Vec<Vec<(Tag, f32)>> = face
        .named_instances()
        .map(|instance| {
            axes.iter()
                .zip(&instance.coordinates)
                .map(|(axis, &value)| (axis.tag, value))
                .collect()
        })
        .collect();
    for axis in axes {
        out.push(vec![(axis.tag, axis.min)]);
        out.push(vec![(axis.tag, axis.max)]);
    }
    out
}

/// `FaceInstance::outline` of every glyph but `.notdef` of the test data's
/// variable CFF2 faces, at each named instance and each axis extreme.
/// O(f × l × g × r) loads for f faces, l locations, g glyphs, and r
/// repetitions.
pub fn outline_cff2(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let (mut scratch, mut commands) = (Scratch::default(), Vec::new());
    let mut count = 0;
    for path in CFF2_FACES {
        let face = face(data, path)?;
        for location in locations(&face) {
            let instance = FaceInstance::new(face.clone(), &location);
            if instance.coords().iter().all(|&coord| coord == 0) {
                continue;
            }
            for glyph in 1..glyph_count(&face) {
                loads(&mut recorder, &instance, glyph, &mut scratch, &mut commands)
                    .map_err(|error| format!("{path} glyph {glyph}: {error}"))?;
                count += 1;
            }
        }
    }
    if count == 0 {
        return Err("no variable CFF2 glyph".into());
    }
    Ok(recorder.finish(format!(
        "{} glyphs at named instances and axis extremes of {}, {REPETITIONS} loads each",
        number(count),
        CFF2_FACES.join(", ")
    )))
}

/// `FaceInstance::fitted_outline` under [`Mode::Light`] at 16 ppem of each
/// distinct glyph of [`LATIN`] in a `glyf` and a CFF face, less the plain
/// load of the same glyph, after a first fitted load that measures the
/// face's fitting metrics. O(f × g × r) fitted and plain loads for f
/// faces, g glyphs of the sentences, and r repetitions.
pub fn fit_light(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let (mut scratch, mut commands) = (Scratch::default(), Vec::new());
    let mut count = 0;
    for path in FIT_FACES {
        let instance = FaceInstance::new(face(data, path)?, &[]);
        for glyph in glyphs(instance.face(), &LATIN) {
            let fitted = |scratch: &mut Scratch, commands: &mut Vec<_>| {
                commands.clear();
                instance.fitted_outline(
                    glyph,
                    16.0,
                    Mode::Light(Reference::LATIN),
                    scratch,
                    commands,
                )
            };
            fitted(&mut scratch, &mut commands).map_err(|error| format!("{path}: {error}"))?;
            for _ in 0..REPETITIONS {
                commands.clear();
                let (load, _) = counter
                    .count(|| instance.outline(glyph, IDENTITY, &mut scratch, &mut commands));
                let _ = recorder.part("fitted load before the plain load's subtraction", || {
                    fitted(&mut scratch, &mut commands)
                });
                recorder.end_less(load as f64);
            }
            count += 1;
        }
    }
    Ok(recorder.finish(format!(
        "{} glyphs of the Latin sentences in {}, {REPETITIONS} times each",
        number(count),
        FIT_FACES.join(", ")
    )))
}

/// Drawing each sentence of [`LATIN`] from the atlas at 16 px and each of
/// four horizontal phases, a frame of `GlyphCache::find`s of its glyphs in
/// text order, per glyph, the cache holding every glyph of the sentences
/// at every phase. Each of [`CACHES`] caches has its own hash seed, which
/// sets which keys share a probe group. O(c × k + k²) for c caches and
/// k keys of all frames.
pub fn atlas_hit(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let instance = FaceInstance::new(face(data, ATLAS_FACE)?, &[]);
    let key = |glyph: u16, phase: u8| Key::Glyph {
        instance: instance.clone(),
        glyph,
        size: 64,
        phase,
        fit: Mode::None,
        embedded: false,
    };
    let mut frames: Vec<Vec<Key>> = Vec::new();
    for phase in 0..4 {
        for sentence in LATIN {
            let glyphs = sentence.chars().filter(|c| !c.is_whitespace());
            let frame = glyphs.filter_map(|c| instance.glyph(c));
            frames.push(frame.map(|glyph| key(glyph, phase)).collect());
        }
    }
    let entries = cache_entries(&frames);
    for _ in 0..CACHES {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        for key in frames.iter().flatten() {
            if cache.find(key).is_none() {
                cache
                    .insert(
                        key.clone(),
                        Kind::Coverage,
                        12,
                        16,
                        [0, -12],
                        &mut |_, _| true,
                    )
                    .ok_or("the atlas refused an entry")?;
            }
        }
        for frame in &frames {
            cache.begin_frame();
            let found = recorder.part("find", || frame.iter().all(|key| cache.find(key).is_some()));
            assert!(found, "every inserted key hits");
            recorder.end(frame.len() as f64);
        }
    }
    Ok(recorder.finish(format!(
        "{} frames of the Latin sentences' glyphs in {ATLAS_FACE} at 16 px and 4 phases, \
         {} entries, in {} caches",
        number(frames.len()),
        number(entries),
        number(CACHES)
    )))
}

/// Drawing [`KEPT_LINES`] lines again under their leases, per line: a frame of
/// `GlyphCache::renew`s. Each line has a sentence's letters of [`LATIN`] in a
/// coverage page and one picture in a colour page. O(f × l + g) for f frames, l
/// lines, and g letters.
pub fn atlas_kept(_: &Path, counter: &Counter) -> Result<Measured, String> {
    const FRAMES: usize = 1000;
    let mut recorder = Recorder::new(counter);
    let mut cache = GlyphCache::new();
    cache.begin_frame();
    let mut leases = Vec::new();
    for line in 0..KEPT_LINES {
        let mark = cache.mark();
        let letters = LATIN[line % LATIN.len()].chars().map(u64::from);
        let letters = letters.map(|letter| (letter, Kind::Coverage));
        for (id, kind) in letters.chain([(1 << 32, Kind::Color)]) {
            let key = Key::Picture(id);
            if cache.find(&key).is_none() {
                cache
                    .insert(key, kind, 12, 16, [0, -12], &mut |_, _| true)
                    .ok_or("the atlas refused an entry")?;
            }
        }
        leases.push(cache.lease(mark).ok_or("a line without a lease")?);
    }
    for _ in 0..FRAMES {
        cache.begin_frame();
        let renewed = recorder.part("renew", || leases.iter().all(|&lease| cache.renew(lease)));
        assert!(renewed, "no page was cleared");
        recorder.end(KEPT_LINES as f64);
    }
    Ok(recorder.finish(format!(
        "{} frames of {KEPT_LINES} lines, each of letters in one page and a picture in another",
        number(FRAMES)
    )))
}

/// The lines of 16 px text that a window 1.000 px tall shows.
const KEPT_LINES: usize = 48;

/// The distinct keys of `frames`. O(k²) for k keys.
fn cache_entries(frames: &[Vec<Key>]) -> usize {
    let mut distinct: Vec<&Key> = Vec::new();
    for key in frames.iter().flatten() {
        if !distinct.contains(&key) {
            distinct.push(key);
        }
    }
    distinct.len()
}

/// The caches the atlas row finds in, each with its own hash seed. A find
/// costs more for each bucket its key lies past its home, so a frame's
/// cost per glyph follows the seed. The P99 lies between 100 and 101:
/// over 8.192 caches, 1,73 % of the samples lie above 100 and 0,56 %
/// above 101 at `x86-64-v2`, shares whose standard deviations between
/// runs, 0,075 and 0,033 points, put the P99's 1 % nine or more of them
/// away. Over 128 caches, whose deviations the square root of the cache
/// count makes about eight times as large, 7 of 119 runs at the two CPU
/// levels gave 100 or 102.
const CACHES: usize = 8192;
