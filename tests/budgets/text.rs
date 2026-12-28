//! The text rows: shaping per script, the shaping cache's hit, paragraph
//! re-breaking, typing into a long text, and the `MATH` table's lookups and
//! stretching.

use std::path::Path;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance};
use faetype::layout::{Align, Faces, ParagraphLayout, ParagraphStyle, Style, StyleSpan};
use faetype::shape::{self, CONTEXT, Direction, Run, ShapeCache};
use faetype::tables::Tag;
use faetype::tables::math::{Axis, Constant, Corner, Stretched};
use faetype::tables::metrics;
use faetype::unicode::props::Script;
use faetype::unicode::segment::graphemes;

use crate::common::number;
use crate::counter::Counter;
use crate::face;
use crate::samples::{Measured, Recorder};

/// English sentences full of the `liga` ligatures (fi, fl, ff, ffi, ffl)
/// and kerning pairs (AV, To, Wa, Ye, …).
pub const LATIN: [&str; 6] = [
    "The office staff affirmed the final figures before the fluffy waffles arrived.",
    "AVATAR: Wavy Yellow Tower, Today at 7:30, near the Fjord Village.",
    "Effortless typography keeps official forms legible, and flawless kerning avoids gaps.",
    "Of all the fields we visited, the fifth one offered the finest wildflowers.",
    "Your quarterly report, VAT forms, and travel affidavits are filed with the office.",
    "Typesetters fix the spacing of pairs like AV, To, Wa, and Ye so that words look even.",
];

/// Hindi sentences, the first two article 1 of the Universal Declaration of
/// Human Rights, the rest with conjuncts, reph, and matras throughout.
pub const DEVANAGARI: [&str; 5] = [
    "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है।",
    "उन्हें बुद्धि और अन्तरात्मा की देन प्राप्त है और परस्पर उन्हें भाईचारे के भाव से बर्ताव करना चाहिये।",
    "हिन्दी भारत की राजभाषा है और देवनागरी लिपि में लिखी जाती है।",
    "क्षत्रिय, श्रद्धा, द्वार, प्रार्थना और कृष्ण जैसे शब्दों में संयुक्ताक्षर होते हैं।",
    "आज सुबह विद्यार्थियों ने पुस्तकालय में विज्ञान की नई पुस्तकें पढ़ीं।",
];

/// Arabic sentences, the first two article 1 of the Universal Declaration
/// of Human Rights.
pub const ARABIC: [&str; 5] = [
    "يولد جميع الناس أحرارًا متساوين في الكرامة والحقوق.",
    "وقد وهبوا عقلًا وضميرًا وعليهم أن يعامل بعضهم بعضًا بروح الإخاء.",
    "اللغة العربية من أكثر اللغات انتشارًا في العالم.",
    "تكتب الحروف العربية متصلة من اليمين إلى اليسار.",
    "ذهب الطلاب إلى المكتبة لقراءة الكتب الجديدة في الصباح.",
];

/// Japanese sentences, the first two article 1 of the Universal
/// Declaration of Human Rights.
pub const JAPANESE: [&str; 5] = [
    "すべての人間は、生まれながらにして自由であり、かつ、尊厳と権利とについて平等である。",
    "人間は、理性と良心とを授けられており、互いに同胞の精神をもって行動しなければならない。",
    "図書館で学生たちが新しい科学の本を読んでいる。",
    "昨夜の台風で電車が遅れ、駅は大勢の人で混雑した。",
    "春には桜が咲き、秋には紅葉が山を赤く染める。",
];

/// The Latin faces: Noto Sans Bold (`glyf`) and Source Sans Pro (CFF),
/// both with `GPOS` kerning and `liga`.
const LATIN_FACES: [&str; 2] = [
    "harfbuzz/test/api/fonts/NotoSans-Bold.ttf",
    "harfbuzz/test/api/fonts/SourceSansPro-Regular.otf",
];
/// Noto Sans Bold carries Devanagari too.
const DEVANAGARI_FACE: &str = "harfbuzz/test/api/fonts/NotoSans-Bold.ttf";
/// Mada, a variable Arabic face with `GPOS` kerning and marks.
const ARABIC_FACE: &str = "harfbuzz/test/api/fonts/Mada-VF.ttf";

const MATH_FACES: [&str; 2] = [
    "stix-two/fonts/static_otf/STIXTwoMath-Regular.otf",
    "lm-math/latinmodern-math-1959/otf/latinmodern-math.otf",
];

const REPETITIONS: usize = 10;

/// Fresh faces for [`shaping`], each with its own random hash seed for what a
/// face learns, so that a single seed does not swing the P99 past the budget
/// tolerance.
const SHAPING_FACES: usize = 60;

/// The pixel size text is shaped and math laid out at.
const SIZE: u16 = 16;

/// A script's sentences, the faces that shape them, and how.
struct Text {
    faces: &'static [&'static str],
    sentences: &'static [&'static str],
    script: Script,
    language: &'static str,
    direction: Direction,
}

const LATIN_TEXT: Text = Text {
    faces: &LATIN_FACES,
    sentences: &LATIN,
    script: Script::Latin,
    language: "en",
    direction: Direction::LeftToRight,
};
const DEVANAGARI_TEXT: Text = Text {
    faces: &[DEVANAGARI_FACE],
    sentences: &DEVANAGARI,
    script: Script::Devanagari,
    language: "hi",
    direction: Direction::LeftToRight,
};
const ARABIC_TEXT: Text = Text {
    faces: &[ARABIC_FACE],
    sentences: &ARABIC,
    script: Script::Arabic,
    language: "ar",
    direction: Direction::RightToLeft,
};

fn run<'a>(text: &'a str, range: std::ops::Range<usize>, of: &Text) -> Run<'a> {
    Run {
        text,
        range,
        script: of.script,
        language: of.language,
        direction: of.direction,
        size: SIZE,
    }
}

/// The instances of `text`'s faces at their defaults. O(f) parses for f
/// faces.
fn instances(data: &Path, text: &Text) -> Result<Vec<FaceInstance>, String> {
    text.faces
        .iter()
        .map(|path| Ok(FaceInstance::new(face(data, path)?, &[])))
        .collect()
}

/// Shaping each sentence of `text` as one run in each of its faces, per
/// glyph shaped, after the two runs from which on the face keeps all that it
/// learns of the sentence ([`first_runs`] counts them), in each of
/// [`SHAPING_FACES`] fresh faces so that the hash seeds of what a face learns
/// average out. A sentence that maps a character to `.notdef` is an error:
/// the face does not cover the text. O(f × s × r) shapings for f faces,
/// s sentences, and r fresh faces.
fn shaping(data: &Path, counter: &Counter, text: &Text) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    for _ in 0..SHAPING_FACES {
        for instance in instances(data, text)? {
            for sentence in text.sentences {
                let run = run(sentence, 0..sentence.len(), text);
                for _ in 0..2 {
                    let shaped = shape::shape(&instance, &run, &[]);
                    if shaped.glyphs.iter().any(|glyph| glyph.glyph == 0) {
                        return Err(format!(
                            "a face of {:?} lacks a glyph of {sentence:?}",
                            text.faces
                        ));
                    }
                }
                let shaped = recorder.part("shape", || shape::shape(&instance, &run, &[]));
                recorder.end(shaped.glyphs.len() as f64);
            }
        }
    }
    let sentences = text.sentences.len();
    Ok(recorder.finish(format!(
        "{sentences} sentences as runs in {}, {SHAPING_FACES} fresh faces each",
        text.faces.join(", ")
    )))
}

pub fn shape_latin(data: &Path, counter: &Counter) -> Result<Measured, String> {
    shaping(data, counter, &LATIN_TEXT)
}

pub fn shape_devanagari(data: &Path, counter: &Counter) -> Result<Measured, String> {
    shaping(data, counter, &DEVANAGARI_TEXT)
}

pub fn shape_arabic(data: &Path, counter: &Counter) -> Result<Measured, String> {
    shaping(data, counter, &ARABIC_TEXT)
}

/// The first two runs of each sentence of `text` in each of its faces, both
/// together, per sentence, in a face opened anew for each sample, which isn't
/// counted. They are all the work that [`shaping`] leaves out: the first
/// checks the face's tables and makes the recipe, and the second learns what
/// later runs skip. O(f × s × r) shapings and parses for f faces, s
/// sentences, and r repetitions.
fn first_runs(data: &Path, counter: &Counter, text: &Text) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    for sentence in text.sentences {
        let run = run(sentence, 0..sentence.len(), text);
        for _ in 0..REPETITIONS {
            for instance in instances(data, text)? {
                for part in ["first run", "second run"] {
                    recorder.part(part, || shape::shape(&instance, &run, &[]));
                }
                recorder.end(1.0);
            }
        }
    }
    let sentences = text.sentences.len();
    Ok(recorder.finish(format!(
        "{sentences} sentences as runs in {}, {REPETITIONS} times each",
        text.faces.join(", ")
    )))
}

pub fn first_runs_latin(data: &Path, counter: &Counter) -> Result<Measured, String> {
    first_runs(data, counter, &LATIN_TEXT)
}

pub fn first_runs_devanagari(data: &Path, counter: &Counter) -> Result<Measured, String> {
    first_runs(data, counter, &DEVANAGARI_TEXT)
}

pub fn first_runs_arabic(data: &Path, counter: &Counter) -> Result<Measured, String> {
    first_runs(data, counter, &ARABIC_TEXT)
}

/// The bytes of `text` a cache hit on `range` compares: the run with up to
/// [`CONTEXT`] characters on each side, as the cache keys it. O(context).
fn compared(text: &str, range: &std::ops::Range<usize>) -> usize {
    let start = text[..range.start]
        .char_indices()
        .rev()
        .nth(CONTEXT - 1)
        .map_or(0, |(at, _)| at);
    let after = &text[range.end..];
    let end = range.end
        + after
            .char_indices()
            .nth(CONTEXT)
            .map_or(after.len(), |(at, _)| at);
    end - start
}

/// A hit of the shaping cache on each sentence of each script's paragraph,
/// a run within it with its neighbours as context, less the allowance of
/// one instruction per 8 bytes of text compared, so that the remainder
/// meets the per-run part of the ceiling, in each of [`CACHES`] caches:
/// each has its own hash seed, which sets which runs' entries lie past
/// their homes. O(c × s × r) hits for c caches, s sentences, and r
/// repetitions, after c × s shapings.
pub fn shape_cache_hit(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let mut texts = Vec::new();
    for text in [&LATIN_TEXT, &DEVANAGARI_TEXT, &ARABIC_TEXT] {
        let instance = instances(data, text)?.remove(0);
        texts.push((text, instance, text.sentences.join(" ")));
    }
    for _ in 0..CACHES {
        let mut cache = ShapeCache::new();
        for (text, instance, paragraph) in &texts {
            let mut start = 0;
            for sentence in text.sentences {
                let range = start..start + sentence.len();
                start = range.end + 1;
                let bytes = compared(paragraph, &range) as f64;
                let run = run(paragraph, range, text);
                let shaped = cache.shape(instance, &run, &[]);
                for _ in 0..REPETITIONS {
                    let hit = recorder.part("hit before the allowance", || {
                        cache.shape(instance, &run, &[])
                    });
                    assert!(Arc::ptr_eq(&hit, &shaped), "a repeated run hits the cache");
                    recorder.end_less(bytes / 8.0);
                }
            }
        }
    }
    let runs: usize = texts.iter().map(|(text, ..)| text.sentences.len()).sum();
    Ok(recorder.finish(format!(
        "{} sentence runs of a Latin, a Devanagari, and an Arabic paragraph, \
         {REPETITIONS} hits each, in {} caches",
        number(runs),
        number(CACHES)
    )))
}

/// The caches the shaping cache row hits in, each with its own hash seed.
/// A hit costs 10 instructions more for each bucket its entry lies past
/// its home, as the longest run's does in about 43 % of the caches at the
/// table's greatest load, a half. The P99 falls on that run one bucket
/// past its home, with 0,84 % of the samples above it in expectation, so
/// near the P99's 1 % that 512 caches would put more above it in about
/// one run in twenty, moving the P99 by up to 7; with 8.192 that 1 % lies
/// over six standard deviations away.
const CACHES: usize = 8192;

/// The widths in pixels a resized paragraph is broken at, widest first.
const WIDTHS: [f32; 8] = [720.0, 560.0, 440.0, 360.0, 300.0, 240.0, 180.0, 120.0];

/// `paragraph` in `instance` at [`SIZE`], as text of `text`'s language.
fn span(paragraph: &str, instance: &FaceInstance, text: &Text) -> StyleSpan {
    StyleSpan {
        range: 0..paragraph.len(),
        style: Style {
            language: text.language.to_string(),
            ..Style::new(Faces::Chain(vec![instance.clone()]), f32::from(SIZE))
        },
    }
}

/// `ParagraphLayout::rebreak` of a Latin, a Devanagari, and an Arabic
/// paragraph laid out at 16 px in their faces, at each of [`WIDTHS`] in
/// turn as a resize breaks it, after a first pass over them, which shapes
/// the pieces unsafe breaks cut into the cache, per grapheme cluster of
/// the paragraph. O(t × w × r) re-breaks for t paragraphs, w
/// widths, and r repetitions.
pub fn rebreak(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let mut clusters = Vec::new();
    for text in [&LATIN_TEXT, &DEVANAGARI_TEXT, &ARABIC_TEXT] {
        let instance = instances(data, text)?.remove(0);
        let paragraph = text.sentences.join(" ");
        let spans = [span(&paragraph, &instance, text)];
        let mut cache = ShapeCache::new();
        let mut layout = ParagraphLayout::new(
            &mut cache,
            &paragraph,
            &spans,
            &ParagraphStyle {
                max_width: WIDTHS[0],
                ..ParagraphStyle::default()
            },
        );
        let count = graphemes(&paragraph).count() - 1;
        for width in WIDTHS {
            layout.rebreak(&mut cache, width, None, Align::Start);
        }
        for _ in 0..REPETITIONS {
            for width in WIDTHS {
                recorder.part("re-break", || {
                    layout.rebreak(&mut cache, width, None, Align::Start)
                });
                recorder.end(count as f64);
            }
        }
        clusters.push(number(count));
    }
    Ok(recorder.finish(format!(
        "a Latin, a Devanagari, and an Arabic paragraph of {} clusters, at {} widths, \
         {REPETITIONS} times each",
        clusters.join(", "),
        WIDTHS.len()
    )))
}

/// How many paragraphs the text that is typed into has.
const PARAGRAPHS: usize = 200;

/// `ParagraphLayout::edit` putting a letter into the middle one of
/// [`PARAGRAPHS`] paragraphs alike, each of the Latin sentences in lines of
/// `WIDTHS[1]`, in each of the Latin faces, after every character of it in
/// turn, each letter taken out again before the next, per grapheme cluster of
/// that paragraph. O(f × c) edits for f faces and the paragraph's c clusters.
pub fn keystroke(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let paragraph = LATIN.join(" ") + "\n";
    let text = paragraph.repeat(PARAGRAPHS);
    let start = paragraph.len() * (PARAGRAPHS / 2);
    let count = graphemes(&paragraph).count() - 1;
    for instance in instances(data, &LATIN_TEXT)? {
        let (whole, letter) = [&text, "e"]
            .map(|text| [span(text, &instance, &LATIN_TEXT)])
            .into();
        let mut cache = ShapeCache::new();
        let mut layout = ParagraphLayout::new(
            &mut cache,
            &text,
            &whole,
            &ParagraphStyle {
                max_width: WIDTHS[1],
                ..ParagraphStyle::default()
            },
        );
        for at in start + 1..start + paragraph.len() {
            recorder.part("edit", || layout.edit(&mut cache, at..at, "e", &letter));
            recorder.end(count as f64);
            layout.edit(&mut cache, at..at + 1, "", &[]);
        }
    }
    Ok(recorder.finish(format!(
        "a letter after each character of the middle of {PARAGRAPHS} Latin paragraphs of {} \
         clusters in {} faces",
        number(count),
        LATIN_FACES.len()
    )))
}

/// Each `MATH` face's instance at its defaults with its glyph count. O(f)
/// parses for f faces.
fn math_faces(data: &Path) -> Result<Vec<(FaceInstance, u16)>, String> {
    MATH_FACES
        .iter()
        .map(|path| {
            let face: Arc<Face> = face(data, path)?;
            let glyphs = face
                .font()
                .table(Tag::new(b"maxp"))
                .and_then(|maxp| metrics::glyph_count(maxp).ok())
                .ok_or(format!("{path} has no glyph count"))?;
            Ok((FaceInstance::new(face, &[]), glyphs))
        })
        .collect()
}

/// Every length constant of STIX Two Math and Latin Modern Math, and each
/// kern list's kern at its middle correction height, each a lookup from
/// the table at 16 px. O(f × (k + g) × r) lookups for f faces, k
/// constants, g glyphs, and r repetitions.
pub fn math_lookup(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let (mut constants, mut kerns) = (0, 0);
    for (instance, glyphs) in math_faces(data)? {
        let table = instance
            .math(f32::from(SIZE))
            .ok_or("a math face without MATH")?;
        for constant in Constant::ALL {
            for _ in 0..REPETITIONS {
                recorder.part("constant", || table.constants().map(|c| c.get(constant)));
                recorder.end(1.0);
            }
            constants += 1;
        }
        let info = table.glyph_info();
        for glyph in 0..glyphs {
            for corner in [
                Corner::TopRight,
                Corner::TopLeft,
                Corner::BottomRight,
                Corner::BottomLeft,
            ] {
                let Some(kern) = info.kern(glyph, corner) else {
                    continue;
                };
                let height = match kern.height_count() {
                    0 => 0.0,
                    n => kern.height(n / 2),
                };
                for _ in 0..REPETITIONS {
                    recorder.part("kern", || table.glyph_info().kern_at(glyph, corner, height));
                    recorder.end(1.0);
                }
                kerns += 1;
            }
        }
    }
    Ok(recorder.finish(format!(
        "{} constants and {} kern lists of {}, {REPETITIONS} lookups each",
        number(constants),
        number(kerns),
        MATH_FACES.join(", ")
    )))
}

/// The repetitions `stretch` gives `glyph` for `target`, 0 for no
/// assembly. O(as for `MathTable::stretch`).
fn repetitions(
    table: &faetype::tables::math::MathTable,
    glyph: u16,
    axis: Axis,
    target: f32,
) -> u32 {
    match table.stretch(glyph, axis, target) {
        Stretched::Assembly(assembly) => assembly.repetitions(),
        _ => 0,
    }
}

/// `stretch` of every glyph of STIX Two Math and Latin Modern Math whose
/// construction assembles, to the least target, found by doubling and
/// bisection, that its assembly reaches with each extender repeated 10
/// times. O(g × (d + 64 + r)) stretches for g glyphs, d doublings of the
/// target, 64 bisection steps, and r repetitions.
pub fn math_stretch(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let mut constructions = 0;
    for (instance, glyphs) in math_faces(data)? {
        let table = instance
            .math(f32::from(SIZE))
            .ok_or("a math face without MATH")?;
        let variants = table.variants();
        for glyph in 0..glyphs {
            for axis in [Axis::Vertical, Axis::Horizontal] {
                let assembles = variants
                    .construction(glyph, axis)
                    .and_then(|construction| construction.assembly())
                    .is_some();
                if !assembles {
                    continue;
                }
                let mut high = f32::from(SIZE);
                while repetitions(&table, glyph, axis, high) < 10 && high < 1e7 {
                    high *= 2.0;
                }
                if repetitions(&table, glyph, axis, high) < 10 {
                    continue;
                }
                let mut low = 0.0;
                for _ in 0..64 {
                    let middle = (low + high) / 2.0;
                    if repetitions(&table, glyph, axis, middle) >= 10 {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                if repetitions(&table, glyph, axis, high) != 10 {
                    continue;
                }
                for _ in 0..REPETITIONS {
                    recorder.part("stretch", || table.stretch(glyph, axis, high));
                    recorder.end(1.0);
                }
                constructions += 1;
            }
        }
    }
    if constructions == 0 {
        return Err("no construction stretches to 10 repetitions".into());
    }
    Ok(recorder.finish(format!(
        "{} constructions of {} stretched to 10 repetitions, {REPETITIONS} times each",
        number(constructions),
        MATH_FACES.join(", ")
    )))
}
