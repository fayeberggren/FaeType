//! Random runs, which must keep what `faetype::shape` promises of every run.

use std::ops::Range;
use std::sync::Arc;

use faetype::face::FaceInstance;
use faetype::shape::{
    CONTEXT, Direction, Feature, Run, ShapeCache, ShapedGlyph, native_direction, shape,
    shape_holding,
};
use faetype::unicode::props::GeneralCategory::Nd;
use faetype::unicode::props::{self, Script};

use crate::counter::Counter;
use crate::fonts::Fonts;
use crate::random::Random;
use crate::text::{self, one};

/// The most instructions a run may take for each unit of its work, twice the
/// 400 to 800 of one that spends all it may.
const UNIT: u64 = 1_600;

/// Shapes a few runs of a text through one cache, and checks each.
/// O(runs × what shaping one costs).
pub fn check(fonts: &Fonts, random: &mut Random) {
    let font = fonts.one(random);
    let (instance, whole) = font.instance(random);
    let text = text::text(random, fonts, &[font], 8);
    let mut cache = ShapeCache::new();
    for _ in 0..3 {
        let run = any_run(random, fonts, &text);
        let features = text::features(random, font, run.range.len());
        let of = |instance: &FaceInstance| format!("{:?} at {:?}", font.path, instance.coords());
        let what = || format!("{}, whole: {whole}, {run:?}, {features:?}", of(&instance));
        let shaped = shape(&instance, &run, &features);
        if text.get(run.range.clone()).is_none_or(str::is_empty) {
            assert!(shaped.glyphs.is_empty(), "{}", what());
            continue;
        }
        if let Err(why) = sound(&run, &shaped.glyphs) {
            panic!("{why}: {}, {} glyphs", what(), shaped.glyphs.len());
        }
        let kept = cache.shape(&instance, &run, &features);
        assert!(*kept == shaped, "through a cache: {}", what());
        let again = cache.shape(&instance, &run, &features);
        assert!(Arc::ptr_eq(&kept, &again), "not kept: {}", what());
        for most in [0, usize::MAX] {
            let held = shape_holding(most, &instance, &run, &features);
            assert!(held == shaped, "with {most} bytes learnt: {}", what());
        }
        let (spent, near) = counted(|| shape(&instance, &nearby(&run), &features));
        assert!(near == shaped, "without what is far off: {}", what());
        let units = 65_000 * text[run.range.clone()].chars().count() as u64 + 10_000;
        assert!(spent <= UNIT * units, "{spent} instructions: {}", what());
        let ranges = features.iter().any(|feature| feature.range.is_some());
        if !ranges && !by_letters(&run) && !font.is_uncut(whole) {
            cut(random, &instance, &run, &features, &shaped.glyphs)
                .unwrap_or_else(|why| panic!("{why}: {}", what()));
        }
    }
}

thread_local! {
    /// Counts the thread's instructions, where anything does.
    static COUNTER: Option<Counter> = Counter::open().ok();
}

/// The instructions that `work` takes, or 0 where nothing counts them, and its
/// result.
fn counted<T>(work: impl FnOnce() -> T) -> (u64, T) {
    COUNTER.with(|counter| match counter {
        Some(counter) => counter.count(work),
        None => (0, work()),
    })
}

/// A run of `text`: mostly of whole characters, in its first script, and in
/// that script's direction, or a sixth against it, and a third vertical. O(text).
fn any_run<'a>(random: &mut Random, fonts: &Fonts, text: &'a str) -> Run<'a> {
    let mut ends = [0, text.len()];
    if random.below(2) == 0 {
        ends = ends.map(|_| random.below(text.len() + 2));
        if random.below(16) > 0 {
            ends = ends.map(|end| text.floor_char_boundary(end));
            ends.sort();
        }
    }
    let range = ends[0]..ends[1];
    let common = [Script::Common, Script::Inherited, Script::Unknown];
    let scripts = text.get(range.clone()).unwrap_or_default().chars();
    let mut scripts = scripts.map(|c| props::get(c).script);
    let script = match scripts.find(|script| !common.contains(script)) {
        Some(script) if random.below(8) > 0 => script,
        _ => fonts.characters[random.below(fonts.characters.len())].0,
    };
    let any = one(random, &[Direction::LeftToRight, Direction::RightToLeft]);
    let native = native_direction(script).unwrap_or(any);
    let against = match native {
        Direction::LeftToRight => Direction::RightToLeft,
        _ => Direction::LeftToRight,
    };
    let (down, up) = (Direction::TopToBottom, Direction::BottomToTop);
    Run {
        text,
        range,
        script,
        language: text::language(random),
        direction: one(random, &[native, native, native, against, down, up]),
        size: one(random, &[0, 12, 65_535]),
    }
}

/// `run` with no more of the text around it than counts. O(1).
fn nearby<'a>(run: &Run<'a>) -> Run<'a> {
    let Range { start, end } = run.range;
    let bytes = |characters: &mut dyn Iterator<Item = char>| -> usize {
        characters.take(CONTEXT).map(char::len_utf8).sum()
    };
    let before = bytes(&mut run.text[..start].chars().rev());
    let behind = bytes(&mut run.text[end..].chars());
    Run {
        text: &run.text[start - before..end + behind],
        range: before..before + run.range.len(),
        ..run.clone()
    }
}

/// Whether `glyphs` can be those of `run`, which has characters: their clusters
/// begin at characters of it, in the order of its direction, each with one flag,
/// and there are no more of them than a run may have. O(glyphs).
fn sound(run: &Run, glyphs: &[ShapedGlyph]) -> Result<(), &'static str> {
    let text = &run.text[run.range.clone()];
    let begins = |glyph: &ShapedGlyph| {
        let at = glyph.cluster as usize;
        at < text.len() && text.is_char_boundary(at)
    };
    if !glyphs.iter().all(begins) {
        return Err("a cluster at no character");
    }
    if !glyphs.is_sorted_by(|one, next| match run.direction {
        Direction::LeftToRight | Direction::TopToBottom => one.cluster <= next.cluster,
        Direction::RightToLeft | Direction::BottomToTop => one.cluster >= next.cluster,
    }) {
        return Err("clusters out of order");
    }
    if glyphs
        .iter()
        .any(|glyph| match run.direction.is_vertical() {
            true => glyph.x_advance != 0,
            false => glyph.y_advance != 0,
        })
    {
        return Err("an advance across the line");
    }
    let mut clusters = glyphs.chunk_by(|one, next| one.cluster == next.cluster);
    if !clusters.all(|cluster| {
        let flag = cluster[0].unsafe_to_break;
        cluster.iter().all(|glyph| glyph.unsafe_to_break == flag)
    }) {
        return Err("a cluster of two flags");
    }
    if glyphs.len() > 400 * text.chars().count() + 10_000 {
        return Err("more glyphs than a run may have");
    }
    Ok(())
}

/// Whether the direction that `run` is shaped in depends on its letters
/// (`run.md`, Directions). O(text).
fn by_letters(run: &Run) -> bool {
    let counts = |c| matches!(c, '\u{1F1E6}'..='\u{1F1FF}') || props::get(c).general_category == Nd;
    run.direction == Direction::LeftToRight
        && native_direction(run.script) == Some(Direction::RightToLeft)
        && run.text[run.range.clone()].contains(counts)
}

/// Whether `run` cut before one of the clusters that a line can begin at gives
/// `whole`, its glyphs, in two pieces. O(what shaping it costs).
fn cut(
    random: &mut Random,
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    whole: &[ShapedGlyph],
) -> Result<(), String> {
    // A run with fewer glyphs than any may have did not meet that limit.
    if whole.len() >= 10_000 {
        return Ok(());
    }
    let first = whole.iter().map(|glyph| glyph.cluster).min();
    let safe = |glyph: &&ShapedGlyph| !glyph.unsafe_to_break && Some(glyph.cluster) != first;
    let mut places: Vec<u32> = whole
        .iter()
        .filter(safe)
        .map(|glyph| glyph.cluster)
        .collect();
    places.dedup();
    if places.is_empty() {
        return Ok(());
    }
    let at = one(random, &places);
    let middle = run.range.start + at as usize;
    let piece = |range: Range<usize>, more: u32| {
        let run = Run {
            range,
            ..run.clone()
        };
        let mut glyphs = shape(instance, &run, features).glyphs;
        glyphs.iter_mut().for_each(|glyph| glyph.cluster += more);
        glyphs
    };
    let mut pieces = [
        piece(run.range.start..middle, 0),
        piece(middle..run.range.end, at),
    ];
    if matches!(
        run.direction,
        Direction::RightToLeft | Direction::BottomToTop
    ) {
        pieces.reverse();
    }
    let plain = |glyphs: &[ShapedGlyph]| -> Vec<ShapedGlyph> {
        let unsafe_to_break = false;
        let glyphs = glyphs.iter();
        glyphs
            .map(|&glyph| ShapedGlyph {
                unsafe_to_break,
                ..glyph
            })
            .collect()
    };
    let (pieces, whole) = (plain(&pieces.concat()), plain(whole));
    let differ = |index: &usize| pieces.get(*index) != whole.get(*index);
    if let Some(first) = (0..pieces.len().max(whole.len())).find(differ) {
        let part = |glyphs: &[ShapedGlyph]| -> Vec<ShapedGlyph> {
            glyphs.iter().skip(first).take(8).copied().collect()
        };
        let (pieces, whole) = (part(&pieces), part(&whole));
        return Err(format!(
            "cut before {at}, from glyph {first}: {pieces:?} for {whole:?}"
        ));
    }
    Ok(())
}
