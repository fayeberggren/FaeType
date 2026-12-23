//! Runs shaped again in other ways, which must give the same, for the suites that
//! shape many.

use std::ops::Range;
use std::sync::Arc;

use faetype::face::FaceInstance;
use faetype::shape::{Direction, Feature, Run, ShapeCache, ShapedGlyph, ShapedRun};
use faetype::shape::{shape, shape_holding};

/// Whether `run` gives `shaped` through `cache` too, twice the same one, and with
/// nothing and with all that a run can learn. O(what shaping it costs).
pub fn again(
    cache: &mut ShapeCache,
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    shaped: &ShapedRun,
) -> Result<(), String> {
    let kept = cache.shape(instance, run, features);
    if *kept != *shaped || !Arc::ptr_eq(&kept, &cache.shape(instance, run, features)) {
        return Err("the cache gives another result".into());
    }
    for most in [0, usize::MAX] {
        if shape_holding(most, instance, run, features) != *shaped {
            return Err(format!("another result with {most} bytes learnt"));
        }
    }
    Ok(())
}

/// The clusters of `glyphs` that a line can begin at, in their order, without the
/// one that the run begins at. O(glyphs).
pub fn breaks(glyphs: &[ShapedGlyph]) -> Vec<u32> {
    let first = glyphs.iter().map(|glyph| glyph.cluster).min();
    let safe = |glyph: &&ShapedGlyph| !glyph.unsafe_to_break && Some(glyph.cluster) != first;
    let safe = glyphs.iter().filter(safe);
    let mut places: Vec<u32> = safe.map(|glyph| glyph.cluster).collect();
    places.dedup();
    places
}

/// Whether `run` cut before its cluster `at` gives `whole`, its glyphs, in two
/// pieces, but for their flags. O(what shaping it costs).
pub fn cut(
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    whole: &[ShapedGlyph],
    at: u32,
) -> Result<(), String> {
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
    let left = piece(run.range.start..middle, 0);
    let right = piece(middle..run.range.end, at);
    let pieces = match run.direction {
        Direction::LeftToRight | Direction::TopToBottom => [left, right].concat(),
        Direction::RightToLeft | Direction::BottomToTop => [right, left].concat(),
    };
    // Eight glyphs from `first` on, without flags.
    let from = |glyphs: &[ShapedGlyph], first: usize| -> Vec<ShapedGlyph> {
        let mut some: Vec<ShapedGlyph> = glyphs.iter().skip(first).take(8).copied().collect();
        some.iter_mut()
            .for_each(|glyph| glyph.unsafe_to_break = false);
        some
    };
    let blocks = (0..pieces.len().max(whole.len())).step_by(8);
    for first in blocks {
        let (pieces, whole) = (from(&pieces, first), from(whole, first));
        if pieces != whole {
            return Err(format!(
                "cut before {at}, from glyph {first}: {pieces:?} for {whole:?}"
            ));
        }
    }
    Ok(())
}
