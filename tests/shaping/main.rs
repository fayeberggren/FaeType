//! Shaping conformance of `faetype::shape`, on HarfBuzz's test data and on that
//! of `tests/data/shaping`.

#[path = "../common/mod.rs"]
mod common;
mod runner;

use std::ops::Range;
use std::sync::Arc;

use faetype::face::FaceInstance;
use faetype::shape::{
    Direction, Feature, Run, ShapeCache, ShapedRun, native_direction, shape, shape_holding,
};

const LONG: &str = "a long syllable, whose letters keep their own clusters here";
const DOWN: &str = "kern is not read in vertical runs (vertical.md, Positions)";
const FORMS: &str = "vertical presentation forms are not used (vertical.md, Features)";
const MIRROR: &str = "a stretched mark from left to right, here the mirror image of right to left";

/// Lines that show a choice of FæType's own, each with its reason.
const EXCLUDED_LINES: &[(&str, &str)] = &[
    (
        "../fonts/8116e5d8fedfbec74e45dc350d2416d810bed8c4.ttf;--no-positions;U+091F,U+094D,\
         U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,\
         U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,\
         U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,\
         U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,\
         U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,U+091F,U+094D,\
         U+091F,U+094D,U+091F,U+094D,U+091F,U+093F;",
        LONG,
    ),
    (
        "../fonts/507637795ce4f2975593da54d12b46f76c7cc4cc.ttf;--direction=l;U+0891,U+0661,\
         U+0662,U+0663,U+0664,U+066B;",
        MIRROR,
    ),
    (
        "../fonts/86a531ec997c2c3fabf0456c500515f615d78564.ttf;--font-funcs=ot --script=arab \
         --direction=ltr --font-size=1000;U+0891,U+0661,U+0661,U+0661,U+0661,U+0661;",
        MIRROR,
    ),
    (
        "../fonts/86a531ec997c2c3fabf0456c500515f615d78564.ttf;--font-funcs=ot --script=arab \
         --direction=ltr --font-size=2000;U+0891,U+0661,U+0661,U+0661,U+0661,U+0661;",
        MIRROR,
    ),
    (
        "../fonts/morx-long-language-tag.ttf;--no-glyph-names \
         --language=sssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss-sub;41;",
        "a language tag that HarfBuzz compares in part",
    ),
    (
        "../fonts/NotoSans-VF.abc.ttf;--direction=t --font-size=2000;U+0062,U+0063;",
        "half of an odd advance, rounded at the scaled size, in font units here",
    ),
    (
        "../fonts/ba51123c80fa9526c9c3032cd41c22700a4bc3e2.ttf;--show-extents --direction=ttb;",
        "a mark above, whose way HarfBuzz halves (vertical.md, Marks without GPOS)",
    ),
    (
        "../fonts/mvar-huge-ascender.ttf;--no-glyph-names --direction=ttb",
        "metrics that FæType clamps (design.md, Tables)",
    ),
    (
        "../fonts/2681c1c72d6484ed3410417f521b1b819b4e2392.ttf;--no-clusters --no-positions \
         --direction=t;",
        FORMS,
    ),
    (
        "../fonts/2681c1c72d6484ed3410417f521b1b819b4e2392.ttf;--no-clusters --no-positions \
         --direction=b;",
        FORMS,
    ),
    (
        "../fonts/e671efb00d233d04699b796e0495015fa4e73335.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=1000 --features=vkrn=1;",
        DOWN,
    ),
    (
        "../fonts/e671efb00d233d04699b796e0495015fa4e73335.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=1000 --features=vkrn[0:2];",
        DOWN,
    ),
    (
        "../fonts/e671efb00d233d04699b796e0495015fa4e73335.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=2000 --features=vkrn=1;",
        DOWN,
    ),
    (
        "../fonts/e671efb00d233d04699b796e0495015fa4e73335.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=2000 --features=vkrn[0:2];",
        DOWN,
    ),
    (
        "../fonts/3e5f05f2524819d989682a3ee8d8c108d06cc190.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=1000 --features=vkrn=1;",
        DOWN,
    ),
    (
        "../fonts/3e5f05f2524819d989682a3ee8d8c108d06cc190.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=1000 --features=vkrn[0:2];",
        DOWN,
    ),
    (
        "../fonts/3e5f05f2524819d989682a3ee8d8c108d06cc190.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=2000 --features=vkrn=1;",
        DOWN,
    ),
    (
        "../fonts/3e5f05f2524819d989682a3ee8d8c108d06cc190.ttf;--shapers=ot --font-funcs=ot \
         --direction=ttb --font-size=2000 --features=vkrn[0:2];",
        DOWN,
    ),
];

/// Lines whose runs can't be cut wherever a cluster has no flag, by their start.
const UNCUT: &[&str] = &[
    // They spend their work.
    "../fonts/spent-",
    // A record changes a glyph behind the input of its rule.
    "../fonts/shrink-last.ttf;",
    // A subtable of `morx` acts because of a glyph elsewhere.
    "../fonts/state-loop.ttf;",
    "../fonts/state-other.ttf;",
    // The table `kern` takes a mark as the first of a pair where a run begins.
    "../fonts/kern-plain.ttf;--show-flags;U+006D,U+007A,U+006D,U+0062;",
];

/// Cuts the run before each cluster without the flag and shapes both pieces
/// (`Breaking lines`), asks a cache for it twice, and shapes it with all that a
/// run can keep and with nothing. O(clusters × shaping).
fn check(
    line: &str,
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    shaped: &ShapedRun,
) -> Option<String> {
    let mut cache = ShapeCache::new();
    let kept = cache.shape(instance, run, features);
    if *kept != *shaped || !Arc::ptr_eq(&kept, &cache.shape(instance, run, features)) {
        return Some("the cache gives another result".into());
    }
    for most in [0, usize::MAX] {
        if shape_holding(most, instance, run, features) != *shaped {
            return Some(format!("with {most} bytes kept the result is another"));
        }
    }
    let native = native_direction(run.script);
    if native.is_some_and(|native| native != run.direction && !run.direction.is_vertical())
        || features.iter().any(|feature| feature.range.is_some())
        || UNCUT.iter().any(|start| line.starts_with(start))
    {
        return None;
    }
    let first = shaped.glyphs.iter().map(|glyph| glyph.cluster).min()?;
    let mut whole = shaped.glyphs.clone();
    whole
        .iter_mut()
        .for_each(|glyph| glyph.unsafe_to_break = false);
    for cluster in shaped.glyphs.chunk_by(|a, b| a.cluster == b.cluster) {
        let at = cluster[0].cluster;
        if cluster[0].unsafe_to_break || at == first {
            continue;
        }
        let middle = run.range.start + at as usize;
        let piece = |range: Range<usize>, more: u32| {
            let run = Run {
                range,
                ..run.clone()
            };
            let mut glyphs = shape(instance, &run, features).glyphs;
            for glyph in &mut glyphs {
                glyph.unsafe_to_break = false;
                glyph.cluster += more;
            }
            glyphs
        };
        let left = piece(run.range.start..middle, 0);
        let right = piece(middle..run.range.end, at);
        let pieces = match run.direction {
            Direction::LeftToRight | Direction::TopToBottom => [left, right].concat(),
            Direction::RightToLeft | Direction::BottomToTop => [right, left].concat(),
        };
        if pieces != whole {
            return Some(format!("breaks before {at}: {pieces:?} for {whole:?}"));
        }
    }
    None
}

fn main() -> std::process::ExitCode {
    runner::run()
}
