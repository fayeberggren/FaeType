//! Shaping conformance of `faetype::shape`, on HarfBuzz's test data and on that
//! of `tests/data/shaping`.

#[path = "../common/again.rs"]
mod again;
#[path = "../common/mod.rs"]
mod common;
mod runner;

use again::{again, breaks, cut};
use faetype::face::FaceInstance;
use faetype::shape::{Feature, Run, ShapeCache, ShapedRun};

const LONG: &str = "a long syllable, whose letters keep their own clusters here";
const DOWN: &str =
    "a pair that kern moves apart where HarfBuzz closes it up (vertical.md, Kerning)";
const MIRROR: &str = "a stretched mark from left to right, here the mirror image of right to left";

/// Lines that must give another output than the one they expect, by a rule of
/// FæType's own.
const OWN_LINES: &[(&str, &str)] = &[
    // The ligature stands whole beside others whose offsets lead outside the table
    // (T2). HarfBuzz uses none of them. HarfRust, DirectWrite and Uniscribe give
    // this output too, as the file says.
    (
        "../fonts/HarfBust.ttf;;U+0048,U+0061,U+0072,U+0066,U+0042,U+0075,U+0073,U+0074;",
        "[harfbuzz=0+1671]",
    ),
];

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
    // Against a right-to-left script, a piece of digits without letters is shaped
    // as asked (`run.md`, Directions).
    "../fonts/b082211be29a3e2cf91f0fd43497e40b2a27b344.ttf;--direction=ltr --script=arab;U+06DD,\
     U+0661,U+0662,U+0628;",
    "../../../../../target/data/harfbuzz/test/api/fonts/NotoSans-Bold.ttf;--script=hebr \
     --direction=ltr;U+0061,U+0031,U+2044,U+0032;",
];

/// Shapes the run again in other ways ([`again`]), and in two pieces, cut before
/// each cluster without the flag (`Breaking lines`). O(clusters × shaping).
fn check(
    line: &str,
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    shaped: &ShapedRun,
) -> Result<(), String> {
    again(&mut ShapeCache::new(), instance, run, features, shaped)?;
    if features.iter().any(|feature| feature.range.is_some())
        || UNCUT.iter().any(|start| line.starts_with(start))
    {
        return Ok(());
    }
    let mut places = breaks(&shaped.glyphs).into_iter();
    places.try_for_each(|at| cut(instance, run, features, &shaped.glyphs, at))
}

fn main() -> std::process::ExitCode {
    runner::run()
}
