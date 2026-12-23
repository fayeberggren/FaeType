//! Shaping conformance of `faetype::shaper`, on HarfBuzz's test data and on that
//! of `tests/data/shaping`.

mod common;
#[path = "shaping/runner.rs"]
mod runner;
mod shaper {
    use std::ops::Range;

    pub use faetype::shaper::{Direction, Feature, Run, ShapedRun, is_default_ignorable};
    pub use faetype::shaper::{native_direction, shape};
    use faetype::tables::Tag;

    /// `tag` set to `value` for the bytes of `range`, or for the whole run.
    pub fn feature(tag: Tag, value: u32, range: Option<Range<u32>>) -> Feature {
        Feature { tag, value, range }
    }
}

use std::ops::Range;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance};
use faetype::shaper::{ShapeCache, own_shaper};
use faetype::tables::Tag;
use faetype::unicode::props::Script;

use shaper::{Direction, Feature, Run, ShapedRun, native_direction, shape};

const LONG: &str = "a long syllable, whose letters keep their own clusters here";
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

/// The scripts with a part of their own that the shaper has.
#[rustfmt::skip]
const PARTS: &[Script] = {
    use Script::*;
    &[
        Arabic, Hangul, Hebrew, Khmer, Lao, Myanmar, Syriac, Thai,
        // The Universal Shaping Engine's.
        Adlam, Ahom, Balinese, Batak, BeriaErfe, Bhaiksuki, Brahmi, Buginese, Buhid, Chakma, Cham,
        Chorasmian, CyproMinoan, DivesAkuru, Dogra, Duployan, EgyptianHieroglyphs, Elymaic, Garay,
        Grantha, GunjalaGondi, GurungKhema, HanifiRohingya, Hanunoo, Javanese, Jurchen, Kaithi,
        Kawi, KayahLi, Kharoshthi, KhitanSmallScript, Khojki, Khudawadi, KiratRai, Lepcha, Limbu,
        Mahajani, Makasar, Mandaic, Manichaean, Marchen, MasaramGondi, Medefaidrin, MeeteiMayek,
        Miao, Modi, Mongolian, Multani, NagMundari, Nandinagari, Newa, Nko, NyiakengPuachueHmong,
        OlOnal, OldSogdian, OldUyghur, PahawhHmong, PhagsPa, ProtoCuneiform, PsalterPahlavi, Rejang,
        Saurashtra, Seal, Sharada, Siddham, Sidetic, Sinhala, Sogdian, Soyombo, Sundanese, Sunuwar,
        SylotiNagri, Tagalog, Tagbanwa, TaiLe, TaiTham, TaiViet, TaiYo, Takri, Tangsa, Tibetan,
        Tifinagh, Tirhuta, Todhri, TolongSiki, Toto, TuluTigalari, Vithkuqi, Wancho, Yezidi,
        ZanabazarSquare,
    ]
};

/// Runs whose script asks for a part that the shaper doesn't have yet.
fn waits(face: &Face, script: Script) -> Option<&'static str> {
    let has = |tag| face.font().table(Tag::new(tag)).is_some();
    let morx = has(b"morx") && !has(b"GSUB");
    let own = script == Script::Hangul || own_shaper(script, None);
    (own && !morx && !PARTS.contains(&script)).then_some("the script has no part of its own yet")
}

/// Cuts the run before each cluster without the flag and shapes both pieces
/// (`Breaking lines`), and asks a cache for it twice. O(clusters × shaping).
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
    let native = native_direction(run.script);
    if native.is_some_and(|native| native != run.direction)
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
            Direction::LeftToRight => [left, right].concat(),
            Direction::RightToLeft => [right, left].concat(),
        };
        if pieces != whole {
            return Some(format!("breaks before {at}: {pieces:?} for {whole:?}"));
        }
    }
    None
}

fn main() -> std::process::ExitCode {
    runner::run(&runner::Choice {
        folders: &["engine", "rules", "run", "letters", "more", "apple"],
        excluded: EXCLUDED_LINES,
        waits,
        check,
        again: true,
    })
}
