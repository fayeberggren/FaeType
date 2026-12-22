//! Unit tests of shaping: each lookup type, feature selection, and the
//! shaper's stages, on faces built here with the layout tables a test
//! needs. HarfBuzz's suites in `tests/shaping.rs` cover the rest.

use std::borrow::Cow;
use std::sync::Arc;

use crate::face::{Face, FaceInstance};
use crate::outline::glyf::tests::simple_glyph;
use crate::tables::layout::tests::{classes2, coverage1};
use crate::tables::morx::Morx;
use crate::tables::tests::{Bytes, sfnt};
use crate::unicode::props::Script;

use super::{Direction, Feature, Run, aat, shape};

/// The glyph of each character the test faces map: 'a'–'z' to 1–26, a
/// space to 27, U+0301 and U+0323 to 28 and 29, 'é' to 30, the Hangul
/// jamo ᄀ and ᅡ to 31 and 32 and the syllable 가 to 33, the Hebrew
/// shin, shin dot, and shin with shin dot (U+FB2A) to 40–42,
/// Devanagari KA, SSA, RA, the virama, I, II, and the dotted circle to
/// 43–49, Thai KO KAI, MAI EK, NIKHAHIT, and SARA AA to 55–58, Khmer KA,
/// E, COENG, and RO to 59–62, Myanmar KA, E, and I to 65–67, Telugu KA,
/// RA, and the virama to 68–70, the Hebrew sheva, patah, and meteg to
/// 72–74, the Balinese vowel signs ULU and TEDUNG to 75 and 76, the
/// Balinese letters LA LENGA and LA LENGA TEDUNG to 77 and 78, and the
/// Arabic BEH to 79; glyphs 34–39, 50–54, 63–64, and 71 are unmapped, for
/// substitutions.
const MAP: &[(u32, u16)] = &[
    (0x20, 27),
    (0x301, 28),
    (0x323, 29),
    (0xE9, 30),
    (0x1100, 31),
    (0x1161, 32),
    (0xAC00, 33),
    (0x5E9, 40),
    (0x5C1, 41),
    (0xFB2A, 42),
    (0x915, 43),
    (0x937, 44),
    (0x930, 45),
    (0x94D, 46),
    (0x93F, 47),
    (0x940, 48),
    (0x25CC, 49),
    (0xE01, 55),
    (0xE48, 56),
    (0xE4D, 57),
    (0xE32, 58),
    (0x1780, 59),
    (0x17C1, 60),
    (0x17D2, 61),
    (0x179A, 62),
    (0x1000, 65),
    (0x1031, 66),
    (0x102D, 67),
    (0xC15, 68),
    (0xC30, 69),
    (0xC4D, 70),
    (0x5B0, 72),
    (0x5B7, 73),
    (0x5BD, 74),
    (0x1B36, 75),
    (0x1B35, 76),
    (0x1B0D, 77),
    (0x1B0E, 78),
    (0x628, 79),
];
const GLYPHS: u16 = 80;

/// The advance of `glyph`: 100 + 10 × its ID, so tests can tell glyphs
/// apart by advance.
fn advance(glyph: u16) -> u16 {
    100 + 10 * glyph
}

/// A face with [`MAP`]'s glyphs, a square outline for every glyph, and
/// `tables`. O(glyphs + table bytes).
pub(super) fn face(tables: &[(&[u8; 4], Vec<u8>)]) -> FaceInstance {
    face_between(0, 500, tables)
}

/// As [`face`], its glyphs' outlines from `bottom` to `top`, at or below
/// and above the baseline. O(glyphs + table bytes).
fn face_between(bottom: i16, top: i16, tables: &[(&[u8; 4], Vec<u8>)]) -> FaceInstance {
    let square = simple_glyph(
        &[vec![
            (0, bottom, true),
            (0, 0, true),
            (0, top, true),
            (100, top, true),
            (100, 0, true),
            (100, bottom, true),
        ]],
        false,
    );
    let mut glyf = Vec::new();
    let mut loca = Bytes::default();
    let mut hmtx = Bytes::default();
    for glyph in 0..GLYPHS {
        loca.u16((glyf.len() / 2) as u16);
        if glyph != 0 {
            glyf.extend(&square);
            // Short loca offsets are even.
            if glyf.len() % 2 == 1 {
                glyf.push(0);
            }
        }
        hmtx.u16(advance(glyph)).i16(0);
    }
    loca.u16((glyf.len() / 2) as u16);
    let mut head = Bytes::default();
    head.u32(0x0001_0000)
        .u32(0)
        .u32(0)
        .u32(0x5f0f_3cf5)
        .u16(0)
        .u16(1000);
    head.bytes(&[0; 16])
        .i16(0)
        .i16(0)
        .i16(100)
        .i16(500)
        .u16(0)
        .u16(8)
        .i16(2)
        .i16(0)
        .i16(0);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000)
        .i16(800)
        .i16(-200)
        .i16(0)
        .bytes(&[0; 24])
        .u16(GLYPHS);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(GLYPHS);
    // cmap format 12: 'a'–'z', then each mapped character.
    let mut groups = vec![(0x61u32, 0x7Au32, 1u32)];
    groups.extend(MAP.iter().map(|&(c, g)| (c, c, u32::from(g))));
    groups.sort();
    let mut cmap = Bytes::default();
    cmap.u16(0).u16(1).u16(3).u16(10).u32(12);
    cmap.u16(12)
        .u16(0)
        .u32(16 + 12 * groups.len() as u32)
        .u32(0)
        .u32(groups.len() as u32);
    for (start, end, glyph) in groups {
        cmap.u32(start).u32(end).u32(glyph);
    }
    let mut all = vec![
        (b"cmap", cmap.0),
        (b"glyf", glyf),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"loca", loca.0),
        (b"maxp", maxp.0),
    ];
    all.extend(tables.iter().map(|(tag, data)| (*tag, data.clone())));
    all.sort_by_key(|(tag, _)| **tag);
    let face = Face::parse(Cow::Owned(sfnt(0x0001_0000, &all)), 0).expect("the test face parses");
    FaceInstance::new(Arc::new(face), &[])
}

/// A lookup: its type, flag, and subtables.
pub(super) struct Lookup {
    kind: u16,
    pub flag: u16,
    subtables: Vec<Vec<u8>>,
}

pub(super) fn lookup(kind: u16, subtables: Vec<Vec<u8>>) -> Lookup {
    Lookup {
        kind,
        flag: 0,
        subtables,
    }
}

/// A `GSUB` or `GPOS` table of one script, `latn`, whose default
/// language system lists `features` and whose language systems
/// `languages` list their own, each feature naming its lookups.
/// O(table bytes).
pub(super) fn layout_table(
    features: &[(&[u8; 4], &[u16])],
    languages: &[(&[u8; 4], &[usize])],
    lookups: &[Lookup],
) -> Vec<u8> {
    layout_table_for(b"latn", features, languages, lookups)
}

/// As [`layout_table`], of script `tag`. O(table bytes).
fn layout_table_for(
    tag: &[u8; 4],
    features: &[(&[u8; 4], &[u16])],
    languages: &[(&[u8; 4], &[usize])],
    lookups: &[Lookup],
) -> Vec<u8> {
    let langsys = |indices: &[usize]| {
        let mut out = Bytes::default();
        out.u16(0).u16(0xFFFF).u16(indices.len() as u16);
        for &i in indices {
            out.u16(i as u16);
        }
        out.0
    };
    // The script: default language system, then the others.
    let mut script = Bytes::default();
    let default: Vec<usize> = (0..features.len()).collect();
    let mut systems = vec![langsys(&default)];
    systems.extend(languages.iter().map(|(_, indices)| langsys(indices)));
    let header = 4 + 6 * languages.len();
    let mut at = header;
    let mut offsets = Vec::new();
    for system in &systems {
        offsets.push(at);
        at += system.len();
    }
    script.u16(offsets[0] as u16).u16(languages.len() as u16);
    for ((tag, _), offset) in languages.iter().zip(&offsets[1..]) {
        script.tag(tag).u16(*offset as u16);
    }
    for system in &systems {
        script.bytes(system);
    }
    let mut script_list = Bytes::default();
    script_list.u16(1).tag(tag).u16(8).bytes(&script.0);

    let mut feature_list = Bytes::default();
    feature_list.u16(features.len() as u16);
    let mut feature_tables = Bytes::default();
    let mut at = 2 + 6 * features.len();
    for (tag, indices) in features {
        feature_list.tag(tag).u16(at as u16);
        let mut table = Bytes::default();
        table.u16(0).u16(indices.len() as u16);
        for &i in *indices {
            table.u16(i);
        }
        at += table.len();
        feature_tables.bytes(&table.0);
    }
    feature_list.bytes(&feature_tables.0);

    let mut lookup_list = Bytes::default();
    lookup_list.u16(lookups.len() as u16);
    let mut bodies = Bytes::default();
    let mut at = 2 + 2 * lookups.len();
    for lookup in lookups {
        lookup_list.u16(at as u16);
        let mut table = Bytes::default();
        table
            .u16(lookup.kind)
            .u16(lookup.flag)
            .u16(lookup.subtables.len() as u16);
        let mut sub_at = 6 + 2 * lookup.subtables.len();
        for subtable in &lookup.subtables {
            table.u16(sub_at as u16);
            sub_at += subtable.len();
        }
        for subtable in &lookup.subtables {
            table.bytes(subtable);
        }
        at += table.len();
        bodies.bytes(&table.0);
    }
    lookup_list.bytes(&bodies.0);

    let mut out = Bytes::default();
    let scripts_at = 10;
    let features_at = scripts_at + script_list.len();
    let lookups_at = features_at + feature_list.len();
    out.u16(1)
        .u16(0)
        .u16(scripts_at as u16)
        .u16(features_at as u16)
        .u16(lookups_at as u16);
    out.bytes(&script_list.0)
        .bytes(&feature_list.0)
        .bytes(&lookup_list.0);
    out.0
}

/// A `GDEF` with glyph classes `(first, last, class)`.
fn gdef(classes: &[(u16, u16, u16)]) -> Vec<u8> {
    let mut out = Bytes::default();
    out.u16(1).u16(0).u16(12).u16(0).u16(0).u16(0);
    out.bytes(&classes2(classes));
    out.0
}

/// `text` shaped in `instance` as Latin, left to right, with `features`:
/// each glyph's ID, cluster, advance, and offset.
pub(super) fn run(
    instance: &FaceInstance,
    text: &str,
    features: &[Feature],
) -> Vec<(u16, u32, i32, [i32; 2])> {
    run_in(instance, text, Script::Latin, "", features)
}

fn run_in(
    instance: &FaceInstance,
    text: &str,
    script: Script,
    language: &str,
    features: &[Feature],
) -> Vec<(u16, u32, i32, [i32; 2])> {
    let run = Run {
        text,
        range: 0..text.len(),
        script,
        language,
        direction: Direction::LeftToRight,
        size: 0,
    };
    shape(instance, &run, features)
        .glyphs
        .iter()
        .map(|g| (g.glyph, g.cluster, g.x_advance, [g.x_offset, g.y_offset]))
        .collect()
}

pub(super) fn glyphs(shaped: &[(u16, u32, i32, [i32; 2])]) -> Vec<u16> {
    shaped.iter().map(|g| g.0).collect()
}

/// A single substitution of format 2: `from` to `to`.
fn single(from: &[u16], to: &[u16]) -> Vec<u8> {
    let mut out = Bytes::default();
    out.u16(2).u16(6 + 2 * to.len() as u16).u16(to.len() as u16);
    for &glyph in to {
        out.u16(glyph);
    }
    out.bytes(&coverage1(from));
    out.0
}

#[test]
fn single_substitution_in_both_formats() {
    let mut delta = Bytes::default();
    delta.u16(1).u16(6).i16(10).bytes(&coverage1(&[1]));
    let gsub = layout_table(
        &[(b"ccmp", &[0, 1])],
        &[],
        &[
            lookup(1, vec![delta.0]),
            lookup(1, vec![single(&[2], &[35])]),
        ],
    );
    let face = face(&[(b"GSUB", gsub)]);
    // 'a' (1) moves by 10 to 11; 'b' (2) becomes 35.
    assert_eq!(glyphs(&run(&face, "abc", &[])), [11, 35, 3]);
}

#[test]
fn multiple_substitution_keeps_the_cluster_and_may_delete() {
    // 'a' becomes 34 35; 'b' is deleted.
    let mut multiple = Bytes::default();
    let coverage = coverage1(&[1, 2]);
    multiple.u16(1).u16(10).u16(2).u16(18).u16(24);
    multiple.bytes(&coverage);
    multiple.u16(2).u16(34).u16(35);
    multiple.u16(0);
    let gsub = layout_table(&[(b"ccmp", &[0])], &[], &[lookup(2, vec![multiple.0])]);
    let face = face(&[(b"GSUB", gsub)]);
    let shaped = run(&face, "abc", &[]);
    assert_eq!(glyphs(&shaped), [34, 35, 3]);
    // The deleted glyph's cluster vanishes, as HarfBuzz leaves it when
    // glyphs precede it.
    assert_eq!(shaped.iter().map(|g| g.1).collect::<Vec<_>>(), [0, 0, 2]);
}

#[test]
fn alternates_follow_the_feature_value() {
    let mut alternate = Bytes::default();
    alternate.u16(1).u16(8).u16(1).u16(14);
    alternate.bytes(&coverage1(&[1]));
    alternate.u16(3).u16(34).u16(35).u16(36);
    let gsub = layout_table(&[(b"salt", &[0])], &[], &[lookup(3, vec![alternate.0])]);
    let face = face(&[(b"GSUB", gsub)]);
    // `salt` is off by default.
    assert_eq!(glyphs(&run(&face, "a", &[])), [1]);
    assert_eq!(glyphs(&run(&face, "a", &[Feature::new(b"salt", 1)])), [34]);
    assert_eq!(glyphs(&run(&face, "a", &[Feature::new(b"salt", 3)])), [36]);
    // A value past the alternates applies none.
    assert_eq!(glyphs(&run(&face, "a", &[Feature::new(b"salt", 4)])), [1]);
}

#[test]
fn a_request_for_the_whole_run_supersedes_earlier_ranges() {
    let gsub = layout_table(
        &[(b"liga", &[0]), (b"salt", &[1])],
        &[],
        &[
            lookup(1, vec![single(&[1], &[34])]),
            lookup(1, vec![single(&[2], &[35])]),
        ],
    );
    let face = face(&[(b"GSUB", gsub)]);
    let ranged = |value: u32| Feature {
        end: 2,
        ..Feature::new(b"salt", value)
    };
    // The range's value would clear the bit every other feature shares.
    let features = [ranged(2), Feature::new(b"salt", 1)];
    assert_eq!(glyphs(&run(&face, "abab", &features)), [34, 35, 34, 35]);
    let features = [Feature::new(b"salt", 1), ranged(0)];
    assert_eq!(glyphs(&run(&face, "abab", &features)), [34, 2, 34, 35]);
}

#[test]
fn every_bit_of_the_mask_holds_a_feature() {
    // 27 features asked for over a range take a bit each, those between
    // the glyph flags' and the global bit.
    let tags: Vec<[u8; 4]> = (0..27u8)
        .map(|i| [b's', b'x', b'0' + i / 10, b'0' + i % 10])
        .collect();
    let indices: Vec<[u16; 1]> = (0..27).map(|i| [i]).collect();
    let features: Vec<(&[u8; 4], &[u16])> = tags
        .iter()
        .zip(&indices)
        .map(|(tag, indices)| (tag, &indices[..]))
        .collect();
    let lookups: Vec<Lookup> = (1..=27)
        .map(|glyph| lookup(1, vec![single(&[glyph], &[34])]))
        .collect();
    let face = face(&[(b"GSUB", layout_table(&features, &[], &lookups))]);
    let ranged: Vec<Feature> = tags
        .iter()
        .map(|tag| Feature {
            end: 27,
            ..Feature::new(tag, 1)
        })
        .collect();
    let shaped = run(&face, "abcdefghijklmnopqrstuvwxyz ", &ranged);
    assert_eq!(glyphs(&shaped), [34; 27]);
}

/// A ligature substitution: each of `ligatures` is (glyph, components).
fn ligatures(first: u16, list: &[(u16, &[u16])]) -> Vec<u8> {
    let mut set = Bytes::default();
    set.u16(list.len() as u16);
    let mut at = 2 + 2 * list.len();
    let mut bodies = Bytes::default();
    for (glyph, components) in list {
        set.u16(at as u16);
        let mut ligature = Bytes::default();
        ligature.u16(*glyph).u16(components.len() as u16 + 1);
        for &c in *components {
            ligature.u16(c);
        }
        at += ligature.len();
        bodies.bytes(&ligature.0);
    }
    set.bytes(&bodies.0);
    let coverage = coverage1(&[first]);
    let mut out = Bytes::default();
    out.u16(1)
        .u16(8)
        .u16(1)
        .u16(8 + coverage.len() as u16)
        .bytes(&coverage)
        .bytes(&set.0);
    out.0
}

#[test]
fn ligatures_merge_clusters_and_skip_ignored_marks() {
    // f + i → 34; f + f + i → 35, listed first so it wins.
    let liga = ligatures(6, &[(35, &[6, 9]), (34, &[9])]);
    let mut ignore_marks = lookup(4, vec![liga.clone()]);
    ignore_marks.flag = 0x0008;
    let gsub = layout_table(&[(b"liga", &[0])], &[], &[ignore_marks]);
    let marks = gdef(&[(1, 27, 1), (28, 29, 3)]);
    let face = face(&[(b"GSUB", gsub), (b"GDEF", marks)]);
    let shaped = run(&face, "ffix", &[]);
    assert_eq!(glyphs(&shaped), [35, 24]);
    assert_eq!(shaped[0].1, 0);
    assert_eq!(shaped[1].1, 3);
    // The mark between f and i is skipped and stays after the ligature.
    let shaped = run(&face, "f\u{323}i", &[]);
    assert_eq!(glyphs(&shaped), [34, 29]);
    // Disabled by the user, or outside a feature's range, no ligature.
    assert_eq!(
        glyphs(&run(&face, "fi", &[Feature::new(b"liga", 0)])),
        [6, 9]
    );
    let ranged = Feature {
        start: 2,
        end: 4,
        ..Feature::new(b"liga", 0)
    };
    assert_eq!(glyphs(&run(&face, "fifi", &[ranged])), [34, 6, 9]);
}

#[test]
fn context_and_chained_context_apply_nested_lookups() {
    // Context format 3: 'a' 'b' → the 'b' through lookup 1 (b → 35).
    let mut context = Bytes::default();
    let cov_a = coverage1(&[1]);
    let cov_b = coverage1(&[2]);
    context.u16(3).u16(2).u16(1);
    context.u16(14).u16(14 + cov_a.len() as u16);
    context.u16(1).u16(1);
    context.bytes(&cov_a).bytes(&cov_b);
    // Chained format 3: 'c' after 'x' and before 'y' → lookup 2 (c → 36).
    let cov_x = coverage1(&[24]);
    let cov_c = coverage1(&[3]);
    let cov_y = coverage1(&[25]);
    let mut chain = Bytes::default();
    let base = 2 + 2 + 2 + 2 + 2 + 2 + 2 + 2 + 4;
    chain.u16(3);
    chain.u16(1).u16(base as u16);
    chain.u16(1).u16((base + cov_x.len()) as u16);
    chain.u16(1).u16((base + cov_x.len() + cov_c.len()) as u16);
    chain.u16(1).u16(0).u16(2);
    chain.bytes(&cov_x).bytes(&cov_c).bytes(&cov_y);
    let gsub = layout_table(
        &[(b"calt", &[0, 3])],
        &[],
        &[
            lookup(5, vec![context.0]),
            lookup(1, vec![single(&[2], &[35])]),
            lookup(1, vec![single(&[3], &[36])]),
            lookup(6, vec![chain.0]),
        ],
    );
    let face = face(&[(b"GSUB", gsub)]);
    assert_eq!(glyphs(&run(&face, "abb", &[])), [1, 35, 2]);
    assert_eq!(glyphs(&run(&face, "xcy", &[])), [24, 36, 25]);
    assert_eq!(glyphs(&run(&face, "xcz", &[])), [24, 3, 26]);
    let shaped = run(&face, "ab", &[]);
    assert!(shaped.len() == 2, "a context match keeps both glyphs");
}

#[test]
fn reverse_chained_substitution_runs_backward() {
    // 'a' before 'a' or 'b' becomes 'b': "aaa" → "bba" from the end.
    let cov_a = coverage1(&[1]);
    let cov_ab = coverage1(&[1, 2]);
    let mut reverse = Bytes::default();
    reverse
        .u16(1)
        .u16(14)
        .u16(0)
        .u16(1)
        .u16(14 + cov_a.len() as u16);
    reverse.u16(1).u16(2);
    reverse.bytes(&cov_a).bytes(&cov_ab);
    let gsub = layout_table(&[(b"rclt", &[0])], &[], &[lookup(8, vec![reverse.0])]);
    let face = face(&[(b"GSUB", gsub)]);
    assert_eq!(glyphs(&run(&face, "aaa", &[])), [2, 2, 1]);
}

#[test]
fn language_systems_select_their_features() {
    // The default system's `locl` maps 'a' to 34; TRK's to 35.
    let gsub = layout_table(
        &[(b"locl", &[0]), (b"locl", &[1])],
        &[(b"TRK ", &[1])],
        &[
            lookup(1, vec![single(&[1], &[34])]),
            lookup(1, vec![single(&[1], &[35])]),
        ],
    );
    let face = face(&[(b"GSUB", gsub)]);
    assert_eq!(glyphs(&run_in(&face, "a", Script::Latin, "", &[])), [34]);
    assert_eq!(glyphs(&run_in(&face, "a", Script::Latin, "tr", &[])), [35]);
    // Another script falls back to no system: `latn` is tried last, after
    // DFLT and dflt.
    assert_eq!(glyphs(&run_in(&face, "a", Script::Greek, "", &[])), [34]);
}

#[test]
fn single_and_pair_positioning() {
    // Single: 'a' advances 7 more.
    let mut single_pos = Bytes::default();
    single_pos
        .u16(1)
        .u16(8)
        .u16(0x0004)
        .i16(7)
        .bytes(&coverage1(&[1]));
    // Pair format 1: 'a' 'v' kerns -20.
    let cov = coverage1(&[1]);
    let mut pair1 = Bytes::default();
    pair1
        .u16(1)
        .u16(12)
        .u16(0x0004)
        .u16(0)
        .u16(1)
        .u16(12 + cov.len() as u16);
    pair1.bytes(&cov);
    pair1.u16(1).u16(22).i16(-20);
    // Pair format 2: class 1 ('t') against class 1 ('o') kerns -30.
    let cov_t = coverage1(&[20]);
    let first = classes2(&[(20, 20, 1)]);
    let second = classes2(&[(15, 15, 1)]);
    let mut pair2 = Bytes::default();
    let values = 16 + 2 * 2 * 2;
    pair2.u16(2).u16(values as u16).u16(0x0004).u16(0);
    pair2
        .u16((values + cov_t.len()) as u16)
        .u16((values + cov_t.len() + first.len()) as u16);
    pair2.u16(2).u16(2);
    pair2.i16(0).i16(0).i16(0).i16(-30);
    pair2.bytes(&cov_t).bytes(&first).bytes(&second);
    let gpos = layout_table(
        &[(b"kern", &[0, 1, 2])],
        &[],
        &[
            lookup(1, vec![single_pos.0]),
            lookup(2, vec![pair1.0]),
            lookup(2, vec![pair2.0]),
        ],
    );
    let face = face(&[(b"GPOS", gpos)]);
    let shaped = run(&face, "av", &[]);
    assert_eq!(shaped[0].2, i32::from(advance(1)) + 7 - 20);
    assert_eq!(shaped[1].2, i32::from(advance(22)));
    let shaped = run(&face, "to", &[]);
    assert_eq!(shaped[0].2, i32::from(advance(20)) - 30);
    // The kern feature turned off positions nothing.
    let shaped = run(&face, "av", &[Feature::new(b"kern", 0)]);
    assert_eq!(shaped[0].2, i32::from(advance(1)));
}

#[test]
fn a_pair_lookup_applies_its_first_subtable_that_holds_the_pair() {
    // Format 1 covers 't' but pairs it with 'v' alone (-20); another
    // pairs it with 'x', moving both (-5, +7); format 2 after them pairs
    // 't' with 'o' (-30), and 'o' with 'v' (-10).
    let cov = coverage1(&[20]);
    let mut pair1 = Bytes::default();
    pair1
        .u16(1)
        .u16(12)
        .u16(0x0004)
        .u16(0)
        .u16(1)
        .u16(12 + cov.len() as u16);
    pair1.bytes(&cov);
    pair1.u16(1).u16(22).i16(-20);
    let mut both = Bytes::default();
    both.u16(1)
        .u16(12)
        .u16(0x0004)
        .u16(0x0004)
        .u16(1)
        .u16(12 + cov.len() as u16);
    both.bytes(&cov);
    both.u16(1).u16(24).i16(-5).i16(7);
    let cov_to = coverage1(&[15, 20]);
    let first = classes2(&[(15, 15, 2), (20, 20, 1)]);
    let second = classes2(&[(15, 15, 1), (22, 22, 2)]);
    let mut pair2 = Bytes::default();
    let values = 16 + 3 * 3 * 2;
    pair2.u16(2).u16(values as u16).u16(0x0004).u16(0);
    pair2
        .u16((values + cov_to.len()) as u16)
        .u16((values + cov_to.len() + first.len()) as u16);
    pair2.u16(3).u16(3);
    pair2.i16(0).i16(0).i16(0);
    pair2.i16(0).i16(-30).i16(0);
    pair2.i16(0).i16(0).i16(-10);
    pair2.bytes(&cov_to).bytes(&first).bytes(&second);
    let mut kern = lookup(2, vec![pair1.0, both.0, pair2.0]);
    kern.flag = 0x0008;
    let gpos = layout_table(&[(b"kern", &[0])], &[], &[kern]);
    let marks = gdef(&[(1, 27, 1), (28, 29, 3)]);
    let face = face(&[(b"GPOS", gpos), (b"GDEF", marks)]);
    let advances = |text| -> Vec<i32> { run(&face, text, &[]).iter().map(|g| g.2).collect() };
    let [t, o, v, x] = [20, 15, 22, 24].map(|glyph| i32::from(advance(glyph)));
    // Twice, as the face's cache keeps what the first time found.
    for _ in 0..2 {
        assert_eq!(advances("tv"), [t - 20, v]);
        assert_eq!(advances("tov"), [t - 30, o - 10, v]);
        // A mark the lookup ignores lies between the pair.
        assert_eq!(advances("t\u{323}o"), [t - 30, 0, o]);
        assert_eq!(advances("ot"), [o, t]);
        // A pair that moves the second glyph too.
        assert_eq!(advances("txo"), [t - 5, x + 7, o]);
    }
}

#[test]
fn no_subtable_follows_the_one_the_budget_ends_in() {
    use super::accel::{GPOS, GSUB};
    use super::apply::{Context, State, Tables};
    use super::buffer::{Buffer, GlyphInfo, Position, gprops};
    // 'a' before 'c' alone, in the first subtable of each lookup, and
    // before 'b', in the second, past the marks the lookup ignores.
    let cov_a = coverage1(&[1]);
    let reverse = |ahead: u16| {
        let mut out = Bytes::default();
        out.u16(1)
            .u16(14)
            .u16(0)
            .u16(1)
            .u16(14 + cov_a.len() as u16);
        out.u16(1).u16(50);
        out.bytes(&cov_a).bytes(&coverage1(&[ahead]));
        out.0
    };
    let pair = |second: u16| {
        let mut out = Bytes::default();
        out.u16(1).u16(12).u16(0x0004).u16(0).u16(1);
        out.u16(12 + cov_a.len() as u16).bytes(&cov_a);
        out.u16(1).u16(second).i16(-20);
        out.0
    };
    let ignoring_marks = |mut lookup: Lookup| {
        lookup.flag = 0x0008;
        layout_table(&[(b"test", &[0])], &[], &[lookup])
    };
    let instance = face(&[
        (
            b"GSUB",
            ignoring_marks(lookup(8, [3, 2].map(reverse).to_vec())),
        ),
        (
            b"GPOS",
            ignoring_marks(lookup(2, [3, 2].map(pair).to_vec())),
        ),
    ]);
    let layout = instance.face().layout();
    let applied = |which: usize, max_ops: i64| {
        let prepared = layout.tables[which].as_ref().expect("a table");
        let t = Tables {
            which,
            data: &instance.face().font().data()[prepared.range.clone()],
            lookups: &prepared.lookups,
            gdef: Default::default(),
            found: &layout.found,
            store: None,
            scalars: &[],
            ppem: 0,
            upem: 1000,
        };
        // A search past the 32 marks costs one operation.
        let mut buffer = Buffer::new(34, Direction::LeftToRight);
        for glyph in [&[1][..], &[28; 32], &[2]].concat() {
            let mut info = GlyphInfo::new(u32::from(glyph), 0);
            (info.glyph, info.mask) = (glyph, 1);
            info.glyph_props = match glyph {
                28 => gprops::MARK,
                _ => gprops::BASE_GLYPH,
            };
            buffer.info.push(info);
            buffer.pos.push(Position::default());
        }
        buffer.max_ops = max_ops;
        let lookup = &t.lookups[0];
        let s = State {
            lookup_props: lookup.props,
            ..State::default()
        };
        let mut context = Context {
            t,
            s,
            buffer: &mut buffer,
        };
        let applied = context.apply_at(0, lookup);
        (applied, buffer.info[0].glyph, buffer.pos[0].x_advance)
    };
    assert_eq!(applied(GSUB, 1), (true, 50, 0));
    assert_eq!(applied(GSUB, 0), (false, 1, 0));
    assert_eq!(applied(GPOS, 1), (true, 1, -20));
    assert_eq!(applied(GPOS, 0), (false, 1, 0));
}

/// An anchor of format 1.
pub(super) fn anchor(x: i16, y: i16) -> Vec<u8> {
    let mut out = Bytes::default();
    out.u16(1).i16(x).i16(y);
    out.0
}

#[test]
fn marks_attach_to_bases_and_to_marks() {
    // Mark-to-base: U+0301 (28) of class 0 at (50, 0) on 'a' at
    // (300, 700); U+0323 (29) on 'a' at (300, -100).
    let marks_cov = coverage1(&[28, 29]);
    let base_cov = coverage1(&[1]);
    let mut mark_array = Bytes::default();
    mark_array.u16(2);
    let anchors_at = 2 + 4 * 2;
    mark_array.u16(0).u16(anchors_at).u16(1).u16(anchors_at + 6);
    mark_array.bytes(&anchor(50, 0)).bytes(&anchor(50, 0));
    let mut base_array = Bytes::default();
    base_array.u16(1).u16(6).u16(12);
    base_array
        .bytes(&anchor(300, 700))
        .bytes(&anchor(300, -100));
    let mut mark_base = Bytes::default();
    let at: usize = 12;
    mark_base
        .u16(1)
        .u16(at as u16)
        .u16((at + marks_cov.len()) as u16)
        .u16(2);
    let arrays = at + marks_cov.len() + base_cov.len();
    mark_base
        .u16(arrays as u16)
        .u16((arrays + mark_array.len()) as u16);
    mark_base
        .bytes(&marks_cov)
        .bytes(&base_cov)
        .bytes(&mark_array.0)
        .bytes(&base_array.0);
    // Mark-to-mark: U+0301 on U+0301 at (60, 900).
    let mark1_cov = coverage1(&[28]);
    let mark2_cov = coverage1(&[28]);
    let mut mark1_array = Bytes::default();
    mark1_array.u16(1).u16(0).u16(6).bytes(&anchor(50, 0));
    let mut mark2_array = Bytes::default();
    mark2_array.u16(1).u16(4).bytes(&anchor(60, 900));
    let mut mark_mark = Bytes::default();
    let at: usize = 12;
    mark_mark
        .u16(1)
        .u16(at as u16)
        .u16((at + mark1_cov.len()) as u16)
        .u16(1);
    let arrays = at + mark1_cov.len() + mark2_cov.len();
    mark_mark
        .u16(arrays as u16)
        .u16((arrays + mark1_array.len()) as u16);
    mark_mark
        .bytes(&mark1_cov)
        .bytes(&mark2_cov)
        .bytes(&mark1_array.0)
        .bytes(&mark2_array.0);
    let gpos = layout_table(
        &[(b"mark", &[0]), (b"mkmk", &[1])],
        &[],
        &[lookup(4, vec![mark_base.0]), lookup(6, vec![mark_mark.0])],
    );
    let classes = gdef(&[(1, 27, 1), (28, 29, 3)]);
    let face = face(&[(b"GPOS", gpos), (b"GDEF", classes)]);
    let shaped = run(&face, "a\u{301}", &[]);
    // The mark's advance is zeroed, and its offset reaches back over the
    // base's advance to the anchor.
    assert_eq!(shaped[1].2, 0);
    let base_advance = i32::from(advance(1));
    assert_eq!(shaped[1].3, [300 - 50 - base_advance, 700]);
    let shaped = run(&face, "a\u{323}", &[]);
    assert_eq!(shaped[1].3, [300 - 50 - base_advance, -100]);
    let shaped = run(&face, "a\u{301}\u{301}", &[]);
    assert_eq!(shaped[2].3, [300 - 50 + 60 - 50 - base_advance, 700 + 900]);
    // 'b' takes no marks, and with the feature off there the search for
    // a base does not go past it to 'a'.
    let off = Feature {
        start: 1,
        end: 2,
        ..Feature::new(b"mark", 0)
    };
    assert_eq!(run(&face, "ab\u{301}", &[off])[2].3, [0, 0]);
}

#[test]
fn mark_to_ligature_skips_the_later_pieces_of_a_multiple_substitution() {
    // 'x' becomes 34 35 and 'a' + 34 the ligature 36, so a mark typed
    // after 'x' follows 36 35. HarfBuzz 15.2.0, run as a black box, has a
    // mark-to-ligature lookup skip 35 to reach 36, and a mark-to-base one
    // take 35 as the base, which it does not cover.
    let mut multiple = Bytes::default();
    let x = coverage1(&[24]);
    multiple.u16(1).u16(8).u16(1).u16(8 + x.len() as u16);
    multiple.bytes(&x).u16(2).u16(34).u16(35);
    let gsub = layout_table(
        &[(b"ccmp", &[0]), (b"liga", &[1])],
        &[],
        &[
            lookup(2, vec![multiple.0]),
            lookup(4, vec![ligatures(1, &[(36, &[34])])]),
        ],
    );
    let classes = gdef(&[(1, 27, 1), (28, 29, 3), (34, 35, 1), (36, 36, 2)]);
    let mark_cov = coverage1(&[28]);
    let mut marks = Bytes::default();
    marks.u16(1).u16(0).u16(6).bytes(&anchor(0, 0));
    let covered = coverage1(&[36]);
    // Mark-to-ligature: the second component's anchor at (300, 710).
    let mut attach = Bytes::default();
    attach.u16(2).u16(6).u16(12);
    attach.bytes(&anchor(100, 700)).bytes(&anchor(300, 710));
    let mut ligature_array = Bytes::default();
    ligature_array.u16(1).u16(4).bytes(&attach.0);
    let at = 12 + mark_cov.len() + covered.len();
    let mut mark_lig = Bytes::default();
    mark_lig
        .u16(1)
        .u16(12)
        .u16((12 + mark_cov.len()) as u16)
        .u16(1)
        .u16(at as u16)
        .u16((at + marks.len()) as u16);
    mark_lig
        .bytes(&mark_cov)
        .bytes(&covered)
        .bytes(&marks.0)
        .bytes(&ligature_array.0);
    // Mark-to-base on the ligature at (250, 650).
    let mut base_array = Bytes::default();
    base_array.u16(1).u16(4).bytes(&anchor(250, 650));
    let mut mark_base = Bytes::default();
    mark_base
        .u16(1)
        .u16(12)
        .u16((12 + mark_cov.len()) as u16)
        .u16(1)
        .u16(at as u16)
        .u16((at + marks.len()) as u16);
    mark_base
        .bytes(&mark_cov)
        .bytes(&covered)
        .bytes(&marks.0)
        .bytes(&base_array.0);
    let shaped_with = |kind: u16, subtable: Vec<u8>| {
        let gpos = layout_table(&[(b"mark", &[0])], &[], &[lookup(kind, vec![subtable])]);
        let face = face(&[
            (b"GSUB", gsub.clone()),
            (b"GPOS", gpos),
            (b"GDEF", classes.clone()),
        ]);
        run(&face, "ax\u{301}", &[])
    };
    let shaped = shaped_with(5, mark_lig.0);
    assert_eq!(glyphs(&shaped), [36, 35, 28]);
    let back = i32::from(advance(36)) + i32::from(advance(35));
    assert_eq!(shaped[2].3, [300 - back, 710]);
    let shaped = shaped_with(4, mark_base.0);
    assert_eq!(shaped[2].3, [0, 0]);
}

#[test]
fn cursive_attachment_joins_exit_to_entry() {
    let cov = coverage1(&[1]);
    let mut cursive = Bytes::default();
    let anchors = 6 + 4 + cov.len();
    cursive.u16(1).u16(10).u16(1);
    cursive.u16(anchors as u16).u16((anchors + 6) as u16);
    cursive
        .bytes(&cov)
        .bytes(&anchor(0, 0))
        .bytes(&anchor(200, 50));
    let gpos = layout_table(&[(b"curs", &[0])], &[], &[lookup(3, vec![cursive.0])]);
    let face = face(&[(b"GPOS", gpos)]);
    let shaped = run(&face, "aa", &[]);
    // The first glyph's advance ends at its exit; the second rises to
    // meet it, its entry at its origin.
    assert_eq!(shaped[0].2, 200);
    assert_eq!(shaped[1].3, [0, 50]);
}

#[test]
fn anchors_that_do_not_fit_attach_nothing() {
    // HarfBuzz 15.2.0, run as a black box, attaches no mark by a base
    // anchor cut short or whose device table is, and joins nothing by a
    // cursive anchor cut short; an anchor of a format OpenType does not
    // define is at the origin. Mark-to-base of U+0301 (28) at (50, 0) on
    // 'a' by the anchor `base`, which ends the table:
    let marked = |base: &[u8]| {
        let (marks, bases) = (coverage1(&[28]), coverage1(&[1]));
        let mut mark_array = Bytes::default();
        mark_array.u16(1).u16(0).u16(6).bytes(&anchor(50, 0));
        let at = 12 + marks.len() + bases.len();
        let mut mark_base = Bytes::default();
        mark_base
            .u16(1)
            .u16(12)
            .u16((12 + marks.len()) as u16)
            .u16(1)
            .u16(at as u16)
            .u16((at + mark_array.len()) as u16);
        mark_base.bytes(&marks).bytes(&bases).bytes(&mark_array.0);
        mark_base.u16(1).u16(4).bytes(base);
        let gpos = layout_table(&[(b"mark", &[0])], &[], &[lookup(4, vec![mark_base.0])]);
        let classes = gdef(&[(1, 27, 1), (28, 29, 3)]);
        run(
            &face(&[(b"GPOS", gpos), (b"GDEF", classes)]),
            "a\u{301}",
            &[],
        )[1]
        .3
    };
    let back = i32::from(advance(1));
    assert_eq!(marked(&anchor(300, 700)), [300 - 50 - back, 700]);
    assert_eq!(marked(&anchor(300, 700)[..4]), [0, 0]);
    // Format 3 with a device table of sizes 10 to 17, one word of deltas.
    let mut device = Bytes::default();
    device.u16(3).i16(300).i16(700).u16(10).u16(0);
    device.u16(10).u16(17).u16(1);
    assert_eq!(marked(&device.0), [0, 0]);
    device.u16(0);
    assert_eq!(marked(&device.0), [300 - 50 - back, 700]);
    let mut unknown = Bytes::default();
    unknown.u16(4).i16(300).i16(700);
    assert_eq!(marked(&unknown.0), [-50 - back, 0]);
    // Cursive attachment of 'a' to 'a' by the exit anchor `exit`, which
    // ends the table; one that attaches nothing marks nothing unsafe to
    // break.
    let joined = |exit: &[u8]| {
        let cov = coverage1(&[1]);
        let mut cursive = Bytes::default();
        let anchors = 6 + 4 + cov.len();
        cursive.u16(1).u16(10).u16(1);
        cursive.u16(anchors as u16).u16((anchors + 6) as u16);
        cursive.bytes(&cov).bytes(&anchor(0, 0)).bytes(exit);
        let gpos = layout_table(&[(b"curs", &[0])], &[], &[lookup(3, vec![cursive.0])]);
        let text = Run {
            text: "aa",
            range: 0..2,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        shape(&face(&[(b"GPOS", gpos)]), &text, &[]).glyphs
    };
    let shaped = joined(&anchor(200, 50));
    assert_eq!(shaped[0].x_advance, 200);
    assert!(shaped[1].unsafe_to_break);
    let shaped = joined(&anchor(200, 50)[..4]);
    assert_eq!(shaped[0].x_advance, back);
    assert_eq!([shaped[1].x_offset, shaped[1].y_offset], [0, 0]);
    assert!(!shaped.iter().any(|glyph| glyph.unsafe_to_break));
}

/// A `kern` table of one format 0 subtable with `coverage`'s flags, its
/// `pairs` in order.
fn kern_table(coverage: u8, pairs: &[(u16, u16, i16)]) -> Vec<u8> {
    let mut body = Bytes::default();
    body.u16(pairs.len() as u16).u16(0).u16(0).u16(0);
    for &(left, right, value) in pairs {
        body.u16(left).u16(right).i16(value);
    }
    let mut kern = Bytes::default();
    kern.u16(0)
        .u16(1)
        .u16(0)
        .u16(6 + body.len() as u16)
        .u8(0)
        .u8(coverage);
    kern.bytes(&body.0);
    kern.0
}

/// A face without `GPOS` whose `kern` table kerns 'a' 'v' by −40.
fn kern_table_face() -> FaceInstance {
    face(&[(b"kern", kern_table(0x01, &[(1, 22, -40)]))])
}

#[test]
fn cross_stream_kerning_carries_until_it_is_reset() {
    // 'a' 'b' raises 'b' and what follows by 50; 'c' 'd' resets it.
    let table = kern_table(0x05, &[(1, 2, 50), (3, 4, -0x8000)]);
    let heights = |face: &FaceInstance, text: &str| -> Vec<i32> {
        run(face, text, &[]).iter().map(|g| g.3[1]).collect()
    };
    let without_gpos = face(&[(b"kern", table.clone())]);
    assert_eq!(heights(&without_gpos, "abecde"), [0, 50, 50, 50, 0, 0]);
    // Breaking anywhere would move the glyphs after the break.
    let run = Run {
        text: "abecde",
        range: 0..6,
        script: Script::Latin,
        language: "",
        direction: Direction::LeftToRight,
        size: 0,
    };
    let shaped = shape(&without_gpos, &run, &[]).glyphs;
    assert!(shaped[1..].iter().all(|glyph| glyph.unsafe_to_break));
    let text = "ab".repeat(200);
    let long = Run {
        text: &text,
        range: 0..text.len(),
        ..run
    };
    let shaped = shape(&without_gpos, &long, &[]).glyphs;
    assert!(shaped[1..].iter().all(|glyph| glyph.unsafe_to_break));
    // Beside `GPOS` the table kerns along the line only.
    let gpos = layout_table(&[(b"cpsp", &[])], &[], &[]);
    let with_gpos = face(&[(b"kern", table), (b"GPOS", gpos)]);
    assert_eq!(heights(&with_gpos, "abecde"), [0; 6]);
}

#[test]
fn kern_table_applies_without_gpos() {
    let face = kern_table_face();
    let shaped = run(&face, "av", &[]);
    // Half the kerning on each side, the second moved back by its half.
    assert_eq!(shaped[0].2, i32::from(advance(1)) - 20);
    assert_eq!(shaped[1].2, i32::from(advance(22)) - 20);
    assert_eq!(shaped[1].3, [-20, 0]);
}

#[test]
fn kern_table_applies_only_for_shapers_that_position_by_fallback() {
    // HarfBuzz 15.2.0 (the system library, run as a black box on fonts
    // with only a `kern` table) kerns with the table for the default,
    // Arabic, Hebrew, and Hangul shapers, and for no other, even with
    // `kern` asked for: the rule is the shaper's, not the glyphs'.
    let face = kern_table_face();
    let kerned = i32::from(advance(1)) - 20;
    let plain = i32::from(advance(1));
    for (script, expected) in [
        (Script::Latin, kerned),
        (Script::Arabic, kerned),
        (Script::Hebrew, kerned),
        (Script::Hangul, kerned),
        (Script::Devanagari, plain),
        (Script::Khmer, plain),
        (Script::Myanmar, plain),
        (Script::Thai, plain),
        (Script::Balinese, plain),
    ] {
        for features in [&[][..], &[Feature::new(b"kern", 1)]] {
            let shaped = run_in(&face, "av", script, "", features);
            assert_eq!(shaped[0].2, expected, "{script:?} {features:?}");
        }
    }
}

#[test]
fn normalization_composes_where_the_face_has_the_composite() {
    let face = face(&[]);
    // e + U+0301 composes to é (30), which the face has.
    assert_eq!(glyphs(&run(&face, "e\u{301}", &[])), [30]);
    // é decomposes to nothing else, as the face has it.
    assert_eq!(glyphs(&run(&face, "é", &[])), [30]);
    // Marks reorder by combining class: the dot below (220) before the
    // acute (230); a, without a composite, keeps its marks.
    assert_eq!(glyphs(&run(&face, "a\u{301}\u{323}", &[])), [1, 29, 28]);
}

#[test]
fn a_letter_without_marks_after_it_recomposes() {
    // The Universal Shaping Engine decomposes LA LENGA TEDUNG to LA LENGA
    // and the vowel sign TEDUNG, a mark, though the text holds none.
    let shaped = run_in(&face(&[]), "\u{1B0E}", Script::Balinese, "", &[]);
    assert_eq!(glyphs(&shaped), [78]);
}

#[test]
fn marks_without_gpos_are_placed_by_fallback() {
    // Without GDEF, marks get their class from the general category and
    // their place from extents: centered over the base, above it.
    let face = face(&[]);
    let shaped = run(&face, "a\u{301}", &[]);
    assert_eq!(shaped[1].2, 0);
    let base_advance = i32::from(advance(1));
    // Centered: (advance − mark width) / 2 − the base's advance.
    assert_eq!(shaped[1].3[0], (base_advance - 100) / 2 - base_advance);
    assert!(shaped[1].3[1] > 0, "an above mark rises");
}

#[test]
fn marks_without_gpos_follow_their_kerned_base() {
    // Kerning moves 'v' 20 units left and takes as much off its advance.
    let shaped = run(&kern_table_face(), "av\u{301}", &[]);
    let (base, mark) = (&shaped[1], &shaped[2]);
    let full_advance = i32::from(advance(22));
    assert_eq!((base.2, base.3), (full_advance - 20, [-20, 0]));
    assert_eq!(mark.3[0], -20 + (full_advance - 100) / 2 - base.2);
}

#[test]
fn marks_without_gpos_pile_up_to_the_greatest_position() {
    // Each mark is 65.534 units tall and sits a gap of 62 above the one
    // before, so the pile passes 2³¹ units within 32.800 marks.
    let face = face_between(-32_767, 32_767, &[]);
    let shaped = run(&face, &format!("a{}", "\u{301}".repeat(32_800)), &[]);
    assert_eq!(shaped[1].3[1], 65_534 + 62);
    assert_eq!(shaped[32_800].3[1], i32::MAX);
    // Below, the marks stop at the least position.
    let shaped = run(&face, &format!("a{}", "\u{323}".repeat(32_800)), &[]);
    assert_eq!(shaped[1].3[1], -65_534 - 62);
    assert!(shaped[32_800].3[1] < -i32::MAX + 65_534);
}

#[test]
fn default_ignorables_draw_as_the_space_without_width() {
    let face = face(&[]);
    let shaped = run(&face, "a\u{200D}b", &[]);
    assert_eq!(glyphs(&shaped), [1, 27, 2]);
    assert_eq!(shaped[1].2, 0);
}

/// `text` shaped as Arabic, right to left, in a face whose `GSUB` has
/// `features` and `lookups`, as [`run`] gives it.
fn arabic(
    text: &str,
    features: &[(&[u8; 4], &[u16])],
    lookups: &[Lookup],
) -> Vec<(u16, u32, i32, [i32; 2])> {
    let gsub = layout_table_for(b"arab", features, &[], lookups);
    let run = Run {
        text,
        range: 0..text.len(),
        script: Script::Arabic,
        language: "",
        direction: Direction::RightToLeft,
        size: 0,
    };
    shape(&face(&[(b"GSUB", gsub)]), &run, &[])
        .glyphs
        .iter()
        .map(|g| (g.glyph, g.cluster, g.x_advance, [g.x_offset, g.y_offset]))
        .collect()
}

#[test]
fn a_zwj_breaks_the_ligatures_of_the_arabic_shapers_own_features() {
    let ligates = |tag, text| {
        let pair = lookup(4, vec![ligatures(79, &[(34, &[79])])]);
        glyphs(&arabic(text, &[(tag, &[0])], &[pair])).contains(&34)
    };
    for (tag, blocks) in [
        (b"ccmp", true),
        (b"locl", true),
        (b"medi", true),
        (b"rlig", true),
        (b"calt", true),
        (b"liga", true),
        (b"clig", true),
        (b"mset", true),
        (b"rclt", false),
        (b"curs", false),
    ] {
        // The inner two of four letters are medial.
        let (joined, apart) = if tag == b"medi" {
            (
                "\u{628}\u{628}\u{628}\u{628}",
                "\u{628}\u{628}\u{200D}\u{628}\u{628}",
            )
        } else {
            ("\u{628}\u{628}", "\u{628}\u{200D}\u{628}")
        };
        assert!(ligates(tag, joined), "{}", tag.escape_ascii());
        assert_eq!(!ligates(tag, apart), blocks, "{}", tag.escape_ascii());
    }
}

#[test]
fn arabic_calt_precedes_liga_in_a_font_without_rclt() {
    // `liga` ligates two letters, and `calt`, a later lookup, replaces
    // each letter.
    let lookups = [
        lookup(4, vec![ligatures(79, &[(34, &[79])])]),
        lookup(1, vec![single(&[79], &[35])]),
    ];
    let features: [(&[u8; 4], &[u16]); 3] = [(b"calt", &[1]), (b"liga", &[0]), (b"rclt", &[])];
    let shaped = |features| glyphs(&arabic("\u{628}\u{628}", features, &lookups));
    assert_eq!(shaped(&features[..2]), [35, 35]);
    assert_eq!(shaped(&features), [34]);
}

/// 'a' and what it encloses, `text`, shaped as Arabic, right to left, in
/// a face whose `stch` splits 'a' into 34, 35, 34, of which 35 repeats.
fn stretched(text: &str) -> Vec<(u16, u32, i32, [i32; 2])> {
    let mut split = Bytes::default();
    split.u16(1).u16(8).u16(1).u16(14).bytes(&coverage1(&[1]));
    split.u16(3).u16(34).u16(35).u16(34);
    arabic(
        &format!("a{text}"),
        &[(b"stch", &[0])],
        &[lookup(2, vec![split.0])],
    )
}

#[test]
fn a_stretching_mark_is_centred_over_a_shorter_text() {
    let shaped = stretched("\u{5E9}");
    let letter = i32::from(advance(40));
    let [end, repeated, start] = [34, 35, 34].map(|glyph| i32::from(advance(glyph)));
    assert_eq!(glyphs(&shaped), [40, 34, 35, 34]);
    // The pieces stand after the letter without advances, from right to
    // left.
    let left = shaped[1].3[0] + letter;
    let right = shaped[3].3[0] + letter + start;
    assert_eq!(right - left, start + repeated + end);
    assert_eq!(left + right, letter);
}

#[test]
fn a_stretching_mark_takes_at_most_256_glyphs() {
    // 200 letters of 500 units take 221 of the repeating glyph of 450,
    // and 400 would take 443.
    assert_eq!(stretched(&"\u{5E9}".repeat(200)).len(), 200 + 2 + 221);
    assert_eq!(stretched(&"\u{5E9}".repeat(400)).len(), 400 + 256);
}

/// A `morx` of one chain with one subtable of `kind`, applied by default,
/// whose state machine classes the glyphs from 1 on by `classes`, has a
/// row of entry indices for each state, and carries `entries` of a state,
/// flags, and the kind's data; `tables` are the kind's. O(table bytes).
fn morx(
    kind: u8,
    classes: &[u16],
    rows: &[&[u16]],
    entries: &[&[u16]],
    tables: &[Vec<u8>],
) -> Vec<u8> {
    let words = |words: &[u16]| {
        let mut out = Bytes::default();
        for &word in words {
            out.u16(word);
        }
        out.0
    };
    let mut parts = vec![
        [words(&[8, 1, classes.len() as u16]), words(classes)].concat(),
        words(&rows.concat()),
        words(&entries.concat()),
    ];
    parts.extend_from_slice(tables);
    let mut body = Bytes::default();
    body.u32(rows[0].len() as u32);
    let mut at = 4 + 4 * parts.len();
    for part in &parts {
        body.u32(at as u32);
        at += part.len();
    }
    body.bytes(&parts.concat());
    let mut out = Bytes::default();
    out.u16(2).u16(0).u32(1);
    out.u32(1).u32(16 + 12 + body.len() as u32).u32(0).u32(1);
    out.u32(12 + body.len() as u32)
        .u32(0x2000_0000 | u32::from(kind))
        .u32(1);
    out.bytes(&body.0);
    out.0
}

#[test]
fn a_morx_table_of_more_than_1024_subtables_is_ignored() {
    // One subtable makes 'a' 50, after `count` − 1 that do nothing.
    let shaped = |count: u32| {
        let mut table = Bytes::default();
        let one = [0, 8, 0, 1, 0, 1, 0, 50];
        let length = 12 * count + one.len() as u32;
        table.u16(2).u16(0).u32(1);
        table.u32(1).u32(16 + length).u32(0).u32(count);
        for _ in 1..count {
            table.u32(12).u32(3).u32(0);
        }
        table.u32(12 + one.len() as u32).u32(0x2000_0004).u32(1);
        table.bytes(&one);
        glyphs(&run(&face(&[(b"morx", table.0)]), "ab", &[]))
    };
    assert_eq!(shaped(1024), [50, 2]);
    assert_eq!(shaped(1025), [1, 2]);
}

#[test]
fn a_ligature_action_that_reads_past_a_table_ends_alone() {
    const PUSH: u16 = 0x8000;
    const ACT: u16 = 0x2000;
    // 'a' then 'b' runs an action whose component is far past the list;
    // 'a' then 'c' makes 50 from components 0 and 0.
    let mut actions = Bytes::default();
    actions
        .u32(0x9FFF_FFFF)
        .u32(0x3FFF_FFFF - 2)
        .u32(0xBFFF_FFFF);
    let table = morx(
        2,
        &[4, 5, 6],
        &[&[0, 0, 0, 0, 1, 0, 0], &[0; 7], &[0, 0, 0, 0, 1, 2, 3]],
        &[
            &[0, 0, 0],
            &[2, PUSH, 0],
            &[0, PUSH | ACT, 0],
            &[0, PUSH | ACT, 1],
        ],
        &[actions.0, vec![0, 0], vec![0, 50]],
    );
    let shaped = run(&face(&[(b"morx", table)]), "abac", &[]);
    assert_eq!(glyphs(&shaped), [1, 2, 50]);
}

#[test]
fn a_morx_subtable_is_read_past_the_length_it_claims() {
    const PUSH: u16 = 0x8000;
    const ACT: u16 = 0x2000;
    // 'a' then 'b' makes 50, the last word of the table.
    let mut actions = Bytes::default();
    actions.u32(0x3FFF_FFFF - 1).u32(0xBFFF_FFFF);
    let table = morx(
        2,
        &[4, 5],
        &[&[0, 0, 0, 0, 1, 0], &[0; 6], &[0, 0, 0, 0, 1, 2]],
        &[&[0, 0, 0], &[2, PUSH, 0], &[0, PUSH | ACT, 0]],
        &[actions.0, vec![0, 0], vec![0, 50]],
    );
    // The chain's length is at 12 and the subtable's at 24.
    for claims in [&[][..], &[12], &[24], &[12, 24]] {
        let mut table = table.clone();
        for &at in claims {
            let length = u32::from_be_bytes(table[at..at + 4].try_into().expect("4 bytes"));
            table[at..at + 4].copy_from_slice(&(length - 2).to_be_bytes());
        }
        let shaped = run(&face(&[(b"morx", table)]), "abab", &[]);
        assert_eq!(glyphs(&shaped), [50, 50], "short at {claims:?}");
    }
}

#[test]
fn the_search_for_completers_stays_within_the_bytes_checked() {
    // 1.000 subtables read one machine of 40 states and 500 classes,
    // which lies after them; each state leads to the next.
    let (count, states, classes) = (1000, 40, 500);
    let mut table = Bytes::default();
    table.u16(2).u16(0).u32(1);
    table.u32(1).u32(16 + 28 * count).u32(0).u32(count);
    for i in 0..count {
        let classes_at = 28 * (count - i) - 12;
        table.u32(28).u32(0x2000_0000).u32(1);
        table.u32(classes).u32(classes_at).u32(classes_at + 8);
        table.u32(classes_at + 8 + 2 * classes * states);
    }
    table.u16(8).u16(1).u16(1).u16(4);
    for state in 0..states {
        for class in 0..classes {
            table.u16(if class == 4 { state as u16 } else { 0 });
        }
    }
    for state in 0..states {
        table.u16(((state + 1) % states) as u16).u16(0);
    }
    let completers = aat::completers(&Morx::parse(&table.0).expect("a table"));
    let found = completers.iter().filter(|set| set.is_some()).count();
    assert_eq!(completers.len(), 1000);
    assert_eq!(found, (64 * table.0.len() - 1) / 40_000);
}

#[test]
fn an_insertion_that_reads_past_the_list_inserts_nothing() {
    // 'b' inserts, at the mark and after itself, one glyph each, from the
    // list of one or from past its end.
    let inserted = |marked: u16, current: u16| {
        let table = morx(
            5,
            &[4, 5],
            &[&[0, 0, 0, 0, 0, 1], &[0; 6]],
            &[&[0, 0, 0xFFFF, 0xFFFF], &[0, 0x0021, current, marked]],
            &[vec![0, 50]],
        );
        glyphs(&run(&face(&[(b"morx", table)]), "abb", &[]))
    };
    assert_eq!(inserted(0xFFFF, 0), [1, 2, 50, 2, 50]);
    assert_eq!(inserted(9, 0), [1, 2, 50, 2, 50]);
    assert_eq!(inserted(0xFFFF, 9), [1, 2, 2]);
    assert_eq!(inserted(0, 9), [1, 50, 50, 2, 2]);
}

#[test]
fn a_morx_subtable_runs_for_glyphs_that_set_it_off() {
    // 'a' has a class of no effect; a glyph without a class, and 'c',
    // insert 50 after themselves.
    let table = morx(
        5,
        &[4, 1, 5],
        &[&[0, 1, 0, 0, 0, 1], &[0; 6]],
        &[&[0, 0, 0xFFFF, 0xFFFF], &[0, 0x0020, 0, 0xFFFF]],
        &[vec![0, 50]],
    );
    let face = face(&[(b"morx", table)]);
    let shaped = |text: &str| glyphs(&run(&face, text, &[]));
    assert_eq!(shaped("ad"), [1, 4]);
    assert_eq!(shaped("ac"), [1, 3, 50]);
    assert_eq!(shaped("acd"), [1, 3, 50, 4, 50]);
}

#[test]
fn a_morx_subtable_without_its_completing_glyph_leaves_breaks_safe() {
    // 'c' after 'a' becomes 50; any other glyph returns to the start.
    let table = morx(
        1,
        &[4, 1, 5],
        &[&[0, 0, 0, 0, 1, 0], &[0; 6], &[0, 0, 0, 0, 0, 2]],
        &[
            &[0, 0, 0xFFFF, 0xFFFF],
            &[2, 0, 0xFFFF, 0xFFFF],
            &[0, 0, 0xFFFF, 0],
        ],
        &[[vec![0, 0, 0, 4], vec![0, 8, 0, 3, 0, 1, 0, 50]].concat()],
    );
    let face = face(&[(b"morx", table)]);
    let breaks = |text: &str| -> Vec<bool> {
        let run = Run {
            text,
            range: 0..text.len(),
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        let shaped = shape(&face, &run, &[]).glyphs;
        shaped.iter().map(|glyph| !glyph.unsafe_to_break).collect()
    };
    assert_eq!(breaks("aa"), [true, true]);
    assert_eq!(breaks("aaac"), [true, false, true, false]);
}

#[test]
fn hebrew_composes_presentation_forms_without_mark_positioning() {
    let plain = face(&[]);
    // Shin with shin dot takes U+FB2A, which normalization does not
    // compose to, from the Hebrew shaper of a face without `mark`.
    let shaped = run_in(&plain, "\u{5E9}\u{5C1}", Script::Hebrew, "", &[]);
    assert_eq!(glyphs(&shaped), [42]);
    let shaped = run_in(&plain, "\u{5E9}\u{5C1}", Script::Latin, "", &[]);
    assert_eq!(glyphs(&shaped), [40, 41]);
    // A `mark` feature, even without lookups, keeps the letter and its
    // point apart for `GPOS` to place, in visual order right to left, but
    // not in a `GPOS` without the `hebr` script, which positions nothing.
    for (script, expected) in [(b"hebr", &[41, 40][..]), (b"latn", &[42])] {
        let gpos = layout_table_for(script, &[(b"mark", &[])], &[], &[]);
        let marked = face(&[(b"GPOS", gpos)]);
        let shaped = run_in(&marked, "\u{5E9}\u{5C1}", Script::Hebrew, "", &[]);
        assert_eq!(glyphs(&shaped), expected);
    }
}

#[test]
fn hebrew_positions_by_gpos_only_with_the_hebr_script() {
    // GPOS under `latn` alone widens the shin by 7, for Latin runs but
    // not Hebrew ones.
    let mut single_pos = Bytes::default();
    single_pos
        .u16(1)
        .u16(8)
        .u16(0x0004)
        .i16(7)
        .bytes(&coverage1(&[40]));
    let gpos = layout_table(&[(b"kern", &[0])], &[], &[lookup(1, vec![single_pos.0])]);
    let face = face(&[(b"GPOS", gpos)]);
    let shaped = run_in(&face, "\u{5E9}", Script::Latin, "", &[]);
    assert_eq!(shaped[0].2, i32::from(advance(40)) + 7);
    let shaped = run_in(&face, "\u{5E9}", Script::Hebrew, "", &[]);
    assert_eq!(shaped[0].2, i32::from(advance(40)));
}

#[test]
fn hebrew_moves_a_meteg_between_patah_and_sheva() {
    // Shin, sheva, patah, meteg sort to patah, sheva, meteg; the Hebrew
    // shaper then moves the meteg before the sheva, as HarfBuzz's does,
    // and the default shaper leaves them sorted. The Hebrew run comes in
    // visual order, right to left.
    let face = face(&[]);
    let text = "\u{5E9}\u{5B0}\u{5B7}\u{5BD}";
    let hebrew = run_in(&face, text, Script::Hebrew, "", &[]);
    assert_eq!(glyphs(&hebrew), [72, 74, 73, 40]);
    let latin = run_in(&face, text, Script::Latin, "", &[]);
    assert_eq!(glyphs(&latin), [40, 73, 72, 74]);
}

#[test]
fn hangul_composes_jamo_the_face_covers() {
    let face = face(&[]);
    // ᄀ + ᅡ compose to 가, which the face has, in one cluster.
    let shaped = run_in(&face, "\u{1100}\u{1161}", Script::Hangul, "", &[]);
    assert_eq!(glyphs(&shaped), [33]);
    assert_eq!(shaped[0].1, 0);
}

#[test]
fn hangul_jamo_take_their_features_when_not_composed() {
    // `ljmo` maps ᄀ (31) to 34 and `vjmo` ᅡ (32) to 35.
    let gsub = layout_table(
        &[(b"ljmo", &[0]), (b"vjmo", &[1])],
        &[],
        &[
            lookup(1, vec![single(&[31], &[34])]),
            lookup(1, vec![single(&[32], &[35])]),
        ],
    );
    let face = face(&[(b"GSUB", gsub)]);
    // ᄀ ᅡ ᆨ (U+11A8, unmapped) would compose to 각, which the face
    // lacks, so the jamo stay and take their features.
    let shaped = run_in(&face, "\u{1100}\u{1161}\u{11A8}", Script::Hangul, "", &[]);
    assert_eq!(glyphs(&shaped)[..2], [34, 35]);
    assert!(
        shaped.iter().all(|g| g.1 == 0),
        "the syllable is one cluster"
    );
}

#[test]
fn hangul_tone_marks_take_one_dotted_circle() {
    let face = face(&[]);
    let circle = (49, i32::from(advance(49)));
    let shaped = |text: &str| -> Vec<(u16, i32)> {
        run_in(&face, text, Script::Hangul, "", &[])
            .iter()
            .map(|g| (g.0, g.2))
            .collect()
    };
    // The tone mark, unmapped here, goes before its base: the circle a
    // text that starts with a mark gets, one in the text, or its own.
    // The circle is a base, so it keeps its advance, and the tone mark
    // its own, unless it is placed as a mark of the letter before it.
    let tone = |advance: i32| (0, advance);
    assert_eq!(shaped("\u{302E}"), [tone(advance(0).into()), circle]);
    assert_eq!(
        shaped("\u{25CC}\u{302E}"),
        [tone(advance(0).into()), circle]
    );
    assert_eq!(shaped("a\u{302E}")[1..], [tone(0), circle]);
}

#[test]
fn an_empty_run_shapes_to_nothing() {
    let face = face(&[]);
    assert!(run(&face, "", &[]).is_empty());
    let shaped = shape(
        &face,
        &Run {
            text: "abc",
            range: 1..1,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        },
        &[],
    );
    assert!(shaped.glyphs.is_empty());
}

/// A face with a `dev2` `GSUB` of `rphf` (RA and virama → 51), `half`
/// (KA and virama → 52), and `pres` (KA's half form and SSA → 53, KA
/// and SSA → 54).
fn devanagari_face() -> FaceInstance {
    let gsub = layout_table_for(
        b"dev2",
        &[(b"rphf", &[0]), (b"half", &[1]), (b"pres", &[2])],
        &[],
        &[
            lookup(4, vec![ligatures(45, &[(51, &[46])])]),
            lookup(4, vec![ligatures(43, &[(52, &[46])])]),
            lookup(
                4,
                vec![ligatures(52, &[(53, &[44])]), ligatures(43, &[(54, &[44])])],
            ),
        ],
    );
    face(&[(b"GSUB", gsub)])
}

/// `text` shaped as Devanagari: each glyph's ID and cluster.
fn devanagari(instance: &FaceInstance, text: &str) -> Vec<(u16, u32)> {
    run_in(instance, text, Script::Devanagari, "", &[])
        .iter()
        .map(|g| (g.0, g.1))
        .collect()
}

fn ids(shaped: &[(u16, u32)]) -> Vec<u16> {
    shaped.iter().map(|g| g.0).collect()
}

#[test]
fn indic_matras_move_before_their_consonants() {
    let face = devanagari_face();
    // KA I: the I matra goes before KA, in its cluster.
    assert_eq!(devanagari(&face, "\u{915}\u{93F}"), [(47, 0), (43, 0)]);
    // SSA virama KA I: SSA has no half form, so the matra goes after its
    // explicit virama, before the base.
    assert_eq!(
        ids(&devanagari(&face, "\u{937}\u{94D}\u{915}\u{93F}")),
        [44, 46, 47, 43]
    );
    // KA virama SSA I: KA's half form takes the virama, the conjunct
    // forms, and the matra stays before it.
    assert_eq!(
        devanagari(&face, "\u{915}\u{94D}\u{937}\u{93F}"),
        [(47, 0), (53, 0)]
    );
}

#[test]
fn indic_left_matras_take_init_at_the_start_of_a_word() {
    let gsub = layout_table_for(
        b"dev2",
        &[(b"init", &[0])],
        &[],
        &[lookup(1, vec![single(&[47], &[51])])],
    );
    let face = face(&[(b"GSUB", gsub)]);
    let after = |before: &str| -> u16 {
        let text = format!("{before}\u{915}\u{93F}");
        let run = Run {
            text: &text,
            range: before.len()..text.len(),
            script: Script::Devanagari,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        shape(&face, &run, &[]).glyphs[0].glyph
    };
    for (before, matra) in [("", 51), (" ", 51), ("1", 51), ("\u{915}", 47), ("a", 47)] {
        assert_eq!(after(before), matra, "after {before:?}");
    }
    // Within a run the glyph before the syllable decides.
    let shaped = devanagari(&face, "\u{915}\u{93F}\u{915}\u{93F}");
    assert_eq!(ids(&shaped), [51, 43, 47, 43]);
}

#[test]
fn indic_reph_moves_after_its_base() {
    let face = devanagari_face();
    // RA virama KA: reph forms and goes to the syllable's end, in one
    // cluster.
    assert_eq!(
        devanagari(&face, "\u{930}\u{94D}\u{915}"),
        [(43, 0), (51, 0)]
    );
    // After a post-base matra too.
    assert_eq!(
        ids(&devanagari(&face, "\u{930}\u{94D}\u{915}\u{940}")),
        [43, 48, 51]
    );
    // RA virama alone has no other consonant: RA is the base, without
    // reph.
    assert_eq!(ids(&devanagari(&face, "\u{930}\u{94D}")), [45, 46]);
}

#[test]
fn a_zwnj_before_the_base_takes_the_half_form_from_the_consonant_before_it() {
    // `half` makes 52 of any KA before the base.
    let half = lookup(1, vec![single(&[43], &[52])]);
    let gsub = layout_table_for(b"dev2", &[(b"half", &[0])], &[], &[half]);
    let face = face(&[(b"GSUB", gsub)]);
    // KA virama SSA, and KA virama KA ZWNJ virama SSA.
    let shaped = |text| ids(&devanagari(&face, text));
    assert_eq!(shaped("\u{915}\u{94D}\u{937}"), [52, 46, 44]);
    assert_eq!(
        shaped("\u{915}\u{94D}\u{915}\u{200C}\u{94D}\u{937}"),
        [52, 46, 43, 27, 46, 44]
    );
}

#[test]
fn indic_broken_clusters_take_dotted_circles_and_lookups_keep_to_syllables() {
    let face = devanagari_face();
    // An I after a space has no base: it takes a dotted circle and goes
    // before it.
    assert_eq!(
        ids(&devanagari(&face, "\u{915}\u{93F} \u{93F}")),
        [47, 43, 27, 47, 49]
    );
    // KA and SSA are two syllables, so `pres` does not join them.
    assert_eq!(ids(&devanagari(&face, "\u{915}\u{937}")), [43, 44]);
    // A Latin run of the same characters takes no Indic shaping.
    assert_eq!(glyphs(&run(&face, "\u{915}\u{93F}", &[])), [43, 47]);
}

#[test]
fn a_lookup_within_syllables_skips_no_glyph_of_another() {
    // `pres` makes 53 of KA and RA over the marks between them, and SSA
    // is a mark here. Syllables count from 1 to 15 and over, so the RA
    // after 14 syllables of SSA has KA's number.
    let mut ligature = lookup(4, vec![ligatures(43, &[(53, &[45])])]);
    ligature.flag = 0x0008;
    let gsub = layout_table_for(b"dev2", &[(b"pres", &[0])], &[], &[ligature]);
    let face = face(&[(b"GSUB", gsub), (b"GDEF", gdef(&[(44, 44, 3)]))]);
    let text = format!("\u{915}{}\u{930}", "\u{937}".repeat(14));
    let mut expected = vec![44; 16];
    (expected[0], expected[15]) = (43, 45);
    assert_eq!(ids(&devanagari(&face, &text)), expected);
}

#[test]
fn telugu_forms_reph_only_from_ra_virama_zwj() {
    // Unicode's Telugu section (§12.7, "Reph"): modern text writes RA +
    // virama + consonant with RA in full and the consonant subjoined, and
    // a ZWJ after the virama asks for reph; HarfBuzz 15.2.0, run as a black
    // box, forms reph so, though Microsoft's Telugu specification has RA +
    // halant form reph and ZWJ prevent it. The face's `rphf` makes RA +
    // virama 71.
    let gsub = layout_table_for(
        b"tel2",
        &[(b"rphf", &[0])],
        &[],
        &[lookup(4, vec![ligatures(69, &[(71, &[70])])])],
    );
    let face = face(&[(b"GSUB", gsub)]);
    let telugu = |text: &str| glyphs(&run_in(&face, text, Script::Telugu, "", &[]));
    // RA virama KA: RA stays whole, before KA.
    assert_eq!(telugu("\u{C30}\u{C4D}\u{C15}"), [69, 70, 68]);
    // RA virama ZWJ KA: reph, after its base; the ZWJ draws as the
    // hidden space.
    assert_eq!(telugu("\u{C30}\u{C4D}\u{200D}\u{C15}"), [27, 68, 71]);
    // RA ZWJ virama KA: no reph.
    assert_eq!(telugu("\u{C30}\u{200D}\u{C4D}\u{C15}"), [69, 27, 70, 68]);
}

#[test]
fn indic_shaping_reorders_without_gsub() {
    let face = face(&[]);
    assert_eq!(ids(&devanagari(&face, "\u{915}\u{93F}")), [47, 43]);
}

#[test]
fn indic_long_broken_clusters_are_cut_with_a_circle_per_piece() {
    let face = face(&[]);
    let circles = |count: usize| {
        let text: String = std::iter::once(' ')
            .chain(std::iter::repeat_n('\u{951}', count))
            .collect();
        let shaped = devanagari(&face, &text);
        assert_eq!(
            shaped.len(),
            count + 1 + shaped.iter().filter(|g| g.0 == 49).count()
        );
        shaped.iter().filter(|g| g.0 == 49).count()
    };
    // 64 Vedic signs are one broken cluster, which takes one circle,
    // though the circle makes it long enough to cut.
    assert_eq!(circles(64), 1);
    // 100 are cut into two clusters, each with its circle.
    assert_eq!(circles(100), 2);
}

#[test]
fn an_indic_syllable_grown_past_64_glyphs_is_cut_in_one_cluster() {
    // 32 of a virama and KA after a space are one broken cluster of 64
    // glyphs, its dotted circle the 65th; the cut is no place to break.
    let text = format!(" {}", "\u{94D}\u{915}".repeat(32));
    let plain = devanagari(&face(&[]), &text);
    assert_eq!(plain.len(), 66);
    assert!(plain.iter().all(|&(_, cluster)| cluster == 0));
    // `pres` makes 53 of a virama and KA. The last KA is a piece of its
    // own, so it is not joined to the virama before it.
    let gsub = layout_table_for(
        b"dev2",
        &[(b"pres", &[0])],
        &[],
        &[lookup(4, vec![ligatures(46, &[(53, &[43])])])],
    );
    let face = face(&[(b"GSUB", gsub)]);
    let mut expected = vec![53; 35];
    (expected[0], expected[1]) = (27, 49);
    (expected[33], expected[34]) = (46, 43);
    assert_eq!(ids(&devanagari(&face, &text)), expected);
}

/// A chained context subtable of format 1 for 'a': input 'a' 'b' and
/// lookahead `ahead`, applying nothing.
fn chain_format1(ahead: &[u16]) -> Vec<u8> {
    let mut rule = Bytes::default();
    rule.u16(0).u16(2).u16(2).u16(ahead.len() as u16);
    for &glyph in ahead {
        rule.u16(glyph);
    }
    rule.u16(0);
    let mut out = Bytes::default();
    out.u16(1)
        .u16((12 + rule.len()) as u16)
        .u16(1)
        .u16(8)
        .u16(1)
        .u16(4)
        .bytes(&rule.0)
        .bytes(&coverage1(&[1]));
    out.0
}

#[test]
fn universal_broken_clusters_take_their_dotted_circle_before_ccmp() {
    // Microsoft's USE specification inserts the dotted circle of a broken
    // cluster in cluster validation, a stage before the one of `locl` and
    // `ccmp` ("How the Universal Shaping Engine works"), so `ccmp` sees
    // it, here making it 50. HarfBuzz 15.2.0, run as a black box, inserts
    // it at reordering, after the basic features, which no listed case of
    // its test data tells apart.
    let gsub = layout_table_for(
        b"bali",
        &[(b"ccmp", &[0])],
        &[],
        &[lookup(1, vec![single(&[49], &[50])])],
    );
    let face = face(&[(b"GSUB", gsub)]);
    let shaped = run_in(&face, " \u{1B36}", Script::Balinese, "", &[]);
    assert_eq!(glyphs(&shaped), [27, 50, 75]);
}

#[test]
fn searches_are_kept_only_for_data_that_reaches_the_tables_end() {
    use super::accel::{Found, GSUB};
    use super::apply::Tables;
    use crate::tables::layout::Gdef;

    // A table of 4 bytes, then a coverage of five glyphs; the coverage
    // cut short of its last glyph is another table's view of it.
    let mut data = vec![0; 4];
    data.extend(coverage1(&[3, 7, 9, 200, 300]));
    data.extend(classes2(&[(1, 4, 7), (20, 30, 5)]));
    let classes_at = 4 + coverage1(&[3, 7, 9, 200, 300]).len();
    let found = Found::default();
    let t = Tables {
        which: GSUB,
        data: &data,
        lookups: &[],
        gdef: Gdef::default(),
        found: &found,
        store: None,
        scalars: &[],
        ppem: 0,
        upem: 1000,
    };
    let whole = &data[4..];
    let cut = &data[4..classes_at - 2];
    for _ in 0..2 {
        assert_eq!(t.coverage(whole, 300), Some(4));
        assert_eq!(t.coverage(cut, 300), None);
        assert_eq!(t.coverage(cut, 9), Some(2));
        assert_eq!(t.class(&data[classes_at..], 25), 5);
        assert_eq!(t.class(&data[classes_at..data.len() - 2], 25), 0);
    }
}

#[test]
fn device_tables_that_do_not_fit_add_nothing() {
    use super::accel::{Found, GPOS};
    use super::apply::Tables;
    use crate::tables::layout::Gdef;

    // HarfBuzz 15.2.0, run as a black box at 12 pixels per em, adds a
    // value record's device delta only when its whole table fits: sizes
    // 10 to 25 in 2-bit deltas take two words, the first giving +1 pixel
    // at 12.
    let mut data = Bytes::default();
    data.u16(0).u16(10).u16(25).u16(1).u16(0x0400).u16(0);
    let found = Found::default();
    let delta = |data: &[u8]| {
        let t = Tables {
            which: GPOS,
            data,
            lookups: &[],
            gdef: Gdef::default(),
            found: &found,
            store: None,
            scalars: &[],
            ppem: 12,
            upem: 1000,
        };
        t.device(data, 2)
    };
    assert_eq!(delta(&data.0), 83.0);
    assert_eq!(delta(&data.0[..data.len() - 2]), 0.0);
}

#[test]
fn would_apply_matches_whole_sequences_with_or_without_context() {
    use super::accel::GSUB;
    use super::apply::Tables;
    use super::gsub::would_apply;
    // Context format 3: 'a' 'b'.
    let mut context = Bytes::default();
    let (cov_a, cov_b) = (coverage1(&[1]), coverage1(&[2]));
    context.u16(3).u16(2).u16(0);
    context.u16(10).u16(10 + cov_a.len() as u16);
    context.bytes(&cov_a).bytes(&cov_b);
    // Chained format 3: 'c' between 'x' and 'y'.
    let (cov_x, cov_c, cov_y) = (coverage1(&[24]), coverage1(&[3]), coverage1(&[25]));
    let at = 2 + 4 + 4 + 4 + 2;
    let mut chain = Bytes::default();
    chain.u16(3);
    chain.u16(1).u16(at as u16);
    chain.u16(1).u16((at + cov_x.len()) as u16);
    chain.u16(1).u16((at + cov_x.len() + cov_c.len()) as u16);
    chain.u16(0);
    chain.bytes(&cov_x).bytes(&cov_c).bytes(&cov_y);
    // Context format 3 rules of one glyph on {1, 64} and on {2}: glyph 65
    // passes their lookup's digest, though neither covers it.
    let rule = |covered: &[u16]| {
        let mut out = Bytes::default();
        out.u16(3).u16(1).u16(0).u16(8).bytes(&coverage1(covered));
        out.0
    };
    let gsub = layout_table(
        &[(b"ccmp", &[0, 1, 2, 3, 4, 5, 6])],
        &[],
        &[
            lookup(4, vec![ligatures(1, &[(34, &[2, 3])])]),
            lookup(5, vec![context.0]),
            lookup(6, vec![chain.0]),
            lookup(6, vec![chain_format1(&[])]),
            lookup(6, vec![chain_format1(&[3])]),
            lookup(1, vec![single(&[2], &[35])]),
            lookup(5, vec![rule(&[1, 64]), rule(&[2])]),
        ],
    );
    let instance = face(&[(b"GSUB", gsub)]);
    let face = instance.face();
    let prepared = face.layout().tables[GSUB].as_ref().expect("GSUB");
    let t = Tables {
        which: GSUB,
        data: &face.font().data()[prepared.range.clone()],
        lookups: &prepared.lookups,
        gdef: Default::default(),
        found: &face.layout().found,
        store: None,
        scalars: &[],
        ppem: 0,
        upem: 1000,
    };
    let mut rules = 0;
    let mut would = |lookup: u16, glyphs: &[u16], zero_context: bool| {
        would_apply(&t, lookup, glyphs, zero_context, &mut rules)
    };
    // The ligature of exactly its components.
    assert!(would(0, &[1, 2, 3], true));
    assert!(!would(0, &[1, 2], true));
    // The context rule's input exactly.
    assert!(would(1, &[1, 2], true));
    assert!(!would(1, &[1], true));
    assert!(!would(1, &[2, 2], true));
    // A rule with backtrack and lookahead only with context allowed.
    assert!(!would(2, &[3], true));
    assert!(would(2, &[3], false));
    assert!(would(3, &[1, 2], true));
    assert!(!would(4, &[1, 2], true));
    assert!(would(4, &[1, 2], false));
    assert!(!would(4, &[1, 3], false));
    // A single substitution of one glyph.
    assert!(would(5, &[2], true));
    assert!(!would(5, &[2, 2], true));
    assert!(!would(5, &[1], true));
    assert!(rules > 0);
    // Where the lookup's digest lets a glyph through, each format 3 rule
    // counts, whether its coverage holds the glyph or not.
    let mut counted = 0;
    assert!(!would_apply(&t, 6, &[65, 2], true, &mut counted));
    assert_eq!(counted, 2);
}

#[test]
fn thai_sara_am_decomposes_under_the_marks_before_it() {
    // KO KAI, MAI EK, SARA AM: NIKHAHIT goes under MAI EK, before it, and
    // SARA AA after, all in one cluster.
    let face = face(&[]);
    let shaped = run_in(&face, "\u{E01}\u{E48}\u{E33}", Script::Thai, "", &[]);
    assert_eq!(glyphs(&shaped), [55, 57, 56, 58]);
    assert!(shaped.iter().all(|g| g.1 == 0));
}

/// `text` shaped as Khmer: each glyph's ID and cluster.
fn khmer(instance: &FaceInstance, text: &str) -> Vec<(u16, u32)> {
    run_in(instance, text, Script::Khmer, "", &[])
        .iter()
        .map(|g| (g.0, g.1))
        .collect()
}

#[test]
fn khmer_reorders_coeng_ro_and_pre_base_vowels_for_pref() {
    // KA E COENG RO: COENG + RO goes first, then E, then KA, in one
    // cluster; `pref` ligates COENG + RO, and not COENG + KA, which
    // reordering does not give it.
    let gsub = layout_table_for(
        b"khmr",
        &[(b"pref", &[0])],
        &[],
        &[lookup(4, vec![ligatures(61, &[(63, &[62]), (64, &[59])])])],
    );
    let face = face(&[(b"GSUB", gsub)]);
    let text = "\u{1780}\u{17C1}\u{17D2}\u{179A}";
    assert_eq!(khmer(&face, text), [(63, 0), (60, 0), (59, 0)]);
    assert_eq!(ids(&khmer(&face, "\u{1780}\u{17D2}\u{1780}")), [59, 61, 59]);
}

#[test]
fn khmer_syllables_bound_their_own_features() {
    // KA KA is two syllables: `ccmp`, applied within syllables, does not
    // ligate them; `clig`, over the run, does.
    let ligature = || lookup(4, vec![ligatures(59, &[(64, &[59])])]);
    let ccmp = layout_table_for(b"khmr", &[(b"ccmp", &[0])], &[], &[ligature()]);
    let clig = layout_table_for(b"khmr", &[(b"clig", &[0])], &[], &[ligature()]);
    assert_eq!(
        ids(&khmer(&face(&[(b"GSUB", ccmp)]), "\u{1780}\u{1780}")),
        [59, 59]
    );
    assert_eq!(
        ids(&khmer(&face(&[(b"GSUB", clig)]), "\u{1780}\u{1780}")),
        [64]
    );
    // A lone COENG takes a dotted circle.
    assert_eq!(
        ids(&khmer(&face(&[]), "\u{1780} \u{17D2}")),
        [59, 27, 49, 61]
    );
}

#[test]
fn khmer_takes_clig_whatever_a_caller_asks() {
    // KA KA ligates in `clig`, which Khmer spelling needs, or in `liga`,
    // which is the caller's to choose.
    let face = |tag: &[u8; 4]| {
        let ligature = lookup(4, vec![ligatures(59, &[(64, &[59])])]);
        let gsub = layout_table_for(b"khmr", &[(tag, &[0])], &[], &[ligature]);
        face(&[(b"GSUB", gsub)])
    };
    let khmer = |face: &FaceInstance, feature: Feature| {
        glyphs(&run_in(
            face,
            "\u{1780}\u{1780}",
            Script::Khmer,
            "",
            &[feature],
        ))
    };
    let (clig, liga) = (face(b"clig"), face(b"liga"));
    assert_eq!(khmer(&clig, Feature::new(b"clig", 0)), [64]);
    let range = Feature {
        end: 3,
        ..Feature::new(b"clig", 0)
    };
    assert_eq!(khmer(&clig, range), [64]);
    assert_eq!(khmer(&liga, Feature::new(b"clig", 0)), [59, 59]);
    assert_eq!(khmer(&liga, Feature::new(b"liga", 1)), [64]);
}

#[test]
fn myanmar_moves_vowel_e_before_its_consonant() {
    let shaped = run_in(&face(&[]), "\u{1000}\u{1031}", Script::Myanmar, "", &[]);
    assert_eq!(glyphs(&shaped), [66, 65]);
    assert!(shaped.iter().all(|g| g.1 == 0));
}

#[test]
fn myanmar_zeroes_marks_before_gpos() {
    // `dist` gives the vowel sign I, a mark, 7 units of advance back
    // after the Myanmar shaper zeroes it; the default shaper, which an
    // old `mymr` font takes, zeroes it after GPOS.
    let mut single_pos = Bytes::default();
    single_pos
        .u16(1)
        .u16(8)
        .u16(0x0004)
        .i16(7)
        .bytes(&coverage1(&[67]));
    let tables = |script: &[u8; 4]| {
        let gpos = layout_table_for(
            script,
            &[(b"dist", &[0])],
            &[],
            &[lookup(1, vec![single_pos.0.clone()])],
        );
        let gsub = layout_table_for(script, &[], &[], &[]);
        face(&[
            (b"GDEF", gdef(&[(67, 67, 3)])),
            (b"GPOS", gpos),
            (b"GSUB", gsub),
        ])
    };
    let advances = |face: &FaceInstance| -> Vec<i32> {
        run_in(face, "\u{1000}\u{102D}", Script::Myanmar, "", &[])
            .iter()
            .map(|g| g.2)
            .collect()
    };
    assert_eq!(advances(&tables(b"mym2")), [i32::from(advance(65)), 7]);
    assert_eq!(advances(&tables(b"mymr")), [i32::from(advance(65)), 0]);
}
