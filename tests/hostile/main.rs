//! Shaping with fonts built to make it slow, each of which has as much
//! looked up, matched, or moved for a character as its tables can ask for.
//! A test asserts the glyphs, and the work as a caller sees it: the
//! instructions of a character, which must not grow with the text or with
//! what the font asks for ([`steady`]).
//!
//! Where no counter opens, the work is printed as not measured, and only
//! the glyphs are checked.

#[path = "../common/counter.rs"]
mod counter;
mod first;
mod font;
mod text;

use faetype::face::FaceInstance;
use faetype::shape::{Direction, Feature, Run, ShapedGlyph, shape};
use faetype::unicode::props::Script;

use counter::Counter;
use font::Field::{At, Is};
use font::{
    ADVANCE, MARKS, Table, coverage, font, fvar, gdef, gvar, hvar, layout, lookup, nested, store,
    table, values,
};

const A: u16 = 'a' as u16;
const B: u16 = 'b' as u16;
const C: u16 = 'c' as u16;
/// A mark that composes with no letter, and the one after it.
const MARK: u16 = 0x310;
const MARK_2: u16 = 0x311;

/// The most rules or ligatures a set may name, but for a few.
const RULES: usize = 32_000;

/// How many times the instructions of a character of the smaller of two
/// cases one of the larger may take, which asks for at least twice as much.
const GROWTH: f64 = 1.25;

/// A run of text and its font.
struct Case {
    font: FaceInstance,
    text: String,
    script: Script,
    direction: Direction,
    features: Vec<Feature>,
}

impl Case {
    /// `text` in Latin, left to right, without requested features.
    fn new(font: FaceInstance, text: impl Into<String>) -> Case {
        Case {
            font,
            text: text.into(),
            script: Script::Latin,
            direction: Direction::LeftToRight,
            features: Vec::new(),
        }
    }

    fn shape(&self, text: &str) -> Vec<ShapedGlyph> {
        let run = Run {
            text,
            range: 0..text.len(),
            script: self.script,
            language: "",
            direction: self.direction,
            size: 0,
        };
        shape(&self.font, &run, &self.features).glyphs
    }

    /// The instructions of a character, once a letter that no font here
    /// treats has been shaped, so that the font is prepared.
    fn work(&self, counter: &Counter) -> f64 {
        self.shape("z");
        let (instructions, _) = counter.count(|| self.shape(&self.text));
        instructions as f64 / self.text.chars().count() as f64
    }
}

/// The glyphs of `text` in `font`, as [`Case::new`] shapes it.
fn shaped(font: FaceInstance, text: &str) -> Vec<ShapedGlyph> {
    Case::new(font, text).shape(text)
}

/// The glyphs of `case` of the larger of `sizes`, a character of which
/// must take about as much work as one of the smaller.
fn steady([small, large]: [usize; 2], case: impl Fn(usize) -> Case) -> Vec<ShapedGlyph> {
    let larger = case(large);
    let measured = Counter::open().and_then(|counter| {
        let work = [case(small).work(&counter), larger.work(&counter)];
        counter.trouble().map(|()| work)
    });
    match measured {
        Ok([before, after]) => assert!(
            after <= GROWTH * before,
            "a character takes {after:.0} instructions at {large} and {before:.0} at {small}"
        ),
        Err(why) => println!("work not measured: {why}"),
    }
    larger.shape(&larger.text)
}

/// The IDs of `glyphs`.
fn ids(glyphs: &[ShapedGlyph]) -> Vec<u16> {
    glyphs.iter().map(|glyph| glyph.glyph).collect()
}

/// The glyphs that a font without layout tables gives `text`.
fn plain(text: &str) -> Vec<u16> {
    text.chars().map(|c| c as u16).collect()
}

fn gsub(applied: usize, lookups: Vec<Table>) -> (&'static [u8; 4], Table) {
    (b"GSUB", layout(b"DFLT", b"ccmp", applied, lookups))
}

fn gpos(applied: usize, lookups: Vec<Table>) -> (&'static [u8; 4], Table) {
    (b"GPOS", layout(b"DFLT", b"mark", applied, lookups))
}

/// A subtable of `GSUB` or `GPOS` in format 1 for the glyphs `first` to
/// `last`, with `fields` after its coverage.
fn subtable(first: u16, last: u16, fields: impl IntoIterator<Item = font::Field>) -> Table {
    let head = [Is(1), At(coverage(first, last))];
    table(head.into_iter().chain(fields))
}

/// The anchor at (`x`, `y`).
fn anchor(x: i32, y: i32) -> Table {
    vec![1, x as u16, y as u16]
}

/// Mark-to-base attachment (`GPOS` type 4) of the origin of every mark to
/// `anchor` of `base`.
fn attach(base: u16, anchor: Table) -> Table {
    let marks = MARKS.1 - MARKS.0 + 1;
    let origin = At(self::anchor(0, 0));
    let marks = [Is(marks)]
        .into_iter()
        .chain((0..marks).flat_map(|_| [Is(0), origin.clone()]));
    let bases = [Is(1), At(anchor)];
    let base = At(coverage(base, base));
    subtable(
        MARKS.0,
        MARKS.1,
        [base, Is(1), At(table(marks)), At(table(bases))],
    )
}

/// Cursive attachment (`GPOS` type 3) of the glyphs `first` to `last`: the
/// start of each joins the end of the one before it, `rise` higher.
fn join(first: u16, last: u16, rise: i32) -> Table {
    let count = last - first + 1;
    let records = (0..count).flat_map(|_| [At(anchor(0, 0)), At(anchor(ADVANCE, rise))]);
    subtable(first, last, [Is(count)].into_iter().chain(records))
}

/// Single positioning (`GPOS` type 1) of `glyph` higher by `rise`.
fn raise(glyph: u16, rise: i32) -> Table {
    subtable(glyph, glyph, [Is(2), Is(rise as u16)])
}

/// Single substitution (`GSUB` type 1) of `glyph` by `by`.
fn substitute(glyph: u16, by: u16) -> Table {
    subtable(glyph, glyph, [Is(by.wrapping_sub(glyph))])
}

/// A subtable for `glyph` of one set, which names `each` `count` times:
/// ligatures (`GSUB` type 4), or the rules of contexts (type 5, and 7 of
/// `GPOS`) or chained contexts (types 6 and 8).
fn set_of(glyph: u16, count: usize, each: Table) -> Table {
    let each = std::iter::repeat_n(At(each), count);
    let set = table([Is(count as u16)].into_iter().chain(each));
    subtable(glyph, glyph, [Is(1), At(set)])
}

/// A context of `glyph` alone that applies lookup `nested` to it `times`
/// times.
fn applying(glyph: u16, nested: u16, times: usize) -> Table {
    let rule = [vec![1, times as u16], [0, nested].repeat(times)].concat();
    set_of(glyph, 1, rule)
}

/// A letter whose substitution puts two others between it and its marks,
/// all of which reach back to it.
#[test]
fn marks_reach_back_to_their_base() {
    let case = |marks| {
        let pieces = At(vec![3, A, B, B]);
        let split = subtable(A, A, [Is(1), pieces]);
        let font = font(&[
            (b"GDEF", gdef(None)),
            gsub(1, vec![lookup(2, 0, vec![split])]),
            gpos(1, vec![lookup(4, 0, vec![attach(A, anchor(250, 700))])]),
        ]);
        Case::new(font, format!("a{}", "\u{310}".repeat(marks)))
    };
    let offset = |glyph: &ShapedGlyph| (glyph.glyph, glyph.x_offset, glyph.y_offset);
    let letters = [(A, 0, 0), (B, 0, 0), (B, 0, 0)];

    let glyphs: Vec<_> = steady([4_000, 16_000], case).iter().map(offset).collect();
    let mark = (MARK, 250 - 3 * ADVANCE, 700);
    assert_eq!(glyphs, [&letters[..], &[mark; 16_000]].concat());

    let leftwards = |marks| Case {
        script: Script::Thaana,
        direction: Direction::RightToLeft,
        ..case(marks)
    };
    let mut glyphs: Vec<_> = steady([4_000, 16_000], leftwards)
        .iter()
        .map(offset)
        .collect();
    glyphs.reverse();
    let mark = (MARK, 250 + 2 * ADVANCE, 700);
    assert_eq!(glyphs, [&letters[..], &[mark; 16_000]].concat());
}

/// Text written against its script's direction, whose clusters descend, each
/// the start of a user-perceived character.
#[test]
fn long_graphemes_turn_round_whole() {
    let case = |script, text| Case {
        script,
        direction: Direction::RightToLeft,
        ..Case::new(font(&[(b"GDEF", gdef(None))]), text)
    };
    let clusters = |glyphs: Vec<ShapedGlyph>| -> Vec<(u16, u32)> {
        glyphs.iter().map(|g| (g.glyph, g.cluster)).collect()
    };
    // Ignorable characters are deleted in a font without a space.
    let glyphs = steady([4_000, 16_000], |count| {
        case(Script::Latin, format!("a{}b", "\u{200C}".repeat(count)))
    });
    assert_eq!(clusters(glyphs), [(B, 1 + 3 * 16_000), (A, 0)]);
    // A SARA AM is written as a SARA AA after a NIKHAHIT, which goes before
    // a tone mark.
    let glyphs = steady([2_000, 8_000], |count| {
        let text = format!("\u{E01}\u{E4B}{}", "\u{E33}".repeat(count));
        case(Script::Thai, text)
    });
    let first = [(0xE01, 0), (0xE4D, 0), (0xE4B, 0), (0xE32, 0)];
    let others = [(0xE4D, 0), (0xE32, 0)].repeat(7_999);
    assert_eq!(clusters(glyphs), [&first[..], &others].concat());
}

/// A feature for the first letter of each word, and one whose ranges
/// overlap: the last that holds a letter decides.
#[test]
fn ranged_features_apply_in_their_ranges() {
    let smcp = |value, start, end| Feature {
        range: Some(start..end),
        ..Feature::new(b"smcp", value)
    };
    let small = || {
        let lookups = vec![lookup(1, 0, vec![substitute(A, C)])];
        font(&[(b"GSUB", layout(b"DFLT", b"smcp", 1, lookups))])
    };
    let glyphs = steady([1_000, 4_000], |words| {
        let first = |word| smcp(1, 4 * word, 4 * word + 1);
        Case {
            features: (0..words as u32).map(first).collect(),
            ..Case::new(small(), "aab.".repeat(words))
        }
    });
    assert_eq!(ids(&glyphs), plain(&"cab.".repeat(4_000)));

    let case = Case {
        features: vec![smcp(1, 0, 7), smcp(0, 1, 5), smcp(1, 2, 3), smcp(0, 6, 7)],
        ..Case::new(small(), "aaaaaaaa")
    };
    assert_eq!(ids(&case.shape(&case.text)), plain("cacaacaa"));
}

/// A rule of a mark alone, in a lookup that ignores marks: what follows the
/// mark does not matter to it.
#[test]
fn rules_of_one_glyph_read_no_further() {
    let glyphs = steady([1_000, 4_000], |marks| {
        let lookups = vec![
            lookup(5, 0, vec![applying(MARK, 1, 1)]),
            lookup(5, font::IGNORE_MARKS, vec![applying(MARK, 2, 1)]),
            lookup(1, 0, vec![substitute(MARK, MARK_2)]),
        ];
        let font = font(&[(b"GDEF", gdef(None)), gsub(1, lookups)]);
        Case::new(font, format!("a{}", "\u{310}".repeat(marks)))
    });
    assert_eq!(
        ids(&glyphs),
        plain(&format!("a{}", "\u{311}".repeat(4_000)))
    );
}

/// Rules and ligatures that begin as the text does and do not match it.
#[test]
fn failed_matches_are_bounded() {
    /// `count` letters as in the text, then one that is not.
    fn letters(count: usize) -> Table {
        [vec![A; count], vec![B]].concat()
    }
    let rules = |rule| set_of(A, RULES, rule);
    let context = |count: usize| rules([vec![count as u16 + 2, 0], letters(count)].concat());
    let ligature = |count: usize| rules([vec![C, count as u16 + 2], letters(count)].concat());
    let input = || rules(vec![0, 2, B, 0, 0]);
    let ahead =
        |count: usize| rules([vec![0, 1, count as u16 + 1], letters(count), vec![0]].concat());
    // The one rule of a subtable, for a letter and 64 after it, the last of
    // them another.
    let alone = |head: Vec<font::Field>, tail: Table| {
        let ahead = letters(63)
            .into_iter()
            .map(|glyph| At(coverage(glyph, glyph)));
        table(
            head.into_iter()
                .chain([Is(64)])
                .chain(ahead)
                .chain(values(&tail)),
        )
    };
    let glyph = || At(coverage(A, A));
    let chained = || alone(vec![Is(3), Is(0), Is(1), glyph()], vec![0]);
    let reverse = || alone(vec![Is(1), glyph(), Is(0)], vec![1, C]);

    // Each with its lookup type, the characters of the text, and the sizes
    // for which it asks for its subtables.
    type Subtables<'a> = &'a dyn Fn(usize) -> Vec<Table>;
    let cases: [(&str, u16, usize, [usize; 2], Subtables); 8] = [
        ("contexts", 5, 8, [16, 32], &|n| vec![context(0); n]),
        ("values of contexts", 5, 16, [12, 48], &|n| vec![context(n)]),
        ("chained contexts", 6, 8, [16, 32], &|n| vec![input(); n]),
        ("values of chained contexts", 6, 16, [12, 48], &|n| {
            vec![ahead(n)]
        }),
        ("ligatures", 4, 8, [16, 32], &|n| vec![ligature(0); n]),
        ("components of ligatures", 4, 16, [12, 48], &|n| {
            vec![ligature(n)]
        }),
        ("lone chained contexts", 6, 64, [8_000, 32_000], &|n| {
            vec![chained(); n]
        }),
        ("lone reverse chains", 8, 64, [8_000, 32_000], &|n| {
            vec![reverse(); n]
        }),
    ];
    for (name, kind, characters, sizes, subtables) in cases {
        println!("{name}");
        let text = "a".repeat(characters);
        let glyphs = steady(sizes, |size| {
            let lookups = vec![lookup(kind, 0, subtables(size))];
            Case::new(font(&[gsub(1, lookups)]), text.as_str())
        });
        assert_eq!(ids(&glyphs), plain(&text), "{name}");
    }
}

/// Ligatures that decide for each syllable whether its RA forms a reph.
#[test]
fn asking_whether_a_reph_forms_is_bounded() {
    let text = "\u{930}\u{94D}\u{915}".repeat(4);
    let glyphs = steady([40, 160], |subtables| {
        let ligatures = set_of(0x930, RULES, vec![C, 2, B]);
        let lookups = vec![lookup(4, 0, vec![ligatures; subtables])];
        let font = font(&[(b"GSUB", layout(b"dev2", b"rphf", 1, lookups))]);
        Case {
            script: Script::Devanagari,
            ..Case::new(font, text.as_str())
        }
    });
    assert_eq!(ids(&glyphs), plain(&text));
}

/// A nested lookup whose subtables all begin with the letter it is applied
/// to 100 times, and hold nothing for it.
#[test]
fn subtables_of_nested_lookups_are_bounded() {
    let context = subtable(A, A, [Is(1), Is(0)]);
    let pairs = subtable(A, A, [Is(4), Is(0), Is(1), Is(0)]);
    let text = "a".repeat(8);
    for (tag, applying_kind, kind, nested) in [(b"GSUB", 5, 5, context), (b"GPOS", 7, 2, pairs)] {
        println!("lookup type {kind}");
        let glyphs = steady([4_000, 16_000], |subtables| {
            let lookups = vec![
                lookup(applying_kind, 0, vec![applying(A, 1, 100)]),
                lookup(kind, 0, vec![nested.clone(); subtables]),
            ];
            Case::new(
                font(&[(tag, layout(b"DFLT", b"calt", 1, lookups))]),
                text.as_str(),
            )
        });
        assert_eq!(ids(&glyphs), plain(&text));
    }
}

/// A word whose letters each join the one before it 10 units higher, with a
/// mark on each: a mark lies as far off the line as its letter.
#[test]
fn marks_follow_a_joined_word() {
    let glyphs = steady([1_000, 4_000], |letters| {
        let lookups = vec![
            lookup(3, font::IGNORE_MARKS, vec![join(A, A, 10)]),
            lookup(4, 0, vec![attach(A, anchor(250, 700))]),
        ];
        let font = font(&[(b"GDEF", gdef(None)), gpos(2, lookups)]);
        Case::new(font, "a\u{310}".repeat(letters))
    });
    let heights: Vec<_> = glyphs.iter().map(|g| (g.glyph, g.y_offset)).collect();
    let expected: Vec<_> = (0..4_000)
        .flat_map(|letter| [(A, 10 * letter), (MARK, 700 + 10 * letter)])
        .collect();
    assert_eq!(heights, expected);
}

/// A mark on the end of a joined word, which a rule by turns places and
/// raises the word under, 32.000 times: each time it may lie elsewhere.
#[test]
fn marks_on_a_moving_word_are_bounded() {
    let text = format!("{}b\u{310}", "a".repeat(20));
    let glyphs = steady([16, 64], |times| {
        let turns = [1, 1, 0, 2].repeat(32_000);
        let rule = [vec![2, 64_000, MARK], turns].concat();
        let mut lookups = vec![
            lookup(3, 0, vec![join(A, B, 0)]),
            lookup(4, 0, vec![attach(B, anchor(0, 0))]),
            lookup(1, 0, vec![raise(B, 1)]),
        ];
        lookups.extend(vec![lookup(7, 0, vec![set_of(B, 1, rule)]); times]);
        let font = font(&[(b"GDEF", gdef(None)), gpos(lookups.len(), lookups)]);
        Case::new(font, text.as_str())
    });
    assert_eq!(ids(&glyphs), plain(&text));
}

/// A mark placed twice on 'c', which joins the glyph before it, as that
/// joins 'a', each 10 units higher. Between the two lookups that place it,
/// another moves the glyph between them, and the mark follows.
#[test]
fn marks_follow_what_moved_since_the_last() {
    let place = || lookup(4, 0, vec![attach(C, anchor(0, 700))]);
    let raised = lookup(1, 0, vec![raise(B, 50)]);
    let joined = lookup(3, 0, vec![join(A, C, 30)]);
    let attached = lookup(4, 0, vec![attach(A, anchor(0, 400))]);
    for (between, moving, heights) in [
        ("b", raised, [0, 60, 70, 770]),
        ("b", joined, [0, 30, 60, 760]),
        ("\u{310}", attached, [0, 400, 410, 1110]),
    ] {
        let lookups = vec![
            lookup(3, 0, vec![join(A, MARK, 10)]),
            place(),
            moving,
            place(),
        ];
        let font = font(&[(b"GDEF", gdef(None)), gpos(4, lookups)]);
        let glyphs = shaped(font, &format!("a{between}c\u{311}"));
        let found: Vec<i32> = glyphs.iter().map(|glyph| glyph.y_offset).collect();
        assert_eq!(found, heights);
    }
}

/// Each subtable of `kern` adds its own value to a pair, however many there
/// are, unless all of them are more than a run may do.
#[test]
fn subtables_of_kern_are_bounded() {
    let kern = |count: usize| {
        let pair = |value: i16| [0, 20, 1, 1, 6, 0, 0, A, A, value as u16];
        let values = std::iter::once(-10).chain(std::iter::repeat(-2));
        let subtables = values.take(count).flat_map(pair);
        let kern = [0, count as u16].into_iter().chain(subtables);
        font(&[(b"kern", kern.collect())])
    };
    let width = |glyphs: &[ShapedGlyph]| glyphs.iter().map(|glyph| glyph.x_advance).sum::<i32>();
    for (count, kerning) in [(1, -10), (2, -12), (2_000, -10 - 2 * 1_999)] {
        let glyphs = shaped(kern(count), "aa");
        assert_eq!(width(&glyphs), 2 * ADVANCE + kerning, "{count} subtables");
    }
    let glyphs = steady([50_000, 65_000], |count| Case::new(kern(count), "aa"));
    assert_eq!(width(&glyphs), 2 * ADVANCE);
}

/// Each glyph varies its advance by its own delta, whichever glyph came
/// before it.
#[test]
fn advances_vary_glyph_by_glyph() {
    let deltas: Vec<u16> = (0..0x300).collect();
    let text = "a\u{161}\u{261}b\u{162}\u{262}".repeat(3);
    let glyphs = shaped(font(&[(b"HVAR", hvar(store(1, &deltas)))]), &text);
    let found: Vec<i32> = glyphs.iter().map(|glyph| glyph.x_advance).collect();
    let expected: Vec<i32> = text.chars().map(|c| ADVANCE + c as i32).collect();
    assert_eq!(found, expected);
}

/// Each glyph on the way to the one whose metrics a composite takes asks
/// whether the instance varies, at a cost that does not grow with its axes.
/// The composites differ, as an instance keeps the advance of each.
#[test]
fn nested_metrics_vary_whatever_the_axes() {
    let glyphs = steady([16, 16_000], |axes| {
        let axes = axes as u16;
        let [glyf, loca] = nested(A, 15);
        let tables = [
            (b"fvar", fvar(axes)),
            (b"gvar", gvar(axes)),
            (b"glyf", glyf),
            (b"loca", loca),
        ];
        Case::new(font(&tables), "abcdefgh")
    });
    assert_eq!(glyphs.len(), 8);
    assert!(glyphs.iter().all(|glyph| glyph.x_advance == ADVANCE));
}

/// A delta set moves glyphs and varies their advances if it has at most
/// 1.024 regions.
#[test]
fn delta_sets_have_a_limit_of_regions() {
    for (regions, delta) in [(1, 1), (1_024, 1_024), (1_025, 0)] {
        let gdef = gdef(Some(store(regions, &[1, 2, 3])));
        let positioning = gpos(1, vec![lookup(1, 0, vec![vary()])]);
        let glyph = shaped(font(&[(b"GDEF", gdef), positioning]), "a")[0];
        let moved = (glyph.x_offset, glyph.y_offset, glyph.x_advance);
        let expected = (delta, 2 * delta, ADVANCE + 3 * delta);
        assert_eq!(moved, expected, "{regions} regions");

        let hvar = hvar(store(regions, &[1; A as usize + 1]));
        let glyph = shaped(font(&[(b"HVAR", hvar)]), "a")[0];
        assert_eq!(glyph.x_advance, ADVANCE + delta, "{regions} regions");
    }
}

/// The offset of a device table that names delta set `set` of `GDEF`'s
/// store.
fn device(set: u16) -> font::Field {
    At(vec![0, set, 0x8000])
}

/// Single positioning (`GPOS` type 1) of 'a', its offsets and its advance
/// by three delta sets.
fn vary() -> Table {
    let zeros = [Is(0), Is(0), Is(0)];
    let devices = [device(0), device(1), device(2)];
    subtable(A, A, [Is(0x77)].into_iter().chain(zeros).chain(devices))
}

/// Lookups that read delta sets for each glyph, of its value or of the
/// anchor it is placed by.
#[test]
fn deltas_of_positions_are_bounded() {
    let anchor = table([Is(3), Is(0), Is(0), device(0), device(1)]);
    for (text, positioning) in [
        ("a".repeat(8), lookup(1, 0, vec![vary()])),
        ("a\u{310}".repeat(8), lookup(4, 0, vec![attach(A, anchor)])),
    ] {
        let glyphs = steady([256, 1_024], |regions| {
            let gdef = gdef(Some(store(regions as u16, &[1; 3])));
            let positioning = gpos(4_000, vec![positioning.clone(); 4_000]);
            Case::new(font(&[(b"GDEF", gdef), positioning]), text.as_str())
        });
        assert_eq!(ids(&glyphs), plain(&text));
    }
}
