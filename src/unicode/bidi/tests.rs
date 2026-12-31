//! Unit tests of the bidirectional algorithm.

use super::*;
use crate::unicode::normalize;

fn class_of(c: char) -> BidiClass {
    Place::of(c).class().bidi()
}

/// A text of one character for each class.
fn text_of(classes: &[BidiClass]) -> String {
    let first =
        |&class: &BidiClass| ('\0'..).find(|&c| class_of(c) == class && props::mirror(c).is_none());
    classes.iter().filter_map(first).collect()
}

/// The level of each character that starts in the bytes `line` of `text`, which has
/// `runs` there: none empty, and none of the level of the one before.
fn spread(text: &str, line: Range<usize>, runs: &[(usize, u8)]) -> Vec<u8> {
    let mut levels = Vec::new();
    let mut last = (line.start, u8::MAX);
    for &(end, level) in runs {
        assert!(end > last.0 && level != last.1, "{runs:?} of {text:?}");
        last = (end, level);
        levels.resize(text[line.start..end].chars().count(), level);
    }
    levels
}

fn line_levels(text: &str, level: Option<u8>) -> Vec<u8> {
    let runs = Paragraph::new(text, level).line_runs(text, 0..text.len());
    spread(text, 0..text.len(), &runs)
}

fn levels(classes: &[BidiClass], level: Option<u8>) -> (u8, Vec<u8>) {
    let text = text_of(classes);
    (
        Paragraph::new(&text, level).level,
        line_levels(&text, level),
    )
}

#[test]
fn paragraph_level_follows_the_first_strong_character() {
    assert_eq!(levels(&[ON, R, L], None).0, 1);
    assert_eq!(levels(&[ON, AL], None).0, 1);
    assert_eq!(levels(&[EN, L, R], None).0, 0);
    assert_eq!(levels(&[ON], None).0, 0);
    // P2 skips isolates.
    assert_eq!(levels(&[RLI, R, PDI, L], None).0, 0);
    assert_eq!(levels(&[R, L], Some(0)).0, 0);
}

#[test]
fn only_some_classes_raise_a_level() {
    let first = |c: char| Paragraph::new(&format!("a{c}1b"), Some(0)).runs;
    for c in '\0'..=char::MAX {
        let class = class_of(c);
        let raising = matches!(class, R | AL | AN | LRE | RLE | LRO | RLO | LRI | RLI | FSI);
        assert_eq!(
            raises(&format!("one {c} two")),
            raising,
            "U+{:04X}",
            c as u32
        );
        assert!(
            !first(c).is_empty() || !matches!(class, R | AL | AN),
            "U+{:04X}",
            c as u32
        );
    }
}

/// Random numbers below what they are asked for, always the same.
fn random() -> impl FnMut(usize) -> usize {
    let mut state = 1u32;
    move |below| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
        (state >> 16) as usize % below
    }
}

/// Up to 24 characters of few kinds, without a paragraph separator.
fn random_text(random: &mut impl FnMut(usize) -> usize) -> String {
    let common = [
        "a", "\u{5D0}", "\u{627}", "1", "\u{661}", "+", ",", "$", "\u{300}", "\u{AD}",
    ];
    let neutral = [
        " ", "!", "\t", "(", ")", "[", "]", "\u{2329}", "\u{3009}", "\u{3008}", "\u{232A}",
    ];
    let explicit = [
        "\u{202A}", "\u{202B}", "\u{202C}", "\u{202D}", "\u{202E}", "\u{2066}", "\u{2067}",
        "\u{2068}", "\u{2069}", "\u{2069}",
    ];
    let all = [&common[..], &common, &neutral, &neutral, &explicit].concat();
    let kinds: Vec<&str> = (0..=random(all.len()))
        .map(|_| all[random(all.len())])
        .collect();
    (0..random(25))
        .map(|_| kinds[random(kinds.len())])
        .collect()
}

/// The level of each character of `text` before L1.
fn resolved(text: &str, level: Option<u8>) -> Vec<u8> {
    let Paragraph { level, runs, .. } = Paragraph::new(text, level);
    assert!(
        runs.last().is_none_or(|run| run.0 == text.len()),
        "{text:?}"
    );
    let mut levels = spread(text, 0..text.len(), &runs);
    levels.resize(text.chars().count(), level);
    levels
}

#[test]
fn an_isolate_resolves_as_a_paragraph_and_is_a_neutral_to_what_is_around_it() {
    let mut random = random();
    for _ in 0..60_000 {
        let (before, behind) = (random_text(&mut random), random_text(&mut random));
        // Each isolate in it ends in it.
        let mut open = 0;
        let mut inside = String::from("!");
        for c in random_text(&mut random).chars() {
            match class_of(c) {
                LRI | RLI | FSI => open += 1,
                PDI if open == 0 => continue,
                PDI => open -= 1,
                _ => {}
            }
            inside.push(c);
        }
        inside.extend(std::iter::repeat_n('\u{2069}', open));

        let sides = ['\u{2066}', '\u{2067}'];
        let first_strong = sides[usize::from(Paragraph::new(&inside, None).level)];
        let same = [
            ('\u{2068}', first_strong),
            (sides[0], sides[0]),
            (sides[1], sides[1]),
        ];
        let (isolate, side) = same[random(3)];
        let level = [None, Some(0), Some(1)][random(3)];
        let around = |isolate: char, inside: &str| {
            resolved(&format!("{before}{isolate}{inside}\u{2069}{behind}"), level)
        };
        let mut expected = around(side, "!");
        let place = before.chars().count() + 1;
        let (base, odd) = (expected[place], expected[place] % 2);
        let own = resolved(&inside, Some(odd)).into_iter();
        expected.splice(place..=place, own.map(|level| level + base - odd));
        assert_eq!(
            around(isolate, &inside),
            expected,
            "{inside:?} between {before:?} and {behind:?} at {level:?}"
        );
    }
}

#[test]
fn past_the_deepest_level_nothing_starts_or_ends_an_embedding_or_isolate() {
    let mut random = random();
    let deepest = "\u{202B}\u{202A}".repeat(62) + "\u{202B}";
    for _ in 0..20_000 {
        // The same text with a soft hyphen for what X9 removes, and a neutral for an
        // isolate's start and end.
        let (mut text, mut plain) = (deepest.clone(), deepest.clone());
        let (mut embeddings, mut isolates) = (0, 0);
        for c in random_text(&mut random).chars() {
            let own = usize::from(isolates == 0);
            plain.push(match class_of(c) {
                // It would end the deepest embedding.
                PDF if own > embeddings => continue,
                PDF => {
                    embeddings -= own;
                    '\u{AD}'
                }
                LRE | RLE | LRO | RLO => {
                    embeddings += own;
                    '\u{AD}'
                }
                LRI | RLI | FSI => {
                    isolates += 1;
                    '!'
                }
                PDI => {
                    isolates -= 1 - own;
                    '!'
                }
                _ => c,
            });
            text.push(c);
        }
        let ends = |isolate: &str, embedding: &str| {
            isolate.repeat(isolates) + &embedding.repeat(embeddings) + "\u{202C}a1\u{5D0}"
        };
        text += &ends("\u{2069}", "\u{202C}");
        plain += &ends("!", "\u{AD}");
        assert_eq!(
            resolved(&text, Some(0)),
            resolved(&plain, Some(0)),
            "{text:?}"
        );
    }
}

#[test]
fn the_separators_and_ends_of_lines_are_at_the_paragraphs_level() {
    let mut random = random();
    for _ in 0..20_000 {
        let text = random_text(&mut random) + ["", "\n", "\r\n"][random(3)];
        let level = random(2) as u8;
        let places: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
        let places = [&places[..], &[text.len()]].concat();
        let first = random(places.len());
        let last = first + random(places.len() - first);
        let line = places[first]..places[last];
        // L1 as the rule states it.
        let mut expected = resolved(&text, Some(level))[first..last].to_vec();
        let mut resets = true;
        for (own, c) in expected
            .iter_mut()
            .rev()
            .zip(text[line.clone()].chars().rev())
        {
            let class = class_of(c);
            resets = matches!(class, S | B) || resets && resets_at_line_end(class);
            if resets {
                *own = level;
            }
        }
        let runs = Paragraph::new(&text, Some(level)).line_runs(&text, line.clone());
        assert_eq!(
            spread(&text, line.clone(), &runs),
            expected,
            "{line:?} of {text:?} at {level}"
        );
    }
}

#[test]
fn a_separator_ends_what_is_open_before_it() {
    for text in [
        "(\u{5D0}\n)a",
        "a(1\n\u{5D0})1",
        "(\u{2067}a\n\u{2069})\u{5D0}",
        "\u{202B}[a\u{2029}](a)",
    ] {
        for level in [Some(0), Some(1)] {
            let parts = paragraphs(text).flat_map(|part| line_levels(&text[part], level));
            assert_eq!(
                line_levels(text, level),
                parts.collect::<Vec<_>>(),
                "{text:?}"
            );
        }
    }
}

#[test]
fn isolates_and_brackets_past_the_deepest_level_cost_no_more_than_their_own() {
    // Asking all the text behind each would take 10^10 steps.
    for part in [
        "\u{2068}",
        "\u{2068}(",
        "\u{2066}\u{2068}",
        "(",
        "\u{202B}(\u{2068}",
    ] {
        let text = part.repeat(100_000);
        let paragraph = Paragraph::new(&text, None);
        assert_eq!(paragraph.level, 0, "{part:?}");
        assert!(
            paragraph.runs.len() <= usize::from(MAX_DEPTH) + 1,
            "{part:?}"
        );
    }
}

#[test]
fn an_isolate_is_read_ahead_with_those_in_it() {
    let text = "(\u{2068}".repeat(200) + "\u{5D0}\u{2069}!";
    let mut ahead = Ahead {
        text: &text,
        isolates: Vec::new(),
        open: Vec::new(),
        explicit_scratch: Explicit::new(0),
        stack: Vec::new(),
    };
    assert_eq!(ahead.isolate(4), (None, text.len()));
    assert_eq!(ahead.isolates.len(), 200);
    assert_eq!(ahead.isolate(800), (Some(R), 802));
}

#[test]
fn weak_types() {
    // W2: AL EN → AL AN; W1: R NSM → R R.
    assert_eq!(levels(&[AL, EN], Some(0)).1, vec![1, 2]);
    assert_eq!(levels(&[R, NSM], Some(0)).1, vec![1, 1]);
    // W4: EN CS EN stays one number; W5: ET EN → EN EN.
    assert_eq!(levels(&[R, EN, CS, EN], Some(0)).1, vec![1, 2, 2, 2]);
    assert_eq!(levels(&[R, ET, EN], Some(0)).1, vec![1, 2, 2]);
    // W7: EN after L is L.
    assert_eq!(levels(&[L, EN], Some(1)).1, vec![2, 2]);
}

#[test]
fn neutrals_and_trailing_whitespace() {
    // N1: a neutral between R and R is R; N2: between L and R it takes
    // the embedding direction.
    assert_eq!(levels(&[R, ON, R], Some(0)).1, vec![1, 1, 1]);
    assert_eq!(levels(&[L, ON, R], Some(0)).1, vec![0, 0, 1]);
    // L1: trailing whitespace returns to the paragraph level.
    assert_eq!(levels(&[R, WS], Some(0)).1, vec![1, 0]);
    assert_eq!(levels(&[L, WS, S, L], Some(1)).1, vec![2, 1, 1, 2]);
}

#[test]
fn explicit_embeddings_overrides_and_isolates() {
    assert_eq!(levels(&[RLE, L, PDF], Some(0)).1[1], 2);
    assert_eq!(levels(&[RLO, L, PDF], Some(0)).1[1], 1);
    assert_eq!(levels(&[LRI, R, PDI, R], Some(1)).1, vec![1, 3, 1, 1]);
    // FSI takes the direction of its first strong character.
    assert_eq!(levels(&[FSI, R, PDI], Some(0)).1, vec![0, 1, 0]);
    // Overflow: embeddings past level 125 are ignored.
    let mut deep = vec![LRE; 70];
    deep.push(L);
    let resolved = levels(&deep, Some(0));
    assert_eq!(*resolved.1.last().unwrap(), 124);
}

#[test]
fn brackets_pair_by_n0() {
    // From UAX #9's N0 examples: AB(CD[&ef]!)gh in an RTL paragraph.
    let text = "\u{5D0}\u{5D1}(\u{5D2}\u{5D3}[&ef]!)gh";
    assert_eq!(
        line_levels(text, Some(1)),
        vec![1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2]
    );
    // Canonically equivalent brackets pair and take the L inside them;
    // brackets that do not pair are neutrals between L and R.
    let paired = line_levels("a\u{2329}b\u{3009}\u{5D0}", Some(1));
    assert_eq!(paired, vec![2, 2, 2, 2, 1]);
    let unpaired = line_levels("a[b)\u{5D0}", Some(1));
    assert_eq!(unpaired, vec![2, 2, 2, 1, 1]);
}

#[test]
fn an_opening_bracket_stands_for_its_canonical_equivalents() {
    for c in '\0'..=char::MAX {
        if Place::of(c).class().bracket() == BracketType::Open {
            let mapping = normalize::decompose_once(c);
            assert_eq!(canonical(c), mapping.map_or(c, |(to, _)| to), "{c:?}");
        }
    }
}

#[test]
fn reordering() {
    let order = |levels: &[u8]| {
        let mut items: Vec<usize> = (0..levels.len()).collect();
        reorder(&mut items, |&item| levels[item]);
        items
    };
    assert_eq!(order(&[0, 0, 1, 1, 0]), [0, 1, 3, 2, 4]);
    assert_eq!(order(&[1, 2, 2, 1]), [3, 1, 2, 0]);
    assert_eq!(order(&[2, 2, 4, 3, 5, 5, 3]), [0, 1, 6, 5, 4, 3, 2]);
    let visual = |text: &str, level| Paragraph::new(text, level).visual_runs(text, 0..text.len());
    let runs = visual("ab \u{5D0}\u{5D1} c", Some(0));
    assert_eq!(runs, vec![(0..3, 0), (3..7, 1), (7..9, 0)]);
    assert_eq!(visual("\u{5D0} ab", Some(1)), vec![(3..5, 2), (0..3, 1)]);
}

#[test]
fn linear_reorder_matches_reference_l2_across_all_depths() {
    let reference = |levels: &[u8]| {
        let mut items: Vec<usize> = (0..levels.len()).collect();
        let highest = levels.iter().copied().max().unwrap_or(0);
        for least in (1..=highest).rev() {
            let reverses = |item: &usize| levels[*item] >= least;
            for run in items.chunk_by_mut(|a, b| reverses(a) == reverses(b)) {
                if reverses(&run[0]) {
                    run.reverse();
                }
            }
        }
        items
    };
    let check = |levels: &[u8]| {
        let mut got: Vec<usize> = (0..levels.len()).collect();
        reorder(&mut got, |&i| levels[i]);
        assert_eq!(got, reference(levels), "levels={levels:?}");
    };
    // Hostile symmetric pyramids at depth 61 and depth 125 (including > 1024 items).
    for peak in [5u8, 61, 125] {
        let mut pyramid: Vec<u8> = (0..=peak).collect();
        pyramid.extend((0..peak).rev());
        check(&pyramid);
    }
    let long: Vec<u8> = (0..1200)
        .map(|i| ((i % 250).min(249 - (i % 250))) as u8)
        .collect();
    check(&long);
    // Fuzz random sequences across full 0..=125 depth range.
    let mut rng = random();
    for _ in 0..20_000 {
        let len = 1 + rng(80);
        let levels: Vec<u8> = (0..len).map(|_| rng(126) as u8).collect();
        check(&levels);
    }
}

#[test]
fn paragraphs_split_after_separators() {
    let text = "a\r\nb\u{2029}c";
    let found: Vec<&str> = paragraphs(text).map(|range| &text[range]).collect();
    assert_eq!(found, vec!["a\r\n", "b\u{2029}", "c"]);
    assert_eq!(paragraphs("").count(), 0);
}

#[test]
fn paragraphs_split_after_every_character_of_class_b() {
    for c in '\0'..=char::MAX {
        for text in [
            format!("a{c}b"),
            format!("{c}{}", "\u{2028}é".repeat(9)),
            format!("{:32}{c}", "x"),
        ] {
            let mut separators = text.char_indices().filter(|&(_, c)| class_of(c) == B);
            let end = separators
                .next()
                .map_or(text.len(), |(at, c)| at + c.len_utf8());
            assert_eq!(paragraphs(&text).next(), Some(0..end), "{text:?}");
        }
    }
}
