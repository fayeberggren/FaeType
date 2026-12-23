//! Paragraph layout against conformance data (`docs/design.md`, Tests):
//! the UCD's `LineBreakTest.txt` and `BidiCharacterTest.txt` through
//! `ParagraphLayout` in the bundled Comic Mono, which draws what it lacks
//! as `.notdef`, one glyph per cluster, each case also keeping the layout
//! invariants (every cluster once, cursors round-trip through carets);
//! fallback across scripts, ligature carets, a word turned round, and runs
//! of different scripts and faces aligned by their baselines in HarfBuzz's
//! test fonts; and presentation (UTS #51): face order by presentation, and
//! UTS #51's `emoji-test.txt` with Noto Color Emoji's COLRv1 and CBDT
//! builds. Each suite whose data `tools/fetch-data.sh` has not fetched
//! prints "not run" and passes.

mod common;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::color;
#[cfg(target_os = "linux")]
use faetype::discovery::{Environment, FontCollection, Match, Options, Query};
use faetype::face::{Face, FaceInstance};
#[cfg(target_os = "linux")]
use faetype::layout::Families;
use faetype::layout::{
    Affinity, Align, Cursor, Faces, Glyph, GlyphRun, Line, ParagraphLayout, ParagraphStyle,
    Presentation, Style, StyleSpan, WritingMode,
};
use faetype::shape::{Direction, ShapeCache};
use faetype::tables::base::Baseline;
use faetype::unicode::props::{self, BidiClass, EastAsianWidth, GeneralCategory, LineBreak};
use faetype::unicode::{bidi, complex, segment};

use common::number;

/// The most failures a suite lists.
const SHOWN: usize = 10;

/// Collects failures, listing the first `SHOWN`. O(1) per failure.
#[derive(Default)]
struct Failures {
    count: usize,
    shown: String,
}

impl Failures {
    fn add(&mut self, line: usize, message: impl FnOnce() -> String) {
        self.count += 1;
        if self.count <= SHOWN {
            self.shown += &format!("\n  line {line}: {}", message());
        }
    }

    fn finish(self, summary: String) -> Result<String, String> {
        if self.count == 0 {
            Ok(summary)
        } else {
            Err(format!(
                "{} failures, {summary}:{}",
                number(self.count),
                self.shown
            ))
        }
    }
}

/// The data lines of a test file with their 1-based line numbers. O(file).
fn data_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines().enumerate().filter_map(|(index, line)| {
        let data = line.split('#').next().unwrap_or("").trim();
        (!data.is_empty()).then_some((index + 1, data))
    })
}

/// Parses hexadecimal code points separated by spaces. O(line).
fn chars(text: &str) -> Result<String, String> {
    text.split_whitespace()
        .map(|hex| {
            u32::from_str_radix(hex, 16)
                .ok()
                .and_then(char::from_u32)
                .ok_or_else(|| format!("bad code point {hex}"))
        })
        .collect()
}

/// The face in `path`, face 0. O(file).
fn open(path: &Path) -> Option<FaceInstance> {
    let bytes = fs::read(path).ok()?;
    let face = Face::parse(Cow::Owned(bytes), 0).ok()?;
    Some(FaceInstance::new(Arc::new(face), &[]))
}

/// One span over `text` in `faces` at `size` pixels per em.
fn spans(text: &str, faces: &[&FaceInstance], size: f32) -> Vec<StyleSpan> {
    let faces = faces.iter().map(|&face| face.clone()).collect();
    vec![StyleSpan {
        range: 0..text.len(),
        style: Style::new(Faces::Chain(faces), size),
    }]
}

/// The first line of `layout`.
fn first(layout: &ParagraphLayout) -> Line<'_> {
    layout.lines().next().expect("a layout has a line")
}

/// Whether a line break that `LineBreakTest.txt` expects before `offset`
/// is one CSS's `line-break: normal` forbids, as `tests/unicode.rs`
/// excuses it: before a wide or ambiguous PO or after such a PR. O(n).
fn css_affix(input: &str, offset: usize) -> bool {
    let wide = |c: char| {
        matches!(
            props::get(c).east_asian_width,
            EastAsianWidth::A | EastAsianWidth::F | EastAsianWidth::W
        )
    };
    let suffix = input[offset..]
        .chars()
        .next()
        .is_some_and(|c| props::get(c).line_break == LineBreak::PO && wide(c));
    let base = input[..offset]
        .chars()
        .rev()
        .find(|&c| !matches!(props::get(c).line_break, LineBreak::CM | LineBreak::ZWJ));
    let prefix = base.is_some_and(|c| props::get(c).line_break == LineBreak::PR && wide(c));
    suffix || prefix
}

/// Whether `c` ends a line: a mandatory break or a paragraph separator.
fn is_break(c: char) -> bool {
    let p = props::get(c);
    matches!(
        p.line_break,
        LineBreak::BK | LineBreak::CR | LineBreak::LF | LineBreak::NL
    ) || p.bidi_class == BidiClass::B
}

/// Whether `c` is white space that may hang at the end of a line: layout
/// hangs it where its bidi class or its item's level puts it at the
/// paragraph's level.
fn is_space(c: char) -> bool {
    c == '\t' || (props::get(c).general_category == GeneralCategory::Zs && c != '\u{A0}')
}

/// The layout invariants (`docs/design.md`, Tests): the lines partition
/// the text; every glyph's cluster lies on its line, and each cluster's
/// glyphs are adjacent, so every cluster appears once; and every cursor,
/// each grapheme boundary on a line up to the separators that end it,
/// round-trips: hitting its primary caret gives a cursor with a caret at
/// the same place. O(lines × (graphemes × clusters on a line)).
fn invariants(layout: &ParagraphLayout, text: &str) -> Result<(), String> {
    let mut at = 0;
    for line in layout.lines() {
        if line.range.start != at {
            return Err(format!("line {:?} does not start at {at}", line.range));
        }
        at = line.range.end;
        let mut clusters: Vec<usize> = line
            .runs()
            .flat_map(|run| run.glyphs())
            .map(|glyph| glyph.cluster)
            .collect();
        if let Some(outside) = clusters.iter().find(|&&c| !line.range.contains(&c)) {
            return Err(format!("cluster {outside} off line {:?}", line.range));
        }
        clusters.dedup();
        let unique: BTreeSet<usize> = clusters.iter().copied().collect();
        if unique.len() != clusters.len() {
            return Err(format!("a cluster of line {:?} is split", line.range));
        }
        let content_end = text[line.range.clone()]
            .char_indices()
            .rev()
            .take_while(|&(_, c)| is_break(c))
            .last()
            .map_or(line.range.end, |(offset, _)| line.range.start + offset);
        let soft = !line.hard_break;
        let mut cursors: Vec<Cursor> = segment::graphemes(text)
            .chain([text.len()])
            .filter(|&o| line.range.start <= o && o <= content_end)
            .filter(|&o| !soft || o < line.range.end)
            .map(|offset| Cursor {
                offset,
                affinity: Affinity::Downstream,
            })
            .collect();
        if soft {
            cursors.push(Cursor {
                offset: line.range.end,
                affinity: Affinity::Upstream,
            });
        }
        for cursor in cursors {
            let p = layout.caret(cursor).primary;
            let hit = layout.hit_test(p.x, p.top + p.height / 2.0);
            let again = layout.caret(hit);
            let same = [Some(again.primary), again.secondary]
                .into_iter()
                .flatten()
                .any(|c| (c.x - p.x).abs() < 1e-3 && c.top == p.top);
            if !same {
                return Err(format!(
                    "{cursor:?} at {} hits {hit:?} at {again:?}",
                    number(p.x)
                ));
            }
        }
    }
    if at != text.len() {
        return Err(format!("the lines end at {at}"));
    }
    Ok(())
}

/// Comic Mono's advance at the conformance cases' 16 px per em: 1.116 of
/// its 2.048 units.
const MONO_ADVANCE: f32 = 1116.0 * 16.0 / 2048.0;

/// Re-breaks `layout`, of `text` in `spans` and `direction` in Comic Mono
/// at 16 px, at every width that could break it differently, from the
/// widest down, then at an infinite width, through `cache`, which holds
/// the runs of the cases before, and checks each against a new layout at
/// that width through an empty cache (`docs/design.md`, Paragraph layout,
/// step 3).
/// Comic Mono advances every glyph alike, so every line's content is a
/// multiple of its advance, and the half multiples up to one past the
/// text's advance reach every breaking. The widths take turns at no line
/// limit aligned to the start, one line justified, and two lines centred.
/// Returns the count of widths. O(widths × the layout's).
fn rebreaks(
    cache: &mut ShapeCache,
    layout: &mut ParagraphLayout,
    text: &str,
    spans: &[StyleSpan],
    direction: Option<Direction>,
) -> Result<usize, String> {
    let total: f32 = layout.lines().map(|line| line.width).sum();
    let steps = (2.0 * total / MONO_ADVANCE).round() as usize + 2;
    for step in (0..=steps).rev().chain([usize::MAX]) {
        let width = match step {
            usize::MAX => f32::INFINITY,
            _ => step as f32 * MONO_ADVANCE / 2.0,
        };
        let (max_lines, align) = match step % 3 {
            0 => (None, Align::Start),
            1 => (NonZeroUsize::new(1), Align::Justify),
            _ => (NonZeroUsize::new(2), Align::Center),
        };
        layout.rebreak(cache, width, max_lines, align);
        let fresh = ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            spans,
            &ParagraphStyle {
                direction,
                max_width: width,
                max_lines,
                align,
                ..ParagraphStyle::default()
            },
        );
        if *layout != fresh {
            return Err(format!(
                "re-broken at {} ({max_lines:?}, {align:?}): {:?}, not {:?}",
                number(width),
                layout.lines().collect::<Vec<_>>(),
                fresh.lines().collect::<Vec<_>>()
            ));
        }
    }
    Ok(steps + 2)
}

/// One `LineBreakTest.txt` case through layout. The breaks the file
/// allows, with the dictionary's, at cluster boundaries are the usable
/// ones, but those after a soft hyphen. Without a width, lines end exactly
/// at the mandatory breaks and paragraph ends. At 1,5 times the widest
/// stretch between usable breaks plus a pixel, every line ends at a usable
/// break, every mandatory break ends a line, a softly broken line could not
/// have taken the next usable break (the content up to it is wider than the
/// line), and the layout keeps the [`invariants`], as it does in vertical
/// lines; and the unwrapped layout [`rebreaks`] as new layouts break,
/// returning its count of widths; both shape through `cache`. O(n²) for the
/// widths, plus the invariants' and the re-breaking's.
fn line_break_case(
    cache: &mut ShapeCache,
    mono: &FaceInstance,
    input: &str,
    expected: &[usize],
) -> Result<usize, String> {
    let spans = spans(input, &[mono], 16.0);
    let len = input.len();
    let forced: BTreeSet<usize> = segment::line_breaks(input, false)
        .filter(|found| found.mandatory)
        .map(|found| found.offset)
        .chain(bidi::paragraphs(input).map(|range| range.end))
        .filter(|&at| at < len)
        .collect();
    let mut free = ParagraphLayout::new(cache, input, &spans, &ParagraphStyle::default());
    let ends: BTreeSet<usize> = free
        .lines()
        .map(|line| line.range.end)
        .filter(|&at| at < len)
        .collect();
    if ends != forced {
        return Err(format!("unwrapped lines end at {ends:?}, not {forced:?}"));
    }
    // Each cluster's advance, by its first byte, and the cluster starts.
    let mut advances: BTreeMap<usize, f32> = BTreeMap::new();
    for glyph in free.lines().flat_map(|l| l.runs()).flat_map(|r| r.glyphs()) {
        *advances.entry(glyph.cluster).or_default() += glyph.advance;
    }
    let mut starts: BTreeSet<usize> = advances.keys().copied().collect();
    starts.extend(
        input
            .char_indices()
            .filter(|&(_, c)| is_break(c) || c == '\t')
            .map(|(at, _)| at),
    );
    starts.insert(len);
    let mut allowed: BTreeSet<usize> = expected
        .iter()
        .copied()
        .filter(|&at| at > 0 && !css_affix(input, at))
        .collect();
    let uax = segment::flags(input, false);
    let mut flags = uax.clone();
    complex::breaks(input, &mut flags);
    allowed.extend((0..len).filter(|&at| flags[at] != uax[at]));
    let mark = |c: char| {
        let p = props::get(c);
        match p.line_break {
            LineBreak::SA => matches!(
                p.general_category,
                GeneralCategory::Mn | GeneralCategory::Mc
            ),
            class => matches!(class, LineBreak::CM | LineBreak::ZWJ),
        }
    };
    allowed.retain(|&at| !input[..at].trim_end_matches(mark).ends_with('\u{ad}'));
    allowed.append(&mut forced.clone());
    allowed.insert(len);
    let usable: Vec<usize> = allowed.intersection(&starts).copied().collect();
    let content = |start: usize, end: usize| -> f32 {
        let last = input[start..end]
            .char_indices()
            .rev()
            .find(|&(_, c)| !is_space(c) && !is_break(c))
            .map_or(start, |(at, c)| start + at + c.len_utf8());
        // A tab ends at the next multiple of eight advances.
        let stop = 8.0 * MONO_ADVANCE;
        let clusters = input[start..last].char_indices();
        clusters.fold(0.0, |x, (at, c)| match advances.get(&(start + at)) {
            Some(advance) => x + advance,
            None if c == '\t' => ((x / stop).floor() + 1.0) * stop,
            None => x,
        })
    };
    let mut widest = 0.0f32;
    let mut previous = 0;
    for &at in &usable {
        widest = widest.max(content(previous, at));
        previous = at;
    }
    let width = 1.5 * widest + 1.0;
    let wrapped = ParagraphLayout::new(
        cache,
        input,
        &spans,
        &ParagraphStyle {
            max_width: width,
            ..ParagraphStyle::default()
        },
    );
    for line in wrapped.lines() {
        let end = line.range.end;
        if end < len && !usable.contains(&end) {
            return Err(format!(
                "a line ends at {end}, not a usable break {usable:?}"
            ));
        }
        if !line.hard_break && end < len {
            let next = usable.iter().copied().find(|&at| at > end).unwrap_or(len);
            if content(line.range.start, next) <= width - 0.01 {
                return Err(format!("line {:?} could reach {next}", line.range));
            }
        }
    }
    let ends: BTreeSet<usize> = wrapped.lines().map(|line| line.range.end).collect();
    if let Some(missed) = forced.iter().find(|at| !ends.contains(at)) {
        return Err(format!("no line ends at the mandatory break {missed}"));
    }
    invariants(&wrapped, input)?;
    for writing_mode in [WritingMode::VerticalRl, WritingMode::VerticalLr] {
        let how = ParagraphStyle {
            writing_mode,
            max_width: width,
            ..ParagraphStyle::default()
        };
        let vertical = ParagraphLayout::new(cache, input, &spans, &how);
        invariants(&vertical, input).map_err(|error| format!("{writing_mode:?}: {error}"))?;
    }
    rebreaks(cache, &mut free, input, &spans, None)
}

/// `LineBreakTest.txt` through layout. O(file × case²).
fn line_breaks(ucd: &Path, mono: &FaceInstance) -> Option<Result<String, String>> {
    let file = fs::read_to_string(ucd.join("auxiliary/LineBreakTest.txt")).ok()?;
    let mut cache = ShapeCache::new();
    let mut failures = Failures::default();
    let (mut passed, mut rebroken) = (0, 0);
    for (line, data) in data_lines(&file) {
        let mut input = String::new();
        let mut expected = Vec::new();
        for token in data.split_whitespace() {
            match token {
                "÷" => expected.push(input.len()),
                "×" => {}
                hex => match chars(hex) {
                    Ok(c) => input.push_str(&c),
                    Err(error) => return Some(Err(format!("line {line}: {error}"))),
                },
            }
        }
        match line_break_case(&mut cache, mono, &input, &expected) {
            Ok(widths) => {
                passed += 1;
                rebroken += widths;
            }
            Err(error) => failures.add(line, || format!("{data}: {error}")),
        }
    }
    Some(failures.finish(format!(
        "{} cases pass, re-broken as new at {} widths",
        number(passed),
        number(rebroken)
    )))
}

/// One `BidiCharacterTest.txt` case through layout, on one line: the
/// paragraph level, and the clusters of its glyphs from left to right,
/// leaving out those of characters X9 removes, against the clusters of the
/// file's visual order but its tabs, which draw none, with the
/// [`invariants`], and the layout, which shapes through `cache`,
/// [`rebreaks`] as new layouts break, returning its count of widths. O(n ×
/// levels + the invariants' and the re-breaking's).
fn bidi_case(
    cache: &mut ShapeCache,
    mono: &FaceInstance,
    input: &str,
    direction: Option<Direction>,
    level: &str,
    order: &[usize],
) -> Result<usize, String> {
    let spans = spans(input, &[mono], 16.0);
    let mut layout = ParagraphLayout::new(
        cache,
        input,
        &spans,
        &ParagraphStyle {
            direction,
            ..ParagraphStyle::default()
        },
    );
    let line = first(&layout);
    if layout.line_count() != 1 {
        return Err(format!("{} lines", number(layout.line_count())));
    }
    if line.level.to_string() != level {
        return Err(format!("paragraph level {}", line.level));
    }
    let mut glyphs: Vec<usize> = line
        .runs()
        .flat_map(|run| run.glyphs())
        .map(|glyph| glyph.cluster)
        .collect();
    glyphs.dedup();
    let tab = |at: &usize| input[*at..].starts_with('\t');
    let tabs = input.char_indices().map(|(at, _)| at).filter(tab);
    let starts: BTreeSet<usize> = glyphs.iter().copied().chain(tabs).collect();
    let cluster_of = |at: usize| *starts.range(..=at).next_back().unwrap_or(&0);
    let removed = |c: char| {
        use BidiClass::*;
        matches!(props::get(c).bidi_class, RLE | LRE | RLO | LRO | PDF | BN)
    };
    let end_of = |start: usize| {
        starts
            .range(start + 1..)
            .next()
            .copied()
            .unwrap_or(input.len())
    };
    let found: Vec<usize> = glyphs
        .into_iter()
        .filter(|&start| !input[start..end_of(start)].chars().all(removed))
        .collect();
    let offsets: Vec<usize> = input.char_indices().map(|(at, _)| at).collect();
    let mut expected: Vec<usize> = order.iter().map(|&i| cluster_of(offsets[i])).collect();
    expected.retain(|at| !tab(at));
    expected.dedup();
    if found != expected {
        return Err(format!("clusters {found:?}, not {expected:?}"));
    }
    invariants(&layout, input)?;
    rebreaks(cache, &mut layout, input, &spans, direction)
}

/// `BidiCharacterTest.txt` through layout. O(file × levels).
fn bidi_characters(ucd: &Path, mono: &FaceInstance) -> Option<Result<String, String>> {
    let file = fs::read_to_string(ucd.join("BidiCharacterTest.txt")).ok()?;
    let mut cache = ShapeCache::new();
    let mut failures = Failures::default();
    let (mut passed, mut rebroken) = (0, 0);
    for (line, data) in data_lines(&file) {
        let fields: Vec<&str> = data.split(';').collect();
        let [input, direction, level, _, order] = fields[..] else {
            return Some(Err(format!("line {line}: {} fields", fields.len())));
        };
        let input = match chars(input) {
            Ok(input) => input,
            Err(error) => return Some(Err(format!("line {line}: {error}"))),
        };
        let direction = match direction.trim() {
            "0" => Some(Direction::LeftToRight),
            "1" => Some(Direction::RightToLeft),
            _ => None,
        };
        let order: Vec<usize> = order
            .split_whitespace()
            .filter_map(|index| index.parse().ok())
            .collect();
        match bidi_case(&mut cache, mono, &input, direction, level.trim(), &order) {
            Ok(widths) => {
                passed += 1;
                rebroken += widths;
            }
            Err(error) => failures.add(line, || format!("{data}: {error}")),
        }
    }
    Some(failures.finish(format!(
        "{} cases pass, re-broken as new at {} widths",
        number(passed),
        number(rebroken)
    )))
}

/// Fallback across Latin, Arabic, Hebrew, and Japanese faces, each
/// cluster in the first face that covers it, no `.notdef`, and the
/// right-to-left run's clusters reordered. O(text).
fn fallback(fonts: &Path) -> Option<Result<String, String>> {
    let latin = open(&fonts.join("OpenSans-Regular.ttf"))?;
    let arabic = open(&fonts.join("Mada-VF.ttf"))?;
    let japanese = open(&fonts.join("Mplus1p-Regular.ttf"))?;
    let text = "Hi \u{645}\u{631}\u{62d}\u{628}\u{627} \u{5e9}\u{5dc}\u{5d5}\u{5dd} \u{65e5}\u{672c}\u{3054}";
    let chain = [&latin, &arabic, &japanese];
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans(text, &chain, 20.0),
        &ParagraphStyle::default(),
    );
    if layout.line_count() != 1 {
        return Some(Err("more than one line".into()));
    }
    let mut failures = Vec::new();
    let mut order = Vec::new();
    let mut last_cluster = None;
    for run in first(&layout).runs() {
        for glyph in run.glyphs() {
            let c = text[glyph.cluster..].chars().next().expect("a cluster");
            let face = if *run.face == latin {
                "latin"
            } else if *run.face == arabic {
                "arabic"
            } else {
                "japanese"
            };
            let want = match c {
                '\u{600}'..='\u{6ff}' => "arabic",
                '\u{590}'..='\u{5ff}' | '\u{3000}'..='\u{9fff}' => "japanese",
                _ => "latin",
            };
            if face != want {
                failures.push(format!("{c:?} in the {face} face"));
            }
            if glyph.id == 0 {
                failures.push(format!("{c:?} draws .notdef"));
            }
            // A cluster may hold several glyphs, such as a joining form
            // drawn as a base and its dots; the order is of clusters.
            if last_cluster != Some(glyph.cluster) {
                order.push(c);
            }
            last_cluster = Some(glyph.cluster);
        }
    }
    let count = order.len();
    let visual: String = order.into_iter().collect();
    // The Arabic and Hebrew words and the space between them make one
    // right-to-left run, which reads from the Hebrew end.
    let expected = "Hi \u{5dd}\u{5d5}\u{5dc}\u{5e9} \u{627}\u{628}\u{62d}\u{631}\u{645} \u{65e5}\u{672c}\u{3054}";
    if visual != expected {
        failures.push(format!("visual order {visual:?}"));
    }
    Some(if failures.is_empty() {
        Ok(format!(
            "{} clusters in their faces and order",
            number(count)
        ))
    } else {
        Err(failures.join("; "))
    })
}

/// Carets inside ligatures: Noto Sans Bold's f_f_i at its `GDEF` carets
/// 360 and 719, and Roboto's fi, which has none, at half its advance;
/// hit-testing those carets returns their cursors. O(1).
fn ligature_carets(fonts: &Path) -> Option<Result<String, String>> {
    let noto = open(&fonts.join("NotoSans-Bold.ttf"))?;
    let roboto = open(&fonts.join("Roboto-Regular.gsub.fi.ttf"))?;
    let check = |face: &FaceInstance, text: &str, start: usize, carets: &[(usize, f32)]| {
        let mut failures = Vec::new();
        // 1.000 px per em: a pixel per unit for Noto's 1.000 units.
        let size = 1000.0;
        let scale = size / f32::from(face.face().units_per_em());
        let layout = ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            &spans(text, &[face], size),
            &ParagraphStyle::default(),
        );
        let mut glyphs = first(&layout).runs().flat_map(|run| run.glyphs());
        let Some(glyph) = glyphs.find(|g| g.cluster == start) else {
            failures.push(format!("{text:?}: no cluster at {start}"));
            return failures;
        };
        for &(offset, caret) in carets {
            let cursor = Cursor {
                offset,
                affinity: Affinity::Downstream,
            };
            let found = layout.caret(cursor).primary;
            let want = glyph.x + caret * scale;
            if (found.x - want).abs() > 1e-2 {
                failures.push(format!(
                    "{text:?}: caret {offset} at {}, not {}",
                    number(found.x),
                    number(want)
                ));
            }
            let hit = layout.hit_test(found.x, found.top + found.height / 2.0);
            if hit != cursor {
                failures.push(format!("{text:?}: caret {offset} hits {hit:?}"));
            }
        }
        failures
    };
    let mut failures = check(&noto, "office", 1, &[(2, 360.0), (3, 719.0)]);
    let fi = ParagraphLayout::new(
        &mut ShapeCache::new(),
        "fi",
        &spans("fi", &[&roboto], 1000.0),
        &ParagraphStyle::default(),
    );
    let glyphs: Vec<Glyph> = first(&fi).runs().flat_map(|run| run.glyphs()).collect();
    if glyphs.len() != 1 {
        failures.push(format!("Roboto's fi is {} glyphs", number(glyphs.len())));
    }
    let units = glyphs[0].advance * f32::from(roboto.face().units_per_em()) / 1000.0;
    failures.extend(check(&roboto, "fi", 0, &[(1, units / 2.0)]));
    Some(if failures.is_empty() {
        Ok("3 carets placed and hit".into())
    } else {
        Err(failures.join("; "))
    })
}

/// A Thai word turned round by an override: SARA AM, drawn in two parts, stays
/// with its own letter, so the letter behind it has a cluster and a caret of its
/// own. O(1).
fn turned_word(root: &Path) -> Option<Result<String, String>> {
    let fonts = root.join("target/data/harfbuzz/test/shape/data/text-rendering-tests/fonts");
    let thai = open(&fonts.join("FDArrayTest257.otf"))?;
    let text = "\u{202e}\u{e01}\u{e33}\u{e02}";
    let layout = one_line(text, &[&thai]);
    let glyphs = first(&layout).runs().flat_map(|run| run.glyphs());
    let clusters: Vec<usize> = glyphs.map(|glyph| glyph.cluster).collect();
    Some(match invariants(&layout, text) {
        // The override has a glyph too, without an advance.
        Ok(()) if clusters != [0, 9, 3, 3, 3] => Err(format!("its clusters are {clusters:?}")),
        checked => checked.map(|()| "2 letters in their clusters".into()),
    })
}

/// Colour changes inside a word: Noto Sans Bold's f_f_i in "office" and
/// Mada's joining forms of an Arabic word shape as without them, and the
/// glyph runs cut at the spans, a ligature in its first character's; each
/// case lists its spans and each run's span and cluster count.
/// O(text).
fn colour_spans(fonts: &Path) -> Option<Result<String, String>> {
    let noto = open(&fonts.join("NotoSans-Bold.ttf"))?;
    let mada = open(&fonts.join("Mada-VF.ttf"))?;
    let cases = [
        // "office" cut between its two f's and after the i.
        (
            &noto,
            "office",
            vec![0..2, 2..4, 4..6],
            vec![(0, 2), (2, 2)],
        ),
        // "مرحبا" cut after its second and fourth letters; right to left,
        // the runs read from the last span.
        (
            &mada,
            "\u{645}\u{631}\u{62d}\u{628}\u{627}",
            vec![0..4, 4..8, 8..10],
            vec![(2, 1), (1, 2), (0, 2)],
        ),
    ];
    let mut failures = Vec::new();
    for (face, text, ranges, runs) in cases {
        let whole = one_line(text, &[face]);
        let spans: Vec<StyleSpan> = ranges
            .iter()
            .enumerate()
            .map(|(index, range)| {
                let mut style = spans(text, &[face], 20.0).remove(0).style;
                // Its red says which span a run draws.
                style.color[0] = index as f32;
                StyleSpan {
                    range: range.clone(),
                    style,
                }
            })
            .collect();
        let split = ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            &spans,
            &ParagraphStyle::default(),
        );
        let glyphs = |layout: &ParagraphLayout| -> Vec<(u16, u32, usize)> {
            let glyphs = first(layout).runs().flat_map(|run| run.glyphs());
            glyphs.map(|g| (g.id, g.x.to_bits(), g.cluster)).collect()
        };
        if glyphs(&split) != glyphs(&whole) {
            failures.push(format!("{text:?}: {:?}", glyphs(&split)));
        }
        // Each run's span and clusters: Mada draws some letters as a base
        // and its dots, two glyphs of one cluster.
        let found: Vec<(usize, usize)> = first(&split)
            .runs()
            .map(|run| {
                let clusters: BTreeSet<usize> = run.glyphs().map(|g| g.cluster).collect();
                (run.style.color[0] as usize, clusters.len())
            })
            .collect();
        if found != runs {
            failures.push(format!("{text:?}: runs {found:?}, not {runs:?}"));
        }
    }
    Some(if failures.is_empty() {
        Ok("2 words shape across their colours".into())
    } else {
        Err(failures.join("; "))
    })
}

/// Each glyph of a one-line layout with its cluster's first character and
/// its y, with the line. O(glyphs).
fn glyph_ys(layout: &ParagraphLayout, text: &str) -> Vec<(char, f32)> {
    first(layout)
        .runs()
        .flat_map(|run| run.glyphs())
        .map(|glyph| (text[glyph.cluster..].chars().next().unwrap_or(' '), glyph.y))
        .collect()
}

/// Records in `failures` that `what` is `found` rather than `want`, when
/// they differ by more than 10⁻³. O(1).
fn expect(failures: &mut Vec<String>, what: &str, found: f32, want: f32) {
    if (found - want).abs() > 1e-3 {
        failures.push(format!("{what}: {}, not {}", number(found), number(want)));
    }
}

/// Runs of different scripts and faces sharing a line, in HarfBuzz's API
/// test fonts: Source Sans Pro, whose `BASE` puts the ideographic em box's
/// bottom 170 units below its baseline; `base.ttf`, whose Han record puts
/// it 120 below and names it Han's dominant baseline; and Noto Sans Bold,
/// with Latin and Devanagari and no `BASE`. A Han run after Latin text
/// moves so its em box's bottom meets Source Sans's, at one size and at
/// twice it, and the line's ascent and descent follow it; after Han text
/// the Latin run, and the digits Source Sans draws there, stay on the
/// baseline, as each run aligns by its own dominant baseline in the
/// dominant run's table; Devanagari, whose
/// hanging baseline no face gives, stays on the alphabetic baseline, after
/// Latin text and before it. O(1).
fn baselines(fonts: &Path) -> Option<Result<String, String>> {
    let sans = open(&fonts.join("SourceSansPro-Regular.otf"))?;
    let han = open(&fonts.join("base.ttf"))?;
    let noto = open(&fonts.join("NotoSans-Bold.ttf"))?;
    let mut failures = Vec::new();
    // Latin first, at 100 px: Han moves 50 units, 5 px, down.
    let text = "Ab \u{904d}";
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans(text, &[&sans, &han], 100.0),
        &ParagraphStyle::default(),
    );
    let line = first(&layout);
    let table = line.baselines;
    expect(
        &mut failures,
        "Latin first: the table's em box bottom",
        table.get(Baseline::IdeographicUnder).unwrap_or(f32::NAN),
        -17.0,
    );
    if table.dominant != Baseline::Alphabetic {
        failures.push(format!("Latin first: dominant {:?}", table.dominant));
    }
    for (c, y) in glyph_ys(&layout, text) {
        let want = if c == '\u{904d}' { 5.0 } else { 0.0 };
        expect(
            &mut failures,
            &format!("Latin first: {c:?}"),
            y - line.baseline,
            want,
        );
    }
    // base.ttf's 1.160 and 320 units of ascent and descent, moved 5 px
    // down, pass Source Sans's 984 and 273.
    expect(&mut failures, "Latin first: ascent", line.ascent, 111.0);
    expect(&mut failures, "Latin first: descent", line.descent, 37.0);
    // Han at twice the size: its em box's bottom, 24 px down, moves up to
    // Source Sans's at 17.
    let mut two = spans(text, &[&sans, &han], 100.0);
    two[0].range = 0..3;
    let mut large = two[0].clone();
    large.range = 3..text.len();
    large.style.size = 200.0;
    two.push(large);
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &two,
        &ParagraphStyle::default(),
    );
    let line = first(&layout);
    for (c, y) in glyph_ys(&layout, text) {
        let want = if c == '\u{904d}' { -7.0 } else { 0.0 };
        expect(
            &mut failures,
            &format!("Han at 200 px: {c:?}"),
            y - line.baseline,
            want,
        );
    }
    // Han first: its table's em box bottom is base.ttf's, and the Latin
    // run, aligning by its alphabetic baseline, stays, as do the space and
    // digits after the Han character, of Han script in Source Sans, which
    // lists no Han record and so aligns them by its DFLT record's
    // alphabetic baseline.
    let text = "\u{904d} 12 Ab 12";
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans(text, &[&sans, &han], 100.0),
        &ParagraphStyle::default(),
    );
    let line = first(&layout);
    if line.baselines.dominant != Baseline::IdeographicUnder {
        failures.push(format!("Han first: dominant {:?}", line.baselines.dominant));
    }
    expect(
        &mut failures,
        "Han first: the table's em box bottom",
        line.baselines
            .get(Baseline::IdeographicUnder)
            .unwrap_or(f32::NAN),
        -12.0,
    );
    for (c, y) in glyph_ys(&layout, text) {
        expect(
            &mut failures,
            &format!("Han first: {c:?}"),
            y - line.baseline,
            0.0,
        );
    }
    // Devanagari and Latin, in one face and in two, either first.
    for (text, chain, dominant) in [
        ("ab \u{915}\u{93f}", [&noto, &noto], Baseline::Alphabetic),
        ("\u{915}\u{93f} ab", [&noto, &noto], Baseline::Hanging),
        ("Ab \u{915}\u{93f}", [&sans, &noto], Baseline::Alphabetic),
    ] {
        let layout = ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            &spans(text, &chain, 100.0),
            &ParagraphStyle::default(),
        );
        let line = first(&layout);
        if line.baselines.dominant != dominant || line.baselines.get(Baseline::Hanging).is_some() {
            failures.push(format!("{text:?}: table {:?}", line.baselines));
        }
        for (c, y) in glyph_ys(&layout, text) {
            expect(
                &mut failures,
                &format!("{text:?}: {c:?}"),
                y - line.baseline,
                0.0,
            );
        }
    }
    Some(if failures.is_empty() {
        Ok("Han after Latin at two sizes, Latin after Han, and Devanagari with Latin on their lines".into())
    } else {
        Err(failures.join("; "))
    })
}

/// The glyphs of a one-line layout that draw, each with its run's face and
/// presentation: every glyph but its face's space glyph, which
/// default-ignorables draw with. O(glyphs).
fn drawn(layout: &ParagraphLayout) -> Vec<(FaceInstance, Presentation, u16)> {
    first(layout)
        .runs()
        .flat_map(|run| {
            let space = run.face.glyph(' ');
            run.glyphs()
                .filter(move |glyph| Some(glyph.id) != space)
                .map(move |glyph| (run.face.clone(), run.presentation, glyph.id))
        })
        .collect()
}

/// `text` on one line in `chain` at 20 px per em.
fn one_line(text: &str, chain: &[&FaceInstance]) -> ParagraphLayout {
    let spans = spans(text, chain, 20.0);
    ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        &ParagraphStyle::default(),
    )
}

/// Presentation's face order with HarfBuzz's CBDT subset of Noto Color
/// Emoji, which has ®, 8, 9, ⁉, and U+20E3 in colour, Comic Neue, which
/// has ®, 8, and 9 but neither ⁉ nor U+20E3, and Comic Mono, which has 8
/// but not ®: emoji presentation takes the colour face first; text
/// presentation of an emoji character passes over a fallback face whose
/// glyph for it is in colour, but the chain's first face keeps its own;
/// and other text keeps chain order. O(1).
fn presentation_order(
    fonts: &Path,
    mono: &FaceInstance,
    neue: &FaceInstance,
) -> Option<Result<String, String>> {
    let emoji = open(&fonts.join("NotoColorEmoji.subset.ttf"))?;
    let (text, colour) = (Presentation::Text, Presentation::Emoji);
    let emoji_first = [&emoji, neue];
    let neue_first = [neue, &emoji];
    let mono_first = [mono, &emoji, neue];
    let cases: [(&[&FaceInstance], &str, &FaceInstance, Presentation); 22] = [
        // The emoji face, first, keeps its glyphs in text presentation.
        (&emoji_first, "\u{ae}", &emoji, text),
        (&emoji_first, "\u{ae}\u{fe0e}", &emoji, text),
        (&emoji_first, "\u{ae}\u{fe0f}", &emoji, colour),
        (&emoji_first, "8", &emoji, text),
        (&emoji_first, "8\u{fe0f}\u{20e3}", &emoji, colour),
        (&emoji_first, "\u{2049}", &emoji, text),
        (&emoji_first, "\u{2049}\u{fe0f}", &emoji, colour),
        (&emoji_first, "a", neue, text),
        // As a fallback face it takes only emoji presentation and what
        // no other face covers.
        (&neue_first, "\u{ae}", neue, text),
        (&neue_first, "\u{ae}\u{fe0e}", neue, text),
        (&neue_first, "\u{ae}\u{fe0f}", &emoji, colour),
        (&neue_first, "8", neue, text),
        (&neue_first, "8\u{fe0f}\u{20e3}", &emoji, colour),
        (&neue_first, "\u{2049}", &emoji, text),
        (&neue_first, "\u{2049}\u{fe0e}", &emoji, text),
        (&neue_first, "\u{2049}\u{fe0f}", &emoji, colour),
        // A text face after it takes what the first face lacks.
        (&mono_first, "\u{ae}", neue, text),
        (&mono_first, "\u{ae}\u{fe0e}", neue, text),
        (&mono_first, "\u{ae}\u{fe0f}", &emoji, colour),
        (&mono_first, "8", mono, text),
        (&mono_first, "8\u{fe0f}\u{20e3}", &emoji, colour),
        (&mono_first, "\u{2049}", &emoji, text),
    ];
    let mut failures = Vec::new();
    for &(chain, cluster, face, presentation) in &cases {
        let found = drawn(&one_line(cluster, chain));
        if found.is_empty() || found.iter().any(|g| &g.0 != face || g.1 != presentation) {
            let first = chain[0].face().name(1);
            failures.push(format!("{cluster:?} with {first:?} first: {found:?}"));
        }
    }
    Some(if failures.is_empty() {
        Ok(format!("{} clusters in their faces", number(cases.len())))
    } else {
        Err(failures.join("; "))
    })
}

/// The emoji version of Noto Color Emoji v2.051, the pinned builds:
/// Unicode 17.0, as its release names it.
const NOTO_EMOJI_VERSION: f32 = 17.0;

/// The fully-qualified sequences of `emoji-test.txt`, each with its line
/// and emoji version, from the comment's `E<version>`. O(file).
fn fully_qualified(file: &str) -> Result<Vec<(usize, String, f32)>, String> {
    let mut out = Vec::new();
    for (index, line) in file.lines().enumerate() {
        let (data, comment) = line.split_once('#').unwrap_or((line, ""));
        let Some((points, status)) = data.split_once(';') else {
            continue;
        };
        if status.trim() != "fully-qualified" {
            continue;
        }
        let version = comment
            .split_whitespace()
            .find_map(|word| word.strip_prefix('E')?.parse::<f32>().ok())
            .ok_or_else(|| format!("line {}: no emoji version", index + 1))?;
        out.push((index + 1, chars(points)?, version));
    }
    Ok(out)
}

/// UTS #51's `emoji-test.txt` through layout with each pinned build of
/// Noto Color Emoji, COLRv1 and CBDT, after Comic Neue in the chain:
/// every fully-qualified sequence up to the build's emoji version takes
/// the colour face with emoji presentation and shapes to one glyph with a
/// colour presentation; each such sequence of a character and VS16, with
/// VS15 instead, in Comic Mono, the build, and Comic Neue, takes the first
/// of the Comic faces that covers the character with text presentation,
/// passing over the build, else the build; and two consecutive emoji of the
/// file that no sequence joins, with a ZWJ between them, shape in the
/// colour face to their glyphs apart. O(file × the shaping of a cluster).
fn emoji_sequences(
    root: &Path,
    mono: &FaceInstance,
    neue: &FaceInstance,
) -> Option<Result<String, String>> {
    let file = fs::read_to_string(root.join("target/data/emoji/emoji-test.txt")).ok()?;
    let fonts = root.join("target/data/noto-emoji/fonts");
    let builds = [
        ("COLRv1", open(&fonts.join("Noto-COLRv1.ttf"))?),
        ("CBDT", open(&fonts.join("NotoColorEmoji.ttf"))?),
    ];
    let sequences = match fully_qualified(&file) {
        Ok(sequences) => sequences,
        Err(error) => return Some(Err(error)),
    };
    let known: BTreeSet<&str> = sequences.iter().map(|(_, s, _)| s.as_str()).collect();
    let supported: Vec<&(usize, String, f32)> = sequences
        .iter()
        .filter(|(_, _, version)| *version <= NOTO_EMOJI_VERSION)
        .collect();
    let singles: Vec<&str> = supported
        .iter()
        .map(|(_, s, _)| s.as_str())
        .filter(|s| {
            s.chars().count() == 1 && props::get(s.chars().next().unwrap()).emoji_presentation
        })
        .collect();
    let mut failures = Failures::default();
    let (mut whole, mut text, mut joined) = (0, 0, 0);
    for (name, build) in &builds {
        let emoji = Presentation::Emoji;
        for &&(line, ref sequence, _) in &supported {
            let found = drawn(&one_line(sequence, &[neue, build]));
            let good = match found.as_slice() {
                [(face, presentation, id)] => {
                    face == build
                        && *presentation == emoji
                        && *id != 0
                        && color::has_color_glyph(build.face(), *id)
                }
                _ => false,
            };
            if good {
                whole += 1;
            } else {
                failures.add(line, || format!("{name}: {sequence:?} draws {found:?}"));
            }
            let mut parts = sequence.chars();
            let (Some(base), Some('\u{fe0f}'), None) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let plain = format!("{base}\u{fe0e}");
            let face = [mono, neue]
                .into_iter()
                .find(|face| face.glyph(base).is_some())
                .unwrap_or(build);
            let found = drawn(&one_line(&plain, &[mono, build, neue]));
            if found.is_empty()
                || found
                    .iter()
                    .any(|g| &g.0 != face || g.1 != Presentation::Text)
            {
                failures.add(line, || format!("{name}: {plain:?} draws {found:?}"));
            } else {
                text += 1;
            }
        }
        for pair in singles.windows(2) {
            let sequence = format!("{}\u{200d}{}", pair[0], pair[1]);
            if known.contains(sequence.as_str()) {
                continue;
            }
            let found = drawn(&one_line(&sequence, &[neue, build]));
            let apart: Vec<_> = [pair[0], pair[1]]
                .iter()
                .flat_map(|part| drawn(&one_line(part, &[neue, build])))
                .collect();
            if found != apart || found.iter().any(|g| &g.0 != build || g.1 != emoji) {
                failures.add(0, || format!("{name}: {sequence:?} draws {found:?}"));
            } else {
                joined += 1;
            }
        }
    }
    let newer = sequences.len() - supported.len();
    Some(failures.finish(format!(
        "{} sequences each one colour glyph, {} with VS15 in their text face, {} unknown \
         ZWJ sequences as their parts; {} past emoji {NOTO_EMOJI_VERSION} not run per build",
        number(whole),
        number(text),
        number(joined),
        number(newer)
    )))
}

/// A collection of HarfBuzz's Open Sans, Noto Nastaliq Urdu, Mplus 1p,
/// Noto Color Emoji subset, and Estedad, copied into a directory that a
/// configuration of one `<dir>` names, without the process's
/// environment, and that directory, which the caller removes once the
/// faces it uses are loaded. O(the fonts' bytes).
#[cfg(target_os = "linux")]
fn harfbuzz_collection(
    fonts: &Path,
    names: &[&str],
) -> Option<(Arc<FontCollection>, std::path::PathBuf)> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "layout-fonts-{}-{}",
        std::process::id(),
        names.len()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("fonts")).ok()?;
    for name in names {
        fs::copy(fonts.join(name), dir.join("fonts").join(name)).ok()?;
    }
    let conf = format!(
        "<?xml version=\"1.0\"?>\n<fontconfig><dir>{}</dir></fontconfig>\n",
        dir.join("fonts").display()
    );
    fs::write(dir.join("fonts.conf"), conf).ok()?;
    let options = Options {
        environment: Environment::default(),
        config: Some(dir.join("fonts.conf")),
        cache: None,
        language: String::new(),
        map_installed: true,
    };
    Some((Arc::new(FontCollection::scan(options)), dir))
}

/// Styles by family list: each cluster of a word takes the face
/// discovery's fallback gives it, with the axis values matching chose;
/// the style's variations replace them; and emoji presentation takes the
/// `emoji` alias's colour face before a text face. O(text).
#[cfg(target_os = "linux")]
fn family_styles(fonts: &Path) -> Option<Result<String, String>> {
    use faetype::tables::Tag;
    use faetype::unicode::props::Script;
    let names = [
        "OpenSans-Regular.ttf",
        "NotoNastaliqUrdu-Regular.ttf",
        "Mplus1p-Regular.ttf",
        "NotoColorEmoji.subset.ttf",
        "Estedad-VF.ttf",
    ];
    let (collection, dir) = harfbuzz_collection(fonts, &names)?;
    let style = |families: &[&str], weight: f32, variations: Vec<(Tag, f32)>, language: &str| {
        let query = Query {
            families: families.iter().map(|f| f.to_string()).collect(),
            weight,
            ..Query::default()
        };
        let mut style = spans("", &[], 20.0).remove(0).style;
        style.faces = Faces::Families(Families {
            collection: collection.clone(),
            query,
            variations,
        });
        style.language = language.into();
        style
    };
    let lay = |text: &str, style: Style| {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style,
        }];
        ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            &spans,
            &ParagraphStyle::default(),
        )
    };
    let instance = |found: &Match, extra: &[(Tag, f32)]| {
        let face = collection.face(found.face).expect("a matched face loads");
        let settings: Vec<(Tag, f32)> = found.variations.iter().chain(extra).copied().collect();
        FaceInstance::new(face, &settings)
    };
    let mut failures = Vec::new();
    let mut count = 0;
    // Each cluster of a word in the face fallback gives it.
    let words = [
        ("Hello", Script::Latin, "en"),
        ("\u{633}\u{644}\u{627}\u{645}", Script::Arabic, "ur"),
        ("\u{65e5}\u{672c}", Script::Han, "ja"),
        ("\u{304b}", Script::Hiragana, "ja"),
    ];
    for (text, script, language) in words {
        let layout = lay(text, style(&["Open Sans"], 400.0, Vec::new(), language));
        let query = Query::family("Open Sans");
        let starts: BTreeSet<usize> = segment::graphemes(text).collect();
        for run in first(&layout).runs() {
            for glyph in run.glyphs() {
                let end = starts.range(glyph.cluster + 1..).next().copied();
                let cluster = &text[glyph.cluster..end.unwrap_or(text.len())];
                let found = collection.fallback(&query, cluster, script, language, false);
                count += 1;
                if found.map(|found| instance(&found, &[])) != Some(run.face.clone())
                    || glyph.id == 0
                {
                    failures.push(format!("{cluster:?} in {:?}, glyph {}", run.face, glyph.id));
                }
            }
        }
    }
    // A weight request reaches Estedad's axis, and the style's variations
    // replace the value matching chose.
    let wght = Tag::new(b"wght");
    for variations in [Vec::new(), vec![(wght, 300.0)]] {
        let layout = lay(
            "\u{628}",
            style(&["Estedad"], 650.0, variations.clone(), "fa"),
        );
        let query = Query {
            families: vec!["Estedad".into()],
            weight: 650.0,
            ..Query::default()
        };
        let found = collection.match_face(&query)?;
        let want = instance(&found, &variations);
        count += 1;
        if first(&layout).runs().any(|run| *run.face != want) {
            failures.push(format!("Estedad with {variations:?}"));
        }
    }
    // A family list that matches no face and has no aliases or defaults
    // sends each cluster to fallback's last step. e with U+0301, in NFD,
    // takes Estedad, first in collection order, whose é covers its NFC
    // form though it lacks U+0301, as the layout tests coverage.
    let layout = lay("e\u{301}", style(&["Nothing"], 400.0, Vec::new(), ""));
    let nothing = Query::family("Nothing");
    let found = collection.fallback(&nothing, "\u{e9}", Script::Latin, "", false)?;
    let estedad = instance(&found, &[]);
    count += 1;
    let runs: Vec<GlyphRun> = first(&layout).runs().collect();
    let face = &collection.faces()[found.face.0 as usize];
    let family = face.family_names().next().unwrap_or_default();
    if runs.iter().any(|run| *run.face != estedad) || family != "Estedad" {
        failures.push(format!(
            "e with U+0301 in {runs:?}, not {family} {estedad:?}"
        ));
    }
    // ⁉ with VS16 takes the `emoji` alias's colour face, Noto Color
    // Emoji, though Mplus 1p, a text face, has it too; alone, it takes text
    // presentation and the face fallback's last step gives it: Mplus 1p,
    // first in collection order.
    let query = Query::family("Open Sans");
    let colour = instance(
        &collection.match_face(&Query::family("Noto Color Emoji"))?,
        &[],
    );
    let text_face = collection.fallback(&query, "\u{2049}", Script::Common, "", false)?;
    let text_face = instance(&text_face, &[]);
    for (text, presentation, face) in [
        ("\u{2049}\u{fe0f}", Presentation::Emoji, &colour),
        ("\u{2049}", Presentation::Text, &text_face),
    ] {
        let layout = lay(text, style(&["Open Sans"], 400.0, Vec::new(), ""));
        count += 1;
        let runs: Vec<GlyphRun> = first(&layout).runs().collect();
        if runs
            .iter()
            .any(|run| run.face != face || run.presentation != presentation)
        {
            failures.push(format!("{text:?}: {runs:?}"));
        }
    }
    if colour == text_face {
        failures.push("Noto Color Emoji is the text face".into());
    }
    // A collection without a face that loads draws nothing: the text
    // still lays out in lines with cursors and carets, and re-breaks.
    let (empty, empty_dir) = harfbuzz_collection(fonts, &[])?;
    let text = "Hello world\nagain \u{2049}\u{fe0f}";
    let mut nothing = style(&[], 400.0, Vec::new(), "");
    nothing.faces = Faces::Families(Families {
        collection: empty,
        query: Query::family("Open Sans"),
        variations: Vec::new(),
    });
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: nothing.clone(),
    }];
    let one = NonZeroUsize::new(1);
    let mut layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        &ParagraphStyle {
            max_width: 0.0,
            max_lines: one,
            align: Align::Justify,
            ..ParagraphStyle::default()
        },
    );
    count += 1;
    let lines = layout.line_count();
    let glyphs: usize = layout.lines().flat_map(|l| l.runs()).map(|r| r.len()).sum();
    layout.rebreak(&mut ShapeCache::new(), f32::INFINITY, None, Align::Center);
    let cursor = Cursor {
        offset: 6,
        affinity: Affinity::Downstream,
    };
    let caret = layout.caret(cursor).primary;
    let hit = layout.hit_test(caret.x, caret.top);
    let runs = layout.lines().flat_map(|l| l.runs()).count();
    if lines != 1 || glyphs != 0 || layout.line_count() != 2 || runs != 0 || hit.offset > text.len()
    {
        failures.push(format!(
            "without faces: {} lines, {} glyphs, then {:?}, {} runs, {hit:?}",
            number(lines),
            number(glyphs),
            layout.lines().map(|l| l.range.clone()).collect::<Vec<_>>(),
            number(runs)
        ));
    }
    // After "Hello " in Open Sans, "world" without a face advances
    // nothing: the carets step right through "Hello ", then all stand
    // where it ends.
    let mixed = "Hello world";
    let spans = [
        StyleSpan {
            range: 0..6,
            style: style(&["Open Sans"], 400.0, Vec::new(), ""),
        },
        StyleSpan {
            range: 6..mixed.len(),
            style: nothing,
        },
    ];
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        mixed,
        &spans,
        &ParagraphStyle::default(),
    );
    count += 1;
    let xs: Vec<f32> = (0..=mixed.len())
        .map(|offset| {
            let cursor = Cursor {
                offset,
                affinity: Affinity::Downstream,
            };
            layout.caret(cursor).primary.x
        })
        .collect();
    let rising = xs[..=6].windows(2).all(|pair| pair[0] < pair[1]);
    if xs[0] != 0.0 || !rising || xs[6..].iter().any(|&x| x != xs[6]) {
        failures.push(format!("Open Sans, then no face: carets at {xs:?}"));
    }
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&empty_dir);
    Some(if failures.is_empty() {
        Ok(format!(
            "{} clusters in the faces discovery matches",
            number(count)
        ))
    } else {
        Err(failures.join("; "))
    })
}

/// O(the suites').
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ucd = root.join("target/data/ucd");
    let fonts = root.join("target/data/harfbuzz/test/api/fonts");
    let mono = open(&root.join("tests/fonts/ComicMono.ttf")).expect("Comic Mono opens");
    let neue = open(&root.join("tests/fonts/ComicNeue-Regular.ttf")).expect("Comic Neue opens");
    let suites: [(&str, Option<Result<String, String>>); 10] = [
        ("LineBreakTest.txt", line_breaks(&ucd, &mono)),
        ("BidiCharacterTest.txt", bidi_characters(&ucd, &mono)),
        ("fallback", fallback(&fonts)),
        ("ligature carets", ligature_carets(&fonts)),
        ("turned word", turned_word(root)),
        ("colour spans", colour_spans(&fonts)),
        ("baselines", baselines(&fonts)),
        (
            "presentation order",
            presentation_order(&fonts, &mono, &neue),
        ),
        ("emoji-test.txt", emoji_sequences(root, &mono, &neue)),
        #[cfg(target_os = "linux")]
        ("family styles", family_styles(&fonts)),
        // Discovery is Linux's, so family-list styles are too.
        #[cfg(not(target_os = "linux"))]
        ("family styles", Some(Ok("not run off Linux".into()))),
    ];
    let mut failed = false;
    for (name, result) in suites {
        match result {
            None => println!("layout: not run: {name}: its data is missing (tools/fetch-data.sh)"),
            Some(Ok(summary)) => println!("layout: {name}: {summary}"),
            Some(Err(error)) => {
                println!("layout: {name}: FAILED, {error}");
                failed = true;
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
