//! Paragraph layout against conformance data (`docs/design.md`, Tests):
//! the UCD's `LineBreakTest.txt` and `BidiCharacterTest.txt` through
//! `ParagraphLayout` in the bundled Comic Mono, which draws what it lacks
//! as `.notdef`, one glyph per cluster, each case also keeping the layout
//! invariants (every cluster once, cursors round-trip through carets);
//! and fallback across scripts and ligature carets in HarfBuzz's API
//! test fonts. Each suite whose data `tools/fetch-data.sh` has not fetched
//! prints "not run" and passes.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance};
use faetype::layout::{Affinity, Align, Cursor, ParagraphLayout, Style, StyleSpan};
use faetype::shape::Direction;
use faetype::unicode::props::{self, BidiClass, EastAsianWidth, GeneralCategory, LineBreak};
use faetype::unicode::{bidi, complex, segment};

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
            Err(format!("{} failures, {summary}:{}", self.count, self.shown))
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
    vec![StyleSpan {
        range: 0..text.len(),
        style: Style {
            faces: faces.iter().map(|&face| face.clone()).collect(),
            size,
            features: Vec::new(),
            language: String::new(),
        },
    }]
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

/// Whether `c` hangs at the end of a line, as layout hangs white space.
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
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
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
                return Err(format!("{cursor:?} at {} hits {hit:?} at {again:?}", p.x));
            }
        }
    }
    if at != text.len() {
        return Err(format!("the lines end at {at}"));
    }
    Ok(())
}

/// One `LineBreakTest.txt` case through layout. The breaks the file
/// allows, with the dictionary's, at cluster boundaries are the usable
/// ones. Without a width, lines end exactly at the mandatory breaks and
/// paragraph ends. At 1.5 times the widest stretch between usable breaks
/// plus a pixel, every line ends at a usable break, every mandatory break
/// ends a line, a softly broken line could not have taken the next usable
/// break (the content up to it is wider than the line), and the layout
/// keeps the [`invariants`]. O(n²) for the widths, plus the invariants'.
fn line_break_case(mono: &FaceInstance, input: &str, expected: &[usize]) -> Result<(), String> {
    let spans = spans(input, &[mono], 16.0);
    let len = input.len();
    let forced: BTreeSet<usize> = segment::line_breaks(input, false)
        .filter(|found| found.mandatory)
        .map(|found| found.offset)
        .chain(bidi::paragraphs(input).map(|range| range.end))
        .filter(|&at| at < len)
        .collect();
    let free = ParagraphLayout::new(input, &spans, f32::INFINITY, None, None, Align::Start);
    let ends: BTreeSet<usize> = free
        .lines()
        .iter()
        .map(|line| line.range.end)
        .filter(|&at| at < len)
        .collect();
    if ends != forced {
        return Err(format!("unwrapped lines end at {ends:?}, not {forced:?}"));
    }
    // Each cluster's advance, by its first byte, and the cluster starts.
    let mut advances: BTreeMap<usize, f32> = BTreeMap::new();
    for glyph in free
        .lines()
        .iter()
        .flat_map(|l| &l.runs)
        .flat_map(|r| &r.glyphs)
    {
        *advances.entry(glyph.cluster).or_default() += glyph.advance;
    }
    let mut starts: BTreeSet<usize> = advances.keys().copied().collect();
    starts.extend(
        input
            .char_indices()
            .filter(|&(_, c)| is_break(c))
            .map(|(at, _)| at),
    );
    starts.insert(len);
    let mut allowed: BTreeSet<usize> = expected
        .iter()
        .copied()
        .filter(|&at| at > 0 && !css_affix(input, at))
        .collect();
    complex::breaks(input, |at| {
        allowed.insert(at);
    });
    allowed.append(&mut forced.clone());
    allowed.insert(len);
    let usable: Vec<usize> = allowed.intersection(&starts).copied().collect();
    let content = |start: usize, end: usize| -> f32 {
        let last = input[start..end]
            .char_indices()
            .rev()
            .find(|&(_, c)| !is_space(c) && !is_break(c))
            .map_or(start, |(at, c)| start + at + c.len_utf8());
        advances.range(start..last).map(|(_, a)| a).sum()
    };
    let mut widest = 0.0f32;
    let mut previous = 0;
    for &at in &usable {
        widest = widest.max(content(previous, at));
        previous = at;
    }
    let width = 1.5 * widest + 1.0;
    let wrapped = ParagraphLayout::new(input, &spans, width, None, None, Align::Start);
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
    let ends: BTreeSet<usize> = wrapped.lines().iter().map(|line| line.range.end).collect();
    if let Some(missed) = forced.iter().find(|at| !ends.contains(at)) {
        return Err(format!("no line ends at the mandatory break {missed}"));
    }
    invariants(&wrapped, input)
}

/// `LineBreakTest.txt` through layout. O(file × case²).
fn line_breaks(ucd: &Path, mono: &FaceInstance) -> Option<Result<String, String>> {
    let file = fs::read_to_string(ucd.join("auxiliary/LineBreakTest.txt")).ok()?;
    let mut failures = Failures::default();
    let mut passed = 0;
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
        match line_break_case(mono, &input, &expected) {
            Ok(()) => passed += 1,
            Err(error) => failures.add(line, || format!("{data}: {error}")),
        }
    }
    Some(failures.finish(format!("{passed} cases pass")))
}

/// One `BidiCharacterTest.txt` case through layout, on one line: the
/// paragraph level, and the clusters of its glyphs from left to right,
/// leaving out those of characters X9 removes, against the clusters of
/// the file's visual order, with the [`invariants`]. O(n × levels + the
/// invariants').
fn bidi_case(
    mono: &FaceInstance,
    input: &str,
    direction: Option<Direction>,
    level: &str,
    order: &[usize],
) -> Result<(), String> {
    let layout = ParagraphLayout::new(
        input,
        &spans(input, &[mono], 16.0),
        f32::INFINITY,
        direction,
        None,
        Align::Start,
    );
    let [line] = layout.lines() else {
        return Err(format!("{} lines", layout.lines().len()));
    };
    if line.level.to_string() != level {
        return Err(format!("paragraph level {}", line.level));
    }
    let mut glyphs: Vec<usize> = line
        .runs
        .iter()
        .flat_map(|run| &run.glyphs)
        .map(|glyph| glyph.cluster)
        .collect();
    glyphs.dedup();
    let starts: BTreeSet<usize> = glyphs.iter().copied().collect();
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
    expected.dedup();
    if found != expected {
        return Err(format!("clusters {found:?}, not {expected:?}"));
    }
    invariants(&layout, input)
}

/// `BidiCharacterTest.txt` through layout. O(file × levels).
fn bidi_characters(ucd: &Path, mono: &FaceInstance) -> Option<Result<String, String>> {
    let file = fs::read_to_string(ucd.join("BidiCharacterTest.txt")).ok()?;
    let mut failures = Failures::default();
    let mut passed = 0;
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
        match bidi_case(mono, &input, direction, level.trim(), &order) {
            Ok(()) => passed += 1,
            Err(error) => failures.add(line, || format!("{data}: {error}")),
        }
    }
    Some(failures.finish(format!("{passed} cases pass")))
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
        text,
        &spans(text, &chain, 20.0),
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let [line] = layout.lines() else {
        return Some(Err("more than one line".into()));
    };
    let mut failures = Vec::new();
    let mut order = Vec::new();
    let mut last_cluster = None;
    for run in &line.runs {
        for glyph in &run.glyphs {
            let c = text[glyph.cluster..].chars().next().expect("a cluster");
            let face = if run.face == latin {
                "latin"
            } else if run.face == arabic {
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
        Ok(format!("{count} clusters in their faces and order"))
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
        // 1000 px per em: a pixel per unit for Noto's 1000 units.
        let size = 1000.0;
        let scale = size / f32::from(face.face().units_per_em());
        let layout = ParagraphLayout::new(
            text,
            &spans(text, &[face], size),
            f32::INFINITY,
            None,
            None,
            Align::Start,
        );
        let line = &layout.lines()[0];
        let Some(glyph) = line.runs[0].glyphs.iter().find(|g| g.cluster == start) else {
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
                    "{text:?}: caret {offset} at {}, not {want}",
                    found.x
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
        "fi",
        &spans("fi", &[&roboto], 1000.0),
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let glyphs = &fi.lines()[0].runs[0].glyphs;
    if glyphs.len() != 1 {
        failures.push(format!("Roboto's fi is {} glyphs", glyphs.len()));
    }
    let units = glyphs[0].advance * f32::from(roboto.face().units_per_em()) / 1000.0;
    failures.extend(check(&roboto, "fi", 0, &[(1, units / 2.0)]));
    Some(if failures.is_empty() {
        Ok("3 carets placed and hit".into())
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
    let suites: [(&str, Option<Result<String, String>>); 4] = [
        ("LineBreakTest.txt", line_breaks(&ucd, &mono)),
        ("BidiCharacterTest.txt", bidi_characters(&ucd, &mono)),
        ("fallback", fallback(&fonts)),
        ("ligature carets", ligature_carets(&fonts)),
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
