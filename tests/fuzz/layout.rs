//! Random layouts, which must keep the invariants of every layout and be the
//! one that their text has when new, however they came about.

use std::num::NonZeroUsize;
use std::ops::Range;

use faetype::face::FaceInstance;
use faetype::layout::{
    Affinity, Align, Cursor, Glyph, Line, ParagraphLayout, ParagraphStyle, Style, StyleSpan,
    WritingMode,
};
use faetype::shape::{Direction, ShapeCache, is_default_ignorable};
use faetype::unicode::props::{self, EastAsianWidth, Script};
use faetype::unicode::segment;

use crate::fonts::{Font, Fonts};
use crate::invariants::invariants;
use crate::random::Random;
use crate::text::{self, one};

/// How a text flows into lines.
fn any_flow(random: &mut Random) -> ParagraphStyle {
    let some = random.below(3000) as f32 / 4.0;
    let widths = [f32::INFINITY, some, some, some, 0.0, -1.0];
    let (ltr, rtl) = (Direction::LeftToRight, Direction::RightToLeft);
    #[rustfmt::skip]
    let aligns = [
        Align::Start, Align::End, Align::Left, Align::Right, Align::Center, Align::Justify,
    ];
    let heights = [None, None, None, Some(30.0), Some(4.0), Some(-1.0)];
    let (level, rl, lr) = (
        WritingMode::Horizontal,
        WritingMode::VerticalRl,
        WritingMode::VerticalLr,
    );
    ParagraphStyle {
        writing_mode: one(random, &[level, level, rl, lr]),
        direction: one(random, &[None, None, Some(ltr), Some(rtl)]),
        max_width: one(random, &widths),
        max_lines: NonZeroUsize::new(one(random, &[0, 0, 0, 1, 2, 5])),
        align: one(random, &aligns),
        indent: one(random, &[0.0, 0.0, 0.0, 20.0, -20.0, 500.0, f32::INFINITY]),
        line_height: one(random, &heights),
    }
}

/// A new layout, through a cache of its own.
fn lay_out(flow: &ParagraphStyle, text: &str, spans: &[StyleSpan]) -> ParagraphLayout {
    ParagraphLayout::new(&mut ShapeCache::new(), text, spans, flow)
}

/// A text by its characters, each with the number of its style, and the style of
/// the empty line after it.
#[derive(Clone)]
struct Styled {
    characters: Vec<(char, usize)>,
    after: usize,
}

impl Styled {
    /// A text of up to `pieces` pieces, whose style changes at some of its
    /// characters. O(pieces).
    fn any(random: &mut Random, all: &Fonts, fonts: &[&Font], pieces: usize) -> Styled {
        let text = text::text(random, all, fonts, pieces);
        let mut style = random.below(STYLES);
        let characters = text.chars().map(|c| {
            if random.below(12) == 0 {
                style = random.below(STYLES);
            }
            (c, style)
        });
        Styled {
            characters: characters.collect(),
            after: style,
        }
    }

    fn text(&self) -> String {
        self.characters.iter().map(|&(c, _)| c).collect()
    }

    /// The byte offset of character `at`. O(at).
    fn offset(&self, at: usize) -> usize {
        self.characters[..at]
            .iter()
            .map(|(c, _)| c.len_utf8())
            .sum()
    }

    /// A span for each stretch of one style, and an empty one for the line after
    /// the text. O(characters + spans × what cloning a style costs).
    fn spans(&self, styles: &[Style]) -> Vec<StyleSpan> {
        let mut at = 0;
        let mut spans = Vec::new();
        let stretches = self.characters.chunk_by(|one, next| one.1 == next.1);
        let after = [('\0', self.after)];
        for stretch in stretches.map(Some).chain([None]) {
            let start = at;
            let bytes = |(c, _): &(char, usize)| c.len_utf8();
            at += stretch.unwrap_or_default().iter().map(bytes).sum::<usize>();
            spans.push(StyleSpan {
                range: start..at,
                style: styles[stretch.unwrap_or(&after)[0].1].clone(),
            });
        }
        spans
    }
}

/// The styles of a layout. One of an odd number paints the one before it in
/// another colour.
const STYLES: usize = 6;

/// The fonts in which to find where lines end can take more work than there is,
/// as it can where state machines keep long ranges uncut: one whose 18 letters
/// are each two thirds as wide as the ligature of all, one that draws 60 letters
/// as one, and one whose letters advance nothing where they join.
const SPENT: [&str; 3] = [
    "ligature-many.ttf",
    "input-long.ttf",
    "cursive-anchor-rounding.ttf",
];

/// Lays out a text, breaks it again, edits it, and breaks it again, each time
/// comparing it with a new layout and checking [`invariants`]. O(steps × what a
/// layout costs).
pub fn check(fonts: &Fonts, random: &mut Random) {
    let chain: Vec<&Font> = (0..1 + random.below(3))
        .map(|_| fonts.one(random))
        .collect();
    let spent = chain
        .iter()
        .any(|font| font.machines || SPENT.iter().any(|name| font.path.ends_with(name)));
    let faces: Vec<FaceInstance> = chain.iter().map(|font| font.instance(random).0).collect();
    let mut styles: Vec<Style> = Vec::new();
    for _ in 0..STYLES / 2 {
        let font = one(random, &chain);
        let style = text::style(random, &faces, font);
        let mut painted = style.clone();
        painted.color[2] = 1.0;
        painted.decoration.underline = true;
        styles.extend([style, painted]);
    }
    // Under negative letter spacing a line can go on and get no wider.
    let spacings = styles.iter().map(|style| style.letter_spacing);
    let measured = !spent && spacings.clone().all(|spacing| spacing >= 0.0);
    let spacings = spacings.filter(|spacing| spacing.is_finite());
    let spacing = spacings.fold(0.0, |most: f32, spacing| most.max(spacing.abs()));
    let slack = measured.then_some(spacing);
    let mut flow = any_flow(random);
    let mut styled = Styled::any(random, fonts, &chain, 16);
    let mut cache = ShapeCache::new();
    let mut layout = lay_out(&flow, &styled.text(), &styled.spans(&styles));
    for step in 0..6 {
        if step % 2 == 1 {
            let new = any_flow(random);
            flow = ParagraphStyle {
                max_width: new.max_width,
                max_lines: new.max_lines,
                align: new.align,
                ..flow
            };
            // Now and then exactly as wide as one of its lines needs.
            let line = random.below(layout.line_count());
            if random.below(4) == 0 {
                flow.max_width = layout.lines().nth(line).expect("a line").content_width();
            }
            layout.rebreak(&mut cache, flow.max_width, flow.max_lines, flow.align);
        } else if step > 0 {
            let new = Styled::any(random, fonts, &chain, 3);
            edit(random, &mut layout, &mut cache, &mut styled, new, &styles);
        }
        let (text, spans) = (styled.text(), styled.spans(&styles));
        let paths: Vec<_> = chain.iter().map(|font| &font.path).collect();
        let what = || format!("step {step}, {flow:?}, {text:?}, {spans:?} in {paths:?}");
        let fresh = lay_out(&flow, &text, &spans);
        assert!(layout == fresh, "not as when new: {}", what());
        invariants(&layout, &text, &flow, spacing)
            .and_then(|()| in_its_flow(&layout, &text, &flow, slack))
            .and_then(|()| boxes(&layout, &text, &spans))
            .unwrap_or_else(|why| panic!("{why}: {}", what()));
        points(random, &layout, &fresh, &text).unwrap_or_else(|why| panic!("{why}: {}", what()));
        if flow.align == Align::Justify {
            let align = Align::Left;
            let plain = lay_out(&ParagraphStyle { align, ..flow }, &text, &spans);
            shares(&layout, &plain, &text).unwrap_or_else(|why| panic!("{why}: {}", what()));
        }
        // Every style by the one that it repaints.
        let mut plain = styled.clone();
        plain
            .characters
            .iter_mut()
            .for_each(|(_, style)| *style &= !1);
        let plain = lay_out(&flow, &text, &plain.spans(&styles));
        let still = alike(&plain, &layout, &text);
        assert!(still, "moved by its paint: {}", what());
    }
}

/// Replaces a random part of the text by `new`. O(characters), beside the edit.
fn edit(
    random: &mut Random,
    layout: &mut ParagraphLayout,
    cache: &mut ShapeCache,
    styled: &mut Styled,
    new: Styled,
    styles: &[Style],
) {
    let count = styled.characters.len();
    let start = random.below(count + 1);
    let end = count.min(start + one(random, &[0, 0, 1, 3, count]));
    let range = styled.offset(start)..styled.offset(end);
    let height = layout.height();
    let Range {
        start: top,
        end: bottom,
    } = layout.edit(cache, range, &new.text(), &new.spans(styles));
    let now = layout.height();
    assert!(
        0.0 <= top && top <= bottom && bottom <= now,
        "{top} to {bottom} of {height}, now {now}"
    );
    if end == count {
        styled.after = new.after;
    }
    styled.characters.splice(start..end, new.characters);
}

/// Whether the lines keep to `flow`: no more of them than its limit, and none
/// wider than its width and `slack`, if there is one, but where a single cluster
/// is. A line of as many glyphs as any run may have can be: pieces cut from a run
/// that met that limit are wider than it, and to measure them takes all the work
/// there is. O(n).
fn in_its_flow(
    layout: &ParagraphLayout,
    text: &str,
    flow: &ParagraphStyle,
    slack: Option<f32>,
) -> Result<(), String> {
    if flow
        .max_lines
        .is_some_and(|most| layout.line_count() > most.get())
    {
        return Err(format!("{} lines", layout.line_count()));
    }
    for line in layout.lines() {
        let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
        let clusters = glyphs.chunk_by(|one, next| one.cluster == next.cluster);
        // One that goes back makes room for more.
        let back = glyphs.iter().any(|glyph| glyph.advance < 0.0);
        // White space can hang past the width, and what shaping hides goes with
        // the cluster before it, even where a font draws it.
        let passes = |c: char| c.is_whitespace() && c != '\u{a0}' || is_default_ignorable(c.into());
        let wide = |its: &&[Glyph]| {
            let at = its[0].cluster;
            !text[at..segment::next_grapheme_boundary(text, at)]
                .chars()
                .all(passes)
                && its.iter().any(|glyph| glyph.advance > 0.0)
        };
        let over = slack.is_some_and(|slack| {
            line.content_width() > flow.max_width.max(0.0) + slack + 1e-3 && glyphs.len() < 10_000
        });
        let boxes = line.boxes().filter(|its| its.size.width > 0.0);
        let count = clusters.filter(wide).count() + boxes.count();
        if over && !back && count > 1 && !layout.truncated() {
            return Err(format!("line {:?} of {}", line.range, line.content_width()));
        }
    }
    Ok(())
}

/// Whether a box stands at each U+FFFC whose style has one, and nowhere else,
/// unless an ellipsis hides some. O(n log spans).
fn boxes(layout: &ParagraphLayout, text: &str, spans: &[StyleSpan]) -> Result<(), String> {
    let boxed = |at: usize| {
        let span = spans.partition_point(|span| span.range.end <= at);
        spans[span].style.inline_box.is_some()
    };
    let places = text.match_indices('\u{fffc}').map(|(at, _)| at);
    let places: Vec<usize> = places.filter(|&at| boxed(at)).collect();
    let boxes = layout.lines().flat_map(|line| line.boxes());
    let mut drawn: Vec<usize> = boxes.map(|its| its.cluster).collect();
    drawn.sort();
    if drawn != places && !(layout.truncated() && places.starts_with(&drawn)) {
        return Err(format!("boxes at {drawn:?}, not {places:?}"));
    }
    Ok(())
}

/// Checks that `layout` answers for random points and cursors as `fresh`, one
/// equal to it, does, and that a cursor inside a grapheme, of which a box is one
/// even behind a mark that joins it, is the one before it. O(n).
fn points(
    random: &mut Random,
    layout: &ParagraphLayout,
    fresh: &ParagraphLayout,
    text: &str,
) -> Result<(), String> {
    for _ in 0..4 {
        let x = random.below(1000) as f32 - 100.0;
        let y = layout.height() * (random.below(120) as f32 / 100.0 - 0.1);
        let hit = layout.hit_test(x, y);
        if hit != fresh.hit_test(x, y) || !layout.lines_from(y).eq(fresh.lines_from(y)) {
            return Err(format!("another hit at {x}, {y}"));
        }
        let offset = random.below(text.len() + 1);
        let affinity = one(random, &[Affinity::Downstream, Affinity::Upstream]);
        let boxes = text.match_indices('\u{fffc}').map(|(at, _)| at);
        let starts = segment::graphemes(text).chain(boxes);
        let before = Cursor {
            offset: starts.filter(|&at| at <= offset).max().unwrap_or(0),
            affinity: Affinity::Downstream,
        };
        let inside = Cursor { offset, affinity };
        if offset > before.offset && layout.caret(inside) != layout.caret(before) {
            return Err(format!("{inside:?} has another caret than {before:?}"));
        }
    }
    Ok(())
}

/// A cluster on its line: where its glyphs start, whether it holds a character
/// of a block script, whether it is another that separates words, which
/// justification widens after, so on its left or on its right, whether it is of
/// a clustered script, whether it goes on there with a syllable, and whether it
/// runs from right to left.
struct Neighbour {
    x: f32,
    block: bool,
    separates: [bool; 2],
    clustered: bool,
    goes_on: bool,
    rtl: bool,
}

/// What `line` of `text` draws from left to right, without what shaping hides
/// and the white space at its end. None where something else shows that has no
/// place of its own there: a tab, a box, the part of a ligature, what a font
/// draws nothing for, or a U+202F at the end, which hangs at some levels alone.
/// O(n).
fn neighbours(line: &Line, text: &str) -> Option<Vec<Neighbour>> {
    let hidden = |c: char| is_default_ignorable(c.into());
    let hangs = |c: char| c.is_whitespace() && c != '\u{a0}' || hidden(c);
    let content = text[line.range.clone()].trim_end_matches(hangs);
    let end = line.range.start + content.len();
    let tab = content.contains('\t');
    if tab || line.boxes().next().is_some() || text[end..line.range.end].contains('\u{202f}') {
        return None;
    }
    let mut drawn = Vec::new();
    for run in line.runs() {
        let glyphs: Vec<Glyph> = run.glyphs().collect();
        for its in glyphs.chunk_by(|one, next| one.cluster == next.cluster) {
            let at = its[0].cluster;
            let cluster = &text[at..segment::next_grapheme_boundary(text, at)];
            if at >= end || cluster.chars().all(hidden) {
                continue;
            }
            let block = cluster.chars().any(is_block);
            // CSS Text 3's word separators.
            let separators = " \u{a0}\u{1361}\u{10100}\u{10101}\u{1039f}\u{1091f}";
            let first = cluster.chars().find(|&c| !hidden(c));
            let separates = !block && first.is_some_and(|c| separators.contains(c));
            let rtl = run.level % 2 == 1;
            let clustered = !block && cluster.starts_with(is_clustered);
            // A mark, or a Myanmar consonant that an asat closes or that stands
            // on another.
            let goes_on = cluster.starts_with(|c| props::get(c).general_category.is_mark())
                || cluster.contains(['\u{1039}', '\u{103a}']);
            drawn.push(Neighbour {
                x: its[0].x,
                block,
                separates: [separates && rtl, separates && !rtl],
                clustered,
                goes_on: clustered && goes_on,
                rtl,
            });
        }
    }
    let graphemes = segment::graphemes(content).map(|at| &content[at..]);
    let shown = graphemes.filter(|rest| {
        let end = segment::next_grapheme_boundary(rest, 0);
        !rest[..end].chars().all(hidden)
    });
    (shown.count() == drawn.len()).then_some(drawn)
}

/// Whether `c` is of CSS Text 3's block scripts, or wide. O(1).
fn is_block(c: char) -> bool {
    let its = props::get(c);
    #[rustfmt::skip]
    let scripts = [
        Script::Bopomofo, Script::Han, Script::Hangul, Script::Hiragana, Script::Katakana,
        Script::Yi,
    ];
    let widths = [EastAsianWidth::W, EastAsianWidth::F];
    scripts.contains(&its.script) || widths.contains(&its.east_asian_width)
}

/// Whether `c` is of CSS Text 3's clustered scripts. O(1).
fn is_clustered(c: char) -> bool {
    #[rustfmt::skip]
    let scripts = [
        Script::Khmer, Script::Lao, Script::Myanmar, Script::NewTaiLue, Script::TaiLe,
        Script::TaiTham, Script::TaiViet, Script::Thai,
    ];
    scripts.contains(&props::get(c).script)
}

/// Checks that justification puts equal shares between neighbours on the page:
/// that each two in a line of `layout`, justified, stand further apart than in
/// `plain`, the same lines aligned left, by one share for each word separator
/// with its end between them, or else by one if either is of a block script; or in
/// a line with none of these, by one if either is of a clustered script and
/// neither starts there with what goes on with a syllable. A line with any of them
/// is as wide as the layout. Only in the lines that a soft break ends, of what
/// [`neighbours`] finds. O(n).
fn shares(layout: &ParagraphLayout, plain: &ParagraphLayout, text: &str) -> Result<(), String> {
    for (line, plain) in layout.lines().zip(plain.lines()) {
        if line.hard_break || layout.truncated() {
            continue;
        }
        let (Some(ours), Some(theirs)) = (neighbours(&line, text), neighbours(&plain, text)) else {
            continue;
        };
        let moved: Vec<f32> = ours.iter().zip(&theirs).map(|(a, b)| a.x - b.x).collect();
        let gaps = moved.windows(2).map(|pair| pair[1] - pair[0]);
        let opportunities = ours.windows(2).map(|pair| {
            let ends = u8::from(pair[0].separates[1]) + u8::from(pair[1].separates[0]);
            f32::from(ends.max(u8::from(pair[0].block || pair[1].block)))
        });
        let mut opportunities: Vec<f32> = opportunities.collect();
        if opportunities.iter().all(|&count| count == 0.0) {
            let loose = ours.windows(2).map(|pair| {
                let clustered = pair[0].clustered || pair[1].clustered;
                let continues =
                    (pair[0].rtl && pair[0].goes_on) || (!pair[1].rtl && pair[1].goes_on);
                f32::from(u8::from(clustered && !continues))
            });
            opportunities = loose.collect();
        }
        let opens = opportunities.iter().any(|&count| count > 0.0);
        if opens && line.content_width() < layout.width() - 1e-3 {
            let (range, width) = (&line.range, line.content_width());
            return Err(format!("{range:?} is {width} wide"));
        }
        let gaps: Vec<(f32, f32)> = gaps.zip(opportunities).collect();
        let share = gaps.iter().find(|(_, count)| *count > 0.0);
        let share = share.map_or(0.0, |(gap, count)| gap / count);
        let slack = 4e-3 + 4e-6 * (line.x.abs() + line.width.abs());
        for (at, (gap, count)) in gaps.iter().enumerate() {
            if (gap - share * count).abs() > slack {
                let range = &line.range;
                return Err(format!(
                    "{gap}, not {count} × {share}, after {at} of {range:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Whether two layouts have their lines and glyphs in the same places, whatever
/// paints them. Justification adds up fractions, whose sums round otherwise from
/// where another run begins, and what shaping hides draws nothing wherever it
/// stands in letter spacing. O(glyphs).
fn alike(one: &ParagraphLayout, other: &ParagraphLayout, text: &str) -> bool {
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3 + 1e-6 * a.abs();
    let glyphs = |layout: &ParagraphLayout| -> Vec<Glyph> {
        let runs = layout.lines().flat_map(|line| line.runs());
        runs.flat_map(|run| run.glyphs()).collect()
    };
    let (ours, theirs) = (glyphs(one), glyphs(other));
    let mut pairs = ours.iter().zip(&theirs);
    let mut lines = one.lines().zip(other.lines());
    (one.line_count(), ours.len()) == (other.line_count(), theirs.len())
        && lines.all(|(a, b)| {
            (&a.range, a.top) == (&b.range, b.top) && near(a.x, b.x) && near(a.width, b.width)
        })
        && pairs.all(|(a, b)| {
            let first = text[a.cluster..].chars().next();
            let hidden = first.is_some_and(|c| is_default_ignorable(c.into()));
            (hidden || near(a.x, b.x)) && Glyph { x: b.x, ..*a } == *b
        })
}
