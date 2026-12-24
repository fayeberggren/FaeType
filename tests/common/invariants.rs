//! What holds for every layout of any text, for the suites that make many of
//! them.

use std::iter::once;

use faetype::layout::{
    Affinity, Align, Cursor, InlineBox, Line, ParagraphLayout, ParagraphStyle, WritingMode,
};
use faetype::unicode::props::{BidiClass, LineBreak, Place};
use faetype::unicode::segment;

/// Whether `c` ends a line: a mandatory break or a paragraph separator.
pub fn is_break(c: char) -> bool {
    let place = Place::of(c);
    matches!(
        place.properties().line_break,
        LineBreak::BK | LineBreak::CR | LineBreak::LF | LineBreak::NL
    ) || place.class().bidi() == BidiClass::B
}

/// Checks `layout`, of `text` in lines as `flow` has them, with letter spacing of
/// up to `spacing` either way (`docs/design.md`, Tests): its lines partition the
/// text and its height, and each keeps [`line_holds`]. O(n + lines × what that
/// costs).
pub fn invariants(
    layout: &ParagraphLayout,
    text: &str,
    flow: &ParagraphStyle,
    spacing: f32,
) -> Result<(), String> {
    let stops: Vec<usize> = once(0).chain(segment::graphemes(text).skip(1)).collect();
    // Lines go down from the top, or up from the bottom.
    let ends = |from, to| match flow.writing_mode {
        WritingMode::VerticalLr => [to, from],
        _ => [from, to],
    };
    let [mut edge, last] = ends(0.0, layout.height());
    let (mut at, mut count) = (0, 0);
    for line in layout.lines() {
        let [near, far] = ends(line.top, line.bottom());
        if (line.range.start, near) != (at, edge) {
            return Err(format!(
                "line {:?} at {near}, not {at} at {edge}",
                line.range
            ));
        }
        (at, edge, count) = (line.range.end, far, count + 1);
        let justified = flow.align == Align::Justify && !line.hard_break;
        line_holds(layout, text, &line, &stops, justified, spacing)
            .map_err(|why| format!("line {:?}: {why}", line.range))?;
    }
    if (at, edge, count) != (text.len(), last, layout.line_count()) {
        return Err(format!("{count} lines end at {at} and {edge}"));
    }
    Ok(())
}

/// The glyphs of one cluster in a line: where it starts in the text, its edges,
/// and whether it runs right to left.
struct Drawn {
    cluster: usize,
    left: f64,
    right: f64,
    rtl: bool,
    /// Whether justification or letter spacing move it from there.
    loose: bool,
}

/// Checks a line of `layout`, `stops` being the grapheme boundaries of `text`:
///
/// - its glyphs draw its own graphemes, each cluster in one place;
/// - its glyph runs and boxes lie side by side over its width, its boxes within
///   its height, and the glyphs of each run over the run's width, unless
///   justification or letter spacing holds them apart. What has no glyph makes
///   no run, but can have letter spacing;
/// - a point just inside the leading edge of a cluster hits its start, or a
///   part of it if it is a ligature, and one in a box a side of it;
/// - every cursor, a grapheme boundary up to the separators that end the line,
///   round-trips: hitting its primary caret gives a cursor with a caret at the
///   same place.
///
/// Points say nothing where a cluster advances less than nothing, over others, or
/// letter spacing can draw it back so far, that of what makes no run too.
/// O(glyphs × log stops + stops of the line × what a hit costs).
fn line_holds(
    layout: &ParagraphLayout,
    text: &str,
    line: &Line,
    stops: &[usize],
    justified: bool,
    spacing: f32,
) -> Result<(), String> {
    let near = |a: f32, b: f32, glyphs: usize| {
        (a - b).abs() <= 1e-3 + 2e-5 * glyphs as f32 + 1e-6 * (a.abs() + line.width.abs())
    };
    // The edges of its runs and boxes.
    let mut parts: Vec<[f32; 2]> = Vec::new();
    let mut clusters: Vec<Drawn> = Vec::new();
    for run in line.runs() {
        let right = run.x() + run.width();
        parts.push([run.x(), right]);
        // Letter spacing holds glyphs apart, and a tab has a width without any.
        let glyphs: Vec<_> = run.glyphs().collect();
        let loose = justified || run.style.letter_spacing != 0.0;
        let mut pen = f64::from(run.x());
        for its in glyphs.chunk_by(|one, next| one.cluster == next.cluster) {
            let left = pen;
            pen += its
                .iter()
                .map(|glyph| f64::from(glyph.advance))
                .sum::<f64>();
            clusters.push(Drawn {
                cluster: its[0].cluster,
                left,
                right: pen,
                rtl: run.level % 2 == 1,
                loose,
            });
        }
        if !loose && !glyphs.is_empty() && !near(pen as f32, right, glyphs.len()) {
            return Err(format!("glyphs up to {pen} in a run up to {right}"));
        }
    }
    for its in line.boxes() {
        let InlineBox {
            width,
            ascent,
            descent,
        } = its.size;
        parts.push([its.x, its.x + width]);
        let (above, below) = (its.y - ascent, its.y + descent);
        let fits = |a: f32, b: f32| a <= b || (a - b).abs() <= 1e-3 + 1e-6 * b.abs();
        if !fits(line.top, above) || !fits(below, line.bottom()) {
            return Err(format!("a box from {above} to {below}"));
        }
    }
    let mut starts: Vec<usize> = clusters.iter().map(|its| its.cluster).collect();
    starts.extend(line.boxes().map(|its| its.cluster));
    starts.sort();
    // A box is no part of the grapheme of a mark before it.
    let is_box = |at: usize| text[at..].starts_with('\u{fffc}');
    let own =
        |at: usize| line.range.contains(&at) && (stops.binary_search(&at).is_ok() || is_box(at));
    if let Some(other) = starts.iter().find(|&&at| !own(at)) {
        return Err(format!("a cluster at {other}"));
    }
    if starts.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("a cluster in two places".into());
    }
    // Where something runs back over what stands before it, no order shows.
    let back = parts.iter().any(|[left, right]| right < left)
        || line.boxes().any(|its| its.style.letter_spacing < 0.0);
    if line.boxes().next().is_some() {
        parts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    }
    // The letter spacing that no run has in its width: of the boxes, and of what
    // makes no run. Justification puts space beside that too.
    let within = stops.iter().filter(|&at| line.range.contains(at));
    let bare = within.filter(|at| starts.binary_search(at).is_err());
    let slack = spacing * (bare.count() + line.boxes().count()) as f32;
    let follows =
        |x: f32, at: f32| near(x, at, 0) || (x - at).abs() <= slack + 1e-3 || justified && x < at;
    let mut x = line.x;
    for &[left, right] in &parts {
        if !back && !follows(x, left) {
            return Err(format!("something at {left}, not {x}"));
        }
        x = right;
    }
    if !back && !follows(x, line.x + line.width) {
        return Err(format!("runs up to {x}, not {}", line.x + line.width));
    }
    let back = back
        || slack > 0.0
        || clusters.iter().any(|its| its.right < its.left)
        || line.runs().any(|run| run.style.letter_spacing < 0.0);
    if back || line.height() <= 0.0 {
        return Ok(());
    }
    let y = line.top + line.height() / 2.0;
    for its in line.boxes().filter(|its| its.size.width > 1.0) {
        let hit = layout.hit_test(its.x + its.size.width / 4.0, y);
        let next = stops.partition_point(|&at| at <= its.cluster);
        let end = *stops.get(next).unwrap_or(&text.len());
        if !(stops[next - 1]..=end).contains(&hit.offset) {
            return Err(format!("the box at {} hits {hit:?}", its.cluster));
        }
    }
    for its in clusters.iter().filter(|its| !its.loose) {
        let inside = (its.right - its.left) / 64.0;
        // Of coordinates in the millions an `f32` tells no pixels apart.
        let least = 0.02 + 1e-6 * f64::from(line.x.abs() + line.width.abs());
        let x = if its.rtl {
            its.right - inside
        } else {
            its.left + inside
        };
        let hit = layout.hit_test(x as f32, y);
        // The first parts of a ligature can be as narrow as they like.
        let next = starts.get(starts.partition_point(|&at| at <= its.cluster));
        let end = *next.unwrap_or(&line.range.end);
        if inside > least && !(its.cluster..end).contains(&hit.offset) {
            return Err(format!("{x} in cluster {} hits {hit:?}", its.cluster));
        }
    }
    let separators = text[line.range.clone()]
        .chars()
        .rev()
        .take_while(|&c| is_break(c));
    let end = line.range.end - separators.map(char::len_utf8).sum::<usize>();
    let first = stops.partition_point(|&at| at < line.range.start);
    for &offset in stops[first..].iter().take_while(|&&at| at <= end) {
        let soft_end = !line.hard_break && offset == line.range.end;
        let affinity = if soft_end {
            Affinity::Upstream
        } else {
            Affinity::Downstream
        };
        let cursor = Cursor { offset, affinity };
        let p = layout.caret(cursor).primary;
        let hit = layout.hit_test(p.x, y);
        // Where shaping joined the separators to what stands before them, the
        // cursor there is the one behind both.
        if line.hard_break && hit.offset == line.range.end && end < hit.offset {
            continue;
        }
        let again = layout.caret(hit);
        let carets = [Some(again.primary), again.secondary];
        if !carets
            .iter()
            .flatten()
            .any(|c| near(c.x, p.x, 0) && c.top == p.top)
        {
            return Err(format!("{cursor:?} at {} hits {hit:?} at {again:?}", p.x));
        }
    }
    Ok(())
}
