//! Layout metrics, baselines, cluster classification, and ligature caret
//! division helpers shared across paragraph marking and line placement.

use std::ops::Range;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::shape::{Direction, Run, ShapeCache, ShapedRun, is_default_ignorable};
use crate::tables::base::{Baseline, Baselines};
use crate::unicode::bidi;
use crate::unicode::props::{
    self, BidiClass, EastAsianWidth, GeneralCategory, LineBreak, Place, Properties, Script,
};

use super::Style;
use super::faces::{Span, Styled};
use super::itemize::{Presentation, is_own};
use super::spacing;

/// U+FFFC OBJECT REPLACEMENT CHARACTER, which stands for a box.
pub(super) const BOX: char = '\u{fffc}';

/// How an item's glyphs stand on their line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Orientation {
    /// Upright on a horizontal line.
    #[default]
    Level,
    /// On a vertical line, turned with it.
    Turned,
    /// On a vertical line, upright, one below the other.
    Upright,
}

/// An item: a range of one face, script, presentation, orientation, style
/// span, and bidi level; of no face when its span's style resolves to none,
/// so it draws nothing.
#[derive(Clone, Debug)]
pub(super) struct Item {
    pub range: Range<usize>,
    pub face: Option<FaceInstance>,
    pub script: Script,
    pub presentation: Presentation,
    /// The index of its style span.
    pub span: usize,
    pub level: u8,
    pub orientation: Orientation,
}

/// How an item stands on its lines.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Setting {
    /// How far in pixels its glyphs' pen moves above its line's baseline.
    pub shift: f32,
    /// The ascent, descent, and line gap of its face in pixels.
    pub metrics: [f32; 3],
    /// Half its style's letter spacing in pixels ([`spacing::half`]).
    pub spacing: f32,
}

/// What a face gives text of one script at one size: zeros and the default
/// baselines without a face.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ScriptMetrics {
    /// Pixels per em.
    size: f32,
    /// Its ascent, descent, and line gap in pixels, the gap not negative.
    pub metrics: [f32; 3],
    pub baselines: Baselines,
    /// Half its style's letter spacing in pixels ([`spacing::half`]).
    pub spacing: f32,
    /// Whether the face is another than its style's first.
    pub fallback: bool,
}

/// What the dominant run of a paragraph ([`dominant`]) gives its lines.
#[derive(Clone, Debug, Default)]
pub(super) struct Frame {
    /// The paragraph's baseline table.
    pub baselines: Baselines,
    /// The height of the central baseline of a vertical line in it.
    central: f32,
    /// How far above its alphabetic baseline text turned on that line has the
    /// central one, per em.
    turned: Option<f64>,
    /// The ascent, descent, and line gap that text in the first faces of its
    /// styles has where the height of its lines is set.
    pub strut: Option<[f32; 3]>,
}

impl Frame {
    /// The frame of a paragraph whose dominant run has `metrics`, and the
    /// [`turned`] item of its vertical lines, if any, those of `word`. O(1).
    pub fn new(metrics: &ScriptMetrics, word: Option<&ScriptMetrics>) -> Frame {
        Frame {
            baselines: metrics.baselines,
            central: metrics.central(),
            turned: word.map(|word| f64::from(word.central()) / f64::from(word.size)),
            strut: None,
        }
    }

    /// The height above the line's baseline of the one that a box in
    /// `orientation` stands on: the alphabetic one, or on a vertical line the
    /// central one. O(1).
    pub fn under_box(&self, orientation: Orientation) -> f32 {
        match orientation {
            Orientation::Level => self.baselines.alphabetic(),
            Orientation::Turned | Orientation::Upright => self.central,
        }
    }
}

/// The ascent, descent, and line gap `strut` with room for a face of the ascent
/// and descent `own`, so that lines of that face alone do not overlap. O(1).
fn raised(strut: [f32; 3], own: [f32; 2]) -> [f32; 3] {
    let [above, below, line_gap] = strut;
    let (up, down) = (own[0] - above, own[1] - below);
    let excess = (up + down).max(0.0);
    let (up, down) = (up.clamp(0.0, excess), down.clamp(0.0, excess));
    [above + up, below + down, line_gap]
}

/// Centres `ascent` and `descent` inside a set line `height`. O(1).
pub(super) fn about([ascent, descent, _]: [f32; 3], height: f32) -> [f32; 3] {
    let above = on_grid(ascent + (height - ascent - descent) / 2.0);
    [above, height - above, 0.0]
}

impl ScriptMetrics {
    /// What the first face of `styled` gives text of it in Common script.
    /// O(as for [`ScriptMetrics::new`]).
    pub fn first(styled: &Styled) -> ScriptMetrics {
        ScriptMetrics::new(styled.faces.first.as_ref(), Script::Common, styled)
    }

    /// What `face` gives text of `script` in the style `styled`. O(as for
    /// [`FaceInstance::baselines`]).
    pub fn new(face: Option<&FaceInstance>, script: Script, styled: &Styled) -> ScriptMetrics {
        face.map_or_else(ScriptMetrics::default, |face| {
            let size = pixels(&styled.style);
            let scale = size / f32::from(face.face().units_per_em().max(1));
            let m = face.metrics();
            let line_gap = m.line_gap.max(0.0);
            ScriptMetrics {
                size,
                metrics: [m.ascender * scale, -m.descender * scale, line_gap * scale],
                baselines: face.baselines(script, size),
                spacing: spacing::half(&styled.style),
                fallback: styled.faces.first.as_ref() != Some(face),
            }
        })
    }

    /// The height above its glyphs' origin that lies halfway between its
    /// ascender and descender.
    fn middle(&self) -> f32 {
        (self.metrics[0] - self.metrics[1]) / 2.0
    }

    /// The height of its central baseline above its glyphs' origin (CSS Writing Modes 4, 4.2). O(1).
    fn central(&self) -> f32 {
        let edges = [Baseline::IdeographicUnder, Baseline::IdeographicOver];
        match edges.map(|edge| self.baselines.get(edge)) {
            [Some(under), Some(over)] => (under + over) / 2.0,
            _ => self.middle(),
        }
    }

    /// Text of it in `orientation` on a line where `frame`, its paragraph's,
    /// puts its baselines. O(1).
    pub fn on(&self, frame: &Frame, orientation: Orientation) -> Setting {
        let (own, table) = (&self.baselines, &frame.baselines);
        let (shift, moved) = match orientation {
            Orientation::Level => {
                let shift = match (table.get(own.dominant), own.get(own.dominant)) {
                    (Some(line), Some(run)) => line - run,
                    _ => table.alphabetic() - own.alphabetic(),
                };
                (shift, shift)
            }
            Orientation::Turned => {
                let own = self.central();
                let level = |height| (height * f64::from(self.size)) as f32;
                let shift = frame.central - frame.turned.map_or(own, level);
                (shift, shift + (own - self.middle()))
            }
            Orientation::Upright => (frame.central, frame.central - self.middle()),
        };
        let [ascent, descent, line_gap] = self.metrics;
        let (ascent, descent) = (ascent + moved, descent - moved);
        Setting {
            shift,
            metrics: match frame.strut {
                None => [ascent, descent, line_gap],
                Some(strut) if self.fallback => raised(strut, [ascent, descent]),
                Some(strut) => strut,
            },
            spacing: self.spacing,
        }
    }
}

/// The dominant run of a paragraph whose items are `items`. O(items).
pub(super) fn dominant(items: &[Item]) -> Option<&Item> {
    let mut with_face = items.iter().filter(|item| item.face.is_some());
    let own = with_face.clone().find(|item| is_own(item.script));
    own.or_else(|| with_face.next())
}

/// The item among the paragraph `text`'s `items`, in `spans`, that is centred on
/// its vertical lines. O(n) for n characters.
pub(super) fn turned<'a>(items: &'a [Item], text: &str, spans: &[Span]) -> Option<&'a Item> {
    let sized = |item: &Item| pixels(&spans[item.span].styled.style) > 0.0;
    let mut lying = items.iter().filter(|item| {
        item.orientation == Orientation::Turned && item.face.is_some() && sized(item)
    });
    let word = |item: &&Item| text[item.range.clone()].chars().any(is_alphanumeric);
    lying.clone().find(word).or_else(|| lying.next())
}

/// What a cluster's characters are, for line breaking and placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Content,
    Hidden,
    Space,
    Tab,
    Break,
    Ellipsis,
}

impl Kind {
    /// Whether a cluster of this kind is no content at the end of a line.
    pub fn hangs(self) -> bool {
        matches!(self, Kind::Hidden | Kind::Space | Kind::Tab | Kind::Break)
    }
}

/// Where justification may widen a line at a cluster (CSS Text 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Widens {
    Nowhere,
    LooselyAfter,
    LooselyAround,
    After,
    Around,
}

/// The parts of a pixel cluster advances and line heights are multiples of.
const GRID: f32 = 65_536.0;

/// `length` rounded to a multiple of 1 / [`GRID`] px. O(1).
pub(super) fn on_grid(length: f32) -> f32 {
    (length * GRID).round_ties_even() / GRID
}

/// The pixels of a length that a caller gives, on the grid ([`on_grid`]). O(1).
pub(super) fn length(given: f32) -> f32 {
    let most = f32::from(u16::MAX);
    match given.is_finite() {
        true => on_grid(given.clamp(-most, most)),
        false => 0.0,
    }
}

/// The pixels per em of `style`, up to [`u16::MAX`]. O(1).
pub(super) fn pixels(style: &Style) -> f32 {
    if style.size.is_finite() && style.size > 0.0 {
        style.size.min(f32::from(u16::MAX))
    } else {
        0.0
    }
}

/// A text shaped apart from any paragraph.
pub(super) struct Alone {
    #[allow(dead_code)]
    pub run: Arc<ShapedRun>,
    /// Its advance in pixels, on the grid ([`on_grid`]).
    pub advance: f32,
}

/// `text` of the Common script shaped alone through `cache` in `face` and
/// `direction` with `style`'s size and language, without its features.
/// O(text), plus [`ShapeCache::shape`]'s cost.
pub(super) fn shape_alone(
    cache: &mut ShapeCache,
    face: &FaceInstance,
    style: &Style,
    text: &str,
    direction: Direction,
) -> Alone {
    let size = pixels(style);
    let run = Run {
        text,
        range: 0..text.len(),
        script: Script::Common,
        language: &style.language,
        direction,
        size: size.round() as u16,
    };
    let run = cache.shape(face, &run, &[]);
    let scale = size / f32::from(run.units_per_em.max(1));
    let advance: f32 = run.glyphs.iter().map(|g| g.x_advance as f32).sum();
    Alone {
        run,
        advance: on_grid(advance * scale),
    }
}

/// Whether shaping hides all the characters of `text`. O(text).
pub(super) fn is_hidden(text: &str) -> bool {
    text.chars().all(|c| is_default_ignorable(u32::from(c)))
}

/// The kind and the justification class of a cluster of characters `text`,
/// in an item at its paragraph's embedding level (`at_level`) or not. O(text).
pub(super) fn classify(text: &str, at_level: bool) -> (Kind, Widens) {
    let (mut breaks, mut hangs, mut first, mut block) = (true, true, None, false);
    for c in text.chars() {
        let place = Place::of(c);
        let properties = place.properties();
        let hides = properties.default_ignorable && is_default_ignorable(u32::from(c));
        breaks &= hides || is_break(place);
        hangs &= hides || hanging_space(c, place, at_level);
        first = first.or((!hides).then_some(c));
        block |= is_block(properties);
    }
    let kind = match (first, breaks, hangs) {
        (None, ..) => Kind::Hidden,
        (_, true, _) => Kind::Break,
        (.., true) => Kind::Space,
        _ => Kind::Content,
    };
    let widens = if block {
        Widens::Around
    } else if first.is_some_and(is_word_separator) {
        Widens::After
    } else {
        Widens::Nowhere
    };
    (kind, widens)
}

/// Whether the character at `place` separates lines or paragraphs. O(1).
pub(super) fn is_break(place: Place) -> bool {
    matches!(
        place.properties().line_break,
        LineBreak::BK | LineBreak::CR | LineBreak::LF | LineBreak::NL
    ) || place.class().bidi() == BidiClass::B
}

/// Whether `c`, which has `properties`, is white space as CSS Text 3 (4.1.2)
/// hangs it. O(1).
pub(super) fn is_space(c: char, properties: &Properties) -> bool {
    c == '\t' || (properties.general_category == GeneralCategory::Zs && c != '\u{A0}')
}

/// Whether `c` is white space that hangs at the end of a line. O(1).
fn hanging_space(c: char, place: Place, at_level: bool) -> bool {
    is_space(c, place.properties()) && (at_level || bidi::resets_at_line_end(place.class().bidi()))
}

/// Whether `c` is a letter or a number. O(1).
pub(super) fn is_alphanumeric(c: char) -> bool {
    use GeneralCategory::{Ll, Lm, Lo, Lt, Lu, Nd, Nl, No};
    let category = props::get(c).general_category;
    matches!(category, Lu | Ll | Lt | Lm | Lo | Nd | Nl | No)
}

/// Whether `c` separates words (CSS Text 3). O(1).
fn is_word_separator(c: char) -> bool {
    matches!(
        c,
        '\u{20}' | '\u{A0}' | '\u{1361}' | '\u{10100}' | '\u{10101}' | '\u{1039F}' | '\u{1091F}'
    )
}

/// Whether a character of `properties` belongs to CSS Text 3's block scripts
/// or is wide or fullwidth. O(1).
fn is_block(properties: &Properties) -> bool {
    matches!(
        properties.script,
        Script::Bopomofo
            | Script::Han
            | Script::Hangul
            | Script::Hiragana
            | Script::Katakana
            | Script::Yi
    ) || matches!(
        properties.east_asian_width,
        EastAsianWidth::W | EastAsianWidth::F
    )
}

/// Whether `script` is one of CSS Text 3's clustered scripts. O(1).
fn is_clustered(script: Script) -> bool {
    matches!(
        script,
        Script::Khmer
            | Script::Lao
            | Script::Myanmar
            | Script::NewTaiLue
            | Script::TaiLe
            | Script::TaiTham
            | Script::TaiViet
            | Script::Thai
    )
}

/// Where justification may widen a line with no other opportunity at the grapheme
/// cluster `text`, in an item of a clustered script. O(text).
pub(super) fn widens_loosely(text: &str) -> Widens {
    let mut characters = text.chars();
    let first = characters.next().map(props::get);
    let Some(first) = first.filter(|first| is_clustered(first.script)) else {
        return Widens::Nowhere;
    };
    let goes_on = first.general_category.is_mark()
        || characters.any(|c| matches!(c, '\u{1039}' | '\u{103A}'));
    match goes_on {
        true => Widens::LooselyAfter,
        false => Widens::LooselyAround,
    }
}

/// How far from the leading side of a ligature that advances `advance`
/// pixels its parts of `texts` end, at `carets`. O(texts).
pub(super) fn by_carets(texts: &[&str], carets: &[f32], advance: f32) -> Option<Vec<f32>> {
    let by_part = carets.len() + 1 == texts.len();
    let carets_of = |text: &&str| if by_part { 1 } else { text.chars().count() };
    if !(advance > 0.0 && carets.len() + 1 == texts.iter().map(carets_of).sum()) {
        return None;
    }
    let (mut count, mut least) = (0, 0.0);
    let end = |text: &&str| {
        count += carets_of(text);
        least = carets[count - 1].clamp(least, advance);
        least
    };
    Some(texts[..texts.len() - 1].iter().map(end).collect())
}

/// How far from the leading side of a ligature that advances `advance`
/// pixels its parts of `texts` end when divided equally. O(texts).
pub(super) fn equally(texts: &[&str], advance: f32) -> Vec<f32> {
    let all = texts.iter().all(|text| is_hidden(text));
    let shown = |text: &&str| all || !is_hidden(text);
    let total = texts.iter().filter(|text| shown(text)).count() as f32;
    let mut count = 0;
    let end = |text: &&str| {
        count += usize::from(shown(text));
        advance * count as f32 / total
    };
    texts[..texts.len() - 1].iter().map(end).collect()
}
