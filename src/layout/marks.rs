//! A text with its styles, and the marks of those of its paragraphs that need
//! some: what the letters by themselves don't say.

use std::ops::Range;
use std::sync::Arc;

use super::faces::{Faces, Span, Styled};
use super::itemize::{Itemizer, Presentation};
use super::rules::way;
use super::shaped::{
    BOX, Frame, Item, Orientation, ScriptMetrics, Setting, about, dominant, length, pixels, turned,
};
use super::spacing;
use super::tabs::TabStops;
use super::units::Look;
use super::walk::{Machine, Rest, UNIT};
use super::{InlineBox, Style, StyleSpan};
use crate::face::FaceInstance;
use crate::shape::{Direction, Feature, ShapeCache, digits_without_letters, native_direction};
use crate::unicode::props::{self, BidiClass, GraphemeBreak, LineBreak, Place, Script};
use crate::unicode::segment::{BREAK, GRAPHEME, flags};
use crate::unicode::{bidi, complex, has_language};

/// What stands on a line from a mark on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    /// A box or a tab, whose width counts behind it.
    Box,
    Tab,
}

/// Where a run begins, or a line may end within one.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub at: u32,
    pub lay: u16,
    /// Whether the run goes on there.
    pub within: bool,
    /// Whether a line may end right before it, whatever the letters say.
    pub open: bool,
    pub level: u8,
    /// That of its paragraph.
    pub base: u8,
    pub kind: Kind,
}

/// How the text behind a mark is laid: what the font is asked with, and what is made of that.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lay {
    /// The face, and all else that shaping hangs on, which a box and a tab have not.
    pub instance: Option<FaceInstance>,
    pub look: Option<Arc<Look>>,
    pub presentation: Presentation,
    /// Whether it runs from right to left, and whether its characters stand upright in a vertical line.
    pub back: bool,
    pub up: bool,
    /// Whether a run from left to right has letters, in a script from right to left.
    pub letters: bool,
    /// Whether its runs come out as a whole.
    pub whole: bool,
    /// How the rules read it ([`way`]).
    pub way: u8,
    /// A font unit, in the walk's.
    pub scale: i64,
    pub size: u16,
    /// The width of a box.
    pub width: i64,
    /// Half its letter spacing, which stands on each side of a cluster.
    pub half: i64,
    /// The ascent, the descent and the line gap of its lines in pixels, and how far above the
    /// line's baseline its own is.
    pub metrics: [f32; 3],
    pub shift: f32,
}

/// How all paragraphs of a text run, as [`ParagraphStyle`](crate::layout::ParagraphStyle) has it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flow {
    /// The level of all paragraphs, if it is given.
    pub level: Option<u8>,
    pub vertical: bool,
    pub line_height: Option<f32>,
    /// How far in the first line of each begins.
    pub indent: f32,
    /// How many lines the text may have, if that is limited. Then its last one ends with an
    /// ellipsis if there is more.
    pub most: Option<usize>,
}

/// A text in styles.
#[derive(Clone)]
pub struct Prose {
    pub text: String,
    /// Where each style ends, and how its first face is laid.
    pub spans: Vec<(usize, Arc<Styled>, u16)>,
    pub lays: Vec<Lay>,
    pub flow: Flow,
    /// The tab stops.
    pub tabs: TabStops,
    /// Whether [`Self::text`] currently contains any ASCII tab byte.
    pub(super) has_tabs: bool,
    /// Whether its styles have more than one face or size.
    pub(super) mixed: bool,
    /// Whether no span has an inline box and no two adjacent spans share a `lay`.
    pub(super) no_paint_splits: bool,
    /// By their place: the first one at the start.
    pub marks: Vec<Mark>,
    /// Those of the paragraphs that have marks, by where these begin.
    pub(super) frames: Vec<(usize, Frame)>,
    pub rest: Option<Rest>,
}

/// Pixels as the walk counts.
pub fn units(pixels: f64) -> i64 {
    (pixels * UNIT).round() as i64
}

impl Prose {
    pub fn new(flow: Flow) -> Prose {
        let mut lays = Vec::with_capacity(2);
        lays.push(Lay::default());
        Prose {
            text: String::new(),
            spans: Vec::new(),
            lays,
            flow,
            tabs: TabStops::default(),
            has_tabs: false,
            mixed: false,
            no_paint_splits: true,
            marks: Vec::new(),
            frames: Vec::new(),
            rest: None,
        }
    }

    /// Initialises an empty [`Prose`] with `text` and `spans`, avoiding edit-diffing allocations.
    /// O(bytes + spans).
    pub fn init(
        &mut self,
        machine: &mut Machine,
        cache: &mut ShapeCache,
        text: &str,
        spans: &[StyleSpan],
        mut first_styled: Option<Arc<Styled>>,
    ) {
        self.text.push_str(text);
        self.spans.reserve(spans.len());
        for (idx, span) in spans.iter().enumerate() {
            let last = self.spans.last().map(|its| its.1.clone());
            let styled = match last {
                Some(last) if last.style == span.style => last,
                last => first_styled
                    .take()
                    .filter(|s| idx == 0 || s.style == span.style)
                    .unwrap_or_else(|| Styled::new(&span.style, last.as_deref())),
            };
            let lay = self.first_lay(machine, &styled);
            self.style(span.range.end, &styled, lay);
        }
        self.has_tabs = text.as_bytes().contains(&b'\t');
        self.no_paint_splits = !self.spans.iter().any(|s| s.1.style.inline_box.is_some())
            && self.spans.windows(2).all(|w| w[0].2 != w[1].2);
        if self.has_tabs
            && let Some((_, styled, _)) = self.spans.first()
        {
            self.tabs = TabStops::new(cache, &styled.style, styled.faces.first.as_ref());
        }
        // Single-span horizontal non-RTL-forced text without boxes needs only one plain mark.
        if self.marks.is_empty()
            && self.spans.len() == 1
            && !self.flow.vertical
            && self.flow.level != Some(1)
            && self.spans[0].1.style.inline_box.is_none()
            && !(self.mixed && self.flow.line_height.is_some())
        {
            let level = self.flow.level.filter(|_| text.is_empty()).unwrap_or(0);
            self.marks.push(Mark {
                level,
                base: level,
                ..Mark::plain(0, self.spans[0].2)
            });
            return;
        }
        self.begin(machine, cache, 0..text.len(), 0..self.marks.len());
    }

    /// Replaces the bytes `range` by `text` in `spans`, which all lies in the paragraphs `within`. O(their
    /// bytes + spans), and what stands behind them moves on.
    pub fn edit(
        &mut self,
        machine: &mut Machine,
        cache: &mut ShapeCache,
        within: Range<usize>,
        range: Range<usize>,
        text: &str,
        spans: &[StyleSpan],
    ) {
        let (len, more) = (self.text.len(), text.len() as i64 - range.len() as i64);
        let moved = |at: usize| (at as i64 + more) as usize;
        let removed_tab = self.has_tabs && self.text.as_bytes()[range.clone()].contains(&b'\t');
        let added_tab = text.as_bytes().contains(&b'\t');
        let old = std::mem::take(&mut self.spans);
        let kept = old.partition_point(|its| its.0 < range.start);
        self.spans.extend_from_slice(&old[..kept]);
        if let Some(its) = old.get(kept) {
            self.style(range.start, &its.1, its.2);
        }
        for span in spans {
            let last = self.spans.last().map(|its| its.1.clone());
            let styled = match last {
                Some(last) if last.style == span.style => last,
                last => Styled::new(&span.style, last.as_deref()),
            };
            let lay = self.first_lay(machine, &styled);
            self.style(range.start + span.range.end, &styled, lay);
        }
        if range.end < len || spans.is_empty() {
            for its in &old[old.partition_point(|its| its.0 < range.end)..] {
                self.style(moved(its.0), &its.1, its.2);
            }
        }
        self.text.replace_range(range, text);
        if added_tab {
            self.has_tabs = true;
        } else if removed_tab {
            self.has_tabs = self.text.as_bytes().contains(&b'\t');
        }
        self.no_paint_splits = !self.spans.iter().any(|s| s.1.style.inline_box.is_some())
            && self.spans.windows(2).all(|w| w[0].2 != w[1].2);
        self.tabs = match self.spans.first() {
            Some((_, styled, _)) if self.has_tabs => {
                TabStops::new(cache, &styled.style, styled.faces.first.as_ref())
            }
            _ => TabStops::default(),
        };
        // The marks of the paragraphs make room, and those behind them move.
        let [first, mut last] = [within.start, within.end]
            .map(|at| self.marks.partition_point(|mark| (mark.at as usize) < at));
        if within.end == len {
            last = self.marks.len();
        }
        self.marks[last..]
            .iter_mut()
            .for_each(|mark| mark.at = moved(mark.at as usize) as u32);
        self.frames.retain(|its| {
            !within.contains(&its.0) && !(within.is_empty() && its.0 == within.start)
        });
        self.frames
            .iter_mut()
            .filter(|its| its.0 >= within.end)
            .for_each(|its| its.0 = moved(its.0));
        self.begin(machine, cache, within.start..moved(within.end), first..last);
        if self.lays.len() > 256 {
            self.compact_lays();
        }
    }

    /// Drops unreferenced entries from `self.lays` and remaps span, mark, and ellipsis indices.
    /// O(spans + marks + lays).
    fn compact_lays(&mut self) {
        let mut remap = vec![u16::MAX; self.lays.len()];
        let mut kept = Vec::with_capacity(self.lays.len().min(64));
        kept.push(std::mem::take(&mut self.lays[0]));
        remap[0] = 0;
        let mut keep = |idx: &mut u16| {
            let old = usize::from(*idx);
            if remap[old] == u16::MAX {
                remap[old] = kept.len() as u16;
                kept.push(std::mem::take(&mut self.lays[old]));
            }
            *idx = remap[old];
        };
        for span in &mut self.spans {
            keep(&mut span.2);
        }
        for mark in &mut self.marks {
            keep(&mut mark.lay);
        }
        if let Some(rest) = &mut self.rest {
            keep(&mut rest.lay);
        }
        self.lays = kept;
    }

    /// Gives the text from the last span up to `end` a style. O(1).
    fn style(&mut self, end: usize, styled: &Arc<Styled>, lay: u16) {
        let start = self
            .spans
            .len()
            .checked_sub(2)
            .map_or(0, |before| self.spans[before].0);
        self.spans.pop_if(|last| last.0 == start);
        match self.spans.last_mut() {
            Some(last) if Arc::ptr_eq(&last.1, styled) || last.1.style == styled.style => {
                last.0 = end
            }
            _ => self.spans.push((end, styled.clone(), lay)),
        }
    }

    /// How the first face of a style is laid where a paragraph has no marks of its own. O(lays).
    fn first_lay(&mut self, machine: &mut Machine, styled: &Styled) -> u16 {
        let style = &styled.style;
        let alone = matches!(&style.faces, Faces::Chain(chain) if chain.len() == 1);
        let own = ScriptMetrics::first(styled);
        let setting = own.on(&frame(&own, None, &self.flow, styled), Orientation::Level);
        let way = (u8::from(alone) * way::ALONE)
            | (u8::from(self.mixed) * way::MIXED)
            | (u8::from(style.letter_spacing != 0.0) * way::SPACED);
        let at = match styled.faces.first.as_ref() {
            Some(face) => self.lay(machine, face, style, Script::Common, &setting, |lay| {
                lay.way |= way
            }),
            None => self.put(Lay {
                metrics: setting.metrics,
                way: way | way::MUTE,
                ..Lay::default()
            }),
        };
        // One look at one size has its baselines at one height, but another may stand elsewhere.
        let first = self.spans.first().map_or(at, |its| its.2);
        let [own, other] = [at, first].map(|at| &self.lays[usize::from(at)]);
        if !self.mixed && (own.shift != 0.0 || !own.same(other)) {
            self.mixed = true;
            self.lays
                .iter_mut()
                .filter(|lay| lay.way & way::MARKED == 0)
                .for_each(|lay| lay.way |= way::MIXED);
        }
        at
    }

    /// Puts the marks that the styles of the paragraphs in `range` make in the place of the marks `old`, and
    /// those of the paragraphs in which more is known to be needed. O(spans), and the bytes of those with boxes.
    fn begin(
        &mut self,
        machine: &mut Machine,
        cache: &mut ShapeCache,
        range: Range<usize>,
        old: Range<usize>,
    ) {
        let mut full = Vec::new();
        let mut marks: Vec<Mark> = Vec::new();
        let first = self
            .spans
            .partition_point(|its| its.0 <= range.start && its.0 < self.text.len());
        let mut start = range.start;
        let mut all = self.flow.vertical || self.mixed && self.flow.line_height.is_some();
        for (end, styled, lay) in &self.spans[first..] {
            let end = *end.min(&range.end);
            if start > range.start && start < end && !stands_apart(&self.text, start) {
                full.push(start);
            }
            if styled.style.inline_box.is_some() {
                full.extend(
                    self.text[start..end]
                        .match_indices(BOX)
                        .map(|its| start + its.0),
                );
            }
            all |= self.spans.len() > 1 && styled.style.letter_spacing != 0.0;
            if marks.last().is_none_or(|last| last.lay != *lay) && (start < end || marks.is_empty())
            {
                let level = self.flow.level.filter(|_| range.is_empty()).unwrap_or(0);
                marks.push(Mark {
                    level,
                    base: level,
                    ..Mark::plain(start, *lay)
                });
            }
            start = end;
            if end == range.end {
                break;
            }
        }
        if marks.is_empty() {
            let level = self.flow.level.unwrap_or(0);
            marks.push(Mark {
                level,
                base: level,
                ..Mark::plain(range.start, 0)
            });
        }
        self.go_on(range.end, old.end, &mut marks);
        self.marks.splice(old, marks);
        let turns = self.flow.level == Some(1);
        let own = |its: Range<usize>| range.start + its.start;
        let paragraphs: Vec<usize> = if all || turns {
            bidi::paragraphs(&self.text[range.clone()])
                .map(own)
                .collect()
        } else {
            Vec::new()
        };
        if all {
            full.clone_from(&paragraphs);
        }
        let mut done = range.start;
        for at in full {
            if at >= done {
                // The paragraph that it stands in.
                let last = self.text[done..at]
                    .rfind(SEPARATORS)
                    .map(|last| done + last);
                let start = last.map_or(done, |last| {
                    last + self.text[last..].chars().next().map_or(0, char::len_utf8)
                });
                done = self.mark_all(machine, cache, start);
            }
        }
        for at in paragraphs {
            if !self.road().is_marked(at) {
                self.mark(machine, cache, at);
            }
        }
    }

    /// Whether the paragraph at `start`, of which only some lines were read, runs from right to left and has
    /// no marks yet. O(bytes up to its first strong character).
    pub fn turns_later(&self, start: usize) -> bool {
        self.flow.level.is_none()
            && !self.road().is_marked(start)
            && bidi::first_strong_level(&self.text[start..]) == 1
    }

    /// Has the paragraph at `end`, behind `marks`, begin as its style says, unless it has a mark of its own,
    /// the one of the number `next`.
    fn go_on(&self, end: usize, next: usize, marks: &mut Vec<Mark>) {
        if end < self.text.len()
            && self
                .marks
                .get(next)
                .is_none_or(|mark| mark.at as usize != end)
        {
            marks.push(Mark::plain(end, self.spans[self.span_at(end)].2));
        }
    }

    /// Makes the ellipsis for the line at `at` in the paragraph from `start` on: in the face that the
    /// style of the line's start has for it, at the level of the paragraph. O(1), but for a paragraph
    /// that got its marks before others did.
    pub fn cut(&mut self, machine: &mut Machine, start: usize, at: usize) {
        let styled = self.spans[self.spans.partition_point(|its| its.0 <= at)]
            .1
            .clone();
        let base = self.road().base(start);
        let frame = match self.frames.binary_search_by_key(&start, |its| its.0) {
            Ok(nr) => self.frames[nr].1.clone(),
            Err(_) => frame(&ScriptMetrics::first(&styled), None, &self.flow, &styled),
        };
        let face = styled.ellipsis();
        let orientation = if self.flow.vertical {
            Orientation::Turned
        } else {
            Orientation::Level
        };
        let setting =
            ScriptMetrics::new(face.as_ref(), Script::Common, &styled).on(&frame, orientation);
        let spaced = self.road().is_spaced(start);
        let set = |lay: &mut Lay| {
            lay.back = base % 2 == 1;
            lay.way = way::MARKED | (u8::from(spaced) * way::SPACED);
        };
        let lay = match face.as_ref() {
            Some(face) => self.lay_with(machine, face, &styled.style, &[], &setting, set),
            None => {
                let mut lay = Lay {
                    half: units(setting.spacing.into()),
                    metrics: setting.metrics,
                    shift: setting.shift,
                    ..Lay::default()
                };
                set(&mut lay);
                self.put(lay)
            }
        };
        let own = &self.lays[usize::from(lay)];
        let glyphs = if face.is_some() {
            machine.units.alone(own, "\u{2026}")
        } else {
            Vec::new()
        };
        let width = glyphs
            .iter()
            .map(|glyph| i64::from(glyph.x_advance))
            .sum::<i64>()
            * own.scale;
        self.rest = Some(Rest { lay, glyphs, width });
    }

    /// How `face` is laid in `style` for text of `script`, by its number. O(lays).
    fn lay(
        &mut self,
        machine: &mut Machine,
        face: &FaceInstance,
        style: &Style,
        script: Script,
        setting: &Setting,
        with: impl Fn(&mut Lay),
    ) -> u16 {
        let mut features = Vec::new();
        if style.letter_spacing != 0.0 && !spacing::is_cursive(script) {
            // Letters that stand apart form no ligature that isn't asked for.
            features.extend([b"liga", b"clig"].map(|tag| Feature::new(tag, 0)));
        }
        features.extend(style.features.iter().map(|feature| Feature {
            range: None,
            ..*feature
        }));
        self.lay_with(machine, face, style, &features, setting, with)
    }

    /// Builds a [`Lay`] for `face` and `style`, returning its index in `self.lays`. O(lays).
    fn lay_with(
        &mut self,
        machine: &mut Machine,
        face: &FaceInstance,
        style: &Style,
        features: &[Feature],
        setting: &Setting,
        with: impl Fn(&mut Lay),
    ) -> u16 {
        let size = pixels(style);
        // Rounded down, so that what fits a line exactly still does.
        let scale = (f64::from(size) / f64::from(face.face().units_per_em().max(1)) * UNIT) as i64;
        let rounded = size.round() as u16;
        let mut lay = Lay {
            look: Some(machine.units.look(face, rounded, &style.language, features)),
            instance: Some(face.clone()),
            letters: true,
            way: u8::from(has_language(&style.language, &["zh", "ja"])) * way::EAST,
            scale,
            size: rounded,
            half: units(setting.spacing.into()),
            metrics: setting.metrics,
            shift: setting.shift,
            ..Lay::default()
        };
        with(&mut lay);
        self.put(lay)
    }

    /// Interns `lay` in `self.lays` and returns its index. O(lays).
    fn put(&mut self, lay: Lay) -> u16 {
        let at = self
            .lays
            .iter()
            .position(|its| *its == lay)
            .unwrap_or_else(|| {
                assert!(
                    self.lays.len() < usize::from(u16::MAX),
                    "too many distinct text layouts"
                );
                self.lays.push(lay);
                self.lays.len() - 1
            });
        at as u16
    }

    /// Makes the marks of the paragraph at `start`: first those of where its runs turn, then
    /// dictionary word breaks for plain LTR complex scripts, and all if that isn't enough.
    /// As [`Prose::mark_all`].
    pub fn mark(&mut self, machine: &mut Machine, cache: &mut ShapeCache, start: usize) {
        if self.road().is_marked(start) {
            self.mark_all(machine, cache, start);
            return;
        }
        if self.spans.len() == 1 {
            let lay = &self.lays[usize::from(self.spans[0].2)];
            if lay.way & (way::ALONE | way::MIXED | way::MUTE | way::SPACED) != way::ALONE {
                self.mark_all(machine, cache, start);
                return;
            }
        }
        if !(self.turn(start) || self.mark_complex(start)) {
            self.mark_all(machine, cache, start);
        }
    }

    /// Marks dictionary word breaks of a single-face LTR complex-script paragraph at `start`
    /// without running bidi, UAX #14 flags, or itemisation. O(its bytes).
    fn mark_complex(&mut self, start: usize) -> bool {
        use BidiClass::{AL, AN, FSI, LRE, LRI, LRO, PDF, PDI, R, RLE, RLI, RLO};
        if self.flow.level == Some(1) {
            return false;
        }
        let end = bidi::paragraphs(&self.text[start..])
            .next()
            .map_or(start, |its| start + its.end);
        let nr = self.span_at(start);
        let (span_end, _, own) = self.spans[nr];
        if span_end < end {
            return false;
        }
        let mut lay = self.lays[usize::from(own)].clone();
        if lay.way & (way::ALONE | way::MIXED | way::MUTE | way::SPACED) != way::ALONE {
            return false;
        }
        let text = &self.text[start..end];
        let mut has_sa = false;
        for ch in text.chars() {
            let place = Place::of(ch);
            let its = place.properties();
            if matches!(
                place.class().bidi(),
                R | AL | AN | LRE | LRO | RLE | RLO | PDF | LRI | RLI | FSI | PDI
            ) || its.emoji && !ch.is_ascii() && !matches!(ch, '©' | '®' | '™')
                || matches!(ch, '\t' | '\u{fe0e}' | '\u{fe0f}' | '\u{20e3}' | '\u{ad}')
            {
                return false;
            }
            has_sa |= its.line_break == LineBreak::SA;
        }
        if !has_sa {
            return false;
        }
        lay.way |= way::MARKED;
        let lay = self.put(lay);
        let text = &self.text[start..end];
        let mut marks = vec![Mark {
            at: start as u32,
            lay,
            within: false,
            open: false,
            level: 0,
            base: 0,
            kind: Kind::Text,
        }];
        for at in complex::breaks(text) {
            if at > 0 && at < text.len() {
                let prev = text[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| props::get(c).line_break == LineBreak::SA);
                let next = text[at..]
                    .chars()
                    .next()
                    .is_some_and(|c| props::get(c).line_break == LineBreak::SA);
                if prev && next {
                    marks.push(Mark {
                        at: (start + at) as u32,
                        lay,
                        within: true,
                        open: true,
                        level: 0,
                        base: 0,
                        kind: Kind::Text,
                    });
                }
            }
        }
        self.replace(start, end, marks);
        true
    }

    /// Marks where the runs of the paragraph at `start` turn, if its letters say all else: it is in one face,
    /// and its runs don't part a cluster. O(its bytes + spans + its runs × lays).
    fn turn(&mut self, start: usize) -> bool {
        let end = bidi::paragraphs(&self.text[start..])
            .next()
            .map_or(start, |its| start + its.end);
        let bidi::Paragraph {
            level: base, runs, ..
        } = bidi::Paragraph::new(&self.text[start..end], self.flow.level);
        let single = [(end - start, base)];
        let runs = if runs.is_empty() {
            &single[..]
        } else {
            &runs[..]
        };
        let mut marks: Vec<Mark> = Vec::new();
        let (mut at, mut nr) = (start, self.span_at(start));
        for &(last, level) in runs {
            while at < start + last {
                let (span, _, own) = self.spans[nr];
                let until = span.min(start + last);
                let mut lay = self.lays[usize::from(own)].clone();
                let known =
                    lay.way & (way::ALONE | way::MIXED | way::MUTE | way::SPACED) == way::ALONE;
                if !known || at > start && !stands_apart(&self.text, at) {
                    return false;
                }
                lay.back = level % 2 == 1;
                lay.letters = lay.back || !digits_without_letters(&self.text[at..until]);
                lay.way |= way::TURNED | (u8::from(level != base) * way::OFF_LEVEL);
                let lay = self.put(lay);
                if marks
                    .last()
                    .is_none_or(|last| (last.lay, last.level) != (lay, level))
                {
                    marks.push(Mark {
                        level,
                        base,
                        ..Mark::plain(at, lay)
                    });
                }
                at = until;
                nr += usize::from(at == span);
            }
        }
        let turned = marks.iter().any(|mark| mark.level != 0);
        if turned {
            self.replace(start, end, marks);
        }
        turned
    }

    /// Has `marks` take the place of those from `start` to `end`. The next paragraph begins as its style says,
    /// unless it has marks of its own. O(marks).
    fn replace(&mut self, start: usize, end: usize, mut marks: Vec<Mark>) {
        let [first, last] =
            [start, end].map(|at| self.marks.partition_point(|mark| (mark.at as usize) < at));
        self.go_on(end, last, &mut marks);
        self.marks.splice(first..last, marks);
    }

    /// Fast path for a single-span horizontal LTR paragraph containing only ASCII letters and
    /// spaces (at least one letter) with no letter spacing or inline box. Resolves per-character
    /// coverage directly from the Latin fallback chain into up to 8 contiguous face runs without
    /// running bidi, UAX #14/#29 segmentation, or full itemisation, matching [`Prose::mark_all`]
    /// bit-for-bit. O(bytes × faces checked).
    fn mark_ascii_plain(&mut self, machine: &mut Machine, start: usize) -> Option<usize> {
        if self.flow.vertical || self.flow.level == Some(1) || self.spans.len() != 1 {
            return None;
        }
        let end = self.text[start..]
            .find(SEPARATORS)
            .map_or(self.text.len(), |off| {
                let ch = self.text[start + off..].chars().next().expect("separator");
                start + off + ch.len_utf8()
            });
        let text = &self.text[start..end];
        if text.is_empty() {
            return None;
        }
        let bytes = text.as_bytes();
        let mut has_alpha = false;
        for &b in bytes {
            if b.is_ascii_alphabetic() {
                has_alpha = true;
            } else if b != b' ' {
                return None;
            }
        }
        if !has_alpha {
            return None;
        }
        let styled = self.spans[0].1.clone();
        let style = &styled.style;
        if style.letter_spacing != 0.0 || style.inline_box.is_some() {
            return None;
        }
        // `(byte_start, face_idx)` runs on the stack; overflow (> 8 runs) falls back to `mark_all`.
        const MAX_RUNS: usize = 8;
        let mut runs = [(0usize, 0usize); MAX_RUNS];
        let mut run_count = 0usize;
        let mut push_byte = |at: usize, face_idx: usize| -> bool {
            if run_count > 0 && runs[run_count - 1].1 == face_idx {
                return true;
            }
            if run_count >= MAX_RUNS {
                return false;
            }
            runs[run_count] = (at, face_idx);
            run_count += 1;
            true
        };
        let mut run_lays = [(0usize, 0u16); MAX_RUNS];
        let mut lay_count = 0usize;
        let mut resolve_face = |face_idx: usize,
                                face: &FaceInstance,
                                east: bool,
                                frame_ref: &Frame,
                                prose: &mut Prose|
         -> u16 {
            for &(cached_idx, lay) in &run_lays[..lay_count] {
                if cached_idx == face_idx {
                    return lay;
                }
            }
            let setting = ScriptMetrics::new(Some(face), Script::Latin, &styled)
                .on(frame_ref, Orientation::Level);
            let lay = prose.lay(machine, face, style, Script::Latin, &setting, |lay| {
                (lay.back, lay.letters, lay.whole, lay.up, lay.presentation) =
                    (false, true, false, false, Presentation::Text);
                lay.way = way::MARKED | (u8::from(east) * way::EAST);
            });
            run_lays[lay_count] = (face_idx, lay);
            lay_count += 1;
            lay
        };
        let east = has_language(&style.language, &["zh", "ja"]);
        // Memoise ASCII byte -> face index on longer texts (> 32 B) to avoid repeated fallback scans.
        let mut byte_cache = if bytes.len() > 32 {
            Some([u16::MAX; 128])
        } else {
            None
        };
        match &style.faces {
            Faces::Chain(chain) => {
                for (i, &b) in bytes.iter().enumerate() {
                    let pos = if let Some(cache) = byte_cache.as_mut() {
                        let cached = cache[usize::from(b)];
                        if cached != u16::MAX {
                            usize::from(cached)
                        } else {
                            let ch = char::from(b);
                            let found = chain.iter().position(|f| f.glyph(ch).is_some())?;
                            if let Ok(slot) = u16::try_from(found)
                                && slot != u16::MAX
                            {
                                cache[usize::from(b)] = slot;
                            }
                            found
                        }
                    } else {
                        let ch = char::from(b);
                        chain.iter().position(|f| f.glyph(ch).is_some())?
                    };
                    if !push_byte(i, pos) {
                        return None;
                    }
                }
                let own = ScriptMetrics::new(Some(&chain[runs[0].1]), Script::Latin, &styled);
                let frame = frame(&own, None, &self.flow, &styled);
                match self.frames.binary_search_by_key(&start, |its| its.0) {
                    Ok(nr) => self.frames[nr].1 = frame.clone(),
                    Err(nr) => self.frames.insert(nr, (start, frame.clone())),
                }
                let mut marks_buf = [Mark::plain(0, 0); MAX_RUNS];
                for (r, &(at, face_idx)) in runs[..run_count].iter().enumerate() {
                    let lay = resolve_face(face_idx, &chain[face_idx], east, &frame, self);
                    marks_buf[r] = Mark {
                        at: (start + at) as u32,
                        lay,
                        within: false,
                        open: false,
                        level: 0,
                        base: 0,
                        kind: Kind::Text,
                    };
                }
                if start == 0 && end == self.text.len() && self.marks.len() == 1 {
                    self.marks[0] = marks_buf[0];
                    self.marks.extend_from_slice(&marks_buf[1..run_count]);
                } else {
                    self.replace(start, end, marks_buf[..run_count].to_vec());
                }
            }
            #[cfg(target_os = "linux")]
            Faces::Families(super::faces::Families {
                collection,
                query,
                variations,
            }) => {
                let chain =
                    collection.chain(query, variations, Script::Latin, &style.language, false);
                for (i, &b) in bytes.iter().enumerate() {
                    let pos = if let Some(cache) = byte_cache.as_mut()
                        && cache[usize::from(b)] != u16::MAX
                    {
                        usize::from(cache[usize::from(b)])
                    } else {
                        let ch = char::from(b);
                        let mut found = None;
                        for (idx, late) in chain.faces.iter().enumerate() {
                            if let Some(face) = late.get()
                                && face.glyph(ch).is_some()
                            {
                                found = Some(idx);
                                break;
                            }
                        }
                        let found = found?;
                        if let Some(cache) = byte_cache.as_mut()
                            && let Ok(slot) = u16::try_from(found)
                            && slot != u16::MAX
                        {
                            cache[usize::from(b)] = slot;
                        }
                        found
                    };
                    if !push_byte(i, pos) {
                        return None;
                    }
                }
                let first_face = chain.faces[runs[0].1].get()?;
                let own = ScriptMetrics::new(Some(first_face), Script::Latin, &styled);
                let frame = frame(&own, None, &self.flow, &styled);
                match self.frames.binary_search_by_key(&start, |its| its.0) {
                    Ok(nr) => self.frames[nr].1 = frame.clone(),
                    Err(nr) => self.frames.insert(nr, (start, frame.clone())),
                }
                let mut marks_buf = [Mark::plain(0, 0); MAX_RUNS];
                for (r, &(at, face_idx)) in runs[..run_count].iter().enumerate() {
                    let face = chain.faces[face_idx].get()?;
                    let lay = resolve_face(face_idx, face, east, &frame, self);
                    marks_buf[r] = Mark {
                        at: (start + at) as u32,
                        lay,
                        within: false,
                        open: false,
                        level: 0,
                        base: 0,
                        kind: Kind::Text,
                    };
                }
                if start == 0 && end == self.text.len() && self.marks.len() == 1 {
                    self.marks[0] = marks_buf[0];
                    self.marks.extend_from_slice(&marks_buf[1..run_count]);
                } else {
                    self.replace(start, end, marks_buf[..run_count].to_vec());
                }
            }
        }
        Some(end)
    }

    /// Makes all marks of the paragraph at `start`, and gives its end. O(characters), and the search for
    /// their faces.
    fn mark_all(&mut self, machine: &mut Machine, cache: &mut ShapeCache, start: usize) -> usize {
        if let Some(end) = self.mark_ascii_plain(machine, start) {
            return end;
        }
        let end = bidi::paragraphs(&self.text[start..])
            .next()
            .map_or(start, |its| start + its.end);
        let all = std::mem::take(&mut self.text);
        let text = &all[start..end];
        let mut spans = Vec::new();
        for (its, styled, _) in &self.spans[self.span_at(start)..] {
            spans.push(Span {
                end: its.min(&end) - start,
                styled: styled.clone(),
            });
            if *its >= end {
                break;
            }
        }
        let bidi = bidi::Paragraph::new(text, self.flow.level);
        let east = spans
            .iter()
            .all(|span| has_language(&span.styled.style.language, &["zh", "ja"]));
        let mut breaks = flags(text, east);
        for (at, _) in text.match_indices(BOX) {
            if spans[spans.partition_point(|its| its.end <= at)]
                .styled
                .style
                .inline_box
                .is_some()
            {
                breaks[at] |= GRAPHEME;
            }
        }
        let mut itemizer = Itemizer::new(self.flow.vertical);
        let items = itemizer.items(cache, text, &spans, &bidi, &breaks);
        let mut metrics = |item: &Item| itemizer.metrics(item, &spans[item.span].styled);
        let first = dominant(&items);
        let word = if self.flow.vertical {
            turned(&items, text, &spans)
        } else {
            None
        };
        let frame = {
            let own = first.map_or_else(ScriptMetrics::default, &mut metrics);
            let word = word.map(&mut metrics);
            let styled = &spans[first.map_or(0, |item| item.span)].styled;
            frame(&own, word.as_ref(), &self.flow, styled)
        };
        match self.frames.binary_search_by_key(&start, |its| its.0) {
            Ok(nr) => self.frames[nr].1 = frame.clone(),
            Err(nr) => self.frames.insert(nr, (start, frame.clone())),
        }
        let spaced = spans
            .iter()
            .any(|span| span.styled.style.letter_spacing != 0.0);
        // Where a dictionary has a line end.
        let mut words = Vec::new();
        if text.bytes().any(|byte| byte >= 0xE0) {
            let mut before = false;
            for (at, character) in text.char_indices() {
                let complex = props::get(character).line_break == LineBreak::SA;
                if complex && before && breaks[at] & BREAK != 0 && breaks[at] & GRAPHEME != 0 {
                    words.push(at);
                }
                before = complex;
            }
        }

        let mut marks: Vec<Mark> = Vec::new();
        let mut last: Option<(u16, u8, Script)> = None;
        let mut words = words.into_iter().peekable();
        for item in &items {
            let own = &text[item.range.clone()];
            let style = &spans[item.span].styled.style;
            let boxed = own.starts_with(BOX) && style.inline_box.is_some();
            let kind = if boxed {
                Kind::Box
            } else if own == "\t" {
                Kind::Tab
            } else {
                Kind::Text
            };
            let back = item.level % 2 == 1;
            let letters = back
                || native_direction(item.script) != Some(Direction::RightToLeft)
                || !digits_without_letters(own);
            let up = item.orientation == Orientation::Upright;
            let set = |lay: &mut Lay| {
                (lay.back, lay.letters, lay.whole, lay.up, lay.presentation) =
                    (back, letters, false, up, item.presentation);
                lay.way = way::MARKED
                    | (u8::from(east) * way::EAST)
                    | (u8::from(spaced) * way::SPACED)
                    | (u8::from(item.level != bidi.level) * way::OFF_LEVEL);
            };
            let mut setting = metrics(item).on(&frame, item.orientation);
            let held = held(style).filter(|_| boxed);
            if let Some(held) = held {
                // The line gap, half above the line's ascent and half below its descent, belongs to
                // the text: a box reaches into it.
                let [ascent, descent, line_gap] = &mut setting.metrics;
                let (under, half) = (frame.under_box(item.orientation), *line_gap / 2.0);
                *ascent = ascent.max(held.ascent + under - half);
                *descent = descent.max(held.descent - under - half);
                setting.shift = under;
            }
            let lay = match (kind, item.face.as_ref()) {
                (Kind::Text, Some(face)) => {
                    self.lay(machine, face, style, item.script, &setting, set)
                }
                _ => {
                    let width = held.map_or(0.0, |its| its.width);
                    let half = units(spacing::half(style).into());
                    let mut lay = Lay {
                        instance: item.face.clone(),
                        width: units(width.into()),
                        half,
                        metrics: setting.metrics,
                        shift: setting.shift,
                        ..Lay::default()
                    };
                    set(&mut lay);
                    lay.way |= way::MUTE;
                    self.put(lay)
                }
            };
            let at = item.range.start;
            // Two of one script would be one if a run could go on there. The walk sees where another script begins.
            let goes_on = last
                .is_some_and(|last| (last.0, last.1) == (lay, item.level) && last.2 != item.script);
            let begins = kind != Kind::Text
                || !goes_on
                || marks.last().is_some_and(|its| its.kind != Kind::Text);
            last = Some((lay, item.level, item.script));
            let open = words.next_if_eq(&at).is_some();
            if begins || open {
                marks.push(Mark {
                    at: (start + at) as u32,
                    lay,
                    within: !begins,
                    open,
                    level: item.level,
                    base: bidi.level,
                    kind,
                });
            }
            while let Some(at) = words.next_if(|&its| its < item.range.end) {
                marks.push(Mark {
                    at: (start + at) as u32,
                    lay,
                    within: true,
                    open: true,
                    level: item.level,
                    base: bidi.level,
                    kind,
                });
            }
        }
        self.text = all;
        self.replace(start, end, marks);
        end
    }
}

impl Mark {
    /// Where a style begins, in a paragraph without marks of its own.
    fn plain(at: usize, lay: u16) -> Mark {
        Mark {
            at: at as u32,
            lay,
            within: false,
            open: false,
            level: 0,
            base: 0,
            kind: Kind::Text,
        }
    }
}

impl Lay {
    /// Whether both are one face at one size.
    fn same(&self, other: &Lay) -> bool {
        (self.scale, self.size, self.metrics) == (other.scale, other.size, other.metrics)
    }
}

/// The frame of a paragraph whose dominant run has the metrics `own` and is in `styled`, and
/// whose turned text goes by those of `word`.
fn frame(own: &ScriptMetrics, word: Option<&ScriptMetrics>, flow: &Flow, styled: &Styled) -> Frame {
    let mut frame = Frame::new(own, word);
    // Of the style alone, not of the face that a fallback chose, so that paragraphs of one style have
    // one strut in every script, about the centre of a vertical line.
    frame.strut = flow.line_height.map(|height| {
        let orientation = if flow.vertical {
            Orientation::Upright
        } else {
            Orientation::Level
        };
        about(
            ScriptMetrics::first(styled).on(&frame, orientation).metrics,
            height,
        )
    });
    frame
}

/// The box of a style, its lengths as they are laid out ([`length`]).
pub(super) fn held(style: &Style) -> Option<InlineBox> {
    let given = style.inline_box?;
    Some(InlineBox {
        width: length(given.width).max(0.0),
        ascent: length(given.ascent),
        descent: length(given.descent),
    })
}

/// What a paragraph ends with.
const SEPARATORS: [char; 7] = [
    '\n', '\r', '\u{85}', '\u{2029}', '\u{1c}', '\u{1d}', '\u{1e}',
];

/// Whether the cluster before the byte `at` ends there, as is plain to see. O(1).
pub(super) fn stands_apart(text: &str, at: usize) -> bool {
    let of = |its: Option<char>| its.map(|its| props::get(its).grapheme_break);
    let plain = |its| its == Some(GraphemeBreak::Other);
    let (prev, next) = (
        of(text[..at].chars().next_back()),
        text[at..].chars().next(),
    );
    let next_gb = of(next);
    next_gb == Some(GraphemeBreak::LF) && prev != Some(GraphemeBreak::CR)
        || plain(next_gb)
            && (plain(prev)
                || !matches!(prev, Some(GraphemeBreak::Prepend | GraphemeBreak::ZWJ))
                    && next.is_some_and(|its| {
                        its < '\u{0900}' || matches!(its, '\u{2000}'..='\u{2FFF}')
                    }))
}
