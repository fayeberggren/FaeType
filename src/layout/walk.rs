//! Text to lines, and lines to glyphs, each by one walk over the units of the text, which
//! mostly are words.
//!
//! What a font makes of a unit is kept ([`super::units`]), and so is what Unicode's rules make of
//! its letters ([`super::rules`]): the state behind it for the one before it. So a known text is
//! walked word by word, and new text is shaped once and read once. A layout keeps its text and
//! where its lines begin.
//!
//! What the characters up to a place don't say, such as a change of style or the level of a run,
//! is a mark ([`super::marks`]). Only paragraphs that have something of the kind have marks.

use std::ops::Range;

use super::marks::{self, Kind, Lay, Mark, units};
use super::rules::*;
use super::shaped::{is_break, is_space};
use super::tabs::TabStops;
use super::units::{
    self, ANY, Asked, JOINED, MID, ON, START, State, UNIT_ASCII, UNIT_NEGATIVE_ADVANCE,
    UNIT_PLAIN_HANG, UNIT_SINGLE_GRAPHEME, UNIT_SINGLE_SCRIPT, Units, unit_end,
};
use crate::face::dominant_baseline;
use crate::shape::{ShapedGlyph, is_default_ignorable, joins, own_shaper};
use crate::tables::base::Baseline;
use crate::unicode::props::{self, BidiClass, Place, Script};
use crate::unicode::segment::{BREAK, GRAPHEMES};

/// The walk's units in a pixel.
pub(super) const UNIT: f64 = 4_294_967_296.0;

/// The paragraph needs marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unmarked;

/// Why a line can't be walked as it was tried.
pub(super) enum Hard {
    Unmarked,
    /// Units on it hang together that weren't known to: it begins anew.
    Astray(u16),
}

/// A line: its bytes, what it starts from, and how far its content reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Break {
    /// Content width in the walk's units (including indent).
    pub width: i64,
    /// Trailing hanging whitespace width in the walk's units, or `i64::MIN` when full `Row` is required.
    pub hang: i64,
    pub start: u32,
    pub end: u32,
    /// Byte offset of the first line of this paragraph.
    pub para_start: u32,
    pub state: Node,
    pub then: Then,
    /// Where it ends below the first one's top, in pixels.
    pub bottom: f64,
}

/// What a line ends with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Then {
    /// The next one goes on with the paragraph.
    Soft,
    /// So it does, behind a character that ends the line.
    Hard,
    /// The next paragraph begins.
    Paragraph,
    /// The text ends.
    Nothing,
    /// No more lines may come: an ellipsis stands for the rest of the text ([`Rest`]).
    Cut,
}

/// Flag bit in [`Atom::end`] marking a break opportunity that requires shaping fallback if taken.
pub(super) const ATOM_UNSAFE: u32 = 0x8000_0000;

/// A compact breakable segment of a uniform-scale paragraph used for fast re-breaking.
#[derive(Clone, Copy, Debug)]
pub(super) struct Atom {
    /// Byte offset in the paragraph's text where this atom ends; bit 31 ([`ATOM_UNSAFE`]) marks an unsafe break.
    pub end: u32,
    /// Total advance in font units when continuing on the same line (including `kern` and `hang`).
    pub adv: i16,
    /// Trailing hanging space in font units (`0 <= hang <= adv`).
    pub hang: u16,
    /// Inter-atom kerning adjustment in font units from the previous atom; omitted if this atom starts a line.
    pub kern: i16,
    /// Restarted line-break state at `end`.
    pub node: Node,
}

/// Structure-of-Arrays breakable atom buffer for a uniform-scale paragraph, ready for
/// sub-linear prefix-sum line breaking in `RebreakCache`.
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub(super) struct SoaAtoms {
    /// Byte offset in the paragraph's text where each atom ends; bit 31 ([`ATOM_UNSAFE`]) marks an unsafe break.
    pub end: Vec<u32>,
    /// Cumulative advance in font units from paragraph start (`px[i] = sum_{j<=i} adv[j]`).
    pub px: Vec<i32>,
    /// Trailing hanging space in font units (`0 <= hang <= adv`, or `u16::MAX` when all-hang).
    pub hang: Vec<u16>,
    /// Inter-atom kerning adjustment in font units; allocated lazily only when `has_kern` is true.
    pub kern: Vec<i16>,
    /// Restarted line-break state at `end`, read only at the chosen line break.
    pub node: Vec<Node>,
    /// True when every atom advance is non-negative (`px` is monotonically non-decreasing).
    pub monotone: bool,
    /// True when at least one atom carries a non-zero inter-atom kerning adjustment.
    pub has_kern: bool,
    /// True when at least one atom carries non-zero trailing hanging space.
    pub has_hang: bool,
    /// Paragraph total content advance in font units (`px.last() - trailing hang`).
    pub total_content_fu: i32,
    /// Maximum single-atom advance in font units.
    pub max_atom_fu: i32,
}

#[allow(dead_code)]
impl SoaAtoms {
    /// Creates an empty collector. O(1).
    pub fn new() -> SoaAtoms {
        SoaAtoms {
            monotone: true,
            ..SoaAtoms::default()
        }
    }

    /// Number of collected atoms. O(1).
    pub fn len(&self) -> usize {
        self.end.len()
    }

    /// Whether no atoms are held. O(1).
    pub fn is_empty(&self) -> bool {
        self.end.is_empty()
    }

    /// Clears all arrays while retaining capacity. O(1).
    pub fn clear(&mut self) {
        self.end.clear();
        self.px.clear();
        self.hang.clear();
        self.kern.clear();
        self.node.clear();
        self.monotone = true;
        self.has_kern = false;
        self.has_hang = false;
        self.total_content_fu = 0;
        self.max_atom_fu = 0;
    }

    /// Truncates all arrays to `len`, recomputing aggregates when `0 < len < self.len()`.
    /// O(1) when `len == 0` or `len >= self.len()`, else O(len).
    pub fn truncate(&mut self, len: usize) {
        if len == 0 {
            self.clear();
            return;
        }
        if len >= self.end.len() {
            return;
        }
        self.end.truncate(len);
        self.px.truncate(len);
        self.hang.truncate(len);
        if !self.kern.is_empty() {
            self.kern.truncate(len);
        }
        self.node.truncate(len);
        self.monotone = true;
        self.has_kern = self.kern.iter().any(|&k| k != 0);
        if !self.has_kern {
            self.kern.clear();
        }
        self.has_hang = self.hang.iter().any(|&h| h != 0);
        self.total_content_fu = 0;
        self.max_atom_fu = 0;
        let mut prev_px = 0i32;
        for i in 0..len {
            let next_px = self.px[i];
            let adv = next_px.saturating_sub(prev_px);
            if adv < 0 {
                self.monotone = false;
            }
            if adv > self.max_atom_fu {
                self.max_atom_fu = adv;
            }
            if self.hang[i] != u16::MAX {
                self.total_content_fu = next_px.saturating_sub(i32::from(self.hang[i]));
            }
            prev_px = next_px;
        }
    }

    /// Captures the current length and aggregate flags for O(1) rollback via [`Self::restore`].
    /// O(1).
    pub fn snapshot(&self) -> SoaSnapshot {
        SoaSnapshot {
            len: self.end.len(),
            monotone: self.monotone,
            has_kern: self.has_kern,
            has_hang: self.has_hang,
            total_content_fu: self.total_content_fu,
            max_atom_fu: self.max_atom_fu,
        }
    }

    /// Restores arrays and aggregate flags to a prior [`Self::snapshot`]. O(1).
    pub fn restore(&mut self, snap: SoaSnapshot) {
        self.end.truncate(snap.len);
        self.px.truncate(snap.len);
        self.hang.truncate(snap.len);
        if snap.has_kern {
            self.kern.truncate(snap.len);
        } else {
            self.kern.clear();
        }
        self.node.truncate(snap.len);
        self.monotone = snap.monotone;
        self.has_kern = snap.has_kern;
        self.has_hang = snap.has_hang;
        self.total_content_fu = snap.total_content_fu;
        self.max_atom_fu = snap.max_atom_fu;
    }

    /// Appends one atom, updating cumulative prefix sum and aggregate flags. Returns `false` if
    /// the cumulative font-unit advance overflows `i32`. Leaves `total_content_fu` unchanged for
    /// all-hang atoms (`hang == u16::MAX`). O(1) amortised.
    pub fn push_atom(&mut self, end: u32, adv: i16, hang: u16, kern: i16, node: Node) -> bool {
        let prev_px = self.px.last().copied().unwrap_or(0);
        let Some(next_px) = prev_px.checked_add(i32::from(adv)) else {
            return false;
        };
        if adv < 0 {
            self.monotone = false;
        }
        if kern != 0 {
            if !self.has_kern {
                self.kern.resize(self.end.len(), 0);
                self.has_kern = true;
            }
            self.kern.push(kern);
        } else if self.has_kern {
            self.kern.push(0);
        }
        if hang != 0 {
            self.has_hang = true;
        }
        let adv_i32 = i32::from(adv);
        if adv_i32 > self.max_atom_fu {
            self.max_atom_fu = adv_i32;
        }
        if hang != u16::MAX {
            self.total_content_fu = next_px.saturating_sub(i32::from(hang));
        }
        self.end.push(end);
        self.px.push(next_px);
        self.hang.push(hang);
        self.node.push(node);
        true
    }
}

/// Saved state for O(1) rollback of [`SoaAtoms`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(super) struct SoaSnapshot {
    len: usize,
    monotone: bool,
    has_kern: bool,
    has_hang: bool,
    total_content_fu: i32,
    max_atom_fu: i32,
}

/// Sink receiving breakable atoms from [`Machine::atoms_of_once`].
trait AtomSink {
    fn push(&mut self, end: u32, adv: i16, hang: u16, kern: i16, node: Node) -> bool;
}

impl AtomSink for Vec<Atom> {
    #[inline(always)]
    fn push(&mut self, end: u32, adv: i16, hang: u16, kern: i16, node: Node) -> bool {
        Vec::push(
            self,
            Atom {
                end,
                adv,
                hang,
                kern,
                node,
            },
        );
        true
    }
}

impl AtomSink for SoaAtoms {
    #[inline(always)]
    fn push(&mut self, end: u32, adv: i16, hang: u16, kern: i16, node: Node) -> bool {
        self.push_atom(end, adv, hang, kern, node)
    }
}

/// What ends the last line that a text may have, if there is more.
#[derive(Clone, Debug)]
pub(super) struct Rest {
    pub lay: u16,
    /// In the order of the text, and how wide they are.
    pub glyphs: Vec<ShapedGlyph>,
    pub width: i64,
}

/// How many bytes of a run that comes out as a whole are shaped at first.
const CHUNK: usize = 256;
/// As many bytes may a unit have, and so many of such a run are read at once.
const LONG: usize = 256;
/// What stands so near to its end may come out otherwise if more of it is shaped.
const MARGIN: usize = 64;

/// How much of `text` is left without the white space, the separators and the hidden clusters at
/// its end. O(their bytes).
fn shown(text: &str) -> usize {
    let hangs = |its: char| {
        is_space(its, props::get(its))
            || is_break(Place::of(its))
            || is_default_ignorable(its.into())
    };
    cluster_from(text, text.trim_end_matches(hangs).len())
}

/// Where a cluster of `text` begins, at `at` or behind that. O(1) where plain, else O(bytes).
pub(super) fn cluster_from(text: &str, at: usize) -> usize {
    if at == 0 || at >= text.len() || marks::stands_apart(text, at) {
        return at.min(text.len());
    }
    let mut state = GRAPHEMES.start;
    let mut pos = 0;
    while pos < text.len() {
        let (place, next) = Place::read(text.as_bytes(), pos).expect("one");
        state = GRAPHEMES.step(state, Some(place.class()));
        if pos >= at && state.answers() & BREAK != 0 {
            return pos;
        }
        pos = next;
    }
    text.len()
}

/// Whether the run of `script` ends before the letter at `at`, whose state is `node`: a line does, or another
/// script begins. O(1).
fn turns(text: &str, at: usize, node: Node, script: Script) -> bool {
    let (place, _) = Place::read(text.as_bytes(), at).expect("one");
    let other = own_script(place).unwrap_or(node.script) != script;
    other && node.step(place, text[at..].chars().next().expect("one")).1 & INSIDE == 0
        || is_break(place)
}

/// A text as the walk reads it.
#[derive(Clone, Copy)]
pub(super) struct Road<'a> {
    pub text: &'a str,
    /// The first one at its start.
    pub marks: &'a [Mark],
    pub lays: &'a [Lay],
    pub tabs: &'a TabStops,
    /// How far in the first line of a paragraph begins.
    pub indent: i64,
    pub rest: Option<&'a Rest>,
}

/// The part of a road from one mark to the next.
#[derive(Clone, Copy)]
pub(super) struct Leg {
    /// The next mark, and where it stands or the text ends.
    pub mark: usize,
    pub until: usize,
    pub lay: u16,
    /// What was begun at the last one.
    pub kind: Kind,
}

impl Road<'_> {
    /// Where a line that begins at `start` is. O(log marks).
    pub(super) fn leg(&self, start: usize) -> Leg {
        let mark = self.marks.partition_point(|mark| mark.at as usize <= start);
        let last = self.marks[mark - 1];
        let kind = if last.at as usize == start {
            last.kind
        } else {
            Kind::Text
        };
        Leg {
            mark,
            until: self.until(mark),
            lay: last.lay,
            kind,
        }
    }

    fn until(&self, mark: usize) -> usize {
        self.marks
            .get(mark)
            .map_or(self.text.len(), |mark| mark.at as usize)
    }

    /// Whether the run at work ends with a leg.
    pub(super) fn hops(&self, leg: &Leg) -> bool {
        self.marks.get(leg.mark).is_none_or(|mark| !mark.within)
    }

    /// Where the run ends at the latest that `leg` is of. O(marks in it).
    fn run_until(&self, leg: &Leg) -> usize {
        let next = self.marks[leg.mark..].iter().find(|mark| !mark.within);
        next.map_or(self.text.len(), |mark| mark.at as usize)
    }

    /// Goes on behind the next mark.
    pub(super) fn pass(&self, leg: &mut Leg) {
        let mark = self.marks[leg.mark];
        *leg = Leg {
            mark: leg.mark + 1,
            until: self.until(leg.mark + 1),
            lay: mark.lay,
            kind: mark.kind,
        };
    }

    pub(super) fn lay(&self, leg: &Leg) -> &Lay {
        &self.lays[usize::from(leg.lay)]
    }

    /// How wide the box or the tab is that `leg` has, `x` from its line's start. What follows a tab, after its
    /// letter spacing, starts on the next stop.
    pub(super) fn width(&self, leg: &Leg, x: i64) -> i64 {
        match leg.kind {
            Kind::Text => 0,
            Kind::Box => self.lay(leg).width,
            Kind::Tab => {
                let next = self
                    .marks
                    .get(leg.mark)
                    .map_or(0, |mark| self.lays[usize::from(mark.lay)].half);
                self.tab(x) - self.lay(leg).half - next
            }
        }
    }

    /// How far the next tab stop is from `x`.
    pub(super) fn tab(&self, x: i64) -> i64 {
        units(self.tabs.advance(x as f64 / UNIT).into())
    }

    /// How far from its edge the line at `start` begins. O(1).
    pub(super) fn indent(&self, start: usize) -> i64 {
        let ended = |last: char| Place::of(last).class().bidi() == BidiClass::B;
        let begins = self.indent != 0 && self.text[..start].chars().next_back().is_none_or(ended);
        if begins { self.indent } else { 0 }
    }

    /// Whether letters stand apart in the paragraph that holds the byte `at`.
    pub(super) fn is_spaced(&self, at: usize) -> bool {
        self.lay(&self.leg(at)).way & way::SPACED != 0
    }

    /// Whether the paragraph that holds the byte `at` has marks of its own.
    pub(super) fn is_marked(&self, at: usize) -> bool {
        self.lay(&self.leg(at)).way & (way::MARKED | way::TURNED) != 0
    }

    /// The mark whose run holds the byte `at`.
    fn mark_at(&self, at: usize) -> &Mark {
        &self.marks[self.leg(at).mark - 1]
    }

    /// The level of the paragraph that holds the byte `at`.
    pub(super) fn base(&self, at: usize) -> u8 {
        self.mark_at(at).base
    }

    /// The level of what `leg` has.
    pub(super) fn level_of(&self, leg: &Leg) -> u8 {
        self.marks[leg.mark - 1].level
    }

    /// The unit behind the byte `last`, where one ends in `leg` that stands before what `right` says, and
    /// what it stands between itself: in its run, or in the next one of that voice, where the letters before
    /// it have no say in it, and its number if it is known. O(bytes up to its end).
    fn ahead(
        &self,
        units: &Units,
        leg: &mut Leg,
        voice: u16,
        last: usize,
        right: u8,
    ) -> Option<(Range<usize>, [u8; 2], Option<u32>)> {
        let (text, lay, script) = (self.text, leg.lay, units.script(voice));
        let turns = |at: usize| {
            let (place, _) = Place::read(text.as_bytes(), at).expect("one");
            is_break(place) || own_script(place).is_some_and(|its| its != script)
        };
        let mut start = last;
        let mut within = right == ON;
        // Letters that look at the next ones, or go round them, would do so at those of the next run,
        // unless a space (existing or inserted in `Units::learn`) isolates them.
        let has_space = self
            .lay(leg)
            .instance
            .as_ref()
            .is_some_and(|f| f.glyph(' ').is_some());
        let bound = units.is_bound(voice)
            || own_shaper(script, None) && !has_space && !text[..last].ends_with(' ');
        if right == JOINED || !within && bound {
            return None;
        }
        loop {
            if start == leg.until {
                within &= !self.hops(leg);
                if start == text.len() || !within && bound {
                    return None;
                }
                self.pass(leg);
                if leg.lay != lay {
                    start = leg.until;
                    continue;
                }
            }
            within &= !turns(start);
            if within {
                break;
            }
            if bound {
                return None;
            }
            // The run begins with the next letter of its script.
            while start < leg.until {
                let (place, next) = Place::read(text.as_bytes(), start)?;
                if own_script(place) == Some(script) {
                    break;
                }
                start = next;
            }
            if start < leg.until {
                // What goes on with a cluster would do so with that of the run before it.
                let (place, _) = Place::read(text.as_bytes(), start)?;
                let goes_on = place.properties().general_category.is_mark()
                    || clings(place, text[start..].chars().next()?);
                if goes_on || units.left(voice, text, start) != START {
                    return None;
                }
                break;
            }
        }
        let mut end = start;
        loop {
            // One that another script begins in is not asked for again.
            end = unit_end(text, end, leg.until)?;
            let ends = if end == leg.until {
                self.hops(leg)
            } else {
                turns(end)
            };
            let sides = [
                if within { MID } else { START },
                units.right(voice, text, end, ends),
            ];
            let known = units.find(voice, sides, &text[start..end]);
            let hangs =
                !ends && known.is_some_and(|nr| units.units[nr as usize].state == State::Open);
            if !hangs || end == leg.until || end - start > LONG {
                return Some((start..end, sides, known));
            }
        }
    }

    fn asked(&self, leg: &Leg, voice: u16) -> Asked<'_> {
        Asked {
            text: self.text,
            lay: self.lay(leg),
            voice,
        }
    }
}

/// Where a walk is, and how far from its line's start.
#[derive(Clone, Copy)]
pub(super) struct Walk {
    pub at: usize,
    pub x: i64,
    pub node: Node,
    pub leg: Leg,
    pub run: Option<Going>,
}

/// The run at work.
#[derive(Clone, Copy)]
pub(super) struct Going {
    pub voice: u16,
    /// What it was begun behind ([`Units::left`]), and where, on the line too.
    pub left: u8,
    pub from: usize,
    pub x: i64,
    /// The unit before the place, and where it begins.
    pub last: Option<(usize, u32)>,
    /// If it comes out as a whole.
    pub whole: Option<Whole>,
}

/// How a run came out: up to where it was shaped, whether it ends there, and which of its glyphs come next.
#[derive(Clone, Copy)]
pub(super) struct Whole {
    end: usize,
    ends: bool,
    base: usize,
    glyphs: [u32; 2],
    next: u32,
}

/// What stands on a line next.
pub(super) struct Piece {
    pub end: usize,
    /// If it is a unit.
    pub unit: Option<u32>,
    /// Its glyphs in the list of all, and what their clusters are counted from.
    pub glyphs: Range<usize>,
    pub base: usize,
    pub advance: i32,
    /// What it stands farther from the one before it ([`Units::sum`]).
    pub sums: [i32; 2],
    /// Whether what the rules say of its letters is known all together, or else is in
    /// [`Machine::letters`].
    pub known: bool,
    /// When `known` is true in `fit`: whether a line may end before this piece, and the state after it.
    breaks_before: bool,
    after: Node,
    /// Whether its run ends with it.
    ends: bool,
    /// Where what it was cut out of begins, on the line too, and behind what.
    origin: (usize, i64, u8),
}

/// A letter by the rules, and the state before it.
#[derive(Clone, Copy)]
struct Letter {
    at: usize,
    flags: u16,
    node: Node,
}

/// All that is known of fonts and words.
#[derive(Default)]
pub(crate) struct Machine {
    pub(super) units: Units,
    /// Those of the piece at work, and the state behind them.
    letters: Vec<Letter>,
    then: Option<Node>,
    /// Reusable buffer for [`super::draw::Part`]s during [`Machine::put`].
    pub(super) parts_scratch: Vec<super::draw::Part>,
}

/// Where a line may end.
#[derive(Clone, Copy)]
struct Stop {
    at: usize,
    node: Node,
    end: i64,
    /// Full line width including trailing hang in walk units, or `i64::MIN` when unknown.
    full: i64,
}

/// What a walk has found of its line's end.
struct Fit {
    limit: Option<i64>,
    /// How far the line reaches up to the white space at its end, where that begins, and where what it is
    /// shaped with does on the line.
    content: i64,
    white: usize,
    base: i64,
    best: Option<Stop>,
    held: Option<(Stop, i64)>,
}

impl Fit {
    /// Has the line end at `stop` if that fits, and says whether no place behind it can: what stands before
    /// it takes `least` as it comes out where the line goes on, which only grows.
    fn takes(&mut self, stop: Stop, least: i64) -> bool {
        let limit = *self.limit.get_or_insert(stop.end);
        if stop.end <= limit {
            // In no width between the line's own and this one does it end elsewhere.
            let prev_wider = self.best.is_some_and(|best| best.end > stop.end);
            let most = self.best.map_or(stop.end, |best| best.end.max(stop.end));
            let full = if prev_wider { i64::MIN } else { stop.full };
            self.best = Some(Stop {
                end: most,
                full,
                ..stop
            });
        }
        stop.end.min(least) > limit
    }
}

/// A break opportunity whose exact cut width needs shaping, deferred while advances are non-negative.
#[derive(Clone, Copy)]
struct Pending {
    at: usize,
    node: Node,
    leg: Leg,
    run: Going,
    begins: usize,
    origin_left: u8,
    from: i64,
    is_unit: bool,
    white: Option<(usize, i64, i64)>,
}

/// Where a walk over the letters of a piece is among its glyphs.
struct Pen {
    next: usize,
    x: i64,
}

impl Machine {
    pub(crate) fn new() -> Machine {
        Machine::default()
    }

    /// A walk at the start of a line. O(log marks).
    pub(super) fn walk(&self, road: &Road, start: usize, state: Node) -> Walk {
        let leg = road.leg(start);
        Walk {
            at: start,
            x: road.indent(start),
            node: state.marked(road.lay(&leg).way, false),
            leg,
            run: None,
        }
    }

    /// Goes on with the next leg. O(1).
    pub(super) fn hop(&self, road: &Road, walk: &mut Walk) {
        if road.hops(&walk.leg) {
            walk.run = None;
        }
        road.pass(&mut walk.leg);
        walk.node = walk
            .node
            .marked(road.lay(&walk.leg).way, road.marks[walk.leg.mark - 1].open);
    }

    /// The line from `start` on, and what the next one of its paragraph starts from. It ends at
    /// the last place where a line may end that fits, or else at the last cluster that
    /// does, or else at the first cluster. O(bytes of the line) plus shaping cost.
    pub(super) fn line(
        &mut self,
        road: &Road,
        para_start: u32,
        start: usize,
        state: Node,
        limit: i64,
    ) -> Result<(Break, Node), Unmarked> {
        // How far in it begins takes nothing from what takes no room.
        let limit = limit.max(road.indent(start));
        for (words, limit) in [(true, Some(limit)), (false, Some(limit)), (false, None)] {
            if let Some(found) =
                self.steady(|machine| machine.fit(road, para_start, start, state, limit, words))?
            {
                return Ok(found);
            }
        }
        unreachable!("the first cluster is a line")
    }

    /// Has `each` do its work, anew each time that units turn out to hang together which weren't known to.
    /// After a bounded restart cap, flips offending voices to whole-run shaping so progress is guaranteed.
    /// O(1) restarts per voice beyond the cap, plus cost of `each`.
    #[inline(always)]
    pub(super) fn steady<T>(
        &mut self,
        mut each: impl FnMut(&mut Machine) -> Result<T, Hard>,
    ) -> Result<T, Unmarked> {
        const MAX_RESTARTS: u32 = 32;
        self.units.rest();
        let mut rounds = 0u32;
        loop {
            match each(self) {
                Err(Hard::Astray(voice)) => {
                    rounds += 1;
                    if rounds >= MAX_RESTARTS {
                        self.units.make_whole(voice);
                    }
                }
                Err(Hard::Unmarked) => return Err(Unmarked),
                Ok(done) => return Ok(done),
            }
        }
    }

    /// The last line that the text of `road` may have, which begins at `start`: the clusters that fit
    /// with the ellipsis behind them, without the white space that they end with.
    pub(super) fn last_line(
        &mut self,
        road: &Road,
        para_start: u32,
        start: usize,
        state: Node,
        limit: i64,
    ) -> Result<Break, Unmarked> {
        let rest = road.rest.expect("an ellipsis");
        // However close its style sets it, it leaves the text no more room.
        let more = (rest.width + 2 * road.lays[usize::from(rest.lay)].half).max(0);
        let room = Some(limit.max(road.indent(start)).saturating_sub(more));
        let found =
            self.steady(|machine| machine.fit(road, para_start, start, state, room, false))?;
        let whole = found.map_or(start, |found| found.0.end as usize);
        let end = start + shown(&road.text[start..whole]);
        let width = match found.filter(|_| end > start) {
            Some((line, _)) => line.width + more,
            None => road.indent(start) + rest.width,
        };
        Ok(Break {
            width: width.max(0),
            hang: i64::MIN,
            start: start as u32,
            end: end as u32,
            para_start,
            state,
            then: Then::Cut,
            bottom: 0.0,
        })
    }

    /// The line from `start` on that ends at the last place whose content fits into
    /// `limit`, if any does: by default into the first one's. The places are those where
    /// a line may end between `words`, or else each cluster.
    fn fit(
        &mut self,
        road: &Road,
        para_start: u32,
        start: usize,
        state: Node,
        limit: Option<i64>,
        words: bool,
    ) -> Result<Option<(Break, Node)>, Hard> {
        let text = road.text;
        let mut walk = self.walk(road, start, state);
        let mut fit = Fit {
            limit,
            content: walk.x,
            white: start,
            base: walk.x,
            best: None,
            held: None,
        };
        let mut pending: Vec<Pending> = Vec::new();
        let mut monotone = true;
        let base_level = road.base(start);
        let mut plain_hang = words
            && road.indent(start) >= 0
            && walk.leg.kind == Kind::Text
            && road.level_of(&walk.leg) == base_level
            && road.lay(&walk.leg).way & (way::SPACED | way::MUTE) == 0;
        // Half the letter spacing before the leg, and where that begins.
        let mut near = (start, 0);
        let slack = 4 * units(road.lay(&walk.leg).size.into());
        let mk_line = |stop: &Stop, end: usize, then: Then, plain_hang: bool| {
            let hang =
                if plain_hang && stop.full != i64::MIN && stop.end >= 0 && stop.full >= stop.end {
                    stop.full - stop.end
                } else {
                    i64::MIN
                };
            Break {
                width: stop.end.max(0),
                hang,
                start: start as u32,
                end: end as u32,
                para_start,
                state,
                then,
                bottom: 0.0,
            }
        };
        let mut reshapes = 0u32;
        'line: loop {
            let ends = walk.at == text.len();
            if walk.at == walk.leg.until && (!ends || walk.leg.kind != Kind::Text) {
                if walk.leg.kind != Kind::Text {
                    plain_hang = false;
                }
                walk.x += road.width(&walk.leg, walk.x);
                near = (walk.at, road.lay(&walk.leg).half);
                walk.leg.kind = Kind::Text;
                if !ends {
                    self.hop(road, &mut walk);
                    if walk.leg.kind != Kind::Text
                        || road.level_of(&walk.leg) != base_level
                        || road.lay(&walk.leg).way & (way::SPACED | way::MUTE) != 0
                    {
                        plain_hang = false;
                    }
                }
                continue;
            }
            if words
                && walk.node.way & (way::SPACED | way::MUTE) == 0
                && walk.node.way & (way::MARKED | way::MIXED) != way::MIXED
                && walk.at < walk.leg.until
                && text.as_bytes()[walk.at] >= 0xE3
            {
                let run = self.run(road, &walk);
                if run.whole.is_none()
                    && (run.last.is_some() || run.left <= START)
                    && let Some(singles) = self.units.singles(run.voice)
                {
                    let scale = road.lay(&walk.leg).scale;
                    let until = walk.leg.until;
                    let bytes = text.as_bytes();
                    let mut tail_second = self.units.tail_second(run.voice);
                    let mut cur_run = run;
                    let mut prev_tail = run.last.is_some_and(|(_, last)| {
                        self.units.units[last as usize].tail != crate::shape::Tail::None
                    });
                    let mut stepped = false;
                    let mut broke = false;
                    let mask = singles.len() - 1;
                    let lookup = |pos: usize| -> Option<(units::Single, usize)> {
                        if pos >= until || bytes[pos] < 0xE3 {
                            return None;
                        }
                        let (code, next_at) = units::read_char(bytes, pos);
                        let s = units::lookup_single(singles, mask, code)?;
                        Some((s, next_at))
                    };
                    let mut cur = lookup(walk.at);
                    while let Some((single, next_at)) = cur {
                        let s_voice = single.voice & units::SINGLE_VOICE_MASK;
                        let is_common = single.voice & units::SINGLE_COMMON != 0;
                        let same_voice = s_voice == cur_run.voice;
                        if is_common && !same_voice {
                            break;
                        }
                        let sum_add = if same_voice && prev_tail {
                            let Some((_, prev_unit)) = cur_run.last else {
                                break;
                            };
                            if self
                                .units
                                .single_tail_safe(tail_second, prev_unit, single.glyph)
                            {
                                0
                            } else if let Some([own, next_s]) =
                                self.units.sum(prev_unit, single.unit)
                            {
                                own + next_s
                            } else {
                                break;
                            }
                        } else {
                            0
                        };
                        let next = lookup(next_at);
                        if next.is_none() && next_at < until {
                            let (ncode, _) = units::read_char(bytes, next_at);
                            let nch = char::from_u32(ncode).expect("utf-8");
                            if clings(Place::of(nch), nch) {
                                break;
                            }
                        }
                        let own = (!is_common).then(|| self.units.script(s_voice));
                        let (after, flags) = walk.node.step_plain(single.class, own);
                        if flags & HELD != 0
                            && let Some((stop, least)) = fit.held.take()
                        {
                            if fit.takes(stop, least) {
                                broke = true;
                                break;
                            }
                        }
                        if flags & (OPPORTUNITY | HOLD) != 0 && walk.at > start {
                            if limit.is_none()
                                && fit
                                    .best
                                    .is_some_and(|best| shown(&text[best.at..walk.at]) > 0)
                            {
                                broke = true;
                                break;
                            }
                            let end = if flags & AFTER != 0 {
                                fit.content
                            } else {
                                walk.x
                            };
                            let full = if plain_hang { walk.x } else { i64::MIN };
                            let stop = Stop {
                                at: walk.at,
                                node: walk.node,
                                end,
                                full,
                            };
                            if flags & HOLD != 0 {
                                fit.held = Some((stop, end));
                            } else if fit.takes(stop, end) {
                                broke = true;
                                break;
                            }
                        }
                        if !same_voice {
                            cur_run = Going {
                                voice: s_voice,
                                left: START,
                                from: walk.at,
                                x: walk.x,
                                last: None,
                                whole: None,
                            };
                            tail_second = self.units.tail_second(s_voice);
                        }
                        cur_run.last = Some((walk.at, single.unit));
                        prev_tail = single.voice & units::SINGLE_TAIL != 0;
                        stepped = true;
                        let adv = i32::from(single.advance).saturating_add(sum_add);
                        if adv < 0 {
                            plain_hang = false;
                        }
                        walk.x = walk.x.saturating_add(i64::from(adv).saturating_mul(scale));
                        walk.node = after;
                        walk.at = next_at;
                        cur = next;
                    }
                    if stepped {
                        walk.run = Some(cur_run);
                    }
                    if broke {
                        break 'line;
                    }
                    if stepped {
                        continue;
                    }
                }
            }
            let piece = self.piece(road, &mut walk, None, words)?;
            let scale = road.lay(&walk.leg).scale;
            if piece.known {
                let unit = &self.units.units[piece.unit.expect("a unit") as usize];
                if piece.breaks_before && walk.at > start {
                    let end = if walk.node.hangs() {
                        fit.content
                    } else {
                        walk.x
                    };
                    if fit.limit.is_some_and(|limit| end > limit) {
                        break 'line;
                    }
                    let full = if plain_hang { walk.x } else { i64::MIN };
                    fit.best = Some(Stop {
                        at: walk.at,
                        node: walk.node,
                        end,
                        full,
                    });
                    pending.clear();
                }
                let [own, next] = piece.sums;
                let sum_add = own.saturating_add(next);
                if sum_add < 0
                    || unit.advance < 0
                    || (unit.content != i32::MIN && unit.content > unit.advance)
                    || unit.flags & UNIT_PLAIN_HANG == 0
                {
                    plain_hang = false;
                }
                let from = walk
                    .x
                    .saturating_add(i64::from(sum_add).saturating_mul(scale));
                if unit.content != i32::MIN {
                    fit.content =
                        from.saturating_add(i64::from(unit.content).saturating_mul(scale));
                }
                walk.x = from.saturating_add(i64::from(unit.advance).saturating_mul(scale));
                walk.node = piece.after;
                self.step(&mut walk, &piece);
                continue;
            }
            // The place of the piece without what the one before it adds, and with it.
            let bare = walk.x;
            let piece_sum = piece.sums[0].saturating_add(piece.sums[1]);
            let mut from = bare.saturating_add(i64::from(piece_sum).saturating_mul(scale));
            if piece_sum < 0
                || piece.advance < 0
                || !text.as_bytes()[walk.at..piece.end].is_ascii()
                    && text[walk.at..piece.end].chars().any(|c| {
                        let p = Place::of(c).properties();
                        (p.default_ignorable && is_default_ignorable(u32::from(c)))
                            || (is_space(c, p) && c != ' ')
                    })
            {
                plain_hang = false;
            }
            if !words && monotone {
                if road.lay(&walk.leg).half < 0
                    || piece.sums[0] + piece.sums[1] < 0
                    || self.units.glyphs[piece.glyphs.clone()]
                        .iter()
                        .any(|&g| self.units.glyph_advance(g) < 0)
                {
                    monotone = false;
                }
            }
            let mut pen = Pen {
                next: piece.glyphs.start,
                x: 0,
            };
            let mut content = fit.content;
            for nr in 0..self.letters.len() {
                let Letter { at, flags, node } = self.letters[nr];
                if flags & HELD != 0
                    && let Some((stop, least)) = fit.held.take()
                {
                    if fit.takes(stop, least) {
                        break 'line;
                    }
                    pending.clear();
                }
                let may = match words {
                    true => flags & (OPPORTUNITY | HOLD) != 0,
                    false => flags & INSIDE == 0,
                };
                if flags & ENDS != 0 || may && at > start {
                    if limit.is_none() && fit.best.is_some_and(|best| shown(&text[best.at..at]) > 0)
                    {
                        // Behind the first cluster goes only what hangs or isn't seen.
                        break 'line;
                    }
                    let first = at == piece.origin.0 && at == walk.at;
                    let white = (flags & AFTER != 0).then_some((fit.white, fit.base, content));
                    let defer =
                        monotone && !words && !first && flags & ENDS == 0 && fit.limit.is_some();
                    let exact = if first {
                        Some(if flags & AFTER != 0 { content } else { bare })
                    } else {
                        self.safe_reach(road, &walk, &piece, &mut pen, from, at, white)
                    };
                    let least = match flags & AFTER {
                        _ if first => exact.unwrap(),
                        0 => from.saturating_add(pen.x.saturating_mul(scale)),
                        _ => content,
                    };
                    if let (None, true) = (exact, defer)
                        && fit.limit.is_some_and(|lim| least <= lim)
                    {
                        plain_hang = false;
                        pending.push(Pending {
                            at,
                            node,
                            leg: walk.leg,
                            run: walk.run.expect("a run"),
                            begins: piece.origin.0,
                            origin_left: piece.origin.2,
                            from,
                            is_unit: piece.unit.is_some(),
                            white,
                        });
                    } else {
                        let (end, full) = match exact {
                            Some(end) => {
                                let full = if plain_hang {
                                    if first {
                                        bare
                                    } else {
                                        from.saturating_add(pen.x.saturating_mul(scale))
                                    }
                                } else {
                                    i64::MIN
                                };
                                (end, full)
                            }
                            None => {
                                plain_hang = false;
                                (
                                    self.unsafe_reach(
                                        road,
                                        &walk.leg,
                                        walk.run.expect("a run"),
                                        piece.origin.0,
                                        piece.origin.2,
                                        from,
                                        piece.unit.is_some(),
                                        at,
                                        white,
                                        &mut reshapes,
                                    )?,
                                    i64::MIN,
                                )
                            }
                        };
                        let stop = Stop {
                            at,
                            node,
                            end,
                            full,
                        };
                        if words && flags & (HOLD | ENDS) == HOLD {
                            fit.held = Some((stop, least));
                        } else if fit.takes(stop, least) {
                            break 'line;
                        } else {
                            if fit.limit.is_some_and(|lim| end <= lim) {
                                pending.clear();
                            }
                            if flags & ENDS != 0 {
                                let (end, then) = match text[at..].chars().next() {
                                    None => (at, Then::Nothing),
                                    Some(its) => {
                                        let end = at
                                            + if text[at..].starts_with("\r\n") {
                                                2
                                            } else {
                                                its.len_utf8()
                                            };
                                        let ends = Place::of(its).class().bidi() == BidiClass::B;
                                        (end, if ends { Then::Paragraph } else { Then::Hard })
                                    }
                                };
                                return Ok(Some((
                                    mk_line(&stop, end, then, plain_hang),
                                    self.then.unwrap_or(node).restart(),
                                )));
                            }
                        }
                    }
                }
                if flags & HANGS != 0 {
                    pen.pass(&self.units, &piece, at);
                    content = from.saturating_add(pen.x.saturating_mul(scale));
                    (fit.white, fit.base) = (
                        at,
                        walk.run
                            .filter(|run| run.whole.is_some())
                            .map_or(from, |run| run.x),
                    );
                }
                if flags & GAP != 0 {
                    plain_hang = false;
                    // A cluster that shows and is before it in its leg has as much as it.
                    let own = road.lay(&walk.leg).half;
                    let first = near.1 != own
                        && flags & INSIDE == 0
                        && text[near.0..at]
                            .chars()
                            .all(|its| is_default_ignorable(its.into()));
                    let gap = own.saturating_add(if first { near.1 } else { own });
                    from = from.saturating_add(gap);
                    walk.run
                        .iter_mut()
                        .for_each(|run| run.x = run.x.saturating_add(gap));
                }
            }
            fit.content = content;
            walk.x = from.saturating_add(i64::from(piece.advance).saturating_mul(scale));
            walk.node = self.then.expect("a state");
            self.step(&mut walk, &piece);
            // White space beyond the limit hangs. Other text there ends the walk, and need not be read up
            // to the next place where it may break.
            if piece.unit.is_none()
                && !walk.node.hangs()
                && fit
                    .limit
                    .is_some_and(|limit| walk.x > limit.saturating_add(slack))
            {
                break;
            }
        }
        if let Some(lim) = fit.limit {
            for cand in pending.into_iter().rev() {
                let end = self.unsafe_reach(
                    road,
                    &cand.leg,
                    cand.run,
                    cand.begins,
                    cand.origin_left,
                    cand.from,
                    cand.is_unit,
                    cand.at,
                    cand.white,
                    &mut reshapes,
                )?;
                if end <= lim {
                    let most = fit.best.map_or(end, |best| best.end.max(end));
                    fit.best = Some(Stop {
                        at: cand.at,
                        node: cand.node,
                        end: most,
                        full: i64::MIN,
                    });
                    break;
                }
            }
        }
        Ok(fit.best.map(|stop| {
            (
                mk_line(&stop, stop.at, Then::Soft, plain_hang),
                stop.node.restart(),
            )
        }))
    }

    /// The state behind `piece`.
    #[inline(always)]
    pub(super) fn behind(&self, piece: &Piece) -> Node {
        match piece.known {
            true => piece.after,
            false => self.then.expect("a state"),
        }
    }

    /// Goes on behind `piece`.
    #[inline(always)]
    pub(super) fn step(&self, walk: &mut Walk, piece: &Piece) {
        if let Some(run) = &mut walk.run {
            run.last = piece.unit.map(|unit| (walk.at, unit));
            if let Some(whole) = &mut run.whole {
                whole.next = piece.glyphs.end as u32;
            }
        }
        if piece.ends {
            walk.run = None;
        }
        walk.at = piece.end;
    }

    /// How far the line reaches if it ends at `at` in `piece`, when cutting there is safe.
    /// `None` if cutting there needs shaping. O(1) amortised per glyph.
    #[allow(clippy::too_many_arguments)]
    fn safe_reach(
        &self,
        road: &Road,
        walk: &Walk,
        piece: &Piece,
        pen: &mut Pen,
        from: i64,
        at: usize,
        white: Option<(usize, i64, i64)>,
    ) -> Option<i64> {
        let scale = road.lay(&walk.leg).scale;
        pen.pass(&self.units, piece, at);
        let next = self.units.glyphs[..]
            .get(pen.next)
            .filter(|_| pen.next < piece.glyphs.end);
        let safe = walk.run.is_none()
            || at == piece.end && piece.unit.is_some()
            || next.is_some_and(|&next| self.units.glyph_is_safe(next, at - piece.base));
        let begins = piece.origin.0;
        match white {
            Some((white, _, content)) if safe || white < begins => Some(content),
            None if safe => Some(from.saturating_add(pen.x.saturating_mul(scale))),
            _ => None,
        }
    }

    /// How far the line reaches if it ends at an unsafe cut `at` by shaping `begins..at`.
    /// Falls back to whole-run shaping once `reshapes` reaches the cap to avoid `learn` thrashing.
    /// O(bytes shaped).
    #[allow(clippy::too_many_arguments)]
    fn unsafe_reach(
        &mut self,
        road: &Road,
        leg: &Leg,
        run: Going,
        begins: usize,
        origin_left: u8,
        from: i64,
        is_unit: bool,
        at: usize,
        white: Option<(usize, i64, i64)>,
        reshapes: &mut u32,
    ) -> Result<i64, Hard> {
        const MAX_UNIT_RESHAPES: u32 = 64;
        *reshapes = reshapes.saturating_add(1);
        let force_whole = !is_unit || *reshapes >= MAX_UNIT_RESHAPES;
        let scale = road.lay(leg).scale;
        let (base, glyphs) = self.part(road, leg, run, begins..at, origin_left, force_whole)?;
        let own = self.units.glyphs[glyphs[0] as usize..glyphs[1] as usize].iter();
        // Letter spacing moves the piece on, and what it was cut out of with it.
        let here = || if is_unit { from } else { run.x };
        let (until, start) = white.map_or_else(|| (at, here()), |white| (white.0, white.1));
        let sum: i64 = own
            .take_while(|&&glyph| self.units.glyph_cluster(glyph) < until - base)
            .fold(0i64, |acc, &glyph| {
                acc.saturating_add(i64::from(self.units.glyph_advance(glyph)))
            });
        Ok(start.saturating_add(sum.saturating_mul(scale)))
    }

    /// Opens the unit before `run`'s current place, or falls back to whole runs for its voice if
    /// there is none, so that restarting a line always makes progress. O(1).
    fn astray(&mut self, run: Going) {
        if let Some((_, last)) = run.last
            && !self.units.is_whole(run.voice)
        {
            self.units.open(last);
        } else {
            self.units.make_whole(run.voice);
        }
    }

    /// The bytes `range` in `run`'s voice as a run whose line ends there. O(range) plus shaping cost.
    fn part(
        &mut self,
        road: &Road,
        leg: &Leg,
        run: Going,
        range: Range<usize>,
        left: u8,
        whole: bool,
    ) -> Result<(usize, [u32; 2]), Hard> {
        let voice = run.voice;
        let asked = road.asked(leg, voice);
        let sides = [left, self.units.right(voice, road.text, range.end, true)];
        if whole || self.units.is_whole(voice) {
            return Ok(self.units.part_of(&asked, range, sides));
        }
        let own = &road.text[range.clone()];
        let known = |units: &Units| {
            units
                .find(voice, sides, own)
                .filter(|&nr| units.units[nr as usize].state == State::Shaped)
        };
        if known(&self.units).is_none()
            && !self
                .units
                .learn(&asked, None, range.clone(), sides, |_, _, _| None)
        {
            self.astray(run);
            return Err(Hard::Astray(run.voice));
        }
        let Some(nr) = known(&self.units) else {
            self.astray(run);
            return Err(Hard::Astray(run.voice));
        };
        Ok((range.start, self.units.units[nr as usize].glyphs))
    }

    /// What stands at `walk` in its leg, or on its line up to `stop` if that is known and is to be drawn. A
    /// run is begun if one begins there. If `words` are at work, what the rules say of its letters may be known
    /// all together, and else is in [`Machine::letters`]. O(bytes of the piece) plus shaping cost.
    #[inline(always)]
    pub(super) fn piece(
        &mut self,
        road: &Road,
        walk: &mut Walk,
        stop: Option<usize>,
        words: bool,
    ) -> Result<Piece, Hard> {
        let until = walk.leg.until.min(stop.unwrap_or(usize::MAX));
        let known = match (words, stop) {
            (true, Some(stop)) => self.known_for_draw(road, walk, until, stop),
            (true, None) => self.known(road, walk, until),
            _ => None,
        };
        known.map_or_else(|| self.piece_by_letters(road, walk, stop, words), Ok)
    }

    /// The unit at `walk` for drawing, without checking UAX #14 line-break state. O(its bytes).
    #[inline(always)]
    fn known_for_draw(
        &mut self,
        road: &Road,
        walk: &mut Walk,
        until: usize,
        stop: usize,
    ) -> Option<Piece> {
        let at = walk.at;
        if at == until
            || walk.node.way & way::MUTE != 0
            || walk.node.way & (way::MARKED | way::MIXED) == way::MIXED
        {
            return None;
        }
        let b0 = road.text.as_bytes()[at];
        if !(0x20..=0x7e).contains(&b0) {
            let (place, _) = Place::read(road.text.as_bytes(), at)?;
            if is_break(place) {
                return None;
            }
        }
        let run = self.run(road, walk);
        if run.whole.is_some() {
            return None;
        }
        let end = unit_end(road.text, at, until)?;
        let left = if run.last.is_some() { MID } else { run.left };
        let all = end == stop || end == walk.leg.until && road.hops(&walk.leg);
        let right = if all {
            self.units.right(run.voice, road.text, end, true)
        } else if end == until && joins(self.units.script(run.voice)) {
            return None;
        } else {
            ANY
        };
        let nr = self
            .units
            .find(run.voice, [left, right], &road.text[at..end])?;
        let unit = &self.units.units[nr as usize];
        if unit.state != State::Shaped
            || unit.flags & UNIT_SINGLE_SCRIPT == 0
            || unit.before.way != walk.node.way
        {
            return None;
        }
        let sums = run
            .last
            .map_or(Some([0; 2]), |(_, last)| self.units.sum(last, nr))?;
        walk.run = Some(run);
        let glyphs = unit.glyphs[0] as usize..unit.glyphs[1] as usize;
        Some(Piece {
            end,
            unit: Some(nr),
            glyphs,
            base: at,
            advance: unit.advance,
            sums,
            known: true,
            breaks_before: false,
            after: unit.after,
            ends: false,
            origin: (at, walk.x, left),
        })
    }

    /// The unit at `walk` if all of it is known. O(its bytes).
    #[inline(always)]
    fn known(&mut self, road: &Road, walk: &mut Walk, until: usize) -> Option<Piece> {
        let at = walk.at;
        if at == until
            || walk.node.way & way::MUTE != 0
            || walk.node.way & (way::MARKED | way::MIXED) == way::MIXED
        {
            return None;
        }
        let run = self.run(road, walk);
        let end = unit_end(road.text, at, until)?;
        let left = if run.last.is_some() { MID } else { run.left };
        let nr = self
            .units
            .find(run.voice, [left, ANY], &road.text[at..end])?;
        let unit = &self.units.units[nr as usize];
        // What a run that ends there is before may join it.
        let ends = end == until && joins(self.units.script(run.voice));
        if run.whole.is_some()
            || unit.state != State::Shaped
            || unit.before.way != walk.node.way
            || ends
        {
            return None;
        }
        let (breaks_before, after) = if let Some(breaks) = unit.plain
            && unit.before.agrees(walk.node)
        {
            (breaks, unit.after)
        } else if unit.flags & UNIT_SINGLE_SCRIPT != 0 {
            let (code, next_at) = units::read_char(road.text.as_bytes(), at);
            let ch = char::from_u32(code).expect("utf-8");
            let place = Place::of(ch);
            let (n1, f1) = walk.node.step(place, ch);
            if f1 & !(OPPORTUNITY | AFTER) != 0 || n1.hangs() {
                return None;
            }
            if next_at == end {
                // Single-character unit: stepping the first char gives the exact state after it.
                let lay = road.lay(&walk.leg);
                let mixed = || dominant_baseline(place.properties().script) != Baseline::Alphabetic;
                let lacks = |its: char| {
                    lay.instance
                        .as_ref()
                        .is_some_and(|instance| instance.glyph(its).is_none())
                };
                if walk.node.needs(place, ch, mixed, lacks) || unit.content != i32::MIN {
                    return None;
                }
                (f1 & OPPORTUNITY != 0, n1)
            } else if unit.plain.is_some() && n1.agrees(unit.after_first) {
                (f1 & OPPORTUNITY != 0, unit.after)
            } else {
                return None;
            }
        } else {
            return None;
        };
        let sums = run
            .last
            .map_or(Some([0; 2]), |(_, last)| self.units.sum(last, nr))?;
        walk.run = Some(run);
        let glyphs = unit.glyphs[0] as usize..unit.glyphs[1] as usize;
        Some(Piece {
            end,
            unit: Some(nr),
            glyphs,
            base: at,
            advance: unit.advance,
            sums,
            known: true,
            breaks_before,
            after,
            ends: false,
            origin: (at, walk.x, left),
        })
    }

    /// The run of the letter at `walk`: the one at work, unless another script begins there. O(voices).
    #[inline(always)]
    pub(super) fn run(&mut self, road: &Road, walk: &Walk) -> Going {
        let (place, _) = Place::read(road.text.as_bytes(), walk.at).expect("one");
        let script = own_script(place).unwrap_or(walk.node.script);
        match walk.run {
            Some(run) if run.whole.is_some() || self.units.script(run.voice) == script => run,
            _ => {
                let voice = self.units.voice(road.lay(&walk.leg), script);
                Going {
                    voice,
                    left: self.units.left(voice, road.text, walk.at),
                    from: walk.at,
                    x: walk.x,
                    last: None,
                    whole: None,
                }
            }
        }
    }

    /// Reads letters of a run of `script` from `end` on behind those that were read, up to `until`, or up to
    /// where it ends, and says whether it does. O(bytes).
    fn read(
        &mut self,
        road: &Road,
        leg: &Leg,
        script: Option<Script>,
        end: &mut usize,
        node: &mut Node,
        until: usize,
    ) -> Result<bool, Hard> {
        let lay = road.lay(leg);
        while *end < until {
            let (place, next) = Place::read(road.text.as_bytes(), *end).expect("one");
            let character = road.text[*end..].chars().next().expect("one");
            let (after, flags) = node.step(place, character);
            let mixed = || dominant_baseline(place.properties().script) != Baseline::Alphabetic;
            let lacks = |its: char| {
                lay.instance
                    .as_ref()
                    .is_some_and(|instance| instance.glyph(its).is_none())
            };
            if flags & ENDS == 0 && node.needs(place, character, mixed, lacks) {
                return Err(Hard::Unmarked);
            }
            let other =
                script.is_some_and(|script| own_script(place).unwrap_or(node.script) != script);
            if flags & ENDS != 0 || other && flags & INSIDE == 0 && !self.letters.is_empty() {
                return Ok(true);
            }
            self.letters.push(Letter {
                at: *end,
                flags,
                node: *node,
            });
            (*node, *end) = (after, next);
        }
        Ok(*end < leg.until && script.is_some_and(|script| turns(road.text, *end, *node, script)))
    }

    #[inline(never)]
    fn piece_by_letters(
        &mut self,
        road: &Road,
        walk: &mut Walk,
        stop: Option<usize>,
        words: bool,
    ) -> Result<Piece, Hard> {
        let (text, at, leg) = (road.text, walk.at, walk.leg);
        let until = leg.until.min(stop.unwrap_or(usize::MAX));
        self.letters.clear();
        let mut node = walk.node;
        self.then = Some(node);
        let nothing = Piece {
            end: at,
            unit: None,
            glyphs: 0..0,
            base: at,
            advance: 0,
            sums: [0; 2],
            known: false,
            breaks_before: false,
            after: node,
            ends: true,
            origin: (at, walk.x, 0),
        };
        let Some((place, _)) = Place::read(text.as_bytes(), at) else {
            self.letters.push(Letter {
                at,
                flags: node.end(),
                node,
            });
            return Ok(nothing);
        };
        if is_break(place) {
            let (after, flags) = node.step(place, '\n');
            self.letters.push(Letter { at, flags, node });
            self.then = Some(after);
            return Ok(nothing);
        }
        let mut end = at;
        if node.way & way::MUTE != 0 {
            self.read(road, &leg, None, &mut end, &mut node, until)?;
            self.then = Some(node);
            return Ok(Piece { end, ..nothing });
        }
        let run = self.run(road, walk);
        walk.run = Some(run);
        let voice = run.voice;
        let script = Some(self.units.script(voice));
        let asked = road.asked(&leg, voice);
        let left = if run.last.is_some() { MID } else { run.left };
        // Whether the run ends where the leg or the line does.
        let hops = stop == Some(until) || road.hops(&leg);
        let mut ends = false;
        while run.whole.is_none() && !self.units.is_whole(voice) && !ends {
            let Some(found) = unit_end(text, end, until).filter(|_| end - at <= LONG) else {
                break;
            };
            ends = self.read(road, &leg, script, &mut end, &mut node, found)?;
            let all = ends || end == until && hops;
            let sides = [left, self.units.right(voice, text, end, all)];
            let own = &text[at..end];
            // If it is known, and how far it stands from the one before it.
            let known = |units: &Units| {
                let nr = units.find(voice, sides, own)?;
                let sums = run
                    .last
                    .map_or(Some([0; 2]), |(_, last)| units.sum(last, nr));
                match units.units[nr as usize].state {
                    State::Shaped => sums.map(|sums| Some((nr, sums))),
                    _ => Some(None),
                }
            };
            let mut found = known(&self.units);
            if found.is_none()
                && end == until
                && until < leg.until
                && let Some(cut) = self.cut(road, walk, voice, left)
            {
                // It is as wide in the unit that goes on there.
                self.then = Some(node);
                return Ok(cut);
            }
            if found.is_none() {
                let before = run.last.map(|(from, unit)| {
                    (from, unit, if from == run.from { run.left } else { MID })
                });
                let mut leg = leg;
                let ahead = |units: &Units, last: usize, right: u8| {
                    road.ahead(units, &mut leg, voice, last, right)
                };
                if !self.units.learn(&asked, before, at..end, sides, ahead) {
                    self.astray(run);
                    return Err(Hard::Astray(run.voice));
                }
                // If it isn't known now, the one before it goes on with it.
                found = Some(known(&self.units).ok_or(Hard::Astray(run.voice))?);
            }
            if let Some(Some((nr, sums))) = found {
                self.then = Some(node);
                let known = self.sum_up(walk.node, node, at, nr) && words;
                let its = &self.units.units[nr as usize];
                let glyphs = its.glyphs[0] as usize..its.glyphs[1] as usize;
                return Ok(Piece {
                    end,
                    unit: Some(nr),
                    glyphs,
                    base: at,
                    advance: its.advance,
                    sums,
                    known,
                    breaks_before: its.plain == Some(true),
                    after: its.after,
                    ends,
                    origin: (at, walk.x, left),
                });
            }
            // It goes on with the next one.
            if end == until {
                break;
            }
        }
        // It is of a run that comes out as a whole, from here on or from before.
        const WHOLE_FIRST: usize = 160;
        let step = run.whole.map_or(WHOLE_FIRST - MARGIN, |its| {
            (its.end - its.base).clamp(WHOLE_FIRST, CHUNK) - MARGIN
        });
        let window = until.min(floor_char_boundary(text, end + step));
        if !ends {
            ends = self.read(road, &leg, script, &mut end, &mut node, window)?;
        }
        let run = walk.run.as_mut().expect("a run");
        if run.whole.is_none() {
            (run.from, run.x, run.left) = (at, walk.x, left);
        }
        let until = road.run_until(&leg).min(stop.unwrap_or(usize::MAX));
        while run
            .whole
            .is_none_or(|its| !its.ends && its.end < end + MARGIN)
        {
            let from = run.from;
            let size = run.whole.map_or(WHOLE_FIRST, |its| {
                (2 * (its.end - from)).max(end + MARGIN - from)
            });
            let most = if stop.is_some() {
                until
            } else {
                until.min(ceil_char_boundary(text, from + size))
            };
            // What the line before was cut out of may go on far enough.
            let covered = self.units.covered(&asked, from).filter(|&end| {
                stop.is_none()
                    && run.whole.is_none()
                    && end <= most
                    && end - from >= WHOLE_FIRST / 2
            });
            let (last, ends) = self.units.run_end(
                voice,
                text,
                covered.unwrap_or(from)..covered.unwrap_or(most),
                until,
            );
            let sides = [run.left, self.units.right(voice, text, last, ends)];
            let (base, glyphs) = self.units.part_of(&asked, from..last, sides);
            let mut whole = Whole {
                end: last,
                ends,
                base,
                glyphs,
                next: glyphs[0],
            };
            walk.x = run.x;
            while let Some(&glyph) = self.units.glyphs[..glyphs[1] as usize]
                .get(whole.next as usize)
                .filter(|&&glyph| self.units.glyph_cluster(glyph) < at - base)
            {
                walk.x = walk.x.saturating_add(
                    i64::from(self.units.glyph_advance(glyph)).saturating_mul(road.lay(&leg).scale),
                );
                whole.next += 1;
            }
            run.whole = Some(whole);
        }
        let whole = run.whole.expect("a whole");
        if whole.ends && end >= whole.end {
            // It ends there, whatever the letters read say.
            ends = true;
            if end > whole.end {
                let count = self.letters.partition_point(|letter| letter.at < whole.end);
                (end, node) = (whole.end, self.letters[count].node);
                self.letters.truncate(count);
            }
        }
        self.then = Some(node);
        let own = &self.units.glyphs[whole.next as usize..whole.glyphs[1] as usize];
        let count = own
            .iter()
            .take_while(|&&glyph| self.units.glyph_cluster(glyph) < end - whole.base)
            .count();
        let advance = own[..count].iter().fold(0i32, |acc, &glyph| {
            acc.saturating_add(self.units.glyph_advance(glyph))
        });
        let glyphs = whole.next as usize..whole.next as usize + count;
        Ok(Piece {
            end,
            unit: None,
            glyphs,
            base: whole.base,
            advance,
            sums: [0; 2],
            known: false,
            breaks_before: false,
            after: node,
            ends,
            origin: (run.from, run.x, run.left),
        })
    }

    /// The unit at `walk` up to `end`, where its line does, out of the one that goes on there, if that is
    /// safe. O(bytes of the unit).
    fn cut(&self, road: &Road, walk: &Walk, voice: u16, left: u8) -> Option<Piece> {
        let (at, end) = (walk.at, self.letters.last()?.at);
        let end = Place::read(road.text.as_bytes(), end)?.1;
        let all = unit_end(road.text, at, walk.leg.until)?;
        let nr = self.units.find(voice, [left, ANY], &road.text[at..all])?;
        let unit = &self.units.units[nr as usize];
        let sums = match walk.run?.last {
            Some((_, last)) => self.units.sum(last, nr)?,
            None => [0; 2],
        };
        let glyphs = unit.glyphs[0] as usize..unit.glyphs[1] as usize;
        let own = &self.units.glyphs[glyphs.clone()];
        let count = own.partition_point(|&glyph| self.units.glyph_cluster(glyph) < end - at);
        let safe = own
            .get(count)
            .is_some_and(|&glyph| self.units.glyph_is_safe(glyph, end - at));
        let advance = own[..count].iter().fold(0i32, |acc, &glyph| {
            acc.saturating_add(self.units.glyph_advance(glyph))
        });
        let glyphs = glyphs.start..glyphs.start + count;
        (unit.state == State::Shaped && safe).then_some(Piece {
            end,
            unit: Some(nr),
            glyphs,
            base: at,
            advance,
            sums,
            known: false,
            breaks_before: false,
            after: walk.node,
            ends: true,
            origin: (at, walk.x, left),
        })
    }

    /// Validates that `[start..end]` is a uniform-scale, non-spaced, non-mute text paragraph and
    /// returns `(single_level)` or `None` if incompatible with fast atom re-breaking. O(spans).
    fn check_atom_para(&self, road: &Road, start: usize, end: usize) -> Option<bool> {
        if start >= end || end >= ATOM_UNSAFE as usize || road.indent(start) < 0 {
            return None;
        }
        let mut leg = road.leg(start);
        let first_lay = road.lay(&leg);
        let scale = first_lay.scale;
        let metrics = first_lay.metrics;
        if scale <= 0 {
            return None;
        }
        let base_level = road.base(start);
        let mut single_level = true;
        loop {
            let lay = road.lay(&leg);
            if leg.kind != Kind::Text
                || lay.way & (way::SPACED | way::MUTE) != 0
                || lay.scale != scale
                || lay.metrics != metrics
            {
                return None;
            }
            single_level &= road.level_of(&leg) == base_level;
            if leg.until >= end {
                break;
            }
            road.pass(&mut leg);
        }
        Some(single_level)
    }

    /// Computes whether paragraph `[start..end]` qualifies for fast plain hanging whitespace.
    /// O(bytes of the paragraph) for non-ASCII, O(1) fast-path check for ASCII.
    fn is_plain_hang(road: &Road, start: usize, end: usize, single_level: bool) -> bool {
        let slice = &road.text[start..end];
        single_level
            && (slice.is_ascii()
                || !slice.chars().any(|c| {
                    let p = Place::of(c).properties();
                    (p.default_ignorable && is_default_ignorable(u32::from(c)))
                        || (is_space(c, p) && c != ' ')
                }))
    }

    /// Collects compact breakable [`Atom`]s for a uniform-scale paragraph `[start..end]` into
    /// `out`, returning `(scale, then, plain_hang)` if every break opportunity is safe and fits in
    /// [`Atom`]. O(bytes of the paragraph).
    pub(super) fn atoms_of(
        &mut self,
        road: &Road,
        start: usize,
        end: usize,
        out: &mut Vec<Atom>,
    ) -> Result<Option<(i64, Then, bool)>, Unmarked> {
        let Some(single_level) = self.check_atom_para(road, start, end) else {
            return Ok(None);
        };
        let saved = out.len();
        let res = self.steady(|machine| {
            out.truncate(saved);
            machine.atoms_of_once(road, start, end, out)
        })?;
        let Some((scale, then)) = res else {
            out.truncate(saved);
            return Ok(None);
        };
        Ok(Some((
            scale,
            then,
            Self::is_plain_hang(road, start, end, single_level),
        )))
    }

    /// Collects Structure-of-Arrays prefix-sum atoms for a uniform-scale paragraph `[start..end]`
    /// into `out`, returning `(scale, then, plain_hang)`. O(bytes of the paragraph).
    #[allow(dead_code)]
    pub(super) fn atoms_soa_of(
        &mut self,
        road: &Road,
        start: usize,
        end: usize,
        out: &mut SoaAtoms,
    ) -> Result<Option<(i64, Then, bool)>, Unmarked> {
        let Some(single_level) = self.check_atom_para(road, start, end) else {
            return Ok(None);
        };
        let saved = out.snapshot();
        let res = self.steady(|machine| {
            out.restore(saved);
            machine.atoms_of_once(road, start, end, out)
        })?;
        let Some((scale, then)) = res else {
            out.restore(saved);
            return Ok(None);
        };
        Ok(Some((
            scale,
            then,
            Self::is_plain_hang(road, start, end, single_level),
        )))
    }

    /// Collects breakable atoms for paragraph `[start..end]` in one walk into `out`.
    /// O(bytes of the paragraph).
    fn atoms_of_once<S: AtomSink>(
        &mut self,
        road: &Road,
        start: usize,
        end: usize,
        out: &mut S,
    ) -> Result<Option<(i64, Then)>, Hard> {
        let text = road.text;
        let start_node = Node::first(&text[start..]);
        let mut walk = self.walk(road, start, start_node);
        let scale = road.lay(&walk.leg).scale;
        let mut atom_x: i64 = 0;
        let mut cur_x: i64 = 0;
        let mut content_x: i64 = 0;
        let mut pending_kern: i16 = 0;
        let mut prev_right_safe = true;
        let mut held: Option<(usize, Node, i64, i64, bool, i16, bool)> = None;
        let mut emit = |at: usize,
                        node: Node,
                        now_x: i64,
                        end_x: i64,
                        hangs: bool,
                        next_kern: i16,
                        unsafe_cut: bool|
         -> bool {
            let adv_i64 = now_x - atom_x;
            let all_hang = hangs && end_x <= atom_x;
            let hang = if all_hang {
                if adv_i64 < 0 || pending_kern != 0 {
                    return false;
                }
                u16::MAX
            } else {
                let hang_i64 = now_x - end_x;
                if adv_i64 < 0
                    || hang_i64 < 0
                    || hang_i64 > adv_i64
                    || hang_i64 >= i64::from(u16::MAX)
                    || (pending_kern != 0 && adv_i64 - i64::from(pending_kern) < hang_i64)
                {
                    return false;
                }
                hang_i64 as u16
            };
            let Ok(adv) = i16::try_from(adv_i64) else {
                return false;
            };
            let end_val = (at as u32) | if unsafe_cut { ATOM_UNSAFE } else { 0 };
            if !out.push(end_val, adv, hang, pending_kern, node.restart()) {
                return false;
            }
            atom_x = now_x;
            pending_kern = if unsafe_cut { 0 } else { next_kern };
            true
        };
        loop {
            if walk.at >= end {
                if walk.node.end() & HELD != 0
                    && let Some((h_at, h_node, h_now, h_end, h_hangs, h_kern, h_unsafe)) =
                        held.take()
                    && !emit(h_at, h_node, h_now, h_end, h_hangs, h_kern, h_unsafe)
                {
                    return Ok(None);
                }
                let hangs = walk.node.hangs();
                let end_x = if hangs { content_x } else { cur_x };
                if !emit(end, walk.node, cur_x, end_x, hangs, 0, false) {
                    return Ok(None);
                }
                return Ok(Some((scale, Then::Nothing)));
            }
            if walk.at == walk.leg.until {
                if road.hops(&walk.leg) {
                    prev_right_safe = true;
                }
                self.hop(road, &mut walk);
                continue;
            }
            if walk.node.way & (way::SPACED | way::MUTE) == 0
                && walk.node.way & (way::MARKED | way::MIXED) != way::MIXED
                && text.as_bytes()[walk.at] >= 0xE3
            {
                let run = self.run(road, &walk);
                if run.whole.is_none()
                    && (run.last.is_some() || run.left <= START)
                    && let Some(singles) = self.units.singles(run.voice)
                {
                    let until = walk.leg.until.min(end);
                    let bytes = text.as_bytes();
                    let mut tail_second = self.units.tail_second(run.voice);
                    let mut cur_run = run;
                    let mut prev_tail = run.last.is_some_and(|(_, last)| {
                        self.units.units[last as usize].tail != crate::shape::Tail::None
                    });
                    let mut stepped = false;
                    let mask = singles.len() - 1;
                    let lookup = |pos: usize| -> Option<(units::Single, usize)> {
                        if pos >= until || bytes[pos] < 0xE3 {
                            return None;
                        }
                        let (code, next_at) = units::read_char(bytes, pos);
                        let s = units::lookup_single(singles, mask, code)?;
                        Some((s, next_at))
                    };
                    let mut cur = lookup(walk.at);
                    while let Some((single, next_at)) = cur {
                        let s_voice = single.voice & units::SINGLE_VOICE_MASK;
                        let is_common = single.voice & units::SINGLE_COMMON != 0;
                        let same_voice = s_voice == cur_run.voice;
                        if is_common && !same_voice {
                            break;
                        }
                        let sum_add = if same_voice && prev_tail {
                            let Some((_, prev_unit)) = cur_run.last else {
                                break;
                            };
                            if self
                                .units
                                .single_tail_safe(tail_second, prev_unit, single.glyph)
                            {
                                0
                            } else if let Some([own, next_s]) =
                                self.units.sum(prev_unit, single.unit)
                            {
                                own + next_s
                            } else {
                                break;
                            }
                        } else {
                            0
                        };
                        let next = lookup(next_at);
                        if next.is_none() && next_at < until {
                            let (ncode, _) = units::read_char(bytes, next_at);
                            let nch = char::from_u32(ncode).expect("utf-8");
                            if clings(Place::of(nch), nch) {
                                break;
                            }
                        }
                        let own = (!is_common).then(|| self.units.script(s_voice));
                        let (after, flags) = walk.node.step_plain(single.class, own);
                        if flags & HELD != 0
                            && let Some((h_at, h_node, h_now, h_end, h_hangs, h_kern, h_unsafe)) =
                                held.take()
                        {
                            if !emit(h_at, h_node, h_now, h_end, h_hangs, h_kern, h_unsafe) {
                                return Ok(None);
                            }
                        }
                        if flags & (OPPORTUNITY | HOLD) != 0 && walk.at > start {
                            let (next_kern, unsafe_cut) = match i16::try_from(sum_add) {
                                Ok(k) if prev_right_safe => (k, false),
                                _ => (0, true),
                            };
                            let hangs = flags & AFTER != 0;
                            let end_x = if hangs { content_x } else { cur_x };
                            if flags & HOLD != 0 {
                                held = Some((
                                    walk.at, walk.node, cur_x, end_x, hangs, next_kern, unsafe_cut,
                                ));
                            } else {
                                held = None;
                                if !emit(
                                    walk.at, walk.node, cur_x, end_x, hangs, next_kern, unsafe_cut,
                                ) {
                                    return Ok(None);
                                }
                            }
                        }
                        if !same_voice {
                            cur_run = Going {
                                voice: s_voice,
                                left: START,
                                from: walk.at,
                                x: walk.x,
                                last: None,
                                whole: None,
                            };
                            tail_second = self.units.tail_second(s_voice);
                        }
                        cur_run.last = Some((walk.at, single.unit));
                        prev_tail = single.voice & units::SINGLE_TAIL != 0;
                        prev_right_safe = true;
                        stepped = true;
                        let adv = i64::from(i32::from(single.advance).saturating_add(sum_add));
                        cur_x = cur_x.saturating_add(adv);
                        content_x = cur_x;
                        walk.x = walk.x.saturating_add(adv.saturating_mul(scale));
                        walk.node = after;
                        walk.at = next_at;
                        cur = next;
                    }
                    if stepped {
                        walk.run = Some(cur_run);
                        continue;
                    }
                }
            }
            let piece = self.piece(road, &mut walk, None, true)?;
            let sum_add = i64::from(piece.sums[0].saturating_add(piece.sums[1]));
            if piece.known {
                let unit = &self.units.units[piece.unit.expect("a unit") as usize];
                if piece.breaks_before && walk.at > start {
                    let left_safe = unit.left == ANY
                        && prev_right_safe
                        && walk
                            .run
                            .is_none_or(|r| self.units.left(r.voice, text, walk.at) <= START);
                    let (next_kern, unsafe_cut) = match i16::try_from(sum_add) {
                        Ok(k) if left_safe => (k, false),
                        _ => (0, true),
                    };
                    held = None;
                    let hangs = walk.node.hangs();
                    let end_x = if hangs { content_x } else { cur_x };
                    if !emit(
                        walk.at, walk.node, cur_x, end_x, hangs, next_kern, unsafe_cut,
                    ) {
                        return Ok(None);
                    }
                }
                let from_x = cur_x.saturating_add(sum_add);
                if unit.content != i32::MIN {
                    content_x = from_x.saturating_add(i64::from(unit.content));
                }
                cur_x = from_x.saturating_add(i64::from(unit.advance));
                walk.x = road
                    .indent(start)
                    .saturating_add(cur_x.saturating_mul(scale));
                walk.node = piece.after;
                prev_right_safe = unit.right == ANY;
                self.step(&mut walk, &piece);
                continue;
            }
            let bare_x = cur_x;
            let from_x = bare_x.saturating_add(sum_add);
            let mut pen = Pen {
                next: piece.glyphs.start,
                x: 0,
            };
            for nr in 0..self.letters.len() {
                let Letter { at, flags, node } = self.letters[nr];
                if flags & GAP != 0 {
                    return Ok(None);
                }
                if flags & HELD != 0
                    && let Some((h_at, h_node, h_now, h_end, h_hangs, h_kern, h_unsafe)) =
                        held.take()
                {
                    if !emit(h_at, h_node, h_now, h_end, h_hangs, h_kern, h_unsafe) {
                        return Ok(None);
                    }
                }
                if flags & ENDS != 0 {
                    let first = at == piece.origin.0 && at == walk.at;
                    let hangs = flags & AFTER != 0;
                    let end_x = if first {
                        if hangs { content_x } else { bare_x }
                    } else {
                        pen.pass(&self.units, &piece, at);
                        let next = self
                            .units
                            .glyphs
                            .get(pen.next)
                            .filter(|_| pen.next < piece.glyphs.end);
                        let safe = walk.run.is_none()
                            || at == piece.end && piece.unit.is_some()
                            || next.is_some_and(|&g| self.units.glyph_is_safe(g, at - piece.base));
                        if !safe {
                            return Ok(None);
                        }
                        if hangs { content_x } else { from_x + pen.x }
                    };
                    let (para_end, then) = match text[at..].chars().next() {
                        None => (at, Then::Nothing),
                        Some(its) => {
                            let p_end = at
                                + if text[at..].starts_with("\r\n") {
                                    2
                                } else {
                                    its.len_utf8()
                                };
                            let ends_para = Place::of(its).class().bidi() == BidiClass::B;
                            if !ends_para {
                                return Ok(None);
                            }
                            (p_end, Then::Paragraph)
                        }
                    };
                    if para_end != end {
                        return Ok(None);
                    }
                    let now_x = if first { bare_x } else { from_x + pen.x };
                    if !emit(at, node, now_x, end_x, hangs, 0, false) {
                        return Ok(None);
                    }
                    return Ok(Some((scale, then)));
                }
                if flags & (OPPORTUNITY | HOLD) != 0 && at > start {
                    let first = at == piece.origin.0 && at == walk.at;
                    let hangs = flags & AFTER != 0;
                    let (now_x, end_x, next_kern, unsafe_cut) = if first {
                        let unit_left_ok = match piece.unit {
                            Some(u) => self.units.units[u as usize].left == ANY,
                            None => piece.origin.2 == START,
                        };
                        let ctx_ok = walk
                            .run
                            .is_none_or(|r| self.units.left(r.voice, text, at) <= START);
                        let (k, unsafe_cut) = match i16::try_from(sum_add) {
                            Ok(k) if unit_left_ok && prev_right_safe && ctx_ok => (k, false),
                            _ => (0, true),
                        };
                        let end_x = if hangs { content_x } else { bare_x };
                        (bare_x, end_x, k, unsafe_cut)
                    } else {
                        pen.pass(&self.units, &piece, at);
                        let next = self
                            .units
                            .glyphs
                            .get(pen.next)
                            .filter(|_| pen.next < piece.glyphs.end);
                        let safe =
                            next.is_some_and(|&g| self.units.glyph_is_safe(g, at - piece.base));
                        let now = from_x.saturating_add(pen.x);
                        let end_x = if hangs { content_x } else { now };
                        (now, end_x, 0, !safe)
                    };
                    if flags & HOLD != 0 {
                        held = Some((at, node, now_x, end_x, hangs, next_kern, unsafe_cut));
                    } else {
                        held = None;
                        if !emit(at, node, now_x, end_x, hangs, next_kern, unsafe_cut) {
                            return Ok(None);
                        }
                    }
                }
                if flags & HANGS != 0 {
                    pen.pass(&self.units, &piece, at);
                    content_x = from_x.saturating_add(pen.x);
                }
            }
            cur_x = from_x.saturating_add(i64::from(piece.advance));
            walk.x = road
                .indent(start)
                .saturating_add(cur_x.saturating_mul(scale));
            walk.node = self.then.expect("a state");
            prev_right_safe = piece
                .unit
                .map_or(piece.ends, |u| self.units.units[u as usize].right == ANY);
            self.step(&mut walk, &piece);
        }
    }

    /// Keeps with the unit at `at` what the rules made of its letters between the states `before` and
    /// `after`, and says whether that is all there is to know. O(letters + glyphs).
    fn sum_up(&mut self, before: Node, after: Node, at: usize, nr: u32) -> bool {
        let own = |letter: &Letter| letter.flags & !(INSIDE | HANGS | AFTER);
        let first = self.letters.first().map_or(0, own);
        let plain =
            first & !OPPORTUNITY == 0 && self.letters.iter().skip(1).all(|letter| own(letter) == 0);
        let white = self
            .letters
            .iter()
            .rfind(|letter| letter.flags & HANGS != 0)
            .map(|letter| letter.at - at);
        let range = self.units.units[nr as usize].glyphs;
        let content = white.map_or(i32::MIN, |white| {
            self.units.glyphs[range[0] as usize..range[1] as usize]
                .iter()
                .take_while(|&&glyph| self.units.glyph_cluster(glyph) < white)
                .fold(0i32, |acc, &glyph| {
                    acc.saturating_add(self.units.glyph_advance(glyph))
                })
                .max(i32::MIN + 1)
        });
        let after_first = self.letters.get(1).map_or(after, |letter| letter.node);
        let own_bytes = self.units.unit_text(nr);
        let ascii = own_bytes.iter().all(|&b| (0x20..=0x7e).contains(&b));
        let (plain_hang, single_grapheme) = if ascii {
            (true, true)
        } else {
            let mut ph = true;
            let mut sg = true;
            for c in std::str::from_utf8(own_bytes).unwrap_or("").chars() {
                let place = Place::of(c);
                let p = place.properties();
                let hides = p.default_ignorable && is_default_ignorable(u32::from(c));
                if hides || (is_space(c, p) && c != ' ') {
                    ph = false;
                }
                if hides || p.grapheme_break != props::GraphemeBreak::Other {
                    sg = false;
                }
            }
            (ph, sg)
        };
        let unit = &mut self.units.units[nr as usize];
        let keep_neg = unit.flags & UNIT_NEGATIVE_ADVANCE;
        unit.flags = keep_neg
            | (u8::from(before.script == after.script) * UNIT_SINGLE_SCRIPT)
            | (u8::from(plain_hang) * UNIT_PLAIN_HANG)
            | (u8::from(ascii) * UNIT_ASCII)
            | (u8::from(single_grapheme) * UNIT_SINGLE_GRAPHEME);
        unit.content = content;
        unit.plain = plain.then_some(first != 0);
        // Its script is that of the run in any case.
        (unit.before, unit.after_first, unit.after) = (before, after_first, after);
        plain
    }
}

/// Largest UTF-8 char boundary in `s` at or before `i` (MSRV 1.88 replacement for
/// `str::floor_char_boundary`). O(1).
#[inline(always)]
fn floor_char_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Smallest UTF-8 char boundary in `s` at or after `i` (MSRV 1.88 replacement for
/// `str::ceil_char_boundary`). O(1).
#[inline(always)]
fn ceil_char_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

impl Pen {
    /// Goes past the glyphs of `piece` before the byte `at`. O(1) for each over all of it.
    fn pass(&mut self, units: &Units, piece: &Piece, at: usize) {
        while let Some(&glyph) = units.glyphs[..piece.glyphs.end]
            .get(self.next)
            .filter(|&&glyph| units.glyph_cluster(glyph) < at - piece.base)
        {
            self.x = self.x.saturating_add(i64::from(units.glyph_advance(glyph)));
            self.next += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ceil_char_boundary;

    #[test]
    fn ceil_char_boundary_rounds_up_on_multibyte_utf8() {
        let s = "aé中😀";
        assert_eq!(ceil_char_boundary(s, 0), 0);
        assert_eq!(ceil_char_boundary(s, 1), 1);
        assert_eq!(ceil_char_boundary(s, 2), 3);
        assert_eq!(ceil_char_boundary(s, 3), 3);
        assert_eq!(ceil_char_boundary(s, 4), 6);
        assert_eq!(ceil_char_boundary(s, 5), 6);
        assert_eq!(ceil_char_boundary(s, 7), 10);
        assert_eq!(ceil_char_boundary(s, 10), 10);
        assert_eq!(ceil_char_boundary(s, 99), 10);
    }

    #[test]
    fn soa_atoms_tracks_prefix_sums_lazy_kern_and_flags() {
        let mut soa = super::SoaAtoms::new();
        let node = super::Node::first("ab cd");
        assert!(soa.push_atom(3, 120, 20, 0, node));
        assert!(soa.kern.is_empty());
        assert!(!soa.has_kern);
        assert!(soa.has_hang);
        assert!(soa.monotone);
        assert_eq!(soa.px, vec![120]);
        assert_eq!(soa.total_content_fu, 100);
        assert_eq!(soa.max_atom_fu, 120);

        assert!(soa.push_atom(5, 100, 0, -10, node));
        assert!(soa.has_kern);
        assert_eq!(soa.kern, vec![0, -10]);
        assert_eq!(soa.px, vec![120, 220]);
        assert_eq!(soa.total_content_fu, 220);

        assert!(soa.push_atom(6, -5, 0, 0, node));
        assert!(!soa.monotone);
        assert_eq!(soa.px, vec![120, 220, 215]);
        soa.px[2] = i32::MAX - 5;
        assert!(!soa.push_atom(7, 10, 0, 0, node));
        assert_eq!(soa.len(), 3);
        soa.px[2] = 215;

        // Consecutive all-hang atoms must leave total_content_fu unchanged.
        let before_hang = soa.snapshot();
        assert!(soa.push_atom(8, 20, u16::MAX, 0, node));
        assert_eq!(soa.total_content_fu, before_hang.total_content_fu);
        assert!(soa.push_atom(9, 25, u16::MAX, 0, node));
        assert_eq!(soa.total_content_fu, before_hang.total_content_fu);

        // Non-zero truncate recomputes all aggregates cleanly.
        soa.truncate(1);
        assert_eq!(soa.len(), 1);
        assert!(soa.monotone);
        assert!(!soa.has_kern);
        assert!(soa.kern.is_empty());
        assert!(soa.has_hang);
        assert_eq!(soa.total_content_fu, 100);
        assert_eq!(soa.max_atom_fu, 120);

        // Snapshot/restore rolls back aggregates in O(1).
        let snap = soa.snapshot();
        assert!(soa.push_atom(10, -5, 0, 7, node));
        assert!(!soa.monotone && soa.has_kern);
        soa.restore(snap);
        assert_eq!(soa.len(), 1);
        assert!(soa.monotone && !soa.has_kern && soa.kern.is_empty());
        assert_eq!(soa.total_content_fu, 100);

        soa.clear();
        assert!(soa.is_empty() && soa.monotone && !soa.has_kern && !soa.has_hang);
    }
}
