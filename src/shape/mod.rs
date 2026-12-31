//! The shaper: turns a run of text into placed glyphs, for every script.
//! `docs/shaping/` holds its rules, which comments here cite by the file and
//! the section or the number, and `docs/design.md`, Shaping, its structure. A
//! number alone is one of `engine.md`, and in `apple.rs` one of `apple.md`. Here
//! stand the types that more than one of its parts names.
//!
//! # What holds for every run
//!
//! [`shape`] can't fail: any face, text and features give a result. The same
//! arguments give the same one on every thread, whatever was shaped before.
//! Only a run that spends its work may come out otherwise (W5 of `engine.md`).
//!
//! The glyphs of a [`ShapedRun`] stand in the order of the page, left to right
//! or top to bottom. Adjacent glyphs of one cluster belong together, and the
//! cluster's characters reach to the start of the next one. The first characters
//! of a run may have no glyph.
//!
//! # Breaking lines
//!
//! A line can begin at a cluster without the flag
//! [`ShapedGlyph::unsafe_to_break`]: the run up to it and the run from it, of
//! the same [`Run::text`], give the same glyphs, advances and offsets as the
//! whole one. The first cluster's flag says nothing, and features for ranges
//! don't count here. The two pieces can still differ from the whole
//!
//! - in a run against its script, whose direction depends on all its letters
//!   and digits (`run.md`, Directions);
//! - where a rule changes a glyph behind its input, after it has deleted one of
//!   the input (N5 of `engine.md`);
//! - where the table `kern` finds a mark at the left end of a piece (Q3 of
//!   `engine.md`);
//! - in a run that spends its work.

mod apple;
mod around;
mod beside;
mod breaks;
mod cache;
mod compare;
mod held;
mod kern;
mod ledger;
mod letter;
mod lookups;
mod notes;
mod passed;
mod pieces;
mod position;
mod read;
mod recipe;
mod row;
mod rules;
mod run;
mod script;
mod sets;
mod sieve;
mod substitute;
mod syllable;
mod tags;
mod unit_notes;
mod vertical;
mod walk;
mod work;

#[cfg(test)]
mod boxes;

use std::cell::Cell;
use std::ops::Range;
use std::sync::OnceLock;

pub use self::cache::{BUDGET, ShapeCache};
pub use self::read::is_default_ignorable;
pub(crate) use self::run::{Kept, shape_direct, shape_units};
pub use self::run::{ShapedRun, shape, shape_holding};
pub(crate) use self::script::joining::joins;
pub(crate) use self::tags::digits_without_letters;
pub use self::tags::{native_direction, own_shaper, script_tags};
pub(crate) use self::unit_notes::{Edge, Tail};

use self::around::Line;
use self::held::Held;
use self::kern::Kerning;
use self::lookups::Near;
use self::position::Links;
use self::row::Row;
use self::script::indic;
use self::sets::Ends;
use self::sieve::Sieve;
use self::work::Work;
use crate::face::{Advances, FaceInstance, Scratch};
use crate::tables::Tag;
use crate::tables::layout::{Gdef, coverage, flag, glyph_class};
use crate::unicode::props::Script;

/// The characters on each side of a run that its glyphs can depend on. None
/// farther away counts.
pub const CONTEXT: usize = 5;

/// The direction that a run is read in. In a vertical one every character stands
/// upright (`vertical.md`). What a vertical line sets on its side, such as
/// Latin, is a horizontal run, and whoever lays out the line turns its glyphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    LeftToRight,
    RightToLeft,
    TopToBottom,
    /// That of text from right to left in a vertical line.
    BottomToTop,
}

impl Direction {
    pub fn is_vertical(self) -> bool {
        matches!(self, Direction::TopToBottom | Direction::BottomToTop)
    }
}

/// A feature set to `value`: 0 is off, and any other is on or picks an
/// alternate. A tag can be asked for more than once, or be one that no font has
/// (`run.md`, What a caller asks for).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Feature {
    pub tag: Tag,
    pub value: u32,
    /// Bytes from the run's start, or `None` for the whole run. A range that
    /// happens to cover the run is a range all the same.
    pub range: Option<Range<u32>>,
}

impl Feature {
    /// `tag` set to `value` for the whole run.
    pub fn new(tag: &[u8; 4], value: u32) -> Feature {
        Feature {
            tag: Tag::new(tag),
            value,
            range: None,
        }
    }
}

/// A run of text in one script, language and direction.
#[derive(Clone, Debug)]
pub struct Run<'a> {
    /// The run with the text around it, such as its whole paragraph.
    pub text: &'a str,
    /// The run's bytes in `text`, on character boundaries. From 0 on, the run
    /// begins the text, so that a mark there gets a dotted circle. A range that
    /// `text` doesn't have gives no glyphs.
    pub range: Range<usize>,
    /// The one of its letters. The caller gives Common and Inherited characters
    /// to the script around them.
    pub script: Script,
    /// A BCP 47 tag, which may be malformed, or nothing.
    pub language: &'a str,
    /// The direction that the text is read in.
    pub direction: Direction,
    /// Pixels per em, which only a font's device tables use. At 0 none counts.
    pub size: u16,
}

/// A glyph of the result, in font units, x to the right and y upwards.
///
/// The pen draws the glyph's own origin at its offset from itself, and moves on
/// by the advance. In a vertical run it goes down the middle of the line, on
/// which the glyph's horizontal advance is centred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShapedGlyph {
    /// One that the font lacks has the advance 0.
    pub glyph: u16,
    /// Bytes from the run's start to the first character of its cluster.
    pub cluster: u32,
    /// 0 in a vertical run.
    pub x_advance: i32,
    /// 0 in a horizontal run, and else negative, as the pen goes down.
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
    /// Whether the text can't be cut before its cluster and its halves shaped
    /// alone ([Breaking lines](self#breaking-lines)). It is the same for all
    /// glyphs of a cluster.
    pub unsafe_to_break: bool,
}

/// A glyph's place in the row, from 0. An edit moves the places behind it, so
/// hold one of those as its distance from the row's end.
type Place = usize;

/// A glyph of the row, and all that its shaping remembers of it. Only
/// `row.rs` writes one that stands in the row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Record {
    /// What it was read from. A ligature keeps its first one.
    character: char,
    /// The cluster, as a byte offset in the run.
    cluster: u32,
    /// Bit by bit the [`Setting`]s that are on here.
    switches: u32,
    /// In font units, or [`UNKNOWN`] once the glyph has changed.
    advance: i32,
    glyph: u16,
    home: Home,
    /// What its pair with the next glyph adds to its advance.
    sum: i16,
    /// Of [`glyph_class`], or 0. An inserted circle has none.
    class: u8,
    /// The mark attachment class, 0 past 255 as no flag names those.
    attachment: u8,
    /// What it is hidden as, a bit of [`hidden`], or 0 if it is drawn.
    hidden: u8,
    /// What the script takes the character for.
    kind: u8,
    /// Its place in the script's order of a syllable.
    rank: u8,
    /// The number of its syllable, counted on through the run from 0 again
    /// after 255: compare neighbours only.
    syllable: u8,
    syllable_type: u8,
    /// Bits of [`history`].
    history: u8,
}

const _: () = assert!(size_of::<Record>() == 32);

/// The advance that a glyph has to be asked for.
const UNKNOWN: i32 = i32::MIN;

impl Record {
    /// Whether all of `bits` of [`history`] hold.
    fn is(&self, bits: u8) -> bool {
        self.history & bits == bits
    }

    fn is_mark(&self) -> bool {
        u16::from(self.class) == glyph_class::MARK
    }

    /// Whether a feature with these switches is on (S4): one of them is, or it
    /// has none.
    fn has_on(&self, switches: u32) -> bool {
        switches == 0 || switches & self.switches != 0
    }

    /// Takes the classes of its glyph from `gdef`. In a font without glyph
    /// classes it has `class` (G4). O(log classes).
    fn classify(&mut self, gdef: &Gdef, class: u8) {
        let of = |class: u16| u8::try_from(class).unwrap_or(0);
        let classes = gdef.has_glyph_classes();
        self.class = if classes {
            of(gdef.glyph_class(self.glyph))
        } else {
            class
        };
        self.attachment = match classes && self.is_mark() {
            true => of(gdef.mark_class(self.glyph)),
            false => 0,
        };
    }
}

/// Which ligature a glyph is or belongs to, or which piece it is (L2 to L10,
/// A3). Two glyphs at home have the same home if these are equal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Home {
    /// A number for each ligature of the run from 1, or 0 for none.
    ligature: u16,
    /// At home in a ligature, the letter it belongs to, from 1. Else its
    /// number as a piece, which it keeps when it takes marks into itself, 0 for
    /// the first one and for what never was a piece.
    letter: u8,
    /// How many letters it has if it is the ligature itself, else 0.
    letters: u8,
}

impl Home {
    fn is_ligature(self) -> bool {
        self.letters != 0
    }

    /// Whether it belongs to a letter of a ligature.
    fn is_home(self) -> bool {
        self.ligature != 0 && self.letters == 0
    }
}

/// What a glyph that isn't drawn is hidden as, a bit each. A lookup of `GSUB`
/// that replaces the glyph clears them (S6), `morx` doesn't (D4 of `apple.md`).
mod hidden {
    pub const ZWJ: u8 = 1;
    pub const ZWNJ: u8 = 1 << 1;
    /// What `GSUB` never steps over: Mongolian selectors, tags, and a CGJ that
    /// blocks a reordering.
    pub const FIXED: u8 = 1 << 2;
    pub const OTHER: u8 = 1 << 3;
    /// `morx` deleted it: it leaves the row when all of `morx` has run, whatever
    /// stands there by then (D3 of `apple.md`). Beside that it is what its other
    /// bits say. At the end also what stays hidden in a font without a space.
    pub const DELETED: u8 = 1 << 4;
}

/// What became of a glyph, a bit each.
mod history {
    /// Glyph, class and advance are those of its character.
    pub const AS_READ: u8 = 1;
    /// A lookup of `GSUB` replaced it, since a script last cleared this.
    pub const REPLACED: u8 = 1 << 1;
    /// It came from a ligature of two or more parts (G5).
    pub const FROM_LIGATURE: u8 = 1 << 2;
    /// It came from one glyph that became several (G5).
    pub const PIECE: u8 = 1 << 3;
    /// The rule for missing spaces gave its advance.
    pub const SPACE: u8 = 1 << 4;
    /// It is the dotted circle of a broken syllable, and no lookup has
    /// replaced it.
    pub const CIRCLE: u8 = 1 << 5;
    /// No entry of the recipe begins at it.
    pub const INERT: u8 = 1 << 6;
}

/// The automaton of a script's syllables, a constant that `ucd-gen` makes.
struct Automaton {
    /// How many kinds it tells apart.
    kinds: usize,
    /// The state behind each state and kind, `kinds` of them for a state.
    /// State 0 is the first one. Nothing leads back to it, so as a value it
    /// ends the match.
    next: &'static [u8],
    /// The type of a syllable that ends in each state, from 1, or 0.
    ends: &'static [u8],
    /// The kinds ZWNJ and CGJ, if one of the first before a mark counts as one
    /// of the second.
    unseen: Option<[u8; 2]>,
}

/// What a lookup sees of the row (S1 to S7).
#[derive(Clone, Copy, Debug)]
struct View<'a> {
    /// The lookup's flags.
    flags: u16,
    /// The coverage of the mark filtering set that they name, if `GDEF` has it.
    marks: Option<&'a [u8]>,
    /// The bits of [`hidden`] that may be stepped over.
    pass: u8,
    /// Whether it ends with the syllable.
    inside: bool,
    /// The switches asked for, of which one has to be on, or 0 for none.
    switches: u32,
}

impl View<'_> {
    /// Whether the flags pass over the glyph (G1, S2). O(log marks).
    fn passes(&self, record: &Record) -> bool {
        match u16::from(record.class) {
            glyph_class::BASE => self.flags & flag::IGNORE_BASE_GLYPHS != 0,
            glyph_class::LIGATURE => self.flags & flag::IGNORE_LIGATURES != 0,
            glyph_class::MARK if self.flags & flag::IGNORE_MARKS != 0 => true,
            glyph_class::MARK => match (self.marks, self.flags >> 8) {
                (Some(marks), _) => coverage(marks, record.glyph).is_none(),
                (None, 0) => false,
                (None, class) => u16::from(record.attachment) != class,
            },
            _ => false,
        }
    }

    /// Whether it may be stepped over where the rule asks for another (S5).
    fn may_pass(&self, record: &Record) -> bool {
        self.pass & record.hidden != 0
    }

    /// Whether a switch asked for is on (S4).
    fn is_on(&self, record: &Record) -> bool {
        record.has_on(self.switches)
    }
}

/// The next glyph that the flags don't pass over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// The row or the syllable ends first.
    End,
    /// `may_pass` and `on` are what the view's [`View::may_pass`] and
    /// [`View::is_on`] say of it.
    At {
        place: Place,
        may_pass: bool,
        on: bool,
    },
}

impl Seen {
    /// The glyph, if the feature is on there (S4).
    fn taken(self) -> Option<Place> {
        match self {
            Seen::At {
                place, on: true, ..
            } => Some(place),
            _ => None,
        }
    }
}

/// What a try of a lookup at a glyph did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tried {
    /// Whether a subtable applied, whatever it changed.
    matched: bool,
    saw: Saw,
    /// Where the pass goes on if it matched (N6).
    on: Place,
    /// What it added to the glyph's advance, if that is all it did.
    sum: i16,
}

/// The farthest thing that a try asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum Saw {
    /// The glyph itself.
    #[default]
    First,
    /// The record directly behind it, or that there is none.
    Next,
    /// Anything else.
    More,
}

/// Whether a font has a form for a row of glyphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Form {
    None,
    /// Only by rules that ask for neighbours too.
    Among,
    /// Wherever the glyphs stand.
    Alone,
}

/// What a face has to shape by. It stays with the face.
#[derive(Debug, Default)]
struct Checked {
    /// Where the table lies in the font, `None` for one that is missing or
    /// doesn't count (T1).
    gsub: Option<Range<usize>>,
    gpos: Option<Range<usize>>,
    /// `morx`, which serves the face only where `gsub` is `None` (T2 of
    /// `apple.md`).
    morx: Option<apple::Morx>,
    gdef: Option<Range<usize>>,
    /// What [`Checked::kern`] found, once a run has asked it.
    kern: OnceLock<Option<Kerning>>,
    /// Whether a lookup of `GPOS` may join glyphs, once a run has asked it.
    joins: OnceLock<bool>,
}

/// A `GSUB` or `GPOS` that counts (T1).
#[derive(Clone, Copy, Debug)]
struct Layout<'a> {
    data: &'a [u8],
    /// Whether it is `GPOS`.
    positions: bool,
}

/// A lookup as its table has it.
#[derive(Clone, Copy, Debug)]
struct Lookup<'a> {
    layout: Layout<'a>,
    /// Where it stands in the table.
    at: usize,
    /// The type that its header names.
    kind: u16,
    flags: u16,
    mark_set: u16,
    /// Those of its subtables, from its own start.
    offsets: &'a [u8],
}

/// A subtable that begins at some glyphs.
#[cfg_attr(test, derive(Clone))]
#[derive(Debug)]
struct Subtable {
    /// Where it stands from the table's start, for an extension the one that it
    /// leads to.
    at: u32,
    /// Where the coverage of the glyphs that it begins at stands from there.
    coverage: u16,
    /// The first of those and the last.
    first: u16,
    last: u16,
    /// Which of them there may be, by the last 6 bits of their numbers.
    glyphs: u64,
    /// The type, for an extension the one that it names.
    kind: u8,
    near: Near,
}

/// The lookup at work, as a pass or a rule that calls it sees it.
struct Open<'a> {
    /// The bytes of its table.
    data: &'a [u8],
    /// Its input.
    view: View<'a>,
    /// What stands before and after that.
    outside: View<'a>,
}

/// The shapers of `run.md`, Which shaper.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Shaper {
    Default,
    /// Arabic and Syriac.
    Arabic,
    Hangul,
    Hebrew,
    Indic,
    Khmer,
    Myanmar,
    Thai,
    Universal,
}

/// A script's part in shaping, a constant.
struct Part {
    shaper: Shaper,
    /// What it asks of `GSUB` behind `rvrn`. The features of the direction,
    /// fractions and `rand` join the first stage, and all others that it
    /// doesn't name the last. None is as one without features.
    stages: &'static [Stage],
    /// Features that are always on or never, whatever the caller sets.
    fixed: &'static [(&'static [u8; 4], bool)],
    /// The kind and the rank that a character is read with.
    kind: fn(char) -> [u8; 2],
    /// Whether a character goes on from the letter before it, beside those that
    /// do in every script.
    goes_on: fn(char) -> bool,
    /// How it writes letters anew, if it does.
    rewrite: Option<Rewrite>,
    /// How its syllables are cut, if it has any.
    automaton: Option<&'static Automaton>,
    /// What it does to the whole row behind the cut and before every lookup:
    /// before the caller's ranges are laid over its switches, and behind that.
    first: [&'static [Step]; 2],
    /// What it does to the result, before clusters share their flag. The glyphs
    /// of [`Job::placed`] then stand in the order of the page with their clusters
    /// and flags, and the row has their records in the same order.
    last: Option<Step>,
}

/// Puts other characters in the place of a letter's, before the general rules.
struct Rewrite {
    /// Whether it may change a character that is a letter by itself, though the
    /// font has it.
    takes: fn(char) -> bool,
    /// Rewrites a letter: records without a glyph.
    letter: fn(&mut Job, &mut Vec<Record>),
}

/// Features whose lookups run together, and what the script does then.
struct Stage {
    asks: &'static [Ask],
    then: Option<Step>,
}

/// Features that a stage asks for in one way.
#[derive(Clone, Copy)]
struct Ask {
    tags: &'static [&'static [u8; 4]],
    /// Whether a match stays inside a syllable.
    inside: bool,
    joiners: Joiners,
    reach: Reach,
}

/// Where a feature is on if the caller doesn't set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    Whole,
    /// Where the script switches it on.
    Picked,
    /// Everywhere but where the script switches it off. All ranges of the
    /// caller's count, before a request for the whole run too.
    AllBut,
}

/// How `GSUB` takes joiners under a feature (`clusters-of-letters.md`, Stages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Joiners {
    SteppedOver,
    ZwjSeen,
    Seen,
}

/// Something that a script does to the job's row between two stages.
type Step = fn(&mut Job);

/// What a run asks of its font, worked out for all runs that ask the same.
#[cfg_attr(test, derive(Clone))]
struct Recipe {
    /// The Default one where `morx` serves the run.
    part: &'static Part,
    /// The script's own shaper, also where `morx` serves the run (T7 of
    /// `apple.md`).
    shaper: Shaper,
    /// The script tag that `GSUB` chose.
    tag: Option<Tag>,
    /// The direction that the lookups run in, never from bottom to top.
    shaped: Direction,
    /// In the order they run, 65.535 at most.
    entries: Vec<Entry>,
    /// Those of all entries that begin at some glyph.
    subtables: Vec<Subtable>,
    /// The number of `GPOS`'s first entry, behind all of `GSUB`'s.
    placing: u16,
    /// Each step behind the first ones, before the entry of its number.
    steps: Vec<(u16, Step)>,
    choices: Vec<Choice>,
    /// The features that are on in the run, for each value, sorted by tag. Of
    /// one tag the value outside the caller's ranges comes first. A required
    /// feature has the tag 0.
    settings: Vec<Setting>,
    /// The switches that each glyph is read with.
    start: u32,
    /// Whether `morx` takes the place of `GSUB`.
    morx: bool,
    /// Whether `GPOS` positions the run.
    gpos: bool,
    /// Whether `GPOS` applies `mark`. Else Hebrew points compose.
    mark: bool,
    /// Whether the table `kern` applies (Q1).
    kern: bool,
    /// Whether marks are placed by their outlines.
    beside: bool,
    /// What the Indic shaper goes by, once a syllable has asked.
    indic: OnceLock<indic::Model>,
}

impl Recipe {
    /// Where the settings of `tag` stand. O(log settings).
    fn places_of(&self, tag: Tag) -> Range<usize> {
        let start = self.settings.partition_point(|setting| setting.tag < tag);
        start..self.settings.partition_point(|setting| setting.tag <= tag)
    }

    /// The settings of `tag`, none if the font lacks the feature or it is off
    /// for the whole run. O(log settings).
    fn settings_of(&self, tag: Tag) -> &[Setting] {
        &self.settings[self.places_of(tag)]
    }

    /// The first of them, whose switch the script sets. O(log settings).
    fn setting(&self, tag: &[u8; 4]) -> Option<&Setting> {
        let tag = Tag::new(tag);
        let first = self.settings.partition_point(|setting| setting.tag < tag);
        self.settings.get(first).filter(|its| its.tag == tag)
    }

    /// The subtables of `entry`, in the order in which they are tried.
    fn subtables_of(&self, entry: &Entry) -> &[Subtable] {
        &self.subtables[entry.subtables.start as usize..entry.subtables.end as usize]
    }

    /// Those of them whose range and sieve have `glyph`, in the same order.
    /// O(log subtables) when [`Entry::disjoint`] and there are at least 8, else
    /// O(subtables).
    #[inline(always)]
    fn that_may_begin(
        &self,
        entry: &Entry,
        glyph: u16,
        work: &Work,
    ) -> impl Iterator<Item = &Subtable> {
        let mut subtables = self.subtables_of(entry);
        if subtables.len() >= 8 {
            work.pass(subtables.len() as u64 / 8);
        }
        if entry.disjoint && subtables.len() >= 8 {
            let at = subtables.partition_point(|its| its.last < glyph);
            subtables = match subtables.get(at) {
                Some(its) if its.spans(glyph) => &subtables[at..at + 1],
                _ => &[],
            };
        }
        let bit = 1_u64 << (glyph & 63);
        subtables
            .iter()
            .filter(move |its| its.glyphs & bit != 0 && its.spans(glyph))
    }

    /// Whether any entry, step, or positioning fallback can observe another glyph
    /// or cluster. O(entries).
    fn has_cross(&self) -> bool {
        self.kern
            || self.beside
            || (!self.mark && self.shaper == Shaper::Hebrew)
            || self.part.last.is_some()
            || !self.steps.is_empty()
            || self.entries.iter().any(|entry| entry.crosses)
    }

    /// The bytes that it holds.
    fn bytes(&self) -> usize {
        size_of_val(&self.entries[..])
            + size_of_val(&self.subtables[..])
            + size_of_val(&self.steps[..])
            + size_of_val(&self.choices[..])
            + size_of_val(&self.settings[..])
    }
}

/// A feature that is on with one value, for all of the run or a part.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Setting {
    tag: Tag,
    /// The highest number for a `rand` that draws.
    value: u32,
    /// Its bit of [`Record::switches`], or 0 if it is on at every glyph.
    switch: u32,
    /// The entries of `GSUB` from its first to its last, for [`Form`].
    entries: Range<u16>,
}

/// A lookup in a stage.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    lookup: u16,
    /// Its own flags, and the mark glyph set that they name.
    flags: u16,
    mark_set: u16,
    /// The lowest and highest first glyphs across its subtables.
    min_glyph: u16,
    max_glyph: u16,
    /// Its part of [`Recipe::subtables`].
    subtables: Range<u32>,
    /// The glyphs that those begin at, and others.
    sieve: Sieve,
    /// Whether it goes from the last glyph to the first (S1).
    backwards: bool,
    /// Whether all it does is to adjust the first glyphs of pairs.
    plain: bool,
    /// Whether all its subtables are GPOS pair positioning (type 2).
    pair: bool,
    /// Whether its subtables have strictly ascending, non-overlapping `[first, last]` ranges.
    disjoint: bool,
    /// Whether any subtable can read another glyph or cluster.
    crosses: bool,
    /// It is on where one of these is, or everywhere if this is 0.
    switches: u32,
    /// The bits of [`hidden`] that it steps over in its input.
    input: u8,
    /// Those that it steps over in what stands before and after.
    around: u8,
    /// Whether a match stays inside a syllable.
    inside: bool,
    /// Its part of [`Recipe::choices`], if it may come to an alternate.
    choices: Range<u16>,
}

impl Default for Entry {
    fn default() -> Entry {
        Entry {
            lookup: 0,
            flags: 0,
            mark_set: 0,
            min_glyph: 0,
            max_glyph: u16::MAX,
            subtables: 0..0,
            sieve: Sieve::default(),
            backwards: false,
            plain: false,
            pair: false,
            disjoint: false,
            crosses: true,
            switches: 0,
            input: 0,
            around: 0,
            inside: false,
            choices: 0..0,
        }
    }
}

/// Which alternate a lookup of type 3 picks (R3). Of an entry's choices the
/// first that is on at the glyph counts, and where none is, it picks the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Choice {
    /// As [`Setting::switch`].
    switch: u32,
    /// The alternate's number from 1, or `None` to draw one.
    alternate: Option<u32>,
}

/// A run at work.
struct Job<'a> {
    instance: &'a FaceInstance,
    run: &'a Run<'a>,
    /// What the caller sets, in order.
    features: &'a [Feature],
    gsub: Option<Layout<'a>>,
    gpos: Option<Layout<'a>>,
    checked: &'a Checked,
    /// Without any part if it doesn't count.
    gdef: Gdef<'a>,
    recipe: &'a Recipe,
    work: &'a Work,
    row: Row<'a>,
    /// The number of the entry at work, whose table, switches, joiners and
    /// syllables also bind the lookups that it calls.
    entry: u16,
    /// The number drawn last (`run.md`, Random alternates).
    drawn: u32,
    /// The input of the rule at work, behind that of the rules that called it.
    taken: Vec<Place>,
    /// What stands around the glyph of the try at work, for each side of a rule.
    lines: [Line; 3],
    /// What is known of the searches through long sets of rules.
    ends: Ends,
    /// The result: from the start of placing on, a glyph for each record, in
    /// the same order. Until [`position::settle`] a vertical run stands on a page
    /// turned a quarter, so that its line goes to the right.
    placed: Vec<ShapedGlyph>,
    /// What those glyphs hang and sit on.
    links: Links<'a>,
    /// For advances and outlines.
    scratch: &'a mut Scratch,
    /// What is known of the font from earlier runs. Without it every entry is
    /// tried at every glyph, and the result is the same.
    held: Option<Box<Held>>,
    /// What the box may do, apart from `work`: with one no run spends more than
    /// without.
    learning: Work,
    /// Whether a rule has asked for the run's size.
    sized: Cell<bool>,
}

impl<'a> Job<'a> {
    /// A job with an empty row.
    fn new(
        instance: &'a FaceInstance,
        run: &'a Run<'a>,
        features: &'a [Feature],
        checked: &'a Checked,
        recipe: &'a Recipe,
        work: &'a Work,
        scratch: &'a mut Scratch,
    ) -> Job<'a> {
        let font = instance.face().font().data();
        let layout = |place: &Option<Range<usize>>, positions| {
            let data = font.get(place.clone()?)?;
            Some(Layout { data, positions })
        };
        let gdef = checked.gdef.clone().and_then(|place| font.get(place));
        let gdef = gdef.and_then(|data| Gdef::parse(data).ok());
        let gdef = gdef.unwrap_or_default();
        Job {
            instance,
            run,
            features,
            gsub: layout(&checked.gsub, false),
            gpos: layout(&checked.gpos, true),
            checked,
            gdef,
            recipe,
            work,
            row: Row::new(gdef, work),
            entry: 0,
            drawn: 1,
            taken: Vec::new(),
            ends: Ends::default(),
            lines: Default::default(),
            placed: Vec::new(),
            links: Links::new(work),
            scratch,
            held: None,
            learning: work.share(),
            sized: Cell::new(false),
        }
    }

    /// Whether the run is turned round, and the text around it with it (`run.md`,
    /// Directions).
    #[inline]
    fn turned(&self) -> bool {
        self.run.direction != self.recipe.shaped
    }

    /// Those along the line.
    #[inline]
    fn advances(&self) -> Advances<'a> {
        match self.recipe.shaped.is_vertical() {
            true => self.instance.vertical_advances(),
            false => self.instance.advances(),
        }
    }

    /// The table of the entry at work.
    fn layout(&self) -> Option<Layout<'a>> {
        if self.entry < self.recipe.placing {
            self.gsub
        } else {
            self.gpos
        }
    }

    /// A lookup of that table with these flags, under the entry at work.
    fn open(&self, flags: u16, mark_set: u16) -> Option<Open<'a>> {
        let view = self.input(flags, mark_set);
        Some(Open {
            data: self.layout()?.data,
            outside: self.around(&view),
            view,
        })
    }

    /// What a lookup with these flags sees as its input under the entry at work.
    fn input(&self, flags: u16, mark_set: u16) -> View<'a> {
        let entry = &self.recipe.entries[usize::from(self.entry)];
        let filtered = flags & flag::USE_MARK_FILTERING_SET != 0;
        View {
            flags,
            marks: filtered.then(|| self.gdef.mark_set(mark_set)).flatten(),
            pass: entry.input,
            inside: entry.inside,
            switches: entry.switches,
        }
    }

    /// What a lookup sees before and after its `input`.
    fn around<'v>(&self, input: &View<'v>) -> View<'v> {
        View {
            pass: self.recipe.entries[usize::from(self.entry)].around,
            switches: 0,
            ..*input
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::layout::tests::coverage1;
    use crate::tables::tests::Bytes;
    use crate::test_fonts::bundled;

    fn view(flags: u16, marks: Option<&[u8]>) -> View<'_> {
        View {
            flags,
            marks,
            pass: hidden::ZWJ | hidden::OTHER,
            inside: false,
            switches: 0b110,
        }
    }

    #[test]
    fn flags_pass_over_the_classes_that_they_name() {
        let marks = coverage1(&[7]);
        let of = |class: u16, attachment: u8, glyph: u16| Record {
            class: class as u8,
            attachment,
            glyph,
            ..Record::default()
        };
        let base = of(glyph_class::BASE, 0, 1);
        let ligature = of(glyph_class::LIGATURE, 0, 2);
        let mark = of(glyph_class::MARK, 2, 7);
        let other = of(glyph_class::MARK, 0, 8);
        // Classes 0 and 4 are none of the three (G1).
        let (none, component) = (of(0, 0, 3), of(4, 0, 4));
        let all = [base, ligature, mark, other, none, component];
        // S2: ignoring marks wins, then the set, then the attachment class.
        let (set, class) = (flag::USE_MARK_FILTERING_SET, 0x0200);
        for (flags, marks, passed) in [
            (0, None, ""),
            (flag::RIGHT_TO_LEFT, None, ""),
            (flag::IGNORE_BASE_GLYPHS, None, "b"),
            (flag::IGNORE_LIGATURES, None, "l"),
            (flag::IGNORE_MARKS, None, "mo"),
            (flag::WHOLE_CLASSES, None, "blmo"),
            (class, None, "o"),
            (0x0300, None, "mo"),
            (set, Some(&marks[..]), "o"),
            (set | class | 0x0100, Some(&marks), "o"),
            (set | flag::IGNORE_MARKS, Some(&marks), "mo"),
            // A set that `GDEF` lacks is no set, and an empty one has no mark.
            (set | class, None, "o"),
            (set, Some(&[]), "mo"),
        ] {
            let view = view(flags, marks);
            let names = all.iter().zip("blmonc".chars());
            let found: String = names
                .filter(|(record, _)| view.passes(record))
                .map(|(_, name)| name)
                .collect();
            assert_eq!(found, passed, "flags {flags:#x}");
        }
    }

    #[test]
    fn a_view_tests_hidden_characters_and_switches_by_their_bits() {
        let view = view(0, None);
        let mut record = Record::default();
        assert!(!view.may_pass(&record) && !view.is_on(&record));
        for (as_what, passed) in [
            (hidden::ZWJ, true),
            (hidden::ZWNJ, false),
            (hidden::FIXED, false),
            (hidden::OTHER, true),
        ] {
            record.hidden = as_what;
            assert_eq!(view.may_pass(&record), passed);
        }
        for (switches, on) in [(0b001, false), (0b010, true), (0b101, true)] {
            record.switches = switches;
            assert_eq!(view.is_on(&record), on);
            assert!(
                View {
                    switches: 0,
                    ..view
                }
                .is_on(&record)
            );
        }
    }

    #[test]
    fn a_home_tells_a_ligature_from_what_belongs_to_it() {
        let home = |ligature, letter, letters| Home {
            ligature,
            letter,
            letters,
        };
        // None, a third piece, a ligature of two letters, its second letter's.
        for (home, ligature, at_home) in [
            (home(0, 0, 0), false, false),
            (home(0, 2, 0), false, false),
            (home(1, 0, 2), true, false),
            (home(1, 2, 0), false, true),
        ] {
            assert_eq!((home.is_ligature(), home.is_home()), (ligature, at_home));
        }
    }

    /// A recipe of two entries for lookup 0, one of each table.
    pub(super) fn recipe() -> Recipe {
        let entry = |inside, switches| Entry {
            switches,
            input: hidden::OTHER,
            around: hidden::OTHER | hidden::ZWJ,
            inside,
            ..Entry::default()
        };
        let setting = |tag, value, switch| Setting {
            tag: Tag::new(tag),
            value,
            switch,
            entries: 0..1,
        };
        Recipe {
            part: &recipe::DEFAULT,
            shaper: Shaper::Default,
            tag: None,
            shaped: Direction::LeftToRight,
            entries: vec![entry(true, 0b10), entry(false, 0)],
            subtables: vec![],
            placing: 1,
            steps: vec![],
            choices: vec![],
            settings: vec![setting(b"half", 1, 1), setting(b"half", 2, 2)],
            start: 0,
            morx: false,
            gpos: true,
            mark: false,
            kern: false,
            beside: false,
            indic: OnceLock::new(),
        }
    }

    #[test]
    fn a_job_reads_by_the_entry_at_work() {
        let instance = FaceInstance::new(bundled()[2].clone(), &[]);
        let font = instance.face().font();
        let run = Run {
            text: "a",
            range: 0..1,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        // `GSUB` counts, and `GPOS` doesn't.
        let checked = Checked {
            gsub: font.place(Tag::new(b"GSUB")),
            ..Checked::default()
        };
        let (recipe, work) = (recipe(), Work::of_run(1));
        let mut scratch = Scratch::default();
        let mut job = Job::new(&instance, &run, &[], &checked, &recipe, &work, &mut scratch);
        assert_eq!((job.row.len(), job.drawn), (0, 1));
        assert!(!job.gdef.has_glyph_classes());
        let data = job.layout().map(|layout| layout.data);
        assert_eq!(data, font.table(Tag::new(b"GSUB")));
        assert!(data.is_some());

        // A `GDEF` of version 1.2 whose only mark glyph set covers glyph 9.
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(2).u32(0).u32(0).u16(14);
        gdef.u16(1).u16(1).u32(8).bytes(&coverage1(&[9]));
        job.gdef = Gdef::parse(&gdef.0).expect("a sound table");
        let filters = flag::USE_MARK_FILTERING_SET;
        let input = job.input(filters, 0);
        let around = job.around(&input);
        assert_eq!((input.pass, around.pass), (hidden::OTHER, 9));
        assert_eq!((input.switches, around.switches), (0b10, 0));
        assert!(input.inside && around.inside);
        assert_eq!(
            (input.marks, around.marks),
            (Some(&gdef.0[22..]), input.marks)
        );
        assert_eq!(job.input(filters, 1).marks, None);
        assert_eq!(job.input(0, 0).marks, None);

        job.entry = 1;
        assert!(job.layout().is_none() && job.open(0, 0).is_none());
        assert!(!job.input(0, 0).inside);
    }

    #[test]
    fn a_setting_is_found_by_its_tag() {
        let recipe = recipe();
        let first = recipe.setting(b"half").map(|setting| setting.value);
        assert_eq!(first, Some(1));
        assert_eq!(recipe.settings_of(Tag::new(b"half")).len(), 2);
        assert_eq!(recipe.setting(b"haln"), None);
        assert_eq!(recipe.setting(b"abvm"), None);
    }
}
