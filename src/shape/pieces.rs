//! What a recipe's runs keep of text that they have shaped, so that the next
//! ones put its glyphs together without a lookup.
//!
//! A run falls into *pieces*: stretches of its text whose glyphs come out the
//! same whatever stands beside them, but for what a pair of glyphs adds to an
//! advance. A piece is one *letter*, a character with the form that its
//! neighbours give it, or the letters that a rule, a cluster or a syllable has
//! joined.
//!
//! The proof that this gives what the lookups would: take a run whose pieces are
//! all known, and also each with the one beside it, from runs in which no try
//! that began in one of the two looked past the other. Go through the tries of
//! the lookups in their order. If all before one have done to each piece what
//! they did when it was learnt, this one sees what it saw then, as it looks no
//! farther than the piece beside its own. So it does the same. A try that looks
//! farther, or that changes one piece for what stands in another, has joined
//! them when they were learnt.
//!
//! Two pieces needn't have stood side by side before. The tries that look across the
//! break between them see only the glyphs near it: a *side* of each piece, which is
//! what these were from entry to entry. Where two pieces with the same sides have
//! stood, and no try across the break looked past a side, these do as those did.
//!
//! For that a side has to show every try of its own piece that looks across, with all
//! that it sees of the piece. How far from the break these begin shows in any run that
//! has the piece, as up to its first look across nothing beside the piece decides what
//! a try does. So a side takes in as many glyphs as they saw in the first such run.
//! Where others see more, the two pieces have to be known themselves. An entry's try
//! sees the glyphs behind it as they were before the entry, and those before it as they
//! are after it. Which of them begin a try shows as well, as a side has for each glyph
//! that a try took or made with others which one of these it is. Such a try may leave
//! more glyphs than it took, or fewer, so a side takes in as many more.

use std::collections::HashSet;
use std::mem::replace;
use std::ops::Range;
use std::str::Chars;

use self::lesson::{Part, learn};
use super::ledger::{Ledger, Sets, make_room};
use super::read::before;
use super::run::{Asked, Learnt};
use super::script::indic::goes_on;
use super::script::joining::{Letters, joins};
use super::work::Work;
use super::{Direction, Feature, Recipe, Run, ShapedGlyph, Shaper};
use crate::lookup::Seed;
use crate::unicode::props::{self, JoiningType};

mod lesson;

/// How many characters around an unknown place are learnt from with it at first and
/// at most, if the pieces beside it don't do.
const NEAREST: usize = 8;
const FARTHEST: usize = 128;

/// The bytes of a lesson, about, and how many pieces are looked through for more of it
/// for each unknown one.
const LESSON: usize = 512;
const GAP: usize = 24;

/// The work of a lesson beside what its text costs, in sixteenths of a unit.
const ROUND: u64 = 400;

/// Fast read-only assembly of `asked` from already-known `pieces`. Returns `None` if any piece
/// is missing, full, or cannot use pieces. Caller must ensure the recipe is piece-eligible and
/// `run.direction == recipe.shaped` and all features are unranged. O(characters + glyphs).
pub(super) fn put_together_read(
    asked: &Asked,
    learning: &Work,
    pieces: &Pieces,
) -> Option<Vec<ShapedGlyph>> {
    let run = asked.run;
    let text = &run.text[run.range.clone()];
    if !text.starts_with(begins_well)
        || (asked.recipe.part.shaper == Shaper::Indic && before(run).next().is_some_and(goes_on))
    {
        return None;
    }
    let cap = if text.is_ascii() {
        text.len()
    } else {
        (text.len() / 2 + 1).max(4)
    };
    let mut glyphs = Vec::with_capacity(cap);
    let mut walk = Walk::START;
    let mut doubt = None;
    let steps = Steps::new(asked, pieces, &walk, learning);
    let down = asked.recipe.shaped.is_vertical();
    steps.put(down, &mut walk, &mut glyphs, &mut doubt).ok()?;
    if glyphs.first().is_some_and(|first| first.cluster != 0) {
        return None;
    }
    if asked.recipe.shaped == Direction::RightToLeft {
        glyphs.reverse();
    }
    Some(glyphs)
}

/// Whether `recipe` itself permits piece assembly (independent of run text or features). O(choices).
pub(super) fn recipe_pieceable(
    checked: &super::Checked,
    instance: &crate::face::FaceInstance,
    recipe: &Recipe,
) -> bool {
    !recipe.morx
        && !(recipe.kern
            && checked
                .kern(&instance.face().font())
                .is_some_and(|k| k.across))
        && recipe
            .choices
            .iter()
            .all(|choice| choice.alternate.is_some())
}

/// The glyphs of the run that is asked for, put together from the pieces of text
/// that are held. Those that aren't are learnt from lessons first, by the work that
/// `learning` has. `None` if nothing is held yet, or the run is none for that.
/// O(characters + glyphs), and what the lessons cost.
pub(super) fn put_together(
    asked: &Asked,
    features: &[Feature],
    learning: &Work,
    learnt: &mut Learnt,
) -> Option<Vec<ShapedGlyph>> {
    let pieces = learnt.pieces.as_mut()?;
    if !falls_into_pieces(asked, features) {
        return None;
    }
    // The run that filled it went by its lookups.
    if pieces.is_full() {
        pieces.clear();
    }
    let run = asked.run;
    let text = &run.text[run.range.clone()];
    let mut glyphs = Vec::with_capacity(text.chars().count());
    let mut walk = Walk::START;
    // Where it stood at each unknown place so far and in front of the piece before it.
    let mut stops: Vec<Point> = Vec::new();
    // The last of these, the end of what has been learnt from, and how many characters
    // around the unknown ones have been with them.
    let (mut last, mut end, mut around, mut taught) = ((usize::MAX, false), 0, 0, false);
    loop {
        let pieces = learnt.pieces.as_ref()?;
        let mut doubt = None;
        let steps = Steps::new(asked, pieces, &walk, learning);
        let down = asked.recipe.shaped.is_vertical();
        let known = match steps.put(down, &mut walk, &mut glyphs, &mut doubt) {
            Ok(()) => break,
            Err(Stop::Unknown { known }) => known,
            Err(Stop::Astray) => {
                let here = walk.at;
                while walk.at == here {
                    let point = stops.pop().unwrap_or(Point::START);
                    walk = point.walk;
                    glyphs.truncate(point.glyphs);
                    if let (Some(own), Some(last)) = (glyphs.last_mut(), point.last) {
                        *own = last;
                    }
                }
                // About a third of a unit for each character.
                learning.pass(5 * (here - walk.at) as u64);
                continue;
            }
        };
        stops.extend(doubt);
        stops.push(Point::of(&walk, &glyphs));
        learning.pass(ROUND);
        // A lesson that showed nothing of the place had too little around it.
        let here = (walk.at, known);
        around = match around {
            _ if here == last && around >= FARTHEST => {
                return None;
            }
            _ if here == last => (2 * around).max(NEAREST),
            _ if walk.at >= end => 0,
            _ => around,
        };
        last = here;
        let gap = if around > 0 { 1 } else { GAP };
        let steps = Steps::new(asked, pieces, &walk, learning);
        let mut unknown = steps.unknown(text, &walk, gap);
        for part in &mut unknown {
            *part = widened(asked, part.clone(), around, learning);
        }
        end = unknown.last()?.end;
        taught = true;
        if !learn(asked, &unknown, learning, learnt) {
            return None;
        }
    }
    // Once runs need no lessons, the box for lookups is no longer kept.
    if taught {
        learnt.quiet = 0;
    } else {
        learnt.quiet = learnt.quiet.saturating_add(1);
        if learnt.quiet >= 4 {
            learnt.held = None;
        }
    }
    // What takes out the run's first glyph hands its cluster on to the next one.
    if glyphs.first().is_some_and(|first| first.cluster != 0) {
        return None;
    }
    if asked.recipe.shaped == Direction::RightToLeft {
        glyphs.reverse();
    }
    Some(glyphs)
}

/// The `part` of the run's text with `around` more letters on both sides. The form of
/// a letter hangs on one on each side of it at least. O(characters added), by `work`.
fn widened(asked: &Asked, part: Range<usize>, around: usize, work: &Work) -> Range<usize> {
    let text = &asked.run.text[asked.run.range.clone()];
    let forms = has_forms(asked.recipe, asked.run);
    let around = around.max(forms.into());
    let is_letter = |&(_, character): &(usize, char)| {
        work.pass(1);
        !forms || props::get(character).joining_type != JoiningType::T
    };
    let before = text[..part.start].char_indices().rev().filter(is_letter);
    let mut behind = text[part.end..].char_indices().filter(is_letter);
    let start = before.take(around).last().map_or(part.start, |(at, _)| at);
    start
        ..behind
            .nth(around)
            .map_or(text.len(), |(at, _)| part.end + at)
}

/// Whether the glyphs of the run can be put together from pieces of its text. They
/// can't where something else decides. O(features).
fn falls_into_pieces(asked: &Asked, features: &[Feature]) -> bool {
    let (run, recipe) = (asked.run, asked.recipe);
    !recipe.morx
        && !(recipe.kern && kerns_across(asked))
        && run.direction == recipe.shaped
        && features.iter().all(|feature| feature.range.is_none())
        && (recipe.choices.iter()).all(|choice| choice.alternate.is_some())
        && run.text[run.range.clone()].starts_with(begins_well)
        && !(recipe.part.shaper == Shaper::Indic && before(run).next().is_some_and(goes_on))
}

/// Whether a run that begins with `first` goes on from nothing that isn't there. O(1).
fn begins_well(first: char) -> bool {
    let first = props::get(first);
    !(first.general_category.is_mark() || first.joining_type == JoiningType::T)
}

/// Whether the table `kern` can move glyphs up or down, which stay so until another
/// pair moves them back.
fn kerns_across(asked: &Asked) -> bool {
    let kerning = asked.checked.kern(&asked.instance.face().font());
    kerning.is_some_and(|kerning| kerning.across)
}

/// Whether the letters of `run` have forms.
fn has_forms(recipe: &Recipe, run: &Run) -> bool {
    matches!(recipe.part.shaper, Shaper::Arabic | Shaper::Universal) && joins(run.script)
}

/// The letters of a run, each with its first byte and its key.
enum Keys<'a> {
    /// Their keys are the characters.
    Plain(Chars<'a>, usize),
    Formed(Letters<'a>),
}

impl<'a> Keys<'a> {
    /// Those from the byte `at` on. O(characters before that that joining passes
    /// over), by `work`.
    fn new(asked: &Asked<'a>, at: usize, work: &Work) -> Keys<'a> {
        let run = asked.run;
        match has_forms(asked.recipe, run) {
            true => Keys::Formed(Letters::new(run, at, work)),
            false => Keys::Plain(run.text[run.range.start + at..run.range.end].chars(), at),
        }
    }
}

impl Iterator for Keys<'_> {
    type Item = (usize, u32);

    #[inline(always)]
    fn next(&mut self) -> Option<(usize, u32)> {
        match self {
            Keys::Plain(characters, behind) => {
                let (character, at) = (characters.next()?, *behind);
                *behind += character.len_utf8();
                Some((at, character.into()))
            }
            Keys::Formed(letters) => letters.next(),
        }
    }
}

/// The number of a piece. 0 is none.
type Number = u16;

/// Set in the number of a side if nothing looks across it, and in the number of a
/// letter if that holds for both: of two such side by side nothing has to be known.
const SHUT: Number = 1 << 15;

/// The end of a run, on both sides, is a piece without glyphs, and has a side of its
/// own.
const EDGE: Number = 1;

/// The glyphs of a piece at most, so that a run has no more for each character than
/// [`Work::allows`].
const MOST: usize = 400;

/// Two pieces side by side, as [`Pieces::links`] has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    /// They stay apart. The first one's last glyph has `sum` more advance, and a
    /// break between them is unsafe if `flag`.
    Apart { flag: bool, sum: i16 },
    /// They are the piece of this number, or its start.
    Joined(Number),
}

const APART: Link = Link::Apart {
    flag: false,
    sum: 0,
};

impl Link {
    fn read(value: u32) -> Link {
        match value >> 30 {
            1 => Link::Joined(value as u16),
            _ => Link::Apart {
                flag: value >> 16 & 1 != 0,
                sum: value as i16,
            },
        }
    }

    fn value(self) -> u32 {
        match self {
            Link::Apart { flag, sum } => u32::from(flag) << 16 | u32::from(sum as u16),
            Link::Joined(number) => 1 << 30 | u32::from(number),
        }
    }
}

/// Flags on a [`Piece`].
const KNOWN: u8 = 1;
const LEADS: u8 = 1 << 1;
const JOINS: u8 = 1 << 2;

#[derive(Clone, Copy, Debug, Default)]
struct Piece {
    /// Where its glyphs stand in [`Pieces::glyphs`], in the order of the text.
    start: u32,
    count: u16,
    /// Bits of [`KNOWN`], [`LEADS`] and [`JOINS`].
    flags: u8,
    /// The numbers of its first and its last side, or 0.
    sides: [Number; 2],
}

impl Piece {
    /// Whether it has been seen as a piece, and not only as the start of one.
    fn is_known(self) -> bool {
        self.flags & KNOWN != 0
    }

    /// Whether [`Pieces::links`] has it by its number with what stands behind it.
    fn leads(self) -> bool {
        self.flags & LEADS != 0
    }
}

/// The number of each letter, by its key, in blocks of 16 keys.
#[derive(Debug)]
struct Numbers {
    /// The place of a block, by the bits of its keys above the lowest 4: of those
    /// below [`NEAR`] here, and of the others in `far`.
    near: Vec<u16>,
    far: Ledger,
    /// The first one is empty, and stands for those that aren't there.
    blocks: Vec<[Number; 16]>,
}

/// The blocks kept in a flat array (`U+0000..U+7FFF` for plain keys, and
/// `U+0000..U+07FF` for formed keys).
const NEAR: usize = 2048;

impl Numbers {
    fn new(seed: Seed) -> Numbers {
        Numbers {
            near: Vec::new(),
            far: Ledger::new(seed),
            blocks: vec![[0; 16]],
        }
    }

    fn bytes(&self) -> usize {
        self.near.capacity() * size_of::<u16>()
            + self.far.bytes()
            + self.blocks.capacity() * size_of::<[Number; 16]>()
    }

    /// The number of the letter with the key `key`, 0 if it has none. O(1).
    #[inline(always)]
    fn get(&self, key: u32) -> Number {
        let block = match self.near.get(key as usize >> 4) {
            Some(&block) => block.into(),
            None => self.far.get(key >> 4).unwrap_or(0) as usize,
        };
        self.blocks[block][key as usize & 15]
    }

    /// Gives a letter its number. False if there is no room. O(1), but for the
    /// blocks before a new one.
    fn put(&mut self, key: u32, number: Number) -> bool {
        let at = key as usize >> 4;
        let known = match self.near.get(at) {
            Some(&block) => block.into(),
            None => self.far.get(at as u32).unwrap_or(0) as usize,
        };
        let block = if known == 0 { self.blocks.len() } else { known };
        if known == 0 {
            if at < NEAR {
                if at >= self.near.len() {
                    self.near.reserve_exact(at + 1 - self.near.len());
                    self.near.resize(at + 1, 0);
                }
                self.near[at] = block as u16;
            } else if !self.far.put(at as u32, block as u32) {
                return false;
            }
            make_room(&mut self.blocks, 1);
            self.blocks.push([0; 16]);
        }
        self.blocks[block][key as usize & 15] = number;
        true
    }
}

#[derive(Debug)]
pub(super) struct Pieces {
    letters: Numbers,
    /// The [`Link`] of two pieces, by their numbers or by those of their sides.
    links: Ledger,
    /// What a lesson tells of each side, from the number behind [`EDGE`] on.
    sides: Sets,
    list: Vec<Piece>,
    /// Their clusters count from the piece's first byte.
    glyphs: Vec<Packed>,
    /// The bytes that it may hold.
    most: usize,
}

/// A glyph of a piece.
#[derive(Clone, Copy, Debug)]
struct Packed {
    glyph: u16,
    /// From the piece's first byte on, and [`UNSAFE`].
    cluster: u16,
    /// Along the line, as in [`ShapedGlyph`].
    advance: i16,
    offset: [i16; 2],
}

/// Set in a packed cluster if a break before it is unsafe. At the piece's start its
/// neighbour decides that.
const UNSAFE: u16 = 1 << 15;

impl Packed {
    /// `None` if a value is too large, or an advance stands across the line, as none
    /// in a sound font does.
    fn new(glyph: &ShapedGlyph, start: u32, down: bool) -> Option<Packed> {
        let cluster = u16::try_from(glyph.cluster - start).ok()?;
        let flag = if glyph.unsafe_to_break && cluster > 0 {
            UNSAFE
        } else {
            0
        };
        let (along, across) = match down {
            true => (glyph.y_advance, glyph.x_advance),
            false => (glyph.x_advance, glyph.y_advance),
        };
        let narrow = |value: i32| i16::try_from(value).ok();
        (cluster < UNSAFE && across == 0).then_some(Packed {
            glyph: glyph.glyph,
            cluster: cluster | flag,
            advance: narrow(along)?,
            offset: [narrow(glyph.x_offset)?, narrow(glyph.y_offset)?],
        })
    }

    /// The glyph in a run where its piece begins at `start`, with a `flag` if a
    /// break there is unsafe.
    #[inline(always)]
    fn unpack(&self, start: u32, flag: bool, down: bool) -> ShapedGlyph {
        let (x_advance, y_advance) = match down {
            true => (0, self.advance.into()),
            false => (self.advance.into(), 0),
        };
        ShapedGlyph {
            glyph: self.glyph,
            cluster: start + u32::from(self.cluster & !UNSAFE),
            x_advance,
            y_advance,
            x_offset: self.offset[0].into(),
            y_offset: self.offset[1].into(),
            unsafe_to_break: self.cluster >= UNSAFE || flag && self.cluster == 0,
        }
    }
}

/// How far a run is put together.
#[derive(Clone, Copy)]
struct Walk {
    /// The last piece whose glyphs are out, and its first byte.
    before: Number,
    before_at: usize,
    /// The first byte behind it.
    at: usize,
}

/// Why a walk stops before the end of its run.
#[derive(Debug)]
enum Stop {
    /// What stands behind it is unknown: the piece, or if that is `known` what it
    /// does to the one before it.
    Unknown { known: bool },
    /// Two pieces that are out already join by now.
    Astray,
}

/// The key of two pieces side by side, or of two sides, never 0.
fn key(first: Number, second: Number) -> u32 {
    u32::from(first & !SHUT) << 16 | u32::from(second & !SHUT)
}

/// Set in the key of two sides.
const SIDES: u32 = 1 << 31;

/// Where a walk can be taken up again.
#[derive(Clone, Copy)]
struct Point {
    walk: Walk,
    /// How many glyphs are out, and the last one of them.
    glyphs: usize,
    last: Option<ShapedGlyph>,
}

impl Point {
    const START: Point = Point {
        walk: Walk::START,
        glyphs: 0,
        last: None,
    };

    fn of(walk: &Walk, glyphs: &[ShapedGlyph]) -> Point {
        Point {
            walk: *walk,
            glyphs: glyphs.len(),
            last: glyphs.last().copied(),
        }
    }
}

impl Walk {
    const START: Walk = Walk {
        before: EDGE,
        before_at: 0,
        at: 0,
    };
}

impl Pieces {
    /// None yet, for `most` bytes.
    pub fn new(most: usize) -> Pieces {
        let seed = Seed::new();
        let edge = Piece {
            flags: KNOWN,
            sides: [EDGE | SHUT; 2],
            ..Piece::default()
        };
        Pieces {
            letters: Numbers::new(seed),
            links: Ledger::new(seed),
            sides: Sets::new(seed),
            list: vec![Piece::default(), edge],
            glyphs: Vec::new(),
            most,
        }
    }

    pub fn bytes(&self) -> usize {
        self.letters.bytes()
            + self.links.bytes()
            + self.sides.bytes()
            + self.list.capacity() * size_of::<Piece>()
            + self.glyphs.capacity() * size_of::<Packed>()
    }

    /// What is known of these two pieces themselves. O(1).
    #[inline(always)]
    fn link(&self, first: Number, second: Number) -> Option<Link> {
        if first & second & SHUT != 0 {
            return Some(APART);
        }
        self.links.get(key(first, second)).map(Link::read)
    }

    /// What is known of two pieces by their sides. O(1).
    fn link_of_sides(&self, first: Number, second: Number) -> Option<Link> {
        let sides = |number: Number| self.list[usize::from(number & !SHUT)].sides;
        let (first, second) = (sides(first)[1], sides(second)[0]);
        if first & second & SHUT != 0 {
            return Some(APART);
        }
        let known = first & !SHUT != 0 && second & !SHUT != 0;
        let link = known.then(|| self.links.get(SIDES | key(first, second)));
        link.flatten().map(Link::read)
    }

    /// A new piece, of which nothing is known yet.
    fn new_piece(&mut self) -> Option<Number> {
        let number = Number::try_from(self.list.len()).ok()?;
        if number & SHUT != 0 || self.is_full() {
            return None;
        }
        make_room(&mut self.list, 1);
        self.list.push(Piece::default());
        Some(number)
    }

    /// Whether nothing is kept yet.
    fn is_empty(&self) -> bool {
        self.list.len() == 1 + usize::from(EDGE)
    }

    /// Whether no more may be kept.
    pub(super) fn is_full(&self) -> bool {
        self.bytes() >= self.most || self.list.len() >= usize::from(SHUT)
    }

    /// Forgets everything.
    fn clear(&mut self) {
        *self = Pieces::new(self.most);
    }

    /// The number of the letter with the key `key`.
    fn letter(&mut self, key: u32) -> Option<Number> {
        match self.letters.get(key) {
            0 => {
                let number = self.new_piece()?;
                self.letters.put(key, number).then_some(number)
            }
            number => Some(number),
        }
    }

    /// The number of the piece that `first` and the letter `second` behind it are, or
    /// begin, or 0 if they aren't known to join. O(1).
    fn known_to_join(&self, first: Number, second: Number) -> Number {
        match self.links.get(key(first, second)).map(Link::read) {
            Some(Link::Joined(number)) => number,
            _ => 0,
        }
    }

    /// As [`Pieces::known_to_join`], but they do by now. `letter` is the key of `first`
    /// if it is a single letter, so its [`SHUT`] bit is cleared if set. `None` if there
    /// is no room. O(1).
    fn joined(&mut self, first: Number, letter: Option<u32>, second: Number) -> Option<Number> {
        let known = self.known_to_join(first, second);
        let number = match known {
            0 => {
                let number = self.new_piece()?;
                let link = Link::Joined(number).value();
                if !self.links.put(key(first, second), link) {
                    return None;
                }
                number
            }
            known => known,
        };
        let piece = &mut self.list[usize::from(first & !SHUT)];
        piece.flags |= LEADS | JOINS;
        piece.sides[1] &= !SHUT;
        if first & SHUT != 0
            && let Some(letter) = letter
        {
            self.letters.put(letter, first & !SHUT);
        }
        Some(number)
    }

    /// Gives the piece `number` the side `at`, first or last, that `side` tells, unless
    /// it has one. Nothing ever looks across the break from there if it is `shut`.
    /// O(side).
    fn tell(
        &mut self,
        number: Number,
        at: usize,
        shut: bool,
        side: Option<impl FnOnce() -> Option<Vec<u32>>>,
    ) {
        let piece = &mut self.list[usize::from(number & !SHUT)];
        if piece.sides[at] & !SHUT != 0 {
            return;
        }
        if shut && (at == 0 || piece.flags & JOINS == 0) {
            piece.sides[at] = SHUT;
        }
        let told = side.and_then(|side| side());
        if let Some(told) = told.filter(|_| !self.is_full())
            && let Some(side) = self.sides.keep(&told)
            && side < SHUT - EDGE - 1
        {
            self.list[usize::from(number & !SHUT)].sides[at] |= side + EDGE + 1;
        }
    }

    /// How many glyphs of its piece the side `number` takes in. O(1).
    fn reach(&self, number: Number) -> u32 {
        match number.checked_sub(EDGE + 1) {
            Some(side) => self.sides.get(side)[0],
            None => u32::MAX,
        }
    }

    /// Keeps how two pieces stand side by side: by their sides if the tries across the
    /// break `saw` no more of them, or else by the pieces themselves. That is also how
    /// two `letters` are looked up, as most text is made of them. O(1).
    fn put_link(&mut self, pieces: [Number; 2], link: Link, letters: bool, saw: [u32; 2]) {
        let side = |place: usize| {
            let piece = usize::from(pieces[place] & !SHUT);
            self.list[piece].sides[1 - place]
        };
        let sides = [side(0), side(1)];
        if sides[0] & sides[1] & SHUT != 0 {
            return;
        }
        let shows = |place: usize| {
            let side = sides[place] & !SHUT;
            side != 0 && saw[place] <= self.reach(side)
        };
        let own = letters || !shows(0) || !shows(1);
        if own {
            self.list[usize::from(pieces[0] & !SHUT)].flags |= LEADS;
        }
        let key = match own {
            true => key(pieces[0], pieces[1]),
            false => SIDES | key(sides[0], sides[1]),
        };
        self.links.put(key, link.value());
    }

    /// Closes the letter `number`, whose key is `key`, if both its sides are shut. O(1).
    fn shut(&mut self, key: u32, number: Number) {
        let [first, last] = self.list[usize::from(number & !SHUT)].sides;
        if first & last & SHUT != 0 {
            self.letters.put(key, number | SHUT);
        }
    }

    /// Keeps the glyphs of the pieces that a run has fallen into: `glyphs` are
    /// those of the run in the order of the text. `None` if one can't be packed, or a
    /// piece has too many. O(glyphs).
    fn keep(&mut self, parts: &[Part], mut glyphs: &[ShapedGlyph], down: bool) -> Option<()> {
        for (at, part) in parts.iter().enumerate() {
            let end = parts.get(at + 1).map_or(u32::MAX, |next| next.start);
            let own = glyphs.iter().position(|glyph| glyph.cluster >= end);
            let own = glyphs.split_off(..own.unwrap_or(glyphs.len()))?;
            let number = usize::from(part.number & !SHUT);
            if self.list[number].is_known() || number == 0 {
                continue;
            }
            if own.len() > MOST || self.is_full() {
                return None;
            }
            let piece = &mut self.list[number];
            piece.start = self.glyphs.len() as u32;
            piece.count = own.len() as u16;
            make_room(&mut self.glyphs, own.len());
            for glyph in own {
                self.glyphs.push(Packed::new(glyph, part.start, down)?);
            }
            piece.flags |= KNOWN;
        }
        Some(())
    }
}

/// The pieces that a run falls into, one after the other, as far as they are known.
struct Steps<'a> {
    pieces: &'a Pieces,
    letters: Keys<'a>,
    /// The bytes of the run.
    end: usize,
    /// The first byte of the next piece, its first letter, and what is known of that
    /// one and the piece before it.
    at: usize,
    own: Number,
    link: Option<Link>,
    /// The number of that piece, or 0 if there is none.
    before: Number,
    /// Whether the last piece can come out otherwise than beside others: from right to
    /// left a mark there begins a pair of the table `kern`.
    ends: bool,
}

/// A piece of a run.
struct Step {
    /// Its first byte, and the first one behind it.
    at: usize,
    end: usize,
    /// 0 if one of its letters is unknown.
    own: Number,
    piece: Piece,
    /// What is known of it and the piece before it.
    link: Option<Link>,
    /// Whether it may still turn out to go on.
    open: bool,
}

impl<'a> Steps<'a> {
    /// Those from `walk` on. As [`Keys::new`].
    fn new(asked: &Asked<'a>, pieces: &'a Pieces, walk: &Walk, work: &Work) -> Steps<'a> {
        let mut steps = Steps {
            pieces,
            letters: Keys::new(asked, walk.at, work),
            end: asked.run.range.len(),
            // The start of the run is a piece, or begins one.
            at: 0,
            own: EDGE,
            link: Some(APART),
            before: 0,
            ends: asked.recipe.kern && asked.recipe.shaped == Direction::RightToLeft,
        };
        if walk.before != EDGE {
            (steps.at, steps.own) = steps.letter();
            steps.link = pieces.link(walk.before, steps.own);
            steps.before = walk.before;
        }
        steps
    }

    /// The first byte and the number of the next letter, or of the end. O(1).
    #[inline(always)]
    fn letter(&mut self) -> (usize, Number) {
        match self.letters.next() {
            Some((at, key)) => (at, self.pieces.letters.get(key)),
            None => (self.end, EDGE),
        }
    }

    /// The next piece, which goes on as far as its letters are known to join.
    /// O(its letters).
    #[inline(always)]
    fn next(&mut self) -> Step {
        let Steps {
            pieces,
            at,
            mut own,
            mut link,
            before,
            ..
        } = *self;
        let mut grown = false;
        let (behind, number, ahead) = loop {
            let (behind, number) = self.letter();
            // Most pieces of more letters are known by their sides alone.
            let leads = !grown || pieces.list[usize::from(own)].leads();
            let ahead = leads.then(|| pieces.link(own, number)).flatten();
            if let Some(Link::Joined(joined)) = ahead {
                (own, grown) = (joined, true);
                if behind < self.end {
                    continue;
                }
            }
            break (behind, number, ahead);
        };
        if grown && before != 0 {
            link = pieces.link_of_sides(before, own);
            link = link.or_else(|| pieces.link(before, own));
        }
        (self.at, self.own, self.link, self.before) = (behind, number, ahead, own);
        Step {
            at,
            end: behind,
            own,
            piece: pieces.list[usize::from(own & !SHUT)],
            link: link.or_else(|| pieces.link_of_sides(before, own)),
            open: ahead.is_none(),
        }
    }

    /// Puts the glyphs of the pieces behind `out`, in the order of the text, and takes
    /// `walk` along. The run may go `down` the page. `doubt` becomes the point in front
    /// of the last piece that may still turn out to go on. O(letters + glyphs).
    #[inline(always)]
    fn put(
        mut self,
        down: bool,
        walk: &mut Walk,
        out: &mut Vec<ShapedGlyph>,
        doubt: &mut Option<Point>,
    ) -> Result<(), Stop> {
        if let Some(Link::Joined(_)) = self.link {
            return Err(Stop::Astray);
        }
        loop {
            let step = self.next();
            let known = step.piece.is_known();
            let Some(Link::Apart { flag, sum }) = step.link.filter(|_| known) else {
                return Err(Stop::Unknown { known });
            };
            if step.open {
                *doubt = Some(Point::of(walk, out));
            }
            if sum != 0
                && let Some(last) = out.last_mut()
            {
                match down {
                    true => last.y_advance = last.y_advance.wrapping_sub(sum.into()),
                    false => last.x_advance = last.x_advance.wrapping_add(sum.into()),
                }
            }
            let Piece { start, count, .. } = step.piece;
            let glyphs = &self.pieces.glyphs[start as usize..][..count.into()];
            out.extend(
                glyphs
                    .iter()
                    .map(|glyph| glyph.unpack(step.at as u32, flag, down)),
            );
            *walk = Walk {
                before: step.own,
                before_at: step.at,
                at: step.end,
            };
            // Where the run's end counts, it comes behind the last piece, unless that one
            // has taken it in.
            let ended = !self.ends || matches!(self.link, Some(Link::Joined(_)));
            if step.end == self.end && (ended || step.at == self.end) {
                return Ok(());
            }
        }
    }

    /// The parts of the `text` from `walk` on that have something unknown, each with the
    /// pieces beside it, but for closed letters ([`SHUT`]) beside one of which nothing is
    /// known: about a [`LESSON`], or fewer if more than `gap` known ones for each stand
    /// between them. The same unknown pieces come once. O(letters).
    fn unknown(mut self, text: &str, walk: &Walk, gap: usize) -> Vec<Range<usize>> {
        if self.pieces.is_empty() {
            let mut ends = (0..=text.len().min(LESSON)).rev();
            let end = ends.find(|&end| text.is_char_boundary(end));
            return Vec::from_iter(end.map(|end| 0..end));
        }
        // The first byte of the piece before the one at work, its number, and whether it is
        // known.
        let (mut before, mut first, mut known) = (walk.before_at, walk.before, true);
        // How many bytes are unknown, and how many pieces may still be looked at.
        let (mut bytes, mut left) = (0, gap);
        // The last part without the known pieces beside what is unknown, if it has any
        // that is, and those of the others.
        let (mut own, mut others) = (walk.before_at..walk.at, HashSet::new());
        let mut parts = vec![own.clone()];
        loop {
            let step = self.next();
            left -= 1;
            let apart = matches!(step.link, Some(Link::Apart { .. }));
            let is_alone = |new: Number, beside: Number| new == 0 && beside & SHUT != 0;
            let enough = if known {
                apart
            } else {
                is_alone(first, step.own)
            };
            if !(step.piece.is_known() && enough) {
                let from = if is_alone(step.own, first) {
                    step.at
                } else {
                    before
                };
                match parts.last_mut() {
                    Some(last) if last.end >= from => last.end = step.end,
                    _ => {
                        parts.push(from..step.end);
                        own = if step.piece.is_known() {
                            before
                        } else {
                            step.at
                        }..step.end;
                    }
                }
                if !step.piece.is_known() {
                    own.end = step.end;
                }
                bytes += step.end - step.at;
                left += gap;
            } else if !own.is_empty() && !others.insert(&text[replace(&mut own, 0..0)]) {
                parts.pop();
            }
            if step.end == self.end || left == 0 || bytes > LESSON {
                return parts;
            }
            (before, first, known) = (step.at, step.own, step.piece.is_known());
        }
    }
}

#[cfg(test)]
mod tests;
