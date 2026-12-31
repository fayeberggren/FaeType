//! What Unicode says of a text, one character after the other: where a cluster
//! begins, where a line may end, and what is white space.

use super::itemize::is_own;
use super::shaped::{BOX, is_break, is_space};
use super::spacing;
use crate::shape::{CONTEXT, is_default_ignorable};
use crate::unicode::props::{
    BidiClass, Class, GeneralCategory, GraphemeBreak, JoiningGroup, JoiningType, LineBreak, Place,
    Script,
};
use crate::unicode::segment::{self, Cell, GRAPHEMES, lines};

/// A line may end before the character.
pub const OPPORTUNITY: u16 = 1;
/// What follows says whether it may.
pub const HOLD: u16 = 2;
/// It may end where that was last said.
pub const HELD: u16 = 4;
/// The character goes on with the cluster before it.
pub const INSIDE: u16 = 8;
/// The character ends its line, or the text does.
pub const ENDS: u16 = 16;
/// White space begins to hang.
pub const HANGS: u16 = 32;
/// It has hung up to the character.
pub const AFTER: u16 = 64;
/// Letter spacing goes between what was before and the character.
pub const GAP: u16 = 128;

/// How a paragraph is read.
pub mod way {
    /// It is Chinese or Japanese.
    pub const EAST: u8 = 1;
    /// Something in it has letter spacing.
    pub const SPACED: u8 = 2;
    /// It has marks.
    pub const MARKED: u8 = 4;
    /// It has none, and one face.
    pub const ALONE: u8 = 8;
    /// It has none, and its text has more than one face or size.
    pub const MIXED: u8 = 16;
    /// What stands here is a box or a tab, which no glyph is drawn for.
    pub const MUTE: u8 = 32;
    /// Its marks say where its runs turn, and nothing else.
    pub const TURNED: u8 = 64;
    /// Its bidi level differs from the paragraph's base level.
    pub const OFF_LEVEL: u8 = 128;
}

/// The last cluster was a soft hyphen.
const SHY: u8 = 2;
/// White space hangs.
const HUNG: u8 = 4;
/// A dictionary has a line end right here.
const OPEN: u8 = 8;
/// What letter spacing would stand behind, if there is any: nothing (0), a letter that joins (2), a
/// box (3) or something else (1).
const BESIDE: u32 = 6;

/// All that the characters up to a place say to those behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    cluster: Cell,
    line: Cell,
    pub script: Script,
    bits: u8,
    pub way: u8,
}

/// The script of a character, if it has one of its own.
pub fn own_script(place: Place) -> Option<Script> {
    Some(place.properties().script).filter(|&its| is_own(its))
}

/// How the first letter of `text` joins, of those that shaping looks at, which isn't passed over: not at all
/// (0), as most that join only the one before them (1), as Dalath and Rish (2), or the one behind it (3); and
/// whether it joins the one before it. O(1).
pub fn joining(text: impl Iterator<Item = char>) -> (u8, bool) {
    let mut letters = text.take(CONTEXT).map(|its| Place::of(its).properties());
    match letters.find(|its| its.joining_type != JoiningType::T) {
        None => (0, false),
        Some(its) => match its.joining_type {
            JoiningType::U | JoiningType::T => (0, false),
            JoiningType::R => (
                1 + u8::from(its.joining_group == JoiningGroup::DalathRish),
                true,
            ),
            JoiningType::L => (3, false),
            _ => (3, true),
        },
    }
}

impl Node {
    /// The start of the paragraph at the start of `rest`, whose first script is the first of its
    /// text. O(characters up to that).
    pub fn first(rest: &str) -> Node {
        let ends = |its: &char| Place::of(*its).class().bidi() != BidiClass::B;
        let script = rest
            .chars()
            .take_while(ends)
            .find_map(|its| own_script(Place::of(its)));
        Node {
            cluster: GRAPHEMES.start,
            line: lines(false).start,
            script: script.unwrap_or(Script::Common),
            bits: 0,
            way: 0,
        }
    }

    /// What a line begins with that ends another one here.
    pub fn restart(self) -> Node {
        Node { bits: 0, ..self }
    }

    /// Whether both say the same to what stands behind them, apart from their scripts.
    pub fn agrees(self, other: Node) -> bool {
        Node {
            script: other.script,
            ..self
        } == other
    }

    pub fn hangs(self) -> bool {
        self.bits & HUNG != 0
    }

    /// What a mark says: how the text behind it is read, and whether a dictionary has a line end there.
    pub fn marked(self, way: u8, open: bool) -> Node {
        Node {
            way,
            bits: self.bits & !OPEN | if open { OPEN } else { 0 },
            ..self
        }
    }

    /// What the end of the text says ([`ENDS`]).
    pub fn end(self) -> u16 {
        let held = lines(self.way & way::EAST != 0)
            .step(self.line, None)
            .answers()
            & segment::HELD
            != 0;
        ENDS | if held { HELD } else { 0 } | if self.hangs() { AFTER } else { 0 }
    }

    /// Takes in the next character: the node behind it, and what it says about lines. O(1).
    #[inline(always)]
    pub fn step(mut self, place: Place, character: char) -> (Node, u16) {
        let its = place.properties();
        let class = Some(place.class());
        self.line = lines(self.way & way::EAST != 0).step(self.line, class);
        let line = self.line.answers();
        let mut flags = if self.hangs() { AFTER } else { 0 };
        if line & segment::HELD != 0 {
            flags |= HELD;
        }
        if is_break(place) {
            // Behind a separator of lines the paragraph goes on.
            let start = Node {
                cluster: GRAPHEMES.start,
                line: lines(false).start,
                bits: 0,
                ..self
            };
            return (start, flags | ENDS);
        }
        self.cluster = GRAPHEMES.step(self.cluster, class);
        let mute = self.way & way::MUTE != 0;
        // No line ends within a cluster.
        let inside = self.cluster.answers() & segment::BREAK == 0 && !(mute && character == BOX);
        let shy = self.bits & SHY != 0;
        if inside {
            flags |= INSIDE;
        } else if self.bits & OPEN != 0 {
            flags |= OPPORTUNITY;
        } else if !shy {
            // No hyphen is shown for a soft one.
            flags |= (u16::from(line & segment::BREAK != 0) * OPPORTUNITY)
                | (u16::from(line & segment::HOLD != 0) * HOLD);
        }
        let hides = its.default_ignorable && is_default_ignorable(character.into());
        let space = is_space(character, its)
            && (self.way & way::OFF_LEVEL == 0
                || crate::unicode::bidi::resets_at_line_end(place.class().bidi()));
        if space && !self.hangs() {
            flags |= HANGS;
        }
        // Letter spacing: between two clusters that show, unless both join there.
        let mut beside = self.bits >> BESIDE;
        if self.way & way::SPACED != 0 && !hides {
            let passed = its.joining_type == JoiningType::T;
            let own = match character {
                BOX if mute => 3,
                _ if !passed && spacing::joins(character) => 2,
                _ => 1,
            };
            let apart = !inside && beside != 0 && (own == 1 || own != beside);
            if apart || inside && matches!(character, '\u{e33}' | '\u{eb3}') {
                flags |= GAP;
            }
            if !(inside && passed) {
                beside = own;
            }
        }
        let hangs = space || hides && self.hangs();
        let shy = character == '\u{ad}' || shy && (inside || line & segment::MARK != 0);
        self.bits = (beside << BESIDE) | (u8::from(shy) * SHY) | (u8::from(hangs) * HUNG);
        self.script = own_script(place).unwrap_or(self.script);
        (self, flags)
    }

    /// Fast path of [`Node::step`] for a plain standalone character with known [`Class`] when
    /// `self.way & (way::SPACED | way::MUTE) == 0`. O(1).
    #[inline(always)]
    pub fn step_plain(mut self, class: Class, own: Option<Script>) -> (Node, u16) {
        let c = Some(class);
        self.line = lines(self.way & way::EAST != 0).step(self.line, c);
        let line = self.line.answers();
        let mut flags = if self.hangs() { AFTER } else { 0 };
        if line & segment::HELD != 0 {
            flags |= HELD;
        }
        self.cluster = GRAPHEMES.step(self.cluster, c);
        let inside = self.cluster.answers() & segment::BREAK == 0;
        let shy = self.bits & SHY != 0;
        if inside {
            flags |= INSIDE;
        } else if self.bits & OPEN != 0 {
            flags |= OPPORTUNITY;
        } else if !shy {
            flags |= (u16::from(line & segment::BREAK != 0) * OPPORTUNITY)
                | (u16::from(line & segment::HOLD != 0) * HOLD);
        }
        let shy = shy && (inside || line & segment::MARK != 0);
        self.bits = u8::from(shy) * SHY;
        if let Some(script) = own {
            self.script = script;
        }
        (self, flags)
    }

    /// Whether only marks can say what `character` does here, in a text whose face `lacks` it or
    /// doesn't.
    pub fn needs(
        self,
        place: Place,
        character: char,
        mixed: impl Fn() -> bool,
        lacks: impl Fn(char) -> bool,
    ) -> bool {
        use BidiClass::{AL, AN, FSI, LRE, LRI, LRO, PDF, PDI, R, RLE, RLI, RLO};
        if self.way & way::MARKED != 0 {
            return false;
        }
        let its = place.properties();
        let class = self.way & way::TURNED == 0
            && matches!(
                place.class().bidi(),
                R | AL | AN | LRE | LRO | RLE | RLO | PDF | LRI | RLI | FSI | PDI
            );
        let picture = its.emoji && !character.is_ascii() && !matches!(character, '©' | '®' | '™');
        let special = matches!(character, '\t' | '\u{fe0e}' | '\u{fe0f}' | '\u{20e3}');
        if class
            || picture
            || special
            || its.line_break == LineBreak::SA
            || self.way & way::MIXED != 0 && mixed()
            || self.way & way::SPACED != 0 && spacing::is_cursive(its.script)
        {
            return true;
        }
        if self.way & way::ALONE != 0 || is_default_ignorable(character.into()) {
            return false;
        }
        let space = its.general_category == GeneralCategory::Zs && character != '\u{1680}';
        lacks(if space { ' ' } else { character })
    }
}

/// Whether a word goes on behind a character, as Indic letters look at it.
pub fn goes_on(character: char) -> bool {
    use GeneralCategory::{Cf, Ll, Lm, Lo, Lt, Lu};
    let category = Place::of(character).properties().general_category;
    category.is_mark() || matches!(category, Lu | Ll | Lt | Lm | Lo | Cf)
}

/// Whether a character may go on with the cluster before it, or isn't seen.
pub fn clings(place: Place, character: char) -> bool {
    use GraphemeBreak::{Extend, SpacingMark, T, V, ZWJ};
    let its = place.properties();
    matches!(its.grapheme_break, Extend | ZWJ | SpacingMark | V | T)
        || its.default_ignorable && is_default_ignorable(character.into())
}
