//! Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada and
//! Malayalam (`clusters-of-letters.md`, Indic). A syllable is sorted by the
//! ranks of its glyphs, each feature is switched on for its part, and once the
//! basic features have run, what stands before the base goes to its final place.

use std::ops::Range;

use super::common::{
    circles, crossed, inside, is_plain, last_first, shift, stage, switches, syllables,
};
use crate::shape::row::Row;
use crate::shape::rules::has_form;
use crate::shape::syllable::kinds;
use crate::shape::syllable::tables::indic::kind::{
    CIRCLE, CONSONANT, HALANT, LATE_MATRA, LOOSE_SIGN, MATRA, MEDIAL, NUKTA, PLACEHOLDER, RA,
    REPHA, SIGN, STACKER, SYMBOL, TONE, VOWEL, ZWJ, ZWNJ,
};
use crate::shape::syllable::tables::indic::{AUTOMATON, syllable};
use crate::shape::{Form, Job, Joiners, Part, Place, Reach, Record, Shaper, Stage, history};
use crate::unicode::props::{GeneralCategory, IndicPositionalCategory, Script, get};

/// The places of a syllable in their order (Order inside the syllable).
mod rank {
    pub const START: u8 = 1;
    pub const REPH: u8 = 2;
    pub const LEFT: u8 = 3;
    pub const BEFORE_BASE: u8 = 4;
    pub const BASE: u8 = 5;
    pub const AFTER_MAIN: u8 = 6;
    pub const BEFORE_BELOW: u8 = 7;
    pub const BELOW: u8 = 8;
    pub const AFTER_BELOW: u8 = 9;
    pub const POST: u8 = 10;
    pub const AFTER_POST: u8 = 11;
    pub const SIGNS: u8 = 12;
}
use rank::*;

/// Each script with its virama and the ranks of its matras above, below and to
/// the right.
#[rustfmt::skip]
const SCRIPTS: [(Script, char, [u8; 3]); 9] = [
    (Script::Devanagari, '\u{94D}', [AFTER_BELOW, AFTER_BELOW, AFTER_BELOW]),
    (Script::Bengali, '\u{9CD}', [AFTER_BELOW, AFTER_BELOW, AFTER_POST]),
    (Script::Gurmukhi, '\u{A4D}', [AFTER_POST, AFTER_POST, AFTER_POST]),
    (Script::Gujarati, '\u{ACD}', [AFTER_BELOW, AFTER_POST, AFTER_POST]),
    (Script::Oriya, '\u{B4D}', [AFTER_MAIN, AFTER_BELOW, AFTER_POST]),
    (Script::Tamil, '\u{BCD}', [AFTER_BELOW, AFTER_POST, AFTER_POST]),
    (Script::Telugu, '\u{C4D}', [BEFORE_BELOW, BEFORE_BELOW, AFTER_BELOW]),
    (Script::Kannada, '\u{CCD}', [BEFORE_BELOW, BEFORE_BELOW, AFTER_BELOW]),
    (Script::Malayalam, '\u{D4D}', [AFTER_BELOW, AFTER_POST, AFTER_POST]),
];

const LETTERS: [u8; 7] = [CONSONANT, RA, MEDIAL, STACKER, VOWEL, PLACEHOLDER, CIRCLE];
const MATRAS: [u8; 2] = [MATRA, LATE_MATRA];
const JOINERS: [u8; 2] = [ZWJ, ZWNJ];

/// The types of syllable that are arranged.
const ARRANGED: [u8; 2] = [syllable::LETTER, syllable::BROKEN];

pub(in crate::shape) static INDIC: Part = Part {
    shaper: Shaper::Indic,
    stages: &[
        stage(&[]),
        Stage {
            asks: &[inside(
                &[b"locl", b"ccmp"],
                Reach::Whole,
                Joiners::SteppedOver,
            )],
            then: Some(arrange),
        },
        stage(&[inside(&[b"nukt"], Reach::Whole, Joiners::Seen)]),
        stage(&[inside(&[b"akhn"], Reach::Whole, Joiners::Seen)]),
        stage(&[inside(&[b"rphf"], Reach::Picked, Joiners::Seen)]),
        stage(&[inside(&[b"rkrf"], Reach::Whole, Joiners::Seen)]),
        stage(&[inside(&[b"pref"], Reach::Picked, Joiners::Seen)]),
        stage(&[inside(&[b"blwf"], Reach::Picked, Joiners::Seen)]),
        stage(&[inside(&[b"abvf"], Reach::Picked, Joiners::Seen)]),
        stage(&[inside(&[b"half"], Reach::Picked, Joiners::Seen)]),
        stage(&[inside(&[b"pstf"], Reach::Picked, Joiners::Seen)]),
        stage(&[inside(&[b"vatu"], Reach::Whole, Joiners::Seen)]),
        Stage {
            asks: &[inside(&[b"cjct"], Reach::Whole, Joiners::Seen)],
            then: Some(rearrange),
        },
        stage(&[
            inside(&[b"init"], Reach::Picked, Joiners::Seen),
            inside(
                &[b"pres", b"abvs", b"blws", b"psts", b"haln"],
                Reach::Whole,
                Joiners::Seen,
            ),
        ]),
    ],
    fixed: &[(b"liga", false)],
    kind,
    goes_on: |_| false,
    rewrite: None,
    automaton: Some(&AUTOMATON),
    first: [&[], &[]],
    last: None,
};

/// The kind of `character`, and its rank if that is the same in every syllable.
fn kind(character: char) -> [u8; 2] {
    let kind = kinds(character)[0];
    let rank = match (kind, character) {
        (_, '\u{A51}') => BELOW,
        (_, '\u{B01}') => BEFORE_BELOW,
        (MATRA | LATE_MATRA, _) => matra(character),
        (SIGN | LOOSE_SIGN | TONE | SYMBOL, _) => SIGNS,
        _ => 0,
    };
    [kind, rank]
}

/// The rank of a matra, by its own script and position (Order inside the
/// syllable, Matras).
fn matra(character: char) -> u8 {
    use IndicPositionalCategory as Position;
    let properties = get(character);
    let of_script = SCRIPTS.iter().find(|its| its.0 == properties.script);
    let [above, below, right] = of_script.map_or([AFTER_BELOW; 3], |its| its.2);
    match (properties.indic_positional_category, character) {
        (Position::Left, _) => LEFT,
        (Position::Top | Position::TopAndLeft, _) => above,
        (Position::Bottom | Position::TopAndBottom | Position::TopAndBottomAndLeft, _) => below,
        (_, '\u{C41}' | '\u{C42}' | '\u{CBE}' | '\u{CC0}'..='\u{CC2}') => BEFORE_BELOW,
        _ => right,
    }
}

fn is_letter(record: &Record) -> bool {
    is_plain(record, &LETTERS)
}

/// Whether it is a ligature, and not one that was split again.
fn is_ligature(record: &Record) -> bool {
    record.is(history::FROM_LIGATURE) && !record.is(history::PIECE)
}

/// The glyphs of `places` that have `rank`, which stand together, or none at the
/// end of `places`. O(places).
fn of_rank(row: &Row, places: Range<Place>, rank: u8) -> Range<Place> {
    let is = |place: &Place| row[*place].rank == rank;
    let start = places.clone().find(is).unwrap_or(places.end);
    start..start + (start..places.end).take_while(is).count()
}

/// What the rules of a syllable go by beside its glyphs, and the switches that
/// they give (Glyphs that each Indic feature reaches). It stays with the recipe.
#[cfg_attr(test, derive(Clone))]
pub struct Model {
    script: Script,
    /// Whether it is the new one.
    new: bool,
    /// The glyph of the script's virama.
    virama: Option<u16>,
    /// The switch of `pref`: 0 if it is on at every glyph, and `None` if it is on
    /// at none.
    pref: Option<u32>,
    /// The switch of `rphf`, and so on.
    rphf: u32,
    blwf: u32,
    half: u32,
    init: u32,
    /// The switches of what stands before the base, and of what stands behind.
    before: u32,
    behind: u32,
}

impl Model {
    /// O(log characters of the font + log settings).
    fn of(job: &Job) -> Model {
        let script = job.run.script;
        let virama = SCRIPTS.iter().find(|its| its.0 == script).map(|its| its.1);
        let new = job.recipe.tag.is_some_and(|tag| tag.0[3] == b'2');
        let [blwf, half] = [b"blwf", b"half"].map(|tag| switches(job, &[tag]));
        let both = new && !matches!(script, Script::Telugu | Script::Kannada);
        Model {
            script,
            new,
            virama: virama.and_then(|virama| job.instance.face().cmap_glyph(virama)),
            pref: job.recipe.setting(b"pref").map(|setting| setting.switch),
            rphf: switches(job, &[b"rphf"]),
            blwf,
            half,
            init: switches(job, &[b"init"]),
            before: if both { half | blwf } else { half },
            behind: blwf | switches(job, &[b"abvf", b"pstf"]),
        }
    }

    /// Whether a lookup of the feature `tag` takes exactly the glyphs of one of
    /// `rows` (Forms that the font gives a letter). A [`has_form`] for each.
    fn takes(&self, job: &Job, tag: &[u8; 4], rows: &[&[u16]]) -> bool {
        let least = if self.new && self.script != Script::Malayalam {
            Form::Alone
        } else {
            Form::Among
        };
        job.recipe.setting(tag).is_some_and(|setting| {
            let form = |glyphs: &&[u16]| has_form(job, setting.entries.clone(), glyphs);
            rows.iter().any(|glyphs| form(glyphs) >= least)
        })
    }

    /// The rank behind the base of a letter with this glyph, or that of the base
    /// for a full letter.
    fn form(&self, job: &Job, glyph: u16) -> u8 {
        let Some(virama) = self.virama else {
            return BASE;
        };
        let takes = |tag| self.takes(job, tag, &[&[virama, glyph], &[glyph, virama]]);
        if takes(b"blwf") || takes(b"vatu") {
            BELOW
        } else if takes(b"pstf") || takes(b"pref") {
            POST
        } else {
            BASE
        }
    }

    /// Whether it is a plain halant, or one again: a piece of a split ligature
    /// with the glyph of the virama.
    fn is_halant(&self, record: &Record) -> bool {
        let again = record.is(history::FROM_LIGATURE | history::PIECE);
        is_plain(record, &[HALANT]) || again && Some(record.glyph) == self.virama
    }

    /// Whether `pref` is on at it.
    fn has_pref(&self, record: &Record) -> bool {
        self.pref.is_some_and(|switch| record.has_on(switch))
    }

    /// How many glyphs at the start of `places` are the reph and the joiners
    /// behind it. O(joiners), and a [`Model::takes`].
    fn reph(&self, job: &Job, places: &Range<Place>) -> usize {
        let has = |at: usize, kinds: &[u8]| is_plain(&job.row[places.start + at], kinds);
        let takes = |count: usize| {
            let glyphs = [0, 1, 2].map(|at| job.row[places.start + at].glyph);
            self.takes(job, b"rphf", &[&glyphs[..count]])
        };
        let count = match self.script {
            Script::Malayalam => usize::from(has(0, &[REPHA])),
            _ if places.len() < 3 => 0,
            Script::Telugu => 2 * usize::from(has(2, &[ZWJ]) && (takes(2) || takes(3))),
            _ => 2 * usize::from(!has(2, &JOINERS) && takes(2)),
        };
        let joiners = (count..places.len()).take_while(|&at| count > 0 && has(at, &JOINERS));
        count + joiners.count()
    }

    /// The base among `places`, all behind the reph. The letters behind it get
    /// the ranks of their forms. O(places), and a [`Model::form`] for each letter.
    fn base(&self, job: &mut Job, places: Range<Place>) -> Option<Place> {
        let first = places.clone().find(|&place| is_letter(&job.row[place]))?;
        let (mut base, mut below) = (None, false);
        for place in (first..places.end).rev() {
            let record = &job.row[place];
            if is_letter(record) {
                base = Some(place);
                if place == first || record.kind == MEDIAL {
                    break;
                }
                let form = self.form(job, record.glyph);
                if form == BASE || form == POST && below {
                    break;
                }
                below |= form == BELOW;
                job.row.set_rank(place, form);
            } else if record.kind == ZWJ && job.row[place - 1].kind == HALANT {
                break;
            }
        }
        base
    }

    /// Gives the glyphs of `places` their ranks, with a reph at the start or not
    /// and a base at `base`. Without one all count as before it. O(places), and a
    /// [`Model::form`] for each letter behind the base that has no rank yet.
    fn rank(&self, job: &mut Job, places: Range<Place>, reph: bool, base: Place) {
        let most = if base < places.end {
            SIGNS
        } else {
            BEFORE_BASE
        };
        // The last rank that is no attached glyph's and no sign's, and the last
        // that isn't of the left.
        let (mut last, mut lasting) = (START, LEFT);
        // Behind the last letter or matra from the base on.
        let mut open = base + 1;
        for place in places.clone() {
            let record = &job.row[place];
            let kind = record.kind;
            let attached = matches!(kind, HALANT | NUKTA | ZWJ | ZWNJ | MEDIAL);
            let is_letter = is_letter(record);
            let rank = match record.rank {
                _ if kind == HALANT && last == LEFT => lasting,
                _ if attached => last,
                _ if reph && place == places.start => REPH,
                _ if place == base => BASE,
                0 if place > base => self.form(job, record.glyph),
                0 => BEFORE_BASE,
                own => own.min(most),
            };
            job.row.set_rank(place, rank);
            if place > base && is_letter {
                for between in open..place {
                    job.row.set_rank(between, rank);
                }
            }
            if place > base && (is_letter || MATRAS.contains(&kind)) {
                open = place + 1;
            }
            if kind == LATE_MATRA
                && place > places.start
                && matches!(job.row[place - 1].kind, SIGN | LOOSE_SIGN)
            {
                job.row.set_rank(place - 1, rank);
            }
            if !attached && rank != SIGNS {
                last = rank;
            }
            if rank != LEFT {
                lasting = rank;
            }
        }
    }

    /// The first arrangement of a syllable, and the switches of its glyphs.
    /// O(p log p) for p places, and O(p) times [`Model::form`].
    fn arrange(&self, job: &mut Job, places: Range<Place>) {
        let (start, end) = (places.start, places.end);
        let has = |at: usize, kind| is_plain(&job.row[start + at], &[kind]);
        if self.script == Script::Kannada
            && places.len() > 2
            && has(0, RA)
            && has(1, HALANT)
            && has(2, ZWJ)
        {
            job.row.rotate(start + 1..start + 3, 1);
        }
        let reph = self.reph(job, &places);
        let found = self.base(job, start + reph..end);
        // The base of a reph alone is its first glyph.
        let base = found.unwrap_or(if reph > 0 { start } else { end });
        let reph = if found.is_none() && reph < 3 { 0 } else { reph };
        let halant = |place: &Place| job.row[*place].kind == HALANT;
        if !self.new
            && let Some(first) = (base + 1..end).find(halant)
            && let Some(last) = (first + 1..end).rfind(|&place| is_letter(&job.row[place]))
            && !(self.script == Script::Kannada && (last + 1..end).any(|place| halant(&place)))
        {
            // It joins what it crosses, and not what shares the last letter's
            // cluster behind that.
            job.row.slide(first..last + 1, 1);
            job.row.one_cluster(first..last + 1);
        }
        self.rank(job, places.clone(), reph > 0, base);

        let mut mixed = Vec::new();
        if !places.clone().is_sorted_by_key(|place| job.row[place].rank) {
            mixed = crossed(&job.row, places.clone());
            job.row.arrange(places.clone());
        }
        let left = of_rank(&job.row, places.clone(), LEFT);
        let base = of_rank(&job.row, places.clone(), BASE).start;
        if left.len() > 1 {
            last_first(&mut job.row, left, |record| MATRAS.contains(&record.kind));
        }
        if self.new {
            for stretch in mixed {
                job.row.one_cluster(stretch.start.max(base)..stretch.end);
            }
        } else {
            job.row.one_cluster(base..end);
        }
        self.switch(job, places, base);
    }

    /// Switches the features on that reach only some glyphs of a syllable
    /// (Glyphs that each Indic feature reaches). O(places), and a [`Model::takes`]
    /// for each pair behind the base.
    fn switch(&self, job: &mut Job, places: Range<Place>, base: Place) {
        for place in places.clone() {
            let on = match job.row[place].rank {
                _ if place > base => self.behind,
                _ if place == base => 0,
                REPH => self.before | self.rphf,
                _ => self.before,
            };
            job.row.switch(place, 0, on);
        }
        if !self.new && self.script == Script::Devanagari {
            for place in places.start..base.saturating_sub(1) {
                let has = |at, kind| place + at < places.end && job.row[place + at].kind == kind;
                if has(0, RA) && has(1, HALANT) && !has(2, ZWJ) {
                    job.row.switch(place, 0, self.blwf);
                    job.row.switch(place + 1, 0, self.blwf);
                }
            }
        }
        if let Some(pref) = self.pref {
            let pair = (base + 2..places.end).find(|&place| {
                let glyphs = [place - 1, place].map(|place| job.row[place].glyph);
                self.takes(job, b"pref", &[&glyphs])
            });
            if let Some(place) = pair {
                job.row.switch(place - 1, 0, pref);
                job.row.switch(place, 0, pref);
            }
        }
        // A ZWNJ takes `half` from all before it, through the nearest letter.
        let mut taken = false;
        for place in places.rev() {
            if taken {
                job.row.switch(place, self.half, 0);
            }
            taken &= !is_letter(&job.row[place]);
            taken |= is_plain(&job.row[place], &[ZWNJ]);
        }
    }

    /// The base after the basic features, or `None` if it is lost, and whether
    /// glyphs of `pref` hold it that became no ligature. O(places).
    fn base_again(&self, row: &Row, places: Range<Place>) -> (Option<Place>, bool) {
        let end = places.end;
        let Some(first) = places.clone().find(|&place| row[place].rank >= BASE) else {
            return (None, false);
        };
        let given = (first + 1..end).find(|&place| self.has_pref(&row[place]));
        let held = given.filter(|&given| !is_ligature(&row[given]));
        let mut base = first;
        if let Some(held) = held {
            let Some(place) = (held..end).find(|&place| !self.is_halant(&row[place])) else {
                return (None, true);
            };
            base = place;
        }
        // Malayalam goes on over letters below that took no form.
        let mut last = base;
        if held.is_none() && row[first].rank != BASE && first > places.start {
            base = first - 1;
        }
        let behind_joiners = |place| {
            let is_joiner = |place: &Place| is_plain(&row[*place], &JOINERS);
            place + (place..end).take_while(is_joiner).count()
        };
        if self.script == Script::Malayalam {
            loop {
                let halant = behind_joiners(last + 1);
                last = behind_joiners(halant + 1);
                if last >= end || !self.is_halant(&row[halant]) {
                    break;
                }
                if is_letter(&row[last]) && row[last].rank == BELOW {
                    base = last;
                }
            }
        }
        while base > places.start && (row[base].kind == NUKTA || self.is_halant(&row[base])) {
            base -= 1;
        }
        (Some(base), held.is_some())
    }

    /// Behind which glyph before `base` the left matras go that end before
    /// `left` (Left matras). O(places).
    fn seat_of_left(&self, row: &Row, left: Place, base: Place) -> Place {
        if matches!(self.script, Script::Malayalam | Script::Tamil) {
            return base;
        }
        for place in (left..base).rev() {
            if self.is_halant(&row[place]) {
                if is_plain(&row[place + 1], &[ZWJ]) {
                    continue;
                }
                return place + 1;
            }
            if is_plain(&row[place], &MATRAS) {
                return left;
            }
        }
        left
    }

    /// Before which glyph the reph goes (Reph, Final place). O(places).
    fn seat_of_reph(&self, row: &Row, places: &Range<Place>, base: Option<Place>) -> Place {
        let (behind, end) = (places.start + 1, places.end);
        let limit = base.unwrap_or(end);
        if let Some(halant) = (behind..limit).find(|&place| self.is_halant(&row[place])) {
            let joined = halant + 1 < limit && is_plain(&row[halant + 1], &[ZWJ]);
            return halant + 1 + usize::from(joined);
        }
        let below = match self.script {
            Script::Oriya | Script::Malayalam => AFTER_MAIN + 1,
            Script::Bengali => POST,
            _ => 0,
        };
        if let Some(base) = base.filter(|_| below > 0) {
            let places = (base + 1..end).take_while(|&place| row[place].rank < below);
            return base + 1 + places.count();
        }
        let signs = (behind..end)
            .rev()
            .take_while(|&place| row[place].rank == SIGNS);
        let seat = end - signs.count();
        let matras = limit + 1..seat.saturating_sub(1);
        let halant = seat > behind
            && self.is_halant(&row[seat - 1])
            && matras
                .into_iter()
                .any(|place| is_plain(&row[place], &MATRAS));
        seat - usize::from(halant)
    }

    /// Before which glyph up to `base` a ligature of `pref` goes (Forms of Ra
    /// that go before the base). O(places).
    fn seat_of_pref(&self, row: &Row, start: Place, base: Place) -> Place {
        if matches!(self.script, Script::Malayalam | Script::Tamil) {
            return base;
        }
        let stops = |&place: &Place| self.is_halant(&row[place]) || is_plain(&row[place], &MATRAS);
        (start..base).rfind(stops).map_or(start, |place| {
            let joined = place + 1 < base && is_plain(&row[place + 1], &[ZWJ]);
            place + 1 + usize::from(joined && self.is_halant(&row[place]))
        })
    }

    /// The second arrangement of a syllable. O(places).
    fn rearrange(&self, job: &mut Job, places: Range<Place>) {
        let (start, end) = (places.start, places.end);
        let (mut base, held) = self.base_again(&job.row, places.clone());

        let main = base.unwrap_or(end - 1);
        let left = of_rank(&job.row, start..main, LEFT);
        if !left.is_empty() {
            let seat = self.seat_of_left(&job.row, left.end, main);
            job.row.slide(left.start..seat, left.len());
            job.row.one_cluster(seat - left.len()..main + 1);
        }

        let first = &job.row[start];
        if first.rank == REPH && is_ligature(first) != (first.kind == REPHA) {
            let seat = self.seat_of_reph(&job.row, &places, base);
            shift(&mut job.row, start..start + 1, seat);
            base = base.map(|base| base.saturating_sub(usize::from(base < seat)));
        }

        if let Some(base) = base.filter(|_| !held)
            && let Some(given) = (base + 1..end).find(|&place| self.has_pref(&job.row[place]))
            && is_ligature(&job.row[given])
        {
            let seat = self.seat_of_pref(&job.row, start, base);
            shift(&mut job.row, given..given + 1, seat);
        }

        // Without a base a glyph can stand before others that came first.
        let cluster = |place| job.row.cluster(place);
        if base.is_none() && !places.is_sorted_by_key(cluster) {
            job.row.one_cluster(start..end);
        }

        if job.row[start].rank == LEFT {
            let alone = beside(job, start);
            let before = match start {
                0 => alone,
                _ => Some(job.row[start - 1].character),
            };
            let inside = before.is_some_and(goes_on);
            if !inside && self.init != 0 {
                job.row.switch(start, 0, self.init);
                let own = job.row.cluster(start);
                match start {
                    0 => job
                        .row
                        .notes
                        .iter_mut()
                        .for_each(|notes| notes.ends[0] = true),
                    _ => job.row.bind(job.row.cluster(start - 1), own),
                }
            }
            if start > 0 && (inside || alone.is_some_and(goes_on)) {
                job.row.flag_letters(start - 1..start + 1);
            }
        }
    }
}

/// The character of the text around it that a run whose first glyph is the one at
/// `start` has before that: the last one before its cluster, or where the run is
/// turned round, the first one behind it. O(1).
fn beside(job: &Job, start: Place) -> Option<char> {
    let (run, at) = (job.run, |place| job.row.cluster(place) as usize);
    if !job.turned() {
        let text = run.text.get(..run.range.start + at(start))?;
        return text.chars().next_back();
    }
    let end = match start {
        0 => run.range.end,
        _ => run.range.start + at(start - 1),
    };
    run.text.get(end..)?.chars().next()
}

/// Whether a word goes on behind `character`.
pub(in crate::shape) fn goes_on(character: char) -> bool {
    use GeneralCategory::{Cf, Ll, Lm, Lo, Lt, Lu};
    let category = get(character).general_category;
    category.is_mark() || matches!(category, Lu | Ll | Lt | Lm | Lo | Cf)
}

/// Gives each broken syllable its circle and arranges the syllables for the
/// basic features. O(g log s) for g glyphs in syllables of s, and O(g) times
/// [`Model::form`], which the work counts.
fn arrange(job: &mut Job) {
    circles(job, syllable::BROKEN, CIRCLE, Some(REPHA));
    let model = job.recipe.indic.get_or_init(|| Model::of(job));
    syllables(job, &ARRANGED, |job, places| model.arrange(job, places));
}

/// Moves what stands before the base to its final place. O(glyphs).
fn rearrange(job: &mut Job) {
    let model = job.recipe.indic.get_or_init(|| Model::of(job));
    syllables(job, &ARRANGED, |job, places| model.rearrange(job, places));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::script::common::tests::check;

    const FONT: &str = "20 900..97F 9A4..9CD A02..A40 25CC 200C 200D";
    const PICKED: &[(&[u8; 4], char)] = &[(b"half", 'h'), (b"init", 'i'), (b"pstf", 'p')];

    #[test]
    fn each_glyph_goes_to_its_place_around_the_base() {
        check(
            &INDIC,
            FONT,
            PICKED,
            "915 902 941: 915 902p 25CC 941p\n\
             915 94D 937 94D 915 93F 902: 915h 94Dh | 937h 94Dh | 93Fh 915 902p\n\
             915 93F 94E 941 902: 94Eh 93Fh 915 941p 902p\n\
             9A4 9CD 9B0 9CB 981: 9A4h 9CDh | 9C7h 9B0 9BEp 981p\n\
             A15 A02 A40: A15 A02p A40p\n\
             915 94D 200D 93F: 915h 94Dh 200Dh 93Fh 25CC\n\
             915 94D 915 94D 200D: 915h 94Dh | 915h 94Dh 200Dh\n\
             94D 915: 25CCh 94Dh | 915",
        );
    }

    #[test]
    fn a_zwnj_takes_half_back_to_the_nearest_letter() {
        check(
            &INDIC,
            FONT,
            PICKED,
            "915 200C 94D 915: 915 | 200Ch 94Dh | 915\n\
             915 94D 915 200C 94D 915: 915h 94Dh | 915 | 200Ch 94Dh | 915\n\
             915 94D 200C 915: 915 94Dp 200Cp | 915",
        );
    }

    #[test]
    fn init_is_on_where_no_word_goes_on() {
        check(
            &INDIC,
            FONT,
            PICKED,
            "915 93F 915 93F: 93Fh 915 | 93Fh 915\n\
             20 915 93F: 20 | 93Fhi 915\n\
             20 915 94D 915 93F: 20 | 915h 94Dh | 93Fh 915",
        );
    }
}
