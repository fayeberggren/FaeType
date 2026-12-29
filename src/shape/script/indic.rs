//! Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada and
//! Malayalam (`clusters-of-letters.md`, Indic). A syllable is sorted by the
//! ranks of its glyphs, each feature is switched on for its part, and once the
//! basic features have run, what stands before the base goes to its final place.

use std::ops::Range;

use super::common::{
    circles, crossed, inside, is_plain, last_first, shift, stage, switches, syllables,
};
use crate::shape::rules::Forms;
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

/// Those of `records` that have `rank`, which stand together, or none at their end.
/// O(records).
fn of_rank(records: &[Record], rank: u8) -> Range<usize> {
    let is = |record: &&Record| record.rank == rank;
    let start = records.iter().take_while(|its| !is(its)).count();
    start..start + records[start..].iter().take_while(is).count()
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
    /// The `GSUB` entries of the features asked for a letter's form: `rphf`, `blwf`,
    /// `vatu`, `pstf` and `pref`.
    entries: [Range<u16>; 5],
}

/// What [`Model::form`] has already found for each glyph in this run, by the last 6 bits
/// of its number: `(glyph, rank)`, with 0 where nothing is kept yet.
type Seen = [(u16, u8); 64];

impl Model {
    /// O(log characters of the font + log settings).
    fn of(job: &Job) -> Model {
        let script = job.run.script;
        let virama = SCRIPTS.iter().find(|its| its.0 == script).map(|its| its.1);
        let new = job.recipe.tag.is_some_and(|tag| tag.0[3] == b'2');
        let [blwf, half] = [b"blwf", b"half"].map(|tag| switches(job, &[tag]));
        let both = new && !matches!(script, Script::Telugu | Script::Kannada);
        let entries = |tag| {
            job.recipe
                .setting(tag)
                .map_or(0..0, |its| its.entries.clone())
        };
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
            entries: [b"rphf", b"blwf", b"vatu", b"pstf", b"pref"].map(entries),
        }
    }

    /// Whether a lookup of `entries` takes exactly the glyphs of one of `rows` (Forms
    /// that the font gives a letter). A [`Forms::has_in`] for each.
    fn takes(&self, forms: &Forms, entries: &Range<u16>, rows: &[&[u16]]) -> bool {
        if entries.is_empty() {
            return false;
        }
        let least = if self.new && self.script != Script::Malayalam {
            Form::Alone
        } else {
            Form::Among
        };
        rows.iter()
            .any(|glyphs| forms.has_in(entries.clone(), glyphs, least) >= least)
    }

    /// The rank behind the base of a letter with this glyph, or that of the base
    /// for a full letter. O(1) if `seen` holds it, else up to eight [`Forms::has_in`].
    fn form(&self, forms: &Forms, seen: &mut Seen, glyph: u16) -> u8 {
        let Some(virama) = self.virama else {
            return BASE;
        };
        let slot = &mut seen[usize::from(glyph & 63)];
        if slot.1 != 0 && slot.0 == glyph {
            return slot.1;
        }
        let takes = |its| {
            self.takes(
                forms,
                &self.entries[its],
                &[&[virama, glyph], &[glyph, virama]],
            )
        };
        let rank = if takes(1) || takes(2) {
            BELOW
        } else if takes(3) || takes(4) {
            POST
        } else {
            BASE
        };
        if !forms.spent() {
            *slot = (glyph, rank);
        }
        rank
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

    /// How many glyphs at the start of the syllable are the reph and the joiners behind
    /// it. O(joiners), and a [`Model::takes`].
    fn reph(&self, forms: &Forms, records: &[Record]) -> usize {
        let has = |at: usize, kinds: &[u8]| is_plain(&records[at], kinds);
        let takes = |count: usize| {
            let glyphs = [0, 1, 2].map(|at: usize| records[at].glyph);
            self.takes(forms, &self.entries[0], &[&glyphs[..count]])
        };
        let count = match self.script {
            Script::Malayalam => usize::from(has(0, &[REPHA])),
            _ if records.len() < 3 => 0,
            Script::Telugu => 2 * usize::from(has(2, &[ZWJ]) && (takes(2) || takes(3))),
            _ => 2 * usize::from(!has(2, &JOINERS) && takes(2)),
        };
        let joiners = (count..records.len()).take_while(|&at| count > 0 && has(at, &JOINERS));
        count + joiners.count()
    }

    /// The base among `records`, from the glyph behind the `reph` on. The letters behind
    /// it get the ranks of their forms. O(records), and a [`Model::form`] for each
    /// letter.
    fn base(
        &self,
        forms: &Forms,
        seen: &mut Seen,
        records: &mut [Record],
        reph: usize,
    ) -> Option<usize> {
        let first = reph + records[reph..].iter().position(is_letter)?;
        let (mut base, mut below) = (None, false);
        for at in (first..records.len()).rev() {
            if is_letter(&records[at]) {
                base = Some(at);
                if at == first || records[at].kind == MEDIAL {
                    break;
                }
                let form = self.form(forms, seen, records[at].glyph);
                if form == BASE || form == POST && below {
                    break;
                }
                below |= form == BELOW;
                records[at].rank = form;
            } else if records[at].kind == ZWJ && records[at - 1].kind == HALANT {
                break;
            }
        }
        base
    }

    /// Gives `records` their ranks, with a reph at the start or not and a base at
    /// `base`. Without one all count as before it. O(records), and a [`Model::form`] for
    /// each letter behind the base that has no rank yet.
    fn rank(
        &self,
        forms: &Forms,
        seen: &mut Seen,
        records: &mut [Record],
        reph: bool,
        base: usize,
    ) {
        let most = if base < records.len() {
            SIGNS
        } else {
            BEFORE_BASE
        };
        // The last rank that is no attached glyph's and no sign's, and the last
        // that isn't of the left.
        let (mut last, mut lasting) = (START, LEFT);
        // Behind the last letter or matra from the base on.
        let mut open = base + 1;
        for at in 0..records.len() {
            let record = &records[at];
            let kind = record.kind;
            let attached = matches!(kind, HALANT | NUKTA | ZWJ | ZWNJ | MEDIAL);
            let is_letter = is_letter(record);
            let rank = match record.rank {
                _ if kind == HALANT && last == LEFT => lasting,
                _ if attached => last,
                _ if reph && at == 0 => REPH,
                _ if at == base => BASE,
                0 if at > base => self.form(forms, seen, record.glyph),
                0 => BEFORE_BASE,
                own => own.min(most),
            };
            records[at].rank = rank;
            if at > base && is_letter {
                records[open..at].iter_mut().for_each(|its| its.rank = rank);
            }
            if at > base && (is_letter || MATRAS.contains(&kind)) {
                open = at + 1;
            }
            if kind == LATE_MATRA && at > 0 && matches!(records[at - 1].kind, SIGN | LOOSE_SIGN) {
                records[at - 1].rank = rank;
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
    fn arrange(&self, job: &mut Job, places: Range<Place>, seen: &mut Seen) {
        let (forms, row) = (Forms::of(job), &mut job.row);
        let start = places.start;
        let mut records = row.slice(places.clone());
        if let [letter] = records
            && is_letter(letter)
        {
            // What reaches only some glyphs isn't on at a base.
            letter.rank = BASE;
            return;
        }
        if self.script == Script::Kannada
            && let [ra, halant, joiner, ..] = records
            && is_plain(ra, &[RA])
            && is_plain(halant, &[HALANT])
            && is_plain(joiner, &[ZWJ])
        {
            row.rotate(start + 1..start + 3, 1);
            records = row.slice(places.clone());
        }
        let reph = self.reph(&forms, records);
        let found = self.base(&forms, seen, records, reph);
        // The base of a reph alone is its first glyph.
        let base = found.unwrap_or(if reph > 0 { 0 } else { records.len() });
        let reph = if found.is_none() && reph < 3 { 0 } else { reph };
        let behind = records.get(base + 1..).unwrap_or_default();
        let is_halant = |its: &Record| its.kind == HALANT;
        if !self.new
            && let Some(first) = behind.iter().position(is_halant)
            && let Some(last) = behind
                .iter()
                .rposition(is_letter)
                .filter(|&last| last > first)
            && !(self.script == Script::Kannada && behind[last + 1..].iter().any(is_halant))
        {
            // It joins what it crosses, and not what shares the last letter's
            // cluster behind that.
            let crossed = start + base + 1 + first..start + base + 2 + last;
            row.slide(crossed.clone(), 1);
            row.one_cluster(crossed);
            records = row.slice(places.clone());
        }
        self.rank(&forms, seen, records, reph > 0, base);

        let mut mixed = Vec::new();
        if !records.is_sorted_by_key(|its| its.rank) {
            mixed = crossed(row, places.clone());
            row.arrange(places.clone());
        }
        let records = row.slice(places.clone());
        let left = of_rank(records, LEFT);
        let base = of_rank(records, BASE).start;
        if left.len() > 1 {
            let left = start + left.start..start + left.end;
            last_first(row, left, |record| MATRAS.contains(&record.kind));
        }
        if self.new {
            for stretch in mixed {
                row.one_cluster(stretch.start.max(start + base)..stretch.end);
            }
        } else {
            row.one_cluster(start + base..places.end);
        }
        self.switch(&forms, row.rewrite(places), base);
    }

    /// Switches the features on that reach only some glyphs of a syllable
    /// (Glyphs that each Indic feature reaches). O(records), and a [`Model::takes`]
    /// for each pair behind the base.
    fn switch(&self, forms: &Forms, records: &mut [Record], base: usize) {
        for (at, record) in records.iter_mut().enumerate() {
            record.switches |= match record.rank {
                _ if at > base => self.behind,
                _ if at == base => 0,
                REPH => self.before | self.rphf,
                _ => self.before,
            };
        }
        if !self.new && self.script == Script::Devanagari {
            for at in 0..base.saturating_sub(1) {
                let has = |at: usize, kind| records.get(at).is_some_and(|its| its.kind == kind);
                if has(at, RA) && has(at + 1, HALANT) && !has(at + 2, ZWJ) {
                    records[at].switches |= self.blwf;
                    records[at + 1].switches |= self.blwf;
                }
            }
        }
        if let Some(pref) = self.pref {
            let pair = (base + 2..records.len()).find(|&at| {
                let glyphs = [records[at - 1].glyph, records[at].glyph];
                self.takes(forms, &self.entries[4], &[&glyphs])
            });
            if let Some(at) = pair {
                records[at - 1].switches |= pref;
                records[at].switches |= pref;
            }
        }
        // A ZWNJ takes `half` from all before it, through the nearest letter.
        let mut taken = false;
        for record in records.iter_mut().rev() {
            if taken {
                record.switches &= !self.half;
            }
            taken &= !is_letter(record);
            taken |= is_plain(record, &[ZWNJ]);
        }
    }

    /// The base after the basic features, or `None` if it is lost, and whether
    /// glyphs of `pref` hold it that became no ligature. O(records).
    fn base_again(&self, records: &[Record]) -> (Option<usize>, bool) {
        let end = records.len();
        let Some(first) = records.iter().position(|its| its.rank >= BASE) else {
            return (None, false);
        };
        let given = (first + 1..end).find(|&at| self.has_pref(&records[at]));
        let held = given.filter(|&given| !is_ligature(&records[given]));
        let mut base = first;
        if let Some(held) = held {
            let Some(at) = (held..end).find(|&at| !self.is_halant(&records[at])) else {
                return (None, true);
            };
            base = at;
        }
        // Malayalam goes on over letters below that took no form.
        let mut last = base;
        if held.is_none() && records[first].rank != BASE && first > 0 {
            base = first - 1;
        }
        let behind_joiners = |at| {
            let is_joiner = |at: &usize| is_plain(&records[*at], &JOINERS);
            at + (at..end).take_while(is_joiner).count()
        };
        if self.script == Script::Malayalam {
            loop {
                let halant = behind_joiners(last + 1);
                last = behind_joiners(halant + 1);
                if last >= end || !self.is_halant(&records[halant]) {
                    break;
                }
                if is_letter(&records[last]) && records[last].rank == BELOW {
                    base = last;
                }
            }
        }
        while base > 0 && (records[base].kind == NUKTA || self.is_halant(&records[base])) {
            base -= 1;
        }
        (Some(base), held.is_some())
    }

    /// Behind which glyph before `base` the left matras go that end before
    /// `left` (Left matras). O(records).
    fn seat_of_left(&self, records: &[Record], left: usize, base: usize) -> usize {
        if matches!(self.script, Script::Malayalam | Script::Tamil) {
            return base;
        }
        for at in (left..base).rev() {
            if self.is_halant(&records[at]) {
                if is_plain(&records[at + 1], &[ZWJ]) {
                    continue;
                }
                return at + 1;
            }
            if is_plain(&records[at], &MATRAS) {
                return left;
            }
        }
        left
    }

    /// Before which glyph the reph goes (Reph, Final place). O(records).
    fn seat_of_reph(&self, records: &[Record], base: Option<usize>) -> usize {
        let end = records.len();
        let limit = base.unwrap_or(end);
        if let Some(halant) = (1..limit).find(|&at| self.is_halant(&records[at])) {
            let joined = halant + 1 < limit && is_plain(&records[halant + 1], &[ZWJ]);
            return halant + 1 + usize::from(joined);
        }
        let below = match self.script {
            Script::Oriya | Script::Malayalam => AFTER_MAIN + 1,
            Script::Bengali => POST,
            _ => 0,
        };
        if let Some(base) = base.filter(|_| below > 0) {
            let others = records[base + 1..].iter();
            return base + 1 + others.take_while(|its| its.rank < below).count();
        }
        let signs = records[1..].iter().rev();
        let seat = end - signs.take_while(|its| its.rank == SIGNS).count();
        let matras = limit + 1..seat.saturating_sub(1);
        let halant = seat > 1
            && self.is_halant(&records[seat - 1])
            && (matras.into_iter()).any(|at| is_plain(&records[at], &MATRAS));
        seat - usize::from(halant)
    }

    /// Before which glyph up to `base` a ligature of `pref` goes (Forms of Ra
    /// that go before the base). O(records).
    fn seat_of_pref(&self, records: &[Record], base: usize) -> usize {
        if matches!(self.script, Script::Malayalam | Script::Tamil) {
            return base;
        }
        let stops = |its: &Record| self.is_halant(its) || is_plain(its, &MATRAS);
        records[..base].iter().rposition(stops).map_or(0, |at| {
            let joined = at + 1 < base && is_plain(&records[at + 1], &[ZWJ]);
            at + 1 + usize::from(joined && self.is_halant(&records[at]))
        })
    }

    /// The second arrangement of a syllable. O(places).
    fn rearrange(&self, job: &mut Job, places: Range<Place>) {
        let (start, end) = (places.start, places.end);
        let records = job.row.slice(places.clone());
        // Nothing stands before the base, and nothing goes there.
        if records[0].rank >= BASE && !records.iter().any(|its| self.has_pref(its)) {
            return;
        }
        let (mut base, held) = self.base_again(records);

        let main = base.unwrap_or(records.len() - 1);
        let left = of_rank(&records[..main], LEFT);
        if !left.is_empty() {
            let seat = start + self.seat_of_left(records, left.end, main);
            job.row.slide(start + left.start..seat, left.len());
            job.row.one_cluster(seat - left.len()..start + main + 1);
        }

        let records = job.row.slice(places.clone());
        if records[0].rank == REPH && is_ligature(&records[0]) != (records[0].kind == REPHA) {
            let seat = self.seat_of_reph(records, base);
            shift(&mut job.row, start..start + 1, start + seat);
            base = base.map(|base| base.saturating_sub(usize::from(base < seat)));
        }

        let records = job.row.slice(places.clone());
        if let Some(base) = base.filter(|_| !held)
            && let Some(given) = (base + 1..records.len()).find(|&at| self.has_pref(&records[at]))
            && is_ligature(&records[given])
        {
            let seat = start + self.seat_of_pref(records, base);
            shift(&mut job.row, start + given..start + given + 1, seat);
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
    let mut seen = [(0, 0); 64];
    syllables(job, &ARRANGED, |job, places| {
        model.arrange(job, places, &mut seen)
    });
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
