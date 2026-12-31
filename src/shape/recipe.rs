//! What a run asks of its font, and the recipe that this comes to (`run.md`,
//! Which shaper, Features, Who positions; `engine.md`, 12). The question is
//! worked out for every run, and its recipe once.

use std::cmp::Reverse;
use std::iter::once;
use std::ops::Range;
use std::sync::OnceLock;

use super::compare::numbers;
use super::sieve::Sieve;
use super::tags::{self, digits_without_letters, language_tags, tags_of};
use super::{
    Ask, Checked, Choice, Direction, Entry, Feature, Job, Joiners, Layout, Part, Place, Reach,
    Recipe, Run, Setting, Shaper, hidden, native_direction,
};
use crate::face::FaceInstance;
use crate::tables::layout::{self, LangSys, Table};
use crate::tables::{Font, Tag};
use crate::unicode::props::{GeneralCategory, Script, get};

/// The part of the scripts that ask for nothing of their own.
pub(super) static DEFAULT: Part = plain(Shaper::Default);
pub(super) static HEBREW: Part = plain(Shaper::Hebrew);

pub(super) const fn plain(shaper: Shaper) -> Part {
    Part {
        shaper,
        stages: &[],
        fixed: &[],
        kind: |_| [0; 2],
        goes_on: |_| false,
        rewrite: None,
        automaton: None,
        first: [&[]; 2],
        last: None,
    }
}

type Names = &'static [&'static [u8; 4]];

/// What every run asks for in its last stage, but for `mark` and `mkmk`.
fn every_run(direction: Direction) -> Names {
    #[rustfmt::skip]
    let horizontal: Names = &[
        b"abvm", b"blwm", b"calt", b"ccmp", b"clig", b"curs", b"dist", b"kern", b"liga", b"locl",
        b"rclt", b"rlig",
    ];
    match direction.is_vertical() {
        true => &[b"abvm", b"blwm", b"ccmp", b"locl", b"rlig", b"vert"],
        false => horizontal,
    }
}

/// The feature that the table `kern` belongs to in a run of this direction.
pub(super) fn kerning(direction: Direction) -> &'static [u8; 4] {
    match direction.is_vertical() {
        true => b"vkrn",
        false => b"kern",
    }
}

/// Matches of these features go across syllables.
pub(super) const fn ask(tags: Names, reach: Reach, joiners: Joiners) -> Ask {
    Ask {
        tags,
        inside: false,
        joiners,
        reach,
    }
}

/// Stands for the tag of a required feature.
const REQUIRED: Tag = Tag([0; 4]);

/// The value of `rand` if the caller gives none: each glyph draws.
const DRAWN: u32 = u32::MAX;

pub(super) const FRACTION_SLASH: char = '\u{2044}';

/// What a run asks of its font. Runs that ask the same share a recipe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Question {
    /// The script's own, also where `morx` serves the run.
    pub shaper: Shaper,
    /// Common where the part is the Default one, which treats all alike.
    pub script: Script,
    requested: Direction,
    shaped: Direction,
    morx: bool,
    /// Those of `GSUB` and `GPOS`.
    systems: [Option<System>; 2],
    /// In the order in which the caller names them last.
    wishes: Vec<Wish>,
}

/// What a table has for a script, a language and the coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct System {
    tag: Tag,
    script: u16,
    /// `None` for the script's default language system.
    language: Option<u16>,
    /// The record of the feature variations (V2).
    record: Option<u32>,
}

/// What the caller asks of a feature that the font has.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Wish {
    tag: Tag,
    /// The last value for the whole run, if there is one.
    whole: Option<u32>,
    /// The values for ranges, each once, no more than can find room.
    ranged: Vec<u32>,
    /// Whether a range comes last, so that ranges count.
    counts: bool,
}

impl Question {
    /// What `run` asks with the caller's `features`. O(log scripts + log
    /// languages), with requests also O((requests + features of the font) × log
    /// requests), and O(characters) where a right-to-left script is asked for
    /// left to right. A request for what is on anyway also asks
    /// [`Layout::may_have`].
    pub fn new(
        instance: &FaceInstance,
        checked: &Checked,
        morx: bool,
        run: &Run,
        features: &[Feature],
    ) -> Question {
        let tables = tables(instance.face().font());
        let records = records(instance);
        let counts = [checked.gsub.is_some(), checked.gpos.is_some()];
        let languages = language_tags(run.language);
        let systems = [0, 1].map(|its| {
            let table = tables[its].filter(|_| counts[its])?;
            System::find(&table, run.script, languages, records[its])
        });
        let shaper = match tags::shaper(run.script, systems[0].map(|system| system.tag)) {
            // Letters that join from right to left stand apart when upright.
            Shaper::Arabic if run.direction.is_vertical() => Shaper::Default,
            shaper => shaper,
        };
        let mut wishes = Vec::new();
        if !features.is_empty() {
            let listed = listed_in(&tables, &systems, run.direction);
            // Whether there are alternates to pick from.
            let picks = || {
                let gsub = checked.gsub.clone().and_then(|gsub| {
                    let data = instance.face().font().data().get(gsub)?;
                    Some(Layout {
                        data,
                        positions: false,
                    })
                });
                gsub.is_some_and(|gsub| gsub.may_have(3))
            };
            wishes = wishes_of(features, &listed, run.direction, picks);
        }
        let default = morx || shaper == Shaper::Default;
        Question {
            shaper,
            script: if default { Script::Common } else { run.script },
            requested: run.direction,
            shaped: shaped(run),
            morx,
            systems,
            wishes,
        }
    }
}

/// The direction that the lookups of `run` go in, down any vertical line
/// (`vertical.md`, Directions). O(1), and O(characters) where a right-to-left
/// script is asked for left to right.
pub(super) fn shaped(run: &Run) -> Direction {
    let as_asked = || digits_without_letters(&run.text[run.range.clone()]);
    match (native_direction(run.script), run.direction) {
        (_, asked) if asked.is_vertical() => Direction::TopToBottom,
        (Some(Direction::RightToLeft), asked @ Direction::LeftToRight) if as_asked() => asked,
        (native, asked) => native.unwrap_or(asked),
    }
}

/// The records of feature variations that `instance` chooses in `GSUB` and
/// `GPOS` (V2). O(records) at its first run, then O(1).
pub(super) fn records(instance: &FaceInstance) -> [Option<u32>; 2] {
    instance.feature_variations(|| {
        let tables = tables(instance.face().font());
        tables.map(|table| table?.feature_variations()?.find(instance.coords()))
    })
}

impl System {
    /// O(log scripts + log languages).
    fn find(
        table: &Table,
        script: Script,
        languages: tags::Tags,
        record: Option<u32>,
    ) -> Option<System> {
        let others = [b"DFLT", b"dflt", b"latn"].map(|tag| Some(Tag::new(tag)));
        let mut scripts = tags_of(script).into_iter().chain(others).flatten();
        let (tag, script) = scripts.find_map(|tag| Some((tag, table.find_script(tag)?)))?;
        let systems = table.script(script).ok()?;
        let mut languages = languages.into_iter().chain([others[1]]);
        Some(System {
            tag,
            script,
            language: languages.find_map(|tag| systems.find_language(tag?)),
            record,
        })
    }
}

/// `GSUB` and `GPOS`. O(1).
fn tables(font: Font<'_>) -> [Option<Table<'_>>; 2] {
    [b"GSUB", b"GPOS"].map(|tag| Table::parse(font.table(Tag::new(tag))?).ok())
}

/// A feature that the font has for the run: its tag, whether it is a required
/// one, and its number in `GSUB` or `GPOS`.
type Listed = (Tag, bool, [Option<u16>; 2]);

/// All of them, in the order of the tables, and behind those of the language
/// system for a vertical run the first `vert` of any (`vertical.md`, Features).
/// O(features).
fn listed_in(
    tables: &[Option<Table>; 2],
    systems: &[Option<System>; 2],
    direction: Direction,
) -> Vec<Listed> {
    let mut listed = Vec::new();
    for (number, (table, system)) in tables.iter().zip(systems).enumerate() {
        let Some(table) = table else {
            continue;
        };
        let language = system.and_then(|system| {
            let script = table.script(system.script).ok()?;
            script.language(system.language).ok()
        });
        let language = language.unwrap_or(LangSys::EMPTY);
        let vert = || table.find_feature(Tag::new(b"vert"));
        let vert = direction.is_vertical().then(vert).flatten();
        let features = language.features().map(|feature| (feature, false));
        let others = [(language.required, true)].into_iter();
        listed.reserve(language.features().size_hint().0 + 2);
        for (feature, required) in features.chain(others.chain(vert.map(|its| (its, false)))) {
            if feature < table.feature_count()
                && let Ok(tag) = table.feature_tag(feature)
            {
                let in_table = |table| (table == number).then_some(feature);
                listed.push((tag, required, [0, 1].map(in_table)));
            }
        }
    }
    listed
}

/// What `features` come to in a font that has those `listed`, for a run of this
/// direction. `picks`: whether the font may have alternates to pick from, asked
/// only if that matters. O((requests + listed) × log requests).
fn wishes_of(
    features: &[Feature],
    listed: &[Listed],
    direction: Direction,
    picks: impl FnOnce() -> bool,
) -> Vec<Wish> {
    let mut order: Vec<usize> = (0..features.len()).collect();
    order.sort_by_key(|&number| features[number].tag);
    // With the number of the last request, and whether the font has it.
    let mut wishes: Vec<(usize, bool, Wish)> = Vec::new();
    for numbers in order.chunk_by(|&one, &next| features[one].tag == features[next].tag) {
        let last = numbers[numbers.len() - 1];
        let mut wish = Wish {
            tag: features[last].tag,
            whole: None,
            ranged: Vec::new(),
            counts: features[last].range.is_some(),
        };
        for request in numbers.iter().map(|&number| &features[number]) {
            if request.range.is_none() {
                wish.whole = Some(request.value);
            } else if wish.ranged.len() <= 32 && !wish.ranged.contains(&request.value) {
                wish.ranged.push(request.value);
            }
        }
        wishes.push((last, false, wish));
    }
    // Kerning may have a table of its own.
    let kerning = Tag::new(kerning(direction));
    for tag in listed.iter().map(|its| its.0).chain([kerning]) {
        if let Ok(place) = wishes.binary_search_by_key(&tag, |its| its.2.tag) {
            wishes[place].1 = true;
        }
    }
    wishes.retain(|(_, has, wish)| *has && wish.tag != REQUIRED);
    // What is so anyway only shows where values are compared.
    let is_idle = |(_, _, wish): &(usize, bool, Wish)| {
        let as_ever = wish.whole == Some(1) && wish.ranged.is_empty();
        as_ever && every_run(direction).contains(&&wish.tag.0)
    };
    if wishes.iter().any(is_idle) && !picks() {
        wishes.retain(|wish| !is_idle(wish));
    }
    wishes.sort_unstable_by_key(|its| its.0);
    wishes.into_iter().map(|its| its.2).collect()
}

/// What the script, every run, the caller and the font say of a feature.
struct Want<'a> {
    tag: Tag,
    /// Its stage: `rvrn` is in stage 0, and the script's begin at 1.
    stage: u16,
    /// Its value if the caller gives none.
    value: u32,
    ask: Ask,
    /// The caller's wish, and its number from 1 in their order.
    wish: Option<(u32, &'a Wish)>,
    /// Its numbers in `GSUB` and `GPOS`.
    features: [Option<u16>; 2],
    /// Its part of [`Recipe::settings`].
    settings: Range<usize>,
}

impl<'a> Want<'a> {
    /// The caller's value for the whole run, and those for ranges if they count.
    fn given(&self) -> (Option<u32>, &'a [u32]) {
        let Some((_, wish)) = self.wish else {
            return (None, &[]);
        };
        let counts = wish.counts || self.ask.reach == Reach::AllBut;
        (wish.whole, if counts { &wish.ranged } else { &[] })
    }

    /// Whether its largest value in the run isn't 0. O(values).
    fn is_on(&self) -> bool {
        let (whole, ranged) = self.given();
        whole.unwrap_or(self.value) != 0 || ranged.iter().any(|&value| value != 0)
    }

    /// Its place in the order in which values count, the highest first (R3):
    /// what the caller names, then `rand`. All others have the value 1.
    fn turn(&self) -> Option<u32> {
        let drawn = (self.value == DRAWN).then_some(0);
        self.wish.map(|wish| wish.0).or(drawn)
    }
}

/// The stage that ends the substitutions.
fn last_stage(part: &Part) -> u16 {
    part.stages.len().max(1) as u16
}

/// The features that the font has `listed`, sorted by tag and each tag once, with what
/// the run asks of them. That goes by the script, else by what every run asks for, else
/// it is a feature that only the caller names. O(n log n) for those listed, and
/// O(log n) for each tag that the run asks for.
fn wants_of<'a>(question: &'a Question, part: &Part, mut listed: Vec<Listed>) -> Vec<Want<'a>> {
    use Joiners::{SteppedOver, ZwjSeen};
    use Reach::{Picked, Whole};
    let last = last_stage(part);
    let (whole, picked): (Names, Names) = match question.requested {
        Direction::LeftToRight => (&[b"ltra", b"ltrm"], &[b"frac", b"numr", b"dnom"]),
        Direction::RightToLeft => (&[b"rtla"], &[b"frac", b"numr", b"dnom", b"rtlm"]),
        Direction::TopToBottom | Direction::BottomToTop => (&[], &[b"frac", b"numr", b"dnom"]),
    };
    let plain = ask(every_run(question.requested), Whole, SteppedOver);
    // With `rclt` the stage of `calt` becomes the last one.
    let rclt = listed
        .iter()
        .any(|its| its.0.0 == *b"rclt" && !its.1 && its.2 != [None; 2]);
    let tag = |its: &Listed| if its.1 { REQUIRED } else { its.0 };
    listed.sort_by_key(tag);
    let mut wants: Vec<Want> = Vec::with_capacity(listed.len());
    for its in &listed {
        match wants.last_mut().filter(|want| want.tag == tag(its)) {
            // Of a language system's features with one tag the first counts.
            Some(want) => {
                want.features = [0, 1].map(|table| want.features[table].or(its.2[table]));
            }
            None => wants.push(Want {
                tag: tag(its),
                stage: last,
                value: 0,
                ask: plain,
                wish: None,
                features: its.2,
                settings: 0..0,
            }),
        }
    }
    let place = |wants: &[Want], tag| wants.binary_search_by_key(&tag, |want| want.tag);
    // Most of what a run asks for no font has.
    let bit = |tag: Tag| 1 << (u32::from_ne_bytes(tag.0).wrapping_mul(0x9E37_79B9) >> 26);
    let has = wants.iter().fold(0_u64, |has, want| has | bit(want.tag));
    let every = [
        (0, 1, ask(&[b"rvrn", &REQUIRED.0], Whole, SteppedOver)),
        (1, 1, ask(whole, Whole, SteppedOver)),
        (1, 1, ask(picked, Picked, SteppedOver)),
        (1, DRAWN, ask(&[b"rand"], Whole, SteppedOver)),
        (last, 1, plain),
        (last, 1, ask(&[b"mark", b"mkmk"], Whole, ZwjSeen)),
    ];
    let stages = (1..).zip(part.stages);
    let script = stages.flat_map(|(stage, its)| its.asks.iter().map(move |&ask| (stage, 1, ask)));
    for (stage, value, ask) in every.into_iter().chain(script) {
        for tag in ask.tags.iter().map(|tag| Tag::new(tag)) {
            if has & bit(tag) != 0
                && let Ok(place) = place(&wants, tag)
            {
                let want = &mut wants[place];
                (want.stage, want.value, want.ask) = (stage, value, ask);
            }
        }
    }
    for wish in (1..).zip(&question.wishes) {
        if let Ok(place) = place(&wants, wish.1.tag) {
            wants[place].wish = Some(wish);
        }
    }
    let calt = place(&wants, Tag::new(b"calt")).ok().filter(|_| rclt);
    let calt = calt.map(|calt| wants[calt].stage);
    for want in &mut wants {
        if Some(want.stage) == calt {
            want.stage = last;
        }
        // Down a line it is off, though Hangul asks for it.
        if question.requested.is_vertical() && want.tag.0 == *b"calt" {
            want.value = 0;
        }
        if let Some((_, on)) = part.fixed.iter().find(|its| *its.0 == want.tag.0) {
            (want.wish, want.value) = (None, u32::from(*on));
        }
    }
    wants
}

/// The settings of `wants`, in their order, and the switches that each glyph is
/// read with. The script's settings get a switch first and the others by the
/// order of the wishes. Those that find none left are dropped. O(n log n) for n
/// settings.
fn settings_of(wants: &[Want]) -> (Vec<Setting>, u32) {
    let mut settings = Vec::new();
    // The number of the wish, or 0 for the script's; the place of the setting;
    // whether glyphs are read with it.
    let mut claims: Vec<(u32, usize, bool)> = Vec::new();
    for want in wants {
        let (whole, ranged) = want.given();
        // A caller who turns it off but for a range leaves the script its choice.
        let picked = want.ask.reach == Reach::Picked && whole.unwrap_or(0) == 0;
        // A ZWNJ takes `half` away, also where the caller has it on everywhere.
        let taken = want.ask.reach == Reach::Picked && want.tag.0 == *b"half";
        let by_script = picked || taken || want.ask.reach == Reach::AllBut;
        let base = whole.filter(|_| !picked).unwrap_or(want.value);
        // Of the tags whose ranges don't count only `half` can have a switch, so
        // that `settle` needn't ask for others.
        let everywhere = !by_script && ranged.iter().all(|&value| value == base);
        let others = ranged.iter().copied().filter(|&value| value != base);
        let values = once(base).chain(others).enumerate();
        for (number, value) in values.filter(|its| its.1 != 0) {
            let first = number == 0;
            if !everywhere {
                let wish = want.wish.filter(|_| !(first && by_script));
                let rank = wish.map_or(0, |wish| wish.0);
                claims.push((rank, settings.len(), first && !picked));
            }
            settings.push(Setting {
                tag: want.tag,
                value,
                switch: 0,
                entries: 0..0,
            });
        }
    }
    claims.sort_by_key(|claim| claim.0);
    let mut start = 0;
    for (bit, (_, place, starts)) in (0..).zip(claims) {
        let setting = &mut settings[place];
        match 1u32.checked_shl(bit) {
            Some(switch) => setting.switch = switch,
            None => setting.value = 0,
        }
        start |= u32::from(starts) * setting.switch;
    }
    settings.retain(|setting| setting.value != 0);
    (settings, start)
}

/// A stage (top 16 bits), a lookup (next 16 bits), and the place of a feature that
/// names it among the wants (bottom 32 bits).
type Named = u64;

fn named_key(stage: u16, lookup: u16, place: u32) -> Named {
    u64::from(stage) << 48 | u64::from(lookup) << 32 | u64::from(place)
}

fn named_stage(named: Named) -> u16 {
    (named >> 48) as u16
}

fn named_lookup(named: Named) -> u16 {
    (named >> 32) as u16
}

fn named_place(named: Named) -> usize {
    named as u32 as usize
}

/// The lookups that `wants` name in table `number`, whose `record` of the
/// feature variations holds, in the order in which they run, `room` at most.
/// O(n log n) for them and the variations.
fn lookups_of(
    number: usize,
    table: Option<Table>,
    record: Option<u32>,
    wants: &[Want],
    mut room: usize,
) -> Vec<Named> {
    let Some(table) = table else {
        return Vec::new();
    };
    // Of a feature that is replaced twice the first counts.
    let mut replaced: Vec<(u16, Option<layout::Feature>)> = Vec::new();
    if let (Some(variations), Some(record)) = (table.feature_variations(), record) {
        replaced.extend(variations.substitutions(record));
        replaced.sort_by_key(|its| its.0);
    }
    let feature_of = |feature: u16| {
        if replaced.is_empty() {
            table.feature(feature).ok()
        } else {
            let other = replaced.partition_point(|its| its.0 < feature);
            match replaced.get(other) {
                Some(&(number, other)) if number == feature => other,
                _ => table.feature(feature).ok(),
            }
        }
    };
    let count: usize = wants
        .iter()
        .filter_map(|want| feature_of(want.features[number]?))
        .map(|its| its.lookups().size_hint().0)
        .sum();
    let mut named = Vec::with_capacity(count.min(room));
    for (place, want) in (0..).zip(wants) {
        let Some(feature) = want.features[number] else {
            continue;
        };
        let stage = if number == 0 { want.stage } else { 0 };
        if let Some(feature) = feature_of(feature) {
            let before = named.len();
            named.extend(
                feature
                    .lookups()
                    .take(room)
                    .map(|lookup| named_key(stage, lookup, place)),
            );
            room -= named.len() - before;
        }
    }
    named.sort_unstable();
    named.dedup();
    named
}

/// The bits of [`hidden`] that an entry of `GSUB` or `GPOS` steps over in its
/// input and around it.
fn pass(joiners: Joiners, positions: bool) -> [u8; 2] {
    use hidden::{FIXED, OTHER, ZWJ, ZWNJ};
    let more = OTHER | if positions { FIXED | ZWNJ } else { 0 };
    match joiners {
        Joiners::SteppedOver => [more | ZWJ, more | ZWJ | ZWNJ],
        Joiners::ZwjSeen => [more, more | ZWJ | ZWNJ],
        Joiners::Seen => [more, more | ZWJ],
    }
}

impl Recipe {
    /// The recipe for `question`. `part` is that of its shaper, or the Default
    /// one where `morx` serves the run. O(n log n) for the features asked for,
    /// those that the font has for the run, and the lookups that they name, of
    /// which 65.535 are taken in, and O(their subtables), of which
    /// [`Layout::room`] are.
    pub(super) fn new(
        instance: &FaceInstance,
        checked: &Checked,
        question: &Question,
        part: &'static Part,
    ) -> Recipe {
        use Shaper::{Arabic, Default, Hangul, Hebrew};
        let font = instance.face().font();
        let (shaper, [substitutes, places]) = (question.shaper, question.systems);
        let hebrew = places.is_some_and(|system| system.tag.0 == *b"hebr");
        let gpos = checked.gpos.is_some() && (shaper != Hebrew || question.morx || hebrew);
        let systems = [substitutes, places.filter(|_| gpos)];
        let [gsub, places] = tables(font);
        let tables = [gsub, places.filter(|_| gpos)];
        let mut listed = listed_in(&tables, &systems, question.requested);

        let falls_back = matches!(shaper, Default | Arabic | Hangul | Hebrew);
        let kerning = Tag::new(kerning(question.shaped));
        let kerns = |its: &Listed| its.0 == kerning && !its.1 && its.2[1].is_some();
        // Who asks for the table `kern` first has it checked.
        let kern = match falls_back && !listed.iter().any(kerns) {
            true => checked.kern(&font),
            false => None,
        };

        // A required feature runs with those of its tag if they are on.
        let required = listed.iter().find(|its| its.1 && its.2[0].is_some());
        let tag = required.map(|its| its.0);
        // How these are asked for counts, though the font may not have them.
        let asked = [Some(REQUIRED), tag, Some(kerning), Some(Tag::new(b"calt"))];
        listed.extend(
            asked
                .into_iter()
                .flatten()
                .map(|tag| (tag, false, [None; 2])),
        );
        let mut wants = wants_of(question, part, listed);
        wants.retain(Want::is_on);
        let with = wants.iter().find(|want| Some(want.tag) == tag);
        wants[0].stage = with.map_or(0, |want| want.stage);
        wants.retain(|want| want.features != [None; 2] || kern.is_some() && want.tag == kerning);
        let on = |tag: &[u8; 4]| wants.iter().find(|want| want.tag.0 == *tag);
        let (settings, start) = settings_of(&wants);
        let is_on = settings.iter().any(|setting| setting.tag == kerning);
        let mut recipe = Recipe {
            part,
            shaper,
            tag: substitutes.map(|system| system.tag),
            shaped: question.shaped,
            entries: Vec::new(),
            subtables: Vec::new(),
            placing: 0,
            steps: Vec::new(),
            choices: Vec::new(),
            settings,
            start,
            morx: question.morx,
            gpos,
            mark: on(b"mark").is_some_and(|want| want.features[1].is_some()),
            kern: is_on && kern.is_some(),
            beside: falls_back && !gpos && kern.is_none_or(|kern| !kern.across),
            indic: OnceLock::new(),
        };
        wants.retain_mut(|want| {
            want.settings = recipe.places_of(want.tag);
            !want.settings.is_empty()
        });
        wants.sort_by_key(|want| Reverse(want.turn()));
        let records = records(instance);
        let layouts = [0, 1].map(|number| {
            let place = [&checked.gsub, &checked.gpos][number];
            let data = place.clone().and_then(|place| font.data().get(place));
            Layout {
                data: data.unwrap_or(&[]),
                positions: number == 1,
            }
        });
        let lists = layouts.map(Layout::list);
        let named = [0, 1].map(|number| {
            lookups_of(
                number,
                tables[number],
                records[number],
                &wants,
                u16::MAX.into(),
            )
        });
        // Reserve once for both tables so `GPOS` never copies `GSUB`'s entries or subtables.
        let (mut entries, mut subtables) = (0_usize, 0_usize);
        for number in [0, 1] {
            let Some(list) = lists[number] else {
                continue;
            };
            let mut count = 0_usize;
            for one in named[number].chunk_by(|a, b| a >> 32 == b >> 32) {
                entries += 1;
                count += layouts[number].length_in(list, named_lookup(one[0]));
            }
            subtables += count.min(layouts[number].room());
        }
        recipe.entries.reserve_exact(entries.min(u16::MAX.into()));
        recipe.subtables.reserve_exact(subtables);
        for number in [0, 1] {
            recipe.placing = recipe.entries.len() as u16;
            recipe.enter(layouts[number], lists[number], &named[number], &wants);
        }
        // The room for lookups and subtables that aren't there.
        recipe.entries.shrink_to_fit();
        recipe.subtables.shrink_to_fit();
        recipe
    }

    /// Adds the entries of `GSUB` with the steps between its stages, or those of
    /// `GPOS`. O(settings of the features named + subtables).
    fn enter(
        &mut self,
        layout: Layout,
        list: Option<(usize, &[u8])>,
        named: &[Named],
        wants: &[Want],
    ) {
        let last = if layout.positions {
            0
        } else {
            last_stage(self.part)
        };
        let Some(list) = list else {
            for stage in 0..=last {
                let its = usize::from(stage).checked_sub(1);
                if let Some(then) = its.and_then(|its| self.part.stages.get(its)?.then) {
                    self.steps.push((self.entries.len() as u16, then));
                }
            }
            return;
        };
        let mut room = layout.room();
        let has_turns =
            !layout.positions && wants.first().is_some_and(|want| want.turn().is_some());
        let mut lookups = named.chunk_by(|a, b| a >> 32 == b >> 32).peekable();
        for stage in 0..=last {
            while let Some(one) = lookups.next_if(|one| named_stage(one[0]) == stage) {
                if self.entries.len() == usize::from(u16::MAX) {
                    break;
                }
                self.add(layout, list, one, wants, has_turns, &mut room);
            }
            let its = usize::from(stage).checked_sub(1);
            if let Some(then) = its.and_then(|its| self.part.stages.get(its)?.then) {
                self.steps.push((self.entries.len() as u16, then));
            }
        }
    }

    /// The first entry from `number` on that may look out of a syllable, or how many
    /// there are if none does. O(entries).
    pub(super) fn across(&self, number: u16) -> u16 {
        let entries = &self.entries[usize::from(number)..];
        number + entries.iter().take_while(|entry| entry.inside).count() as u16
    }

    /// The entry of lookup `number` as far as `layout` tells, whose subtables join
    /// [`Recipe::subtables`]. `None` if none begins at a glyph, or there is no
    /// `room` for them any more. O(subtables).
    #[cfg(test)]
    pub(super) fn read_in(
        &mut self,
        layout: Layout,
        number: u16,
        room: &mut usize,
    ) -> Option<Entry> {
        let list = layout.list()?;
        let (entry, _) = self.read_in_list(layout, list, number, false, room)?;
        Some(entry)
    }

    /// Reads lookup `number` from `list`, and also tells whether any
    /// subtable may pick alternates when `check_picks` is true. O(subtables).
    fn read_in_list(
        &mut self,
        layout: Layout,
        list: (usize, &[u8]),
        number: u16,
        check_picks: bool,
        room: &mut usize,
    ) -> Option<(Entry, bool)> {
        let lookup = layout.lookup_in(list, number)?;
        *room = room.checked_sub(lookup.len())?;
        let first = self.subtables.len();
        let mut sieve = Sieve::default();
        let mut plain = layout.positions && matches!(lookup.kind, 2 | 9);
        let mut pair = plain;
        let mut picks = false;
        let mut crosses = false;
        let mut min_glyph = u16::MAX;
        let mut max_glyph = 0_u16;
        let mut disjoint = true;
        let mut prev_last = None::<u16>;
        for offset in numbers(lookup.offsets) {
            let before = self.subtables[first..].last();
            if let Some(subtable) = lookup.subtable_into(offset, before, 64, &mut sieve) {
                if plain {
                    plain = subtable.kind == 2 && !subtable.has_second(layout.data);
                }
                if pair {
                    pair = subtable.kind == 2;
                }
                if check_picks {
                    picks |= matches!(subtable.kind, 3 | 5 | 6);
                }
                crosses |= match layout.positions {
                    false => !matches!(subtable.kind, 1..=3),
                    true => subtable.kind != 1,
                };
                min_glyph = min_glyph.min(subtable.first);
                max_glyph = max_glyph.max(subtable.last);
                if disjoint {
                    disjoint = prev_last.is_none_or(|prev| prev < subtable.first);
                    prev_last = Some(subtable.last);
                }
                self.subtables.push(subtable);
            }
        }
        let first_sub = self.subtables.get(first)?;
        Some((
            Entry {
                lookup: number,
                flags: lookup.flags,
                mark_set: lookup.mark_set,
                min_glyph,
                max_glyph,
                backwards: first_sub.kind == 8 && !layout.positions,
                plain,
                pair,
                disjoint,
                crosses,
                subtables: first as u32..self.subtables.len() as u32,
                sieve,
                ..Entry::default()
            },
            picks,
        ))
    }

    /// Adds the entry of a lookup that the features in `one` name, which stand in
    /// their turn. O(their settings), and as [`Recipe::read_in_list`].
    fn add(
        &mut self,
        layout: Layout,
        list: (usize, &[u8]),
        one: &[Named],
        wants: &[Want],
        has_turns: bool,
        room: &mut usize,
    ) {
        let Some((mut entry, picks)) =
            self.read_in_list(layout, list, named_lookup(one[0]), has_turns, room)
        else {
            return;
        };
        let positions = layout.positions;
        let (number, start) = (self.entries.len() as u16, self.choices.len());
        let (mut input, mut around, mut switches) = (u8::MAX, u8::MAX, 0);
        let (mut everywhere, mut picked) = (false, !picks);
        // The feature of the smallest tag decides, a required one before all.
        let (mut decides, mut inside) = (None, false);
        for &named in one {
            let want = &wants[named_place(named)];
            let pass = pass(want.ask.joiners, positions);
            (input, around) = (input & pass[0], around & pass[1]);
            if decides.is_none_or(|tag| want.tag < tag) {
                (decides, inside) = (Some(want.tag), want.ask.inside && !positions);
            }
            for setting in self.settings[want.settings.clone()].iter_mut().rev() {
                switches |= setting.switch;
                everywhere |= setting.switch == 0;
                if !positions {
                    if setting.entries.end == 0 {
                        setting.entries.start = number;
                    }
                    setting.entries.end = number + 1;
                }
                if !picked && want.turn().is_some() {
                    self.choices.push(Choice {
                        switch: setting.switch,
                        alternate: (setting.value != DRAWN).then_some(setting.value),
                    });
                    picked = setting.switch == 0;
                }
            }
        }
        // Behind 65.535 choices, an entry takes those of the one before it.
        let choices = if !picks {
            start as u16..start as u16
        } else {
            let choices = match (u16::try_from(self.choices.len()), self.entries.last()) {
                (Err(_), Some(before)) => before.choices.clone(),
                (end, _) => start as u16..end.unwrap_or(0),
            };
            self.choices.truncate(usize::from(u16::MAX));
            choices
        };
        entry.switches = if everywhere { 0 } else { switches };
        entry.input = input;
        entry.around = around;
        entry.inside = inside;
        entry.choices = choices;
        self.entries.push(entry);
    }
}

/// Sets the switches of the fractions, and those of the caller's ranges over
/// all that the script has set so far. It stands between the two rows of
/// [`Part::first`], while clusters rise, or fall in a run that is shaped against
/// the direction asked for. O(glyphs + requests × log glyphs + glyphs in each
/// range).
pub(super) fn settle(job: &mut Job) {
    fractions(job);
    let rises = job.run.direction == job.recipe.shaped;
    // Its ranges don't count if a request for the whole run comes last.
    let half = job.features.iter().rfind(|its| its.tag.0 == *b"half");
    let whole = half.filter(|its| its.range.is_none()).map(|its| its.tag);
    for feature in job.features {
        if whole == Some(feature.tag) {
            continue;
        }
        let settings = job.recipe.settings_of(feature.tag);
        let off = settings.iter().fold(0, |off, setting| off | setting.switch);
        let Some(range) = feature.range.clone().filter(|_| off != 0) else {
            continue;
        };
        let its = settings.iter().find(|its| its.value == feature.value);
        let on = its.map_or(0, |setting| setting.switch);
        let [start, end] = [range.start, range.end].map(|byte| {
            let (mut low, mut high) = (0, job.row.len());
            while low < high {
                let middle = (low + high) / 2;
                if (job.row.cluster(middle) < byte) == rises {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low
        });
        let places = if rises { start..end } else { end..start };
        if !job.work.pass(places.len() as u64) {
            return;
        }
        for place in places {
            job.row.switch(place, off, on);
        }
    }
}

/// Finds the fractions, flags each and sets its switches. O(glyphs).
fn fractions(job: &mut Job) {
    let switch = |tag| Some(job.recipe.setting(tag)?.switch);
    let [frac, numr, dnom] = [switch(b"frac"), switch(b"numr"), switch(b"dnom")];
    let text = &job.run.text[job.run.range.clone()];
    let length = job.row.len();
    if frac.or(numr.and(dnom)).is_none()
        || !text.contains(FRACTION_SLASH)
        || !job.work.pass(length as u64)
    {
        return;
    }
    let [frac, numr, dnom] = [frac, numr, dnom].map(|switch| switch.unwrap_or(0));
    let (before, after) = match job.recipe.shaped {
        Direction::RightToLeft => (dnom, numr),
        _ => (numr, dnom),
    };
    let is_digit = |job: &Job, place: &Place| {
        get(job.row[*place].character).general_category == GeneralCategory::Nd
    };
    for slash in 0..length {
        if job.row[slash].character != FRACTION_SLASH {
            continue;
        }
        let digits = (0..slash).rev().take_while(|place| is_digit(job, place));
        let start = slash - digits.count();
        let digits = (slash + 1..length).take_while(|place| is_digit(job, place));
        let end = slash + 1 + digits.count();
        if start == slash || end == slash + 1 {
            continue;
        }
        job.row.flag(start..end);
        (start..slash).for_each(|place| job.row.switch(place, 0, frac | before));
        job.row.switch(slash, 0, frac);
        (slash + 1..end).for_each(|place| job.row.switch(place, 0, frac | after));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::face::{Face, Scratch};
    use crate::shape::work::Work;
    use crate::shape::{Record, Stage};
    use crate::tables::tests::{Bytes, sfnt};

    const LTR: Direction = Direction::LeftToRight;
    const RTL: Direction = Direction::RightToLeft;

    /// The language systems of a script: its tag, that of the language, or
    /// `dflt` for the default one, the required feature and the others.
    type Systems<'a> = [(&'a [u8; 4], &'a [u8; 4], Option<u16>, &'a [u16])];

    /// A list of `records`: a tag, if they have one, and the 16-bit offset of a
    /// structure, which stand behind it in order. O(bytes).
    fn list(records: Vec<(Option<&[u8; 4]>, Vec<u8>)>) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(records.len() as u16);
        let tags = records.iter().filter(|record| record.0.is_some());
        let mut at = 2 + 2 * records.len() + 4 * tags.count();
        for (tag, structure) in &records {
            tag.iter().for_each(|tag| _ = out.tag(tag));
            out.u16(at as u16);
            at += structure.len();
        }
        records.iter().for_each(|record| _ = out.bytes(&record.1));
        out.0
    }

    fn numbers(numbers: &[u16]) -> Vec<u8> {
        numbers
            .iter()
            .flat_map(|number| number.to_be_bytes())
            .collect()
    }

    fn feature(lookups: &[u16]) -> Vec<u8> {
        [numbers(&[0, lookups.len() as u16]), numbers(lookups)].concat()
    }

    /// A `GSUB` or `GPOS` with a lookup of each of `kinds`: 1, or 3 for
    /// alternates, or 0 for one without subtables. With `replaced` its variations
    /// hold everywhere and replace these features' lookups. O(bytes).
    fn layout(
        systems: &Systems,
        features: &[(&[u8; 4], &[u16])],
        kinds: &[u16],
        replaced: &[(u16, &[u16])],
    ) -> Vec<u8> {
        let mut scripts = Vec::new();
        for of_script in systems.chunk_by(|one, next| one.0 == next.0) {
            let mut languages = Bytes::default();
            let own = of_script.iter().filter(|system| system.1 != b"dflt");
            let mut at = 4 + 6 * own.clone().count();
            let mut head = Bytes::default();
            let default = of_script.iter().filter(|system| system.1 == b"dflt");
            head.u16(if default.clone().count() > 0 {
                at as u16
            } else {
                0
            });
            head.u16(own.clone().count() as u16);
            for (_, tag, required, others) in default.chain(own) {
                if *tag != b"dflt" {
                    head.tag(tag).u16(at as u16);
                }
                let required = required.unwrap_or(0xFFFF);
                languages.bytes(&numbers(&[0, required, others.len() as u16]));
                languages.bytes(&numbers(others));
                at += 6 + 2 * others.len();
            }
            scripts.push((Some(of_script[0].0), [head.0, languages.0].concat()));
        }
        let scripts = list(scripts);
        let of_tag = features
            .iter()
            .map(|(tag, lookups)| (Some(*tag), feature(lookups)));
        let features = list(of_tag.collect());
        let lookup = |kind: &u16| match kind {
            0 => numbers(&[1, 0, 0]),
            // Alternates: a coverage of glyph 1, and one set of two glyphs.
            3 => numbers(&[3, 0, 1, 8, 1, 14, 1, 8, 2, 2, 3, 1, 1, 1]),
            _ => numbers(&[1, 0, 1, 8, 1, 6, 0, 1, 1, 1]),
        };
        let lookups = list(kinds.iter().map(|kind| (None, lookup(kind))).collect());
        let mut out = Bytes::default();
        let (second, third) = (14 + scripts.len(), 14 + scripts.len() + features.len());
        let end = if replaced.is_empty() {
            0
        } else {
            third + lookups.len()
        };
        out.bytes(&numbers(&[1, 1, 14, second as u16, third as u16]));
        out.u32(end as u32)
            .bytes(&scripts)
            .bytes(&features)
            .bytes(&lookups);
        if !replaced.is_empty() {
            out.u16(1).u16(0).u32(1).u32(0).u32(16);
            out.u16(1).u16(0).u16(replaced.len() as u16);
            let mut at = 6 + 6 * replaced.len();
            for (number, lookups) in replaced {
                out.u16(*number).u32(at as u32);
                at += 4 + 2 * lookups.len();
            }
            for (_, lookups) in replaced {
                out.bytes(&feature(lookups));
            }
        }
        out.0
    }

    /// One for script `DFLT` whose lookups are each named by a feature.
    fn simple(tags: &[&[u8; 4]]) -> Vec<u8> {
        let all: Vec<u16> = (0..tags.len() as u16).collect();
        let features: Vec<(&[u8; 4], &[u16])> = tags.iter().copied().zip(all.chunks(1)).collect();
        layout(
            &[(b"DFLT", b"dflt", None, &all)],
            &features,
            &vec![1; tags.len()],
            &[],
        )
    }

    struct Opened {
        instance: FaceInstance,
        checked: Checked,
    }

    fn open(tables: Vec<(&[u8; 4], Vec<u8>)>) -> Opened {
        let mut head = Bytes::default();
        head.u32(0x0001_0000)
            .u32(0)
            .u32(0)
            .u32(0x5F0F_3CF5)
            .u16(0)
            .u16(1000);
        head.bytes(&[0; 34]);
        let mut all = vec![
            (b"head", head.0),
            (
                b"hhea",
                [numbers(&[1]), vec![0; 32], numbers(&[1])].concat(),
            ),
            (b"maxp", numbers(&[0, 0x5000, 4])),
            (b"hmtx", numbers(&[500, 0, 0, 0, 0])),
        ];
        all.extend(tables);
        let face = Face::parse(sfnt(0x0001_0000, &all).into(), 0).expect("a sound face");
        let checked = Checked::new(&face.font());
        Opened {
            instance: FaceInstance::new(Arc::new(face), &[]),
            checked,
        }
    }

    fn run(script: Script, language: &'static str, direction: Direction) -> Run<'static> {
        Run {
            text: "ab",
            range: 0..2,
            script,
            language,
            direction,
            size: 0,
        }
    }

    /// `tag=value` or `tag[start:end]=value`, one or more.
    fn requests(text: &str) -> Vec<Feature> {
        let request = |text: &str| {
            let (name, value) = text.split_once('=').expect("a value");
            let range = name.get(5..name.len() - 1).map(|range| {
                let (start, end) = range.split_once(':').expect("a range");
                start.parse().unwrap()..end.parse().unwrap()
            });
            Feature {
                tag: Tag(name.as_bytes()[..4].try_into().unwrap()),
                value: value.parse().unwrap(),
                range,
            }
        };
        text.split_whitespace().map(request).collect()
    }

    impl Opened {
        fn question(&self, run: &Run, features: &str) -> Question {
            Question::new(
                &self.instance,
                &self.checked,
                false,
                run,
                &requests(features),
            )
        }

        fn recipe(&self, run: &Run, features: &str, part: &'static Part) -> Recipe {
            let question = self.question(run, features);
            Recipe::new(&self.instance, &self.checked, &question, part)
        }

        fn latin(&self, features: &str) -> Recipe {
            self.recipe(&run(Script::Latin, "", LTR), features, &DEFAULT)
        }
    }

    /// The entries by their lookups: `i` for one inside a syllable, `@` and its
    /// switches for one that isn't on everywhere, `|` for a step, and `/` before
    /// those of `GPOS`.
    fn entries(recipe: &Recipe) -> String {
        let mut out = Vec::new();
        for number in 0..=recipe.entries.len() as u16 {
            let steps = recipe.steps.iter().filter(|step| step.0 == number);
            out.extend(steps.map(|_| "|".to_string()));
            if number == recipe.placing {
                out.push("/".to_string());
            }
            if let Some(entry) = recipe.entries.get(usize::from(number)) {
                let inside = if entry.inside { "i" } else { "" };
                let switches = match entry.switches {
                    0 => String::new(),
                    switches => format!("@{switches:b}"),
                };
                out.push(format!("{}{inside}{switches}", entry.lookup));
            }
        }
        out.join(" ")
    }

    fn settings(recipe: &Recipe) -> String {
        let show = |setting: &Setting| {
            let tag = String::from_utf8_lossy(&setting.tag.0).into_owned();
            format!("{tag}={}@{:b}", setting.value, setting.switch)
        };
        let all: Vec<String> = recipe.settings.iter().map(show).collect();
        all.join(" ")
    }

    fn step(_: &mut Job) {}

    const fn asks(tags: Names, inside: bool, joiners: Joiners, reach: Reach) -> Ask {
        Ask {
            tags,
            inside,
            joiners,
            reach,
        }
    }

    /// A part with syllables: two stages inside them, and one across them.
    static SYLLABIC: Part = Part {
        stages: &[
            Stage {
                asks: &[],
                then: Some(step),
            },
            Stage {
                asks: &[asks(
                    &[b"locl", b"ccmp"],
                    true,
                    Joiners::SteppedOver,
                    Reach::Whole,
                )],
                then: None,
            },
            Stage {
                asks: &[asks(&[b"half"], true, Joiners::Seen, Reach::Picked)],
                then: Some(step),
            },
            Stage {
                asks: &[asks(&[b"pres"], false, Joiners::ZwjSeen, Reach::Whole)],
                then: None,
            },
        ],
        fixed: &[(b"liga", false), (b"clig", true)],
        ..plain(Shaper::Indic)
    };

    #[test]
    fn lookups_run_by_stage_and_then_by_number() {
        let tags = [
            b"pres", b"half", b"ccmp", b"locl", b"rvrn", b"ss01", b"frac", b"ltra", b"calt",
            b"rand",
        ];
        let font = open(vec![
            (b"GSUB", simple(&tags)),
            (b"GPOS", simple(&[b"mark", b"half"])),
        ]);
        // Default: `rvrn`, then all in the order of their numbers.
        assert_eq!(entries(&font.latin("")), "4 2 3 6@1 7 8 9 / 0");
        assert_eq!(entries(&font.latin("ss01=1 calt=0")), "4 2 3 5 6@1 7 9 / 0");
        // A script's stages: fractions, the direction and `rand` in the first.
        let recipe = font.recipe(&run(Script::Devanagari, "", LTR), "ss01=1", &SYLLABIC);
        assert_eq!(entries(&recipe), "4 6@1 7 9 | 2i 3i 1i@10 | 0 5 8 / 0 1@10");
        assert_eq!(recipe.placing, 10);
        assert_eq!(
            recipe.steps.iter().map(|step| step.0).collect::<Vec<_>>(),
            [4, 7]
        );
        let systems: &Systems = &[(b"DFLT", b"dflt", None, &[0, 1])];
        let features: [(&[u8; 4], &[u16]); 2] = [(b"locl", &[0]), (b"rand", &[1])];
        let draws = open(vec![(b"GSUB", layout(systems, &features, &[1, 3], &[]))]);
        let recipe = draws.recipe(&run(Script::Devanagari, "", LTR), "", &SYLLABIC);
        assert_eq!(entries(&recipe), "1 | 0i | /");
        // Without any table the steps remain.
        let recipe = open(vec![]).recipe(&run(Script::Devanagari, "", LTR), "", &SYLLABIC);
        assert_eq!(entries(&recipe), "| | /");
    }

    #[test]
    fn a_lookup_is_one_entry_for_all_features_of_a_stage() {
        // Lookup 0 under `ccmp`, inside a syllable, and `half`, in the next stage;
        // 1 under `pres`, which sees ZWJ, and `calt`; 2 twice under one; 3 has no
        // subtables, and 9 is past the list.
        let features: [(&[u8; 4], &[u16]); 5] = [
            (b"calt", &[1, 3, 2, 9, 2]),
            (b"ccmp", &[0]),
            (b"half", &[0]),
            (b"locl", &[0]),
            (b"pres", &[1]),
        ];
        let systems: &Systems = &[(b"DFLT", b"dflt", None, &[0, 1, 2, 3, 4])];
        let gsub = layout(systems, &features, &[1, 1, 1, 0], &[]);
        let font = open(vec![(b"GSUB", gsub.clone()), (b"GPOS", gsub)]);
        let recipe = font.recipe(&run(Script::Devanagari, "", LTR), "", &SYLLABIC);
        assert_eq!(entries(&recipe), "| 0i 0i@1 | 1 2 / 0 1 2");
        let (zwj, zwnj, fixed, other) = (hidden::ZWJ, hidden::ZWNJ, hidden::FIXED, hidden::OTHER);
        let all = zwj | zwnj | fixed | other;
        let passes: Vec<_> = recipe
            .entries
            .iter()
            .map(|entry| (entry.input, entry.around))
            .collect();
        assert_eq!(
            passes,
            [
                (zwj | other, zwj | zwnj | other),
                (other, zwj | other),
                (other, zwj | zwnj | other),
                (zwj | other, zwj | zwnj | other),
                // `GPOS` steps over all but a ZWJ in the input.
                (all & !zwj, all),
                (all & !zwj, all),
                (all, all),
            ]
        );
        let setting = |tag| recipe.setting(tag).map(|setting| setting.entries.clone());
        assert_eq!(
            (setting(b"half"), setting(b"calt")),
            (Some(1..2), Some(2..4))
        );
        // `mark` sees a ZWJ too.
        let recipe = open(vec![(b"GPOS", simple(&[b"mark", b"dist"]))]).latin("");
        assert_eq!(recipe.entries[0].input, all & !zwj);
        assert_eq!(recipe.entries[1].input, all);
    }

    #[test]
    fn a_table_chooses_its_script_and_language() {
        let features: [(&[u8; 4], &[u16]); 6] = [
            (b"liga", &[0]),
            (b"liga", &[1]),
            (b"liga", &[2]),
            (b"liga", &[3]),
            (b"liga", &[4]),
            (b"liga", &[5]),
        ];
        let kinds = [1; 6];
        let gsub =
            |systems: &Systems| open(vec![(b"GSUB", layout(systems, &features, &kinds, &[]))]);
        let of = |font: &Opened, script, language| {
            let recipe = font.recipe(&run(script, language, LTR), "", &DEFAULT);
            (entries(&recipe), recipe.tag.map(|tag| tag.0))
        };
        let font = gsub(&[
            (b"DFLT", b"dflt", None, &[0]),
            (b"cyrl", b"BGR ", None, &[1]),
            (b"latn", b"dflt", None, &[2, 3]),
            (b"latn", b"NLD ", None, &[4]),
            (b"latn", b"ROM ", None, &[]),
        ]);
        // Of two features with one tag the first counts.
        assert_eq!(
            of(&font, Script::Latin, "en"),
            ("2 /".into(), Some(*b"latn"))
        );
        assert_eq!(
            of(&font, Script::Latin, "nl"),
            ("4 /".into(), Some(*b"latn"))
        );
        assert_eq!(of(&font, Script::Latin, "ro"), ("/".into(), Some(*b"latn")));
        assert_eq!(of(&font, Script::Greek, ""), ("0 /".into(), Some(*b"DFLT")));
        // No default language system.
        assert_eq!(
            of(&font, Script::Cyrillic, "ru"),
            ("/".into(), Some(*b"cyrl"))
        );
        assert_eq!(
            of(&font, Script::Cyrillic, "bg"),
            ("1 /".into(), Some(*b"cyrl"))
        );
        // Neither the script nor `DFLT`.
        let font = gsub(&[
            (b"grek", b"dflt", None, &[0]),
            (b"latn", b"dflt", None, &[1]),
        ]);
        assert_eq!(
            of(&font, Script::Cyrillic, ""),
            ("1 /".into(), Some(*b"latn"))
        );
        let font = gsub(&[(b"grek", b"dflt", None, &[0])]);
        assert_eq!(of(&font, Script::Cyrillic, ""), ("/".into(), None));
    }

    #[test]
    fn a_required_feature_is_on_whatever_the_caller_asks() {
        let features: [(&[u8; 4], &[u16]); 2] = [(b"ss01", &[1]), (b"rvrn", &[0])];
        let systems: &Systems = &[(b"DFLT", b"dflt", Some(0), &[1])];
        let table = layout(systems, &features, &[1, 1], &[]);
        let font = open(vec![(b"GSUB", table.clone()), (b"GPOS", table)]);
        // It stands in the stage of its tag if that is asked for, else first.
        for (asked, expected) in [
            ("", "0 1 | | / 0 1"),
            ("ss01=0", "0 1 | | / 0 1"),
            ("ss01[0:1]=0", "0 1 | | / 0 1"),
            ("ss01=1", "0 | | 1 / 0 1"),
            ("ss01[0:1]=2", "0 | | 1 / 0 1"),
        ] {
            let recipe = font.recipe(&run(Script::Devanagari, "", LTR), asked, &SYLLABIC);
            assert_eq!(entries(&recipe), expected, "{asked}");
            assert_eq!(recipe.setting(b"ss01"), None);
        }
        // It keeps an entry on everywhere and outside syllables.
        let features: [(&[u8; 4], &[u16]); 2] = [(b"ccmp", &[0]), (b"half", &[0])];
        for (required, expected) in [(None, "| 0i 0i@1 | /"), (Some(0), "| 0 0i@1 | /")] {
            let systems: &Systems = &[(b"DFLT", b"dflt", required, &[0, 1])];
            let font = open(vec![(b"GSUB", layout(systems, &features, &[1], &[]))]);
            let recipe = font.recipe(&run(Script::Devanagari, "", LTR), "", &SYLLABIC);
            assert_eq!(entries(&recipe), expected);
        }
    }

    #[test]
    fn requests_for_a_tag_count_in_their_order() {
        let font = open(vec![(b"GSUB", simple(&[b"liga", b"salt"]))]);
        for (asked, expected, start) in [
            ("", "liga=1@0", 0),
            ("dlig=1", "liga=1@0", 0),
            ("liga=0", "", 0),
            ("salt=3", "liga=1@0 salt=3@0", 0),
            ("salt=3 salt=0", "liga=1@0", 0),
            ("salt[0:1]=1", "liga=1@0 salt=1@1", 0),
            ("salt[0:1]=0", "liga=1@0", 0),
            // A last request for the whole run leaves out the ranges.
            ("salt[0:1]=1 salt=0", "liga=1@0", 0),
            ("salt[0:1]=1 salt=2", "liga=1@0 salt=2@0", 0),
            // A last range brings them all back.
            (
                "salt[0:1]=1 salt=0 salt[2:3]=2",
                "liga=1@0 salt=1@1 salt=2@10",
                0,
            ),
            ("salt=2 salt[0:1]=1", "liga=1@0 salt=2@1 salt=1@10", 1),
            ("liga[0:1]=0", "liga=1@1", 1),
            ("liga[0:1]=1", "liga=1@0", 0),
            // The one named last gets its switch last.
            ("salt[0:1]=1 liga[0:1]=0", "liga=1@10 salt=1@1", 2),
            ("liga[0:1]=0 salt[0:1]=1", "liga=1@1 salt=1@10", 1),
        ] {
            let recipe = font.latin(asked);
            assert_eq!(
                (settings(&recipe).as_str(), recipe.start),
                (expected, start),
                "{asked}"
            );
        }
        // Features that a part turns off or on for good.
        let font = open(vec![(b"GSUB", simple(&[b"clig", b"liga"]))]);
        let recipe = font.recipe(&run(Script::Khmer, "", LTR), "clig=0 liga=1", &SYLLABIC);
        assert_eq!(settings(&recipe), "clig=1@0");
    }

    #[test]
    fn a_scripts_choice_yields_to_the_whole_run_only() {
        let font = open(vec![(b"GSUB", simple(&[b"half", b"calt"]))]);
        let devanagari = run(Script::Devanagari, "", LTR);
        for (asked, expected, start) in [
            ("", "calt=1@0 half=1@1", 0),
            ("half=0", "calt=1@0", 0),
            // A ZWNJ takes `half` away, and nothing else.
            ("half=1", "calt=1@0 half=1@1", 1),
            ("half=2", "calt=1@0 half=2@1", 1),
            ("half[0:1]=0 half=1", "calt=1@0 half=1@1", 1),
            ("half=1 half[0:1]=1", "calt=1@0 half=1@1", 1),
            ("half[0:1]=1", "calt=1@0 half=1@1", 0),
            ("half[0:1]=0", "calt=1@0 half=1@1", 0),
            ("half[0:1]=2", "calt=1@0 half=1@1 half=2@10", 0),
            ("half=0 half[0:1]=1", "calt=1@0 half=1@1", 0),
        ] {
            let recipe = font.recipe(&devanagari, asked, &SYLLABIC);
            assert_eq!(
                (settings(&recipe).as_str(), recipe.start),
                (expected, start),
                "{asked}"
            );
        }
        // The other way round, all ranges count.
        static ALL_BUT: Part = Part {
            stages: &[Stage {
                asks: &[asks(&[b"calt"], false, Joiners::SteppedOver, Reach::AllBut)],
                then: None,
            }],
            ..plain(Shaper::Hangul)
        };
        for (asked, expected, start) in [
            ("", "calt=1@1", 1),
            ("calt=0", "", 0),
            ("calt=1", "calt=1@1", 1),
            ("calt[0:1]=1 calt=0", "calt=1@1", 0),
            ("calt[0:1]=2 calt=1", "calt=1@1 calt=2@10", 1),
        ] {
            let recipe = font.recipe(&run(Script::Hangul, "", LTR), asked, &ALL_BUT);
            assert_eq!(
                (settings(&recipe).as_str(), recipe.start),
                (expected, start),
                "{asked}"
            );
        }
    }

    #[test]
    fn past_thirty_two_switches_those_named_last_are_off() {
        let tags: Vec<[u8; 4]> = (10..60)
            .map(|n| format!("ss{n}").into_bytes())
            .map(|tag| tag.try_into().unwrap())
            .collect();
        let mut tags: Vec<&[u8; 4]> = tags.iter().collect();
        tags.push(b"frac");
        let font = open(vec![(b"GSUB", simple(&tags))]);
        // From the last to the first, so that the tags' order doesn't decide.
        let asked =
            |feature: &dyn Fn(u32) -> String| (10..60).rev().map(feature).collect::<String>();
        let recipe = font.latin(&asked(&|n| format!("ss{n}[0:1]=1 ")));
        assert_eq!(recipe.settings.len(), 32);
        assert_eq!(
            recipe.setting(b"frac").map(|setting| setting.switch),
            Some(1)
        );
        assert_eq!(
            recipe.setting(b"ss59").map(|setting| setting.switch),
            Some(2)
        );
        assert_eq!(
            recipe.setting(b"ss29").map(|setting| setting.switch),
            Some(1 << 31)
        );
        assert_eq!((recipe.setting(b"ss28"), recipe.entries.len()), (None, 32));
        // Two values count twice, and those of the whole run not at all.
        let recipe = font.latin(&asked(&|n| match n {
            59 => "ss59=7 ".into(),
            _ => format!("ss{n}[0:1]=1 ss{n}[1:2]=2 "),
        }));
        assert_eq!(recipe.settings.len(), 33);
        assert_eq!(recipe.settings_of(Tag::new(b"ss58")).len(), 2);
        assert_eq!(recipe.settings_of(Tag::new(b"ss43")).len(), 1);
        assert_eq!(recipe.setting(b"ss42"), None);
        let many: String = (1..100)
            .map(|value| format!("ss10[0:1]={value} "))
            .collect();
        assert_eq!(font.latin(&many).settings.len(), 32);
    }

    #[test]
    fn an_alternate_is_picked_by_the_feature_named_last() {
        let features: [(&[u8; 4], &[u16]); 4] = [
            (b"ccmp", &[0]),
            (b"rand", &[0]),
            (b"salt", &[0]),
            (b"ss01", &[0, 1]),
        ];
        let choices = |features: &[(&[u8; 4], &[u16])], listed: &[u16], asked: &str| {
            let systems: &Systems = &[(b"DFLT", b"dflt", None, listed)];
            let recipe =
                open(vec![(b"GSUB", layout(systems, features, &[3, 1], &[]))]).latin(asked);
            let entry =
                &recipe.entries[recipe.entries.len() - 1 - usize::from(asked.contains("ss01"))];
            let its = usize::from(entry.choices.start)..usize::from(entry.choices.end);
            let show = |choice: &Choice| match choice.alternate {
                Some(value) => format!("{value}@{:b}", choice.switch),
                None => format!("?@{:b}", choice.switch),
            };
            recipe.choices[its]
                .iter()
                .map(show)
                .collect::<Vec<_>>()
                .join(" ")
        };
        for (listed, asked, expected) in [
            (&[0, 2, 3][..], "", ""),
            (&[0, 2, 3], "salt=2", "2@0"),
            (&[0, 2, 3], "ccmp=1 salt=2 ss01=3", "3@0"),
            (&[0, 2, 3], "ss01=3 salt=2 ccmp=1", "1@0"),
            (&[0, 2, 3], "ss01=3 salt[0:1]=2", "2@1 3@0"),
            (&[0, 2, 3], "salt[0:1]=2 salt[1:2]=3", "3@10 2@1"),
            // Unnamed, `rand` draws, and behind what the caller names.
            (&[0, 1, 2, 3], "", "?@0"),
            (&[0, 1, 2, 3], "salt[0:1]=2", "2@1 ?@0"),
            (&[0, 1, 2, 3], "rand=2", "2@0"),
            (&[0, 1, 2, 3], "rand=0", ""),
            (&[0, 1, 2, 3], "rand[0:1]=1", "1@10 ?@1"),
        ] {
            assert_eq!(
                choices(&features, listed, asked),
                expected,
                "{listed:?} {asked}"
            );
        }
        // Without alternates there are none.
        assert_eq!(
            open(vec![(b"GSUB", simple(&[b"ccmp"]))])
                .latin("ccmp=1")
                .choices,
            []
        );
    }

    #[test]
    fn calt_joins_the_last_stage_with_rclt_and_all_of_its_own() {
        const ASK: Ask = asks(&[b"calt", b"rlig"], false, Joiners::ZwjSeen, Reach::Whole);
        static JOINING: Part = Part {
            stages: &[
                Stage {
                    asks: &[ASK],
                    then: Some(step),
                },
                Stage {
                    asks: &[],
                    then: None,
                },
            ],
            ..plain(Shaper::Arabic)
        };
        let arabic = run(Script::Arabic, "", RTL);
        let calt = simple(&[b"calt", b"rlig"]);
        let empty = layout(
            &[(b"DFLT", b"dflt", None, &[0])],
            &[(b"rclt", &[])],
            &[],
            &[],
        );
        let font = open(vec![(b"GSUB", calt.clone())]);
        assert_eq!(entries(&font.recipe(&arabic, "", &JOINING)), "0 1 | /");
        // Listed in either table, without lookups or turned off.
        let font = open(vec![(b"GSUB", calt), (b"GPOS", empty.clone())]);
        assert_eq!(entries(&font.recipe(&arabic, "", &JOINING)), "| 0 1 /");
        let recipe = font.recipe(&arabic, "rclt=0", &JOINING);
        assert_eq!(entries(&recipe), "| 0 1 /");
        assert_eq!(recipe.entries[0].input, hidden::OTHER);
        // Even if the font has no `calt`.
        let font = open(vec![(b"GSUB", simple(&[b"rlig"])), (b"GPOS", empty)]);
        assert_eq!(entries(&font.recipe(&arabic, "", &JOINING)), "| 0 /");
        // A required feature tagged `rclt` alone does not move `calt` to the last stage.
        let required_rclt = layout(
            &[(b"DFLT", b"dflt", Some(2), &[0, 1])],
            &[(b"calt", &[0]), (b"rlig", &[1]), (b"rclt", &[2])],
            &[1, 1, 1],
            &[],
        );
        let font = open(vec![(b"GSUB", required_rclt)]);
        assert_eq!(entries(&font.recipe(&arabic, "", &JOINING)), "0 1 | 2 /");
    }

    #[test]
    fn variations_replace_the_lookups_of_a_feature() {
        let systems: &Systems = &[(b"DFLT", b"dflt", Some(3), &[0, 1, 2])];
        let features: [(&[u8; 4], &[u16]); 4] = [
            (b"ccmp", &[0]),
            (b"liga", &[1]),
            (b"rvrn", &[]),
            (b"zero", &[]),
        ];
        // Not in order, and `rvrn` twice.
        let replaced: [(u16, &[u16]); 4] = [(2, &[2]), (3, &[4]), (0, &[]), (2, &[3])];
        let font = open(vec![(
            b"GSUB",
            layout(systems, &features, &[1; 5], &replaced),
        )]);
        assert_eq!(entries(&font.latin("")), "2 4 1 /");
    }

    #[test]
    fn a_question_keeps_what_the_font_tells_apart() {
        let systems: &Systems = &[
            (b"DFLT", b"dflt", None, &[0]),
            (b"latn", b"dflt", None, &[0]),
            (b"latn", b"NLD ", None, &[0]),
        ];
        let gsub = |kind| layout(systems, &[(b"liga", &[0]), (b"salt", &[0])], &[kind], &[]);
        let font = open(vec![(b"GSUB", gsub(1))]);
        let ask = |language, features| font.question(&run(Script::Latin, language, LTR), features);
        assert_eq!(ask("", ""), ask("nb", ""));
        assert_ne!(ask("", ""), ask("nl", ""));
        // `salt` isn't listed, and `liga` is on anyway.
        assert_eq!(ask("", ""), ask("", "salt=1 liga=1"));
        assert_ne!(ask("", ""), ask("", "liga=0"));
        assert_ne!(ask("", ""), ask("", "liga=2"));
        assert_ne!(ask("", ""), ask("", "liga[0:1]=1"));
        assert_ne!(ask("", ""), ask("", "kern=0"));
        // Where a range stands doesn't matter, nor what else is named.
        assert_eq!(
            ask("", "liga[0:1]=0"),
            ask("", "salt=1 liga[1:2]=0 liga[7:9]=0")
        );
        assert_ne!(ask("", "liga[0:1]=0"), ask("", "liga[0:1]=0 liga=1"));
        // With alternates the caller's 1 is no longer the font's.
        let other = open(vec![(b"GSUB", gsub(3))]);
        let latin = run(Script::Latin, "", LTR);
        assert_ne!(other.question(&latin, ""), other.question(&latin, "liga=1"));
        // Scripts of the Default shaper are one if the font has them as one.
        let of = |script| font.question(&run(script, "", LTR), "");
        assert_eq!(of(Script::Greek), of(Script::Cyrillic));
        assert_ne!(of(Script::Greek), of(Script::Latin));
        assert_ne!(of(Script::Greek), of(Script::Thai));
    }

    #[test]
    fn a_run_is_shaped_in_the_direction_of_its_script() {
        let font = open(vec![(
            b"GSUB",
            simple(&[b"ltra", b"ltrm", b"rtla", b"rtlm"]),
        )]);
        for (script, text, asked, shaped, expected) in [
            (Script::Latin, "a", LTR, LTR, "0 1 /"),
            (Script::Latin, "a", RTL, LTR, "2 3@1 /"),
            (Script::Hebrew, "\u{5D0}", LTR, RTL, "0 1 /"),
            (Script::Hebrew, "\u{5D0}", RTL, RTL, "2 3@1 /"),
            (Script::Hebrew, "1", LTR, LTR, "0 1 /"),
            (Script::Hebrew, "1\u{5D0}", LTR, RTL, "0 1 /"),
            (Script::Hebrew, "1", RTL, RTL, "2 3@1 /"),
            (Script::Runic, "\u{16A0}", RTL, RTL, "2 3@1 /"),
        ] {
            // The text around the run doesn't count.
            let around = format!("\u{5D0}{text}\u{5D0}");
            let run = Run {
                text: &around,
                range: 2..2 + text.len(),
                ..run(script, "", asked)
            };
            let recipe = font.recipe(&run, "", &DEFAULT);
            assert_eq!(
                (recipe.shaped, entries(&recipe).as_str()),
                (shaped, expected),
                "{text}"
            );
        }
    }

    #[test]
    fn the_tables_tell_who_positions() {
        // Version 0 with a subtable of format 0 for one pair.
        let kern = |coverage| numbers(&[0, 1, 0, 20, coverage, 1, 6, 0, 0, 1, 2, 50]);
        let (along, across) = (kern(1), kern(5));
        // The last subtable's length counts for nothing, also past the table (Q7).
        let mut longer = across.clone();
        longer[7] += 1;
        // No version that there is.
        let mut faulty = across.clone();
        faulty[1] = 2;
        // They leave no switch for `kern`.
        let values = (1..=40).map(|value| format!("ss10[0:1]={value} "));
        let many = values.collect::<String>() + "kern=0 kern[0:1]=1";
        let has_kern = simple(&[b"kern", b"mark"]);
        let of_hebr = |tag| layout(&[(tag, b"dflt", None, &[0])], &[(b"mark", &[0])], &[1], &[]);
        let required = layout(
            &[(b"DFLT", b"dflt", Some(0), &[])],
            &[(b"kern", &[0])],
            &[1],
            &[],
        );
        let ask = |script, asked: &str, morx, tables: Vec<(&[u8; 4], Vec<u8>)>| {
            let font = open(tables);
            let run = run(script, "", LTR);
            let question =
                Question::new(&font.instance, &font.checked, morx, &run, &requests(asked));
            let recipe = Recipe::new(&font.instance, &font.checked, &question, &DEFAULT);
            let says = [
                (recipe.gpos, 'g'),
                (recipe.mark, 'm'),
                (recipe.kern, 'k'),
                (recipe.beside, 'b'),
            ];
            says.iter()
                .filter(|its| its.0)
                .map(|its| its.1)
                .collect::<String>()
        };
        use Script::{Arabic, Devanagari, Hebrew, Latin, Thai};
        for (script, asked, tables, expected) in [
            (Latin, "", vec![], "b"),
            (Thai, "", vec![(b"kern", along.clone())], ""),
            (Devanagari, "", vec![(b"kern", along.clone())], ""),
            (Latin, "", vec![(b"kern", along.clone())], "kb"),
            (Latin, "kern=0", vec![(b"kern", along.clone())], "b"),
            (
                Latin,
                "kern=0 kern[0:1]=1",
                vec![(b"kern", along.clone())],
                "kb",
            ),
            (Arabic, "", vec![(b"kern", across.clone())], "k"),
            (Latin, "kern=0", vec![(b"kern", across)], ""),
            (Latin, "", vec![(b"kern", longer)], "k"),
            (Latin, "", vec![(b"kern", faulty)], "b"),
            (
                Latin,
                &many,
                vec![(b"kern", along.clone()), (b"GSUB", simple(&[b"ss10"]))],
                "b",
            ),
            (
                Latin,
                "",
                vec![(b"kern", along.clone()), (b"GPOS", has_kern.clone())],
                "gm",
            ),
            (Latin, "mark=0", vec![(b"GPOS", has_kern.clone())], "g"),
            (Latin, "mark[0:9]=0", vec![(b"GPOS", has_kern)], "gm"),
            (
                Latin,
                "",
                vec![(b"kern", along.clone()), (b"GPOS", required)],
                "gk",
            ),
            (
                Hebrew,
                "",
                vec![(b"kern", along.clone()), (b"GPOS", of_hebr(b"DFLT"))],
                "kb",
            ),
            (
                Hebrew,
                "",
                vec![(b"kern", along.clone()), (b"GPOS", of_hebr(b"hebr"))],
                "gmk",
            ),
            // A table that lists no script counts, one that is refused doesn't.
            (Latin, "", vec![(b"GPOS", layout(&[], &[], &[], &[]))], "g"),
            (Latin, "", vec![(b"GPOS", vec![0, 2])], "b"),
        ] {
            assert_eq!(
                ask(script, asked, false, tables),
                expected,
                "{script:?} {asked}"
            );
        }
        // With `morx` a `GPOS` needn't have `hebr`, and Thai still has no `kern`.
        let tables = vec![(b"kern", along.clone()), (b"GPOS", of_hebr(b"DFLT"))];
        assert_eq!(ask(Hebrew, "", true, tables), "gmk");
        assert_eq!(ask(Thai, "", true, vec![(b"kern", along)]), "");
        let font = open(vec![(b"kern", kern(1))]);
        let recipe = font.latin("kern[0:1]=0");
        assert_eq!((settings(&recipe).as_str(), recipe.start), ("kern=1@1", 1));
    }

    /// The switches of a row of `text` that is read with the recipe's, a glyph
    /// for each character, and the places before which a break is unsafe.
    fn settled(font: &Opened, run: &Run, asked: &str, part: &'static Part) -> (Vec<u32>, String) {
        let recipe = font.recipe(run, asked, part);
        let (work, mut scratch) = (Work::of_run(run.text.len()), Scratch::default());
        let features = requests(asked);
        let mut job = Job::new(
            &font.instance,
            run,
            &features,
            &font.checked,
            &recipe,
            &work,
            &mut scratch,
        );
        let mut records: Vec<Record> = run
            .text
            .char_indices()
            .map(|(place, character)| Record {
                character,
                cluster: place as u32,
                switches: recipe.start,
                ..Record::default()
            })
            .collect();
        if recipe.shaped != run.direction {
            records.reverse();
        }
        records.into_iter().for_each(|record| job.row.push(record));
        settle(&mut job);
        let row = (0..job.row.len()).map(|place| &job.row[place]);
        let shown = |flag| if flag { '!' } else { '.' };
        (
            row.map(|record| record.switches).collect(),
            job.row.flags().into_iter().map(shown).collect(),
        )
    }

    #[test]
    fn ranges_lie_over_each_other_by_clusters() {
        let font = open(vec![(b"GSUB", simple(&[b"liga", b"salt"]))]);
        let latin = |direction| Run {
            text: "a\u{E9}cde",
            range: 0..6,
            ..run(Script::Latin, "", direction)
        };
        // `é` has two bytes: a range that begins in it misses it.
        for (asked, expected) in [
            ("salt[1:4]=1", [0, 1, 1, 0, 0]),
            ("salt[2:4]=1", [0, 0, 1, 0, 0]),
            ("salt[0:2]=1", [1, 1, 0, 0, 0]),
            ("salt[4:99]=1", [0, 0, 0, 1, 1]),
            ("salt[3:3]=1 salt[5:1]=1", [0; 5]),
            ("salt=1 salt[1:4]=0", [1, 0, 0, 1, 1]),
            ("liga[0:1]=0 salt[0:9]=1", [2, 3, 3, 3, 3]),
            // Values 1 and 2 have a switch each, and the later request counts.
            ("salt[0:4]=1 salt[1:9]=2 salt[4:5]=0", [1, 2, 2, 0, 2]),
            ("salt[0:4]=1 salt=0 salt[5:6]=1", [1, 1, 1, 0, 1]),
            ("salt[0:4]=1 salt=0", [0; 5]),
        ] {
            assert_eq!(
                settled(&font, &latin(LTR), asked, &DEFAULT).0,
                expected,
                "{asked}"
            );
            let mut falling = settled(&font, &latin(RTL), asked, &DEFAULT).0;
            falling.reverse();
            assert_eq!(falling, expected, "{asked}, against the script");
        }
        // Switches that aren't the caller's stay.
        let font = open(vec![(b"GSUB", simple(&[b"half", b"liga"]))]);
        let devanagari = run(Script::Devanagari, "", LTR);
        for (asked, expected) in [
            ("half=1 liga[0:1]=0 liga=1", [1, 1]),
            ("half=1 half[0:1]=0", [0, 1]),
            ("half[0:1]=0 half=1", [1, 1]),
        ] {
            let switches = settled(&font, &devanagari, asked, &SYLLABIC).0;
            assert_eq!(switches, expected, "{asked}");
        }
    }

    #[test]
    fn digits_around_a_fraction_slash_are_a_fraction() {
        let font = open(vec![(b"GSUB", simple(&[b"dnom", b"frac", b"numr"]))]);
        let show = |font: &Opened, script, text: &'static str, asked: &str| {
            let run = Run {
                text,
                range: 0..text.len(),
                ..run(script, "", if script == Script::Arabic { RTL } else { LTR })
            };
            let (switches, unsafe_before) = settled(font, &run, asked, &DEFAULT);
            let digits = switches
                .iter()
                .map(|switches| format!("{switches}"))
                .collect::<String>();
            (digits, unsafe_before)
        };
        // `dnom` has switch 1, `frac` 2 and `numr` 4.
        for (text, switches, unsafe_before) in [
            ("12\u{2044}34a", "662330", ".!!!!."),
            ("a1\u{2044}2", "0623", "..!!"),
            ("1\u{2044}2\u{2044}3", "62723", ".!!!!"),
            ("1/2", "000", "..."),
            ("\u{2044}2", "00", ".."),
            ("1\u{2044}", "00", ".."),
            ("1\u{2044}\u{2044}2", "0000", "...."),
            ("a\u{2044}2 1\u{2044}2", "0000623", ".....!!"),
            ("\u{B2}\u{2044}2", "000", "..."),
        ] {
            let expected = (switches.to_string(), unsafe_before.to_string());
            assert_eq!(show(&font, Script::Latin, text, ""), expected, "{text}");
        }
        // Shaped right to left, what stands before is the denominator.
        let arabic = "\u{661}\u{2044}\u{662}";
        assert_eq!(show(&font, Script::Arabic, arabic, "").0, "326");
        assert_eq!(show(&font, Script::Latin, "1\u{2044}2", "frac=0").0, "201");
        assert_eq!(
            show(&font, Script::Latin, "1\u{2044}2", "frac=0 numr=0").0,
            "000"
        );
        assert_eq!(
            show(&font, Script::Latin, "1\u{2044}2", "frac[0:2]=0").0,
            "403"
        );
        let font = open(vec![(b"GSUB", simple(&[b"dnom"]))]);
        assert_eq!(show(&font, Script::Latin, "1\u{2044}2", "").0, "000");
    }

    #[test]
    fn what_is_not_there_takes_no_room() {
        // The second lookup names 3.000 subtables by null offsets.
        let systems: &Systems = &[(b"DFLT", b"dflt", None, &[0])];
        let mut gsub = layout(systems, &[(b"liga", &[0, 1])], &[1, 0], &[]);
        gsub.truncate(gsub.len() - 2);
        gsub.extend(numbers(&[3_000]));
        gsub.extend([0; 6_000]);
        let recipe = open(vec![(b"GSUB", gsub)]).latin("");
        assert_eq!((recipe.entries.len(), recipe.subtables.len()), (1, 1));
        assert_eq!(recipe.entries.capacity(), 1);
        assert_eq!(recipe.subtables.capacity(), 1);
    }

    #[test]
    fn a_recipe_takes_in_a_bounded_number_of_subtables() {
        // Two lookups that share their bytes, `count` times one subtable, and one
        // of a single subtable behind them.
        let recipe = |count: u16| {
            let systems: &Systems = &[(b"DFLT", b"dflt", None, &[0])];
            let mut gsub = layout(systems, &[(b"liga", &[0, 1, 2])], &[], &[]);
            gsub.truncate(gsub.len() - 2);
            let subtable = [1, 6, 0, 1, 1, 1];
            gsub.extend(numbers(&[3, 28, 28, 8, 1, 0, 1, 8]));
            gsub.extend(numbers(&subtable));
            gsub.extend(numbers(&[1, 0, count]));
            gsub.extend(numbers(&vec![6 + 2 * count; count.into()]));
            gsub.extend(numbers(&subtable));
            gsub.resize(1 << 20, 0);
            open(vec![(b"GSUB", gsub)]).latin("")
        };
        assert_eq!(recipe(16_383).entries.len(), 3);
        let full = recipe(16_384);
        assert_eq!((full.entries.len(), full.subtables.len()), (2, 32_768));
        assert!(2 * full.bytes() < super::super::run::BYTES);
    }

    #[test]
    fn a_recipe_of_a_hostile_font_ends() {
        // 200 features that all have one table, of 2.100 lookups.
        let named: Vec<u16> = (0..2100).collect();
        let all: Vec<u16> = (0..200).collect();
        let tags: Vec<[u8; 4]> = (0..200)
            .map(|n: u16| format!("x{n:03}").into_bytes().try_into().unwrap())
            .collect();
        let systems: &Systems = &[(b"DFLT", b"dflt", None, &all)];
        let mut gsub = layout(systems, &[], &[3; 2100], &[]);
        let at = u16::try_from(gsub.len()).expect("a place for the features");
        gsub[6..8].copy_from_slice(&at.to_be_bytes());
        gsub.extend(numbers(&[200]));
        for tag in &tags {
            gsub.extend(tag);
            gsub.extend(numbers(&[2 + 6 * 200]));
        }
        gsub.extend(feature(&named));
        let font = open(vec![(b"GSUB", gsub)]);
        assert!(font.checked.gsub.is_some());
        // Of 420.000 lookups named 65.535 are read, and they are all there are.
        let all = (0..200).map(|n| format!("x{n:03}={} ", n + 1));
        let recipe = font.latin(&all.collect::<String>());
        assert_eq!((recipe.settings.len(), recipe.entries.len()), (200, 2100));
        // 32 choices for an entry are too many for the last ones, which share.
        let one = (0..200).map(|n| format!("x000[0:1]={} ", n + 1));
        let recipe = font.latin(&one.collect::<String>());
        assert_eq!((recipe.settings.len(), recipe.entries.len()), (32, 2100));
        assert_eq!(recipe.choices.len(), 65_535);
        for entry in &recipe.entries {
            assert_eq!(entry.choices.len(), 32);
        }
    }
}
