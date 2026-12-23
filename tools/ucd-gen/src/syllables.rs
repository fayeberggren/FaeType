//! `src/shape/tables/syllables.rs`: what the scripts whose letters form
//! syllables take each character for, and the automata that cut their runs.
//!
//! A line of a table of kinds is a kind and what has it: code points as
//! `XXXX` or `XXXX..YYYY`, an Indic_Syllabic_Category, or the value of another
//! property as `gc=Lo`. `A&B` asks for both, and `!A` for anything else. The
//! first line that fits a character decides, and one that none fits has the
//! kind 0. A kind that ends in `…` goes on with the character's position.
//!
//! The syllables are in the notation of [`crate::automaton`], over the names
//! of kinds. A line `TYPE : A` is a type of syllable. The longest one wins,
//! and of equally long ones the first.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt::Write;
use std::fs;
use std::path::Path;

use crate::automaton::{
    ANSWERS, Item, Names, Open, done, follow, least, lines, names, number, sequence,
};
use crate::props::Columns;
use crate::segment::column;
use crate::trie;
use crate::ucd::{self, CODE_POINTS, Ucd, range};

/// Characters that the scripts of Microsoft's nine pages use, and those of no
/// script.
const INDIC_KINDS: &str = "
    ra           0930 09B0 09F0 0A30 0AB0 0B30 0BB0 0C30 0CB0 0D30
    consonant    0A72 0A73
    sign         0953 0954
    tone         1CE2..1CE8 1CED
    symbol       1CE9..1CEC 1CEE..1CF1 A8F2..A8F7
    matra        0A51
    late_matra   0A40
    nukta        0AFB 0B55
    placeholder  09FC 0C80 0D04 2015 2022 25FB..25FE
    circle       25CC
    none         !scx=Deva&!scx=Beng&!scx=Guru&!scx=Gujr&!scx=Orya&!scx=Taml&!scx=Telu&!scx=Knda&!scx=Mlym&!sc=Zyyy&!sc=Zinh
    consonant    Consonant Consonant_Dead
    medial       Consonant_Medial
    stacker      Consonant_With_Stacker
    repha        Consonant_Preceding_Repha
    vowel        Vowel_Independent
    matra        Vowel_Dependent Pure_Killer
    halant       Virama
    nukta        Nukta
    loose_sign   Bindu&InPC=NA Visarga&InPC=NA Syllable_Modifier&InPC=NA Gemination_Mark&InPC=NA
    sign         Bindu Visarga Syllable_Modifier Gemination_Mark
    tone         Cantillation_Mark
    placeholder  Consonant_Placeholder Number
    symbol       Avagraha
    zwj          Joiner
    zwnj         Non_Joiner
";

const INDIC: &str = "
    joiner      = zwj | zwnj
    any_sign    = sign | loose_sign
    nuktas      = nukta? nukta?
    full        = (consonant | ra) zwj? nuktas
    link        = joiner? halant (zwj nukta?)?
    vowel_sign  = joiner* (matra | any_sign? late_matra) nukta? halant?
    reph        = ra halant | repha
    signs       = (joiner? any_sign any_sign? zwnj?)? tone*
    slots       = (link full)* medial? (link | halant zwnj | vowel_sign*) signs
    letter      : (repha | stacker)? full slots
    letter      : reph? vowel nuktas (slots | zwj)
    letter      : ((repha | stacker)? placeholder | reph? circle) nuktas slots
    foreign     : symbol nukta? signs
    foreign     : loose_sign
    broken      : reph? nuktas slots
    foreign     : Any
";

/// Before those of `INDIC_KINDS`, for the characters of no script.
const KHMER_KINDS: &str = "
    consonant    1780..1799 179B..17B3
    ra           179A
    halant       17D2
    shifter      17C9 17CA 17CC
    over         17C6 17CB 17CD..17D1
    end          17C7 17C8 17D3 17DD
    left         17C1..17C3
    above        17B7..17BA 17BE
    below        17BB..17BD
    right        17B6 17BF 17C0 17C4 17C5
    placeholder  17D9 17E0..17E9 25CC
    none         !sc=Zyyy&!sc=Zinh
";

const KHMER: &str = "
    joiner      = zwj | zwnj
    base        = consonant | ra
    full        = base (joiner? shifter)?
    overs       = (joiner* over)*
    matras      = overs left? overs below? overs (joiner? above)? overs right? overs
    slots       = shifter? (halant full)* (halant | matras (halant base)? end*)
    letter      : (full | placeholder) slots
    broken      : slots
    foreign     : Any
";

/// As `KHMER_KINDS`.
const MYANMAR_KINDS: &str = "
    consonant    1000..1003 1005..101A 101C..102A 103F 104E 1050..1055 105B..105D 1061 1065 1066
    consonant    106E..1070 1075..1081 108E A9E0..A9E4 A9E7..A9EF A9FA..A9FE AA60..AA6F AA71..AA73
    consonant    AA7A AA7E AA7F
    ra           1004 101B 105A
    halant       1039
    asat         103A
    dot          1037 AA7C AA7D
    anusvara     1032 1036
    medial_ya    103B 105E 105F
    medial_ra    103C
    medial_wa    103D 1082
    medial_ha    103E
    medial_la    1060
    pwo          1063 1064 1069..106D AA7B
    sign         1038 1087..108D 108F 109A..109C
    selector     FE00..FE0F
    left         1031 1084
    above        102D 102E 1033..1035 1071..1074 1085 1086 109D A9E5
    below        102F 1030 1058 1059
    right        102B 102C 1056 1057 1062 1067 1068 1083
    placeholder  1040..104B 1090..1099 25CC A9F0..A9F9 AA74..AA76 116D0..116E3
    none         !sc=Zyyy&!sc=Zinh
";

const MYANMAR: &str = "
    joiner      = zwj | zwnj
    kinzi       = ra asat halant
    base        = consonant | ra
    dots        = dot asat?
    medials     = medial_ya? asat? medial_ra? ((medial_wa medial_ha? medial_la? | medial_ha medial_la? | medial_la) asat?)?
    lefts       = (left selector?)*
    others      = above* below* anusvara* dots?
    rights      = (right medial_ha? medial_la? asat* above* anusvara* dots?)*
    signs       = (sign | loose_sign | pwo anusvara* dot? asat?)*
    slots       = (halant base selector?)* (halant | asat* medials lefts others rights signs joiner?)
    letter      : kinzi? (base | placeholder) selector? slots
    foreign     : joiner | loose_sign
    broken      : kinzi? selector? slots
    foreign     : Any
";

/// Beside Microsoft's additional files, in their format.
const CATEGORIES: &str = "
    0F18..0F19 ; Vowel_Dependent
    0F3E..0F3F ; Vowel_Dependent
";
const POSITIONS: &str = "
    11302..11303 ; Top
    114C1 ; Top
";

/// The classes of the Universal Shaping Engine.
const UNIVERSAL_KINDS: &str = "
    O      sc=Arab sc=Laoo sc=Samr sc=Syrc sc=Thai
    O      2015 2022 25FB..25FE 115F 1160 3164 FFA0 1BCA0..1BCA3
    CGJ    Joiner gc=Mn&DI=Y gc=Mc&DI=Y gc=Me&DI=Y
    B      Number Consonant Consonant_Head_Letter Tone_Letter Vowel_Independent
    B      jt=C jt=D jt=L jt=R
    B      gc=Lo&Avagraha gc=Lo&Bindu gc=Lo&Consonant_Final gc=Lo&Consonant_Medial
    B      gc=Lo&Consonant_Subjoined gc=Lo&Vowel gc=Lo&Vowel_Dependent
    GB     Consonant_Placeholder
    AL     0DCA
    TT     1A60
    H      Virama
    ST     Invisible_Stacker
    N      Brahmi_Joining_Number
    HN     Number_Joiner
    CS     Consonant_With_Stacker
    RK     Reordering_Killer
    SUB    Consonant_Subjoined
    R      Consonant_Preceding_Repha Consonant_Prefixed
    ZWNJ   Non_Joiner
    G      Hieroglyph
    HR     Hieroglyph_Mirror
    HM     Hieroglyph_Modifier
    J      Hieroglyph_Joiner
    SB     Hieroglyph_Mark_Begin Hieroglyph_Segment_Begin
    SE     Hieroglyph_Mark_End Hieroglyph_Segment_End
    M…     Consonant_Medial Consonant_Initial_Postfixed
    CM…    Nukta Gemination_Mark Consonant_Killer
    SY…    Symbol_Modifier
    V…     Vowel Vowel_Dependent Pure_Killer
    VM…    Bindu Visarga Tone_Mark Cantillation_Mark Register_Shifter 1CE2..1CE8 1CED
    F…     Consonant_Final Consonant_Succeeding_Repha
    FXPst  Syllable_Modifier&InPC=NA
    FX…    Syllable_Modifier
    none   Other&DI=Y gc=Zs
    O      0000..10FFFF
";

const UNIVERSAL: &str = "
    linker      = H | AL | ST | TT
    marks       = CMAbv* CMBlw*
    subjoined   = ((linker B | SUB) marks)*
    medials     = MPre? MAbv? MBlw? MPst?
    vowels      = VPre* VAbv* VBlw* VPst* | H
    modifiers   = VMPre* VMAbv* VMBlw* VMPst*
    finals      = FAbv* FBlw* FPst* (FXAbv* FXBlw* | FXPst)
    slots       = marks subjoined (ST | RK | medials vowels AL? modifiers (TT B)* (TT | finals))
    symbols     = SYAbv SYAbv* SYBlw* | SYBlw SYBlw*
    digits      = (HN N)* HN?
    quadrat     = G HR? HM? SE*
    letter      : CGJ
    letter      : (R | CS)? B slots ZWNJ?
    number      : N digits ZWNJ?
    symbol      : (R | CS)? GB slots ZWNJ?
    symbol      : (O | GB | SB) (slots | symbols) ZWNJ?
    foreign     : SB* quadrat (J SB* quadrat?)* ZWNJ?
    foreign     : FXPst
    broken      : R? (slots | symbols | digits) ZWNJ?
    foreign     : Any
";

/// The properties that the tables of kinds read, at each code point.
struct Properties<'a> {
    ucd: &'a Ucd,
    columns: &'a Columns,
    /// The sets of Script_Extensions.
    extensions: &'a [Vec<u16>],
    /// The names of Indic_Syllabic_Category and Indic_Positional_Category.
    category: Vec<&'a str>,
    position: Vec<&'a str>,
}

impl<'a> Properties<'a> {
    /// O(code points).
    fn new(
        ucd: &'a Ucd,
        columns: &'a Columns,
        extensions: &'a [Vec<u16>],
    ) -> Result<Properties<'a>, String> {
        let named = |property| -> Result<Vec<&str>, String> {
            let names = &ucd.values(property)?.names;
            let name = |&value: &i64| names[value as usize][0].as_str();
            Ok(column(columns, property)?.iter().map(name).collect())
        };
        Ok(Properties {
            ucd,
            columns,
            extensions,
            category: named("InSC")?,
            position: named("InPC")?,
        })
    }

    /// Whether a code point passes `test`, a part of a word between `&`.
    /// O(code points), and O(1) for each question.
    fn test<'t>(&'t self, test: &'t str) -> Result<Box<dyn Fn(usize) -> bool + 't>, String> {
        if let Some(contrary) = test.strip_prefix('!') {
            let test = self.test(contrary)?;
            return Ok(Box::new(move |point| !test(point)));
        }
        if let Ok((first, last)) = range(test) {
            return Ok(Box::new(move |point| {
                (first as usize..=last as usize).contains(&point)
            }));
        }
        let (property, name) = test.split_once('=').unwrap_or(("InSC", test));
        let names = match property {
            "InSC" => &self.category,
            "InPC" => &self.position,
            "scx" => {
                let script = self.ucd.values("sc")?.find(name);
                let script = script.ok_or(format!("no value {test}"))? as u16;
                let column = column(self.columns, property)?;
                return Ok(Box::new(move |point| {
                    self.extensions[column[point] as usize].contains(&script)
                }));
            }
            _ => {
                let value = self.ucd.values(property)?.find(name);
                let value = value.ok_or(format!("no value {test}"))? as i64;
                let column = column(self.columns, property)?;
                return Ok(Box::new(move |point| column[point] == value));
            }
        };
        if !names.contains(&name) {
            return Err(format!("no character is {test}"));
        }
        Ok(Box::new(move |point| names[point] == name))
    }

    /// The kind of each code point by the lines of `tables`, as its number in
    /// `kinds` from 1, or 0. O(code points × words).
    fn kinds(&self, tables: &[&str], kinds: &[&str]) -> Result<Vec<u8>, String> {
        let number = |kind: &str| {
            let place = kinds.iter().position(|&of| of == kind);
            place.map_or(0, |place| place as u8 + 1)
        };
        let mut found = vec![0; CODE_POINTS];
        let mut open: Vec<usize> = (0..CODE_POINTS).collect();
        for line in tables.iter().flat_map(|table| table.lines()) {
            let mut words = line.split_whitespace();
            let kind = words.next().unwrap_or("");
            for word in words {
                let tests = word.split('&').map(|test| self.test(test));
                let tests = tests.collect::<Result<Vec<_>, String>>()?;
                open.retain(|&point| {
                    let fits = tests.iter().all(|test| test(point));
                    if fits {
                        found[point] = match kind.strip_suffix('…') {
                            Some(class) => number(&with_ending(class, self.position[point])),
                            None => number(kind),
                        };
                    }
                    !fits
                });
            }
        }
        Ok(found)
    }
}

/// What a class that has a position ends in.
const ENDINGS: [&str; 4] = ["Pre", "Abv", "Blw", "Pst"];

/// The class of the Universal Shaping Engine that the characters of `class`
/// have at `position`. Without an ending it is in no syllable.
fn with_ending(class: &str, position: &str) -> String {
    let vowel = class == "V";
    let ending = match position {
        "Left" | "Top_And_Bottom_And_Left" => "Pre",
        _ if vowel && position.contains("Left") => "Pre",
        "Top" => "Abv",
        _ if vowel && position.contains("Top") => "Abv",
        "Bottom" | "Overstruck" | "Bottom_And_Left" | "Bottom_And_Right" => "Blw",
        "Right" => "Pst",
        _ => "",
    };
    format!("{class}{ending}")
}

/// The least automaton of a table of syllables.
struct Automaton<'a> {
    /// The names of the types of syllable, numbered from 1.
    types: Vec<&'a str>,
    /// The state behind each state and kind, or 0 if no syllable goes on so.
    next: Vec<u8>,
    /// The type of a syllable that ends in each state, or 0.
    ends: Vec<u8>,
}

/// Compiles `syllables`, whose `kinds` are numbered from 1. What has the kind
/// CGJ shows only at a syllable's start. O(length) beside [`least`].
fn compile<'a>(syllables: &'a str, kinds: &[&'a str]) -> Result<Automaton<'a>, String> {
    let symbols = kinds.len() + 1;
    let set = |set| vec![Item::One(set)];
    let mut names = Names::from([("Any", set((1 << symbols) - 1))]);
    names.extend(
        (1..)
            .zip(kinds)
            .map(|(number, &kind)| (kind, set(1 << number))),
    );
    let (mut start, mut types, mut type_of) = (Open::new(), Vec::new(), Vec::new());
    for (name, tokens) in lines(syllables) {
        let written = sequence(tokens[1..].to_vec(), &names);
        let written = written.map_err(|error| format!("{name}: {error}"))?;
        if tokens[0] == "=" {
            names.insert(name, written);
            continue;
        }
        let known = types.iter().position(|&of| of == name);
        type_of.push(known.unwrap_or(types.len()) as u16 + 1);
        if known.is_none() {
            types.push(name);
        }
        start.insert((type_of.len() - 1, written));
    }
    let unseen = kinds.iter().position(|&kind| kind == "CGJ");
    let rows = least(start.clone(), symbols, |state, symbol| {
        if symbol == symbols {
            let ended = state.iter().find(|(_, rest)| done(rest));
            let ended = ended.filter(|_| *state != start);
            return Ok((Open::new(), ended.map_or(0, |&(line, _)| type_of[line])));
        }
        if unseen.is_some_and(|place| symbol == place + 1) && *state != start {
            return Ok((state.clone(), 0));
        }
        let mut next = Open::new();
        for (line, rest) in state {
            let mut ways = BTreeSet::new();
            follow(rest, 1 << symbol, &mut ways);
            next.extend(ways.into_iter().map(|way| (*line, way)));
        }
        Ok((next, 0))
    })?;
    // From one state on, no syllable goes on. It is left out, and 0 stands
    // for it.
    let state = |cell: u16| usize::from(cell >> ANSWERS);
    let stays = |at: usize| rows[at][..symbols].iter().all(|&cell| state(cell) == at);
    let over = (0..rows.len()).find(|&at| rows[at][symbols] == 0 && stays(at));
    let over = over.ok_or("every syllable goes on")?;
    let (mut next, mut ends) = (Vec::new(), Vec::new());
    for (_, row) in rows.iter().enumerate().filter(|&(at, _)| at != over) {
        for state in row[..symbols].iter().map(|&cell| state(cell)) {
            let number = match state.cmp(&over) {
                Ordering::Less => state,
                Ordering::Equal => 0,
                Ordering::Greater => state - 1,
            };
            if state == 0 {
                return Err("a syllable leads back to its start".into());
            }
            next.push(u8::try_from(number).map_err(|_| "more than 256 states")?);
        }
        ends.push(row[symbols] as u8);
    }
    Ok(Automaton { types, next, ends })
}

/// Whether a line of `tables` gives `kind`. O(lines).
fn is_given(kind: &str, tables: &[&str]) -> bool {
    let lines = tables.iter().flat_map(|table| table.lines());
    let mut given = lines.filter_map(|line| line.split_whitespace().next());
    given.any(|name| match name.strip_suffix('…') {
        Some(class) => ENDINGS
            .iter()
            .any(|ending| [class, ending].concat() == kind),
        None => name == kind,
    })
}

/// Writes a module of constants, the `names` numbered from 1, of which the
/// shaper's code names some. O(names).
fn numbered(out: &mut String, module: &str, names: &[&str]) {
    writeln!(out, "#[allow(dead_code)]\npub mod {module} {{").unwrap();
    for (number, name) in (1..).zip(names) {
        writeln!(out, "pub const {}: u8 = {number};", name.to_uppercase()).unwrap();
    }
    out.push_str("}\n");
}

/// Generates `tables/syllables.rs`, and adds the class that each character
/// has in its table `KINDS` to `columns`. `additional` holds Microsoft's
/// files. O(code points × words) beside [`compile`].
pub fn generate(
    ucd: &Ucd,
    header: &str,
    columns: &mut Columns,
    extensions: &[Vec<u16>],
    additional: &Path,
) -> Result<String, String> {
    let read = |name: &str| {
        let path = additional.join(name);
        fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    };
    // It has one value by another name than Microsoft's page and Unicode.
    let categories = read("IndicSyllabicCategory-Additional.txt")?
        .replace("Consonant_Final_Modifier", "Syllable_Modifier");
    let positions = read("IndicPositionalCategory-Additional.txt")?;
    let unicode = Properties::new(ucd, columns, extensions)?;
    let mut microsoft = Properties::new(ucd, columns, extensions)?;
    for (names, texts) in [
        (&mut microsoft.category, [&categories, CATEGORIES]),
        (&mut microsoft.position, [&positions, POSITIONS]),
    ] {
        for text in texts {
            for line in ucd::lines(text)? {
                names[line.first as usize..=line.last as usize].fill(line.fields[0]);
            }
        }
    }
    let shapers = [
        ("indic", &unicode, &[INDIC_KINDS][..], INDIC),
        ("khmer", &unicode, &[KHMER_KINDS, INDIC_KINDS], KHMER),
        ("myanmar", &unicode, &[MYANMAR_KINDS, INDIC_KINDS], MYANMAR),
        ("universal", &microsoft, &[UNIVERSAL_KINDS], UNIVERSAL),
    ];
    let mut out = format!(
        "{header}// The Universal shaper's kinds are from Microsoft's font-tools too, under the\n\
         // MIT License (THIRD-PARTY.txt).\n\n\
         use crate::shape::Automaton;\n\n"
    );
    let mut kinds_of = vec![[0; 4]; CODE_POINTS];
    for (at, (shaper, properties, tables, syllables)) in shapers.into_iter().enumerate() {
        let kinds = names(syllables)?;
        if let Some(kind) = kinds.iter().find(|kind| !is_given(kind, tables)) {
            return Err(format!("{shaper}: no character is {kind}"));
        }
        let found = properties.kinds(tables, &kinds)?;
        kinds_of
            .iter_mut()
            .zip(found)
            .for_each(|(of, kind)| of[at] = kind);

        let automaton = compile(syllables, &kinds)?;
        writeln!(out, "pub mod {shaper} {{").unwrap();
        numbered(&mut out, "kind", &kinds);
        numbered(&mut out, "syllable", &automaton.types);
        let unseen = if kinds.contains(&"CGJ") {
            "Some([kind::ZWNJ, kind::CGJ])"
        } else {
            "None"
        };
        writeln!(
            out,
            "pub static AUTOMATON: super::Automaton = super::Automaton {{\n\
             kinds: {},\nunseen: {unseen},\nnext: &[",
            kinds.len() + 1,
        )
        .unwrap();
        trie::list(&mut out, automaton.next.iter());
        out.push_str("],\nends: &[\n");
        trie::list(&mut out, automaton.ends.iter());
        out.push_str("],\n};\n}\n\n");
    }
    let (class_of, classes) = number(kinds_of);
    out.push_str(
        "/// The kinds of each class of character: in `indic`, `khmer`, `myanmar` and\n\
         /// `universal`, or 0 for one that is in no syllable but a *foreign* one.\n",
    );
    let classes: Vec<String> = classes.iter().map(|kinds| format!("{kinds:?}")).collect();
    trie::array(&mut out, "KINDS", "[u8; 4]", &classes);
    let class_of = class_of.into_iter().map(|class| class as i64);
    columns.insert("syllable_class", class_of.collect());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ends of the syllables that begin `text`, whose characters are of
    /// the kinds A, B, and CGJ (`+`), and their types.
    fn ends<'a>(syllables: &'a str, text: &str) -> Vec<(usize, &'a str)> {
        let automaton = compile(syllables, &["A", "B", "CGJ"]).unwrap();
        let (mut state, mut found) = (0, Vec::new());
        for (end, c) in (1..).zip(text.chars()) {
            state = usize::from(automaton.next[state * 4 + ".AB+".find(c).unwrap()]);
            if state == 0 {
                break;
            }
            if let Some(syllable_type) = usize::from(automaton.ends[state]).checked_sub(1) {
                found.push((end, automaton.types[syllable_type]));
            }
        }
        found
    }

    #[test]
    fn the_first_of_equally_long_syllables_wins() {
        let syllables = "TWO = B B\none : A TWO?\nother : A B*\none : Any";
        let found = vec![(1, "one"), (2, "other"), (3, "one"), (4, "other")];
        assert_eq!(ends(syllables, "ABBB"), found);
        assert_eq!(ends(syllables, "BB"), [(1, "one")]);
        assert_eq!(ends(syllables, "."), [(1, "one")]);
    }

    #[test]
    fn a_cgj_shows_only_at_the_start() {
        let syllables = "one : CGJ\nother : A B";
        assert_eq!(ends(syllables, "A++B+A"), [(4, "other"), (5, "other")]);
        assert_eq!(ends(syllables, "++A"), [(1, "one"), (2, "one")]);
    }

    #[test]
    fn a_class_with_a_position_gives_its_kinds() {
        assert_eq!(with_ending("V", "Top_And_Left"), "VPre");
        assert_eq!(with_ending("M", "Top"), "MAbv");
        assert!(is_given("MAbv", &["\n M… Consonant_Medial"]));
        assert!(!is_given("M", &["\n M… Consonant_Medial"]));
    }
}
