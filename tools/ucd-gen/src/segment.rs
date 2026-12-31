//! `src/unicode/tables/segment.rs`: the automata of UAX #14's and UAX #29's
//! rules, over the classes of characters that no rule tells apart.

use crate::automaton::{ANSWERS, BREAK, HELD, HOLD, MANDATORY, MARK, Set, compile, names, number};
use crate::props::Columns;
use crate::trie;
use crate::ucd::{CODE_POINTS, Ucd, Values};

/// UAX #29, section 3.1.1. A name is a Grapheme_Cluster_Break value.
const GRAPHEME: &str = "
    GB1    sot ÷ Any
    GB2    Any ÷ eot
    GB3    CR × LF
    GB4    (Control | CR | LF) ÷
    GB5    ÷ (Control | CR | LF)
    GB6    L × (L | V | LV | LVT)
    GB7    (LV | V) × (V | T)
    GB8    (LVT | T) × T
    GB9    × (Extend | ZWJ)
    GB9a   × SpacingMark
    GB9b   Prepend ×
    GB9c   InCB=Linker InCB=Extend* × InCB=Consonant
    GB11   ExtPict Extend* ZWJ × ExtPict
    GB12   sot (RI RI)* RI × RI
    GB13   [^RI] (RI RI)* RI × RI
    GB999  Any ÷ Any
";

/// UAX #29, section 4.1.1. A name is a Word_Break value.
const WORD: &str = "
    AHLetter     = (ALetter | Hebrew_Letter)
    MidNumLetQ   = (MidNumLet | Single_Quote)
    WB1    sot ÷ Any
    WB2    Any ÷ eot
    WB3    CR × LF
    WB3a   (Newline | CR | LF) ÷
    WB3b   ÷ (Newline | CR | LF)
    WB3c   ZWJ × ExtPict
    WB3d   WSegSpace × WSegSpace
    WB4    [^Newline CR LF] (Extend | Format | ZWJ)* →
    WB5    AHLetter × AHLetter
    WB6    AHLetter × (MidLetter | MidNumLetQ) AHLetter
    WB7    AHLetter (MidLetter | MidNumLetQ) × AHLetter
    WB7a   Hebrew_Letter × Single_Quote
    WB7b   Hebrew_Letter × Double_Quote Hebrew_Letter
    WB7c   Hebrew_Letter Double_Quote × Hebrew_Letter
    WB8    Numeric × Numeric
    WB9    AHLetter × Numeric
    WB10   Numeric × AHLetter
    WB11   Numeric (MidNum | MidNumLetQ) × Numeric
    WB12   Numeric × (MidNum | MidNumLetQ) Numeric
    WB13   Katakana × Katakana
    WB13a  (AHLetter | Numeric | Katakana | ExtendNumLet) × ExtendNumLet
    WB13b  ExtendNumLet × (AHLetter | Numeric | Katakana)
    WB15   sot (RI RI)* RI × RI
    WB16   [^RI] (RI RI)* RI × RI
    WB999  Any ÷ Any
";

/// UAX #29, section 5.1.1. A name is a Sentence_Break value.
const SENTENCE: &str = "
    ParaSep  = (Sep | CR | LF)
    SATerm   = (STerm | ATerm)
    SB1    sot ÷ Any
    SB2    Any ÷ eot
    SB3    CR × LF
    SB4    ParaSep ÷
    SB5    [^ParaSep] (Extend | Format)* →
    SB6    ATerm × Numeric
    SB7    (Upper | Lower) ATerm × Upper
    SB8    ATerm Close* Sp* × [^OLetter Upper Lower ParaSep SATerm]* Lower
    SB8a   SATerm Close* Sp* × (SContinue | SATerm)
    SB9    SATerm Close* × (Close | Sp | ParaSep)
    SB10   SATerm Close* Sp* × (Sp | ParaSep)
    SB11   SATerm Close* Sp* ÷
    SB998  Any × Any
";

/// UAX #14, section 6, with LB1 as the names AL, CM, and NS, LB10 as AL and
/// EastAsian, the rules of CSS Text 3's `line-break: normal`, and no break
/// between a Thai or Lao letter and its repetition sign across spaces. A name
/// is a Line_Break value.
const LINE: &str = "
    CM     = (lb=CM | [lb=SA & gc=Mn] | [lb=SA & gc=Mc])
    AL     = (lb=AL | lb=AI | lb=SG | lb=XX | lb=SA | CM | ZWJ)
    NS     = (lb=NS | lb=CJ)
    Wide   = (ea=F | ea=W)
    WideOrH   = (Wide | ea=H)
    EastAsian = [WideOrH - CM - ZWJ]
    WideOrA = (Wide | ea=A)
    LB2    sot ×
    LB3    ! eot
    LB4    BK !
    LB5    CR × LF
    LB5    (CR | LF | NL) !
    LB6    × (BK | CR | LF | NL)
    LB7    × (SP | ZW)
    LB8    ZW SP* ÷
    LB8a   ZWJ ×
    LB9    [^BK CR LF NL SP ZW] (CM | ZWJ)* →
    LB11   × WJ
    LB11   WJ ×
    LB12   GL ×
    LB12a  [^SP HY HH] × GL
    LB13   × (CL | CP | EX | SY)
    LB14   OP SP* ×
    LB15a  (sot | BK | CR | LF | NL | OP | QU | GL | SP | ZW) [gc=Pi & QU] SP* ×
    LB15b  × [gc=Pf & QU] (SP | GL | WJ | CL | QU | CP | EX | IS | SY | BK | CR | LF | NL | ZW | eot)
    LB15c  SP ÷ IS NU
    LB15d  × IS
    LB16   (CL | CP) SP* × NS
    LB17   B2 SP* × B2
    REPEAT ([sc=Thai & lb=SA - CM] | [sc=Lao & lb=SA - CM]) SP* × ('ๆ' | 'ໆ')
    LB18   SP ÷
    LB19   × [QU - gc=Pi]
    LB19   [QU - gc=Pf] ×
    LB19a  [^EastAsian] × QU
    LB19a  × QU ([^EastAsian] | eot)
    LB19a  QU × [^EastAsian]
    LB19a  (sot | [^EastAsian]) QU ×
    LB20   ÷ CB
    LB20   CB ÷
    LB20a  (sot | BK | CR | LF | NL | SP | ZW | CB | GL) (HY | HH) × (AL | HL)
    CSS    × [PO & WideOrA]
    CSS    [PR & WideOrA] ×
    LB21   × (BA | HH | HY | NS)
    LB21   BB ×
    LB21a  HL (HY | HH) × [^HL]
    LB21b  SY × HL
    LB22   × IN
    LB23   (AL | HL) × NU
    LB23   NU × (AL | HL)
    LB23a  PR × (ID | EB | EM)
    LB23a  (ID | EB | EM) × PO
    LB24   (PR | PO) × (AL | HL)
    LB24   (AL | HL) × (PR | PO)
    LB25   NU (SY | IS)* (CL | CP) × (PO | PR)
    LB25   NU (SY | IS)* × (PO | PR | NU)
    LB25   (PO | PR) × OP NU
    LB25   (PO | PR) × OP IS NU
    LB25   (PO | PR | HY | IS) × NU
    LB26   JL × (JL | JV | H2 | H3)
    LB26   (JV | H2) × (JV | JT)
    LB26   (JT | H3) × JT
    LB27   (JL | JV | JT | H2 | H3) × PO
    LB27   PR × (JL | JV | JT | H2 | H3)
    LB28   (AL | HL) × (AL | HL)
    LB28a  AP × (AK | '◌' | AS)
    LB28a  (AK | '◌' | AS) × (VF | VI)
    LB28a  (AK | '◌' | AS) VI × (AK | '◌')
    LB28a  (AK | '◌' | AS) × (AK | '◌' | AS) VF
    LB29   IS × (AL | HL)
    LB30   (AL | HL | NU) × [OP - EastAsian]
    LB30   [CP - EastAsian] × (AL | HL | NU)
    LB30a  sot (RI RI)* RI × RI
    LB30a  [^RI] (RI RI)* RI × RI
    LB30b  EB × EM
    LB30b  [ExtPict & gc=Cn] × EM
    LB31   ÷
";

/// The cells of a row, as many as the answers have values: a cell without them is the
/// place of the next state's row, of 256 at most.
const WIDTH: usize = 1 << ANSWERS;
const STATE: usize = 255 * WIDTH;
const END: usize = WIDTH - 1;

/// Each table's name, the field of a character's class in it, the property
/// that a plain name in its rules is a value of, and the rules.
const AUTOMATA: [(&str, &str, &str, &str); 4] = [
    ("GRAPHEME", "grapheme_class", "GCB", GRAPHEME),
    ("WORD", "word_class", "WB", WORD),
    ("SENTENCE", "sentence_class", "SB", SENTENCE),
    ("LINE", "line_class", "lb", LINE),
];

/// The value of `property` at each code point. O(1).
pub fn column<'a>(columns: &'a Columns, property: &str) -> Result<&'a [i64], String> {
    let column = match property {
        "GCB" => "grapheme_break",
        "WB" => "word_break",
        "SB" => "sentence_break",
        "InCB" => "indic_conjunct_break",
        "lb" => "line_break",
        "gc" => "general_category",
        "ea" => "east_asian_width",
        "sc" => "script",
        "scx" => "script_extensions",
        "jt" => "joining_type",
        "DI" => "default_ignorable",
        "InSC" => "indic_syllabic_category",
        "InPC" => "indic_positional_category",
        _ => return Err(format!("no column of {property}")),
    };
    Ok(&columns[column])
}

/// Whether each code point is in the set `name`: `property=value`, a value of
/// `property`, `ExtPict`, or one character in quotes. O(code points).
fn members(ucd: &Ucd, columns: &Columns, property: &str, name: &str) -> Result<Vec<bool>, String> {
    if let Some(quoted) = name.strip_prefix('\'') {
        let point = quoted.chars().next().map(|c| c as usize);
        return Ok((0..CODE_POINTS).map(|at| Some(at) == point).collect());
    }
    if name == "ExtPict" {
        let column = &columns["extended_pictographic"];
        return Ok(column.iter().map(|&yes| yes != 0).collect());
    }
    let (property, value) = name.split_once('=').unwrap_or((property, name));
    let value = ucd.values(property)?.find(value);
    let value = value.ok_or_else(|| format!("no value {name}"))? as i64;
    let column = column(columns, property)?;
    Ok(column.iter().map(|&of| of == value).collect())
}

/// Refuses a value of `property` in `column`, other than Other, that is not in
/// `names`: the rules would treat its characters as those of no value.
/// O(code points × names).
fn check_named(
    property: &str,
    values: &Values,
    column: &[i64],
    names: &[&str],
) -> Result<(), String> {
    let prefix = format!("{property}=");
    let own = names
        .iter()
        .map(|name| name.strip_prefix(&prefix).unwrap_or(name));
    let named = own.chain(["Other"]).filter_map(|name| values.find(name));
    let named: Vec<i64> = named.map(|value| value as i64).collect();
    match column.iter().find(|value| !named.contains(value)) {
        Some(&value) => Err(format!(
            "no rule names {prefix}{}",
            values.names[value as usize][0]
        )),
        None => Ok(()),
    }
}

/// Generates `tables/segment.rs`, and adds each automaton's column of classes
/// to `columns`. O(code points × names) plus [`compile`].
pub fn generate(ucd: &Ucd, header: &str, columns: &mut Columns) -> Result<String, String> {
    let mut out = format!(
        "{header}/// There is a boundary before the character.
pub const BREAK: u8 = {BREAK};
/// It is a mandatory line break.
pub const MANDATORY: u8 = {MANDATORY};
/// What follows decides whether there is a boundary before the character.
pub const HOLD: u8 = {HOLD};
/// There is one where [`HOLD`] was answered last before this place, which may answer
/// it again, since what follows allows one there.
pub const HELD: u8 = {HELD};
/// The character is a mark on the one before it, and no boundary parts them (LB9, WB4,
/// SB5).
pub const MARK: u8 = {MARK};
/// The bits of a cell that say where the row of its state starts.
pub(super) const STATE: u32 = {STATE};
/// The column of the text's end.
pub(super) const END: u8 = {END};
/// The character can begin a run whose words `complex` finds (`WORD_FUSED`,
/// `LINE_FUSED`, `LINE_CJ_FUSED`). Bit 2 is unused inside `CELLS`;
/// `segment::GRAPHEME` uses it only in `flags()`.
pub(super) const COMPLEX: u8 = 4;

"
    );
    const COMPLEX: u16 = 4;
    let mut table_cells = Vec::new();
    for (table, field, property, rules) in AUTOMATA {
        // The kinds of code point the names tell apart.
        let names = names(rules)?;
        check_named(
            property,
            ucd.values(property)?,
            column(columns, property)?,
            &names,
        )?;
        let mut keys = vec![Set::default(); CODE_POINTS];
        for (bit, name) in names.iter().enumerate() {
            let members = members(ucd, columns, property, name)?;
            let flag = Set::bit(bit);
            for (key, member) in keys.iter_mut().zip(members) {
                if member {
                    key.insert(flag);
                }
            }
        }
        let (kind_of, kinds) = number(keys);
        let rows = compile(rules, &kinds)?;
        // The classes are the kinds the automaton tells apart.
        let cells = |kind| rows.iter().map(|row| row[kind]).collect::<Vec<u16>>();
        let (class_of, mut classes) = number((0..kinds.len()).map(cells).collect());
        let class = |&kind: &usize| class_of[kind] as i64;
        let table_classes: Vec<i64> = kind_of.iter().map(class).collect();
        classes.push(cells(kinds.len()));

        // The end's column is the last of a row.
        let end = classes.len() - 1;
        if end >= WIDTH {
            return Err(format!("{table} has {end} columns"));
        }
        classes.resize(WIDTH, vec![0; rows.len()]);
        classes.swap(end, WIDTH - 1);

        // Fuse the `COMPLEX` bit into unused duplicate columns (and, for
        // `LINE`, the columns used solely by Thai and Lao `SA` characters) so
        // `WithWords` detects complex-script runs in a single automaton pass
        // without changing the class columns in `tables/props.rs`.
        if table == "WORD" {
            let mut next_free = end;
            let mut emit = |name: &str, sample: usize| -> Result<(), String> {
                let src = table_classes[sample] as usize;
                let dst = next_free;
                if dst >= END as usize {
                    return Err(format!("WORD has no free column for {name}"));
                }
                next_free += 1;
                classes[dst] = classes[src].iter().map(|&c| c | COMPLEX).collect();
                trie::item(
                    &mut out,
                    &format!("The fused `COMPLEX` copy of column {src} for `{name}`."),
                    &format!("pub(super) const {name}: u8 = {dst};"),
                );
                Ok(())
            };
            emit("WORD_COMPLEX_OTHER", 0x4E00)?;
            emit("WORD_COMPLEX_ALETTER", 0x3005)?;
            emit("WORD_COMPLEX_KATA", 0x30A2)?;
        } else if table == "LINE" {
            let thai_col = table_classes[0x0E01] as usize;
            let repeat_col = table_classes[0x0E46] as usize;
            for col in [thai_col, repeat_col] {
                for cell in &mut classes[col] {
                    *cell |= COMPLEX;
                }
            }
            let src = table_classes[0x1000] as usize;
            let dst = end;
            if dst >= END as usize {
                return Err("LINE has no free column for LINE_COMPLEX_AL".into());
            }
            classes[dst] = classes[src].iter().map(|&c| c | COMPLEX).collect();
            trie::item(
                &mut out,
                &format!("The fused `COMPLEX` copy of column {src} for Myanmar/Khmer letters."),
                &format!("pub(super) const LINE_COMPLEX_AL: u8 = {dst};"),
            );
        }

        columns.insert(field, table_classes);
        let doc = format!("The cell at the text's start for the rules `{table}`.");
        let start = table_cells.len();
        trie::item(
            &mut out,
            &doc,
            &format!("pub(super) const {table}: u32 = {start};"),
        );
        for state in 0..rows.len() {
            table_cells.extend(classes.iter().map(|class| start as u16 + class[state]));
        }
    }
    if table_cells.len() > STATE + WIDTH {
        return Err(format!("{} states", table_cells.len() / WIDTH));
    }
    table_cells.resize(STATE + WIDTH, 0);
    let doc = "A row for each state of each set of rules, with a cell for each column of the set\n\
        in `props`, and the last for the text's end.";
    trie::array(&mut out, doc, "CELLS", "u16", &table_cells);
    // In Chinese and Japanese text a line may break before U+301C WAVE DASH and
    // U+30A0 KATAKANA-HIRAGANA DOUBLE HYPHEN, as before an ideograph.
    let mut line = columns["line_class"].clone();
    (line[0x301C], line[0x30A0]) = (line[0x4E00], line[0x4E00]);
    columns.insert("line_class_cj", line);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ucd::value_aliases;

    #[test]
    fn a_value_that_no_rule_names_is_refused() {
        let aliases = value_aliases("WB; XX; Other\nWB; LE; ALetter\nWB; NU; Numeric");
        let check = |names: &[&str]| check_named("WB", &aliases["WB"], &[0, 1, 2], names);
        assert_eq!(check(&["ALetter", "WB=Numeric"]), Ok(()));
        assert!(check(&["ALetter", "InCB=Numeric"]).is_err());
    }
}
