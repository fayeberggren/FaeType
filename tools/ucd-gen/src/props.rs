//! `src/unicode/tables/props.rs`: every character property `src/unicode/props`
//! serves, as one record per distinct combination of values; a class, one byte,
//! for each kind of character that the passes over a text tell apart; and a trie
//! of three stages from code points to both.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;
use std::iter::repeat;

use crate::automaton::number;
use crate::trie;
use crate::ucd::{self, CODE_POINTS, Ucd};

/// The enumerated properties: the short name in `PropertyValueAliases.txt`, the Rust enum
/// it becomes, and what that one says of itself. The variants of the first have the short
/// alias, as UAX #14 and UAX #9 write their rules (`AL`, `NSM`), the others the long one
/// without underscores (`Regional_Indicator` → `RegionalIndicator`).
const ENUMS: [(&str, &str, &str); 11] = [
    ("gc", "GeneralCategory", "General_Category."),
    ("bc", "BidiClass", "Bidi_Class (UAX #9)."),
    ("jt", "JoiningType", "Joining_Type."),
    ("lb", "LineBreak", "Line_Break (UAX #14)."),
    ("ea", "EastAsianWidth", "East_Asian_Width (UAX #11)."),
    (
        "vo",
        "VerticalOrientation",
        "Vertical_Orientation (UAX #50).",
    ),
    ("sc", "Script", "Script, and Script_Extensions' members."),
    ("bpt", "BracketType", "Bidi_Paired_Bracket_Type (UAX #9)."),
    ("jg", "JoiningGroup", "Joining_Group."),
    ("GCB", "GraphemeBreak", "Grapheme_Cluster_Break (UAX #29)."),
    (
        "InPC",
        "IndicPositionalCategory",
        "Indic_Positional_Category.",
    ),
];
const SHORT: usize = 6;

/// The fields of a record: the column of [`Columns`] that each has, its Rust type, and
/// what it says of itself, or nothing where only `src/unicode` reads it.
const FIELDS: [(&str, &str, &str); 22] = [
    ("general_category", "GeneralCategory", "General_Category."),
    ("script", "Script", "Script."),
    ("joining_type", "JoiningType", "Joining_Type."),
    ("joining_group", "JoiningGroup", "Joining_Group."),
    ("line_break", "LineBreak", "Line_Break."),
    ("grapheme_break", "GraphemeBreak", "Grapheme_Cluster_Break."),
    ("east_asian_width", "EastAsianWidth", "East_Asian_Width."),
    (
        "indic_positional_category",
        "IndicPositionalCategory",
        "Indic_Positional_Category.",
    ),
    (
        "vertical_orientation",
        "VerticalOrientation",
        "Vertical_Orientation.",
    ),
    (
        "canonical_combining_class",
        "u8",
        "Canonical_Combining_Class.",
    ),
    ("default_ignorable", "bool", "Default_Ignorable_Code_Point."),
    ("emoji", "bool", "Emoji (UTS #51)."),
    ("emoji_presentation", "bool", "Emoji_Presentation."),
    ("emoji_modifier", "bool", "Emoji_Modifier."),
    ("emoji_modifier_base", "bool", "Emoji_Modifier_Base."),
    ("extended_pictographic", "bool", "Extended_Pictographic."),
    ("cased", "bool", "Cased."),
    ("case_ignorable", "bool", "Case_Ignorable."),
    ("soft_dotted", "bool", "Soft_Dotted."),
    // The class in the shaper's table `KINDS`.
    ("syllable_class", "u8", ""),
    // Bidi_Mirroring_Glyph less the code point, 0 for none; for a bracket also
    // Bidi_Paired_Bracket.
    ("mirror", "i32", ""),
    // The index of Script_Extensions in `SCRIPT_EXTENSIONS`.
    ("script_extensions", "u16", ""),
];

/// What the passes over a text take each class for: a table's name, the column of
/// [`Columns`] that it has, and its Rust type; `u8` for a column of `segment`'s rules.
const PASSES: [(&str, &str, &str); 7] = [
    ("GRAPHEME", "grapheme_class", "u8"),
    ("WORD", "word_class", "u8"),
    ("SENTENCE", "sentence_class", "u8"),
    ("LINE", "line_class", "u8"),
    // In Chinese and Japanese text.
    ("LINE_CJ", "line_class_cj", "u8"),
    ("BIDI", "bidi_class", "BidiClass"),
    ("BRACKET", "bracket_type", "BracketType"),
];

/// The Bidi_Class values that can put a character of a paragraph at level 0 on a
/// higher level: what is written right to left, Arabic numbers (I1), and what opens
/// an embedding, override, or isolate (X2–X5c). Without them W7 makes every
/// European number L, and all characters stay at level 0.
const RAISING: [&str; 10] = [
    "R", "AL", "AN", "LRE", "RLE", "LRO", "RLO", "LRI", "RLI", "FSI",
];

/// One column of values per field, keyed by field name.
pub type Columns = HashMap<&'static str, Vec<i64>>;

/// Reads one column per field, keyed by field name, enum fields as indices
/// into `PropertyValueAliases.txt`'s values, and the Script_Extensions sets.
/// O(code points × fields + UCD files).
pub fn read_columns(ucd: &Ucd) -> Result<(Columns, Vec<Vec<u16>>), String> {
    let n = CODE_POINTS;
    let mut columns: Columns = HashMap::new();
    let widen = |column: Vec<u16>| -> Vec<i64> { column.into_iter().map(i64::from).collect() };

    let data = ucd.read("UnicodeData.txt")?;
    let data = ucd::unicode_data(&data)?;
    let gc_values = ucd.values("gc")?;
    let unassigned = gc_values.find("Cn").ok_or("gc has no Cn")? as i64;
    let mut gc = vec![unassigned; n];
    let mut ccc = vec![0i64; n];
    for datum in &data {
        let value = gc_values
            .find(datum.general_category)
            .ok_or_else(|| format!("unknown gc {}", datum.general_category))?;
        gc[datum.first as usize..=datum.last as usize].fill(value as i64);
        ccc[datum.first as usize..=datum.last as usize].fill(datum.combining_class as i64);
    }
    columns.insert("general_category", gc);
    columns.insert("canonical_combining_class", ccc);

    let script = ucd.enumerated("Scripts.txt", "sc", None, 0)?;
    let sc_values = ucd.values("sc")?;
    let mut explicit: Vec<Option<Vec<u16>>> = vec![None; n];
    for line in ucd::lines(&ucd.read("ScriptExtensions.txt")?)? {
        let mut set = Vec::new();
        for code in line.fields[0].split_whitespace() {
            set.push(
                sc_values
                    .find(code)
                    .ok_or_else(|| format!("unknown script {code}"))? as u16,
            );
        }
        for point in line.first..=line.last {
            explicit[point as usize] = Some(set.clone());
        }
    }
    let mut sets: Vec<Vec<u16>> = Vec::new();
    let mut set_index: HashMap<Vec<u16>, i64> = HashMap::new();
    let mut extensions = Vec::with_capacity(n);
    for (point, set) in explicit.into_iter().enumerate() {
        let set = set.unwrap_or_else(|| vec![script[point]]);
        let next = sets.len() as i64;
        let index = *set_index.entry(set.clone()).or_insert_with(|| {
            sets.push(set);
            next
        });
        extensions.push(index);
    }
    columns.insert("script", widen(script));
    columns.insert("script_extensions", extensions);

    let mut mirror = vec![0i64; n];
    for line in ucd::lines(&ucd.read("BidiMirroring.txt")?)? {
        let target = ucd::code_point(line.fields[0])?;
        mirror[line.first as usize] = target as i64 - line.first as i64;
    }
    let bpt_values = ucd.values("bpt")?;
    let none = bpt_values.find("n").ok_or("bpt has no None")? as i64;
    let mut bracket = vec![none; n];
    for line in ucd::lines(&ucd.read("BidiBrackets.txt")?)? {
        let pair = ucd::code_point(line.fields[0])?;
        let point = line.first as usize;
        if pair as i64 - point as i64 != mirror[point] {
            return Err(format!(
                "U+{point:04X}'s Bidi_Paired_Bracket differs from its Bidi_Mirroring_Glyph, \
                 which the record stores once"
            ));
        }
        bracket[point] = bpt_values
            .find(line.fields[1])
            .ok_or_else(|| format!("unknown bpt {}", line.fields[1]))?
            as i64;
    }
    columns.insert("mirror", mirror);
    columns.insert("bracket_type", bracket);

    let enumerated = [
        ("bidi_class", "extracted/DerivedBidiClass.txt", "bc"),
        ("joining_type", "extracted/DerivedJoiningType.txt", "jt"),
        ("joining_group", "extracted/DerivedJoiningGroup.txt", "jg"),
        ("line_break", "LineBreak.txt", "lb"),
        (
            "grapheme_break",
            "auxiliary/GraphemeBreakProperty.txt",
            "GCB",
        ),
        ("word_break", "auxiliary/WordBreakProperty.txt", "WB"),
        (
            "sentence_break",
            "auxiliary/SentenceBreakProperty.txt",
            "SB",
        ),
        ("east_asian_width", "EastAsianWidth.txt", "ea"),
        (
            "indic_syllabic_category",
            "IndicSyllabicCategory.txt",
            "InSC",
        ),
        (
            "indic_positional_category",
            "IndicPositionalCategory.txt",
            "InPC",
        ),
        ("vertical_orientation", "VerticalOrientation.txt", "vo"),
    ];
    for (name, file, property) in enumerated {
        columns.insert(name, widen(ucd.enumerated(file, property, None, 0)?));
    }
    let core = "DerivedCoreProperties.txt";
    let conjunct = ucd.enumerated(core, "InCB", Some((0, "InCB")), 1)?;
    columns.insert("indic_conjunct_break", widen(conjunct));

    let emoji = "emoji/emoji-data.txt";
    let flags = [
        ("default_ignorable", core, "Default_Ignorable_Code_Point"),
        ("emoji", emoji, "Emoji"),
        ("emoji_presentation", emoji, "Emoji_Presentation"),
        ("emoji_modifier", emoji, "Emoji_Modifier"),
        ("emoji_modifier_base", emoji, "Emoji_Modifier_Base"),
        ("extended_pictographic", emoji, "Extended_Pictographic"),
        ("cased", core, "Cased"),
        ("case_ignorable", core, "Case_Ignorable"),
        ("soft_dotted", "PropList.txt", "Soft_Dotted"),
    ];
    for (name, file, property) in flags {
        let column = ucd
            .binary(file, property)?
            .into_iter()
            .map(i64::from)
            .collect();
        columns.insert(name, column);
    }
    Ok((columns, sets))
}

/// Generates `tables/props.rs` from a column per field and pass and the
/// Script_Extensions sets. O(code points × (fields + passes)).
pub fn generate(
    ucd: &Ucd,
    header: &str,
    columns: &Columns,
    sets: &[Vec<u16>],
) -> Result<String, String> {
    // The value of `ty` as Rust source.
    let source = |ty: &str, value: i64| match ENUMS.iter().position(|of| of.1 == ty) {
        None => value.to_string(),
        Some(which) => {
            let aliases = &ucd.aliases[ENUMS[which].0].names[value as usize];
            aliases[usize::from(which >= SHORT && aliases.len() > 1)].replace('_', "")
        }
    };
    let mut out = String::from(header);
    let held = || {
        FIELDS
            .map(|of| (of.0, of.1))
            .into_iter()
            .chain(PASSES.map(|of| (of.1, of.2)))
    };
    let derived = "#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]";
    let mut scripts = BTreeSet::from_iter(sets.iter().flatten().map(|&script| i64::from(script)));
    for (_, ty, doc) in ENUMS {
        // The values that occur, in the order of `PropertyValueAliases.txt`.
        let of_type = held().filter(|of| of.1 == ty);
        let mut used: BTreeSet<i64> = of_type.flat_map(|of| &columns[of.0]).copied().collect();
        if ty == "Script" {
            scripts.append(&mut used);
            used = scripts.clone();
        }
        let names: Vec<String> = used.iter().map(|&value| source(ty, value)).collect();
        let names = names.join(",\n    ");
        let allowed = "#[allow(clippy::upper_case_acronyms)]";
        let variants = format!("{allowed}\n{derived}\npub enum {ty} {{\n    {names},\n}}");
        trie::item(&mut out, doc, &variants);
    }

    let (mut fields, mut taken, mut given) = (String::new(), String::new(), String::new());
    for (name, ty, doc) in FIELDS {
        let (doc, seen) = match doc {
            "" => (String::new(), "pub(in crate::unicode)"),
            doc => (format!("    /// {doc}\n"), "pub"),
        };
        writeln!(fields, "{doc}    {seen} {name}: {ty},").unwrap();
        let (kind, value) = match ty {
            "bool" => ("expr", format!("${name} != 0")),
            "u8" | "u16" | "i32" => ("expr", format!("${name}")),
            _ => ("ident", format!("{ty}::${name}")),
        };
        write!(taken, "${name}:{kind}, ").unwrap();
        writeln!(given, "            {name}: {value},").unwrap();
    }
    let record = format!("{derived}\npub struct Properties {{\n{fields}}}");
    trie::item(&mut out, "A code point's properties.", &record);
    let record = format!("({taken}) => {{\n        Properties {{\n{given}        }}\n    }};");
    let record = format!("macro_rules! p {{\n    {record}\n}}");
    trie::item(
        &mut out,
        "A record from its fields in declaration order.",
        &record,
    );

    let at = |columns: &[&Vec<i64>], point: usize| -> Vec<i64> {
        columns.iter().map(|column| column[point]).collect()
    };
    let (of_records, of_classes) = (
        FIELDS.map(|of| &columns[of.0]),
        PASSES.map(|of| &columns[of.1]),
    );
    let (record_of, records) = number((0..CODE_POINTS).map(|c| at(&of_records, c)).collect());
    let (class_of, classes) = number((0..CODE_POINTS).map(|c| at(&of_classes, c)).collect());
    if classes.len() > 256 || records.len() > 1 << 16 {
        return Err("more than 256 classes or 65.536 property records".into());
    }
    let records = records.iter().map(|record| {
        let fields = FIELDS
            .iter()
            .zip(record)
            .map(|(of, &value)| source(of.1, value) + ", ");
        format!("p!({})", fields.collect::<String>())
    });
    let records: Vec<String> = records.collect();
    trie::array(
        &mut out,
        "The distinct records.",
        "RECORDS",
        "Properties",
        &records,
    );
    let sets = sets.iter().map(|set| {
        let script = |&script: &u16| format!("Script::{}, ", source("Script", script.into()));
        format!("&[{}]", set.iter().map(script).collect::<String>())
    });
    let sets: Vec<String> = sets.collect();
    let doc = "The distinct Script_Extensions sets.";
    trie::array(&mut out, doc, "SCRIPT_EXTENSIONS", "&[Script]", &sets);
    let code = |&script: &i64| &ucd.aliases["sc"].names[script as usize][0];
    let codes: Vec<String> = scripts
        .iter()
        .map(|script| format!("*b{:?}", code(script)))
        .collect();
    // Its short alias is a code of four letters, or the array takes it for an error.
    let doc = "The ISO 15924 code of each script, by variant.";
    trie::array(&mut out, doc, "SCRIPT_CODES", "[u8; 4]", &codes);

    // The borders of both stages above the leaves are those of a character's
    // bytes in UTF-8.
    let (both_of, both) = number(record_of.into_iter().zip(class_of).collect());
    let both_of: Vec<u16> = both_of.iter().map(|&at| at as u16).collect();
    let (rows, leaves) = trie::cut(&both_of, 64);
    if rows[..2] != [0, 64] {
        return Err("ASCII does not come first in the trie".into());
    }
    // Those of up to three bytes find their row without a plane.
    let (first, beyond) = rows.split_at(1 << 10);
    let (planes, beyond) = trie::cut(beyond, 64);
    let beyond_first = planes.iter().map(|plane| (1 << 10) + plane);
    let planes: Vec<u16> = (0..16)
        .map(|plane| plane << 6)
        .chain(beyond_first)
        .collect();
    let rows = [first, &beyond].concat();
    let both = leaves.iter().map(|&at| both[usize::from(at)]);
    let (record, class): (Vec<usize>, Vec<usize>) = both.unzip();
    let doc = "Where the 64 `ROWS` of each 4.096 code points start, one after another up to\n\
        U+FFFF.";
    trie::array(&mut out, doc, "PLANES", "u16", &planes);
    let doc = "Where the 64 places of each 64 code points start.";
    trie::array(&mut out, doc, "ROWS", "u16", &rows);
    trie::array(
        &mut out,
        "The property record at each place.",
        "RECORD",
        "u16",
        &record,
    );
    trie::array(&mut out, "The class at each place.", "CLASS", "u8", &class);
    for (at, (table, column, ty)) in PASSES.into_iter().enumerate() {
        // Any byte has one, so that none needs a check.
        let classes = classes.iter().chain(repeat(&classes[0])).take(256);
        let prefix = if ty == "u8" { "" } else { &format!("{ty}::") };
        let values = classes.map(|class| format!("{prefix}{}", source(ty, class[at])));
        let doc = format!("The {} of each class.", column.replace('_', " "));
        trie::array(&mut out, &doc, table, ty, &values.collect::<Vec<_>>());
    }

    let bidi = &columns["bidi_class"];
    let holds = |c: u32| RAISING.contains(&&*source("BidiClass", bidi[c as usize]));
    let doc = "The first bytes, as `simd::pairs::Pairs` has them, of the characters that can\n\
        put one of a paragraph at level 0 on a higher level (UAX #9).";
    trie::array(&mut out, doc, "RAISING", "u8", &trie::pairs(holds));
    Ok(out)
}
