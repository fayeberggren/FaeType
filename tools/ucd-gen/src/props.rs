//! `src/unicode/tables/props.rs`: every character property `src/unicode/props`
//! serves, as one record per distinct combination of values; a class, one byte,
//! for each kind of character that the passes over a text tell apart; and a trie
//! of three stages from code points to both.

use std::collections::HashMap;
use std::fmt::Write;
use std::iter::repeat_n;

use crate::automaton::number;
use crate::trie;
use crate::ucd::{self, CODE_POINTS, Ucd};

/// How an enumerated property's Rust variants are named.
#[derive(Clone, Copy)]
enum Naming {
    /// The short alias, as UAX #14 and UAX #9 write their rules (`AL`, `NSM`).
    Short,
    /// The long alias without underscores (`Regional_Indicator` →
    /// `RegionalIndicator`).
    Long,
}

/// An enumerated property and the Rust enum it becomes.
struct Enumerated {
    /// The property's short name in `PropertyValueAliases.txt`.
    property: &'static str,
    rust: &'static str,
    naming: Naming,
    doc: &'static str,
}

const ENUMS: &[Enumerated] = &[
    Enumerated {
        property: "gc",
        rust: "GeneralCategory",
        naming: Naming::Short,
        doc: "General_Category.",
    },
    Enumerated {
        property: "sc",
        rust: "Script",
        naming: Naming::Long,
        doc: "Script, and the members of Script_Extensions.",
    },
    Enumerated {
        property: "bc",
        rust: "BidiClass",
        naming: Naming::Short,
        doc: "Bidi_Class (UAX #9).",
    },
    Enumerated {
        property: "bpt",
        rust: "BracketType",
        naming: Naming::Long,
        doc: "Bidi_Paired_Bracket_Type (UAX #9).",
    },
    Enumerated {
        property: "jt",
        rust: "JoiningType",
        naming: Naming::Short,
        doc: "Joining_Type, from `ArabicShaping.txt`.",
    },
    Enumerated {
        property: "jg",
        rust: "JoiningGroup",
        naming: Naming::Long,
        doc: "Joining_Group, from `ArabicShaping.txt`.",
    },
    Enumerated {
        property: "lb",
        rust: "LineBreak",
        naming: Naming::Short,
        doc: "Line_Break (UAX #14).",
    },
    Enumerated {
        property: "GCB",
        rust: "GraphemeBreak",
        naming: Naming::Long,
        doc: "Grapheme_Cluster_Break (UAX #29).",
    },
    Enumerated {
        property: "ea",
        rust: "EastAsianWidth",
        naming: Naming::Short,
        doc: "East_Asian_Width (UAX #11).",
    },
    Enumerated {
        property: "InSC",
        rust: "IndicSyllabicCategory",
        naming: Naming::Long,
        doc: "Indic_Syllabic_Category.",
    },
    Enumerated {
        property: "InPC",
        rust: "IndicPositionalCategory",
        naming: Naming::Long,
        doc: "Indic_Positional_Category.",
    },
    Enumerated {
        property: "vo",
        rust: "VerticalOrientation",
        naming: Naming::Short,
        doc: "Vertical_Orientation (UAX #50).",
    },
];

/// What a record field holds.
enum Kind {
    /// A value of `ENUMS[n]`.
    Enum(usize),
    Bool,
    /// A number of the named Rust type.
    Number(&'static str),
}

struct Field {
    name: &'static str,
    kind: Kind,
    /// Public, or visible only inside `src/unicode/`.
    public: bool,
    doc: &'static str,
}

const fn field(name: &'static str, kind: Kind, doc: &'static str) -> Field {
    Field {
        name,
        kind,
        public: true,
        doc,
    }
}

const fn internal(name: &'static str, kind: Kind, doc: &'static str) -> Field {
    Field {
        name,
        kind,
        public: false,
        doc,
    }
}

const FIELDS: &[Field] = &[
    field("general_category", Kind::Enum(0), "General_Category."),
    field("script", Kind::Enum(1), "Script."),
    field("bidi_class", Kind::Enum(2), "Bidi_Class."),
    field("joining_type", Kind::Enum(4), "Joining_Type."),
    field("joining_group", Kind::Enum(5), "Joining_Group."),
    field("line_break", Kind::Enum(6), "Line_Break."),
    field("grapheme_break", Kind::Enum(7), "Grapheme_Cluster_Break."),
    field("east_asian_width", Kind::Enum(8), "East_Asian_Width."),
    field(
        "indic_syllabic_category",
        Kind::Enum(9),
        "Indic_Syllabic_Category.",
    ),
    field(
        "indic_positional_category",
        Kind::Enum(10),
        "Indic_Positional_Category.",
    ),
    field(
        "vertical_orientation",
        Kind::Enum(11),
        "Vertical_Orientation.",
    ),
    field(
        "canonical_combining_class",
        Kind::Number("u8"),
        "Canonical_Combining_Class.",
    ),
    field(
        "default_ignorable",
        Kind::Bool,
        "Default_Ignorable_Code_Point.",
    ),
    field("emoji", Kind::Bool, "Emoji (UTS #51)."),
    field("emoji_presentation", Kind::Bool, "Emoji_Presentation."),
    field("emoji_modifier", Kind::Bool, "Emoji_Modifier."),
    field("emoji_modifier_base", Kind::Bool, "Emoji_Modifier_Base."),
    field("emoji_component", Kind::Bool, "Emoji_Component."),
    field(
        "extended_pictographic",
        Kind::Bool,
        "Extended_Pictographic.",
    ),
    field("cased", Kind::Bool, "Cased."),
    field("case_ignorable", Kind::Bool, "Case_Ignorable."),
    field("soft_dotted", Kind::Bool, "Soft_Dotted."),
    internal(
        "syllable_class",
        Kind::Number("u8"),
        "The class in the shaper's table `KINDS`.",
    ),
    internal(
        "mirror",
        Kind::Number("i32"),
        "Bidi_Mirroring_Glyph less the code point, 0 for none; for a bracket also Bidi_Paired_Bracket.",
    ),
    internal(
        "script_extensions",
        Kind::Number("u16"),
        "The index of Script_Extensions in `SCRIPT_EXTENSIONS`.",
    ),
];

/// What the passes over a text take each class for: a table's name, the column of
/// [`Columns`] that it has, and that one's place in [`ENUMS`]; without one it is a
/// column of `segment`'s rules.
const PASSES: [(&str, &str, Option<usize>); 7] = [
    ("GRAPHEME", "grapheme_class", None),
    ("WORD", "word_class", None),
    ("SENTENCE", "sentence_class", None),
    ("LINE", "line_class", None),
    // In Chinese and Japanese text.
    ("LINE_CJ", "line_class_cj", None),
    ("BIDI", "bidi_class", Some(2)),
    ("BRACKET", "bracket_type", Some(3)),
];

/// The Bidi_Class values that can put a character of a paragraph at level 0 on a
/// higher level: what is written right to left, Arabic numbers (I1), and what opens
/// an embedding, override, or isolate (X2–X5c). Without them W7 makes every
/// European number L, and all characters stay at level 0.
const RAISING: [&str; 10] = [
    "R", "AL", "AN", "LRE", "RLE", "LRO", "RLO", "LRI", "RLI", "FSI",
];

/// The variant names of an enum, in `PropertyValueAliases.txt` order, for
/// the values that occur.
struct Variants {
    names: Vec<String>,
    /// The variant of each `PropertyValueAliases.txt` value, if it occurs.
    of_value: Vec<Option<u16>>,
}

/// The long alias without underscores, or the short one under
/// `Naming::Short`. O(alias length).
fn variant_name(aliases: &[String], naming: Naming) -> String {
    match naming {
        Naming::Short => aliases[0].clone(),
        Naming::Long => aliases.get(1).unwrap_or(&aliases[0]).replace('_', ""),
    }
}

/// Makes variants of the values that occur in `used`, a flag per
/// `PropertyValueAliases.txt` value. O(values).
fn variants(ucd: &Ucd, spec: &Enumerated, used: &[bool]) -> Result<Variants, String> {
    let values = ucd.values(spec.property)?;
    let mut names = Vec::new();
    let mut of_value = Vec::new();
    for (index, aliases) in values.names.iter().enumerate() {
        if used[index] {
            of_value.push(Some(names.len() as u16));
            names.push(variant_name(aliases, spec.naming));
        } else {
            of_value.push(None);
        }
    }
    Ok(Variants { names, of_value })
}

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
        ("emoji_component", emoji, "Emoji_Component"),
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
    mut columns: Columns,
    sets: &[Vec<u16>],
) -> Result<String, String> {
    let mut passes = Vec::new();
    for (_, column, _) in PASSES {
        let values = columns.get(column).cloned();
        passes.push(values.ok_or_else(|| format!("no column {column}"))?);
    }
    let mut field_columns: Vec<Vec<i64>> = Vec::new();
    for field in FIELDS {
        let column = columns
            .remove(field.name)
            .ok_or_else(|| format!("no column for {}", field.name))?;
        field_columns.push(column);
    }

    // Each enum's variants are the values its fields and passes hold; Script's
    // also those of the Script_Extensions sets.
    let fields = FIELDS.iter().map(|field| match field.kind {
        Kind::Enum(of) => Some(of),
        _ => None,
    });
    let enums: Vec<_> = fields.chain(PASSES.iter().map(|pass| pass.2)).collect();
    let mut variants_of = Vec::new();
    for (which, spec) in ENUMS.iter().enumerate() {
        let mut used = vec![false; ucd.values(spec.property)?.names.len()];
        for (of, column) in enums.iter().zip(field_columns.iter().chain(&passes)) {
            if *of == Some(which) {
                for &value in column {
                    used[value as usize] = true;
                }
            }
        }
        if spec.rust == "Script" {
            for &script in sets.iter().flatten() {
                used[script as usize] = true;
            }
        }
        variants_of.push(variants(ucd, spec, &used)?);
    }
    for (field, column) in FIELDS.iter().zip(&mut field_columns) {
        if let Kind::Enum(which) = field.kind {
            for value in column.iter_mut() {
                *value = variants_of[which].of_value[*value as usize].expect("used") as i64;
            }
        }
    }

    let at = |columns: &[Vec<i64>], point: usize| -> Vec<i64> {
        columns.iter().map(|column| column[point]).collect()
    };
    let (record_of, records) = number((0..CODE_POINTS).map(|c| at(&field_columns, c)).collect());
    let (class_of, classes) = number((0..CODE_POINTS).map(|c| at(&passes, c)).collect());
    if classes.len() > 256 || records.len() > 1 << 16 {
        return Err("more than 256 classes or 65.536 property records".into());
    }

    let mut out = String::from(header);
    for (spec, variants) in ENUMS.iter().zip(&variants_of) {
        writeln!(out, "/// {}", spec.doc).unwrap();
        let acronym =
            |name: &String| name.len() > 1 && name.chars().all(|c| c.is_ascii_uppercase());
        if variants.names.iter().any(acronym) {
            out.push_str("#[allow(clippy::upper_case_acronyms)]\n");
        }
        out.push_str("#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]\n");
        writeln!(out, "pub enum {} {{", spec.rust).unwrap();
        for name in &variants.names {
            writeln!(out, "    {name},").unwrap();
        }
        out.push_str("}\n\n");
    }

    out.push_str("/// A code point's properties.\n");
    out.push_str("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub struct Properties {\n");
    for field in FIELDS {
        let visibility = if field.public {
            "pub"
        } else {
            "pub(in crate::unicode)"
        };
        let ty = match field.kind {
            Kind::Enum(which) => ENUMS[which].rust,
            Kind::Bool => "bool",
            Kind::Number(ty) => ty,
        };
        writeln!(out, "    /// {}", field.doc).unwrap();
        writeln!(out, "    {visibility} {}: {ty},", field.name).unwrap();
    }
    out.push_str("}\n\n");

    out.push_str("/// A record from its fields in declaration order.\nmacro_rules! p {\n    (");
    let params: Vec<String> = FIELDS
        .iter()
        .enumerate()
        .map(|(n, field)| match field.kind {
            Kind::Enum(_) => format!("$f{n}:ident"),
            Kind::Bool | Kind::Number(_) => format!("$f{n}:literal"),
        })
        .collect();
    out.push_str(&params.join(", "));
    out.push_str(") => {\n        Properties {\n");
    for (n, field) in FIELDS.iter().enumerate() {
        let value = match field.kind {
            Kind::Enum(which) => format!("{}::$f{n}", ENUMS[which].rust),
            Kind::Bool => format!("$f{n} != 0"),
            Kind::Number(_) => format!("$f{n}"),
        };
        writeln!(out, "            {}: {value},", field.name).unwrap();
    }
    out.push_str("        }\n    };\n}\n\n");

    writeln!(out, "/// The distinct records.").unwrap();
    writeln!(
        out,
        "pub(super) static RECORDS: [Properties; {}] = [",
        records.len()
    )
    .unwrap();
    for record in &records {
        let args: Vec<String> = FIELDS
            .iter()
            .zip(record)
            .map(|(field, &value)| match field.kind {
                Kind::Enum(which) => variants_of[which].names[value as usize].clone(),
                Kind::Bool | Kind::Number(_) => value.to_string(),
            })
            .collect();
        writeln!(out, "    p!({}),", args.join(", ")).unwrap();
    }
    out.push_str("];\n\n");

    let script_names = &variants_of[1];
    writeln!(out, "/// The distinct Script_Extensions sets.").unwrap();
    writeln!(
        out,
        "pub(super) static SCRIPT_EXTENSIONS: [&[Script]; {}] = [",
        sets.len()
    )
    .unwrap();
    for set in sets {
        let names: Vec<String> = set
            .iter()
            .map(|&value| {
                let variant = script_names.of_value[value as usize].expect("a used script");
                format!("Script::{}", script_names.names[variant as usize])
            })
            .collect();
        writeln!(out, "    &[{}],", names.join(", ")).unwrap();
    }
    out.push_str("];\n\n");

    // The ISO 15924 code of each Script variant: its short alias.
    let script_values = ucd.values("sc")?;
    let mut codes = vec![String::new(); script_names.names.len()];
    for (value, variant) in script_names.of_value.iter().enumerate() {
        if let Some(variant) = variant {
            codes[*variant as usize] = format!("*b{:?}", script_values.names[value][0]);
        }
    }
    if let Some(code) = codes.iter().find(|code| code.len() != "*b\"Adlm\"".len()) {
        return Err(format!("the script code {code} is not four letters"));
    }
    writeln!(out, "/// The ISO 15924 code of each script, by variant.").unwrap();
    trie::array(&mut out, "SCRIPT_CODES", "[u8; 4]", &codes);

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
    let leaf = |of: fn(&(usize, usize)) -> usize| {
        let values = leaves.iter().map(|&at| of(&both[usize::from(at)]));
        values.collect::<Vec<usize>>()
    };
    writeln!(
        out,
        "/// Where the 64 `ROWS` of each 4.096 code points start, one after another up to
/// U+FFFF."
    )
    .unwrap();
    trie::array(&mut out, "PLANES", "u16", &planes);
    writeln!(out, "/// Where the 64 places of each 64 code points start.").unwrap();
    trie::array(&mut out, "ROWS", "u16", &rows);
    writeln!(out, "/// The property record at each place.").unwrap();
    trie::array(&mut out, "RECORD", "u16", &leaf(|both| both.0));
    writeln!(out, "/// The class at each place.").unwrap();
    trie::array(&mut out, "CLASS", "u8", &leaf(|both| both.1));

    for (at, &(table, _, of)) in PASSES.iter().enumerate() {
        let value = |class: &Vec<i64>| match of {
            Some(which) => {
                let Variants { names, of_value } = &variants_of[which];
                let variant = of_value[class[at] as usize].expect("used");
                format!("{}::{}", ENUMS[which].rust, names[usize::from(variant)])
            }
            None => class[at].to_string(),
        };
        let (element, doc) = of.map_or(("u8", "The column of `segment`'s rules."), |which| {
            (ENUMS[which].rust, ENUMS[which].doc)
        });
        // Any byte has one, so that none needs a check.
        let rest = repeat_n(value(&classes[0]), 256 - classes.len());
        writeln!(out, "/// What each class has: {doc}").unwrap();
        writeln!(
            out,
            "pub(in crate::unicode) static {table}: [{element}; 256] = ["
        )
        .unwrap();
        trie::list(&mut out, classes.iter().map(value).chain(rest));
        out.push_str("];\n\n");
    }

    let bidi = PASSES.iter().position(|pass| pass.0 == "BIDI");
    let bidi = &passes[bidi.expect("a pass")];
    let mut raising = Vec::new();
    for name in RAISING {
        let value = ucd.values("bc")?.find(name);
        raising.push(value.ok_or_else(|| format!("no Bidi_Class {name}"))? as i64);
    }
    let holds = |c: u32| raising.contains(&bidi[c as usize]);
    writeln!(
        out,
        "/// The first bytes, as `simd::pairs::Pairs` has them, of the characters that can
/// put one of a paragraph at level 0 on a higher level (UAX #9)."
    )
    .unwrap();
    let pairs = trie::hexadecimal(&trie::pairs(holds));
    writeln!(
        out,
        "pub(in crate::unicode) static RAISING: [u8; 80] = {pairs};"
    )
    .unwrap();
    Ok(out)
}
