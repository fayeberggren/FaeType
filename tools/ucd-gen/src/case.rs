//! `src/unicode/tables/case.rs`: full case mappings and folding, from
//! `UnicodeData.txt`, `SpecialCasing.txt`, and `CaseFolding.txt`.

use std::collections::HashMap;
use std::fmt::Write;

use crate::ucd::{self, CODE_POINTS, Ucd};

/// One mapping: a single code point as its distance from the source, or a
/// sequence of any other length.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Mapping {
    Delta(i64),
    Chars(Vec<u32>),
}

impl Mapping {
    /// The mapping of `point` to `target`. O(target length).
    fn of(point: u32, target: &[u32]) -> Mapping {
        match target {
            [single] => Mapping::Delta(*single as i64 - point as i64),
            _ => Mapping::Chars(target.to_vec()),
        }
    }

    /// The Rust expression of this mapping. O(target length).
    fn rust(&self) -> String {
        match self {
            Mapping::Delta(delta) => format!("Mapping::Delta({delta})"),
            Mapping::Chars(chars) => format!("Mapping::Chars(&[{}])", char_list(chars)),
        }
    }
}

/// Code points as Rust `char` literals. O(points).
pub fn char_list(points: &[u32]) -> String {
    let chars: Vec<String> = points
        .iter()
        .map(|point| format!("'\\u{{{point:X}}}'"))
        .collect();
    chars.join(", ")
}

/// A record: lowercase, uppercase, titlecase, and case folding.
type Case = [Mapping; 4];

/// The camel-case Rust name of a SpecialCasing condition or language. O(name).
fn camel(name: &str) -> String {
    name.split('_')
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

/// One conditional mapping of `SpecialCasing.txt`.
struct Special {
    point: u32,
    language: Option<String>,
    condition: Option<String>,
    negated: bool,
    lower: Vec<u32>,
    title: Vec<u32>,
    upper: Vec<u32>,
}

/// Generates `tables/case.rs` and returns it with each code point's index
/// into its `CASES`, where index 0 maps every code point to itself.
/// O(code points + UCD files).
pub fn generate(ucd: &Ucd, header: &str) -> Result<(String, Vec<u16>), String> {
    let identity: Case = [
        Mapping::Delta(0),
        Mapping::Delta(0),
        Mapping::Delta(0),
        Mapping::Delta(0),
    ];
    let mut cases: HashMap<u32, Case> = HashMap::new();
    let single = |point: u32, field: &str| -> Result<Option<Mapping>, String> {
        if field.is_empty() {
            return Ok(None);
        }
        Ok(Some(Mapping::of(point, &[ucd::code_point(field)?])))
    };
    for datum in ucd::unicode_data(&ucd.read("UnicodeData.txt")?)? {
        let point = datum.first;
        let upper = single(point, datum.uppercase)?;
        let lower = single(point, datum.lowercase)?;
        // An empty Simple_Titlecase_Mapping is the Simple_Uppercase_Mapping.
        let title = single(point, datum.titlecase)?.or(upper.clone());
        if upper.is_none() && lower.is_none() && title.is_none() {
            continue;
        }
        let mut case = identity.clone();
        case[0] = lower.unwrap_or(Mapping::Delta(0));
        case[1] = upper.unwrap_or(Mapping::Delta(0));
        case[2] = title.unwrap_or(Mapping::Delta(0));
        cases.insert(point, case);
    }

    let mut specials = Vec::new();
    for line in ucd::lines(&ucd.read("SpecialCasing.txt")?)? {
        let point = line.first;
        let lower = ucd::sequence(line.fields[0])?;
        let title = ucd::sequence(line.fields[1])?;
        let upper = ucd::sequence(line.fields[2])?;
        let conditions = line.fields.get(3).copied().unwrap_or("");
        if conditions.is_empty() {
            let case = cases.entry(point).or_insert_with(|| identity.clone());
            case[0] = Mapping::of(point, &lower);
            case[1] = Mapping::of(point, &upper);
            case[2] = Mapping::of(point, &title);
            continue;
        }
        let mut special = Special {
            point,
            language: None,
            condition: None,
            negated: false,
            lower,
            title,
            upper,
        };
        for word in conditions.split_whitespace() {
            if word.chars().all(|c| c.is_ascii_lowercase()) {
                special.language = Some(word.to_string());
            } else if let Some(condition) = word.strip_prefix("Not_") {
                special.condition = Some(camel(condition));
                special.negated = true;
            } else {
                special.condition = Some(camel(word));
            }
        }
        specials.push(special);
    }

    let mut turkic = Vec::new();
    for line in ucd::lines(&ucd.read("CaseFolding.txt")?)? {
        let point = line.first;
        let target = ucd::sequence(line.fields[1])?;
        match line.fields[0] {
            "C" | "F" => {
                let case = cases.entry(point).or_insert_with(|| identity.clone());
                case[3] = Mapping::of(point, &target);
            }
            "T" => turkic.push((point, target)),
            "S" => {}
            status => return Err(format!("CaseFolding.txt: unknown status {status}")),
        }
    }

    let mut records: Vec<Case> = vec![identity.clone()];
    let mut record_index: HashMap<Case, u16> = HashMap::from([(identity, 0)]);
    let mut per_point = Vec::with_capacity(CODE_POINTS);
    for point in 0..CODE_POINTS as u32 {
        let Some(case) = cases.remove(&point) else {
            per_point.push(0);
            continue;
        };
        let next = records.len() as u16;
        let index = *record_index.entry(case.clone()).or_insert_with(|| {
            records.push(case);
            next
        });
        per_point.push(index);
    }

    let mut languages: Vec<String> = specials.iter().filter_map(|s| s.language.clone()).collect();
    languages.sort();
    languages.dedup();
    let mut conditions: Vec<String> = specials
        .iter()
        .filter_map(|s| s.condition.clone())
        .collect();
    conditions.sort();
    conditions.dedup();

    let mut out = String::from(header);
    out.push_str(
        "/// A mapping of one code point: to the code point this far from it, or\n\
         /// to a sequence of any other length.\n\
         #[derive(Clone, Copy, Debug)]\n\
         pub(super) enum Mapping {\n    Delta(i32),\n    Chars(&'static [char]),\n}\n\n",
    );
    out.push_str(
        "/// A code point's full case mappings and folding.\n\
         pub(super) struct Case {\n    pub(super) lower: Mapping,\n    pub(super) upper: Mapping,\n    \
         pub(super) title: Mapping,\n    pub(super) fold: Mapping,\n}\n\n",
    );
    out.push_str("/// The languages `SpecialCasing.txt` names.\n#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub(super) enum Language {\n");
    for language in &languages {
        writeln!(out, "    {},", camel(language)).unwrap();
    }
    out.push_str("}\n\n");
    out.push_str("/// Each language's BCP 47 primary language subtag.\n");
    writeln!(
        out,
        "pub(super) static LANGUAGES: [(&str, Language); {}] = [",
        languages.len()
    )
    .unwrap();
    for language in &languages {
        writeln!(out, "    (\"{language}\", Language::{}),", camel(language)).unwrap();
    }
    out.push_str("];\n\n");
    out.push_str("/// The casing contexts of `SpecialCasing.txt` (Unicode, Table 3-17).\n#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub(super) enum Condition {\n");
    for condition in &conditions {
        writeln!(out, "    {condition},").unwrap();
    }
    out.push_str("}\n\n");
    out.push_str(
        "/// A conditional mapping of `SpecialCasing.txt`, which applies when its\n\
         /// language is given (or it names none) and its condition holds (or fails\n\
         /// when `negated`).\n\
         pub(super) struct Special {\n    pub(super) c: char,\n    pub(super) language: Option<Language>,\n    \
         pub(super) condition: Option<Condition>,\n    pub(super) negated: bool,\n    \
         pub(super) lower: &'static [char],\n    pub(super) title: &'static [char],\n    \
         pub(super) upper: &'static [char],\n}\n\n",
    );

    writeln!(
        out,
        "/// The distinct case records; the first maps a code point to itself."
    )
    .unwrap();
    writeln!(
        out,
        "pub(super) static CASES: [Case; {}] = [",
        records.len()
    )
    .unwrap();
    for [lower, upper, title, fold] in &records {
        writeln!(
            out,
            "    Case {{ lower: {}, upper: {}, title: {}, fold: {} }},",
            lower.rust(),
            upper.rust(),
            title.rust(),
            fold.rust()
        )
        .unwrap();
    }
    out.push_str("];\n\n");

    writeln!(
        out,
        "/// The conditional mappings, in `SpecialCasing.txt` order."
    )
    .unwrap();
    writeln!(
        out,
        "pub(super) static SPECIAL: [Special; {}] = [",
        specials.len()
    )
    .unwrap();
    for special in &specials {
        let language = match &special.language {
            Some(language) => format!("Some(Language::{})", camel(language)),
            None => "None".into(),
        };
        let condition = match &special.condition {
            Some(condition) => format!("Some(Condition::{condition})"),
            None => "None".into(),
        };
        writeln!(
            out,
            "    Special {{ c: '\\u{{{:X}}}', language: {language}, condition: {condition}, \
             negated: {}, lower: &[{}], title: &[{}], upper: &[{}] }},",
            special.point,
            special.negated,
            char_list(&special.lower),
            char_list(&special.title),
            char_list(&special.upper)
        )
        .unwrap();
    }
    out.push_str("];\n\n");

    writeln!(
        out,
        "/// The Turkic foldings, status T of `CaseFolding.txt`."
    )
    .unwrap();
    writeln!(
        out,
        "pub(super) static TURKIC_FOLDS: [(char, char); {}] = [",
        turkic.len()
    )
    .unwrap();
    for (point, target) in &turkic {
        let [target] = target.as_slice() else {
            return Err(format!(
                "CaseFolding.txt: U+{point:04X}'s T folding is not one code point"
            ));
        };
        writeln!(out, "    ('\\u{{{point:X}}}', '\\u{{{target:X}}}'),").unwrap();
    }
    out.push_str("];\n");
    Ok((out, per_point))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mappings_are_deltas_or_sequences() {
        assert!(Mapping::of(0x41, &[0x61]) == Mapping::Delta(32));
        assert_eq!(
            Mapping::of(0xDF, &[0x53, 0x53]).rust(),
            "Mapping::Chars(&['\\u{53}', '\\u{53}'])"
        );
        assert_eq!(Mapping::of(0x307, &[]).rust(), "Mapping::Chars(&[])");
    }

    #[test]
    fn names_become_camel_case() {
        assert_eq!(camel("Final_Sigma"), "FinalSigma");
        assert_eq!(camel("After_I"), "AfterI");
        assert_eq!(camel("lt"), "Lt");
    }
}
