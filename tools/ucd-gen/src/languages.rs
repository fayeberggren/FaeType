//! `src/shaper/tables/languages.rs`: the OpenType language system tags of
//! each language code, from OpenType's registry of the tags, IANA's of
//! language subtags, and CLDR's aliases of languages.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::Path;

use crate::trie;

/// Tags that only a script or variant subtag asks for.
const BY_SUBTAG: [&str; 5] = ["KGE", "PGR", "SYRE", "SYRJ", "SYRN"];

/// Two-letter codes that IANA lists as languages and CLDR replaces by another.
const SHORT: [(&str, &str); 3] = [("mol", "mo"), ("tgl", "tl"), ("twi", "tw")];

/// The codes whose tags the registries leave open.
const BY_NAME: [(&str, &[&str]); 9] = [
    ("ary", &["MOR", "ARA"]),
    ("dwk", &["KUI"]),
    ("lzh", &["ZHT"]),
    ("mo", &["MOL", "ROM"]),
    ("qu", &["QUZ"]),
    ("uki", &["KUI"]),
    ("xwo", &["TOD"]),
    ("yue", &["ZHH"]),
    ("zh", &["ZHS"]),
];

/// A tag of OpenType's registry, in the order in which those of one code
/// count.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    deprecated: bool,
    /// How many codes it names.
    languages: usize,
    tag: String,
}

#[derive(Default)]
struct Registries {
    /// Every tag of OpenType's registry.
    tags: BTreeSet<String>,
    /// The codes and grandfathered tags that a registry names, and the rows of
    /// each in order.
    codes: BTreeMap<String, Vec<Row>>,
    /// What a code or a grandfathered tag has as its `Preferred-Value`.
    preferred: BTreeMap<String, String>,
    /// The macrolanguage of a code.
    whole: BTreeMap<String, String>,
}

impl Registries {
    /// Reads OpenType's registry, a table in Markdown, IANA's, records of
    /// named fields, and CLDR's aliases, one to a line of XML. O(bytes × log
    /// codes).
    fn read(opentype: &str, iana: &str, cldr: &str) -> Result<Registries, String> {
        let mut registries = Registries::default();
        // The form of two letters of a code of three.
        let mut short = BTreeMap::new();
        for line in cldr.lines().filter(|line| line.contains("\"overlong\"")) {
            let values: Vec<&str> = line.split('"').skip(1).step_by(2).collect();
            if values.len() == 3 && values[1].len() == 2 {
                short.insert(values[0], values[1]);
            }
        }
        short.extend(SHORT);

        let table = opentype.lines().filter(|line| line.starts_with('|'));
        for line in table.skip(2) {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let &[_, _, tag, codes, _] = cells.as_slice() else {
                return Err(format!("OpenType's registry has the line {line:?}"));
            };
            let deprecated = tag.ends_with("(deprecated)");
            let tag = tag.trim_end_matches("(deprecated)");
            let tag = tag.trim_matches([' ', '\'']).to_string();
            // Behind the codes a remark can stand, which begins with a capital.
            let end = codes.find(|c: char| c.is_ascii_uppercase());
            let codes = codes[..end.unwrap_or(codes.len())].split(", ");
            let codes: Vec<&str> = codes.filter(|code| !code.is_empty()).collect();
            if !(2..=4).contains(&tag.len()) || codes.iter().any(|code| code.len() != 3) {
                return Err(format!("OpenType's registry has the line {line:?}"));
            }
            for code in codes.iter().filter(|_| !BY_SUBTAG.contains(&&*tag)) {
                let code = short.get(code).unwrap_or(code).to_string();
                registries.codes.entry(code).or_default().push(Row {
                    deprecated,
                    languages: codes.len(),
                    tag: tag.clone(),
                });
            }
            registries.tags.insert(tag);
        }
        registries.codes.values_mut().for_each(|rows| rows.sort());

        for record in iana.split("%%\n") {
            let field = |name: &str| {
                let mut fields = record.lines().filter_map(|line| line.split_once(": "));
                let field = fields.find(|field| field.0 == name)?;
                Some(field.1.to_ascii_lowercase())
            };
            let name = match field("Type").as_deref() {
                Some("language") => field("Subtag"),
                Some("grandfathered") => field("Tag"),
                _ => None,
            };
            let Some(name) = name else { continue };
            let preferred = field("Preferred-Value").map(|value| (name.clone(), value));
            registries.preferred.extend(preferred);
            let whole = field("Macrolanguage").map(|value| (name.clone(), value));
            registries.whole.extend(whole);
            registries.codes.entry(name).or_default();
        }

        for (code, tags) in BY_NAME {
            let rows = tags.iter().map(|tag| Row {
                deprecated: false,
                languages: 1,
                tag: tag.to_string(),
            });
            registries.codes.insert(code.to_string(), rows.collect());
            registries.preferred.remove(code);
            registries.whole.remove(code);
        }
        Ok(registries)
    }

    fn rows(&self, code: &str) -> &[Row] {
        self.codes.get(code).map_or(&[], Vec::as_slice)
    }

    /// The tags that the registries give a code, three at most, the best first.
    /// O(codes).
    fn tags(&self, code: &str) -> Vec<&str> {
        if let Some(preferred) = self.preferred.get(code) {
            return self.tags(preferred);
        }
        let mut found: Vec<&Row> = self.rows(code).iter().collect();
        if let Some(whole) = self.whole.get(code) {
            found.extend(self.rows(whole));
        }
        if found.is_empty() {
            let parts = self.whole.iter().filter(|(_, whole)| *whole == code);
            found.extend(parts.flat_map(|(part, _)| self.rows(part)));
            found.sort();
        }
        let mut seen = BTreeSet::new();
        let tags = found.into_iter().map(|row| row.tag.as_str());
        tags.filter(|tag| seen.insert(*tag)).take(3).collect()
    }
}

/// A name of small letters and hyphens as the number that the reader makes of
/// it. O(letters).
fn number(name: &str) -> Result<u64, String> {
    if name.len() > 12 {
        return Err(format!("{name} has no room in 64 bits"));
    }
    name.bytes().try_fold(0, |number, byte| match byte {
        b'-' => Ok(number << 5 | 27),
        b'a'..=b'z' => Ok(number << 5 | u64::from(byte & 31)),
        _ => Err(format!("{name} has more than letters and hyphens")),
    })
}

/// Generates `tables/languages.rs` from the folder of the registries.
/// O(codes²).
pub fn generate(data: &Path) -> Result<String, String> {
    let read = |name: &str| {
        let path = data.join(name);
        fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    };
    let registries = Registries::read(
        &read("languagetags.md")?,
        &read("language-subtag-registry")?,
        &read("supplementalMetadata.xml")?,
    )?;

    // Without the codes that a reader does by rule: three letters that aren't
    // listed give their own capitals, and any other code nothing.
    let mut languages = BTreeMap::new();
    for code in registries.codes.keys().filter(|code| code.len() <= 3) {
        let tags = registries.tags(code);
        let capitals = code.to_ascii_uppercase();
        let by_rule = match (code.len(), tags.as_slice()) {
            (2, tags) => tags.is_empty(),
            (_, []) => !registries.tags.contains(&capitals),
            (_, tags) => tags == [capitals],
        };
        if !by_rule {
            languages.insert(number(code)?, tags);
        }
    }
    let tags: BTreeSet<&str> = languages.values().flatten().copied().collect();
    let tags: Vec<&str> = tags.into_iter().collect();
    let mut rows = Vec::new();
    for (code, of_code) in &languages {
        let places = of_code
            .iter()
            .filter_map(|tag| tags.binary_search(tag).ok());
        let none = of_code.is_empty().then_some(tags.len());
        rows.extend(places.chain(none).map(|place| format!("({code}, {place})")));
    }

    let mut grandfathered = BTreeMap::new();
    for tag in registries.codes.keys().filter(|code| code.contains('-')) {
        let counts_as = registries.preferred.get(tag).unwrap_or(tag);
        let language = counts_as.split('-').next().unwrap_or("");
        grandfathered.insert(number(tag)?, number(language)?);
    }
    let grandfathered = grandfathered
        .iter()
        .map(|(tag, language)| format!("({tag}, {language})"));
    let grandfathered: Vec<String> = grandfathered.collect();

    let mut out = String::from(
        "// Generated by tools/ucd-gen from the registries of OpenType language system\n\
         // tags and IANA language subtags, and CLDR; do not edit. THIRD-PARTY.txt\n\
         // lists them.\n\n",
    );
    writeln!(out, "/// The tags that `LANGUAGES` names.").unwrap();
    let padded: Vec<String> = tags.iter().map(|tag| format!("*b\"{tag:<4}\"")).collect();
    trie::array(&mut out, "TAGS", "[u8; 4]", &padded);
    out.push_str(
        "/// The tags of a language as places in `TAGS`, the best first, sorted by its\n\
         /// code. A place past the end stands for no tag. Here and below a name is a\n\
         /// number, five bits for each letter and 27 for a hyphen.\n",
    );
    trie::array(&mut out, "LANGUAGES", "(u16, u16)", &rows);
    out.push_str(
        "/// The tags that BCP 47 calls grandfathered, sorted, and the language that each\n\
         /// counts as.\n",
    );
    trie::array(&mut out, "GRANDFATHERED", "(u64, u16)", &grandfathered);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPENTYPE: &str = "\
Tags like 'dflt':

| Language system | Language system tag | Corresponding ISO 639 IDs |
| --- | --- | --- |
| Two and another | 'TWO ' | two, one |
| Old | 'AAA ' (deprecated) | one |
| One | ONE0 | one |
| B | 'BBB ' | par |
| A | 'ABB ' | par, tra |
| Remark | 'REM ' | remSee also 'ONE0' |
| Polytonic | 'PGR ' | one |
| Moroccan | 'NOR ' |  |
| Twi | 'TWI ' | twi |
";
    const IANA: &str = "\
File-Date: 2026-11-30
%%
Type: language
Subtag: on
%%
Type: language
Subtag: old
Preferred-Value: par
%%
Type: language
Subtag: par
Macrolanguage: who
%%
Type: language
Subtag: tra
Macrolanguage: who
%%
Type: language
Subtag: sub
Macrolanguage: on
%%
Type: extlang
Subtag: sub
Preferred-Value: par
%%
Type: grandfathered
Tag: i-Lux
Preferred-Value: tra
";
    const CLDR: &str = "\
<languageAlias type=\"one\" replacement=\"on\" reason=\"overlong\"/> <!-- One -->
<languageAlias type=\"two\" replacement=\"on\" reason=\"macrolanguage\"/>
<languageAlias type=\"par\" replacement=\"who_AF\" reason=\"overlong\"/>
<languageAlias type=\"twi\" replacement=\"ak\" reason=\"overlong\"/>
";

    #[test]
    fn a_code_has_the_tags_that_the_registries_lead_to() {
        let registries = Registries::read(OPENTYPE, IANA, CLDR).unwrap();
        for (code, tags) in [
            // The row of fewer codes comes first, a deprecated one last, and
            // the one that belongs to a variant never.
            ("on", vec!["ONE0", "TWO", "AAA"]),
            ("one", vec![]),
            ("two", vec!["TWO"]),
            ("rem", vec!["REM"]),
            ("par", vec!["BBB", "ABB"]),
            ("old", vec!["BBB", "ABB"]),
            // A macrolanguage lends its tags, or takes those of its parts.
            ("sub", vec!["ONE0", "TWO", "AAA"]),
            ("who", vec!["BBB", "ABB"]),
            ("ary", vec!["MOR", "ARA"]),
            // The form of two letters is IANA's, not the alias of CLDR.
            ("tw", vec!["TWI"]),
            ("ak", vec![]),
        ] {
            assert_eq!(registries.tags(code), tags, "{code}");
        }
        assert!(registries.tags.contains("NOR") && registries.tags.contains("PGR"));
        assert_eq!(registries.preferred["i-lux"], "tra");
    }

    #[test]
    fn a_changed_registry_is_an_error() {
        let read = |opentype: &str| Registries::read(opentype, IANA, CLDR).is_err();
        for (from, to) in [
            ("two, one", "two one"),
            ("| Old ", "| Old | "),
            ("ONE0", ""),
        ] {
            assert!(read(&OPENTYPE.replacen(from, to, 1)), "{to:?}");
        }
        assert_eq!(number("i-a"), Ok(9 << 10 | 27 << 5 | 1));
        assert!(number("a1").is_err() && number("abcdefghijklm").is_err());
    }
}
