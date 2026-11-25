//! Readers for the Unicode Character Database's file formats (UAX #44):
//! semicolon-separated fields after a code point or range, `#` comments,
//! and `# @missing:` lines that give the default of unlisted code points.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Code points, U+0000 to U+10FFFF.
pub const CODE_POINTS: usize = 0x11_0000;

/// One data line: a code point range and the fields after it, trimmed.
#[derive(Debug, PartialEq, Eq)]
pub struct Line<'a> {
    pub first: u32,
    pub last: u32,
    pub fields: Vec<&'a str>,
}

/// Parses `XXXX` or `XXXX..YYYY`. O(digits).
pub fn range(text: &str) -> Result<(u32, u32), String> {
    let (first, last) = match text.split_once("..") {
        Some((first, last)) => (first, last),
        None => (text, text),
    };
    let first = code_point(first)?;
    let last = code_point(last)?;
    if first > last {
        return Err(format!("range {text} is reversed"));
    }
    Ok((first, last))
}

/// Parses one hexadecimal code point. O(digits).
pub fn code_point(text: &str) -> Result<u32, String> {
    let value =
        u32::from_str_radix(text.trim(), 16).map_err(|_| format!("bad code point {text:?}"))?;
    if value as usize >= CODE_POINTS {
        return Err(format!("code point {text} is beyond U+10FFFF"));
    }
    Ok(value)
}

/// Parses a space-separated sequence of code points. O(digits).
pub fn sequence(text: &str) -> Result<Vec<u32>, String> {
    text.split_whitespace().map(code_point).collect()
}

/// Parses one line's range and fields. O(line length).
fn line(text: &str) -> Result<Line<'_>, String> {
    let mut fields = text.split(';').map(str::trim);
    let (first, last) = range(fields.next().unwrap_or(""))?;
    Ok(Line {
        first,
        last,
        fields: fields.collect(),
    })
}

/// The data lines of a file, without comments. O(file length).
pub fn lines(text: &str) -> Result<Vec<Line<'_>>, String> {
    let mut out = Vec::new();
    for (number, raw) in text.lines().enumerate() {
        let data = raw.split('#').next().unwrap_or("").trim();
        if data.is_empty() {
            continue;
        }
        out.push(line(data).map_err(|error| format!("line {}: {error}", number + 1))?);
    }
    Ok(out)
}

/// The `# @missing:` lines of a file, in file order, so that a later, more
/// specific default overrides an earlier one. O(file length).
pub fn missing(text: &str) -> Result<Vec<Line<'_>>, String> {
    let mut out = Vec::new();
    for (number, raw) in text.lines().enumerate() {
        let comment = raw.trim_start().strip_prefix('#').unwrap_or("");
        let Some(rest) = comment.trim_start().strip_prefix("@missing:") else {
            continue;
        };
        out.push(line(rest.trim()).map_err(|error| format!("line {}: {error}", number + 1))?);
    }
    Ok(out)
}

/// One record of `UnicodeData.txt`, with `First>`/`Last>` ranges expanded
/// by the reader.
pub struct Datum<'a> {
    pub first: u32,
    pub last: u32,
    pub general_category: &'a str,
    pub combining_class: u8,
    /// The decomposition field: an optional `<tag>` and code points.
    pub decomposition: &'a str,
    pub uppercase: &'a str,
    pub lowercase: &'a str,
    pub titlecase: &'a str,
}

/// Parses `UnicodeData.txt`. O(file length).
pub fn unicode_data(text: &str) -> Result<Vec<Datum<'_>>, String> {
    let mut out: Vec<Datum> = Vec::new();
    let mut open: Option<u32> = None;
    for (number, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let at = |error: String| format!("UnicodeData.txt line {}: {error}", number + 1);
        let fields: Vec<&str> = raw.split(';').collect();
        if fields.len() != 15 {
            return Err(at(format!("{} fields", fields.len())));
        }
        let point = code_point(fields[0]).map_err(at)?;
        let name = fields[1];
        let first = match open.take() {
            Some(first) if name.ends_with(", Last>") => first,
            Some(_) => return Err(at("a range's First has no Last".into())),
            None if name.ends_with(", First>") => {
                open = Some(point);
                continue;
            }
            None => point,
        };
        out.push(Datum {
            first,
            last: point,
            general_category: fields[2],
            combining_class: fields[3]
                .parse()
                .map_err(|_| at("bad combining class".into()))?,
            decomposition: fields[5],
            uppercase: fields[12],
            lowercase: fields[13],
            titlecase: fields[14],
        });
    }
    Ok(out)
}

/// A property's values from `PropertyValueAliases.txt`, in file order, each
/// with all its aliases (the short name first).
pub struct Values {
    pub names: Vec<Vec<String>>,
    by_alias: HashMap<String, usize>,
}

impl Values {
    /// The index of the value with this alias, compared loosely as UAX #44
    /// LM3 asks: ignoring case, spaces, hyphens, and underscores. O(alias).
    pub fn find(&self, alias: &str) -> Option<usize> {
        self.by_alias.get(&loose(alias)).copied()
    }
}

/// An alias under UAX #44 LM3. O(alias).
fn loose(alias: &str) -> String {
    alias
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_'))
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Parses `PropertyValueAliases.txt` into each property's values, keyed by
/// the property's short name. O(file length).
pub fn value_aliases(text: &str) -> HashMap<String, Values> {
    let mut out: HashMap<String, Values> = HashMap::new();
    for raw in text.lines() {
        let data = raw.split('#').next().unwrap_or("").trim();
        if data.is_empty() {
            continue;
        }
        // An empty field, as after a trailing `;`, is no alias.
        let mut fields: Vec<&str> = data
            .split(';')
            .map(str::trim)
            .filter(|field| !field.is_empty())
            .collect();
        let property = fields.remove(0);
        if property == "ccc" {
            // `ccc; 0; NR; Not_Reordered`: the number is the value.
            fields.remove(0);
        }
        let values = out.entry(property.to_string()).or_insert_with(|| Values {
            names: Vec::new(),
            by_alias: HashMap::new(),
        });
        let index = values.names.len();
        for alias in &fields {
            values.by_alias.insert(loose(alias), index);
        }
        values
            .names
            .push(fields.iter().map(|alias| alias.to_string()).collect());
    }
    out
}

/// The directory of fetched UCD files.
pub struct Ucd {
    dir: PathBuf,
    pub aliases: HashMap<String, Values>,
}

impl Ucd {
    /// Opens the UCD in `dir` and reads its value aliases. O(aliases file).
    pub fn open(dir: &Path) -> Result<Ucd, String> {
        let mut ucd = Ucd {
            dir: dir.to_path_buf(),
            aliases: HashMap::new(),
        };
        ucd.aliases = value_aliases(&ucd.read("PropertyValueAliases.txt")?);
        Ok(ucd)
    }

    /// Reads one file of the UCD, by its path under `ucd/`. O(file length).
    pub fn read(&self, name: &str) -> Result<String, String> {
        let path = self.dir.join(name);
        fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    }

    /// The values of property `property` (its short name).
    pub fn values(&self, property: &str) -> Result<&Values, String> {
        self.aliases
            .get(property)
            .ok_or_else(|| format!("PropertyValueAliases.txt has no property {property}"))
    }

    /// An enumerated property, as value indices into `values(property)` for
    /// every code point: each `@missing` default in order, then each line
    /// whose field `selector.0` is `selector.1` (when given), taking the
    /// value from field `field`. O(code points + file length).
    pub fn enumerated(
        &self,
        file: &str,
        property: &str,
        selector: Option<(usize, &str)>,
        field: usize,
    ) -> Result<Vec<u16>, String> {
        let text = self.read(file)?;
        let values = self.values(property)?;
        let mut out = vec![u16::MAX; CODE_POINTS];
        let selected = |line: &Line| match selector {
            Some((at, name)) => line.fields.get(at) == Some(&name),
            None => true,
        };
        let mut apply = |line: &Line| -> Result<(), String> {
            let name = line.fields.get(field).copied().unwrap_or("");
            let index = values
                .find(name)
                .ok_or_else(|| format!("{file}: unknown {property} value {name:?}"))?;
            out[line.first as usize..=line.last as usize].fill(index as u16);
            Ok(())
        };
        for line in missing(&text)?.iter().filter(|line| selected(line)) {
            apply(line)?;
        }
        for line in lines(&text)?.iter().filter(|line| selected(line)) {
            apply(line)?;
        }
        if let Some(point) = out.iter().position(|&value| value == u16::MAX) {
            return Err(format!("{file}: no {property} value for U+{point:04X}"));
        }
        Ok(out)
    }

    /// A binary property: the code points of the lines whose first field is
    /// `name`. O(code points + file length).
    pub fn binary(&self, file: &str, name: &str) -> Result<Vec<bool>, String> {
        let text = self.read(file)?;
        let mut out = vec![false; CODE_POINTS];
        let mut found = false;
        for line in lines(&text)? {
            if line.fields.first() == Some(&name) && line.fields.len() == 1 {
                out[line.first as usize..=line.last as usize].fill(true);
                found = true;
            }
        }
        if !found {
            return Err(format!("{file} lists no {name}"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_skip_comments_and_split_fields() {
        let text = "# header\n\n0041..005A ; Lu # comment\n00AA;Lo;extra\n";
        let parsed = lines(text).unwrap();
        assert_eq!(
            parsed,
            vec![
                Line {
                    first: 0x41,
                    last: 0x5A,
                    fields: vec!["Lu"]
                },
                Line {
                    first: 0xAA,
                    last: 0xAA,
                    fields: vec!["Lo", "extra"]
                },
            ]
        );
    }

    #[test]
    fn missing_lines_keep_file_order() {
        let text = "# @missing: 0000..10FFFF; Left_To_Right\n# text\n#  @missing: 0590..05FF; R\n";
        let parsed = missing(text).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!((parsed[0].first, parsed[0].last), (0, 0x10FFFF));
        assert_eq!(parsed[0].fields, vec!["Left_To_Right"]);
        assert_eq!((parsed[1].first, parsed[1].last), (0x590, 0x5FF));
    }

    #[test]
    fn ranges_reject_bad_input() {
        assert_eq!(range("0041..0043"), Ok((0x41, 0x43)));
        assert!(range("0043..0041").is_err());
        assert!(range("110000").is_err());
        assert!(range("00G1").is_err());
        assert_eq!(sequence("0041 0301"), Ok(vec![0x41, 0x301]));
        assert_eq!(sequence(""), Ok(vec![]));
    }

    #[test]
    fn unicode_data_expands_ranges() {
        let text = "0041;LATIN CAPITAL LETTER A;Lu;0;L;;;;;N;;;;0061;\n\
                    AC00;<Hangul Syllable, First>;Lo;0;L;;;;;N;;;;;\n\
                    D7A3;<Hangul Syllable, Last>;Lo;0;L;;;;;N;;;;;\n";
        let data = unicode_data(text).unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(
            (data[0].first, data[0].last, data[0].general_category),
            (0x41, 0x41, "Lu")
        );
        assert_eq!(data[0].lowercase, "0061");
        assert_eq!((data[1].first, data[1].last), (0xAC00, 0xD7A3));
        assert!(unicode_data("0041;A;Lu;0;L;;;;;N;;;;\n").is_err());
    }

    #[test]
    fn value_aliases_match_loosely() {
        let text = "gc ; Lu ; Uppercase_Letter\nccc; 230; A ; Above\nsc ; Latn ; Latin\ngc ; Zs ; Space_Separator ;\n";
        let aliases = value_aliases(text);
        let gc = &aliases["gc"];
        assert_eq!(gc.find("Lu"), Some(0));
        assert_eq!(gc.find("uppercase letter"), Some(0));
        assert_eq!(gc.find("Ll"), None);
        assert_eq!(gc.find("Zs"), Some(1));
        assert_eq!(gc.find(""), None);
        assert_eq!(aliases["ccc"].names[0], vec!["A", "Above"]);
        assert_eq!(aliases["sc"].find("LATIN"), Some(0));
    }
}
