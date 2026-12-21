//! OpenType script and language system tags for a run's script and BCP 47
//! language, as HarfBuzz's `hb-ot-tag.cc` maps them (`docs/design.md`,
//! Shaping), through the table `tools/ucd-gen/` generates from
//! `hb-ot-tag-table.hh`. Private-use subtags `-x-hbsc-<tag>` and
//! `-x-hbot-<tag>` name a script or language tag directly, as in HarfBuzz.

use crate::tables::Tag;
use crate::unicode::props::{self, Script};

#[rustfmt::skip]
#[path = "tables/language.rs"]
mod data;

/// The most script and language tags a run tries, as HarfBuzz's
/// `HB_OT_MAX_TAGS_PER_SCRIPT` and `HB_OT_MAX_TAGS_PER_LANGUAGE`.
pub const MAX_TAGS: usize = 3;

/// The default script and language system tags.
pub const DFLT: Tag = Tag(*b"DFLT");
pub const DFLT_LANGUAGE: Tag = Tag(*b"dflt");
pub const LATN: Tag = Tag(*b"latn");

/// A rule for a language of several subtags, of the generated table.
pub enum Complex {
    /// A variant subtag anywhere after the first subtag, in a tag of at
    /// least 7 characters.
    Subtag(&'static str),
    /// The first letter, then exactly this rest.
    Exact(u8, &'static str),
    /// The first letter, then this prefix, then this subtag anywhere.
    Prefixed(u8, &'static str, &'static str),
    /// The first letter, then this spec ending the tag or a subtag.
    Lang(u8, &'static str),
}

/// The script and language tags a run tries, most preferred first, at
/// most [`MAX_TAGS`] of each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tags {
    pub scripts: Vec<Tag>,
    pub languages: Vec<Tag>,
}

/// The tags of `script` and `language`, a BCP 47 tag or empty for none.
/// O(language length × complex rules).
pub fn tags(script: Script, language: &str) -> Tags {
    let language = canonical(language);
    let mut tags = Tags::default();
    let mut needs_script = true;
    if !language.is_empty() {
        let (limit, private) = private_use(&language);
        let script_tag = private.and_then(|p| private_tag(p, "-hbsc", false));
        let language_tag = private.and_then(|p| private_tag(p, "-hbot", true));
        if let Some(tag) = script_tag {
            tags.scripts.push(tag);
            needs_script = false;
        }
        match language_tag {
            Some(tag) => tags.languages.push(tag),
            None => tags.languages = language_tags(&language, limit),
        }
    }
    if needs_script {
        tags.scripts = script_tags(script);
    }
    tags
}

/// `language` as HarfBuzz stores a language: lowercase, `_` read as `-`,
/// cut at the first other character that is not a letter, digit, or `-`.
/// O(length).
pub fn canonical(language: &str) -> String {
    language
        .bytes()
        .map(|b| {
            if b == b'_' {
                b'-'
            } else {
                b.to_ascii_lowercase()
            }
        })
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'-')
        .map(char::from)
        .collect()
}

/// The end of the part of `language` before a private-use `x` subtag (its
/// start for a tag that starts with `x-`, which names no language), and
/// the private-use part, from its `x-`. O(length).
fn private_use(language: &str) -> (usize, Option<&str>) {
    let bytes = language.as_bytes();
    if bytes.starts_with(b"x-") {
        return (0, Some(language));
    }
    let mut limit = None;
    for s in 1..bytes.len().saturating_sub(1) {
        if bytes[s - 1] == b'-' && bytes[s + 1] == b'-' {
            if bytes[s] == b'x' {
                return (limit.unwrap_or(s - 1), Some(&language[s..]));
            }
            limit.get_or_insert(s - 1);
        }
    }
    (limit.unwrap_or(language.len()), None)
}

/// The tag a private-use subtag `prefix-<tag>` names: four letters or
/// digits, padded with spaces, or eight hex digits, upper-cased for a
/// language and lower-cased for a script. O(length).
fn private_tag(private: &str, prefix: &str, upper: bool) -> Option<Tag> {
    let at = private.find(prefix)? + prefix.len();
    let rest = &private.as_bytes()[at..];
    let mut tag = [b' '; 4];
    if rest.first() == Some(&b'-') {
        let hex = rest.get(1..9)?;
        if !hex.iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        let text = std::str::from_utf8(hex).ok()?;
        tag = u32::from_str_radix(text, 16).ok()?.to_be_bytes();
    } else {
        let count = rest
            .iter()
            .take(4)
            .take_while(|b| b.is_ascii_alphanumeric())
            .count();
        if count == 0 {
            return None;
        }
        for (slot, &b) in tag.iter_mut().zip(&rest[..count]) {
            *slot = if upper {
                b.to_ascii_uppercase()
            } else {
                b.to_ascii_lowercase()
            };
        }
    }
    // A tag spelling `DFLT` in any case is flipped in case, as HarfBuzz
    // does, so it never names the default script.
    if u32::from_be_bytes(tag) & 0xDFDF_DFDF == u32::from_be_bytes(*b"DFLT") {
        tag = (u32::from_be_bytes(tag) ^ !0xDFDF_DFDFu32).to_be_bytes();
    }
    Some(Tag(tag))
}

/// The script tags of `script`: the `xxx3` and `xxx2` tags of the Indic
/// scripts and Myanmar, then the original tag. O(1).
pub fn script_tags(script: Script) -> Vec<Tag> {
    let new = match script {
        Script::Bengali => Some(*b"bng2"),
        Script::Devanagari => Some(*b"dev2"),
        Script::Gujarati => Some(*b"gjr2"),
        Script::Gurmukhi => Some(*b"gur2"),
        Script::Kannada => Some(*b"knd2"),
        Script::Malayalam => Some(*b"mlm2"),
        Script::Oriya => Some(*b"ory2"),
        Script::Tamil => Some(*b"tml2"),
        Script::Telugu => Some(*b"tel2"),
        Script::Myanmar => Some(*b"mym2"),
        _ => None,
    };
    let mut tags = Vec::with_capacity(MAX_TAGS);
    if let Some(new) = new {
        // Myanmar has no `mym3`.
        if script != Script::Myanmar {
            tags.push(Tag([new[0], new[1], new[2], b'3']));
        }
        tags.push(Tag(new));
    }
    tags.push(old_script_tag(script));
    tags
}

/// The original script tag: the ISO 15924 code with a lower-case first
/// letter, with HarfBuzz's exceptions. O(1).
fn old_script_tag(script: Script) -> Tag {
    match script {
        Script::Hiragana | Script::Katakana => Tag(*b"kana"),
        Script::Lao => Tag(*b"lao "),
        Script::Yi => Tag(*b"yi  "),
        Script::Nko => Tag(*b"nko "),
        Script::Vai => Tag(*b"vai "),
        _ => {
            let mut code = props::script_code(script);
            code[0] = code[0].to_ascii_lowercase();
            Tag(code)
        }
    }
}

/// Whether `subtag` occurs in `text[from..limit]` and ends there or before
/// a character that is not a letter or digit. O(length × subtag).
fn subtag_matches(text: &str, from: usize, limit: usize, subtag: &str) -> bool {
    if limit.saturating_sub(from) < subtag.len() {
        return false;
    }
    let bytes = text.as_bytes();
    let mut at = from;
    while let Some(found) = text[at..].find(subtag) {
        let start = at + found;
        if start >= limit {
            return false;
        }
        let end = start + subtag.len();
        if !bytes.get(end).is_some_and(u8::is_ascii_alphanumeric) {
            return true;
        }
        at = end;
    }
    false
}

/// Whether `text[from..]` starts with `spec` followed by its end or `-`,
/// within `limit`. O(spec).
fn lang_matches(text: &str, from: usize, limit: usize, spec: &str) -> bool {
    limit.saturating_sub(from) >= spec.len()
        && text[from..].starts_with(spec)
        && matches!(text.as_bytes().get(from + spec.len()), None | Some(b'-'))
}

/// The tags of the rules for several subtags, if one matches. O(rules ×
/// length).
fn complex_tags(language: &str, limit: usize) -> Option<&'static [Tag]> {
    let bytes = language.as_bytes();
    let dash = language.find('-');
    let subtags_apply = limit >= 7 && dash.is_some_and(|p| p < limit && limit - p >= 5);
    let first = *bytes.first()?;
    for (rule, tags) in &data::COMPLEX {
        let matched = match *rule {
            Complex::Subtag(subtag) => {
                subtags_apply && subtag_matches(language, dash.unwrap_or(0), limit, subtag)
            }
            Complex::Exact(letter, rest) => letter == first && &language[1..] == rest,
            Complex::Prefixed(letter, prefix, subtag) => {
                letter == first
                    && language[1..].starts_with(prefix)
                    && subtag_matches(language, 0, limit, subtag)
            }
            Complex::Lang(letter, spec) => {
                letter == first && lang_matches(language, 1, limit, spec)
            }
        };
        if matched {
            return Some(tags);
        }
    }
    None
}

/// The language system tags of `language` before `limit`, as
/// `hb_ot_tags_from_language`. O(length × complex rules + log table).
fn language_tags(language: &str, limit: usize) -> Vec<Tag> {
    if let Some(tags) = complex_tags(language, limit) {
        return tags.iter().take(MAX_TAGS).copied().collect();
    }
    let s = language.find('-');
    let mut start = 0;
    // An extended language subtag of three letters stands for the
    // language.
    if let Some(s) = s.filter(|_| limit >= 6) {
        let rest = &language[s + 1..];
        let extlang = rest.find('-').map_or(rest, |end| &rest[..end]);
        if extlang.len() == 3 && extlang.as_bytes()[0].is_ascii_alphabetic() {
            start = s + 1;
        }
    }
    let end = language[start..]
        .find('-')
        .map_or(limit.max(start), |dash| start + dash);
    let first = &language.as_bytes()[start..end];
    match first.len() {
        2 => {
            let code = [first[0], first[1]];
            let start = data::TWO.partition_point(|(c, _)| *c < code);
            let tags: Vec<Tag> = data::TWO[start..]
                .iter()
                .take_while(|(c, _)| *c == code)
                .take(MAX_TAGS)
                .map(|&(_, tag)| tag)
                .collect();
            if !tags.is_empty() {
                return tags;
            }
        }
        3 => {
            let code = [first[0], first[1], first[2]];
            if let Ok(i) = data::THREE.binary_search_by_key(&code, |&(c, _)| c) {
                return vec![data::THREE[i].1];
            }
            if let Ok(i) = data::THREE_MULTI.binary_search_by_key(&code, |&(c, _)| c) {
                return data::THREE_MULTI[i]
                    .1
                    .iter()
                    .take(MAX_TAGS)
                    .copied()
                    .collect();
            }
            if data::BLOCKED.binary_search(&code).is_ok() {
                return Vec::new();
            }
            return vec![upper_three(code)];
        }
        _ => {}
    }
    let s = s.unwrap_or(language.len());
    if s == 3 {
        let b = language.as_bytes();
        return vec![upper_three([b[0], b[1], b[2]])];
    }
    Vec::new()
}

/// A three-letter subtag as an ISO 639-3 language tag: upper-cased with a
/// trailing space, as HarfBuzz forms it.
fn upper_three(code: [u8; 3]) -> Tag {
    Tag([code[0] & !0x20, code[1] & !0x20, code[2] & !0x20, b' '])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn languages(language: &str) -> Vec<Tag> {
        tags(Script::Latin, language).languages
    }

    #[test]
    fn scripts_map_to_their_tags_in_preference_order() {
        assert_eq!(script_tags(Script::Latin), [Tag(*b"latn")]);
        assert_eq!(
            script_tags(Script::Devanagari),
            [Tag(*b"dev3"), Tag(*b"dev2"), Tag(*b"deva")]
        );
        assert_eq!(script_tags(Script::Myanmar), [Tag(*b"mym2"), Tag(*b"mymr")]);
        assert_eq!(script_tags(Script::Hiragana), [Tag(*b"kana")]);
        assert_eq!(script_tags(Script::Lao), [Tag(*b"lao ")]);
        assert_eq!(script_tags(Script::Hangul), [Tag(*b"hang")]);
    }

    #[test]
    fn languages_map_through_the_table() {
        assert_eq!(languages("en"), [Tag(*b"ENG ")]);
        assert_eq!(languages("EN_us"), [Tag(*b"ENG ")]);
        assert_eq!(languages("tr"), [Tag(*b"TRK ")]);
        // Two-letter subtags with several tags keep them in order.
        assert_eq!(languages("bi"), [Tag(*b"BIS "), Tag(*b"CPP ")]);
        // Three-letter subtags: the table, the blocked list, or upper case.
        assert_eq!(languages("aae"), [Tag(*b"SQI ")]);
        assert_eq!(languages("aba"), []);
        assert_eq!(languages("qqq"), [Tag(*b"QQQ ")]);
        // An extended language subtag stands for the language.
        assert_eq!(languages("zh-yue"), languages("yue"));
        // Rules of several subtags come first.
        assert_eq!(languages("zh-hk"), [Tag(*b"ZHH ")]);
        assert_eq!(languages("zh-Hant-HK"), [Tag(*b"ZHH ")]);
        assert_eq!(languages("el-polyton"), [Tag(*b"PGR ")]);
        assert_eq!(languages("art-lojban"), [Tag(*b"JBO ")]);
        assert_eq!(languages(""), []);
    }

    #[test]
    fn private_use_subtags_name_tags_directly() {
        let t = tags(Script::Latin, "en-x-hbotABCD");
        assert_eq!(t.languages, [Tag(*b"ABCD")]);
        assert_eq!(t.scripts, [Tag(*b"latn")]);
        let t = tags(Script::Latin, "x-hbscmath-hbot-414e5a20");
        assert_eq!(t.scripts, [Tag(*b"math")]);
        assert_eq!(t.languages, [Tag(*b"ANZ ")]);
        // Language subtags after `x` are private use, not languages.
        assert_eq!(languages("fa-x-hbotfar"), [Tag(*b"FAR ")]);
        assert_eq!(languages("x-tur"), []);
        assert_eq!(languages("x-en-fonipa"), []);
        // A tag spelling DFLT has its case flipped.
        assert_eq!(tags(Script::Latin, "x-hbscdflt").scripts, [Tag(*b"DFLT")]);
    }
}
