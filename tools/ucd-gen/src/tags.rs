//! `src/shape/tables/language.rs`: the BCP 47 to OpenType language
//! system tag table, from HarfBuzz's generated `src/hb-ot-tag-table.hh`
//! (`docs/design.md`, Shaping): its two- and three-letter subtag arrays, the
//! three-letter subtags it refuses to upper-case into tags, and the rules of
//! `hb_ot_tags_from_complex_language`, read from the C source's regular
//! shape into data in the order HarfBuzz tests them.

use std::fmt::Write;

/// The tags `HB_TAG('a','b','c','d')` spells, in order, in `text`.
/// O(text length).
fn hb_tags(text: &str) -> Result<Vec<[u8; 4]>, String> {
    let mut tags = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("HB_TAG(") {
        let after = &rest[start + 7..];
        let end = after.find(')').ok_or("an unclosed HB_TAG")?;
        let mut tag = [0u8; 4];
        let parts: Vec<&str> = after[..end].split(',').collect();
        if parts.len() != 4 {
            return Err(format!("HB_TAG({}) has no four characters", &after[..end]));
        }
        for (slot, part) in tag.iter_mut().zip(&parts) {
            let part = part.trim();
            let inner = part
                .strip_prefix('\'')
                .and_then(|p| p.strip_suffix('\''))
                .filter(|inner| inner.len() == 1)
                .ok_or_else(|| format!("HB_TAG character {part}"))?;
            *slot = inner.as_bytes()[0];
        }
        tags.push(tag);
        rest = &after[end..];
    }
    Ok(tags)
}

/// The lines of the C array `name`, between its opening line and `};`.
/// O(text length).
fn array<'a>(text: &'a str, name: &str) -> Result<Vec<&'a str>, String> {
    let start = text
        .find(&format!("{name}[] = {{"))
        .ok_or_else(|| format!("hb-ot-tag-table.hh has no {name}"))?;
    let body = &text[start..];
    let end = body
        .find("\n};")
        .ok_or_else(|| format!("{name} is unclosed"))?;
    Ok(body[..end].lines().skip(1).collect())
}

/// The quoted strings of `line`, in order. O(line).
fn strings(line: &str) -> Vec<&str> {
    line.split('"').skip(1).step_by(2).collect()
}

/// A rule of `hb_ot_tags_from_complex_language`, as the generated table
/// writes it.
struct Rule {
    /// `Subtag`, `Exact`, `Prefixed`, or `Lang`, the variants of
    /// `super::Complex`.
    kind: &'static str,
    /// The language's first character; 0 for the subtag rules tested
    /// before it.
    first: u8,
    strings: Vec<String>,
    tags: Vec<[u8; 4]>,
}

/// The rules of the complex-language function, in source order.
/// O(function length).
fn complex(text: &str) -> Result<Vec<Rule>, String> {
    let start = text
        .find("hb_ot_tags_from_complex_language (const char")
        .ok_or("hb-ot-tag-table.hh has no hb_ot_tags_from_complex_language")?;
    let body = &text[start..];
    let end = body
        .find("return false;\n}")
        .ok_or("hb_ot_tags_from_complex_language does not end as expected")?;
    let lines: Vec<&str> = body[..end].lines().collect();
    let mut rules = Vec::new();
    let mut first = 0u8;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if let Some(case) = line.strip_prefix("case '") {
            first = case.as_bytes()[0];
            continue;
        }
        let condition = if line.starts_with("if (0 == strncmp") {
            let next = lines.get(i).ok_or("a strncmp condition ends the source")?;
            i += 1;
            if !next.trim().starts_with("&& subtag_matches (lang_str") {
                return Err(format!("unexpected strncmp continuation {next:?}"));
            }
            let mut parts = strings(line);
            parts.extend(strings(next));
            ("Prefixed", parts)
        } else if line.starts_with("if (0 == strcmp") {
            ("Exact", strings(line))
        } else if line.starts_with("if (lang_matches (&lang_str[1]") {
            ("Lang", strings(line))
        } else if line.starts_with("if (subtag_matches (p, limit") {
            ("Subtag", strings(line))
        } else if line.starts_with("if (")
            && !line.starts_with("if (limit - lang_str >= 7)")
            && !line.starts_with("if (!p || p >= limit || limit - p < 5)")
        {
            return Err(format!("an unknown rule condition {line:?}"));
        } else {
            continue;
        };
        let (kind, strings) = condition;
        if (kind == "Subtag") != (first == 0) {
            return Err(format!("a {kind} rule under case {first}"));
        }
        let mut tags = Vec::new();
        loop {
            let line = lines.get(i).ok_or("a rule runs past the function")?;
            i += 1;
            if line.trim() == "return true;" {
                break;
            }
            // Only the assigned tags and the possible_tags rows, not
            // the comments beside them.
            let code = line.split("/*").next().unwrap_or("");
            tags.extend(hb_tags(code)?);
        }
        if tags.is_empty() {
            return Err("a rule assigns no tag".into());
        }
        rules.push(Rule {
            kind,
            first,
            strings: strings.into_iter().map(str::to_string).collect(),
            tags,
        });
    }
    Ok(rules)
}

/// `tag` as a Rust `Tag` expression.
fn tag(tag: &[u8; 4]) -> String {
    format!("Tag(*b\"{}\")", String::from_utf8_lossy(tag))
}

/// Generates `src/shape/tables/language.rs` from `table`, the text
/// of `hb-ot-tag-table.hh`. O(table length).
pub fn generate(table: &str) -> Result<String, String> {
    let mut out = String::from(
        "// Generated by tools/ucd-gen from HarfBuzz's src/hb-ot-tag-table.hh; do not edit.\n\
         // The table is under HarfBuzz's MIT license (THIRD-PARTY.txt).\n\n\
         use super::{Complex, Tag};\n\n",
    );

    let mut two: Vec<([u8; 4], [u8; 4])> = Vec::new();
    for line in array(table, "ot_languages2")? {
        if let [language, ot] = hb_tags(line.split("/*").next().unwrap_or(""))?[..] {
            two.push((language, ot));
        }
    }
    out.push_str(
        "/// ISO 639-1 subtags and their OpenType language system tags, sorted\n\
         /// by subtag; a subtag with several tags lists them in HarfBuzz's\n\
         /// order.\n",
    );
    writeln!(
        out,
        "pub(super) static TWO: [([u8; 2], Tag); {}] = [",
        two.len()
    )
    .unwrap();
    for (language, ot) in &two {
        writeln!(
            out,
            "    (*b\"{}\", {}),",
            String::from_utf8_lossy(&language[..2]),
            tag(ot)
        )
        .unwrap();
    }
    out.push_str("];\n\n");

    let three_letters = |language: &[u8; 4]| String::from_utf8_lossy(&language[..3]).into_owned();
    let mut three = Vec::new();
    for line in array(table, "ot_languages3")? {
        if let [language, ot] = hb_tags(line.split("/*").next().unwrap_or(""))?[..] {
            three.push((language, ot));
        }
    }
    out.push_str("/// ISO 639-3 subtags with one OpenType tag, sorted by subtag.\n");
    writeln!(
        out,
        "pub(super) static THREE: [([u8; 3], Tag); {}] = [",
        three.len()
    )
    .unwrap();
    for (language, ot) in &three {
        writeln!(out, "    (*b\"{}\", {}),", three_letters(language), tag(ot)).unwrap();
    }
    out.push_str("];\n\n");

    let values: Vec<[u8; 4]> = array(table, "ot_languages3_multi_values")?
        .iter()
        .map(|line| hb_tags(line.split("/*").next().unwrap_or("")))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect();
    let mut multi = Vec::new();
    for line in array(table, "ot_languages3_multi")? {
        let code = line.split("/*").next().unwrap_or("");
        let Some([language]) = hb_tags(code)?.get(..1).map(|t| [t[0]]) else {
            continue;
        };
        let numbers: Vec<usize> = code
            .rsplit("),")
            .next()
            .unwrap_or("")
            .split(',')
            .filter_map(|part| part.trim().trim_end_matches('}').trim().parse().ok())
            .collect();
        let [offset, count] = numbers[..] else {
            return Err(format!("ot_languages3_multi row {line:?}"));
        };
        let tags = values
            .get(offset..offset + count)
            .ok_or("an ot_languages3_multi range past its values")?;
        multi.push((language, tags.to_vec()));
    }
    out.push_str("/// ISO 639-3 subtags with several OpenType tags, sorted by subtag.\n");
    writeln!(
        out,
        "pub(super) static THREE_MULTI: [([u8; 3], &[Tag]); {}] = [",
        multi.len()
    )
    .unwrap();
    for (language, tags) in &multi {
        let tags: Vec<String> = tags.iter().map(tag).collect();
        writeln!(
            out,
            "    (*b\"{}\", &[{}]),",
            three_letters(language),
            tags.join(", ")
        )
        .unwrap();
    }
    out.push_str("];\n\n");

    let blocked: Vec<[u8; 4]> = array(table, "ot_languages3_blocked")?
        .iter()
        .map(|line| hb_tags(line.split("/*").next().unwrap_or("")))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect();
    out.push_str("/// ISO 639-3 subtags that are not the OpenType tag they spell, sorted.\n");
    writeln!(
        out,
        "pub(super) static BLOCKED: [[u8; 3]; {}] = [",
        blocked.len()
    )
    .unwrap();
    for language in &blocked {
        writeln!(out, "    *b\"{}\",", three_letters(language)).unwrap();
    }
    out.push_str("];\n\n");

    let rules = complex(table)?;
    out.push_str(
        "/// The rules for tags of several subtags, in the order HarfBuzz tests\n\
         /// them: the subtag rules first, then those of the first letter.\n",
    );
    writeln!(
        out,
        "pub(super) static COMPLEX: [(Complex, &[Tag]); {}] = [",
        rules.len()
    )
    .unwrap();
    for rule in &rules {
        let quoted: Vec<String> = rule.strings.iter().map(|s| format!("{s:?}")).collect();
        let condition = match rule.kind {
            "Subtag" => format!("Complex::Subtag({})", quoted.join(", ")),
            kind => format!(
                "Complex::{kind}(b'{}', {})",
                rule.first as char,
                quoted.join(", ")
            ),
        };
        let tags: Vec<String> = rule.tags.iter().map(tag).collect();
        writeln!(out, "    ({condition}, &[{}]),", tags.join(", ")).unwrap();
    }
    out.push_str("];\n");

    for window in two.windows(2) {
        if window[0].0 > window[1].0 {
            return Err("ot_languages2 is not sorted".into());
        }
    }
    for (name, list) in [
        (
            "ot_languages3",
            three.iter().map(|t| t.0).collect::<Vec<_>>(),
        ),
        ("ot_languages3_multi", multi.iter().map(|t| t.0).collect()),
        ("ot_languages3_blocked", blocked.clone()),
    ] {
        if list.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!("{name} is not strictly sorted"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_tags_and_rules_from_the_c_source() {
        assert_eq!(
            hb_tags("{HB_TAG('a','a',' ',' '),\tHB_TAG('A','F','R',' ')},").unwrap(),
            vec![*b"aa  ", *b"AFR "]
        );
        let source = "hb_ot_tags_from_complex_language (const char   *lang_str,\n\
            {\n\
              if (limit - lang_str >= 7)\n\
              {\n\
                if (subtag_matches (p, limit, \"-polyton\", 8))\n\
                {\n\
                  tags[0] = HB_TAG('P','G','R',' ');  /* Polytonic Greek */\n\
                  *count = 1;\n\
                  return true;\n\
                }\n\
              }\n\
            out:\n\
              switch (lang_str[0])\n\
              {\n\
              case 'z':\n\
                if (0 == strncmp (&lang_str[1], \"h-\", 2)\n\
                \t&& subtag_matches (lang_str, limit, \"-mo\", 3))\n\
                {\n\
                  hb_tag_t possible_tags[] = {\n\
                \tHB_TAG('Z','H','T','M'),  /* HB_TAG('X','X','X','X') */\n\
                \tHB_TAG('Z','H','H',' '),\n\
                  };\n\
                  return true;\n\
                }\n\
                break;\n\
              }\n\
              return false;\n\
            }\n";
        let rules = complex(source).unwrap();
        assert_eq!(rules.len(), 2);
        assert_eq!((rules[0].kind, rules[0].first), ("Subtag", 0));
        assert_eq!(rules[0].strings, ["-polyton"]);
        assert_eq!(rules[0].tags, [*b"PGR "]);
        assert_eq!((rules[1].kind, rules[1].first), ("Prefixed", b'z'));
        assert_eq!(rules[1].strings, ["h-", "-mo"]);
        assert_eq!(rules[1].tags, [*b"ZHTM", *b"ZHH "]);
    }
}
