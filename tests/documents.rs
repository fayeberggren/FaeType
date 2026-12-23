//! What the documents promise: every rule and section of `docs/shaping/` that
//! the shaper and its cases cite stands there, and every link in `docs/` leads
//! somewhere.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const SHAPING: &str = "docs/shaping";

/// The files under `folder` with one of `extensions`. O(files).
fn files(folder: &str, extensions: &[&str]) -> Vec<PathBuf> {
    let (mut found, mut folders) = (Vec::new(), vec![PathBuf::from(folder)]);
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            let extension = path.extension().and_then(|extension| extension.to_str());
            if path.is_dir() {
                folders.push(path);
            } else if extension.is_some_and(|extension| extensions.contains(&extension)) {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// The titles of a document, without the marks of code. O(text).
fn titles(document: &str) -> Vec<String> {
    let mut code = false;
    let title = document.lines().filter_map(|line| {
        code ^= line.starts_with("```");
        let title = line.trim_start_matches('#').strip_prefix(' ')?;
        (!code && line.starts_with('#')).then(|| title.replace('`', ""))
    });
    title.collect()
}

/// The labels of rules in `text`, such as S5 and MR4, each with what follows
/// it. O(text).
fn labels(text: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut start = 0;
    let ends = text.char_indices().map(|(at, letter)| (at, Some(letter)));
    let words = ends
        .chain([(text.len(), None)])
        .filter_map(move |(at, letter)| {
            if letter.is_some_and(|letter| letter.is_alphanumeric() || letter == '+') {
                return None;
            }
            let word = &text[start..at];
            start = at + letter.map_or(0, char::len_utf8);
            Some((word, &text[at..]))
        });
    words.filter(|(word, _)| {
        let number = word.trim_start_matches(|letter: char| letter.is_ascii_uppercase());
        let letters = &word[..word.len() - number.len()];
        (letters.len() == 1 || letters.len() == 2 && letters.starts_with('M'))
            && number.len() < 3
            && number.parse().is_ok_and(|number: u8| number > 0)
    })
}

/// The comments of a program in Rust, or the ones of a file of cases. Those on
/// lines that follow each other are one. O(text).
fn comments(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap();
    let mark = if path.extension().unwrap() == "rs" {
        "//"
    } else {
        "#"
    };
    let mut comments = String::new();
    for line in text.lines() {
        let Some((code, comment)) = line.split_once(mark) else {
            comments.push('\n');
            continue;
        };
        comments.push(if code.trim().is_empty() && mark == "//" {
            ' '
        } else {
            '\n'
        });
        comments += comment.trim_start_matches(['/', '!']).trim();
    }
    comments
}

/// Whether `cited` names a section: the start of its title, its number, or
/// several with "and" or "to" between them. O(titles).
fn is_section(titles: &[String], cited: &str) -> bool {
    let cited = cited.trim().trim_start_matches("section ");
    let starts = |start: &str| titles.iter().any(|title| title.starts_with(start));
    match cited.parse::<u8>() {
        Ok(number) => starts(&format!("{number}. ")),
        // Words behind a title, such as "from row 6 on".
        Err(_) if cited.starts_with(char::is_lowercase) => true,
        Err(_) => {
            let several = cited.replace(" to ", " and ");
            starts(cited) || several.contains(" and ") && several.split(" and ").all(starts)
        }
    }
}

/// O(text of the shaper, its cases and its documents + citations × sections).
#[test]
fn every_rule_and_section_that_the_shaper_cites_is_there() {
    let mut documents = HashMap::new();
    for path in files(SHAPING, &["md"]) {
        let text = fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        // What begins in bold letters, up to a full stop: "**S5**", "**C1. What joins.**".
        let bold = text.split("**").skip(1).step_by(2);
        let bold = bold.filter_map(|bold| bold.split('.').next());
        let rules: HashSet<String> = bold.map(str::to_string).collect();
        documents.insert(name, (titles(&text), rules, text));
    }
    let states = |name: &str, label: &str| documents[name].1.contains(label);
    let mut wrong = Vec::new();

    let mut citing = files("src/shape", &["rs"]);
    citing.extend(files("tests/data/shaping", &["tests"]));
    citing.push("tests/shaping/main.rs".into());
    for path in citing {
        let text = comments(&path);
        // A label that names no document is one of these.
        let of_apple = path.to_str().unwrap().contains("apple");
        let own = if of_apple { "apple.md" } else { "engine.md" };
        for (label, behind) in labels(&text) {
            let named =
                (documents.keys()).find(|name| behind.starts_with(&format!(" of `{name}`")));
            if !states(named.map_or(own, |name| name), label) {
                wrong.push(format!("{}: {label}", path.display()));
            }
        }
        let words = text.split([' ', '`', '(', ')', ',', ';', '\n']);
        for name in words.filter(|word| word.ends_with(".md")) {
            if !documents.contains_key(name) && !Path::new(name).exists() {
                wrong.push(format!("{}: {name}", path.display()));
            }
        }
        for (name, (titles, ..)) in &documents {
            for behind in text.split(name.as_str()).skip(1) {
                let behind = behind.trim_start_matches('`');
                let Some(cited) = behind.strip_prefix(", ") else {
                    continue;
                };
                let end = cited
                    .find([')', ';', ':', '.', '\n'])
                    .unwrap_or(cited.len());
                for section in cited[..end].split(", ") {
                    if !is_section(titles, section) {
                        wrong.push(format!("{}: {name}, {section}", path.display()));
                    }
                }
            }
        }
    }
    // The documents cite each other's.
    for (name, (.., text)) in &documents {
        for (label, _) in labels(text) {
            if !states("engine.md", label) && !states("apple.md", label) {
                wrong.push(format!("{name}: {label}"));
            }
        }
    }
    assert!(wrong.is_empty(), "not in {SHAPING}:\n{}", wrong.join("\n"));
}

/// O(text of the documents + links × sections).
#[test]
fn every_link_in_the_documents_leads_somewhere() {
    let mut wrong = Vec::new();
    for path in files("docs", &["md"]) {
        let text = fs::read_to_string(&path).unwrap();
        for link in text.split("](").skip(1) {
            let link = &link[..link.find(')').unwrap_or(link.len())];
            if link.contains("://") {
                continue;
            }
            let (file, section) = link.split_once('#').unwrap_or((link, ""));
            let target = match file {
                "" => path.clone(),
                _ => path.parent().unwrap().join(file),
            };
            let is_there = match section {
                "" => target.exists(),
                _ => fs::read_to_string(&target)
                    .is_ok_and(|text| titles(&text).iter().any(|title| anchor(title) == section)),
            };
            if !is_there {
                wrong.push(format!("{}: {link}", path.display()));
            }
        }
    }
    assert!(wrong.is_empty(), "lead nowhere:\n{}", wrong.join("\n"));
}

/// The name by which a link finds a title. O(title).
fn anchor(title: &str) -> String {
    let kept = |letter: &char| letter.is_alphanumeric() || " -_".contains(*letter);
    let small = title.to_lowercase();
    small
        .chars()
        .filter(kept)
        .map(|letter| if letter == ' ' { '-' } else { letter })
        .collect()
}
