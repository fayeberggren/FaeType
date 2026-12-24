//! The conformance files of the pinned Unicode Character Database, which
//! `tools/fetch-data.sh ucd` fetches into `target/data/ucd/`, run against
//! `src/unicode/`. A suite missing any of its files prints "not run" with
//! the file's name and passes.

mod common;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::process::ExitCode;
use std::thread;

use faetype::unicode::bidi::{self, Paragraph};
use faetype::unicode::normalize::{self, Form};
use faetype::unicode::{case, props, segment};

use common::number;

/// A suite: its files under `ucd/`, the first naming it, and the check that
/// takes their texts and returns a summary of the cases that pass or the
/// failures.
type Suite = (
    &'static [&'static str],
    fn(&[String]) -> Result<String, String>,
);

const SUITES: &[Suite] = &[
    (&["auxiliary/GraphemeBreakTest.txt"], grapheme_breaks),
    (&["auxiliary/WordBreakTest.txt"], word_breaks),
    (&["auxiliary/SentenceBreakTest.txt"], sentence_breaks),
    (&["auxiliary/LineBreakTest.txt"], line_breaks),
    (&["BidiTest.txt"], bidi_classes),
    (&["BidiCharacterTest.txt"], bidi_characters),
    (&["NormalizationTest.txt"], normalization),
    (&["CaseFolding.txt"], case_folding),
    (&["SpecialCasing.txt", "UnicodeData.txt"], case_mappings),
];

/// The most failures a suite lists.
const SHOWN: usize = 10;

/// Collects failures, listing the first `SHOWN`. O(1) per failure.
#[derive(Default)]
struct Failures {
    count: usize,
    shown: String,
}

impl Failures {
    /// Counts a failure at `line`, 0 for none. O(message).
    fn add(&mut self, line: usize, message: impl FnOnce() -> String) {
        self.count += 1;
        if self.count <= SHOWN {
            self.shown += &format!("\n  line {line}: {}", message());
        }
    }

    /// The suite's result after `passed` cases. O(1).
    fn finish(self, passed: usize) -> Result<String, String> {
        if self.count == 0 {
            Ok(format!("{} cases pass", number(passed)))
        } else {
            Err(format!(
                "{} failures, {} passes:{}",
                number(self.count),
                number(passed),
                self.shown
            ))
        }
    }
}

/// The data lines of a test file with their 1-based line numbers. O(file).
fn data_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines().enumerate().filter_map(|(index, line)| {
        let data = line.split('#').next().unwrap_or("").trim();
        (!data.is_empty()).then_some((index + 1, data))
    })
}

/// Parses hexadecimal code points separated by spaces. O(line).
fn chars(text: &str) -> Result<String, String> {
    text.split_whitespace()
        .map(|hex| {
            u32::from_str_radix(hex, 16)
                .ok()
                .and_then(char::from_u32)
                .ok_or_else(|| format!("bad code point {hex}"))
        })
        .collect()
}

/// A segmentation case `÷ 0041 × 0301 ÷`: the text and the byte offsets of
/// its boundaries. O(line).
fn boundary_case(data: &str) -> Result<(String, Vec<usize>), String> {
    let mut text = String::new();
    let mut boundaries = Vec::new();
    for token in data.split_whitespace() {
        match token {
            "÷" => boundaries.push(text.len()),
            "×" => {}
            hex => text.push_str(&chars(hex)?),
        }
    }
    Ok((text, boundaries))
}

/// Checks a boundary file against a segmenter, and that the boundaries
/// partition the text: increasing, from 0 when `from_start` (UAX #29),
/// and up to its end. A boundary the file expects may be missing where
/// `excused` says a tailoring removes it. Returns the cases that pass and
/// how many of them needed an excuse. O(file).
fn boundaries(
    text: &str,
    from_start: bool,
    segment: fn(&str) -> Vec<usize>,
    excused: fn(&str, usize) -> bool,
) -> Result<(usize, usize), String> {
    let mut failures = Failures::default();
    let mut passed = 0;
    let mut excuses = 0;
    for (line, data) in data_lines(text) {
        let (input, expected) =
            boundary_case(data).map_err(|error| format!("line {line}: {error}"))?;
        let found = segment(&input);
        let partitions = (!from_start || found.first() == Some(&0))
            && found.last() == Some(&input.len())
            && found.windows(2).all(|pair| pair[0] < pair[1]);
        let kept: Vec<usize> = expected
            .iter()
            .copied()
            .filter(|&offset| !excused(&input, offset))
            .collect();
        if found == expected && partitions {
            passed += 1;
        } else if found == kept && partitions {
            passed += 1;
            excuses += 1;
        } else {
            failures.add(line, || {
                format!("{data}: expected {expected:?}, found {found:?}")
            });
        }
    }
    failures.finish(passed)?;
    Ok((passed, excuses))
}

/// No tailoring excuses a missing boundary. O(1).
fn untailored(_: &str, _: usize) -> bool {
    false
}

/// O(file).
fn grapheme_breaks(files: &[String]) -> Result<String, String> {
    let segment = |input: &str| segment::graphemes(input).collect();
    let (passed, _) = boundaries(&files[0], true, segment, untailored)?;
    Ok(format!("{} cases pass", number(passed)))
}

/// O(file).
fn word_breaks(files: &[String]) -> Result<String, String> {
    let segment = |input: &str| segment::words(input).collect();
    let (passed, _) = boundaries(&files[0], true, segment, untailored)?;
    Ok(format!("{} cases pass", number(passed)))
}

/// O(file).
fn sentence_breaks(files: &[String]) -> Result<String, String> {
    let segment = |input: &str| segment::sentences(input).collect();
    let (passed, _) = boundaries(&files[0], true, segment, untailored)?;
    Ok(format!("{} cases pass", number(passed)))
}

/// Whether CSS's `normal` removes the break UAX #14 gives at `offset`:
/// before a PO, or after a PR and any marks on it, of East_Asian_Width A,
/// F, or W. O(marks before `offset`).
fn css_affix(input: &str, offset: usize) -> bool {
    use props::{EastAsianWidth, LineBreak};
    let wide = |c: char| {
        matches!(
            props::get(c).east_asian_width,
            EastAsianWidth::A | EastAsianWidth::F | EastAsianWidth::W
        )
    };
    let suffix = input[offset..]
        .chars()
        .next()
        .is_some_and(|c| props::get(c).line_break == LineBreak::PO && wide(c));
    let base = input[..offset]
        .chars()
        .rev()
        .find(|&c| !matches!(props::get(c).line_break, LineBreak::CM | LineBreak::ZWJ));
    let prefix = base.is_some_and(|c| props::get(c).line_break == LineBreak::PR && wide(c));
    suffix || prefix
}

/// LineBreakTest.txt, which states UAX #14's default rules: its cases
/// assume no language, so U+301C and U+30A0 keep their classes, and where
/// CSS's `normal` forbids a break before a wide or ambiguous PO or after
/// such a PR, the break the file expects is excused. O(file).
fn line_breaks(files: &[String]) -> Result<String, String> {
    let segment = |input: &str| {
        segment::line_breaks(input, false)
            .map(|found| found.offset)
            .collect()
    };
    let (passed, excuses) = boundaries(&files[0], false, segment, css_affix)?;
    Ok(format!(
        "{} cases pass, {} of them without a break CSS's normal forbids",
        number(passed),
        number(excuses)
    ))
}

/// A character of the bidi class `name`, no bracket. O(1).
fn of_bidi_class(name: &str) -> Result<char, String> {
    Ok(match name {
        "L" => 'a',
        "R" => '\u{5D0}',
        "AL" => '\u{627}',
        "EN" => '1',
        "ES" => '+',
        "ET" => '$',
        "AN" => '\u{661}',
        "CS" => ',',
        "NSM" => '\u{300}',
        "BN" => '\u{AD}',
        "B" => '\u{2029}',
        "S" => '\t',
        "WS" => ' ',
        "ON" => '!',
        "LRE" => '\u{202A}',
        "RLE" => '\u{202B}',
        "PDF" => '\u{202C}',
        "LRO" => '\u{202D}',
        "RLO" => '\u{202E}',
        "LRI" => '\u{2066}',
        "RLI" => '\u{2067}',
        "FSI" => '\u{2068}',
        "PDI" => '\u{2069}',
        _ => return Err(format!("unknown bidi class {name}")),
    })
}

/// Expected levels, `x` for a character X9 removes. O(line).
fn expected_levels(text: &str) -> Result<Vec<Option<u8>>, String> {
    text.split_whitespace()
        .map(|level| match level {
            "x" => Ok(None),
            number => number
                .parse()
                .map(Some)
                .map_err(|_| format!("bad level {number}")),
        })
        .collect()
}

/// Checks `text`'s paragraph against expected levels and the visual order of
/// the characters that keep a level, and that reordering is a permutation.
/// O(n × levels).
fn bidi_case(
    text: &str,
    paragraph: &Paragraph,
    levels: &[Option<u8>],
    order: &[usize],
) -> Result<(), String> {
    // The characters that start in each run of bytes.
    let characters = |run: Range<usize>| {
        let first = text[..run.start].chars().count();
        first..first + text[run].chars().count()
    };
    let mut found = Vec::new();
    for (end, level) in paragraph.line_runs(text, 0..text.len()) {
        found.resize(characters(0..end).end, level);
    }
    let level_ok = levels
        .iter()
        .zip(&found)
        .all(|(expected, found)| expected.is_none_or(|level| level == *found));
    if !level_ok {
        return Err(format!("levels {found:?}"));
    }
    let mut visual: Vec<usize> = (0..found.len()).collect();
    bidi::reorder(&mut visual, |&index| found[index]);
    let mut seen = visual.clone();
    seen.sort_unstable();
    if seen != (0..levels.len()).collect::<Vec<_>>() {
        return Err(format!("order {visual:?} is no permutation"));
    }
    let kept: Vec<usize> = visual
        .into_iter()
        .filter(|&index| levels[index].is_some())
        .collect();
    if kept != order {
        return Err(format!("order {kept:?}"));
    }
    let runs = paragraph.visual_runs(text, 0..text.len());
    let from_runs: Vec<usize> = runs
        .iter()
        .flat_map(|(run, level)| {
            let reversed = level % 2 == 1;
            let mut indices: Vec<usize> = characters(run.clone()).collect();
            if reversed {
                indices.reverse();
            }
            indices
        })
        .filter(|&index| levels[index].is_some())
        .collect();
    if from_runs != order {
        return Err(format!("runs give order {from_runs:?}"));
    }
    Ok(())
}

/// BidiTest.txt: each class sequence under each paragraph level its bitset
/// names, auto, LTR, and RTL, as a text of one character for each class.
/// O(file × levels).
fn bidi_classes(files: &[String]) -> Result<String, String> {
    let text = &files[0];
    let mut failures = Failures::default();
    let mut passed = 0;
    let mut levels = Vec::new();
    let mut order = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line_number = index + 1;
        let data = line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = data.strip_prefix("@Levels:") {
            levels =
                expected_levels(rest).map_err(|error| format!("line {line_number}: {error}"))?;
            continue;
        }
        if let Some(rest) = data.strip_prefix("@Reorder:") {
            order = rest
                .split_whitespace()
                .map(|index| {
                    index
                        .parse()
                        .map_err(|_| format!("line {line_number}: bad index"))
                })
                .collect::<Result<_, _>>()?;
            continue;
        }
        if data.is_empty() || data.starts_with('@') {
            continue;
        }
        let (input, bitset) = data
            .split_once(';')
            .ok_or_else(|| format!("line {line_number}: no bitset"))?;
        let input: String = input
            .split_whitespace()
            .map(of_bidi_class)
            .collect::<Result<_, _>>()?;
        let bitset: u8 = bitset
            .trim()
            .parse()
            .map_err(|_| format!("line {line_number}: bad bitset"))?;
        for (bit, level) in [(1, None), (2, Some(0)), (4, Some(1))] {
            if bitset & bit == 0 {
                continue;
            }
            let paragraph = Paragraph::new(&input, level);
            match bidi_case(&input, &paragraph, &levels, &order) {
                Ok(()) => passed += 1,
                Err(error) => failures.add(line_number, || format!("{data} at {level:?}: {error}")),
            }
        }
    }
    failures.finish(passed)
}

/// BidiCharacterTest.txt: code points, the paragraph direction, the
/// paragraph level, the levels, and the visual order. O(file × levels).
fn bidi_characters(files: &[String]) -> Result<String, String> {
    let text = &files[0];
    let mut failures = Failures::default();
    let mut passed = 0;
    for (line, data) in data_lines(text) {
        let fields: Vec<&str> = data.split(';').collect();
        let [input, direction, paragraph_level, levels, order] = fields[..] else {
            return Err(format!("line {line}: {} fields", fields.len()));
        };
        let input = chars(input).map_err(|error| format!("line {line}: {error}"))?;
        let level = match direction.trim() {
            "0" => Some(0),
            "1" => Some(1),
            _ => None,
        };
        let levels = expected_levels(levels).map_err(|error| format!("line {line}: {error}"))?;
        let order: Vec<usize> = order
            .split_whitespace()
            .map(|index| index.parse().map_err(|_| format!("line {line}: bad index")))
            .collect::<Result<_, _>>()?;
        let paragraph = Paragraph::new(&input, level);
        let result = if paragraph.level.to_string() != paragraph_level.trim() {
            Err(format!("paragraph level {}", paragraph.level))
        } else {
            bidi_case(&input, &paragraph, &levels, &order)
        };
        match result {
            Ok(()) => passed += 1,
            Err(error) => failures.add(line, || format!("{data}: {error}")),
        }
    }
    failures.finish(passed)
}

/// NormalizationTest.txt's invariants for each line's columns c1–c5:
/// c2 = NFC(c1..c3), c4 = NFC(c4, c5); c3 = NFD(c1..c3), c5 = NFD(c4, c5);
/// c4 = NFKC(c1..c5); c5 = NFKD(c1..c5); and every code point outside Part
/// 1 unchanged by all four forms. O(code points + file).
fn normalization(files: &[String]) -> Result<String, String> {
    let text = &files[0];
    let mut failures = Failures::default();
    let mut passed = 0;
    let mut part_one = false;
    let mut listed = HashSet::new();
    for (index, line) in text.lines().enumerate() {
        let line_number = index + 1;
        if let Some(part) = line.strip_prefix("@Part") {
            part_one = part.starts_with('1');
            continue;
        }
        let data = line.split('#').next().unwrap_or("").trim();
        if data.is_empty() {
            continue;
        }
        let columns: Vec<String> = data
            .split(';')
            .take(5)
            .map(chars)
            .collect::<Result<_, _>>()
            .map_err(|error| format!("line {line_number}: {error}"))?;
        let [c1, c2, c3, c4, c5] = &columns[..] else {
            return Err(format!("line {line_number}: fewer than five columns"));
        };
        if part_one {
            listed.extend(c1.chars());
        }
        let checks = [
            (Form::Nfc, [c1, c2, c3], c2),
            (Form::Nfc, [c4, c5, c4], c4),
            (Form::Nfd, [c1, c2, c3], c3),
            (Form::Nfd, [c4, c5, c5], c5),
            (Form::Nfkc, [c1, c2, c3], c4),
            (Form::Nfkc, [c4, c5, c5], c4),
            (Form::Nfkd, [c1, c2, c3], c5),
            (Form::Nfkd, [c4, c5, c5], c5),
        ];
        let mut ok = true;
        for (form, sources, expected) in checks {
            for source in sources {
                let found = normalize::normalize(source, form);
                if found != expected.as_str() {
                    ok = false;
                    failures.add(line_number, || {
                        format!("{form:?}({source:?}) = {found:?}, expected {expected:?}")
                    });
                }
            }
        }
        passed += usize::from(ok);
    }
    for c in (0..=0x10FFFF).filter_map(char::from_u32) {
        if listed.contains(&c) {
            continue;
        }
        let source = c.to_string();
        let forms = [Form::Nfc, Form::Nfd, Form::Nfkc, Form::Nfkd];
        match forms
            .into_iter()
            .find(|&form| normalize::normalize(&source, form) != source.as_str())
        {
            None => passed += 1,
            Some(form) => failures.add(0, || format!("U+{:04X} changes under {form:?}", c as u32)),
        }
    }
    failures.finish(passed)
}

/// Every C, F, and T folding of `CaseFolding.txt`, and every other code
/// point folding to itself; folding is many-to-one, so it is checked
/// mapping by mapping. O(code points).
fn case_folding(files: &[String]) -> Result<String, String> {
    let text = &files[0];
    let mut failures = Failures::default();
    let mut passed = 0;
    let mut folded = HashMap::new();
    for (line, data) in data_lines(text) {
        let fields: Vec<&str> = data.split(';').map(str::trim).collect();
        let source = chars(fields[0]).map_err(|error| format!("line {line}: {error}"))?;
        let target = chars(fields[2]).map_err(|error| format!("line {line}: {error}"))?;
        let language = match fields[1] {
            "C" | "F" => "",
            "T" => "tr",
            _ => continue,
        };
        if language.is_empty() {
            folded.insert(source.clone(), ());
        }
        let found = case::fold(&source, language);
        if found == target {
            passed += 1;
        } else {
            failures.add(line, || format!("{data}: folds to {found:?}"));
        }
    }
    for c in (0..=0x10FFFF).filter_map(char::from_u32) {
        let source = c.to_string();
        if folded.contains_key(&source) {
            continue;
        }
        let found = case::fold(&source, "");
        if found == source {
            passed += 1;
        } else {
            failures.add(0, || {
                format!("U+{:04X} is unlisted but folds to {found:?}", c as u32)
            });
        }
    }
    failures.finish(passed)
}

/// Every code point's full lowercase, uppercase, and titlecase mapping on
/// its own: the unconditional mappings of `SpecialCasing.txt`, else the
/// simple ones of `UnicodeData.txt`, else itself. O(code points).
fn case_mappings(files: &[String]) -> Result<String, String> {
    let (text, data) = (&files[0], &files[1]);
    let mut expected: HashMap<char, [String; 3]> = HashMap::new();
    for line in data.lines() {
        let fields: Vec<&str> = line.split(';').collect();
        // Surrogates are no characters, and ranges have no case mappings.
        let Ok(c) = chars(fields[0]) else { continue };
        let c = c.chars().next().ok_or("an empty code point")?;
        let simple = |field: &str| {
            chars(field).map(|mapped| {
                if mapped.is_empty() {
                    c.to_string()
                } else {
                    mapped
                }
            })
        };
        let upper = simple(fields[12])?;
        let lower = simple(fields[13])?;
        // An empty Simple_Titlecase_Mapping is the Simple_Uppercase_Mapping.
        let title = if fields[14].is_empty() {
            upper.clone()
        } else {
            simple(fields[14])?
        };
        expected.insert(c, [lower, upper, title]);
    }
    for (line, data) in data_lines(text) {
        let fields: Vec<&str> = data.split(';').map(str::trim).collect();
        if fields
            .get(4)
            .is_some_and(|conditions| !conditions.is_empty())
        {
            continue;
        }
        let c = chars(fields[0])?
            .chars()
            .next()
            .ok_or_else(|| format!("line {line}: no code point"))?;
        expected.insert(c, [chars(fields[1])?, chars(fields[3])?, chars(fields[2])?]);
    }
    let mut failures = Failures::default();
    let mut passed = 0;
    for c in (0..=0x10FFFF).filter_map(char::from_u32) {
        let source = c.to_string();
        let [lower, upper, title] = expected
            .get(&c)
            .cloned()
            .unwrap_or_else(|| [source.clone(), source.clone(), source.clone()]);
        let found = [
            case::to_lowercase(&source, ""),
            case::to_uppercase(&source, ""),
            case::to_titlecase(&source, ""),
        ];
        // Titlecasing leaves a character that is not cased as it is.
        let title = if props::get(c).cased {
            title
        } else {
            source.clone()
        };
        if found[0] == lower && found[1] == upper && found[2] == title {
            passed += 1;
        } else {
            failures.add(0, || {
                format!(
                    "U+{:04X} maps to {found:?}, expected {:?}",
                    c as u32,
                    [&lower, &upper, &title]
                )
            });
        }
    }
    failures.finish(passed)
}

/// A suite's outcome: its summary or its failures, or the file it lacks.
type Outcome = Result<Result<String, String>, &'static str>;

/// Runs every suite on its own thread. O(sum of the files).
fn main() -> ExitCode {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/ucd");
    let results: Vec<(&str, Outcome)> = thread::scope(|scope| {
        let handles: Vec<_> = SUITES
            .iter()
            .map(|&(files, check)| {
                let dir = &dir;
                scope.spawn(move || {
                    let mut texts = Vec::new();
                    for &file in files {
                        match fs::read_to_string(dir.join(file)) {
                            Ok(text) => texts.push(text),
                            Err(_) => return (files[0], Err(file)),
                        }
                    }
                    (files[0], Ok(check(&texts)))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a suite panicked"))
            .collect()
    });
    let mut failed = false;
    for (suite, result) in results {
        match result {
            Err(missing) => println!(
                "unicode: not run: {suite}: {missing} is missing (tools/fetch-data.sh ucd fetches it)"
            ),
            Ok(Ok(summary)) => println!("unicode: {suite}: {summary}"),
            Ok(Err(error)) => {
                println!("unicode: {suite}: FAILED, {error}");
                failed = true;
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
