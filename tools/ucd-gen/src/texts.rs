//! The marked texts that `words.rs` learns from: sentences whose words people
//! marked or typed breaks between, and text made of counted pairs of words.
//! `docs/testing.md`, Test data, names the sources.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::process::{Command, Stdio};
use std::{fs, io};

use crate::words::{Marked, Random};

/// The bytes that text made of pairs of words comes to.
const MADE: usize = 15_000_000;
/// The chance of a word's start inside a compound of common words, which some
/// people mark and others don't, by how many of two lists of words hold it.
const COMPOUND: [f32; 3] = [0.8, 0.3, 0.0];
/// How many times more often than by chance the parts of a compound meet at
/// most.
const CHANCE: f64 = 3_000.0;
/// What counts as a common word, from how often it was seen.
const COMMON: f64 = 500.0;

/// The bytes read from an archive of Khmer articles.
const ARTICLES: u64 = 120_000_000;
/// The bytes read from the Mandarin and Cantonese Voice of America archives.
const VOA_MANDARIN: u64 = 150_000_000;
const VOA_CANTONESE: u64 = 60_000_000;
/// Cost of an unknown single character in `cjdict` cheapest-path cutting.
const CJ_UNKNOWN: f32 = 400.0;
/// e^-0,1, used to turn `cjdict` integer costs into sampling weights.
const CJ_DECAY: f64 = 0.904_837_418_035_959_5;

/// Reads the sources below `data`: texts in sets, each with what an error in it
/// counts for. O(n log n) for n bytes.
pub fn read(data: &Path) -> Result<Vec<(Vec<Marked>, f32)>, String> {
    let read = |path: &str| {
        let path = data.join(path);
        fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    };

    // Of Wisesight's messages, those that others judge by are left out.
    let judged = read("words/thai/wisesight-160.txt")?;
    let judged: HashSet<&str> = judged.lines().collect();
    let wisesight = read("words/thai/wisesight-1000.txt")?;
    let wisesight = wisesight.lines().filter(|line| !judged.contains(line));
    let wisesight = wisesight.map(|line| marked(line.split('|'))).collect();
    let pairs = read("words/thai/pairs.txt")?;
    let pairs: Vec<Pair> = pairs.lines().filter_map(tab_separated).collect();
    let counts = read("words/thai/counts.txt")?;
    let counts: HashMap<&str, f64> = counts.lines().filter_map(count).collect();
    // The words too rare for the pairs, loans, and two lists.
    let known: HashSet<&str> = pairs.iter().flat_map(|pair| [pair.0, pair.1]).collect();
    let rare = counts.keys().copied().filter(|word| !known.contains(word));
    let latin = |word: &&str| word.contains(|c: char| c.is_ascii_alphanumeric());
    let mut rare: Vec<&str> = rare.filter(|word| !latin(word)).collect();
    rare.sort_unstable();
    let loans = read("words/thai/loans.txt")?;
    let loans = loans.lines().skip(1);
    let loans = loans
        .filter_map(|line| Some(line.split_once('\t')?.0))
        .collect();
    let icu = read("words/thai/icu.txt")?;
    let icu = icu.lines().filter(|line| !line.contains('#'));
    let icu: Vec<&str> = icu.collect();
    let textbooks = read("words/thai/textbooks.txt")?;
    let textbooks = textbooks.lines().filter_map(count).map(|count| count.0);
    let lists = [icu.iter().copied().collect(), textbooks.collect()];
    let others = [(rare, 0.1), (loans, 0.1), (icu, 0.1)];
    let thai = made(&pairs, &others, &counts, &lists);

    let lao = read("words/lao/hvu.txt")?;
    let lao = lao
        .lines()
        .map(|line| marked(line.split_whitespace()))
        .collect();
    let alt = read("alt/ALT-Parallel-Corpus-20191206/data_lo.txt")?;
    let alt = alt
        .lines()
        .filter_map(|line| Some(line.split_once('\t')?.1));

    let khmer = articles(&data.join("words/khmer/khm_khmer_voanews"), ARTICLES)?;

    let pairs = [1, 2, 3].map(|part| read(&format!("words/myanmar/pairs.{part}.txt")));
    let pairs = pairs.into_iter().collect::<Result<String, String>>()?;
    let pairs: Vec<Pair> = pairs.lines().filter_map(quoted).collect();

    Ok(vec![
        (wisesight, 12.0),
        (talpco(&read("words/thai/talpco.txt")?), 8.0),
        (thai, 1.0),
        (lao, 4.0),
        (typed(alt, usize::MAX), 4.0),
        (typed(paragraphs(&khmer), 12_000_000), 1.0),
        (talpco(&read("words/myanmar/talpco.txt")?), 8.0),
        (made(&pairs, &[], &HashMap::new(), &[]), 1.0),
    ])
}

/// A text of `words`. O(length).
fn marked<'a>(words: impl IntoIterator<Item = &'a str>) -> Marked {
    let mut text = Marked::default();
    for word in words {
        text.push(word, 1.0);
    }
    text
}

/// TALPCo's sentences: a line with a number, then a line for each word. O(n)
/// for n bytes.
fn talpco(text: &str) -> Vec<Marked> {
    let mut texts = Vec::new();
    for line in text.lines() {
        if line.bytes().all(|byte| byte.is_ascii_digit()) {
            texts.push(Marked::default());
        } else if let (Some(text), false) = (texts.last_mut(), line == "<EOS>") {
            text.push(line, 1.0);
        }
    }
    texts
}

/// Two words, `<s/>` for a space, and how often the second followed the first.
type Pair<'a> = (&'a str, &'a str, u64);

/// A pair of the Thai National Corpus: two words and a count, parted by tabs.
/// O(length).
fn tab_separated(line: &str) -> Option<Pair<'_>> {
    let mut fields = line.split('\t');
    let mut word = || {
        fields
            .next()
            .map(|word| if word == "<s/>" { " " } else { word })
    };
    let (first, second) = (word()?, word()?);
    Some((first, second, word()?.trim().parse().ok()?))
}

/// A pair of myWord: `('က', 'ခ')`, a tab, and a count. O(length).
fn quoted(line: &str) -> Option<Pair<'_>> {
    let (words, count) = line.rsplit_once('\t')?;
    let (first, second) = words
        .strip_prefix("('")?
        .strip_suffix("')")?
        .split_once("', '")?;
    Some((first, second, count.trim().parse().ok()?))
}

/// A word and how often it was seen. O(length).
fn count(line: &str) -> Option<(&str, f64)> {
    let (word, count) = line.split_once('\t')?;
    Some((word, count.trim().parse().ok()?))
}

/// Text made by going from word to word as often as `pairs` counted, with words
/// of `others` put before a share of them, and with breaks inside the compounds
/// that `counts` tells, as likely as the `lists` make them. O(p log p + m log p)
/// for p pairs and m words made.
fn made(
    pairs: &[Pair],
    others: &[(Vec<&str>, f64)],
    counts: &HashMap<&str, f64>,
    lists: &[HashSet<&str>],
) -> Vec<Marked> {
    let mut pairs = pairs.to_vec();
    pairs.sort_unstable();
    // How often the pairs before each were seen, and the pairs of each first word.
    let mut seen = vec![0];
    let mut after: HashMap<&str, Range<usize>> = HashMap::new();
    for (index, pair) in pairs.iter().enumerate() {
        seen.push(seen[index] + pair.2);
        after.entry(pair.0).or_insert(index..index).end = index + 1;
    }
    let mut random = Random(7);
    let pick = |range: Range<usize>, random: &mut Random| {
        let at = seen[range.start] + random.below(seen[range.end] - seen[range.start]);
        range.start + seen[range.start + 1..=range.end].partition_point(|&seen| seen <= at)
    };
    let total = counts.values().sum();
    let mut compounds: HashMap<&str, (Vec<usize>, f32)> = HashMap::new();
    let (mut texts, mut size) = (Vec::new(), 0);
    while size < MADE {
        let mut text = Marked::default();
        let mut word = pairs[pick(0..pairs.len(), &mut random)].0;
        for _ in 0..30 {
            for (list, share) in others {
                if random.below(1_000_000) < (share * 1e6) as u64 {
                    text.push(list[random.below(list.len() as u64) as usize], 1.0);
                }
            }
            let start = text.text.len();
            text.push(word, 1.0);
            let (inside, chance) = compounds.entry(word).or_insert_with(|| {
                let votes = lists.iter().filter(|list| list.contains(word)).count();
                (compound(word, counts, total), COMPOUND[votes])
            });
            let inside = inside.iter().map(|&at| (start + at, *chance));
            text.starts.extend(inside);
            let Some(next) = after.get(word) else { break };
            word = pairs[pick(next.clone(), &mut random)].1;
        }
        size += text.text.len();
        texts.push(text);
    }
    texts
}

/// Where the parts of `word` start, but for the first, if it is a compound of
/// common words that meet not much more often than by chance, among words
/// seen `total` times. O(l^2) for l characters.
fn compound(word: &str, counts: &HashMap<&str, f64>, total: f64) -> Vec<usize> {
    let starts = word.char_indices().map(|(at, _)| at);
    let ends = starts.skip(1).chain([word.len()]);
    // The likeliest parts up to each offset where some end: how likely they are
    // to meet by chance, and where the last one starts.
    let mut best = vec![(0, 1.0, 0)];
    for end in ends {
        let parts = best.iter().filter_map(|&(start, chance, _)| {
            let part = &word[start..end];
            let seen = counts.get(part).filter(|&&seen| seen >= COMMON)?;
            let part = part.chars().nth(1).is_some() && part != word;
            part.then_some((end, chance * seen / total, start))
        });
        let part = parts.max_by(|a, b| a.1.total_cmp(&b.1));
        best.extend(part);
    }
    let seen = counts.get(word).copied().unwrap_or(1.0);
    let mut starts = Vec::new();
    if let Some(&(end, chance, mut start)) = best.last()
        && end == word.len()
        && seen / total < CHANCE * chance
    {
        while start > 0 {
            starts.insert(0, start);
            let before = best.iter().find(|part| part.0 == start);
            start = before.map_or(0, |part| part.2);
        }
    }
    starts
}

/// Those of `lines` whose authors typed zero width spaces between their words
/// throughout, the first `most` bytes of them. O(n) for n bytes.
fn typed<'a>(lines: impl Iterator<Item = &'a str>, most: usize) -> Vec<Marked> {
    let (mut texts, mut size) = (Vec::new(), 0);
    for line in lines {
        let words = || line.split_inclusive(['\u{200B}', ' ']);
        let letters = line.chars().filter(|c| c.len_utf8() == 3).count();
        let marks = line.matches('\u{200B}').count();
        let longest = words().map(|word| word.chars().count()).max();
        if marks >= 4 && letters < 7 * marks && longest <= Some(15) {
            size += line.len();
            texts.push(marked(
                words().map(|word| word.trim_end_matches('\u{200B}')),
            ));
        }
        if size > most {
            break;
        }
    }
    texts
}

/// Reads the Chinese and Japanese sources below `data`: news and parallel
/// sentences labelled by ICU's `cjdict`, a weighted walk over its Han words,
/// and the hand-marked Japanese corpora KNBC and TALPCo. O(n log n) for n
/// bytes.
pub fn read_cj(data: &Path) -> Result<Vec<(Vec<Marked>, f32)>, String> {
    let read = |path: &str| {
        let path = data.join(path);
        fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    };
    let cjdict_text = read("words/chinese/icu.txt")?;
    let cj = CjDict::parse(&cjdict_text);

    let voa_zh = articles(&data.join("words/chinese/cmn_voachinese"), VOA_MANDARIN)?;
    let voa_zh = cut_paragraphs(&cj, paragraphs(&voa_zh), 8_000_000.0);
    let voa_yue = articles(&data.join("words/chinese/cmn_voacantonese"), VOA_CANTONESE)?;
    let voa_yue = cut_paragraphs(&cj, paragraphs(&voa_yue), 4_000_000.0);
    let walk = cj.walk(100_000, 12);

    let alt_zh = read("alt/ALT-Parallel-Corpus-20191206/data_zh.txt")?;
    let alt_zh: Vec<Marked> = alt_zh
        .lines()
        .filter_map(|line| Some(cj.cut(line.split_once('\t')?.1)))
        .collect();
    let alt_ja = read("alt/ALT-Parallel-Corpus-20191206/data_ja.txt")?;
    let alt_ja: Vec<Marked> = alt_ja
        .lines()
        .filter_map(|line| Some(cj.cut(line.split_once('\t')?.1)))
        .collect();
    let knbc = knbc(&data.join("words/japanese/knbc"))?;
    let talpco_ja = talpco(&read("words/japanese/talpco.txt")?);

    Ok(vec![
        (voa_zh, 1.0),
        (voa_yue, 1.0),
        (walk, 1.0),
        (alt_zh, 1.0),
        (knbc, 4.0),
        (talpco_ja, 4.0),
        (alt_ja, 1.0),
    ])
}

/// Han (1), hiragana (2), katakana (3), or other (0). O(1).
fn cj_kind(c: char) -> u8 {
    match c as u32 {
        0x3005
        | 0x3007
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xF900..=0xFAFF
        | 0x20000..=0x3FFFF => 1,
        0x3041..=0x3096 | 0x309B..=0x309F => 2,
        0x30A1..=0x30FA | 0x30FC..=0x30FF | 0x31F0..=0x31FF => 3,
        _ => 0,
    }
}

/// ICU's `cjdict` word-cost dictionary, used only to label unannotated Chinese
/// and Japanese news/parallel sentences during table generation.
struct CjDict<'a> {
    cost: HashMap<&'a str, u32>,
    longest: usize,
}

impl<'a> CjDict<'a> {
    /// Parses `cjdict.txt`: `<word>\t<integer cost>`, skipping `#` comments.
    /// O(file).
    fn parse(text: &'a str) -> CjDict<'a> {
        let cost: HashMap<&'a str, u32> = text
            .lines()
            .filter(|line| !line.contains('#'))
            .filter_map(|line| {
                let (word, cost) = line.trim().split_once('\t')?;
                Some((word, cost.trim().parse().ok()?))
            })
            .collect();
        let longest = cost
            .keys()
            .map(|word| word.chars().count())
            .max()
            .unwrap_or(1)
            .min(20);
        CjDict { cost, longest }
    }

    /// Cuts every Han/kana run of `text` by cheapest path; an uncovered
    /// katakana stretch stays whole at `0,6 × CJ_UNKNOWN`. O(n × longest) for
    /// n characters.
    fn cut(&self, text: &str) -> Marked {
        let mut offsets: Vec<(usize, u8)> = text
            .char_indices()
            .map(|(at, c)| (at, cj_kind(c)))
            .collect();
        offsets.push((text.len(), 0));
        let mut starts = Vec::new();
        let mut from = 0;
        let count = offsets.len() - 1;
        while from < count {
            if offsets[from].1 == 0 {
                from += 1;
                continue;
            }
            let mut to = from + 1;
            while to < count && offsets[to].1 != 0 {
                to += 1;
            }
            let len = to - from;
            let mut best = vec![(f32::MAX, 0usize); len + 1];
            best[0].0 = 0.0;
            for i in 0..len {
                let base = best[i].0;
                let kata = offsets[from + i].1 == 3 && (i == 0 || offsets[from + i - 1].1 != 3);
                let byte_i = offsets[from + i].0;
                for j in i..len.min(i + self.longest) {
                    let word = &text[byte_i..offsets[from + j + 1].0];
                    let known = self.cost.get(word).map(|&c| c as f32);
                    let mut cost = if j == i {
                        Some(known.unwrap_or(CJ_UNKNOWN))
                    } else {
                        known
                    };
                    let ends = kata
                        && offsets[from + j].1 == 3
                        && (j + 1 == len || offsets[from + j + 1].1 != 3);
                    if ends {
                        cost = Some(cost.unwrap_or(f32::MAX).min(CJ_UNKNOWN * 0.6));
                    }
                    if let Some(cost) = cost
                        && base + cost < best[j + 1].0
                    {
                        best[j + 1] = (base + cost, i);
                    }
                }
            }
            let mut run_starts = Vec::new();
            let mut at = len;
            while at > 0 {
                at = best[at].1;
                run_starts.push((offsets[from + at].0, 1.0));
            }
            starts.extend(run_starts.into_iter().rev());
            from = to;
        }
        Marked {
            text: text.to_owned(),
            starts,
        }
    }

    /// Synthetic sentences of `words_per_sentence` Han words sampled in
    /// proportion to `e^(-0,1 × cost)`, covering traditional forms.
    /// O(w log w + sentences × words_per_sentence × log w) for w Han words.
    fn walk(&self, sentences: usize, words_per_sentence: usize) -> Vec<Marked> {
        let mut words: Vec<(&str, u32)> = self
            .cost
            .iter()
            .filter(|(word, _)| word.chars().all(|c| cj_kind(c) == 1))
            .map(|(&word, &cost)| (word, cost))
            .collect();
        words.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut decay = [1.0f64; 256];
        for i in 1..decay.len() {
            decay[i] = decay[i - 1] * CJ_DECAY;
        }
        let mut seen = Vec::with_capacity(words.len() + 1);
        seen.push(0.0f64);
        for &(_, cost) in &words {
            let weight = decay[cost.min(255) as usize];
            seen.push(seen[seen.len() - 1] + weight);
        }
        let total = *seen.last().unwrap_or(&0.0);
        let mut random = Random(1);
        let mut out = Vec::with_capacity(sentences);
        for _ in 0..sentences {
            let mut text = Marked::default();
            for _ in 0..words_per_sentence {
                let at = random.unit() * total;
                let pick = seen.partition_point(|&x| x <= at).saturating_sub(1);
                text.push(words[pick.min(words.len() - 1)].0, 1.0);
            }
            out.push(text);
        }
        out
    }
}

/// Labels paragraphs from `paragraphs` with `cj` until roughly `limit`
/// characters have been taken. O(limit × longest).
fn cut_paragraphs<'a>(
    cj: &CjDict<'_>,
    paragraphs: impl Iterator<Item = &'a str>,
    limit: f64,
) -> Vec<Marked> {
    let (mut out, mut size) = (Vec::new(), 0.0);
    for paragraph in paragraphs {
        if size >= limit {
            break;
        }
        size += paragraph.len() as f64 / 3.0;
        out.push(cj.cut(paragraph));
    }
    out
}

/// Reads the hand-marked Japanese sentences of KNBC (`corpus1`) from its
/// bzip2 tar archive. O(archive bytes).
fn knbc(archive: &Path) -> Result<Vec<Marked>, String> {
    let error = |error: io::Error| format!("tar -xjOf {}: {error}", archive.display());
    let output = Command::new("tar")
        .arg("-xjOf")
        .arg(archive)
        .arg("KNBC_v1.0_090925_utf8/corpus1")
        .output()
        .map_err(error)?;
    if !output.status.success() {
        return Err(format!(
            "tar -xjOf {}: {}",
            archive.display(),
            output.status
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let (mut out, mut sentence) = (Vec::new(), Marked::default());
    for line in text.lines() {
        if line == "EOS" {
            out.push(std::mem::take(&mut sentence));
            continue;
        }
        if line.starts_with("# ") || line.starts_with("* ") || line.starts_with("+ ") {
            continue;
        }
        if let Some(word) = line.split(' ').next()
            && !word.is_empty()
        {
            sentence.push(word, 1.0);
        }
    }
    Ok(out)
}

/// The start of the articles in an archive of the Multilingual Open Text: JSON
/// objects, one after the other. O(limit).
fn articles(archive: &Path, limit: u64) -> Result<String, String> {
    let error = |error: io::Error| format!("tar -xzOf {}: {error}", archive.display());
    let name = archive.file_name().unwrap_or_default().to_string_lossy();
    let folder = format!("{name}/article");
    let mut tar = Command::new("tar");
    let tar = tar
        .arg("-xzOf")
        .arg(archive)
        .arg(folder)
        .stdout(Stdio::piped())
        .spawn();
    let mut tar = tar.map_err(error)?;
    let mut start = Vec::new();
    let output = tar.stdout.take().into_iter();
    for output in output {
        output.take(limit).read_to_end(&mut start).map_err(error)?;
    }
    tar.kill().and_then(|()| tar.wait()).map_err(error)?;
    Ok(String::from_utf8_lossy(&start).into_owned())
}

/// The strings of the arrays "paragraphs" of JSON objects, with their escapes.
/// O(n) for n bytes.
fn paragraphs(objects: &str) -> impl Iterator<Item = &str> {
    let arrays = objects.split("\"paragraphs\": [\"").skip(1);
    arrays.flat_map(|array| {
        let array = array.split_once("\"], \"").map_or("", |parts| parts.0);
        array.split("\", \"")
    })
}
