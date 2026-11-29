//! Normalization forms NFC, NFD, NFKC, and NFKD (UAX #15), with Hangul
//! syllables decomposed and composed algorithmically and a quick-check
//! fast path that returns text already in the form untouched.

use std::borrow::Cow;

use super::props::{self, QuickCheck};

#[rustfmt::skip]
#[path = "tables/normalize.rs"]
mod data;

/// A normalization form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

impl Form {
    fn compatibility(self) -> bool {
        matches!(self, Form::Nfkc | Form::Nfkd)
    }

    fn composed(self) -> bool {
        matches!(self, Form::Nfc | Form::Nfkc)
    }

    /// `c`'s quick check for this form. O(1).
    fn quick_check(self, c: char) -> QuickCheck {
        let properties = props::get(c);
        match self {
            Form::Nfc => properties.nfc_quick_check,
            Form::Nfd => properties.nfd_quick_check,
            Form::Nfkc => properties.nfkc_quick_check,
            Form::Nfkd => properties.nfkd_quick_check,
        }
    }
}

// Hangul syllables (Unicode, section 3.12).
const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// A code point of the generated tables, which hold only scalar values.
fn scalar(value: u32) -> char {
    char::from_u32(value).expect("the tables hold scalar values")
}

/// The pool entry of `c`.
struct Entry {
    canonical: &'static [u32],
    compatibility: &'static [u32],
    /// The canonical mapping of one step.
    once: &'static [u32],
    /// (second, composite) pairs, sorted by second.
    composites: &'static [u32],
}

/// The pool entry of `c`: its decompositions and composites, each empty
/// when it has none. O(1).
fn entry(c: char) -> Entry {
    let c = c as u32;
    let block = data::INDEX[(c >> 8) as usize] as usize;
    let offset = data::BLOCKS[block << 8 | (c & 0xFF) as usize] as usize;
    let header = data::POOL[offset];
    let canonical = (header & 0xFF) as usize;
    let compatibility = (header >> 8 & 0xFF) as usize;
    let once = (header >> 16 & 0x3) as usize;
    let composites = (header >> 18) as usize;
    let start = offset + 1;
    let split = start + canonical;
    let single = split + compatibility;
    let pairs = single + once;
    Entry {
        canonical: &data::POOL[start..split],
        compatibility: &data::POOL[split..single],
        once: &data::POOL[single..pairs],
        composites: &data::POOL[pairs..pairs + 2 * composites],
    }
}

/// Emits the full decomposition of `c`, canonical or, when
/// `compatibility`, compatibility, which is `c` itself when it has none.
/// O(decomposition length).
pub fn decompose(c: char, compatibility: bool, mut emit: impl FnMut(char)) {
    let index = (c as u32).wrapping_sub(S_BASE);
    if index < S_COUNT {
        emit(scalar(L_BASE + index / N_COUNT));
        emit(scalar(V_BASE + index % N_COUNT / T_COUNT));
        if !index.is_multiple_of(T_COUNT) {
            emit(scalar(T_BASE + index % T_COUNT));
        }
        return;
    }
    let entry = entry(c);
    let parts = if compatibility {
        entry.compatibility
    } else {
        entry.canonical
    };
    if parts.is_empty() {
        emit(c);
    } else {
        parts.iter().for_each(|&part| emit(scalar(part)));
    }
}

/// The canonical decomposition mapping of `c`, one step and not
/// recursive, as `UnicodeData.txt` gives it: a pair, or a singleton with
/// `None` second; `None` when `c` has no canonical mapping. A Hangul LV or
/// LVT syllable splits into its leading part and its last jamo, as
/// Unicode's algorithm composes them. O(1).
pub fn decompose_once(c: char) -> Option<(char, Option<char>)> {
    let index = (c as u32).wrapping_sub(S_BASE);
    if index < S_COUNT {
        let t = index % T_COUNT;
        return Some(if t != 0 {
            (scalar(c as u32 - t), Some(scalar(T_BASE + t)))
        } else {
            (
                scalar(L_BASE + index / N_COUNT),
                Some(scalar(V_BASE + index % N_COUNT / T_COUNT)),
            )
        });
    }
    match entry(c).once {
        [first] => Some((scalar(*first), None)),
        [first, second] => Some((scalar(*first), Some(scalar(*second)))),
        _ => None,
    }
}

/// The primary composite of `first` and `second`, if any. O(log k) for the
/// k composites `first` starts.
pub fn compose(first: char, second: char) -> Option<char> {
    let (first, second) = (first as u32, second as u32);
    let l = first.wrapping_sub(L_BASE);
    let v = second.wrapping_sub(V_BASE);
    if l < L_COUNT && v < V_COUNT {
        return char::from_u32(S_BASE + (l * V_COUNT + v) * T_COUNT);
    }
    let s = first.wrapping_sub(S_BASE);
    let t = second.wrapping_sub(T_BASE);
    if s < S_COUNT && s % T_COUNT == 0 && t > 0 && t < T_COUNT {
        return char::from_u32(first + t);
    }
    let pairs = entry(scalar(first)).composites;
    let count = pairs.len() / 2;
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = (low + high) / 2;
        match pairs[2 * middle].cmp(&second) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => return Some(scalar(pairs[2 * middle + 1])),
        }
    }
    None
}

/// Whether `text` is in `form` by its quick check: Yes, No, or Maybe when
/// only a full normalization can tell. O(n).
pub fn quick_check(text: &str, form: Form) -> QuickCheck {
    let mut result = QuickCheck::Yes;
    let mut last_class = 0;
    for c in text.chars() {
        let class = props::get(c).canonical_combining_class;
        if class != 0 && last_class > class {
            return QuickCheck::No;
        }
        match form.quick_check(c) {
            QuickCheck::No => return QuickCheck::No,
            QuickCheck::Maybe => result = QuickCheck::Maybe,
            QuickCheck::Yes => {}
        }
        last_class = class;
    }
    result
}

/// `text` in `form`, borrowed when the quick check finds it already is.
/// O(n log k), k the most composites one starter has, a constant of the
/// UCD.
pub fn normalize(text: &str, form: Form) -> Cow<'_, str> {
    // The text up to the last starter whose quick check is Yes before the
    // first character that is not Yes or is out of order stays as it is:
    // no later character can reorder or compose across that starter.
    let mut stable = 0;
    let mut last_class = 0;
    let mut unchanged = true;
    for (at, c) in text.char_indices() {
        let class = props::get(c).canonical_combining_class;
        let check = form.quick_check(c);
        if check != QuickCheck::Yes || (class != 0 && last_class > class) {
            unchanged = false;
            break;
        }
        if class == 0 {
            stable = at;
        }
        last_class = class;
    }
    if unchanged {
        return Cow::Borrowed(text);
    }
    let mut chars: Vec<char> = Vec::with_capacity(text.len() - stable);
    for c in text[stable..].chars() {
        decompose(c, form.compatibility(), |part| chars.push(part));
    }
    reorder(&mut chars);
    if form.composed() {
        compose_all(&mut chars);
    }
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..stable]);
    out.extend(chars);
    Cow::Owned(out)
}

/// Puts each run of combining marks in canonical order, stably by
/// combining class. O(n).
fn reorder(chars: &mut [char]) {
    let class = |c: char| props::get(c).canonical_combining_class;
    let mut start = 0;
    while start < chars.len() {
        if class(chars[start]) == 0 {
            start += 1;
            continue;
        }
        let end = start
            + chars[start..]
                .iter()
                .take_while(|&&c| class(c) != 0)
                .count();
        order_run(&mut chars[start..end]);
        start = end;
    }
}

/// The longest run of marks insertion sort orders; longer ones are counted
/// into their classes.
const INSERTION_RUN: usize = 32;

/// Orders one run of k marks stably by combining class: by insertion up to
/// `INSERTION_RUN` marks, at most 32k steps, and by counting sort over the
/// 256 classes beyond. O(k).
fn order_run(run: &mut [char]) {
    let class = |c: char| props::get(c).canonical_combining_class as usize;
    if run.len() <= INSERTION_RUN {
        for unsorted in 1..run.len() {
            let mut at = unsorted;
            while at > 0 && class(run[at - 1]) > class(run[at]) {
                run.swap(at - 1, at);
                at -= 1;
            }
        }
        return;
    }
    let mut starts = [0usize; 257];
    for &c in run.iter() {
        starts[class(c) + 1] += 1;
    }
    for index in 1..starts.len() {
        starts[index] += starts[index - 1];
    }
    let marks = run.to_vec();
    for &c in &marks {
        let slot = &mut starts[class(c)];
        run[*slot] = c;
        *slot += 1;
    }
}

/// The canonical composition algorithm (UAX #15, D117) over decomposed,
/// ordered text, in place. O(n log k) for starters of at most k composites.
fn compose_all(chars: &mut Vec<char>) {
    let mut written = 0;
    // The last starter written and the combining class of the last
    // character written after it, which blocks composition when it is 0 or
    // at least the candidate's.
    let mut starter: Option<usize> = None;
    let mut last_class: Option<u8> = None;
    for read in 0..chars.len() {
        let c = chars[read];
        let class = props::get(c).canonical_combining_class;
        if let Some(at) = starter {
            let blocked = last_class.is_some_and(|last| last == 0 || last >= class);
            if !blocked {
                if let Some(composite) = compose(chars[at], c) {
                    chars[at] = composite;
                    continue;
                }
            }
        }
        if class == 0 {
            starter = Some(written);
            last_class = None;
        } else {
            last_class = Some(class);
        }
        chars[written] = c;
        written += 1;
    }
    chars.truncate(written);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decomposed(c: char, compatibility: bool) -> String {
        let mut out = String::new();
        decompose(c, compatibility, |part| out.push(part));
        out
    }

    #[test]
    fn decompositions_are_full() {
        assert_eq!(decomposed('é', false), "e\u{301}");
        assert_eq!(decomposed('\u{1E14}', false), "E\u{304}\u{300}");
        assert_eq!(decomposed('\u{1E9B}', false), "\u{17F}\u{307}");
        assert_eq!(decomposed('\u{1E9B}', true), "s\u{307}");
        assert_eq!(decomposed('ﬁ', false), "ﬁ");
        assert_eq!(decomposed('ﬁ', true), "fi");
        assert_eq!(decomposed('a', true), "a");
    }

    #[test]
    fn decompositions_of_one_step_are_unicode_data_mappings() {
        assert_eq!(decompose_once('é'), Some(('e', Some('\u{301}'))));
        // U+1E14 maps to U+0112 and a grave; U+0112 maps on to E and a
        // macron.
        assert_eq!(
            decompose_once('\u{1E14}'),
            Some(('\u{112}', Some('\u{300}')))
        );
        // The Angstrom sign is a singleton of Å.
        assert_eq!(decompose_once('\u{212B}'), Some(('Å', None)));
        assert_eq!(decompose_once('ﬁ'), None);
        assert_eq!(decompose_once('a'), None);
        assert_eq!(
            decompose_once('\u{AC01}'),
            Some(('\u{AC00}', Some('\u{11A8}')))
        );
        assert_eq!(
            decompose_once('\u{AC00}'),
            Some(('\u{1100}', Some('\u{1161}')))
        );
    }

    #[test]
    fn hangul_is_algorithmic() {
        assert_eq!(decomposed('\u{AC00}', false), "\u{1100}\u{1161}");
        assert_eq!(decomposed('\u{AC01}', false), "\u{1100}\u{1161}\u{11A8}");
        assert_eq!(compose('\u{1100}', '\u{1161}'), Some('\u{AC00}'));
        assert_eq!(compose('\u{AC00}', '\u{11A8}'), Some('\u{AC01}'));
        assert_eq!(compose('\u{AC01}', '\u{11A8}'), None);
        assert_eq!(compose('\u{AC00}', '\u{11A7}'), None);
    }

    #[test]
    fn composition_skips_exclusions_and_singletons() {
        assert_eq!(compose('e', '\u{301}'), Some('é'));
        assert_eq!(compose('A', '\u{30A}'), Some('Å'));
        assert_eq!(compose('e', 'a'), None);
        // U+0958 decomposes to क + ़ but is excluded from composition.
        assert_eq!(compose('\u{915}', '\u{93C}'), None);
    }

    #[test]
    fn forms() {
        assert_eq!(normalize("e\u{301}", Form::Nfc), "é");
        assert_eq!(normalize("é", Form::Nfd), "e\u{301}");
        assert_eq!(normalize("ﬁé", Form::Nfkc), "fié");
        assert_eq!(normalize("ﬁé", Form::Nfkd), "fie\u{301}");
        assert_eq!(normalize("ﬁé", Form::Nfc), "ﬁé");
        // Marks are ordered by combining class, then composed when not
        // blocked: the dot below (220) moves before the dot above (230).
        assert_eq!(normalize("q\u{307}\u{323}", Form::Nfc), "q\u{323}\u{307}");
        assert_eq!(normalize("s\u{307}\u{323}", Form::Nfc), "\u{1E69}");
        // A mark of a lower class does not block; one of the same does.
        assert_eq!(normalize("e\u{334}\u{301}", Form::Nfc), "é\u{334}");
        assert_eq!(normalize("a\u{30B}\u{301}", Form::Nfc), "a\u{30B}\u{301}");
        assert_eq!(normalize("\u{1100}\u{1161}\u{11A8}", Form::Nfc), "\u{AC01}");
    }

    #[test]
    fn long_mark_runs_order_stably() {
        // Above (230), below (220), and overlay (1) marks, 40 of them, so
        // the run is counted rather than inserted.
        let marks = ['\u{301}', '\u{323}', '\u{334}', '\u{300}', '\u{316}'];
        let text: String = std::iter::once('a')
            .chain((0..40).map(|n| marks[n % 5]))
            .collect();
        let class = |c: char| props::get(c).canonical_combining_class;
        let ordered: String = {
            let mut run: Vec<char> = text.chars().skip(1).collect();
            run.sort_by_key(|&c| class(c));
            std::iter::once('a').chain(run).collect()
        };
        assert_eq!(normalize(&text, Form::Nfd), ordered);
        let short = "a\u{301}\u{323}\u{300}\u{316}";
        assert_eq!(normalize(short, Form::Nfd), "a\u{323}\u{316}\u{301}\u{300}");
    }

    #[test]
    fn normalized_text_is_borrowed() {
        assert!(matches!(
            normalize("plain text", Form::Nfc),
            Cow::Borrowed(_)
        ));
        assert!(matches!(normalize("é", Form::Nfc), Cow::Borrowed(_)));
        assert!(matches!(normalize("é", Form::Nfd), Cow::Owned(_)));
        assert_eq!(normalize("abc e\u{301}", Form::Nfc), "abc é");
        assert_eq!(quick_check("é", Form::Nfc), QuickCheck::Yes);
        assert_eq!(quick_check("e\u{301}", Form::Nfc), QuickCheck::Maybe);
        assert_eq!(quick_check("é", Form::Nfd), QuickCheck::No);
        assert_eq!(quick_check("a\u{323}\u{307}", Form::Nfd), QuickCheck::Yes);
        assert_eq!(quick_check("a\u{307}\u{323}", Form::Nfd), QuickCheck::No);
    }
}
