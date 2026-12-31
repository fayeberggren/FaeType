//! Normalization forms NFC, NFD, NFKC, and NFKD (UAX #15), with Hangul
//! syllables decomposed and composed algorithmically. Of a text only the
//! characters that the form may change, or that may join the one before them,
//! are looked at; what stays as it is is copied as bytes, and a text already in
//! the form is returned as it is.

use std::borrow::Cow;

use super::scan::{Edit, Places, Scan};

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

/// The character of `value`, which the caller has made of another's.
fn scalar(value: u32) -> char {
    char::from_u32(value).expect("a scalar value")
}

/// What the forms do with a character: nothing; or a mark's class, by its rank
/// among the classes; or that it is a Hangul syllable; or its entry.
#[derive(Clone, Copy)]
struct Fate(u16);

/// The bits of a rank.
const RANK: u32 = data::SECOND as u32 - 1;

impl Fate {
    /// O(1).
    fn of(c: char) -> Fate {
        Fate(data::set(0).value(c))
    }

    /// Its entry, 0 when it has none: no parts, no flags. O(1).
    fn entry(self) -> u32 {
        let entry = self.0.checked_sub(data::ENTRY);
        entry.map_or(0, |entry| data::ENTRIES[usize::from(entry)])
    }

    /// The rank of its class, 0 for a starter, of a character that doesn't
    /// decompose. O(1).
    fn rank(self) -> u32 {
        if self.0 < data::HANGUL {
            u32::from(self.0) & RANK
        } else {
            0
        }
    }

    /// Whether it may be the second character of a composite. O(1).
    fn second(self) -> bool {
        self.0 & data::SECOND != 0 || self.0 >= data::ENTRY
    }

    /// Whether the character, or the first it decomposes to, may join the one
    /// before it, by its place among marks or in a composite. O(1).
    fn joins(self, entry: u32) -> bool {
        self.0 != 0 && self.0 < data::HANGUL || entry & data::JOINS != 0
    }
}

/// The rank of the class of the last part of a character of this entry. O(1).
fn tail(entry: u32) -> u32 {
    entry >> data::TAIL & RANK
}

/// The parts that a character of this entry decomposes to in full, empty when
/// it doesn't. O(1).
fn parts(entry: u32) -> &'static str {
    let [start, end] = span(entry);
    &data::PARTS[start..end]
}

/// Where those parts start and end in the bytes of [`data::PARTS`]. O(1).
fn span(entry: u32) -> [usize; 2] {
    let start = (entry & ((1 << data::LENGTH) - 1)) as usize;
    let length = (entry >> data::LENGTH & ((1 << (data::TAIL - data::LENGTH)) - 1)) as usize;
    [start, start + length]
}

/// The jamo of the Hangul syllable `c`, if it is one, the last `None` for one
/// without a trailing consonant. O(1).
fn jamo(c: char) -> Option<([char; 2], Option<char>)> {
    let index = u32::from(c).wrapping_sub(S_BASE);
    (index < S_COUNT).then(|| {
        let open = [L_BASE + index / N_COUNT, V_BASE + index % N_COUNT / T_COUNT];
        let trailing = index % T_COUNT;
        (
            open.map(scalar),
            (trailing != 0).then(|| scalar(T_BASE + trailing)),
        )
    })
}

/// Emits the full decomposition of `c`, canonical or, when
/// `compatibility`, compatibility, which is `c` itself when it has none.
/// O(decomposition length).
pub fn decompose(c: char, compatibility: bool, mut emit: impl FnMut(char)) {
    if let Some((open, trailing)) = jamo(c) {
        return open.into_iter().chain(trailing).for_each(emit);
    }
    let entry = Fate::of(c).entry();
    let parts = parts(entry);
    if parts.is_empty() || !compatibility && entry & data::CANONICAL == 0 {
        emit(c);
    } else if compatibility && entry & data::DIFFERS != 0 {
        parts
            .chars()
            .for_each(|part| decompose(part, true, &mut emit as &mut dyn FnMut(char)));
    } else {
        parts.chars().for_each(emit);
    }
}

/// The canonical decomposition mapping of `c`, one step and not
/// recursive, as `UnicodeData.txt` gives it: a pair, or a singleton with
/// `None` second; `None` when `c` has no canonical mapping. A Hangul LV or
/// LVT syllable splits into its leading part and its last jamo, as
/// Unicode's algorithm composes them. O(1).
pub fn decompose_once(c: char) -> Option<(char, Option<char>)> {
    let fate = Fate::of(c);
    if fate.0 < data::HANGUL {
        return None;
    }
    if let Some(([leading, vowel], trailing)) = jamo(c) {
        return Some(match trailing {
            Some(trailing) => (compose(leading, vowel)?, Some(trailing)),
            None => (leading, Some(vowel)),
        });
    }
    let entry = fate.entry();
    if entry & data::CANONICAL == 0 {
        return None;
    }
    let mut parts = parts(entry).chars();
    let last = if entry & data::SINGLE == 0 {
        parts.next_back()
    } else {
        None
    };
    let first = parts.next()?;
    let first = parts.try_fold(first, compose).or_else(|| {
        let mut firsts = data::FIRSTS.iter();
        firsts.find(|(of, _)| *of == c).map(|&(_, first)| first)
    })?;
    Some((first, last))
}

/// The primary composite of `first` and `second`, if any. O(log k) for the
/// k composites `first` starts.
pub fn compose(first: char, second: char) -> Option<char> {
    let (one, two) = (u32::from(first), u32::from(second));
    let l = one.wrapping_sub(L_BASE);
    let v = two.wrapping_sub(V_BASE);
    if l < L_COUNT && v < V_COUNT {
        return char::from_u32(S_BASE + (l * V_COUNT + v) * T_COUNT);
    }
    let s = one.wrapping_sub(S_BASE);
    let t = two.wrapping_sub(T_BASE);
    if s < S_COUNT && s % T_COUNT == 0 && t > 0 && t < T_COUNT {
        return char::from_u32(one + t);
    }
    let entry = usize::from(Fate::of(first).0.checked_sub(data::ENTRY)?);
    let [start, end] = *data::STARTS.get(entry..entry + 2)? else {
        return None;
    };
    let pairs = &data::COMPOSITES[usize::from(start)..usize::from(end)];
    let found = pairs.binary_search_by_key(&second, |pair| pair.0);
    found.ok().map(|at| pairs[at].1)
}

/// Returns the index of the first non-ASCII byte in `bytes`, or `bytes.len()`.
/// O(n) bytes scanned.
#[inline]
fn skip_ascii(bytes: &[u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled for the build target.
    unsafe {
        skip_ascii_avx2(bytes)
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if bytes.len() >= 32 && crate::simd::Kernel::chosen().level() == crate::simd::Level::Avx2 {
            // SAFETY: `Kernel::chosen()` returned `Level::Avx2`, proving AVX2 support.
            unsafe { skip_ascii_avx2(bytes) }
        } else {
            skip_ascii_sse2(bytes)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        skip_ascii_u64(bytes)
    }
}

/// AVX2 32-byte ASCII prefix scan. O(n) bytes scanned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn skip_ascii_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_movemask_epi8};
    let mut i = 0;
    while i + 32 <= bytes.len() {
        // SAFETY: `i + 32 <= bytes.len()` ensures 32 valid bytes to read.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i).cast::<__m256i>()) };
        let mask = _mm256_movemask_epi8(chunk);
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 32;
    }
    while i < bytes.len() && bytes[i] < 0x80 {
        i += 1;
    }
    i
}

/// SSE2 16-byte ASCII prefix scan (baseline on all x86-64 targets).
/// O(n) bytes scanned.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn skip_ascii_sse2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_movemask_epi8};
    let mut i = 0;
    while i + 16 <= bytes.len() {
        // SAFETY: `i + 16 <= bytes.len()` ensures 16 valid bytes to read, and
        // SSE2 is baseline on all x86-64 targets.
        let mask = unsafe {
            let chunk = _mm_loadu_si128(bytes.as_ptr().add(i).cast::<__m128i>());
            _mm_movemask_epi8(chunk)
        };
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 16;
    }
    while i < bytes.len() && bytes[i] < 0x80 {
        i += 1;
    }
    i
}

/// Portable 8-byte ASCII prefix scan. O(n) bytes scanned.
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn skip_ascii_u64(bytes: &[u8]) -> usize {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().expect("8 bytes"));
        if word & 0x8080_8080_8080_8080 != 0 {
            break;
        }
        i += 8;
    }
    while i < bytes.len() && bytes[i] < 0x80 {
        i += 1;
    }
    i
}

/// Whether `text` is in `form`: whether [`normalize`] returns it as it is.
/// Scans any ASCII prefix with SIMD, then checks non-ASCII characters directly
/// through the 3-stage UTF-8 byte trie without `Places` pair false positives;
/// falls back to [`Walk`] only for decomposing entries or Hangul in NFD/NFKD.
/// O(n) up to the first change.
pub fn is_normalized(text: &str, form: Form) -> bool {
    let bytes = text.as_bytes();
    let start = skip_ascii(bytes);
    if start == bytes.len() {
        return true;
    }
    let set = data::set(form as usize);
    let (index, words, values) = (set.index, set.words, set.values);
    let composed = form.composed();
    let mut last_rank = 0u32;
    let mut prev_start = if start > 0 { start - 1 } else { usize::MAX };
    let mut at = start;
    while at < bytes.len() {
        let b0 = bytes[at];
        if b0 < 0x80 {
            prev_start = at;
            last_rank = 0;
            at += 1;
            continue;
        }
        // Valid UTF-8 guarantees the continuation bytes are in bounds.
        let (block, bit, len) = if b0 < 0xE0 {
            (
                usize::from(b0 & 0x1F),
                usize::from(bytes[at + 1] & 0x3F),
                2,
            )
        } else if b0 < 0xF0 {
            (
                (usize::from(b0 & 0x0F) << 6) | usize::from(bytes[at + 1] & 0x3F),
                usize::from(bytes[at + 2] & 0x3F),
                3,
            )
        } else {
            (
                (usize::from(b0 & 0x07) << 12)
                    | (usize::from(bytes[at + 1] & 0x3F) << 6)
                    | usize::from(bytes[at + 2] & 0x3F),
                usize::from(bytes[at + 3] & 0x3F),
                4,
            )
        };
        let Some(&slot) = index.get(block) else {
            prev_start = at;
            last_rank = 0;
            at += len;
            continue;
        };
        let slot = usize::from(slot);
        if (words[slot] >> bit) & 1 == 0 {
            prev_start = at;
            last_rank = 0;
            at += len;
            continue;
        }
        let fate = Fate(values[(slot << 6) | bit]);
        if fate.0 >= data::HANGUL {
            let fallback_start = if prev_start == usize::MAX {
                0
            } else {
                prev_start
            };
            let tail = &text[fallback_start..];
            let mut acts = Places::new(tail, &data::PAIRS[form as usize]);
            return acts.is_empty() || !Walk::new(tail, form).run(acts, true);
        }
        let rank = fate.rank();
        if rank != 0 && rank < last_rank {
            return false;
        }
        if composed
            && fate.second()
            && (last_rank == 0 || last_rank < rank)
            && prev_start != usize::MAX
        {
            let c = char::from_u32(((block << 6) | bit) as u32).unwrap_or_default();
            let prev = text[prev_start..].chars().next().unwrap_or_default();
            if compose(before(prev, rank), c).is_some() {
                return false;
            }
        }
        if rank == 0 {
            prev_start = at;
        }
        last_rank = rank;
        at += len;
    }
    true
}

/// `text` in `form`, borrowed when it already is. O(n log k), k the most
/// composites one starter has, a constant of the UCD.
pub fn normalize(text: &str, form: Form) -> Cow<'_, str> {
    let mut acts = Places::new(text, &data::PAIRS[form as usize]);
    if acts.is_empty() {
        return Cow::Borrowed(text);
    }
    let mut walk = Walk::new(text, form);
    walk.run(acts, false);
    walk.edit.finish()
}

/// A pass over a text from one character to the next that its form changes or
/// that may join the one before it.
struct Walk<'a> {
    text: &'a str,
    form: Form,
    /// The form of the text's first bytes.
    edit: Edit<'a>,
    /// The last characters rewritten, each with its class's rank.
    parts: Vec<(u32, char)>,
}

impl<'a> Walk<'a> {
    fn new(text: &'a str, form: Form) -> Walk<'a> {
        Walk {
            text,
            form,
            edit: Edit::new(text, 0),
            parts: Vec::new(),
        }
    }

    /// Whether anything changes, the form of the text in `edit` but for what
    /// follows the last change, `acts` finding its characters; or, to `check`, nothing but
    /// whether. O(n log k).
    fn run(&mut self, acts: Places, check: bool) -> bool {
        let mut acts = Scan::new(acts, data::set(self.form as usize));
        let (text, composed) = (self.text, self.form.composed());
        // The last starter that the form has, where the text has it, and where
        // its form does when it isn't there as it is; no starter stands for the one
        // before `start`.
        let (mut starter, mut start, mut written) = (None, 0, 0);
        // The rank that the last character ends with, 0 for that starter, and
        // where it ends.
        let (mut last, mut end) = (0, usize::MAX);
        while let Some(found) = acts.next() {
            let (at, mut next) = (found.start, found.end);
            let fate = Fate(found.value);
            let entry = fate.entry();
            if fate.joins(entry) {
                if at != end {
                    // The one before it is a starter that the form keeps.
                    (last, start, starter) = (0, at, None);
                }
                end = next;
                let rank = fate.rank();
                let [first, after] = span(entry);
                if first == after {
                    let ordered = rank >= last || rank == 0;
                    let mut composite = None;
                    if composed && fate.second() && (last == 0 || last < rank) {
                        let starter = self.starter(&mut starter, &mut start);
                        composite = compose(
                            before(starter, rank),
                            char::from_u32(found.c).unwrap_or_default(),
                        );
                    }
                    if ordered && composite.is_none() {
                        if rank == 0 {
                            (starter, start) =
                                (Some(char::from_u32(found.c).unwrap_or_default()), at);
                        }
                        last = rank;
                        continue;
                    }
                    if check {
                        return true;
                    }
                    if let Some(composite) = composite
                        && last == 0
                        && starter.is_some_and(|starter| rank >= ends(starter))
                    {
                        self.edit.back(start, written);
                        written = self.edit.copy(start);
                        self.edit.pass(next);
                        self.edit.push(composite);
                        starter = Some(composite);
                        continue;
                    }
                }
            } else {
                if check {
                    return true;
                }
                (start, written, end) = (at, self.edit.copy(at), next);
                if fate.0 == data::HANGUL {
                    // Marks after them are put in order by themselves.
                    acts.pass(self.syllables(at));
                    end = usize::MAX;
                    continue;
                }
                // Its parts are its form, unless what follows joins them.
                if entry & data::DIFFERS == 0 && (!composed || entry & data::WHOLE != 0) {
                    self.edit.pass(next);
                    self.edit.put(data::PARTS, span(entry));
                    if composed {
                        starter = parts(entry).chars().next_back();
                    }
                    last = tail(entry);
                    continue;
                }
                starter = Some(char::from_u32(found.c).unwrap_or_default());
            }
            if composed {
                self.starter(&mut starter, &mut start);
            }
            next = self.rewrite(start);
            acts.pass(next);
            let form = self.parts.iter().map(|part| part.1);
            if form.eq(text[start..next].chars()) {
                continue;
            }
            if check {
                return true;
            }
            self.edit.back(start, written);
            self.edit.copy(start);
            self.edit.pass(next);
            self.edit.extend(self.parts.iter().map(|part| part.1));
        }
        self.edit.changed()
    }

    /// Decomposes the Hangul syllables that the text has one after the other from
    /// the byte `at` on, and returns where they end. O(syllables).
    fn syllables(&mut self, mut at: usize) -> usize {
        // The last bytes of the first jamo of each kind: U+1100 is E1 84 80,
        // U+1161 is E1 85 A1, and U+11A7 is E1 86 A7.
        while let Some(&[first @ 0xE0..0xF0, second, third]) =
            self.text.as_bytes()[at..].first_chunk()
        {
            let last = |byte: u8| u32::from(byte & 63);
            let c = u32::from(first & 15) << 12 | last(second) << 6 | last(third);
            let index = c.wrapping_sub(S_BASE);
            if index >= S_COUNT {
                break;
            }
            at += 3;
            self.edit.pass(at);
            let (leading, rest) = ((index / N_COUNT) as u8, index % N_COUNT);
            let [vowel, trailing] = [rest / T_COUNT, rest % T_COUNT].map(|n| n as u8);
            self.edit
                .push_bytes([0xE1, 0x84, 0x80 + leading, 0xE1, 0x85, 0xA1 + vowel]);
            if trailing != 0 {
                let of = 0x27 + trailing;
                self.edit.push_bytes([0xE1, 0x86 + of / 64, 0x80 + of % 64]);
            }
        }
        at
    }

    /// `starter`, or the character before `start`, if any, which it then is, and
    /// `start` where it starts. O(1).
    fn starter(&self, starter: &mut Option<char>, start: &mut usize) -> char {
        *starter.get_or_insert_with(|| {
            let before = self.text[..*start].chars().next_back();
            *start -= before.map_or(0, char::len_utf8);
            before.unwrap_or_default()
        })
    }

    /// Makes `parts` the form of the characters from `start` up to the next that
    /// joins none before it: decomposed, put in canonical order, and composed.
    /// Returns where they end. O(m log k) for m characters. Kept apart: within
    /// [`Walk::run`] it costs every text 2 % more instructions.
    #[inline(never)]
    fn rewrite(&mut self, start: usize) -> usize {
        self.parts.clear();
        let mut chars = self.text[start..].chars();
        let mut c = chars.next();
        let mut end = start;
        while let Some(whole) = c {
            decompose(whole, self.form.compatibility(), |part| {
                self.parts.push((Fate::of(part).rank(), part));
            });
            end = self.text.len() - chars.as_str().len();
            let joins = |fate: Fate| fate.joins(fate.entry());
            c = chars.next().filter(|&c| joins(Fate::of(c)));
        }
        for marks in self.parts.split_mut(|part| part.0 == 0) {
            // Of at most 56 classes, so linear in the marks.
            marks.sort_by_key(|mark| mark.0);
        }
        if self.form.composed() {
            compose_all(&mut self.parts);
        }
        end
    }
}

/// The rank of the class that `c`, a starter or a composite, ends with when
/// canonically decomposed. O(1).
fn ends(c: char) -> u32 {
    let entry = Fate::of(c).entry();
    if entry & data::CANONICAL != 0 {
        tail(entry)
    } else {
        0
    }
}

/// What of the starter `c` stands before a mark of `rank` in canonical order:
/// all of it when the rank is 0, that of another starter. O(marks of `c`).
fn before(mut c: char, rank: u32) -> char {
    while rank != 0
        && ends(c) > rank
        && let Some((first, _)) = decompose_once(c)
    {
        c = first;
    }
    c
}

/// The canonical composition algorithm (UAX #15, D117) over decomposed,
/// ordered characters with their classes' ranks, in place. O(n log k) for
/// starters of at most k composites.
fn compose_all(chars: &mut Vec<(u32, char)>) {
    // The last starter kept, and the rank of the last character kept: the
    // starter's 0, or that of a mark after it, which blocks composition with it
    // for a rank up to its own.
    let (mut kept, mut starter, mut last) = (0, None::<usize>, 0);
    for read in 0..chars.len() {
        let (rank, c) = chars[read];
        if let Some(at) = starter.filter(|_| last == 0 || last < rank)
            && let Some(composite) = compose(chars[at].1, c)
        {
            chars[at].1 = composite;
            continue;
        }
        if rank == 0 {
            starter = Some(kept);
        }
        last = rank;
        chars[kept] = (rank, c);
        kept += 1;
    }
    chars.truncate(kept);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode::props;

    const FORMS: [Form; 4] = [Form::Nfc, Form::Nfd, Form::Nfkc, Form::Nfkd];

    /// UAX #15's algorithm as it states it, over the whole text: decomposed,
    /// each pair of marks out of order exchanged, and each character composed
    /// with the last starter unless blocked. O(n²).
    fn model(text: &str, form: Form) -> String {
        let class = |c: char| props::get(c).canonical_combining_class;
        let mut chars = Vec::new();
        for c in text.chars() {
            decompose(c, form.compatibility(), |part| chars.push(part));
        }
        for end in 1..chars.len() {
            for at in (0..end).rev() {
                let (before, own) = (class(chars[at]), class(chars[at + 1]));
                if own == 0 || before <= own {
                    break;
                }
                chars.swap(at, at + 1);
            }
        }
        let mut out: Vec<char> = Vec::new();
        for c in chars {
            let starter = out.iter().rposition(|&kept| class(kept) == 0);
            let composite = starter.filter(|_| form.composed()).and_then(|at| {
                let mut between = out[at + 1..].iter().map(|&kept| class(kept));
                let blocked = between.any(|kept| kept >= class(c));
                compose(out[at], c)
                    .filter(|_| !blocked)
                    .map(|whole| (at, whole))
            });
            match composite {
                Some((at, whole)) => out[at] = whole,
                None => out.push(c),
            }
        }
        out.into_iter().collect()
    }

    #[track_caller]
    fn check(text: &str) {
        for form in FORMS {
            let (found, expected) = (normalize(text, form), model(text, form));
            assert_eq!(found, expected, "{form:?} of {text:?}");
            let same = matches!(found, Cow::Borrowed(_));
            assert_eq!(same, expected == text, "{form:?} of {text:?} borrowed");
            assert_eq!(is_normalized(text, form), same, "{form:?} of {text:?}");
        }
    }

    #[test]
    fn each_form_is_what_the_rules_give() {
        let every: Vec<char> = ('\0'..=char::MAX).collect();
        let acts = |c: &char| {
            FORMS
                .iter()
                .any(|&form| model(&c.to_string(), form) != c.to_string())
        };
        let own: Vec<char> = every.iter().copied().filter(acts).collect();
        let marks = |c: &char| props::get(*c).canonical_combining_class != 0;
        let marks: Vec<char> = every.iter().copied().filter(marks).collect();
        // The second characters of composites, and the first with them.
        let pairs = data::COMPOSITES.iter();
        let seconds: Vec<char> = pairs.flat_map(|pair| [pair.0, pair.1]).collect();
        let jamo: Vec<char> = ('\u{1100}'..'\u{1200}')
            .chain('\u{AC00}'..'\u{AC40}')
            .collect();
        let plain: Vec<char> = "ae σн 中ا\u{915}\u{1F600}".chars().collect();
        let kept = every.iter().filter(|c| !acts(c));
        check(&kept.collect::<String>());
        for c in &own {
            check(&c.to_string());
            check(&format!("a{c}\u{323}\u{301}"));
        }
        let mut state = 1u32;
        let mut random = |n: usize| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (state >> 16) as usize % n
        };
        for _ in 0..100_000 {
            let text: String = (0..1 + random(9))
                .map(|_| {
                    let of = [&own, &marks, &seconds, &seconds, &jamo, &plain][random(6)];
                    let c = of[random(of.len())];
                    // Now and then after a stretch that each form keeps.
                    let stretch = random(24).checked_sub(20).map_or(0, |of| 9 * of);
                    format!("{}{c}", &"plain text of 1, 2 or 3 steps"[..stretch])
                })
                .collect();
            check(&text);
        }
    }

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

    /// Also where one run is almost the whole text, or the first character grows
    /// most.
    #[test]
    fn a_form_has_room_for_little_more_than_itself() {
        for (first, rest) in [
            ("a", "\u{344}"),
            ("a", "\u{301}\u{323}"),
            ("a", "\u{AC01}"),
            ("a", "\u{FDFA}"),
            ("\u{FDFA}", " plain"),
        ] {
            let text = first.to_owned() + &rest.repeat(10_000);
            for form in FORMS {
                if let Cow::Owned(form) = normalize(&text, form) {
                    let (room, length) = (form.capacity(), form.len());
                    assert!(room <= length + length / 8, "{room} for {length}");
                }
            }
        }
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
        assert!(is_normalized("é", Form::Nfc) && !is_normalized("é", Form::Nfd));
        assert!(!is_normalized("e\u{301}", Form::Nfc));
        // A mark that composes with others is in the form after a letter it
        // composes with not.
        assert!(is_normalized("q\u{301}", Form::Nfc));
        // U+0DDA is U+0DD9 and a virama, which keeps U+0DCF from the U+0DD9 that
        // it composes with.
        assert!(is_normalized("\u{DDA}\u{DCF}", Form::Nfc));
        assert!(is_normalized("a\u{323}\u{307}", Form::Nfd));
        assert!(!is_normalized("a\u{307}\u{323}", Form::Nfd));
        // Devanagari nukta (U+093C) after क (U+0915) stays NFC because U+0958 is
        // a composition exclusion; virama (U+094D, ccc 9) follows cleanly.
        assert!(is_normalized("\u{915}\u{93C}", Form::Nfc));
        assert!(is_normalized("\u{915}\u{93C}\u{94D}\u{915}", Form::Nfc));
        assert!(!is_normalized("\u{915}\u{94D}\u{93C}", Form::Nfc));
        assert!(is_normalized("abc\u{915}\u{93C}def", Form::Nfc));
        assert!(!is_normalized("é\u{323}", Form::Nfc));
    }
}
