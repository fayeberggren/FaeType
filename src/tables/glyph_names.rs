//! Glyph names, both ways: those of a CFF font's charset, or else of `post`
//! (OpenType 1.9.1, `post`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::cff::{self, Index as CffIndex};
use super::{Reader, u16_at, u32_at};

/// The longest name read, in bytes, which is the longest that `post` can
/// hold; a CFF string over it names nothing, so that strings overlapping in
/// a small table cannot make much of it.
pub(crate) const MAX_NAME: usize = 255;

/// Compares two byte slices lexicographically at compile time. O(min(|a|, |b|)).
pub(crate) const fn bytes_cmp(a: &[u8], b: &[u8]) -> core::cmp::Ordering {
    let mut i = 0;
    let len = if a.len() < b.len() { a.len() } else { b.len() };
    while i < len {
        if a[i] < b[i] {
            return core::cmp::Ordering::Less;
        }
        if a[i] > b[i] {
            return core::cmp::Ordering::Greater;
        }
        i += 1;
    }
    if a.len() < b.len() {
        core::cmp::Ordering::Less
    } else if a.len() > b.len() {
        core::cmp::Ordering::Greater
    } else {
        core::cmp::Ordering::Equal
    }
}

/// Returns indices `0..N` sorted lexicographically by `names[i]`. O(N²) at
/// compile time.
pub(crate) const fn sort_indices<const N: usize>(names: &[&[u8]; N]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut i = 0;
    while i < N {
        out[i] = i as u16;
        i += 1;
    }
    let mut i = 1;
    while i < N {
        let key = out[i];
        let mut j = i;
        while j > 0 {
            let prev = out[j - 1];
            if matches!(
                bytes_cmp(names[prev as usize], names[key as usize]),
                core::cmp::Ordering::Greater
            ) {
                out[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        out[j] = key;
        i += 1;
    }
    out
}

/// Binary searches `sorted` (indices into `names`) for `target`. O(log N).
#[inline]
pub(crate) fn find_static<const N: usize>(
    names: &[&[u8]; N],
    sorted: &[u16; N],
    target: &[u8],
) -> Option<u16> {
    let (mut low, mut high) = (0usize, N);
    while low < high {
        let mid = low.midpoint(high);
        let id = sorted[mid];
        match names[usize::from(id)].cmp(target) {
            core::cmp::Ordering::Less => low = mid + 1,
            core::cmp::Ordering::Greater => high = mid,
            core::cmp::Ordering::Equal => return Some(id),
        }
    }
    None
}

/// Compact open-addressed reverse map from glyph name bytes to first glyph ID.
/// Stores `glyph + 1` in each slot (0 means empty), verifying against the
/// underlying zero-copy name source.
#[derive(Clone, Debug)]
struct ReverseMap {
    slots: Box<[u32]>,
    mask: usize,
}

impl ReverseMap {
    /// FNV-1a 64-bit hash of `bytes`. O(|bytes|).
    #[inline]
    fn hash(bytes: &[u8]) -> usize {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        h as usize
    }

    /// Builds a reverse map for `count` glyphs using `name_of`. O(g × b) for g
    /// glyphs of average name length b.
    fn build<'a>(count: u16, mut name_of: impl FnMut(u16) -> Option<&'a [u8]>) -> ReverseMap {
        let cap = (usize::from(count).saturating_mul(4) / 3)
            .max(16)
            .next_power_of_two();
        let mut slots = vec![0u32; cap].into_boxed_slice();
        let mask = cap - 1;
        for glyph in 0..count {
            let Some(name) = name_of(glyph) else {
                continue;
            };
            if name.is_empty() || name.len() > MAX_NAME {
                continue;
            }
            let mut idx = Self::hash(name) & mask;
            loop {
                let entry = slots[idx];
                if entry == 0 {
                    slots[idx] = u32::from(glyph) + 1;
                    break;
                }
                if name_of((entry - 1) as u16) == Some(name) {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        ReverseMap { slots, mask }
    }

    /// Finds the first glyph whose name equals `target`. O(1) expected.
    #[inline]
    fn get<'a>(&self, target: &[u8], name_of: impl Fn(u16) -> Option<&'a [u8]>) -> Option<u16> {
        let mut idx = Self::hash(target) & self.mask;
        loop {
            let entry = self.slots[idx];
            if entry == 0 {
                return None;
            }
            let glyph = (entry - 1) as u16;
            if name_of(glyph) == Some(target) {
                return Some(glyph);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Backing representation for [`GlyphNames`].
enum Source<'a> {
    #[cfg(test)]
    List(Vec<&'a [u8]>),
    Post1 {
        count: u16,
    },
    Post2 {
        count: u16,
        indices: &'a [u8],
        strings: &'a [u8],
        seen_extra: AtomicBool,
        extra: OnceLock<Box<[u32]>>,
    },
    Post25 {
        count: u16,
        moves: &'a [u8],
    },
    Cff {
        data: &'a [u8],
        count: u16,
        charset: u32,
        strings: CffIndex,
        seen_name: AtomicBool,
        runs: OnceLock<cff::CharsetRuns>,
    },
}

impl Clone for Source<'_> {
    fn clone(&self) -> Self {
        match self {
            #[cfg(test)]
            Source::List(names) => Source::List(names.clone()),
            Source::Post1 { count } => Source::Post1 { count: *count },
            Source::Post2 {
                count,
                indices,
                strings,
                seen_extra,
                extra,
            } => Source::Post2 {
                count: *count,
                indices,
                strings,
                seen_extra: AtomicBool::new(seen_extra.load(Ordering::Relaxed)),
                extra: match extra.get() {
                    Some(v) => OnceLock::from(v.clone()),
                    None => OnceLock::new(),
                },
            },
            Source::Post25 { count, moves } => Source::Post25 {
                count: *count,
                moves,
            },
            Source::Cff {
                data,
                count,
                charset,
                strings,
                seen_name,
                runs,
            } => Source::Cff {
                data,
                count: *count,
                charset: *charset,
                strings: *strings,
                seen_name: AtomicBool::new(seen_name.load(Ordering::Relaxed)),
                runs: match runs.get() {
                    Some(v) => OnceLock::from(v.clone()),
                    None => OnceLock::new(),
                },
            },
        }
    }
}

impl std::fmt::Debug for Source<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(test)]
            Source::List(names) => f.debug_tuple("List").field(&names.len()).finish(),
            Source::Post1 { count } => f.debug_struct("Post1").field("count", count).finish(),
            Source::Post2 { count, .. } => f.debug_struct("Post2").field("count", count).finish(),
            Source::Post25 { count, .. } => f.debug_struct("Post25").field("count", count).finish(),
            Source::Cff { count, charset, .. } => f
                .debug_struct("Cff")
                .field("count", count)
                .field("charset", charset)
                .finish(),
        }
    }
}

/// The names of a font's glyphs. They are bytes, as in the font, which for
/// most are ASCII.
pub struct GlyphNames<'a> {
    source: Source<'a>,
    /// Set on the first [`GlyphNames::glyph`] call so the reverse index is
    /// only built starting on the second lookup.
    seen_glyph: AtomicBool,
    /// Compact reverse index built lazily on the second+ [`GlyphNames::glyph`]
    /// lookup.
    reverse: OnceLock<ReverseMap>,
}

impl Clone for GlyphNames<'_> {
    fn clone(&self) -> Self {
        GlyphNames {
            source: self.source.clone(),
            seen_glyph: AtomicBool::new(self.seen_glyph.load(Ordering::Relaxed)),
            reverse: match self.reverse.get() {
                Some(r) => OnceLock::from(r.clone()),
                None => OnceLock::new(),
            },
        }
    }
}

impl std::fmt::Debug for GlyphNames<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlyphNames")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl<'a> GlyphNames<'a> {
    /// Wraps `source` with no heap allocations. O(1).
    fn from_source(source: Source<'a>) -> GlyphNames<'a> {
        GlyphNames {
            source,
            seen_glyph: AtomicBool::new(false),
            reverse: OnceLock::new(),
        }
    }

    /// The glyphs named `names`, from glyph 0 on, empty for one without a
    /// name. O(1).
    #[cfg(test)]
    pub(crate) fn new(names: Vec<&'a [u8]>) -> GlyphNames<'a> {
        GlyphNames::from_source(Source::List(names))
    }

    /// Zero-copy names from a `post` table for `count` glyphs. `None` for a
    /// version without names or a truncated table header. O(1).
    pub(crate) fn from_post(data: &'a [u8], count: u16) -> Option<GlyphNames<'a>> {
        if data.len() < 32 {
            return None;
        }
        let version = u32_at(data, 0).ok()?;
        match version {
            0x0001_0000 => Some(GlyphNames::from_source(Source::Post1 {
                count: count.min(MACINTOSH_NAMES.len() as u16),
            })),
            0x0002_0000 => {
                let listed = usize::from(u16_at(data, 32).ok()?);
                let idx_end = 34usize.checked_add(2 * listed)?;
                let indices = data.get(34..idx_end)?;
                let strings = data.get(idx_end..)?;
                let count = count.min(listed as u16);
                Some(GlyphNames::from_source(Source::Post2 {
                    count,
                    indices,
                    strings,
                    seen_extra: AtomicBool::new(false),
                    extra: OnceLock::new(),
                }))
            }
            0x0002_5000 | 0x0002_8000 => {
                let listed = usize::from(u16_at(data, 32).ok()?);
                let moves = data.get(34..34usize.checked_add(listed)?)?;
                let count = count.min(listed as u16);
                Some(GlyphNames::from_source(Source::Post25 { count, moves }))
            }
            _ => None,
        }
    }

    /// Zero-copy names from a name-keyed `CFF ` table's charset and string
    /// INDEX. O(1).
    pub(crate) fn from_cff(
        data: &'a [u8],
        count: u16,
        charset: u32,
        strings: CffIndex,
    ) -> GlyphNames<'a> {
        GlyphNames::from_source(Source::Cff {
            data,
            count,
            charset,
            strings,
            seen_name: AtomicBool::new(false),
            runs: OnceLock::new(),
        })
    }

    /// Number of glyphs represented by this table. O(1).
    fn count(&self) -> u16 {
        match &self.source {
            #[cfg(test)]
            Source::List(names) => names.len().min(usize::from(u16::MAX)) as u16,
            Source::Post1 { count }
            | Source::Post2 { count, .. }
            | Source::Post25 { count, .. }
            | Source::Cff { count, .. } => *count,
        }
    }

    /// Raw name lookup for `glyph`, returning `None` if absent, empty, or
    /// exceeding [`MAX_NAME`] (for CFF strings).
    fn name_raw(&self, glyph: u16) -> Option<&'a [u8]> {
        match &self.source {
            #[cfg(test)]
            Source::List(names) => {
                let name = *names.get(usize::from(glyph))?;
                (!name.is_empty()).then_some(name)
            }
            Source::Post1 { count } => {
                if glyph >= *count {
                    return None;
                }
                MACINTOSH_NAMES.get(usize::from(glyph)).copied()
            }
            Source::Post2 {
                count,
                indices,
                strings,
                seen_extra,
                extra,
            } => {
                if glyph >= *count {
                    return None;
                }
                let at = 2 * usize::from(glyph);
                let idx = u16::from_be_bytes([*indices.get(at)?, *indices.get(at + 1)?]);
                if usize::from(idx) < MACINTOSH_NAMES.len() {
                    return Some(MACINTOSH_NAMES[usize::from(idx)]);
                }
                let extra_idx = usize::from(idx) - MACINTOSH_NAMES.len();
                let name = if let Some(offsets) = extra.get() {
                    post_string_at(strings, *offsets.get(extra_idx)?)
                } else if !seen_extra.swap(true, Ordering::Relaxed) {
                    post_string_walk(strings, extra_idx)
                } else {
                    let offsets = extra.get_or_init(|| post_string_offsets(strings));
                    post_string_at(strings, *offsets.get(extra_idx)?)
                }?;
                (!name.is_empty()).then_some(name)
            }
            Source::Post25 { count, moves } => {
                if glyph >= *count {
                    return None;
                }
                let idx = i32::from(glyph) + i32::from(*moves.get(usize::from(glyph))? as i8);
                let idx = usize::try_from(idx).ok()?;
                MACINTOSH_NAMES.get(idx).copied()
            }
            Source::Cff {
                data,
                count,
                charset,
                strings,
                seen_name,
                runs,
            } => {
                if glyph >= *count {
                    return None;
                }
                let sid = if let Some(runs) = runs.get() {
                    runs.id_of(glyph)?
                } else if !seen_name.swap(true, Ordering::Relaxed) {
                    cff::charset_id_at(data, *count, *charset, glyph)?
                } else {
                    let runs = runs.get_or_init(|| cff::CharsetRuns::parse(data, *count, *charset));
                    runs.id_of(glyph)?
                };
                let name = cff::string_by_sid(data, *strings, sid);
                (!name.is_empty()).then_some(name)
            }
        }
    }

    /// The name of `glyph`, `None` for one without. O(1) for `post` v1/v2.5
    /// and standard names; O(r) or O(log r) for CFF charsets; O(k) for `post`
    /// v2 extra names on first lookup, O(1) once indexed.
    pub fn name(&self, glyph: u16) -> Option<&'a [u8]> {
        self.name_raw(glyph)
    }

    /// Single-pass zero-allocation reverse lookup for the first glyph named
    /// `name`.
    fn glyph_scan(&self, name: &[u8]) -> Option<u16> {
        match &self.source {
            #[cfg(test)]
            Source::List(names) => names
                .iter()
                .position(|&n| n == name)
                .and_then(|i| u16::try_from(i).ok()),
            Source::Post1 { count } => {
                let id = find_static(&MACINTOSH_NAMES, &MACINTOSH_SORTED, name)?;
                (id < *count).then_some(id)
            }
            Source::Post2 {
                count,
                indices,
                strings,
                ..
            } => {
                let target = match find_static(&MACINTOSH_NAMES, &MACINTOSH_SORTED, name) {
                    Some(id) => id,
                    None => {
                        if name.len() > MAX_NAME {
                            return None;
                        }
                        let extra_idx = post_find_string(strings, name)?;
                        (MACINTOSH_NAMES.len() + extra_idx) as u16
                    }
                };
                let needle = target.to_be_bytes();
                let chunks = indices.as_chunks::<2>().0;
                let limit = usize::from(*count).min(chunks.len());
                chunks[..limit]
                    .iter()
                    .position(|&pair| pair == needle)
                    .map(|g| g as u16)
            }
            Source::Post25 { count, moves } => {
                let target = i32::from(find_static(&MACINTOSH_NAMES, &MACINTOSH_SORTED, name)?);
                let limit = usize::from(*count).min(moves.len());
                (0..limit).find_map(|g| {
                    let idx = g as i32 + i32::from(moves[g] as i8);
                    (idx == target).then_some(g as u16)
                })
            }
            Source::Cff {
                data,
                count,
                charset,
                strings,
                runs,
                ..
            } => {
                if name.len() > MAX_NAME {
                    return None;
                }
                if let Some(sid) = cff::find_standard_sid(name) {
                    return if let Some(runs) = runs.get() {
                        runs.glyph_of(sid)
                    } else {
                        cff::charset_glyph_of(data, *count, *charset, sid)
                    };
                }
                let mut found = None;
                cff::for_each_charset(data, *count, *charset, |glyph, sid| {
                    if sid >= cff::STANDARD_NAMES.len() as u16
                        && cff::string_by_sid(data, *strings, sid) == name
                    {
                        found = Some(glyph);
                        return false;
                    }
                    true
                });
                found
            }
        }
    }

    /// Ensures CFF charset runs or `post` v2 extra string offsets are cached
    /// before building the reverse map so `name_raw` runs in O(1)/O(log r).
    fn warm_for_reverse(&self) {
        match &self.source {
            Source::Post2 { strings, extra, .. } => {
                extra.get_or_init(|| post_string_offsets(strings));
            }
            Source::Cff {
                data,
                count,
                charset,
                runs,
                ..
            } => {
                runs.get_or_init(|| cff::CharsetRuns::parse(data, *count, *charset));
            }
            _ => {}
        }
    }

    /// The glyph named `name`, the first of several, `None` when no glyph
    /// is. The first lookup scans zero-copy (0 heap bytes); subsequent lookups
    /// build and use a compact reverse index in O(1) expected time.
    pub fn glyph(&self, name: &[u8]) -> Option<u16> {
        if name.is_empty() {
            return None;
        }
        if let Some(reverse) = self.reverse.get() {
            return reverse.get(name, |g| self.name_raw(g));
        }
        if !self.seen_glyph.swap(true, Ordering::Relaxed) {
            return self.glyph_scan(name);
        }
        self.warm_for_reverse();
        let reverse = self
            .reverse
            .get_or_init(|| ReverseMap::build(self.count(), |g| self.name_raw(g)));
        reverse.get(name, |g| self.name_raw(g))
    }
}

/// Maximum number of extra strings addressable by a 16-bit `post` v2 index.
const MAX_POST_EXTRA: usize = (u16::MAX as usize) + 1 - MACINTOSH_NAMES.len();

/// Reads the Pascal string starting at byte offset `at` inside `strings`. O(1).
#[inline]
fn post_string_at(strings: &[u8], at: u32) -> Option<&[u8]> {
    let at = at as usize;
    let len = usize::from(*strings.get(at)?);
    strings.get(at + 1..at + 1 + len)
}

/// Walks `strings` to return the `target`-th Pascal string without allocating.
/// O(target).
fn post_string_walk(strings: &[u8], target: usize) -> Option<&[u8]> {
    if target >= MAX_POST_EXTRA {
        return None;
    }
    let mut at = 0usize;
    for i in 0..=target {
        let len = usize::from(*strings.get(at)?);
        let start = at + 1;
        let end = start.checked_add(len)?;
        if end > strings.len() {
            return None;
        }
        if i == target {
            return Some(&strings[start..end]);
        }
        at = end;
    }
    None
}

/// Scans `strings` for the first Pascal string equal to `target`, returning
/// its 0-based extra-string index. O(s) for s bytes of `strings`.
fn post_find_string(strings: &[u8], target: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    for i in 0..MAX_POST_EXTRA {
        let len = usize::from(*strings.get(at)?);
        let start = at + 1;
        let end = start.checked_add(len)?;
        if end > strings.len() {
            return None;
        }
        if &strings[start..end] == target {
            return Some(i);
        }
        at = end;
    }
    None
}

/// Builds a compact array of byte offsets for every readable Pascal string in
/// `strings` (up to [`MAX_POST_EXTRA`]). O(s) for s bytes of `strings`.
fn post_string_offsets(strings: &[u8]) -> Box<[u32]> {
    let mut offsets = Vec::new();
    let mut at = 0usize;
    while offsets.len() < MAX_POST_EXTRA {
        let Some(&len) = strings.get(at) else {
            break;
        };
        let Some(end) = at.checked_add(1 + usize::from(len)) else {
            break;
        };
        if end > strings.len() {
            break;
        }
        offsets.push(at as u32);
        at = end;
    }
    offsets.into_boxed_slice()
}

/// The names that the `post` table `data` gives `count` glyphs, as far as
/// it goes, empty for a glyph it names by a string it lacks. `None` for a
/// version without names. O(d + g) for d bytes and g glyphs.
pub(crate) fn post(data: &[u8], count: u16) -> Option<Vec<&[u8]>> {
    let mut strings: Vec<&[u8]> = MACINTOSH_NAMES.to_vec();
    let mut reader = Reader::at(data, 32).ok()?;
    let version = u32_at(data, 0).ok()?;
    if version == 0x0001_0000 {
        strings.truncate(count.into());
        return Some(strings);
    }
    let listed = usize::from(reader.u16().ok()?);
    let indices: Vec<i32> = match version {
        0x0002_0000 => {
            let indices = reader.bytes(2 * listed).ok()?.chunks_exact(2);
            // An index of 16 bits reaches no further string.
            while strings.len() <= usize::from(u16::MAX)
                && let Ok(length) = reader.u8()
                && let Ok(name) = reader.bytes(length.into())
            {
                strings.push(name);
            }
            indices
                .map(|index| u16::from_be_bytes([index[0], index[1]]).into())
                .collect()
        }
        // 2.5, as OpenType writes a version and as a 16.16 number, has the
        // Macintosh glyphs in another order: how far each is moved.
        0x0002_5000 | 0x0002_8000 => {
            let moves = reader.bytes(listed).ok()?;
            (0..)
                .zip(moves)
                .map(|(glyph, &by)| glyph + i32::from(by as i8))
                .collect()
        }
        _ => return None,
    };
    let string = |index: i32| strings.get(usize::try_from(index).ok()?).copied();
    let names = indices.into_iter().take(count.into());
    Some(
        names
            .map(|index| string(index).unwrap_or_default())
            .collect(),
    )
}

/// The 258 standard Macintosh glyph names (Apple, TrueType Reference Manual,
/// `post`, format 1) as a compile-time byte-slice table.
pub(crate) const MACINTOSH_NAMES: [&[u8]; 258] = [
    b".notdef",
    b".null",
    b"nonmarkingreturn",
    b"space",
    b"exclam",
    b"quotedbl",
    b"numbersign",
    b"dollar",
    b"percent",
    b"ampersand",
    b"quotesingle",
    b"parenleft",
    b"parenright",
    b"asterisk",
    b"plus",
    b"comma",
    b"hyphen",
    b"period",
    b"slash",
    b"zero",
    b"one",
    b"two",
    b"three",
    b"four",
    b"five",
    b"six",
    b"seven",
    b"eight",
    b"nine",
    b"colon",
    b"semicolon",
    b"less",
    b"equal",
    b"greater",
    b"question",
    b"at",
    b"A",
    b"B",
    b"C",
    b"D",
    b"E",
    b"F",
    b"G",
    b"H",
    b"I",
    b"J",
    b"K",
    b"L",
    b"M",
    b"N",
    b"O",
    b"P",
    b"Q",
    b"R",
    b"S",
    b"T",
    b"U",
    b"V",
    b"W",
    b"X",
    b"Y",
    b"Z",
    b"bracketleft",
    b"backslash",
    b"bracketright",
    b"asciicircum",
    b"underscore",
    b"grave",
    b"a",
    b"b",
    b"c",
    b"d",
    b"e",
    b"f",
    b"g",
    b"h",
    b"i",
    b"j",
    b"k",
    b"l",
    b"m",
    b"n",
    b"o",
    b"p",
    b"q",
    b"r",
    b"s",
    b"t",
    b"u",
    b"v",
    b"w",
    b"x",
    b"y",
    b"z",
    b"braceleft",
    b"bar",
    b"braceright",
    b"asciitilde",
    b"Adieresis",
    b"Aring",
    b"Ccedilla",
    b"Eacute",
    b"Ntilde",
    b"Odieresis",
    b"Udieresis",
    b"aacute",
    b"agrave",
    b"acircumflex",
    b"adieresis",
    b"atilde",
    b"aring",
    b"ccedilla",
    b"eacute",
    b"egrave",
    b"ecircumflex",
    b"edieresis",
    b"iacute",
    b"igrave",
    b"icircumflex",
    b"idieresis",
    b"ntilde",
    b"oacute",
    b"ograve",
    b"ocircumflex",
    b"odieresis",
    b"otilde",
    b"uacute",
    b"ugrave",
    b"ucircumflex",
    b"udieresis",
    b"dagger",
    b"degree",
    b"cent",
    b"sterling",
    b"section",
    b"bullet",
    b"paragraph",
    b"germandbls",
    b"registered",
    b"copyright",
    b"trademark",
    b"acute",
    b"dieresis",
    b"notequal",
    b"AE",
    b"Oslash",
    b"infinity",
    b"plusminus",
    b"lessequal",
    b"greaterequal",
    b"yen",
    b"mu",
    b"partialdiff",
    b"summation",
    b"product",
    b"pi",
    b"integral",
    b"ordfeminine",
    b"ordmasculine",
    b"Omega",
    b"ae",
    b"oslash",
    b"questiondown",
    b"exclamdown",
    b"logicalnot",
    b"radical",
    b"florin",
    b"approxequal",
    b"Delta",
    b"guillemotleft",
    b"guillemotright",
    b"ellipsis",
    b"nonbreakingspace",
    b"Agrave",
    b"Atilde",
    b"Otilde",
    b"OE",
    b"oe",
    b"endash",
    b"emdash",
    b"quotedblleft",
    b"quotedblright",
    b"quoteleft",
    b"quoteright",
    b"divide",
    b"lozenge",
    b"ydieresis",
    b"Ydieresis",
    b"fraction",
    b"currency",
    b"guilsinglleft",
    b"guilsinglright",
    b"fi",
    b"fl",
    b"daggerdbl",
    b"periodcentered",
    b"quotesinglbase",
    b"quotedblbase",
    b"perthousand",
    b"Acircumflex",
    b"Ecircumflex",
    b"Aacute",
    b"Edieresis",
    b"Egrave",
    b"Iacute",
    b"Icircumflex",
    b"Idieresis",
    b"Igrave",
    b"Oacute",
    b"Ocircumflex",
    b"apple",
    b"Ograve",
    b"Uacute",
    b"Ucircumflex",
    b"Ugrave",
    b"dotlessi",
    b"circumflex",
    b"tilde",
    b"macron",
    b"breve",
    b"dotaccent",
    b"ring",
    b"cedilla",
    b"hungarumlaut",
    b"ogonek",
    b"caron",
    b"Lslash",
    b"lslash",
    b"Scaron",
    b"scaron",
    b"Zcaron",
    b"zcaron",
    b"brokenbar",
    b"Eth",
    b"eth",
    b"Yacute",
    b"yacute",
    b"Thorn",
    b"thorn",
    b"minus",
    b"multiply",
    b"onesuperior",
    b"twosuperior",
    b"threesuperior",
    b"onehalf",
    b"onequarter",
    b"threequarters",
    b"franc",
    b"Gbreve",
    b"gbreve",
    b"Idotaccent",
    b"Scedilla",
    b"scedilla",
    b"Cacute",
    b"cacute",
    b"Ccaron",
    b"ccaron",
    b"dcroat",
];

/// Indices into [`MACINTOSH_NAMES`] sorted lexicographically at compile time.
pub(crate) const MACINTOSH_SORTED: [u16; 258] = sort_indices(&MACINTOSH_NAMES);

/// The names that Macintosh fonts have in their standard order (Apple,
/// TrueType Reference Manual, `post`, format 1).
pub(crate) const MACINTOSH: &str = "\
    .notdef .null nonmarkingreturn space exclam quotedbl numbersign dollar \
    percent ampersand quotesingle parenleft parenright asterisk plus comma \
    hyphen period slash zero one two three four five six seven eight nine \
    colon semicolon less equal greater question at A B C D E F G H I J K L M N \
    O P Q R S T U V W X Y Z bracketleft backslash bracketright asciicircum \
    underscore grave a b c d e f g h i j k l m n o p q r s t u v w x y z \
    braceleft bar braceright asciitilde Adieresis Aring Ccedilla Eacute Ntilde \
    Odieresis Udieresis aacute agrave acircumflex adieresis atilde aring \
    ccedilla eacute egrave ecircumflex edieresis iacute igrave icircumflex \
    idieresis ntilde oacute ograve ocircumflex odieresis otilde uacute ugrave \
    ucircumflex udieresis dagger degree cent sterling section bullet paragraph \
    germandbls registered copyright trademark acute dieresis notequal AE \
    Oslash infinity plusminus lessequal greaterequal yen mu partialdiff \
    summation product pi integral ordfeminine ordmasculine Omega ae oslash \
    questiondown exclamdown logicalnot radical florin approxequal Delta \
    guillemotleft guillemotright ellipsis nonbreakingspace Agrave Atilde \
    Otilde OE oe endash emdash quotedblleft quotedblright quoteleft quoteright \
    divide lozenge ydieresis Ydieresis fraction currency guilsinglleft \
    guilsinglright fi fl daggerdbl periodcentered quotesinglbase quotedblbase \
    perthousand Acircumflex Ecircumflex Aacute Edieresis Egrave Iacute \
    Icircumflex Idieresis Igrave Oacute Ocircumflex apple Ograve Uacute \
    Ucircumflex Ugrave dotlessi circumflex tilde macron breve dotaccent ring \
    cedilla hungarumlaut ogonek caron Lslash lslash Scaron scaron Zcaron \
    zcaron brokenbar Eth eth Yacute yacute Thorn thorn minus multiply \
    onesuperior twosuperior threesuperior onehalf onequarter threequarters \
    franc Gbreve gbreve Idotaccent Scedilla scedilla Cacute cacute Ccaron \
    ccaron dcroat";

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// A `post` table of `version` whose fields are followed by `rest`.
    fn table(version: u32, rest: &[u8]) -> Vec<u8> {
        [&version.to_be_bytes()[..], &[0; 28], rest].concat()
    }

    /// The names of a font of `count` glyphs with the `post` table `data`,
    /// as text.
    fn names(data: &[u8], count: u16) -> Vec<&str> {
        let names = post(data, count).unwrap().into_iter();
        names
            .map(|name| std::str::from_utf8(name).unwrap())
            .collect()
    }

    #[test]
    fn reads_the_names_of_every_version_of_post() {
        // The Macintosh order, whole and for fewer glyphs.
        let whole = names(&table(0x10000, &[]), 300).len();
        assert_eq!(whole, 258);
        let data = table(0x10000, &[]);
        assert_eq!(names(&data, 4)[1..], [".null", "nonmarkingreturn", "space"]);
        assert_eq!(names(&data, 258)[257], "dcroat");
        // Version 2: A (36), two strings, one that is not there, and more
        // glyphs than the font has.
        let mut rest = Bytes::default();
        rest.u16(6)
            .u16(0)
            .u16(36)
            .u16(259)
            .u16(258)
            .u16(260)
            .u16(37);
        rest.bytes(b"\x03f_i\x05A.alt\xffcut short");
        let data = table(0x20000, &rest.0);
        assert_eq!(names(&data, 5), [".notdef", "A", "A.alt", "f_i", ""]);
        assert_eq!(names(&data, 9).len(), 6);
        // Version 2.5, written both ways: A, B, and none before the first.
        for version in [0x25000, 0x28000] {
            let data = table(version, &[0, 4, 0, 35, 35, 256u16.wrapping_sub(4) as u8]);
            assert_eq!(names(&data, 4), [".notdef", "A", "B", ""]);
        }
        // Version 3 has no names, and a table cut short none that count.
        assert_eq!(post(&table(0x30000, &[]), 4), None);
        assert_eq!(post(&table(0x20000, &[0, 4, 0, 0]), 4), None);
        assert_eq!(post(&table(0x10000, &[])[..31], 4), None);
    }

    #[test]
    fn finds_the_first_glyph_of_a_name() {
        let names = GlyphNames::new(vec![b".notdef", b"A", b"", b"A", b"\xe9"]);
        assert_eq!(names.name(3), Some(&b"A"[..]));
        assert_eq!((names.name(2), names.name(5)), (None, None));
        assert_eq!(names.glyph(b"A"), Some(1));
        assert_eq!(names.glyph(b"\xe9"), Some(4));
        assert_eq!((names.glyph(b""), names.glyph(b"B")), (None, None));
    }

    #[test]
    fn reads_no_more_strings_than_an_index_reaches() {
        // 100.000 empty strings after the indices of two glyphs.
        let mut rest = Bytes::default();
        rest.u16(2).u16(65535).u16(258).bytes(&[0; 100_000]);
        rest.bytes(b"\x01x");
        assert_eq!(names(&table(0x20000, &rest.0), 2), ["", ""]);
    }

    #[test]
    fn macintosh_names_and_sorted_indices_match_spec_table() {
        let split: Vec<&[u8]> = MACINTOSH.split(' ').map(str::as_bytes).collect();
        assert_eq!(split.as_slice(), MACINTOSH_NAMES.as_slice());
        for pair in MACINTOSH_SORTED.windows(2) {
            let a = MACINTOSH_NAMES[usize::from(pair[0])];
            let b = MACINTOSH_NAMES[usize::from(pair[1])];
            assert!(a < b, "unsorted: {a:?} >= {b:?}");
        }
        for (id, &name) in MACINTOSH_NAMES.iter().enumerate() {
            assert_eq!(
                find_static(&MACINTOSH_NAMES, &MACINTOSH_SORTED, name),
                Some(id as u16)
            );
        }
    }

    #[test]
    fn lazy_glyph_names_agree_on_first_and_indexed_lookups() {
        // post v2 with duplicates, standard names, extra names, and missing index.
        let mut rest = Bytes::default();
        rest.u16(6)
            .u16(0)
            .u16(36)
            .u16(259)
            .u16(258)
            .u16(259)
            .u16(260);
        rest.bytes(b"\x03f_i\x05A.alt");
        let data = table(0x20000, &rest.0);
        let gn = GlyphNames::from_post(&data, 6).unwrap();
        assert_eq!(gn.name(0), Some(&b".notdef"[..]));
        assert_eq!(gn.name(1), Some(&b"A"[..]));
        assert_eq!(gn.name(2), Some(&b"A.alt"[..]));
        assert_eq!(gn.name(3), Some(&b"f_i"[..]));
        assert_eq!(gn.name(4), Some(&b"A.alt"[..]));
        assert_eq!(gn.name(5), None);
        // First glyph() call uses zero-alloc scan; second+ uses ReverseMap.
        assert_eq!(gn.glyph(b"A.alt"), Some(2));
        assert_eq!(gn.glyph(b"A.alt"), Some(2));
        assert_eq!(gn.glyph(b"f_i"), Some(3));
        assert_eq!(gn.glyph(b"A"), Some(1));
        assert_eq!(gn.glyph(b"missing"), None);
        // CFF format 1 with duplicate custom strings and a >255-byte string.
        let cff_data = super::super::cff::tests::Parts {
            charstrings: vec![vec![14]; 5],
            strings: vec![b"dup".to_vec(), b"dup".to_vec(), vec![b'x'; 256]],
            charset: vec![1, 1, 135, 2, 0, 34, 0],
            ..super::super::cff::tests::Parts::default()
        }
        .write();
        let (count, charset, strings) = super::super::cff::naming_header(&cff_data).unwrap();
        let cff_gn = GlyphNames::from_cff(&cff_data, count, charset, strings);
        assert_eq!(cff_gn.name(0), Some(&b".notdef"[..]));
        assert_eq!(cff_gn.name(1), Some(&b"dup"[..]));
        assert_eq!(cff_gn.name(2), Some(&b"dup"[..]));
        assert_eq!(cff_gn.name(3), None);
        assert_eq!(cff_gn.name(4), Some(&b"A"[..]));
        assert_eq!(cff_gn.glyph(b"dup"), Some(1));
        assert_eq!(cff_gn.glyph(b"dup"), Some(1));
        assert_eq!(cff_gn.glyph(b"A"), Some(4));
        assert_eq!(cff_gn.glyph(&[b'x'; 256]), None);
    }
}
