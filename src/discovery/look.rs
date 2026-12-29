//! The look of a query (`docs/design.md`, Discovery, Cache): every face that
//! matching and fallback give it before fallback's last step, for text of every
//! script and language, with what orders them and what drawing needs to know,
//! so that a program that asks what was asked before needs neither the index nor
//! the configuration.
//!
//! A look tells nothing of the text it was used for: what fallback's last step
//! gives a cluster that no face here covers is never in it.

use std::os::unix::ffi::OsStrExt;
use std::sync::Arc;

use super::files::{self, Files, FontFile};
use super::matching::{Chosen, HintStyle, Rendering};
use super::record::{Axes, MAX_FACES, MAX_FILE, MAX_SCRIPTS};
use super::store::{Corrupt, Reader, Writer};
use crate::tables::Tag;

/// The sorts of text whose faces differ by more than their order: any text
/// without an emoji presentation, that with one, and Chinese, Japanese, and
/// Korean by its row ([`super::matching::RunKind::sort`]).
pub(super) const SORTS: usize = 8;

/// The steps of fallback before the last.
pub(super) const STEPS: usize = 3;

/// The most faces a look lists, which bounds what a file can make of its size.
const MAX_PICKS: usize = 1 << 12;

/// A face that a query takes, with the style values chosen within it.
pub(super) struct Pick {
    pub file: Arc<FontFile>,
    pub index: u32,
    pub weight: f32,
    pub width: f32,
    pub slope: Chosen,
    pub axes: Axes,
    pub rendering: Rendering,
    /// Whether it has colour glyphs.
    pub colour: bool,
    pub morx_only: bool,
    /// Its script tags' start and length in [`Look::scripts`], ascending.
    pub scripts: (u32, u16),
}

/// The values of a [`Rendering`], as a file numbers them.
const HINT_STYLES: [Option<HintStyle>; 5] = [
    None,
    Some(HintStyle::None),
    Some(HintStyle::Slight),
    Some(HintStyle::Medium),
    Some(HintStyle::Full),
];
const BITMAPS: [Option<bool>; 3] = [None, Some(false), Some(true)];

impl Pick {
    /// Adds it to a file, its script tags `scripts`. O(its bytes).
    fn write(&self, scripts: &[Tag], out: &mut Writer) {
        let Rendering {
            hint_style,
            embedded_bitmap,
        } = self.rendering;
        let (oblique, slope) = match self.slope {
            Chosen::Italic(value) => (0, value),
            Chosen::Oblique(angle) => (1, angle),
        };
        let hint = HINT_STYLES.iter().position(|&own| own == hint_style);
        let bitmap = BITMAPS.iter().position(|&own| own == embedded_bitmap);
        out.bytes(self.file.path.as_os_str().as_bytes());
        out.u64(self.file.size);
        out.i64(self.file.mtime);
        out.u32(self.index);
        for value in [self.weight, self.width, slope] {
            out.f32(value);
        }
        out.u8(oblique | u8::from(self.colour) << 1 | u8::from(self.morx_only) << 2);
        out.u8(self.axes.0);
        out.u8(hint.unwrap_or_default() as u8);
        out.u8(bitmap.unwrap_or_default() as u8);
        out.u32(scripts.len() as u32);
        scripts.iter().for_each(|tag| out.0.extend(tag.0));
    }

    /// The next one of a file, its font file from `files`, its script tags
    /// appended to `all_scripts`; an error, too, where that has changed since.
    /// O(its bytes).
    fn read(
        reader: &mut Reader,
        files: &Files,
        all_scripts: &mut Vec<Tag>,
    ) -> Result<Pick, Corrupt> {
        let (path, size, mtime) = (reader.path()?, reader.u64()?, reader.i64()?);
        let index = reader.u32()?;
        let [weight, width, slope] = [reader.f32()?, reader.f32()?, reader.f32()?];
        let [flags, axes, hint, bitmap] = reader.array()?;
        let scripts = reader.count(4, MAX_SCRIPTS)?;
        let scripts = reader.take(4 * scripts)?.as_chunks().0;
        let finite = weight.is_finite() && width.is_finite() && slope.is_finite();
        let hint_style = HINT_STYLES.get(usize::from(hint));
        let embedded_bitmap = BITMAPS.get(usize::from(bitmap));
        let valid_axes = axes & !(Axes::WGHT | Axes::WDTH | Axes::SLNT | Axes::ITAL) == 0;
        let (Some(&hint_style), Some(&embedded_bitmap), 0..=7, true, true, 0..MAX_FACES) = (
            hint_style,
            embedded_bitmap,
            flags,
            valid_axes,
            finite,
            index,
        ) else {
            return Err(Corrupt("pick"));
        };
        if size > MAX_FILE {
            return Err(Corrupt("size"));
        }
        let start = all_scripts.len() as u32;
        let mut previous = None;
        for &raw in scripts {
            let tag = Tag(raw);
            if previous >= Some(tag) {
                return Err(Corrupt("scripts"));
            }
            previous = Some(tag);
            all_scripts.push(tag);
        }
        if !files::holds(path, size, mtime) {
            return Err(Corrupt("of a font that changed"));
        }
        Ok(Pick {
            file: files.get(path, size, mtime),
            index,
            weight,
            width,
            slope: match flags & 1 {
                0 => Chosen::Italic(slope),
                _ => Chosen::Oblique(slope),
            },
            axes: Axes(axes),
            rendering: Rendering {
                hint_style,
                embedded_bitmap,
            },
            colour: flags & 2 != 0,
            morx_only: flags & 4 != 0,
            scripts: (start, scripts.len() as u16),
        })
    }
}

/// The faces of a query.
pub(super) struct Look {
    pub picks: Vec<Pick>,
    /// The script tags of all picks, each pick's slice in ascending order.
    pub scripts: Vec<Tag>,
    /// Flat lists of places in `picks`: for each sort of text those of each
    /// step, and last those of the query's families after the pattern rules,
    /// the first of which matching gives.
    pub entries: Vec<u16>,
    /// Start offset in `entries` of each of the `MATCHED + 1` lists, plus the
    /// total length at the end.
    pub offsets: [u32; MATCHED + 2],
    /// Whether a font was no more as the list of every face had it.
    pub outdated: bool,
}

/// The place of the last list.
pub(super) const MATCHED: usize = SORTS * STEPS;

impl Look {
    /// The places in `picks` of the list at `at`, in its order. O(1).
    #[inline]
    pub fn places(&self, at: usize) -> &[u16] {
        let start = self.offsets[at] as usize;
        let end = self.offsets[at + 1] as usize;
        &self.entries[start..end]
    }

    /// The faces of the list at `at`, in its order. O(1).
    #[inline]
    pub fn list(&self, at: usize) -> impl Iterator<Item = &Pick> {
        self.places(at)
            .iter()
            .map(|&place| &self.picks[usize::from(place)])
    }

    /// The script tags of `pick`, in ascending order. O(1).
    #[inline]
    pub fn pick_scripts(&self, pick: &Pick) -> &[Tag] {
        let start = pick.scripts.0 as usize;
        &self.scripts[start..start + usize::from(pick.scripts.1)]
    }

    /// Its file's bytes, for the basis of the checksum `basis`; `None` for one
    /// that is outdated, or past what [`Look::read`] takes. O(its bytes).
    pub fn body(&self, basis: u64) -> Option<Vec<u8>> {
        if self.outdated
            || self.picks.len() > MAX_PICKS
            || (0..=MATCHED).any(|at| self.places(at).len() > MAX_PICKS)
        {
            return None;
        }
        let mut out = Writer::default();
        out.u64(basis);
        out.u32(self.picks.len() as u32);
        for pick in &self.picks {
            pick.write(self.pick_scripts(pick), &mut out);
        }
        for at in 0..=MATCHED {
            let list = self.places(at);
            out.u32(list.len() as u32);
            list.iter().for_each(|&place| out.u16(place));
        }
        Some(out.0)
    }

    /// The look in a file's `body`, its font files from `files`; an error, too,
    /// where it is of another basis than `basis`. O(its bytes).
    pub fn read(body: &[u8], basis: u64, files: &Files) -> Result<Look, Corrupt> {
        let mut reader = Reader::new(body);
        if reader.u64()? != basis {
            return Err(Corrupt("of another basis"));
        }
        // A pick takes at least its path's length and its fixed fields.
        let count = reader.count(4 + 8 + 8 + 4 + 12 + 4 + 4, MAX_PICKS)?;
        let mut picks = Vec::with_capacity(count);
        let mut scripts = Vec::new();
        for _ in 0..count {
            picks.push(Pick::read(&mut reader, files, &mut scripts)?);
        }
        let mut entries = Vec::new();
        let mut offsets = [0u32; MATCHED + 2];
        for at in 0..=MATCHED {
            let list_count = reader.count(2, MAX_PICKS)?;
            let places = reader.take(2 * list_count)?.as_chunks().0;
            entries.reserve(list_count);
            for &raw in places {
                let place = u16::from_le_bytes(raw);
                if usize::from(place) >= picks.len() {
                    return Err(Corrupt("place"));
                }
                entries.push(place);
            }
            offsets[at + 1] = entries.len() as u32;
        }
        if reader.left() > 0 {
            return Err(Corrupt("trailing bytes"));
        }
        Ok(Look {
            picks,
            scripts,
            entries,
            offsets,
            outdated: false,
        })
    }
}
