//! `MATH`, the mathematical typesetting table (`docs/design.md`, Math
//! table): its constants, per-glyph information, and glyph constructions,
//! and [`MathTable::stretch`], which picks a size variant or builds a glyph
//! assembly for a target size.
//!
//! [`check_header`] validates the 10-byte header once per face when a face
//! opens its `MATH` table; each subtable is validated lazily on read.
//! [`check`] validates the whole table eagerly. A [`MathTable`] reads a face's
//! table at a size and variation instance: every length is the font's value in
//! font units plus its `MathValueRecord`'s device table delta, scaled to the
//! size by size / units per em. A
//! hinting device table applies at the size rounded to whole pixels per em,
//! its pixels converted to font units as `GPOS`'s are
//! ([`layout::device`]); a VariationIndex table takes its delta from
//! `GDEF`'s item variation store at the instance, the store fontTools'
//! instancer and HarfBuzz's MATH variation test font use for `MATH`, as
//! OpenType keeps the layout tables' variation data in `GDEF`. Lengths
//! are unrounded.

use super::layout::{self, offset16};
use super::var::Store;
use super::{Error, Result, TRUNCATED, from, slice, u16_at, word};

/// A length constant of `MathConstants`, in table order: its two `UFWORD`
/// minimum heights, then its 51 `MathValueRecord`s. The three percentages
/// have accessors of their own on [`MathConstants`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Constant {
    DelimitedSubFormulaMinHeight,
    DisplayOperatorMinHeight,
    MathLeading,
    AxisHeight,
    AccentBaseHeight,
    FlattenedAccentBaseHeight,
    SubscriptShiftDown,
    SubscriptTopMax,
    SubscriptBaselineDropMin,
    SuperscriptShiftUp,
    SuperscriptShiftUpCramped,
    SuperscriptBottomMin,
    SuperscriptBaselineDropMax,
    SubSuperscriptGapMin,
    SuperscriptBottomMaxWithSubscript,
    SpaceAfterScript,
    UpperLimitGapMin,
    UpperLimitBaselineRiseMin,
    LowerLimitGapMin,
    LowerLimitBaselineDropMin,
    StackTopShiftUp,
    StackTopDisplayStyleShiftUp,
    StackBottomShiftDown,
    StackBottomDisplayStyleShiftDown,
    StackGapMin,
    StackDisplayStyleGapMin,
    StretchStackTopShiftUp,
    StretchStackBottomShiftDown,
    StretchStackGapAboveMin,
    StretchStackGapBelowMin,
    FractionNumeratorShiftUp,
    FractionNumeratorDisplayStyleShiftUp,
    FractionDenominatorShiftDown,
    FractionDenominatorDisplayStyleShiftDown,
    FractionNumeratorGapMin,
    FractionNumDisplayStyleGapMin,
    FractionRuleThickness,
    FractionDenominatorGapMin,
    FractionDenomDisplayStyleGapMin,
    SkewedFractionHorizontalGap,
    SkewedFractionVerticalGap,
    OverbarVerticalGap,
    OverbarRuleThickness,
    OverbarExtraAscender,
    UnderbarVerticalGap,
    UnderbarRuleThickness,
    UnderbarExtraDescender,
    RadicalVerticalGap,
    RadicalDisplayStyleVerticalGap,
    RadicalRuleThickness,
    RadicalExtraAscender,
    RadicalKernBeforeDegree,
    RadicalKernAfterDegree,
}

impl Constant {
    /// Every length constant, in table order.
    pub const ALL: [Constant; 53] = {
        use Constant::*;
        [
            DelimitedSubFormulaMinHeight,
            DisplayOperatorMinHeight,
            MathLeading,
            AxisHeight,
            AccentBaseHeight,
            FlattenedAccentBaseHeight,
            SubscriptShiftDown,
            SubscriptTopMax,
            SubscriptBaselineDropMin,
            SuperscriptShiftUp,
            SuperscriptShiftUpCramped,
            SuperscriptBottomMin,
            SuperscriptBaselineDropMax,
            SubSuperscriptGapMin,
            SuperscriptBottomMaxWithSubscript,
            SpaceAfterScript,
            UpperLimitGapMin,
            UpperLimitBaselineRiseMin,
            LowerLimitGapMin,
            LowerLimitBaselineDropMin,
            StackTopShiftUp,
            StackTopDisplayStyleShiftUp,
            StackBottomShiftDown,
            StackBottomDisplayStyleShiftDown,
            StackGapMin,
            StackDisplayStyleGapMin,
            StretchStackTopShiftUp,
            StretchStackBottomShiftDown,
            StretchStackGapAboveMin,
            StretchStackGapBelowMin,
            FractionNumeratorShiftUp,
            FractionNumeratorDisplayStyleShiftUp,
            FractionDenominatorShiftDown,
            FractionDenominatorDisplayStyleShiftDown,
            FractionNumeratorGapMin,
            FractionNumDisplayStyleGapMin,
            FractionRuleThickness,
            FractionDenominatorGapMin,
            FractionDenomDisplayStyleGapMin,
            SkewedFractionHorizontalGap,
            SkewedFractionVerticalGap,
            OverbarVerticalGap,
            OverbarRuleThickness,
            OverbarExtraAscender,
            UnderbarVerticalGap,
            UnderbarRuleThickness,
            UnderbarExtraDescender,
            RadicalVerticalGap,
            RadicalDisplayStyleVerticalGap,
            RadicalRuleThickness,
            RadicalExtraAscender,
            RadicalKernBeforeDegree,
            RadicalKernAfterDegree,
        ]
    };
}

/// The length of `MathConstants`: 4 `int16` or `UFWORD` fields, 51
/// `MathValueRecord`s, and the last percentage.
const CONSTANTS_SIZE: usize = 8 + 4 * 51 + 2;

/// The offset of the first `MathValueRecord` of `MathConstants`.
const FIRST_RECORD: usize = 8;

/// The most parts an assembly may have for [`MathTable::stretch`] to build
/// it, which MathML Core lets user agents limit, as it does the
/// repetitions; STIX Two Math's and Latin Modern Math's have at most 5.
pub const MAX_PARTS: u16 = 64;

/// The most times [`MathTable::stretch`] repeats each extender, so a
/// built assembly holds at most 64.000 glyphs.
pub const MAX_REPETITIONS: u32 = 1000;

/// A kern corner of `MathKernInfoRecord`, in record order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Corner {
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

/// The direction a glyph construction grows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    Vertical,
    Horizontal,
}

/// The data at the 16-bit offset at `at` of `base`, `None` for a null
/// offset or one past the end, as `offset16(base, at).ok().flatten()`.
/// O(1).
#[inline]
fn subtable(base: &[u8], at: usize) -> Option<&[u8]> {
    match word(base, at)? {
        0 => None,
        offset => base.get(usize::from(offset)..),
    }
}

/// What turns the table's values into lengths at a size.
#[derive(Clone, Copy, Debug)]
struct Scale<'a> {
    /// The size over units per em.
    factor: f32,
    /// Hinting device tables' pixels per em, 0 for none.
    ppem: u16,
    upem: u16,
    store: Option<Store<'a>>,
    scalars: &'a [f32],
}

impl Scale<'_> {
    /// An unsigned length in font units, scaled. O(1).
    fn units(&self, units: u16) -> f32 {
        f32::from(units) * self.factor
    }

    /// The `MathValueRecord` at `at` of `base`, its parent table, whose
    /// start its device offset counts from. O(r) for the delta set's r
    /// regions.
    #[inline]
    fn value(&self, base: &[u8], at: usize) -> f32 {
        // Both fields in one read; a record the data's end cuts short
        // keeps the value it holds, without a device table.
        let (value, offset) = match at.checked_add(4).and_then(|end| base.get(at..end)) {
            Some(record) => (
                i16::from_be_bytes([record[0], record[1]]),
                u16::from_be_bytes([record[2], record[3]]),
            ),
            None => (cut_short(base, at), 0),
        };
        let value = f32::from(value);
        match offset {
            0 => value * self.factor,
            offset => (value + self.device(base, offset)) * self.factor,
        }
    }

    /// The delta, in font units, of the device table at `offset` of
    /// `base`, 0 past its end. Cold, since device tables are rare: none in
    /// Latin Modern Math's `MATH` table and 4 in STIX Two Math's. O(r).
    #[cold]
    fn device(self, base: &[u8], offset: u16) -> f32 {
        base.get(usize::from(offset)..).map_or(0.0, |device| {
            layout::device(
                device,
                self.ppem,
                self.upem,
                self.store.as_ref(),
                self.scalars,
            )
        })
    }
}

/// The value of the `MathValueRecord` at `at` of `base` that the data's
/// end cuts short, 0 when it does not hold the whole value. Cold, as
/// [`check`] accepts no table with one; a lazily opened table may still
/// hold one. O(1).
#[cold]
fn cut_short(base: &[u8], at: usize) -> i16 {
    word(base, at).map_or(0, |value| value as i16)
}

/// A `MATH` table at a size and variation instance, read through its
/// [`MathConstants`], [`MathGlyphInfo`], and [`MathVariants`]. It finds
/// `MathGlyphInfo`'s italics correction, top accent attachment, extended
/// shape coverage, and kern info tables once for every lookup.
#[derive(Clone, Copy, Debug)]
pub struct MathTable<'a> {
    constants: Option<&'a [u8]>,
    italics: Option<Indexed<'a>>,
    accents: Option<Indexed<'a>>,
    extended: Option<&'a [u8]>,
    kerns: Option<Indexed<'a>>,
    variants: Option<&'a [u8]>,
    scale: Scale<'a>,
}

impl<'a> MathTable<'a> {
    /// The table `data`, which [`check_header`] (or [`check`]) accepted,
    /// of a face of `upem` units per em at `size` device pixels per em, its
    /// VariationIndex deltas from `store` under the instance's region
    /// `scalars`. O(1).
    pub fn new(
        data: &'a [u8],
        upem: u16,
        size: f32,
        store: Option<Store<'a>>,
        scalars: &'a [f32],
    ) -> MathTable<'a> {
        let ppem = if size >= 0.5 {
            super::round(size).min(f32::from(u16::MAX)) as u16
        } else {
            0
        };
        let info = subtable(data, 6);
        let indexed = |at: usize, record_size: usize| {
            info.and_then(|info| Indexed::new(info, at, record_size))
        };
        MathTable {
            constants: subtable(data, 4),
            italics: indexed(0, 4),
            accents: indexed(2, 4),
            extended: info.and_then(|info| subtable(info, 4)),
            kerns: indexed(6, 8),
            variants: subtable(data, 8),
            scale: Scale {
                factor: size / f32::from(upem),
                ppem,
                upem,
                store,
                scalars,
            },
        }
    }

    /// `MathConstants`, `None` when the table has none or it is truncated.
    /// O(1).
    pub fn constants(&self) -> Option<MathConstants<'a>> {
        let data = self.constants.filter(|data| data.len() >= CONSTANTS_SIZE)?;
        Some(MathConstants {
            data,
            scale: self.scale,
        })
    }

    /// `MathGlyphInfo`, empty when the table has none. O(1).
    #[inline]
    pub fn glyph_info(&self) -> MathGlyphInfo<'a> {
        MathGlyphInfo {
            italics: self.italics,
            accents: self.accents,
            extended: self.extended,
            kerns: self.kerns,
            scale: self.scale,
        }
    }

    /// `MathVariants`, empty when the table has none. O(1).
    pub fn variants(&self) -> MathVariants<'a> {
        MathVariants {
            data: self.variants.unwrap_or(&[]),
            scale: self.scale,
        }
    }

    /// `glyph` stretched along `axis` to `target`: the first size variant
    /// whose advance reaches `target`; else, when the construction has an
    /// assembly of at most [`MAX_PARTS`] parts, the assembly with the
    /// fewest extender repetitions whose maximal length, every joint's
    /// connectors overlapping by `min_connector_overlap`, reaches
    /// `target` ([`Assembly`]), or with [`MAX_REPETITIONS`] when that
    /// many fall short; else the largest variant. A glyph without a
    /// construction, or with neither variants nor a usable assembly, and a
    /// target that is not a number, are [`Stretched::Unchanged`].
    /// O(log c + v + p²) for c glyphs with constructions on the axis, v
    /// variants, and p parts.
    pub fn stretch(&self, glyph: u16, axis: Axis, target: f32) -> Stretched<'a> {
        if target.is_nan() {
            return Stretched::Unchanged;
        }
        let variants = self.variants();
        let Some(construction) = variants.construction(glyph, axis) else {
            return Stretched::Unchanged;
        };
        let mut largest: Option<Variant> = None;
        for variant in construction.variants() {
            if variant.advance >= target {
                return Stretched::Variant(variant);
            }
            if largest.is_none_or(|largest| variant.advance > largest.advance) {
                largest = Some(variant);
            }
        }
        let assembled = construction
            .assembly()
            .and_then(|assembly| assemble(assembly, variants.min_connector_overlap(), target));
        match (assembled, largest) {
            (Some(assembly), _) => Stretched::Assembly(assembly),
            (None, Some(variant)) => Stretched::Variant(variant),
            (None, None) => Stretched::Unchanged,
        }
    }
}

/// `MathConstants`.
#[derive(Clone, Copy, Debug)]
pub struct MathConstants<'a> {
    data: &'a [u8],
    scale: Scale<'a>,
}

impl MathConstants<'_> {
    /// The percentage scripts scale down by. O(1).
    pub fn script_percent_scale_down(&self) -> i16 {
        word(self.data, 0).map_or(0, |value| value as i16)
    }

    /// The percentage second-level scripts scale down by. O(1).
    pub fn script_script_percent_scale_down(&self) -> i16 {
        word(self.data, 2).map_or(0, |value| value as i16)
    }

    /// The height of a radical degree's bottom, in percent of the
    /// radical's height. O(1).
    pub fn radical_degree_bottom_raise_percent(&self) -> i16 {
        word(self.data, CONSTANTS_SIZE - 2).map_or(0, |value| value as i16)
    }

    /// The length `constant`. O(r) for its delta set's r regions.
    pub fn get(&self, constant: Constant) -> f32 {
        let index = constant as usize;
        if index < 2 {
            return self
                .scale
                .units(word(self.data, 4 + 2 * index).unwrap_or(0));
        }
        self.scale.value(self.data, FIRST_RECORD + 4 * (index - 2))
    }
}

/// A table of a coverage offset, a count, and records the coverage
/// indexes: an italics correction, top accent attachment, or kern info
/// table, with its coverage and count found once for every lookup.
#[derive(Clone, Copy, Debug)]
struct Indexed<'a> {
    /// The table, which its records' offsets count from.
    table: &'a [u8],
    coverage: &'a [u8],
    count: u16,
}

impl<'a> Indexed<'a> {
    /// The table at the 16-bit offset at `at` of `parent`, `None` when it,
    /// its coverage, or its count is absent, or its coverage format is
    /// invalid or truncated. `count` is clamped to the number of whole
    /// `record_size`-byte records present in `table`. O(1).
    fn new(parent: &'a [u8], at: usize, record_size: usize) -> Option<Indexed<'a>> {
        let table = subtable(parent, at)?;
        let coverage = subtable(table, 0)?;
        let avail = table.len().saturating_sub(4) / record_size;
        let count = word(table, 2)?.min(avail.min(usize::from(u16::MAX)) as u16);
        let covered = usize::from(word(coverage, 2)?);
        let valid = match word(coverage, 0)? {
            1 => coverage.len() >= 4 + 2 * covered,
            2 => coverage.len() >= 4 + 6 * covered,
            _ => false,
        };
        if !valid {
            return None;
        }
        Some(Indexed {
            table,
            coverage,
            count,
        })
    }

    /// Where `glyph`'s record of `size` bytes lies in the table: `None`
    /// for a glyph the coverage does not cover, or covers past the count.
    /// O(log c) for c covered glyphs.
    #[inline]
    fn record(&self, glyph: u16, size: usize) -> Option<usize> {
        let index = layout::coverage(self.coverage, glyph)?;
        (index < self.count).then_some(4 + size * usize::from(index))
    }
}

/// `MathGlyphInfo`: italics corrections, top accent attachments,
/// extended shapes, and math kerning.
#[derive(Clone, Copy, Debug)]
pub struct MathGlyphInfo<'a> {
    italics: Option<Indexed<'a>>,
    accents: Option<Indexed<'a>>,
    extended: Option<&'a [u8]>,
    kerns: Option<Indexed<'a>>,
    scale: Scale<'a>,
}

impl<'a> MathGlyphInfo<'a> {
    /// The italics correction of `glyph`, 0 when it has none. O(log c +
    /// r).
    pub fn italic_correction(&self, glyph: u16) -> f32 {
        self.italics
            .and_then(|italics| Some(self.scale.value(italics.table, italics.record(glyph, 4)?)))
            .unwrap_or(0.0)
    }

    /// The top accent attachment of `glyph`, or when it has none half
    /// `advance`, its advance in font units at the instance, as
    /// [`FaceInstance::advance`](crate::face::FaceInstance::advance) gives
    /// it, scaled. O(log c + r).
    pub fn top_accent_attachment(&self, glyph: u16, advance: f32) -> f32 {
        if let Some(accents) = self.accents {
            if let Some(at) = accents.record(glyph, 4) {
                return self.scale.value(accents.table, at);
            }
        }
        advance * self.scale.factor / 2.0
    }

    /// Whether `glyph` is an extended shape. O(log c).
    pub fn is_extended_shape(&self, glyph: u16) -> bool {
        self.extended
            .is_some_and(|extended| layout::coverage(extended, glyph).is_some())
    }

    /// The kern list of `glyph` at `corner`, `None` when it has none or is
    /// truncated. O(log c).
    #[inline]
    pub fn kern(&self, glyph: u16, corner: Corner) -> Option<MathKern<'a>> {
        let kerns = self.kerns?;
        let data = subtable(kerns.table, kerns.record(glyph, 8)? + 2 * corner as usize)?;
        let heights = word(data, 0)?;
        let needed = 2 + 4 * (2 * usize::from(heights) + 1);
        if data.len() < needed {
            return None;
        }
        Some(MathKern {
            data,
            heights,
            scale: self.scale,
        })
    }

    /// The kern of `glyph` at `corner` for `height`, 0 when it has no kern
    /// list there ([`MathKern::at`]). O(log c + log h × r) for h heights.
    #[inline]
    pub fn kern_at(&self, glyph: u16, corner: Corner, height: f32) -> f32 {
        self.kern(glyph, corner).map_or(0.0, |kern| kern.at(height))
    }
}

/// A `MathKern` table: correction heights, lowest first, and a kern value
/// for each range between them, one more than the heights.
#[derive(Clone, Copy, Debug)]
pub struct MathKern<'a> {
    data: &'a [u8],
    heights: u16,
    scale: Scale<'a>,
}

impl MathKern<'_> {
    /// The number of correction heights. O(1).
    pub fn height_count(&self) -> usize {
        usize::from(self.heights)
    }

    /// Correction height `index`, of [`MathKern::height_count`], 0 past
    /// them. O(r).
    pub fn height(&self, index: usize) -> f32 {
        if index >= usize::from(self.heights) {
            return 0.0;
        }
        self.scale.value(self.data, 2 + 4 * index)
    }

    /// Kern value `index`, of one more than the heights, 0 past them. O(r).
    pub fn value(&self, index: usize) -> f32 {
        if index > usize::from(self.heights) {
            return 0.0;
        }
        self.scale
            .value(self.data, 2 + 4 * (usize::from(self.heights) + index))
    }

    /// The kern at `height`: the value after the last correction height
    /// at or below it, by binary search over the heights, so the first
    /// value below the first height and the last at or above the last.
    /// O(log h × r) for h heights.
    #[inline]
    pub fn at(&self, height: f32) -> f32 {
        let (mut low, mut high) = (0, u32::from(self.heights));
        while low < high {
            let middle = (low + high) / 2;
            // Height `middle`, of the heights, as `height` reads it.
            if self.scale.value(self.data, 2 + 4 * middle as usize) <= height {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        // Value `low`, of one more than the heights, as `value` reads it.
        let index = u32::from(self.heights) + low;
        self.scale.value(self.data, 2 + 4 * index as usize)
    }
}

/// `MathVariants`: the minimum connector overlap and the glyph
/// constructions of each axis.
#[derive(Clone, Copy, Debug)]
pub struct MathVariants<'a> {
    data: &'a [u8],
    scale: Scale<'a>,
}

impl<'a> MathVariants<'a> {
    /// The least two connecting parts of an assembly overlap. O(1).
    pub fn min_connector_overlap(&self) -> f32 {
        self.scale.units(word(self.data, 0).unwrap_or(0))
    }

    /// The construction of `glyph` along `axis`, `None` when it has none.
    /// O(log c).
    pub fn construction(&self, glyph: u16, axis: Axis) -> Option<MathGlyphConstruction<'a>> {
        let vertical = word(self.data, 6)?;
        let (coverage_at, count, offsets) = match axis {
            Axis::Vertical => (2, vertical, 10),
            Axis::Horizontal => (4, word(self.data, 8)?, 10 + 2 * usize::from(vertical)),
        };
        let index = layout::coverage(subtable(self.data, coverage_at)?, glyph)
            .filter(|&index| index < count)?;
        Some(MathGlyphConstruction {
            data: subtable(self.data, offsets + 2 * usize::from(index))?,
            scale: self.scale,
        })
    }
}

/// A size variant: its glyph and its advance along the construction's
/// axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Variant {
    pub glyph: u16,
    pub advance: f32,
}

/// A `MathGlyphConstruction`: size variants, smallest first, and an
/// optional glyph assembly.
#[derive(Clone, Copy, Debug)]
pub struct MathGlyphConstruction<'a> {
    data: &'a [u8],
    scale: Scale<'a>,
}

impl<'a> MathGlyphConstruction<'a> {
    pub fn variant_count(&self) -> u16 {
        let raw = word(self.data, 2).unwrap_or(0);
        let avail = self.data.len().saturating_sub(4) / 4;
        raw.min(avail.min(usize::from(u16::MAX)) as u16)
    }

    /// Size variant `index`. O(1).
    pub fn variant(&self, index: u16) -> Option<Variant> {
        if index >= self.variant_count() {
            return None;
        }
        let at = 4 + 4 * usize::from(index);
        Some(variant(&self.scale, self.data.get(at..at + 4)?))
    }

    /// The size variants, in order. O(1) per variant.
    pub fn variants(&self) -> impl Iterator<Item = Variant> + 'a {
        let scale = self.scale;
        records(self.data, 4, 4, self.variant_count()).map(move |record| variant(&scale, record))
    }

    /// The glyph assembly, `None` when it has none. O(1).
    pub fn assembly(&self) -> Option<GlyphAssembly<'a>> {
        Some(GlyphAssembly {
            data: subtable(self.data, 0)?,
            scale: self.scale,
        })
    }
}

/// A part of a glyph assembly, along the construction's axis: its glyph,
/// the lengths of its start connector (at its left or bottom end) and its
/// end connector, its full advance, and whether it is an extender, which
/// an assembly repeats or leaves out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphPart {
    pub glyph: u16,
    pub start_connector: f32,
    pub end_connector: f32,
    pub full_advance: f32,
    pub extender: bool,
}

/// A `GlyphAssembly`: its italics correction and its parts, left to right
/// or bottom to top.
#[derive(Clone, Copy, Debug)]
pub struct GlyphAssembly<'a> {
    data: &'a [u8],
    scale: Scale<'a>,
}

impl<'a> GlyphAssembly<'a> {
    /// O(r).
    pub fn italic_correction(&self) -> f32 {
        self.scale.value(self.data, 0)
    }

    pub fn part_count(&self) -> u16 {
        let raw = word(self.data, 4).unwrap_or(0);
        let avail = self.data.len().saturating_sub(6) / 10;
        raw.min(avail.min(usize::from(u16::MAX)) as u16)
    }

    /// Part `index`. O(1).
    pub fn part(&self, index: u16) -> Option<GlyphPart> {
        if index >= self.part_count() {
            return None;
        }
        let at = 6 + 10 * usize::from(index);
        Some(part(&self.scale, self.data.get(at..at + 10)?))
    }

    /// The parts, in order. O(1) per part.
    pub fn parts(&self) -> impl Iterator<Item = GlyphPart> + 'a {
        let scale = self.scale;
        records(self.data, 6, 10, self.part_count()).map(move |record| part(&scale, record))
    }
}

/// The first `count` records of `size` bytes from `at` of `data` that it
/// holds whole, as reading each in turn until one fails finds them. O(1)
/// per record.
fn records(data: &[u8], at: usize, size: usize, count: u16) -> impl Iterator<Item = &[u8]> {
    data.get(at..)
        .unwrap_or_default()
        .chunks_exact(size)
        .take(usize::from(count))
}

/// The size variant of the `MathGlyphVariantRecord` `record`, scaled.
/// O(1).
fn variant(scale: &Scale, record: &[u8]) -> Variant {
    Variant {
        glyph: u16::from_be_bytes([record[0], record[1]]),
        advance: scale.units(u16::from_be_bytes([record[2], record[3]])),
    }
}

/// The part of the `GlyphPart` record `record`, scaled. O(1).
fn part(scale: &Scale, record: &[u8]) -> GlyphPart {
    let field = |at: usize| u16::from_be_bytes([record[at], record[at + 1]]);
    GlyphPart {
        glyph: field(0),
        start_connector: scale.units(field(2)),
        end_connector: scale.units(field(4)),
        full_advance: scale.units(field(6)),
        extender: field(8) & 1 != 0,
    }
}

/// What [`MathTable::stretch`] gives.
#[derive(Clone, Copy, Debug)]
pub enum Stretched<'a> {
    /// The glyph has no construction along the axis, or one with neither
    /// size variants nor a usable assembly, or the target is not a number:
    /// it stays as it is.
    Unchanged,
    Variant(Variant),
    Assembly(Assembly<'a>),
}

/// A glyph assembly built for a target length: each extender repeated
/// `repetitions` times in its place, and each joint between consecutive
/// glyphs overlapping as the OpenType MATH chapter builds it: starting
/// from the most its two connectors allow, and never below
/// `min_connector_overlap`, every joint's overlap shrunk by the same
/// amount, each stopping at that minimum, until the length is the
/// target, unless the connectors cannot overlap enough, when it is
/// longer, or [`MAX_REPETITIONS`] fall short, when it is the maximal
/// length.
#[derive(Clone, Copy, Debug)]
pub struct Assembly<'a> {
    assembly: GlyphAssembly<'a>,
    repetitions: u32,
    length: f32,
    /// How far every joint's overlap shrinks from its connectors' full
    /// overlap.
    shrink: f64,
    min_overlap: f64,
}

impl<'a> Assembly<'a> {
    /// The glyph assembly built, for its parts and italics correction.
    pub fn assembly(&self) -> GlyphAssembly<'a> {
        self.assembly
    }

    /// How many times each extender repeats.
    pub fn repetitions(&self) -> u32 {
        self.repetitions
    }

    /// The length along the axis.
    pub fn length(&self) -> f32 {
        self.length
    }

    /// The overlap of the joint between `previous` and `next`. O(1).
    fn overlap(&self, previous: &GlyphPart, next: &GlyphPart) -> f64 {
        overlap(previous, next, self.shrink, self.min_overlap)
    }

    /// Each glyph of the assembly with its offset along the axis from the
    /// assembly's start, its left or bottom end, in order. O(1) per glyph
    /// and per extender left out.
    pub fn glyphs(&self) -> impl Iterator<Item = (u16, f32)> + 'a {
        let assembly = *self;
        let mut parts = self.assembly.parts();
        let mut current: Option<GlyphPart> = None;
        let mut left = 0;
        let mut previous: Option<GlyphPart> = None;
        let mut offset = 0.0;
        std::iter::from_fn(move || {
            while left == 0 {
                let part = parts.next()?;
                left = if part.extender {
                    assembly.repetitions
                } else {
                    1
                };
                current = Some(part);
            }
            left -= 1;
            let part = current?;
            if let Some(previous) = previous {
                offset += f64::from(previous.full_advance) - assembly.overlap(&previous, &part);
            }
            previous = Some(part);
            Some((part.glyph, offset as f32))
        })
    }
}

/// The overlap of the joint between `previous` and `next` when every
/// joint shrinks by `shrink` from the most their connectors allow,
/// never below `min`. O(1).
fn overlap(previous: &GlyphPart, next: &GlyphPart, shrink: f64, min: f64) -> f64 {
    let full = f64::from(previous.end_connector.min(next.start_connector));
    (full - shrink).max(min)
}

/// Parts buffered on the stack inside [`assemble`] before falling back to
/// the heap; STIX Two Math's and Latin Modern Math's have at most 5.
const INLINE_PARTS: usize = 8;

/// Non-extender and extender counts and advance sums of an assembly.
#[derive(Clone, Copy, Default)]
struct Counts {
    n: u32,
    k: u32,
    fixed: f64,
    extenders: f64,
}

impl Counts {
    fn add(&mut self, part: GlyphPart) {
        if part.extender {
            self.k += 1;
            self.extenders += f64::from(part.full_advance);
        } else {
            self.n += 1;
            self.fixed += f64::from(part.full_advance);
        }
    }
}

/// Calls `visit` with each joint of `parts` with each extender repeated
/// `repetitions` times: the most its connectors overlap, the shorter of
/// the two, and how many such joints there are. O(p) for p parts.
fn joints(
    parts: impl Iterator<Item = GlyphPart>,
    repetitions: u32,
    mut visit: impl FnMut(f64, f64),
) {
    let mut previous: Option<GlyphPart> = None;
    for part in parts {
        if part.extender && repetitions == 0 {
            continue;
        }
        if let Some(previous) = previous {
            visit(
                f64::from(previous.end_connector.min(part.start_connector)),
                1.0,
            );
        }
        if part.extender && repetitions >= 2 {
            visit(
                f64::from(part.end_connector.min(part.start_connector)),
                f64::from(repetitions - 1),
            );
        }
        previous = Some(part);
    }
}

/// With `r` repetitions the assembly holds `n + r × k` glyphs, and every
/// joint overlapping by `o`, its maximal length is `base + r × growth`.
/// Returns `(repetitions, maximal)`, or `None` when it falls short of
/// `t` with no extender that grows it. O(1).
fn repeat_count(counts: Counts, o: f64, t: f64) -> Option<(u32, f64)> {
    let base = counts.fixed - o * (f64::from(counts.n) - 1.0);
    let growth = counts.extenders - f64::from(counts.k) * o;
    let maximal = |r: u32| base + f64::from(r) * growth;
    // An assembly with no non-extenders needs a repetition for a glyph.
    let least = u32::from(counts.n == 0);
    let repetitions = if maximal(least) >= t {
        least
    } else if counts.k == 0 || growth <= 0.0 {
        return None;
    } else {
        let mut r = ((t - base) / growth)
            .ceil()
            .clamp(f64::from(least), f64::from(MAX_REPETITIONS)) as u32;
        r = r.max(least);
        // The quotient's rounding may leave r one off.
        if maximal(r) < t && r < MAX_REPETITIONS {
            r += 1;
        }
        if r > least && maximal(r - 1) >= t {
            r -= 1;
        }
        r
    };
    Some((repetitions, maximal(repetitions)))
}

/// Solves joint shrink for `assembly` once its joint kinds are collected.
/// O(p²) for p parts: at most one pass of O(p) per joint kind, of which
/// there are fewer than 2p.
fn solve_assembly<'a>(
    assembly: GlyphAssembly<'a>,
    counts: Counts,
    o: f64,
    t: f64,
    (repetitions, maximal): (u32, f64),
    kinds: &[(f64, f64)],
) -> Assembly<'a> {
    let glyphs = f64::from(counts.n) + f64::from(repetitions) * f64::from(counts.k);
    let advances = counts.fixed + f64::from(repetitions) * counts.extenders;
    let mut shrink = 0.0;
    if maximal < t {
        // At the repetition cap: every joint at the minimum.
        shrink = f64::INFINITY;
    } else {
        // Shrink every joint by the same amount from its full overlap,
        // each stopping at o, until the overlaps sum to what the length
        // leaves: each pass takes the joints that still shrink, and
        // stops when none of them would reach o, at most one pass per
        // joint kind.
        let needed = advances - t - o * (glyphs - 1.0);
        loop {
            let (mut slack, mut count) = (0.0, 0.0);
            for &(full, joints) in kinds {
                if full - o > shrink {
                    slack += (full - o) * joints;
                    count += joints;
                }
            }
            if count == 0.0 {
                break;
            }
            // Never below the last pass's, so rounding cannot bring a
            // stopped joint back.
            let next = ((slack - needed) / count).max(shrink);
            let stopped = kinds
                .iter()
                .any(|&(full, _)| full - o > shrink && full - o <= next);
            shrink = next;
            if !stopped {
                break;
            }
        }
    }
    let mut overlaps = 0.0;
    for &(full, joints) in kinds {
        overlaps += (full - shrink).max(o) * joints;
    }
    Assembly {
        assembly,
        repetitions,
        length: (advances - overlaps) as f32,
        shrink,
        min_overlap: o,
    }
}

/// Cold fallback of [`assemble`] for assemblies with more than
/// [`INLINE_PARTS`] parts, avoiding a 2.048 B stack buffer on the hot path.
/// O(p²) for p parts.
#[cold]
fn assemble_many<'a>(
    assembly: GlyphAssembly<'a>,
    parts: u16,
    o: f64,
    t: f64,
) -> Option<Assembly<'a>> {
    let mut parsed = Vec::with_capacity(usize::from(parts));
    let mut counts = Counts::default();
    let scale = assembly.scale;
    for record in records(assembly.data, 6, 10, parts) {
        let item = part(&scale, record);
        counts.add(item);
        parsed.push(item);
    }
    if parsed.is_empty() {
        return None;
    }
    let repeat = repeat_count(counts, o, t)?;
    let mut kinds = Vec::with_capacity(2 * parsed.len());
    joints(parsed.into_iter(), repeat.0, |full, count| {
        kinds.push((full, count));
    });
    Some(solve_assembly(assembly, counts, o, t, repeat, &kinds))
}

/// `assembly` built to `target` with overlaps of at least `min_overlap`
/// ([`Assembly`]); `None` for one of no parts or more than [`MAX_PARTS`],
/// or one that falls short of `target` and has no extender that grows it.
/// O(p²) for p parts: at most one pass of O(p) per joint kind, of which
/// there are fewer than 2p.
fn assemble<'a>(
    assembly: GlyphAssembly<'a>,
    min_overlap: f32,
    target: f32,
) -> Option<Assembly<'a>> {
    let parts = assembly.part_count();
    if parts == 0 || parts > MAX_PARTS {
        return None;
    }
    let (o, t) = (f64::from(min_overlap), f64::from(target));
    if usize::from(parts) > INLINE_PARTS {
        return assemble_many(assembly, parts, o, t);
    }
    let mut buf = [std::mem::MaybeUninit::<GlyphPart>::uninit(); INLINE_PARTS];
    let mut len = 0usize;
    let mut counts = Counts::default();
    let scale = assembly.scale;
    for record in records(assembly.data, 6, 10, parts) {
        let item = part(&scale, record);
        counts.add(item);
        if let Some(slot) = buf.get_mut(len) {
            slot.write(item);
            len += 1;
        }
    }
    if len == 0 {
        return None;
    }
    let repeat = repeat_count(counts, o, t)?;
    // SAFETY: the loop above initialized every slot in `buf[..len]`,
    // `len <= buf.len()`, and `MaybeUninit<GlyphPart>` is `#[repr(transparent)]`
    // over `GlyphPart`.
    let parsed = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<GlyphPart>(), len) };
    // Each kind of joint, read once for the passes below: at most one
    // before each part and one between an extender's repetitions, so
    // `2 * INLINE_PARTS` entries hold every kind for `len <= INLINE_PARTS`.
    let mut kinds = [std::mem::MaybeUninit::<(f64, f64)>::uninit(); 2 * INLINE_PARTS];
    let mut count = 0usize;
    joints(parsed.iter().copied(), repeat.0, |full, joint_count| {
        if let Some(slot) = kinds.get_mut(count) {
            slot.write((full, joint_count));
            count += 1;
        }
    });
    // SAFETY: `joints` initialized every slot in `kinds[..count]`,
    // `count <= kinds.len()`, and `MaybeUninit<(f64, f64)>` is
    // `#[repr(transparent)]` over `(f64, f64)`.
    let kinds = unsafe { std::slice::from_raw_parts(kinds.as_ptr().cast::<(f64, f64)>(), count) };
    Some(solve_assembly(assembly, counts, o, t, repeat, kinds))
}

/// Checks the 10-byte `MATH` header: major version 1 and that every
/// non-zero subtable offset (`MathConstants`, `MathGlyphInfo`,
/// `MathVariants`) lies within `data`. Subtables are validated lazily on
/// read. O(1).
pub(crate) fn check_header(data: &[u8]) -> Result<()> {
    if data.len() < 10 {
        return Err(TRUNCATED);
    }
    if u16_at(data, 0)? != 1 {
        return Err(Error::Unsupported("MATH version"));
    }
    for at in [4, 6, 8] {
        let offset = u16_at(data, at)?;
        if offset != 0 && usize::from(offset) > data.len() {
            return Err(TRUNCATED);
        }
    }
    Ok(())
}

/// Checks that every subtable, record array, coverage table, and device
/// table of the `MATH` table `data` lies within it, the coverage tables in
/// formats 1 and 2, and that its major version is 1. Values are not
/// checked: a coverage table that lists more glyphs than its values
/// leaves the rest uncovered. Nor are the device tables of kern lists,
/// whose records many corners may share, so that checking each would cost
/// the square of the table's length; one past the end moves nothing
/// ([`layout::device`]). O(n) for the table's n bytes, as every array of
/// records it checks fits in them.
pub fn check(data: &[u8]) -> Result<()> {
    if u16_at(data, 0)? != 1 {
        return Err(Error::Unsupported("MATH version"));
    }
    if let Some(constants) = offset16(data, 4)? {
        slice(constants, 0, CONSTANTS_SIZE)?;
        for index in 0..51 {
            check_value(constants, FIRST_RECORD + 4 * index)?;
        }
    }
    if let Some(info) = offset16(data, 6)? {
        slice(info, 0, 8)?;
        for at in [0, 2] {
            if let Some(table) = offset16(info, at)? {
                check_values(table)?;
            }
        }
        if let Some(extended) = offset16(info, 4)? {
            check_coverage(extended)?;
        }
        if let Some(kerns) = offset16(info, 6)? {
            check_kerns(kerns)?;
        }
    }
    if let Some(variants) = offset16(data, 8)? {
        check_variants(variants)?;
    }
    Ok(())
}

/// Checks a coverage table. O(1).
fn check_coverage(data: &[u8]) -> Result<()> {
    let count = usize::from(u16_at(data, 2)?);
    match u16_at(data, 0)? {
        1 => slice(data, 4, 2 * count)?,
        2 => slice(data, 4, 6 * count)?,
        _ => return Err(Error::Malformed("coverage format")),
    };
    Ok(())
}

/// Checks the device table of the `MathValueRecord` at `at` of `base`.
/// O(1).
fn check_value(base: &[u8], at: usize) -> Result<()> {
    let offset = u16_at(base, at + 2)?;
    if offset == 0 {
        return Ok(());
    }
    let device = from(base, usize::from(offset))?;
    let start = u16_at(device, 0)?;
    let end = u16_at(device, 2)?;
    if let format @ 1..=3 = u16_at(device, 4)? {
        if start <= end {
            let bits = (usize::from(end - start) + 1) << format;
            slice(device, 6, 2 * bits.div_ceil(16))?;
        }
    }
    Ok(())
}

/// Checks a table of a coverage and its `MathValueRecord`s, an italics
/// correction or top accent attachment table. O(n) for n records.
fn check_values(table: &[u8]) -> Result<()> {
    if let Some(coverage) = offset16(table, 0)? {
        check_coverage(coverage)?;
    }
    let count = usize::from(u16_at(table, 2)?);
    slice(table, 4, 4 * count)?;
    for index in 0..count {
        check_value(table, 4 + 4 * index)?;
    }
    Ok(())
}

/// Checks `MathKernInfo` and that its kern lists' records fit. O(n) for n
/// records.
fn check_kerns(table: &[u8]) -> Result<()> {
    if let Some(coverage) = offset16(table, 0)? {
        check_coverage(coverage)?;
    }
    let count = usize::from(u16_at(table, 2)?);
    slice(table, 4, 8 * count)?;
    for corner in 0..4 * count {
        if let Some(kern) = offset16(table, 4 + 2 * corner)? {
            let records = 2 * usize::from(u16_at(kern, 0)?) + 1;
            slice(kern, 2, 4 * records)?;
        }
    }
    Ok(())
}

/// Checks `MathVariants` and its constructions. O(c) for c
/// constructions.
fn check_variants(table: &[u8]) -> Result<()> {
    for at in [2, 4] {
        if let Some(coverage) = offset16(table, at)? {
            check_coverage(coverage)?;
        }
    }
    let count = usize::from(u16_at(table, 6)?) + usize::from(u16_at(table, 8)?);
    slice(table, 10, 2 * count)?;
    for index in 0..count {
        let Some(construction) = offset16(table, 10 + 2 * index)? else {
            continue;
        };
        let variants = usize::from(u16_at(construction, 2)?);
        slice(construction, 4, 4 * variants)?;
        if let Some(assembly) = offset16(construction, 0)? {
            check_value(assembly, 0)?;
            let parts = usize::from(u16_at(assembly, 4)?);
            slice(assembly, 6, 10 * parts)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use super::*;
    use crate::face::{Face, FaceInstance, Scratch};
    use crate::tables::Tag;
    use crate::tables::layout::tests::{coverage1, coverage2};
    use crate::tables::tests::{Bytes, sfnt};
    use crate::tables::var::tests::store;

    /// `head` with its 16-bit offset fields at the positions given pointed
    /// at the child tables, appended in order. O(n) for n bytes.
    fn parent(mut head: Vec<u8>, children: Vec<(usize, Vec<u8>)>) -> Vec<u8> {
        for (at, child) in children {
            let offset = head.len() as u16;
            head[at..at + 2].copy_from_slice(&offset.to_be_bytes());
            head.extend(child);
        }
        head
    }

    /// `header`, then a `MathValueRecord` of each value, then `tail`, then
    /// the records' device tables. O(n).
    fn records(header: &[u8], values: &[(i16, Option<Vec<u8>>)], tail: &[u8]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.bytes(header);
        let mut devices = Vec::new();
        for (value, device) in values {
            if let Some(device) = device {
                devices.push((out.len() + 2, device.clone()));
            }
            out.i16(*value).u16(0);
        }
        out.bytes(tail);
        parent(out.0, devices)
    }

    /// A format 1 device table from `start` of 2-bit `deltas`. O(n).
    fn device1(start: u16, deltas: &[i8]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(start).u16(start + deltas.len() as u16 - 1).u16(1);
        for chunk in deltas.chunks(8) {
            let mut word = 0u16;
            for (i, &delta) in chunk.iter().enumerate() {
                word |= (delta as u16 & 3) << (14 - 2 * i);
            }
            out.u16(word);
        }
        out.0
    }

    /// A VariationIndex table of `outer`, `inner`. O(1).
    fn variation_index(outer: u16, inner: u16) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(outer).u16(inner).u16(0x8000);
        out.0
    }

    /// A `MATH` table of the given subtables. O(n).
    fn math(
        constants: Option<Vec<u8>>,
        glyph_info: Option<Vec<u8>>,
        variants: Option<Vec<u8>>,
    ) -> Vec<u8> {
        let mut header = Bytes::default();
        header.u16(1).u16(0).u16(0).u16(0).u16(0);
        let children = [(4, constants), (6, glyph_info), (8, variants)]
            .into_iter()
            .filter_map(|(at, table)| Some((at, table?)))
            .collect();
        parent(header.0, children)
    }

    /// `MathConstants`: the percentages 80, 60, and 55, the minimum
    /// heights 1.500 and 1.800, and record i valued 10 × (i + 1), with
    /// `devices` on the records they name. O(1).
    fn constants(devices: &[(usize, Vec<u8>)]) -> Vec<u8> {
        let mut header = Bytes::default();
        header.i16(80).i16(60).u16(1500).u16(1800);
        let values: Vec<(i16, Option<Vec<u8>>)> = (0..51)
            .map(|i| {
                let device = devices
                    .iter()
                    .find(|(r, _)| *r == i)
                    .map(|(_, d)| d.clone());
                (10 * (i as i16 + 1), device)
            })
            .collect();
        records(&header.0, &values, &55i16.to_be_bytes())
    }

    /// A face of 1.000 units per em and `glyphs` glyphs, glyph g advancing
    /// 100 × (g + 1), with `tables`. O(n).
    fn face(glyphs: u16, tables: &[(&[u8; 4], Vec<u8>)]) -> Arc<Face> {
        let mut head = Bytes::default();
        head.u32(0x0001_0000)
            .u32(0)
            .u32(0)
            .u32(0x5f0f_3cf5)
            .u16(0)
            .u16(1000);
        head.bytes(&[0; 16])
            .i16(0)
            .i16(0)
            .i16(1000)
            .i16(1000)
            .u16(0)
            .u16(8)
            .i16(2)
            .i16(0)
            .i16(0);
        let mut hhea = Bytes::default();
        hhea.u32(0x0001_0000)
            .i16(800)
            .i16(-200)
            .i16(0)
            .bytes(&[0; 24])
            .u16(glyphs);
        let mut maxp = Bytes::default();
        maxp.u32(0x0000_5000).u16(glyphs);
        let mut hmtx = Bytes::default();
        for glyph in 0..glyphs {
            hmtx.u16(100 * (glyph + 1)).i16(0);
        }
        let mut all: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"head", head.0),
            (b"hhea", hhea.0),
            (b"hmtx", hmtx.0),
            (b"maxp", maxp.0),
        ];
        all.extend(tables.iter().cloned());
        Arc::new(Face::parse(Cow::Owned(sfnt(0x0001_0000, &all)), 0).unwrap())
    }

    fn instance(math_table: Vec<u8>) -> FaceInstance {
        FaceInstance::new(face(10, &[(b"MATH", math_table)]), &[])
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * b.abs().max(1.0)
    }

    #[test]
    fn reads_every_constant_scaled_to_the_size_with_device_deltas() {
        // AxisHeight, record 1, moves by +1, −1, and 0 pixels at 10 to 12
        // ppem.
        let face = instance(math(
            Some(constants(&[(1, device1(10, &[1, -1, 0]))])),
            None,
            None,
        ));
        let table = face.math(1000.0).unwrap();
        let constants = table.constants().unwrap();
        assert_eq!(constants.script_percent_scale_down(), 80);
        assert_eq!(constants.script_script_percent_scale_down(), 60);
        assert_eq!(constants.radical_degree_bottom_raise_percent(), 55);
        assert_eq!(
            constants.get(Constant::DelimitedSubFormulaMinHeight),
            1500.0
        );
        assert_eq!(constants.get(Constant::DisplayOperatorMinHeight), 1800.0);
        for (i, &constant) in Constant::ALL[2..].iter().enumerate() {
            assert_eq!(
                constants.get(constant),
                10.0 * (i as f32 + 1.0),
                "{constant:?}"
            );
        }
        assert_eq!(constants.get(Constant::RadicalKernAfterDegree), 510.0);
        // At twice the units per em every length doubles.
        let double = face.math(2000.0).unwrap().constants().unwrap();
        assert_eq!(double.get(Constant::DisplayOperatorMinHeight), 3600.0);
        assert_eq!(double.get(Constant::MathLeading), 20.0);
        assert_eq!(double.script_percent_scale_down(), 80);
        // At 10 ppem 20 units are 0,2 px, and the device adds a pixel; at
        // 11 it takes one away, in font units as GPOS's deltas are
        // (−1.000 / 11 truncated to −90); at 13 it does nothing.
        let at = |size: f32| face.math(size).unwrap().constants().unwrap();
        assert!(near(at(10.0).get(Constant::AxisHeight), 1.2));
        assert!(near(
            at(11.0).get(Constant::AxisHeight),
            (20.0 - 90.0) * 0.011
        ));
        assert!(near(at(13.0).get(Constant::AxisHeight), 0.26));
        // A size rounds to whole pixels per em for the device table.
        assert!(near(at(10.4).get(Constant::AxisHeight), 120.0 * 0.0104));
        assert!(near(
            at(10.5).get(Constant::AxisHeight),
            (20.0 - 90.0) * 0.0105
        ));
        assert!(near(at(0.0).get(Constant::AxisHeight), 0.0));
        // Without MathConstants there are none.
        let face = instance(math(None, None, None));
        assert!(face.math(16.0).unwrap().constants().is_none());
    }

    #[test]
    fn applies_variation_deltas_from_gdefs_store_at_the_instance() {
        let mut fvar = Bytes::default();
        fvar.u32(0x0001_0000)
            .u16(16)
            .u16(2)
            .u16(1)
            .u16(20)
            .u16(0)
            .u16(8);
        fvar.tag(b"wght").i32(0).i32(0).i32(1 << 16).u16(0).u16(256);
        // Row 0 is a decoy; row 1 moves by 40 units at full weight.
        let variation = store(1, &[vec![(0, 16384, 16384)]], &[vec![999], vec![40]], true);
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(3).bytes(&[0; 10]).u32(18).bytes(&variation);
        let mut italic = Bytes::default();
        italic.u16(0).u16(1);
        let italic = parent(
            records(&italic.0, &[(30, Some(variation_index(0, 1)))], &[]),
            vec![(0, coverage1(&[4]))],
        );
        let info = parent(vec![0; 8], vec![(0, italic)]);
        let table = math(
            Some(constants(&[
                (0, variation_index(0, 1)),
                (2, variation_index(0, 7)),
                (3, variation_index(0xffff, 0xffff)),
            ])),
            Some(info),
            None,
        );
        let face = face(
            10,
            &[(b"MATH", table), (b"GDEF", gdef.0), (b"fvar", fvar.0)],
        );
        let at = |weight: f32| FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), weight)]);
        let default = at(0.0);
        let math_default = default.math(1000.0).unwrap();
        assert_eq!(
            math_default.constants().unwrap().get(Constant::MathLeading),
            10.0
        );
        assert_eq!(math_default.glyph_info().italic_correction(4), 30.0);
        let half = at(0.5);
        let math_half = half.math(1000.0).unwrap();
        let constants = math_half.constants().unwrap();
        assert_eq!(constants.get(Constant::MathLeading), 10.0 + 20.0);
        // An inner index past the delta set's rows, and the index of no
        // variation, move nothing.
        assert_eq!(constants.get(Constant::AccentBaseHeight), 30.0);
        assert_eq!(constants.get(Constant::FlattenedAccentBaseHeight), 40.0);
        assert_eq!(constants.get(Constant::AxisHeight), 20.0);
        assert_eq!(math_half.glyph_info().italic_correction(4), 50.0);
        let full = at(1.0);
        let math_full = full.math(500.0).unwrap();
        assert_eq!(
            math_full.constants().unwrap().get(Constant::MathLeading),
            25.0
        );
    }

    /// `MathGlyphInfo`: italics corrections 30 and −40 for glyphs 2 and 5
    /// (and glyph 9 covered past the count); top accents 250 and 260 for
    /// glyphs 3 and 4; glyph 6 an extended shape; glyph 2's top right kern
    /// list at heights 100, 200, and 300 and its bottom left of no
    /// heights (and glyph 8 covered past the kern records). O(1).
    fn glyph_info() -> Vec<u8> {
        let mut header = Bytes::default();
        header.u16(0).u16(2);
        let italic = parent(
            records(&header.0, &[(30, None), (-40, None)], &[]),
            vec![(0, coverage1(&[2, 5, 9]))],
        );
        let accent = parent(
            records(&header.0, &[(250, None), (260, None)], &[]),
            vec![(0, coverage2(&[(3, 4, 0)]))],
        );
        let mut top_right = Bytes::default();
        top_right.u16(3);
        let top_right = records(
            &top_right.0,
            &[100, 200, 300, 10, 20, 30, 40].map(|v| (v, None)),
            &[],
        );
        let mut bottom_left = Bytes::default();
        bottom_left.u16(0).i16(-5).u16(0);
        let mut kerns = Bytes::default();
        kerns.u16(0).u16(1).u16(0).u16(0).u16(0).u16(0);
        let kerns = parent(
            kerns.0,
            vec![(0, coverage1(&[2, 8])), (4, top_right), (10, bottom_left.0)],
        );
        parent(
            vec![0; 8],
            vec![(0, italic), (2, accent), (4, coverage1(&[6])), (6, kerns)],
        )
    }

    #[test]
    fn reads_italics_corrections_accents_extended_shapes_and_kerns() {
        let face = instance(math(None, Some(glyph_info()), None));
        let table = face.math(1000.0).unwrap();
        let info = table.glyph_info();
        assert_eq!(info.italic_correction(2), 30.0);
        assert_eq!(info.italic_correction(5), -40.0);
        assert_eq!(info.italic_correction(9), 0.0);
        assert_eq!(info.italic_correction(3), 0.0);
        let advance = |glyph| face.advance(glyph, &mut Scratch::default());
        assert_eq!(info.top_accent_attachment(3, advance(3)), 250.0);
        assert_eq!(info.top_accent_attachment(4, advance(4)), 260.0);
        // Otherwise half the advance of 800, scaled.
        assert_eq!(info.top_accent_attachment(7, advance(7)), 400.0);
        let half = face.math(500.0).unwrap().glyph_info();
        assert_eq!(half.top_accent_attachment(7, advance(7)), 200.0);
        assert_eq!(half.top_accent_attachment(3, advance(3)), 125.0);
        assert!(info.is_extended_shape(6));
        assert!(!info.is_extended_shape(5));
        let kern = info.kern(2, Corner::TopRight).unwrap();
        assert_eq!(kern.height_count(), 3);
        assert_eq!((kern.height(0), kern.height(2)), (100.0, 300.0));
        assert_eq!((kern.value(0), kern.value(3)), (10.0, 40.0));
        for (height, kern) in [
            (-50.0, 10.0),
            (99.9, 10.0),
            (100.0, 20.0),
            (150.0, 20.0),
            (200.0, 30.0),
            (299.0, 30.0),
            (300.0, 40.0),
            (1e6, 40.0),
        ] {
            assert_eq!(info.kern_at(2, Corner::TopRight, height), kern, "{height}");
        }
        assert_eq!(info.kern_at(2, Corner::BottomLeft, 1e6), -5.0);
        assert_eq!(info.kern_at(2, Corner::BottomLeft, -1e6), -5.0);
        assert!(info.kern(2, Corner::TopLeft).is_none());
        assert_eq!(info.kern_at(2, Corner::TopLeft, 0.0), 0.0);
        assert_eq!(info.kern_at(3, Corner::TopRight, 0.0), 0.0);
        // Glyph 8 is covered past the records.
        assert!(info.kern(8, Corner::TopRight).is_none());
        // Heights scale with the size too.
        assert_eq!(half.kern_at(2, Corner::TopRight, 50.0), 10.0);
        assert_eq!(half.kern_at(2, Corner::TopRight, 49.0), 5.0);
        // Without MathGlyphInfo: nothing, and half the advance.
        let face = instance(math(None, None, None));
        let info = face.math(1000.0).unwrap().glyph_info();
        assert_eq!(info.italic_correction(2), 0.0);
        assert_eq!(info.top_accent_attachment(1, 200.0), 100.0);
        assert!(!info.is_extended_shape(6));
        assert!(info.kern(2, Corner::TopRight).is_none());
    }

    /// A part: (glyph, start connector, end connector, full advance,
    /// extender).
    type Part = (u16, u16, u16, u16, bool);

    /// A construction of `variants`, (glyph, advance), and an assembly of
    /// `parts` with an italics correction of 7. O(n).
    fn construction(variants: &[(u16, u16)], parts: Option<&[Part]>) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(0).u16(variants.len() as u16);
        for &(glyph, advance) in variants {
            out.u16(glyph).u16(advance);
        }
        let Some(parts) = parts else {
            return out.0;
        };
        let mut assembly = Bytes::default();
        assembly.i16(7).u16(0).u16(parts.len() as u16);
        for &(glyph, start, end, full, extender) in parts {
            assembly
                .u16(glyph)
                .u16(start)
                .u16(end)
                .u16(full)
                .u16(u16::from(extender));
        }
        parent(out.0, vec![(0, assembly.0)])
    }

    /// `MathVariants` of minimum overlap `overlap`, with vertical
    /// constructions for glyphs 1 and 2, and horizontal ones for glyphs 1
    /// and 3, glyph 3's offset null. O(n).
    fn variants(overlap: u16, vertical: [Vec<u8>; 2], horizontal: Vec<u8>) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(overlap).u16(0).u16(0).u16(2).u16(2);
        out.u16(0).u16(0).u16(0).u16(0);
        let [first, second] = vertical;
        parent(
            out.0,
            vec![
                (2, coverage1(&[1, 2])),
                (4, coverage1(&[1, 3])),
                (10, first),
                (12, second),
                (14, horizontal),
            ],
        )
    }

    /// A bottom, an extender, and a top, each 100 long: the bottom's end
    /// connector 50, the extender's 80 at each end, and the top's start
    /// connector 30.
    const PARTS: [Part; 3] = [
        (4, 0, 50, 100, false),
        (5, 80, 80, 100, true),
        (6, 30, 0, 100, false),
    ];

    /// A face whose glyph 1 grows vertically through variants of 100,
    /// 200, and 150, then [`PARTS`] with a minimum overlap of 10, and
    /// horizontally through variants of 120 and 240; glyph 2 vertically
    /// through an assembly of the bottom alone.
    fn stretch_face() -> FaceInstance {
        instance(math(
            None,
            None,
            Some(variants(
                10,
                [
                    construction(&[(1, 100), (7, 200), (8, 150)], Some(&PARTS)),
                    construction(&[], Some(&PARTS[..1])),
                ],
                construction(&[(1, 120), (9, 240)], None),
            )),
        ))
    }

    /// The repetitions, length, and glyphs with offsets of the assembly
    /// `stretched` is. O(g) for g glyphs.
    fn assembled(stretched: Stretched) -> (u32, f32, Vec<(u16, f32)>) {
        match stretched {
            Stretched::Assembly(assembly) => (
                assembly.repetitions(),
                assembly.length(),
                assembly.glyphs().collect(),
            ),
            other => panic!("not an assembly: {other:?}"),
        }
    }

    #[test]
    fn reads_constructions_variants_and_assemblies() {
        let face = stretch_face();
        let table = face.math(2000.0).unwrap();
        let variants = table.variants();
        assert_eq!(variants.min_connector_overlap(), 20.0);
        let vertical = variants.construction(1, Axis::Vertical).unwrap();
        assert_eq!(
            vertical.variants().collect::<Vec<_>>(),
            [(1, 200.0), (7, 400.0), (8, 300.0)].map(|(glyph, advance)| Variant { glyph, advance })
        );
        let assembly = vertical.assembly().unwrap();
        assert_eq!(assembly.italic_correction(), 14.0);
        assert_eq!(
            assembly.part(1),
            Some(GlyphPart {
                glyph: 5,
                start_connector: 160.0,
                end_connector: 160.0,
                full_advance: 200.0,
                extender: true
            })
        );
        assert_eq!(assembly.parts().count(), 3);
        assert!(assembly.part(3).is_none());
        let horizontal = variants.construction(1, Axis::Horizontal).unwrap();
        assert!(horizontal.assembly().is_none());
        assert_eq!(
            horizontal.variant(1),
            Some(Variant {
                glyph: 9,
                advance: 480.0
            })
        );
        assert!(horizontal.variant(2).is_none());
        assert!(variants.construction(3, Axis::Horizontal).is_none());
        assert!(variants.construction(3, Axis::Vertical).is_none());
        assert!(variants.construction(2, Axis::Horizontal).is_none());
        let empty = instance(math(None, None, None));
        let empty = empty.math(1000.0).unwrap().variants();
        assert_eq!(empty.min_connector_overlap(), 0.0);
        assert!(empty.construction(1, Axis::Vertical).is_none());
        // A coverage that covers glyph 3 past the one construction.
        let mut header = Bytes::default();
        header.u16(10).u16(0).u16(0).u16(1).u16(0).u16(0);
        let past = instance(math(
            None,
            None,
            Some(parent(
                header.0,
                vec![
                    (2, coverage1(&[1, 3])),
                    (10, construction(&[(1, 100)], None)),
                ],
            )),
        ));
        let past = past.math(1000.0).unwrap().variants();
        assert!(past.construction(1, Axis::Vertical).is_some());
        assert!(past.construction(3, Axis::Vertical).is_none());
        assert!(past.construction(1, Axis::Horizontal).is_none());
    }

    #[test]
    fn stretches_to_the_first_variant_that_reaches_the_target() {
        let face = stretch_face();
        let table = face.math(1000.0).unwrap();
        let variant = |stretched: Stretched| match stretched {
            Stretched::Variant(variant) => (variant.glyph, variant.advance),
            other => panic!("not a variant: {other:?}"),
        };
        let vertical = |target| variant(table.stretch(1, Axis::Vertical, target));
        assert_eq!(vertical(50.0), (1, 100.0));
        assert_eq!(vertical(100.0), (1, 100.0));
        // The first that reaches it, not the closest.
        assert_eq!(vertical(120.0), (7, 200.0));
        assert_eq!(vertical(200.0), (7, 200.0));
        // Past the variants without an assembly, the largest.
        assert_eq!(
            variant(table.stretch(1, Axis::Horizontal, 500.0)),
            (9, 240.0)
        );
        assert!(matches!(
            table.stretch(3, Axis::Vertical, 50.0),
            Stretched::Unchanged
        ));
        // An assembly without extenders serves only targets it reaches.
        assert_eq!(
            assembled(table.stretch(2, Axis::Vertical, 50.0)),
            (0, 100.0, vec![(4, 0.0)])
        );
        assert!(matches!(
            table.stretch(2, Axis::Vertical, 150.0),
            Stretched::Unchanged
        ));
    }

    #[test]
    fn assembles_with_every_joint_shrunk_alike_to_the_target() {
        let face = stretch_face();
        let table = face.math(1000.0).unwrap();
        let stretch = |target| assembled(table.stretch(1, Axis::Vertical, target));
        // With one extender the joints overlap by at most 50 and 30, so the
        // assembly spans 220 to 280; below that it stays at 220, as the
        // assembly without it reaches only 190.
        assert_eq!(
            stretch(205.0),
            (1, 220.0, vec![(4, 0.0), (5, 50.0), (6, 120.0)])
        );
        // Both joints shrink by 15.
        assert_eq!(
            stretch(250.0),
            (1, 250.0, vec![(4, 0.0), (5, 65.0), (6, 150.0)])
        );
        // The second joint stops at 10, and the first shrinks on to 20.
        assert_eq!(
            stretch(270.0),
            (1, 270.0, vec![(4, 0.0), (5, 80.0), (6, 170.0)])
        );
        assert_eq!(
            stretch(280.0),
            (1, 280.0, vec![(4, 0.0), (5, 90.0), (6, 180.0)])
        );
        // Two extenders: joints of at most 50, 80, and 30, all shrunk by
        // 20, the last stopping at 10.
        assert_eq!(
            stretch(300.0),
            (2, 300.0, vec![(4, 0.0), (5, 70.0), (5, 110.0), (6, 200.0)])
        );
        // Shrunk by 40, the first and last stopping at 10.
        assert_eq!(
            stretch(340.0),
            (2, 340.0, vec![(4, 0.0), (5, 90.0), (5, 150.0), (6, 240.0)])
        );
        // At twice the size every length doubles.
        let double = face.math(2000.0).unwrap();
        assert_eq!(
            assembled(double.stretch(1, Axis::Vertical, 680.0)),
            (2, 680.0, vec![(4, 0.0), (5, 180.0), (5, 300.0), (6, 480.0)])
        );
    }

    #[test]
    fn caps_repetitions_and_parts() {
        let face = stretch_face();
        let table = face.math(1000.0).unwrap();
        // 1.000 repetitions at the minimum overlap reach 190 + 1.000 × 90.
        let (repetitions, length, glyphs) = assembled(table.stretch(1, Axis::Vertical, 1e9));
        assert_eq!(
            (repetitions, length, glyphs.len()),
            (MAX_REPETITIONS, 90_190.0, 1002)
        );
        assert_eq!(glyphs[1001], (6, 90_090.0));
        let (repetitions, length, _) = assembled(table.stretch(1, Axis::Vertical, f32::INFINITY));
        assert_eq!((repetitions, length), (MAX_REPETITIONS, 90_190.0));
        // Just within the cap, the target is reached.
        assert_eq!(
            assembled(table.stretch(1, Axis::Vertical, 90_101.0)).0,
            MAX_REPETITIONS
        );
        assert_eq!(
            assembled(table.stretch(1, Axis::Vertical, 90_100.0)).0,
            MAX_REPETITIONS - 1
        );
        // An assembly of MAX_PARTS parts is built; one of more is not, and
        // the largest variant serves.
        let parts = |count: usize| vec![(4u16, 0u16, 0u16, 100u16, false); count];
        let face = instance(math(
            None,
            None,
            Some(variants(
                10,
                [
                    construction(&[(1, 50)], Some(&parts(usize::from(MAX_PARTS)))),
                    construction(&[(1, 50)], Some(&parts(usize::from(MAX_PARTS) + 1))),
                ],
                construction(&[], None),
            )),
        ));
        let table = face.math(1000.0).unwrap();
        let (_, length, glyphs) = assembled(table.stretch(1, Axis::Vertical, 500.0));
        assert_eq!((length, glyphs.len()), (6400.0 - 630.0, 64));
        assert!(matches!(
            table.stretch(2, Axis::Vertical, 500.0),
            Stretched::Variant(Variant { glyph: 1, .. })
        ));
    }

    #[test]
    fn assembles_an_extender_alone_and_connectors_shorter_than_the_overlap() {
        // One extender, connectors of 20, and a minimum overlap of 10.
        let alone = construction(&[], Some(&[(5, 20, 20, 100, true)]));
        // Connectors of 5, below the minimum overlap of 10, overlap by 10.
        let short = construction(&[], Some(&[(4, 0, 5, 100, false), (5, 5, 5, 100, true)]));
        let face = instance(math(
            None,
            None,
            Some(variants(10, [alone, short], construction(&[], None))),
        ));
        let table = face.math(1000.0).unwrap();
        let stretch = |glyph, target| assembled(table.stretch(glyph, Axis::Vertical, target));
        assert_eq!(stretch(1, 50.0), (1, 100.0, vec![(5, 0.0)]));
        // Three repetitions reach 280 at the minimum; the connectors allow
        // 20 at each of the two joints, so the assembly stays at 260.
        assert_eq!(
            stretch(1, 250.0),
            (3, 260.0, vec![(5, 0.0), (5, 80.0), (5, 160.0)])
        );
        assert_eq!(
            stretch(1, 270.0),
            (3, 270.0, vec![(5, 0.0), (5, 85.0), (5, 170.0)])
        );
        // The joints overlap by the minimum, past what the connectors
        // allow, and the assembly keeps its maximal length.
        assert_eq!(stretch(2, 150.0), (1, 190.0, vec![(4, 0.0), (5, 90.0)]));
        assert_eq!(
            stretch(2, 250.0),
            (2, 280.0, vec![(4, 0.0), (5, 90.0), (5, 180.0)])
        );
    }

    #[test]
    fn leaves_assemblies_that_cannot_grow_and_targets_that_are_not_numbers() {
        // An extender no longer than the minimum overlap adds nothing.
        let flat = construction(
            &[(1, 60)],
            Some(&[(4, 0, 50, 100, false), (5, 50, 50, 10, true)]),
        );
        let alone = construction(&[], Some(&[(5, 20, 20, 100, true)]));
        let face = instance(math(
            None,
            None,
            Some(variants(10, [flat, alone], construction(&[], None))),
        ));
        let table = face.math(1000.0).unwrap();
        assert_eq!(
            assembled(table.stretch(1, Axis::Vertical, 95.0)),
            (0, 100.0, vec![(4, 0.0)])
        );
        assert!(matches!(
            table.stretch(1, Axis::Vertical, 150.0),
            Stretched::Variant(Variant { glyph: 1, .. })
        ));
        for glyph in [1, 2] {
            assert!(matches!(
                table.stretch(glyph, Axis::Vertical, f32::NAN),
                Stretched::Unchanged
            ));
        }
    }

    #[test]
    fn reads_variants_and_parts_only_where_their_records_are_whole() {
        let scale = Scale {
            factor: 2.0,
            ppem: 0,
            upem: 1000,
            store: None,
            scalars: &[],
        };
        // Three variants counted, two and a half there.
        let mut data = Bytes::default();
        data.u16(0).u16(3).u16(1).u16(100).u16(2).u16(200).u16(3);
        let construction = MathGlyphConstruction {
            data: &data.0,
            scale,
        };
        let whole = [(1, 200.0), (2, 400.0)].map(|(glyph, advance)| Variant { glyph, advance });
        assert_eq!(construction.variants().collect::<Vec<_>>(), whole);
        assert_eq!(construction.variant(1), Some(whole[1]));
        assert!(construction.variant(2).is_none());
        // Three parts counted, two and four fifths there.
        let mut data = Bytes::default();
        data.i16(0).u16(0).u16(3);
        data.u16(4).u16(0).u16(10).u16(30).u16(0);
        data.u16(5).u16(10).u16(10).u16(20).u16(1);
        data.u16(6).u16(10).u16(0).u16(30);
        let assembly = GlyphAssembly {
            data: &data.0,
            scale,
        };
        let parts: Vec<_> = assembly.parts().collect();
        assert_eq!(
            parts.iter().map(|part| part.glyph).collect::<Vec<_>>(),
            [4, 5]
        );
        assert_eq!(assembly.part(1), Some(parts[1]));
        assert!(parts[1].extender && parts[1].full_advance == 40.0);
        assert!(assembly.part(2).is_none());
    }

    #[test]
    fn checks_kern_lists_that_share_records_in_linear_time() {
        // 65.535 kern records whose every corner points 65.534 bytes on,
        // into the records themselves, where 0xFFFE words make a list of
        // 65.534 heights, and every device offset there points at more of
        // them: checking each list's records would take 3 × 10¹⁰ steps.
        let length = 65_534 + 2 + 4 * (2 * 65_534 + 1);
        let mut kerns = [0xff, 0xfe].repeat(length / 2);
        kerns[0..4].copy_from_slice(&[0, 0, 0xff, 0xff]);
        let table = math(None, Some(parent(vec![0; 8], vec![(6, kerns)])), None);
        assert!(check(&table).is_ok());
        let face = instance(table);
        let info = face.math(1000.0).unwrap().glyph_info();
        assert!(info.kern(0xfffe, Corner::TopRight).is_none());
        // Kern lists shared by glyphs read alike, past-the-end device
        // tables moving nothing.
        let mut list = Bytes::default();
        list.u16(1)
            .i16(100)
            .u16(0xfff0)
            .i16(10)
            .u16(0)
            .i16(20)
            .u16(0);
        let mut kerns = Bytes::default();
        kerns.u16(0).u16(2).bytes(&[0; 16]);
        let mut kerns = parent(kerns.0, vec![(0, coverage1(&[2, 3])), (4, list.0)]);
        let shared = u16::from_be_bytes([kerns[4], kerns[5]]);
        kerns[12..14].copy_from_slice(&shared.to_be_bytes());
        let table = math(None, Some(parent(vec![0; 8], vec![(6, kerns)])), None);
        assert!(check(&table).is_ok());
        let face = instance(table);
        let info = face.math(1000.0).unwrap().glyph_info();
        for glyph in [2, 3] {
            assert_eq!(info.kern_at(glyph, Corner::TopRight, 99.0), 10.0);
            assert_eq!(info.kern_at(glyph, Corner::TopRight, 100.0), 20.0);
        }
    }

    #[test]
    fn ignores_a_malformed_table_for_the_face() {
        let mut device = Bytes::default();
        // A format 3 device table over 10 to 100 ppem needs 92 more bytes.
        device.u16(10).u16(100).u16(3);
        let mut bad_coverage = Bytes::default();
        bad_coverage.u16(0).u16(1).i16(30).u16(0);
        let bad_coverage = parent(bad_coverage.0, vec![(0, vec![0, 3, 0, 0])]);
        let mut kerns = Bytes::default();
        kerns.u16(0).u16(1).u16(0).u16(0).u16(0).u16(0);
        // A kern list of 100 heights with none of its records.
        let kerns = parent(kerns.0, vec![(0, coverage1(&[2])), (4, vec![0, 100])]);
        let mut records_short = Bytes::default();
        records_short.u16(0).u16(9);
        let mut construction_past =
            variants(10, [vec![0, 0, 0, 0], vec![0, 0, 0, 0]], vec![0, 0, 0, 0]);
        construction_past[10..12].copy_from_slice(&0xfff0u16.to_be_bytes());
        let mut parts_short = Bytes::default();
        parts_short.i16(0).u16(0).u16(50);
        let parts_short = parent(vec![0, 0, 0, 0], vec![(0, parts_short.0)]);
        let mut version = math(None, None, None);
        version[1] = 2;
        let full = constants(&[]);
        let malformed = [
            ("version 2", version),
            ("a short header", vec![0, 1, 0, 0, 0, 0, 0, 0]),
            (
                "truncated constants",
                math(Some(full[..100].to_vec()), None, None),
            ),
            (
                "a device past the end",
                math(Some(constants(&[(5, device.0)])), None, None),
            ),
            (
                "a coverage of format 3",
                math(
                    None,
                    Some(parent(vec![0; 8], vec![(0, bad_coverage)])),
                    None,
                ),
            ),
            (
                "a kern list past the end",
                math(None, Some(parent(vec![0; 8], vec![(6, kerns)])), None),
            ),
            (
                "kern records past the end",
                math(
                    None,
                    Some(parent(vec![0; 8], vec![(6, records_short.0)])),
                    None,
                ),
            ),
            (
                "a construction past the end",
                math(None, None, Some(construction_past)),
            ),
            (
                "parts past the end",
                math(
                    None,
                    None,
                    Some(variants(
                        10,
                        [parts_short, vec![0, 0, 0, 0]],
                        vec![0, 0, 0, 0],
                    )),
                ),
            ),
        ];
        for (name, table) in malformed {
            assert!(check(&table).is_err(), "{name}");
            let header_ok = check_header(&table).is_ok();
            let opened = instance(table);
            assert_eq!(opened.advance(3, &mut Scratch::default()), 400.0, "{name}");
            match (header_ok, opened.math(16.0)) {
                (false, None) => {}
                (true, Some(math)) => {
                    let info = math.glyph_info();
                    let variants = math.variants();
                    if name == "truncated constants" {
                        assert!(math.constants().is_none(), "{name}");
                    } else if let Some(constants) = math.constants() {
                        for constant in Constant::ALL {
                            let _ = constants.get(constant);
                        }
                    }
                    assert!(
                        name != "a device past the end"
                            || near(
                                math.constants().unwrap().get(Constant::SubscriptTopMax),
                                60.0 * 16.0 / 1000.0
                            ),
                        "{name}"
                    );
                    if name == "a coverage of format 3" {
                        assert_eq!(info.italic_correction(2), 0.0, "{name}");
                        assert!(!info.is_extended_shape(2), "{name}");
                    }
                    for glyph in [0, 2, 3, 9] {
                        let _ = info.italic_correction(glyph);
                        let _ = info.top_accent_attachment(glyph, 400.0);
                        let _ = info.is_extended_shape(glyph);
                        for corner in [
                            Corner::TopRight,
                            Corner::TopLeft,
                            Corner::BottomRight,
                            Corner::BottomLeft,
                        ] {
                            if name == "a kern list past the end" {
                                assert!(info.kern(glyph, corner).is_none(), "{name}");
                                assert_eq!(info.kern_at(glyph, corner, 50.0), 0.0, "{name}");
                            } else if let Some(kern) = info.kern(glyph, corner) {
                                for i in 0..=kern.height_count() {
                                    let _ = kern.height(i);
                                    let _ = kern.value(i);
                                }
                                let _ = kern.at(50.0);
                            }
                        }
                        for axis in [Axis::Vertical, Axis::Horizontal] {
                            if let Some(c) = variants.construction(glyph, axis) {
                                let _ = c.variant_count();
                                let _ = c.variant(0);
                                let _ = c.variants().count();
                                if let Some(a) = c.assembly() {
                                    let _ = a.italic_correction();
                                    let _ = a.part_count();
                                    let _ = a.part(0);
                                    let _ = a.parts().count();
                                }
                            }
                            let _ = math.stretch(glyph, axis, 50.0);
                        }
                    }
                    if name == "parts past the end" {
                        assert!(matches!(
                            math.stretch(1, Axis::Vertical, -10.0),
                            Stretched::Unchanged
                        ));
                    }
                }
                (ok, got) => panic!("{name}: header_ok={ok}, math={}", got.is_some()),
            }
        }
        // Out-of-bounds header offsets are rejected on open.
        for at in [4usize, 6, 8] {
            let mut oob = math(None, None, None);
            oob[at..at + 2].copy_from_slice(&0x00ffu16.to_be_bytes());
            assert!(check_header(&oob).is_err(), "offset at {at}");
            assert!(instance(oob).math(16.0).is_none(), "offset at {at}");
        }
        // Truncated MathConstants, bad extended coverage, truncated kern count,
        // huge/invalid device table, and truncated assembly part count never panic.
        let mut huge_device = Bytes::default();
        huge_device.u16(0).u16(u16::MAX).u16(3);
        let with_huge = instance(math(Some(constants(&[(0, huge_device.0)])), None, None));
        assert!(near(
            with_huge
                .math(1000.0)
                .unwrap()
                .constants()
                .unwrap()
                .get(Constant::MathLeading),
            10.0
        ));
        let bad_ext = math(
            None,
            Some(parent(vec![0; 8], vec![(4, vec![0, 3, 0, 1, 0, 2])])),
            None,
        );
        assert!(
            !instance(bad_ext)
                .math(1000.0)
                .unwrap()
                .glyph_info()
                .is_extended_shape(2)
        );
        let mut trunc_kern = Bytes::default();
        trunc_kern.u16(0).u16(1).u16(0).u16(0).u16(0).u16(0);
        let trunc_kern = parent(
            trunc_kern.0,
            vec![(0, coverage1(&[2])), (4, vec![0, 5, 0, 1])],
        );
        let trunc_kern_face = instance(math(
            None,
            Some(parent(vec![0; 8], vec![(6, trunc_kern)])),
            None,
        ));
        let tk_info = trunc_kern_face.math(1000.0).unwrap().glyph_info();
        assert!(tk_info.kern(2, Corner::TopRight).is_none());
        assert_eq!(tk_info.kern_at(2, Corner::TopRight, 10.0), 0.0);
        // Truncated MathTopAccentAttachment falls back to advance / 2.0 rather
        // than returning 0.0 (coverage index 2 exceeds the 2 records that fit).
        let mut trunc_accent = Bytes::default();
        trunc_accent.u16(0).u16(5);
        let trunc_accent = parent(trunc_accent.0, vec![(0, coverage1(&[0, 1, 2]))]);
        let trunc_accent_face = instance(math(
            None,
            Some(parent(vec![0; 8], vec![(2, trunc_accent)])),
            None,
        ));
        let ta_info = trunc_accent_face.math(1000.0).unwrap().glyph_info();
        assert_eq!(ta_info.top_accent_attachment(2, 500.0), 250.0);
        let mut trunc_parts = Bytes::default();
        trunc_parts.i16(0).u16(0).u16(50);
        let trunc_parts = parent(vec![0, 0, 0, 0], vec![(0, trunc_parts.0)]);
        let trunc_parts_face = instance(math(
            None,
            None,
            Some(variants(
                10,
                [trunc_parts, vec![0, 0, 0, 0]],
                vec![0, 0, 0, 0],
            )),
        ));
        let tp_math = trunc_parts_face.math(1000.0).unwrap();
        let tp_asm = tp_math
            .variants()
            .construction(1, Axis::Vertical)
            .unwrap()
            .assembly()
            .unwrap();
        assert_eq!(tp_asm.part_count(), 0);
        assert_eq!(tp_asm.parts().count(), 0);
        assert!(matches!(
            tp_math.stretch(1, Axis::Vertical, -10.0),
            Stretched::Unchanged
        ));
        // A device table of an unknown format is valid and moves nothing.
        let mut unknown = Bytes::default();
        unknown.u16(10).u16(12).u16(7);
        let unknown = instance(math(Some(constants(&[(0, unknown.0)])), None, None));
        let constants = unknown.math(11.0).unwrap().constants().unwrap();
        assert!(near(constants.get(Constant::MathLeading), 0.11));
        // A face without the table has none.
        assert!(FaceInstance::new(face(10, &[]), &[]).math(16.0).is_none());
    }
}
