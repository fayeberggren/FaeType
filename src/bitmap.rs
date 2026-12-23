//! Bitmap glyphs (`docs/design.md`, Colour glyphs and Embedded images):
//! colour strikes from `CBDT`/`CBLC` and `sbix`, and monochrome and grey
//! strikes from `EBDT`/`EBLC`.
//!
//! [`color_glyph`] draws a glyph from the nearest colour strike at or above
//! the requested ppem whose record for it decodes, else from the largest
//! that does, `CBDT` before `sbix`, scaled to the requested size by
//! `scale::resize`. Only PNG (`CBDT` formats 17–19, `sbix` `png `) and
//! JPEG (`sbix` `jpg `) records decode; a `dupe` is followed once, and any
//! other type (`emjc`, `tiff`, `pdf `, `mask`, the `CBDT` bitmap formats)
//! is skipped. Each image is untrusted: it decodes through `src/image/`
//! within 4.096 × 4.096 pixels, and the images one glyph tries take at
//! most [`image::MAX_WORK`] reading and decoding work together
//! ([`image::Work`]), so strikes sharing one record cannot multiply it; an
//! image that fails, passes a limit, or would scale past 4.096 pixels a
//! side is skipped while the other strikes are still tried. That work, and
//! scaling's, goes into the glyph's face's decode strain
//! ([`crate::face::Meter::Decode`]). A glyph with records of which none
//! decodes draws its outline, or when it has none, `.notdef` ([`Color`]).
//! Only a table's first [`MAX_STRIKES`](crate::tables::MAX_STRIKES)
//! strikes are read, so a draw looks for a glyph that none holds, or that
//! fails in each, in no more.
//!
//! [`coverage_glyph`] draws an `EBDT` glyph, in place of the outline, only
//! at a strike's exact ppem and only while [`EmbeddedBitmap`] is on, its
//! default; it is never scaled.

mod scale;
#[cfg(test)]
pub(crate) mod tests;

use crate::face::{Face, MAX_DECODED, Meter};
use crate::image::part::Part;
use crate::image::{self, Form, Work, jpeg, png};
use crate::tables::ebdt::{self, Ebdt, Image};
use crate::tables::eblc::{self, Eblc, Location};
use crate::tables::glyf::{self, Glyph, Loca};
use crate::tables::metrics::Metrics;
use crate::tables::sbix::Sbix;
use crate::tables::{Error, Font, Result, Tag};

/// The deepest nesting of `EBDT` composites.
const MAX_COMPOSITE_DEPTH: u32 = 16;

/// The most work one `EBDT` glyph takes over every strike it tries: a unit
/// for each pixel of the bitmaps it draws, its components' included, and
/// [`EBDT_BITMAP_WORK`] for each bitmap. At least 16 bitmaps of any size fit.
const MAX_EBDT_WORK: usize = 1 << 20;

/// The work of an `EBDT` bitmap besides its pixels.
const EBDT_BITMAP_WORK: usize = 256;

mod tag {
    use super::Tag;
    pub const CBLC: Tag = Tag::new(b"CBLC");
    pub const CBDT: Tag = Tag::new(b"CBDT");
    pub const EBLC: Tag = Tag::new(b"EBLC");
    pub const EBDT: Tag = Tag::new(b"EBDT");
    pub const SBIX: Tag = Tag::new(b"sbix");
    pub const GLYF: Tag = Tag::new(b"glyf");
    pub const LOCA: Tag = Tag::new(b"loca");
    pub const HMTX: Tag = Tag::new(b"hmtx");
    pub const CFF: Tag = Tag::new(b"CFF ");
    pub const CFF2: Tag = Tag::new(b"CFF2");
    pub const PNG: Tag = Tag::new(b"png ");
    pub const JPG: Tag = Tag::new(b"jpg ");
}

/// What a glyph draws as from the face's colour strikes.
#[derive(Clone, Debug, PartialEq)]
pub enum Color {
    /// A bitmap from a strike: the glyph's own, or `.notdef`'s for a glyph
    /// without an outline whose records all fail.
    Bitmap(ColorGlyph),
    /// The glyph's outline: it has no record in any strike, or none that
    /// decodes and an outline of its own.
    Outline,
    /// `.notdef`'s outline: the glyph's records all fail, it has no
    /// outline, and `.notdef` has no bitmap that decodes.
    Notdef,
}

/// A colour glyph at the requested size.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorGlyph {
    pub width: u32,
    pub height: u32,
    /// RGBA8 rows, top to bottom, in [`Form::Texture`]: colour
    /// premultiplied in linear light and sRGB-encoded, alpha linear.
    pub pixels: Vec<u8>,
    /// From the pen to the bitmap's left edge, rightward, in pixels.
    pub left: f32,
    /// From the baseline to the bitmap's top edge, upward, in pixels.
    pub top: f32,
    /// The horizontal advance in pixels.
    pub advance: f32,
    /// `sbix`'s flag to draw the outline over the bitmap.
    pub outline_over: bool,
}

/// An `EBDT` glyph at its strike's size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageGlyph {
    pub width: u32,
    pub height: u32,
    /// 8-bit coverage rows, top to bottom.
    pub coverage: Vec<u8>,
    /// From the pen to the bitmap's left edge, rightward, in pixels.
    pub left: i32,
    /// From the baseline to the bitmap's top edge, upward, in pixels.
    pub top: i32,
    pub advance: i32,
}

/// Fontconfig's `embeddedbitmap`: whether `EBDT` strikes replace outlines
/// at their sizes. On by default, as in Fontconfig.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddedBitmap(pub bool);

impl Default for EmbeddedBitmap {
    fn default() -> EmbeddedBitmap {
        EmbeddedBitmap(true)
    }
}

/// A glyph's result in one colour table.
enum Found {
    Drawn(ColorGlyph),
    /// The table has a record for the glyph, but none decodes.
    Failed,
    /// The table has no record for the glyph.
    Absent,
}

/// What `glyph` draws as from the face's colour strikes at `ppem` pixels
/// per em. O(s × (log r + log n) + b + p + k) for s strikes, r index records
/// per `CBLC` strike, n glyphs of the largest index subtable searched, the
/// b bytes and p pixels of the images tried and the k blocks their JPEG
/// scans code, together within [`image::MAX_WORK`], and the pixels
/// written, plus O(s log s) once a face to order its strikes by size.
pub fn color_glyph(face: &Face, glyph: u16, ppem: f32) -> Color {
    let mut work = Work::new(image::MAX_WORK);
    let color = color_glyph_within(face, glyph, ppem, &mut work);
    let drawn = matches!(color, Color::Bitmap(_));
    face.strain_by(Meter::Decode, work.spent(), MAX_DECODED, drawn);
    color
}

/// [`color_glyph`] with its images within `work`. O(as for it).
fn color_glyph_within(face: &Face, glyph: u16, ppem: f32, work: &mut Work) -> Color {
    if !(ppem.is_finite() && ppem > 0.0) || glyph >= face.glyph_count {
        return Color::Outline;
    }
    let mut failed = false;
    for table in [cbdt_glyph, sbix_glyph] {
        match table(face, glyph, ppem, work) {
            Found::Drawn(drawn) => return Color::Bitmap(drawn),
            Found::Failed => failed = true,
            Found::Absent => {}
        }
    }
    let font = face.font();
    if !failed || has_outline(&font, face, glyph) {
        return Color::Outline;
    }
    if glyph != 0 {
        for table in [cbdt_glyph, sbix_glyph] {
            if let Found::Drawn(drawn) = table(face, 0, ppem, work) {
                return Color::Bitmap(drawn);
            }
        }
    }
    Color::Notdef
}

/// Whether the face has colour strikes that parse: `CBDT` with `CBLC`, or
/// `sbix`. O(log t) for t tables.
pub fn has_color_strikes(face: &Face) -> bool {
    let font = face.font();
    let cbdt = match (font.table(tag::CBLC), font.table(tag::CBDT)) {
        (Some(cblc), Some(cbdt)) => Eblc::parse(cblc).is_ok() && Ebdt::parse(cbdt).is_ok(),
        _ => false,
    };
    cbdt || font
        .table(tag::SBIX)
        .is_some_and(|data| Sbix::parse(data, face.glyph_count).is_ok())
}

/// Whether a colour strike of the face, `CBDT` or `sbix`, holds a record
/// for `glyph`, whether or not it decodes. O(s × (log r + log n)) for s
/// strikes, r index records per `CBLC` strike, and n glyphs of the
/// largest index subtable searched.
pub fn has_color_record(face: &Face, glyph: u16) -> bool {
    if glyph >= face.glyph_count {
        return false;
    }
    let font = face.font();
    if let (Some(cblc), Some(cbdt)) = (font.table(tag::CBLC), font.table(tag::CBDT)) {
        if let (Ok(cblc), Ok(_)) = (Eblc::parse(cblc), Ebdt::parse(cbdt)) {
            let found = (0..cblc.strike_count()).any(|index| {
                cblc.strike(index)
                    .is_ok_and(|strike| matches!(cblc.locate(&strike, glyph), Ok(Some(_))))
            });
            if found {
                return true;
            }
        }
    }
    let Some(Ok(sbix)) = font
        .table(tag::SBIX)
        .map(|data| Sbix::parse(data, face.glyph_count))
    else {
        return false;
    };
    (0..sbix.strike_count()).any(|index| {
        sbix.strike(index)
            .is_ok_and(|strike| matches!(strike.record(glyph), Ok(Some(_))))
    })
}

/// `glyph`'s `glyf` header, `None` when the face has no `glyf` or the
/// glyph is empty there. O(1).
fn glyf_header<'a>(font: &Font<'a>, face: &Face, glyph: u16) -> Option<Glyph<'a>> {
    let loca = Loca::new(
        font.table(tag::LOCA)?,
        face.head.long_loca,
        face.glyph_count,
    )
    .ok()?;
    glyf::glyph(font.table(tag::GLYF)?, &loca, glyph).ok()?
}

/// Whether `glyph` has an outline: contours in `glyf`, or any glyph of a
/// CFF or CFF2 face, whose charstrings are not run here. O(log t) for t
/// tables.
fn has_outline(font: &Font, face: &Face, glyph: u16) -> bool {
    if font.table(tag::GLYF).is_some() {
        return glyf_header(font, face, glyph).is_some_and(|header| header.contours != 0);
    }
    font.table(tag::CFF).is_some() || font.table(tag::CFF2).is_some()
}

/// A face's colour strikes that parse, of ppem above 0, which can scale,
/// ordered by size once for every draw ([`Face::color_strikes`]):
/// `CBLC`'s when it and `CBDT` parse, and `sbix`'s.
pub(crate) struct Strikes {
    cbdt: Sizes,
    sbix: Sizes,
}

impl Strikes {
    /// The face's strikes, ordered. O(s log s) for s strikes.
    pub(crate) fn of(face: &Face) -> Strikes {
        let font = face.font();
        let cbdt = match (font.table(tag::CBLC), font.table(tag::CBDT)) {
            (Some(cblc), Some(cbdt)) => match (Eblc::parse(cblc), Ebdt::parse(cbdt)) {
                (Ok(cblc), Ok(_)) => Sizes::new((0..cblc.strike_count()).filter_map(|index| {
                    let strike = cblc.strike(index).ok()?;
                    Some((index as u32, u16::from(strike.ppem_y)))
                })),
                _ => Sizes::default(),
            },
            _ => Sizes::default(),
        };
        let sbix = match font
            .table(tag::SBIX)
            .map(|data| Sbix::parse(data, face.glyph_count))
        {
            Some(Ok(table)) => Sizes::new(
                (0..table.strike_count())
                    .filter_map(|index| Some((index as u32, table.strike(index).ok()?.ppem))),
            ),
            _ => Sizes::default(),
        };
        Strikes { cbdt, sbix }
    }
}

/// One table's strikes by size: their indices, sorted by size and then by
/// their order in the table, and each distinct size with the position of
/// its first strike among them.
#[derive(Default)]
struct Sizes {
    indices: Box<[u32]>,
    groups: Box<[(u16, u32)]>,
}

impl Sizes {
    /// `strikes`, each an index and its size, without those of size 0.
    /// O(s log s) for s strikes.
    fn new(strikes: impl Iterator<Item = (u32, u16)>) -> Sizes {
        let mut sorted: Vec<(u16, u32)> = strikes
            .filter(|&(_, size)| size > 0)
            .map(|(index, size)| (size, index))
            .collect();
        sorted.sort_unstable();
        let mut groups: Vec<(u16, u32)> = Vec::new();
        for (at, &(size, _)) in sorted.iter().enumerate() {
            if groups.last().is_none_or(|&(last, _)| last != size) {
                groups.push((size, at as u32));
            }
        }
        Sizes {
            indices: sorted.iter().map(|&(_, index)| index).collect(),
            groups: groups.into(),
        }
    }

    /// Strike indices, each with its size, in the order to try them for
    /// `ppem`: those at or above it, nearest first, then the rest, largest
    /// first, those of one size in table order. O(log z) to start, then
    /// O(1) a strike, for z distinct sizes.
    fn order(&self, ppem: f32) -> impl Iterator<Item = (u32, u16)> + '_ {
        let split = self
            .groups
            .partition_point(|&(size, _)| f32::from(size) < ppem);
        let groups = (split..self.groups.len()).chain((0..split).rev());
        groups.flat_map(move |group| {
            let (size, start) = self.groups[group];
            let end = self
                .groups
                .get(group + 1)
                .map_or(self.indices.len(), |&(_, next)| next as usize);
            self.indices[start as usize..end]
                .iter()
                .map(move |&index| (index, size))
        })
    }
}

/// An image decoded at its own size.
struct Decoded {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

/// Decodes `data` as PNG or JPEG into the texture form, `None` when it
/// fails, its size differs from `expected`, or reading and decoding it
/// would pass `work`, which it charges for both, also when it fails.
/// O(b + p + k) for b bytes, p pixels, a JPEG's padded to whole MCUs, and
/// the k blocks a JPEG's scans code.
fn decode(data: &[u8], jpeg: bool, expected: Option<(u8, u8)>, work: &mut Work) -> Option<Decoded> {
    work.charge(image::read_work(data.len(), jpeg)).ok()?;
    let size = if jpeg {
        jpeg::size(data)
    } else {
        png::size(data)
    }
    .ok()?;
    if size.width.max(size.height) > image::MAX_DIMENSION {
        return None;
    }
    if let Some((width, height)) = expected
        && (u32::from(width), u32::from(height)) != (size.width, size.height)
    {
        return None;
    }
    let part = Part::whole(size);
    let mut out = vec![0; size.bytes()];
    let decoded: std::result::Result<image::Size, image::Error> = if jpeg {
        jpeg::decode(data, &part, Form::Texture, work, &mut out)
    } else {
        png::decode(data, &part, Form::Texture, work, &mut out)
    };
    decoded.ok()?;
    Some(Decoded {
        width: size.width as usize,
        height: size.height as usize,
        pixels: out,
    })
}

/// `decoded` scaled by `scale` on each axis, its placement left to the
/// caller. `None` when the result would pass the 4.096 × 4.096 image limit,
/// which bounds scaling, so `work` only counts it. O(source pixels + target
/// pixels).
fn scaled(decoded: &Decoded, scale: [f32; 2], work: &mut Work) -> Option<(u32, u32, Vec<u8>)> {
    let target = |size: usize, scale: f32| ((size as f32 * scale).round() as usize).max(1);
    let (width, height) = (
        target(decoded.width, scale[0]),
        target(decoded.height, scale[1]),
    );
    let limit = image::MAX_DIMENSION as usize;
    if width > limit || height > limit {
        return None;
    }
    if (width, height) != (decoded.width, decoded.height) {
        work.count((decoded.width * decoded.height + 2 * width * height) as u64);
    }
    let pixels = scale::resize(
        &decoded.pixels,
        decoded.width,
        decoded.height,
        width,
        height,
    );
    Some((width as u32, height as u32, pixels))
}

/// `glyph` from `CBDT`. O(s × (log r + log n) + b + p) for s strikes, r index
/// records per strike, n glyphs of the largest index subtable searched,
/// and b bytes and p pixels decoded.
fn cbdt_glyph(face: &Face, glyph: u16, ppem: f32, work: &mut Work) -> Found {
    let font = face.font();
    let (Some(cblc), Some(cbdt)) = (font.table(tag::CBLC), font.table(tag::CBDT)) else {
        return Found::Absent;
    };
    let (Ok(cblc), Ok(cbdt)) = (Eblc::parse(cblc), Ebdt::parse(cbdt)) else {
        return Found::Absent;
    };
    let mut found = Found::Absent;
    for (index, _) in face.color_strikes().cbdt.order(ppem) {
        let strike = cblc.strike(index as usize).expect("ordered strikes parse");
        let location = match cblc.locate(&strike, glyph) {
            Ok(Some(location)) => location,
            Ok(None) => continue,
            Err(_) => {
                found = Found::Failed;
                continue;
            }
        };
        found = Found::Failed;
        if let Some(drawn) = cbdt_record(&cbdt, &strike, &location, ppem, work) {
            return Found::Drawn(drawn);
        }
    }
    found
}

/// The `CBDT` glyph at `location` of `strike` at `ppem`, `None` when it is
/// not PNG data, lacks horizontal metrics, or fails to decode. O(b + p)
/// for b bytes and p pixels.
fn cbdt_record(
    cbdt: &Ebdt,
    strike: &eblc::Strike,
    location: &Location,
    ppem: f32,
    work: &mut Work,
) -> Option<ColorGlyph> {
    if strike.ppem_x == 0 {
        return None;
    }
    let record = cbdt.glyph(strike, location).ok()?;
    let Image::Png(data) = record.image else {
        return None;
    };
    let bearing = record.metrics.horizontal?;
    let expected = (record.metrics.width, record.metrics.height);
    let decoded = decode(data, false, Some(expected), work)?;
    let scale = [
        ppem / f32::from(strike.ppem_x),
        ppem / f32::from(strike.ppem_y),
    ];
    let (width, height, pixels) = scaled(&decoded, scale, work)?;
    Some(ColorGlyph {
        width,
        height,
        pixels,
        left: f32::from(bearing.x) * scale[0],
        top: f32::from(bearing.y) * scale[1],
        advance: f32::from(bearing.advance) * scale[0],
        outline_over: false,
    })
}

/// `glyph` from `sbix`. O(s + b + p) for s strikes, and b bytes and p
/// pixels decoded.
fn sbix_glyph(face: &Face, glyph: u16, ppem: f32, work: &mut Work) -> Found {
    let font = face.font();
    let Some(Ok(table)) = font
        .table(tag::SBIX)
        .map(|data| Sbix::parse(data, face.glyph_count))
    else {
        return Found::Absent;
    };
    let mut found = Found::Absent;
    for (index, strike_ppem) in face.color_strikes().sbix.order(ppem) {
        let strike = table.strike(index as usize).expect("ordered strikes parse");
        let record = match strike.image(glyph) {
            Ok(Some(record)) => record,
            Ok(None) => continue,
            Err(_) => {
                found = Found::Failed;
                continue;
            }
        };
        found = Found::Failed;
        let jpeg = match record.kind {
            tag::PNG => false,
            tag::JPG => true,
            _ => continue,
        };
        let Some(decoded) = decode(record.data, jpeg, None, work) else {
            continue;
        };
        let scale = ppem / f32::from(strike_ppem);
        let Some((width, height, pixels)) = scaled(&decoded, [scale; 2], work) else {
            continue;
        };
        // The graphic's lower-left corner sits at its origin offsets, in
        // strike pixels, from the design-space origin, which is the lower
        // left of the glyph's `glyf` bounds when it has contours there and
        // the pen otherwise.
        let units = ppem / f32::from(face.head.units_per_em);
        let corner = glyf_header(&font, face, glyph)
            .filter(|header| header.contours != 0)
            .map_or([0, 0], |header| [header.bounds[0], header.bounds[1]]);
        let [x_min, y_min] = corner.map(|v| f32::from(v) * units);
        let bottom = y_min + f32::from(record.origin[1]) * scale;
        let advance = font
            .table(tag::HMTX)
            .and_then(|hmtx| Metrics::new(hmtx, face.hhea.metrics).ok())
            .map_or(0, |hmtx| hmtx.advance(glyph));
        return Found::Drawn(ColorGlyph {
            width,
            height,
            pixels,
            left: x_min + f32::from(record.origin[0]) * scale,
            top: bottom + height as f32,
            advance: f32::from(advance) * units,
            outline_over: table.draw_outlines(),
        });
    }
    found
}

/// Whether, by size in pixels per em, the face's `EBDT` strikes may replace
/// outlines ([`coverage_glyph`]): at the sizes of its square strikes; at
/// none without `EBLC` and `EBDT` that parse. O(s) for s strikes.
pub fn coverage_sizes(face: &Face) -> [bool; 256] {
    let mut sizes = [false; 256];
    let font = face.font();
    let (Some(eblc), Some(ebdt)) = (font.table(tag::EBLC), font.table(tag::EBDT)) else {
        return sizes;
    };
    let (Ok(eblc), Ok(_)) = (Eblc::parse(eblc), Ebdt::parse(ebdt)) else {
        return sizes;
    };
    for strike in (0..eblc.strike_count()).filter_map(|index| eblc.strike(index).ok()) {
        if strike.ppem_x == strike.ppem_y {
            sizes[usize::from(strike.ppem_x)] = true;
        }
    }
    sizes
}

/// `glyph` from the face's `EBDT` strike of exactly `ppem` pixels per em,
/// when `setting` is on; `None` otherwise, or when no such strike has a
/// record for it that decodes, the face then drawing its outline.
/// O((s + c) × (log r + log n) + p) for s strikes, r index records per
/// strike, n glyphs of the largest index subtable searched, and c bitmaps of
/// p pixels, the glyph's and its components', at most 2²⁰ pixels and 4.096
/// bitmaps.
pub fn coverage_glyph(
    face: &Face,
    glyph: u16,
    ppem: f32,
    setting: EmbeddedBitmap,
) -> Option<CoverageGlyph> {
    if !setting.0 {
        return None;
    }
    let font = face.font();
    let eblc = Eblc::parse(font.table(tag::EBLC)?).ok()?;
    let ebdt = Ebdt::parse(font.table(tag::EBDT)?).ok()?;
    let mut work = MAX_EBDT_WORK;
    for index in 0..eblc.strike_count() {
        let Ok(strike) = eblc.strike(index) else {
            continue;
        };
        if f32::from(strike.ppem_x) != ppem || f32::from(strike.ppem_y) != ppem {
            continue;
        }
        let Ok(Some((metrics, coverage))) = bitmap(&eblc, &ebdt, &strike, glyph, 0, &mut work)
        else {
            continue;
        };
        let bearing = metrics.horizontal.expect("checked before drawing");
        return Some(CoverageGlyph {
            width: u32::from(metrics.width),
            height: u32::from(metrics.height),
            coverage,
            left: i32::from(bearing.x),
            top: i32::from(bearing.y),
            advance: i32::from(bearing.advance),
        });
    }
    None
}

/// `glyph`'s metrics and coverage in `strike`, composites drawn from their
/// components with each component's top-left corner at its offset, `None`
/// when the strike has no record for it. The glyph at `depth` 0 must have
/// horizontal metrics, checked before it is drawn. A missing component,
/// nesting past [`MAX_COMPOSITE_DEPTH`], or more than the `work` left fails
/// the glyph. O(c × (log r + log n) + p) for c bitmaps of p pixels together,
/// which [`MAX_EBDT_WORK`] bounds, r index records, and n glyphs of the
/// largest index subtable searched.
fn bitmap(
    eblc: &Eblc,
    ebdt: &Ebdt,
    strike: &eblc::Strike,
    glyph: u16,
    depth: u32,
    work: &mut usize,
) -> Result<Option<(eblc::Metrics, Vec<u8>)>> {
    let Some(location) = eblc.locate(strike, glyph)? else {
        return Ok(None);
    };
    let record = ebdt.glyph(strike, &location)?;
    if depth == 0 && record.metrics.horizontal.is_none() {
        return Err(Error::Unsupported("EBDT glyph without horizontal metrics"));
    }
    let (width, height) = (
        usize::from(record.metrics.width),
        usize::from(record.metrics.height),
    );
    *work = work
        .checked_sub(width * height + EBDT_BITMAP_WORK)
        .ok_or(Error::Limit("EBDT work"))?;
    let mut out = vec![0; width * height];
    match record.image {
        Image::Bitmap { data, bit_aligned } => {
            ebdt::coverage(data, bit_aligned, width, height, strike.bit_depth, &mut out);
        }
        Image::Composite(list) => {
            if depth >= MAX_COMPOSITE_DEPTH {
                return Err(Error::Limit("EBDT composite depth"));
            }
            for component in list.iter() {
                let (metrics, coverage) =
                    bitmap(eblc, ebdt, strike, component.glyph, depth + 1, work)?
                        .ok_or(Error::Malformed("EBDT component without a bitmap"))?;
                let (part_width, part_height) =
                    (usize::from(metrics.width), usize::from(metrics.height));
                for y in 0..part_height {
                    let Ok(row) = usize::try_from(i32::from(component.y) + y as i32) else {
                        continue;
                    };
                    if row >= height {
                        continue;
                    }
                    for x in 0..part_width {
                        let Ok(column) = usize::try_from(i32::from(component.x) + x as i32) else {
                            continue;
                        };
                        if column < width {
                            let target = &mut out[row * width + column];
                            *target = (*target).max(coverage[y * part_width + x]);
                        }
                    }
                }
            }
        }
        Image::Png(_) => return Err(Error::Unsupported("PNG data in EBDT")),
    }
    Ok(Some((record.metrics, out)))
}
