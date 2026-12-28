//! SVG-in-OpenType glyphs (OpenType 1.9, SVG; `docs/design.md`, Colour
//! glyphs): a glyph's element `glyph<N>` of the document its record
//! names, drawn by the [SVG renderer](crate::svg).
//!
//! Each document of a face is decoded on the first glyph that needs it, and
//! kept with the face: gunzipped when it starts with gzip's magic bytes,
//! within [`Inflation::SVG`], and parsed as an SVG-in-OpenType document,
//! which reads `var(--colorN)` as CPAL entry N and ignores `switch` and `a`.
//! A document that fails to decode or parse, or takes more than [`MAX_KEPT`]
//! bytes once parsed, is ignored, and its glyphs fall to the next format.
//!
//! The glyph draws as a `use` of its element in the root's coordinate
//! system, whose units are font units with y downward and whose initial
//! viewport is the em square, unclipped, as the chapter's "Glyph
//! Identifiers" and "Coordinate systems and glyph metrics" define: at
//! `size / unitsPerEm` device pixels per unit from the pen. `currentColor`
//! starts as the text's colour, and the palette is the style's CPAL
//! palette, palette 0 for one past the face's palettes.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use super::{ColorPicture, Error, Rendered, Style};
use crate::compress::{Inflate, Limits as Inflation};
use crate::face::FaceInstance;
use crate::paint::Color;
use crate::svg::{Limits, SvgDocument};
use crate::tables::Tag;
use crate::tables::cpal::Cpal;
use crate::tables::svg::{Document, Svg};

const SVG: Tag = Tag::new(b"SVG ");
const CPAL: Tag = Tag::new(b"CPAL");

/// The bytes one parsed document may take, and those one face keeps of them:
/// 128 MiB, a template choice.
pub const MAX_KEPT: usize = 128 << 20;

/// A face's parsed SVG documents. It forgets them all when the next would
/// take them past [`MAX_KEPT`], so which glyphs draw does not depend on what
/// drew before.
#[derive(Debug, Default)]
pub struct Documents(Mutex<Kept>);

#[derive(Debug, Default)]
struct Kept {
    /// Each document by its offset in the document list, `None` for one that
    /// is ignored.
    parsed: BTreeMap<u32, Option<Arc<SvgDocument>>>,
    /// The bytes they take.
    bytes: usize,
}

impl Documents {
    /// The parse of `document`, `None` when it is ignored. O(log d) for d
    /// documents kept, plus [`parse`] when it is not among them.
    pub(crate) fn get(&self, document: Document) -> Option<Arc<SvgDocument>> {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(parsed) = kept.parsed.get(&document.offset) {
            return parsed.clone();
        }
        let parsed = parse(document.data).map(Arc::new);
        let bytes = parsed.as_ref().map_or(0, |document| document.bytes());
        if kept.bytes + bytes > MAX_KEPT {
            *kept = Kept::default();
        }
        kept.bytes += bytes;
        kept.parsed.insert(document.offset, parsed.clone());
        parsed
    }
}

/// The document `data` holds, gunzipped when gzip-compressed, then parsed;
/// `None` when either fails or passes a limit. O(n) for n decoded bytes, plus
/// the parse.
fn parse(data: &[u8]) -> Option<SvgDocument> {
    let decoded;
    let bytes = if data.starts_with(&[0x1f, 0x8b, 0x08]) {
        decoded = gunzip(data)?;
        decoded.as_slice()
    } else {
        data
    };
    let limits = Limits {
        input: Inflation::SVG.output as usize,
        ..Limits::DEFAULT
    };
    let document = SvgDocument::parse_as(bytes, &limits, true).ok()?;
    (document.bytes() <= MAX_KEPT).then_some(document)
}

/// One gzip member within [`Inflation::SVG`]. O(n + m) for n bytes of input
/// and m of output.
fn gunzip(data: &[u8]) -> Option<Vec<u8>> {
    // Minimum valid gzip member: 10-byte header, 2-byte empty block, 8-byte trailer.
    if data.len() < 20 {
        return None;
    }
    let mut inflate = Inflate::gzip(data, Inflation::SVG.work);
    let most = Inflation::SVG.output as usize;
    // The member ends with its content's length; bound the first allocation by
    // DEFLATE's maximum expansion (1.032:1) so a tiny corrupt member cannot
    // ask for the full 32 MiB before failing.
    let bound = (data.len() - 18).saturating_mul(1032).min(most);
    let length = u32::from_le_bytes(*data.last_chunk()?) as usize;
    let mut out = vec![0; length.clamp(1, bound)];
    let mut end = inflate.decompress(&mut out, 0).ok()?;
    while !inflate.done() {
        if out.len() == most {
            return None;
        }
        out.resize((2 * out.len()).min(most), 0);
        end = inflate.decompress(&mut out, end).ok()?;
    }
    out.truncate(end);
    Some(out)
}

/// Draws the SVG presentation of `glyph` of `instance` in `style`:
/// [`Rendered::Absent`] when the face has no `SVG ` table, no record holds
/// the glyph, its document does not parse, or it has no element
/// `glyph<N>`. O(r + as for [`SvgDocument::render`]) for the table's r
/// records, which it checks again, after the document's first parse.
pub fn render(instance: &FaceInstance, glyph: u16, style: &Style) -> Result<Rendered, Error> {
    let Some(element) = element(instance, glyph, style) else {
        return Ok(Rendered::Absent);
    };
    let drawn = element.document.render_element(
        glyph,
        element.em,
        element.palette,
        style.foreground,
        &element.transform,
    );
    Ok(match drawn.map_err(error)? {
        Some((picture, x, y, reads_foreground)) => Rendered::Picture(ColorPicture {
            picture,
            x,
            y,
            reads_foreground,
        }),
        None => Rendered::Nothing,
    })
}

/// The pixel operations drawing the SVG presentation of `glyph` in
/// `style` takes, as [`render`] draws it, counted before it draws
/// ([`crate::paint::prepare`]): 0 when it draws nothing, `None` when the face
/// has none, and the limit's [`Error`] when the compilation or the picture
/// passes one. O(as for [`render`]'s compilation and for
/// [`crate::paint::prepare`]).
pub fn picture_work(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
) -> Result<Option<u64>, Error> {
    let Some(element) = element(instance, glyph, style) else {
        return Ok(None);
    };
    let work = element
        .document
        .element_work(
            glyph,
            element.em,
            element.palette,
            style.foreground,
            &element.transform,
        )
        .map_err(error)?;
    Ok(Some(work.unwrap_or(0)))
}

/// A glyph's element in its parsed document, as [`render`] draws it.
struct Element {
    document: Arc<SvgDocument>,
    /// The face's units per em.
    em: f64,
    palette: Vec<Option<Color>>,
    /// From font units to device pixels at the style's size and phase.
    transform: [f64; 6],
}

/// The element `glyph<N>` of the document the face's `SVG ` table holds
/// `glyph` in, in `style`, `None` when there is none or its document does
/// not parse. O(r + as for the document's first parse) for the table's r
/// records.
fn element(instance: &FaceInstance, glyph: u16, style: &Style) -> Option<Element> {
    let face = instance.face();
    let font = face.font();
    let document = Svg::new(font.table(SVG)?).ok()?.document(glyph)?;
    let document = face.svg_documents().get(document)?;
    if !document.has_element(glyph) {
        return None;
    }
    let em = f64::from(face.units_per_em());
    let scale = f64::from(style.size) / em;
    Some(Element {
        document,
        em,
        palette: palette(font.table(CPAL), style.palette),
        transform: [
            scale,
            0.0,
            0.0,
            scale,
            f64::from(style.phase[0]),
            f64::from(style.phase[1]),
        ],
    })
}

/// An SVG renderer's error as a colour glyph's: a paint limit's as is, a
/// compilation limit's by name. O(1).
fn error(error: crate::svg::Error) -> Error {
    match error {
        crate::svg::Error::Paint(error) => Error::Paint(error),
        crate::svg::Error::Limit(limit) => Error::Svg(limit),
        _ => Error::Svg("SVG document"),
    }
}

/// Every entry of CPAL palette `palette`, palette 0 for one past the
/// table's palettes, as straight sRGB-encoded colours, `None` for one
/// whose record does not read; empty without a valid table. O(e) for e
/// entries.
fn palette(table: Option<&[u8]>, palette: u16) -> Vec<Option<Color>> {
    let Some(cpal) = table.and_then(|data| Cpal::new(data).ok()) else {
        return Vec::new();
    };
    let palette = if palette < cpal.palettes() {
        palette
    } else {
        0
    };
    (0..cpal.entries())
        .map(|entry| {
            cpal.color(palette, entry)
                .map(|bytes| bytes.map(|v| f32::from(v) / 255.0))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::gunzip;

    #[test]
    fn gunzip_bounds_initial_allocation_of_corrupt_member() {
        let mut corrupt = [0u8; 20];
        corrupt[..3].copy_from_slice(&[0x1f, 0x8b, 0x08]);
        corrupt[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        let (result, peak) = crate::test_memory::peak_while(|| gunzip(&corrupt));
        assert!(result.is_none());
        assert!(peak < 64 << 10, "allocated {peak} bytes for 20-byte input");
    }
}
