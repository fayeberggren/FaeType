//! SVG-in-OpenType glyphs (OpenType 1.9, SVG; `docs/design.md`, Colour
//! glyphs): a glyph's element `glyph<N>` of the document its record
//! names, drawn by the [SVG renderer](crate::svg).
//!
//! Each document of a face is decoded once, on the first glyph that needs
//! it, and kept with the face: gunzipped when it starts with gzip's magic
//! bytes, within the SVG input limit, and parsed as an SVG-in-OpenType
//! document, which reads `var(--colorN)` as CPAL entry N and ignores
//! `switch` and `a`. A document that fails to decode or parse, or would
//! take the face's documents past [`MAX_KEPT`] decoded bytes, is ignored,
//! and its glyphs fall to the next format.
//!
//! The glyph draws as a `use` of its element in the root's coordinate
//! system, whose units are font units with y downward and whose initial
//! viewport is the em square, unclipped, as the chapter's "Glyph
//! Identifiers" and "Coordinate systems and glyph metrics" define: at
//! `size / unitsPerEm` device pixels per unit from the pen. `currentColor`
//! starts as the text's colour, and the palette is the style's CPAL
//! palette, palette 0 for one past the face's palettes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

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

/// The decoded document bytes one face keeps parsed: 128 MiB, a template
/// choice, eight times the largest document; a document past it is not
/// parsed, and its glyphs fall to the next format.
pub const MAX_KEPT: u64 = 128 << 20;

/// A face's SVG documents, each parsed on first use.
#[derive(Debug, Default)]
pub struct Documents {
    /// Each distinct document's offset in the document list, sorted, and
    /// its parse.
    slots: Vec<(u32, OnceLock<Option<Arc<SvgDocument>>>)>,
    /// The decoded bytes of the documents parsed so far.
    kept: AtomicU64,
}

impl Documents {
    /// The slots of the face's `SVG ` table, none without a valid one.
    /// O(r log r) for r records.
    pub fn new(table: Option<&[u8]>) -> Documents {
        let slots = table
            .and_then(|data| Svg::new(data).ok())
            .map(|svg| {
                svg.documents()
                    .into_iter()
                    .map(|offset| (offset, OnceLock::new()))
                    .collect()
            })
            .unwrap_or_default();
        Documents {
            slots,
            kept: AtomicU64::new(0),
        }
    }

    /// The parse of `document`, made on the first call. O(log d) after
    /// the first, which costs the document's decoding and parse.
    pub(crate) fn get(&self, document: Document) -> Option<Arc<SvgDocument>> {
        let index = self
            .slots
            .binary_search_by_key(&document.offset, |(offset, _)| *offset)
            .ok()?;
        self.slots[index]
            .1
            .get_or_init(|| parse(document.data, &self.kept).map(Arc::new))
            .clone()
    }
}

/// A document's bytes gunzipped when gzip-compressed, then parsed, its
/// decoded bytes added to `kept`; `None` when either fails or passes a
/// limit, [`MAX_KEPT`] among them. O(n) for n decoded bytes, plus the
/// parse.
fn parse(data: &[u8], kept: &AtomicU64) -> Option<SvgDocument> {
    let limits = Limits::DEFAULT;
    let decoded;
    let bytes = if data.starts_with(&[0x1f, 0x8b, 0x08]) {
        decoded = gunzip(data, limits.input)?;
        decoded.as_slice()
    } else {
        data
    };
    let size = bytes.len() as u64;
    let before = kept.fetch_add(size, Ordering::Relaxed);
    if before + size > MAX_KEPT {
        kept.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let parsed = SvgDocument::parse_as(bytes, &limits, true).ok();
    if parsed.is_none() {
        kept.fetch_sub(size, Ordering::Relaxed);
    }
    parsed
}

/// One gzip member, at most `limit` bytes of output. O(n).
fn gunzip(data: &[u8], limit: usize) -> Option<Vec<u8>> {
    let mut inflate = Inflate::gzip(Inflation {
        output: limit as u64,
        window: Inflation::SVG.window,
    });
    let mut out = Vec::new();
    let mut buffer = vec![0; 64 << 10];
    let mut at = 0;
    loop {
        let progress = inflate.decompress(&data[at..], &mut buffer).ok()?;
        out.extend_from_slice(&buffer[..progress.produced]);
        at += progress.consumed;
        if progress.done {
            return Some(out);
        }
        if progress.consumed == 0 && progress.produced == 0 {
            return None;
        }
    }
}

/// Draws the SVG presentation of `glyph` of `instance` in `style`:
/// [`Rendered::Absent`] when the face has no `SVG ` table, no record holds
/// the glyph, its document does not parse, or it has no element
/// `glyph<N>`. O(r + as for [`SvgDocument::render`]) for the table's r
/// records, which it checks again, after the document's first parse.
pub fn render(instance: &FaceInstance, glyph: u16, style: &Style) -> Result<Rendered, Error> {
    let face = instance.face();
    let font = face.font();
    let Some(table) = font.table(SVG) else {
        return Ok(Rendered::Absent);
    };
    let Some(document) = Svg::new(table).ok().and_then(|svg| svg.document(glyph)) else {
        return Ok(Rendered::Absent);
    };
    let Some(parsed) = face.svg_documents().get(document) else {
        return Ok(Rendered::Absent);
    };
    let id = format!("glyph{glyph}");
    if !parsed.has_element(&id) {
        return Ok(Rendered::Absent);
    }
    let palette = palette(font.table(CPAL), style.palette);
    let em = f64::from(face.units_per_em());
    let scale = f64::from(style.size) / em;
    let transform = [
        scale,
        0.0,
        0.0,
        scale,
        f64::from(style.phase[0]),
        f64::from(style.phase[1]),
    ];
    let drawn = parsed
        .render_element(&id, em, palette, style.foreground, &transform)
        .map_err(|error| match error {
            crate::svg::Error::Paint(error) => Error::Paint(error),
            crate::svg::Error::Limit(limit) => Error::Svg(limit),
            _ => Error::Svg("SVG document"),
        })?;
    Ok(match drawn {
        Some((picture, x, y, reads_foreground)) => Rendered::Picture(ColorPicture {
            picture,
            x,
            y,
            reads_foreground,
        }),
        None => Rendered::Nothing,
    })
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
