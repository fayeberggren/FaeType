//! SVG-in-OpenType glyphs (OpenType 1.9, SVG; `docs/design.md`, Colour
//! glyphs): a glyph's element `glyph<N>` of the document its record
//! names, drawn by the [SVG renderer](crate::svg).
//!
//! Each document of a face is decoded once, on the first glyph that needs
//! it, and kept with the face: gunzipped when it starts with gzip's magic
//! bytes, within the SVG input limit, and parsed as an SVG-in-OpenType
//! document, which reads `var(--colorN)` as CPAL entry N and ignores
//! `switch` and `a`. A document that fails to decode or parse, or would
//! take the face's documents past [`MAX_READ`] bytes read or [`MAX_KEPT`]
//! bytes once parsed, is ignored, and its glyphs fall to the next format.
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
use crate::face::{FaceInstance, MAX_DECODED, Meter};
use crate::image::DEFLATE_BLOCK_WORK;
use crate::paint::Color;
use crate::svg::{Limits, Spent, SvgDocument};
use crate::tables::Tag;
use crate::tables::cpal::Cpal;
use crate::tables::svg::{Document, Svg};

const SVG: Tag = Tag::new(b"SVG ");
const CPAL: Tag = Tag::new(b"CPAL");

/// The bytes one face reads of its documents, each as it is stored and as
/// it gunzips, whether it then parses or not: 128 MiB, a template choice.
/// Records may name the same bytes many times over. Each deflate block of
/// Huffman codes counts [`DEFLATE_BLOCK_WORK`] more, since one that holds
/// nothing takes up to 45.000 instructions.
pub const MAX_READ: u64 = 128 << 20;

/// The bytes one face keeps of its parsed documents: 128 MiB, a template
/// choice; a document past it is dropped, and its glyphs fall to the next
/// format.
pub const MAX_KEPT: u64 = 128 << 20;

/// A face's SVG documents, each parsed on first use.
#[derive(Debug, Default)]
pub struct Documents {
    /// Each distinct document's offset in the document list, sorted, and
    /// its parse.
    slots: Vec<(u32, OnceLock<Option<Arc<SvgDocument>>>)>,
    /// The bytes read so far.
    read: AtomicU64,
    /// The bytes of the documents kept so far.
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
            ..Documents::default()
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
            .get_or_init(|| self.parse(document.data).map(Arc::new))
            .clone()
    }

    /// Counts `bytes` more read, `None` past [`MAX_READ`]. O(1).
    fn read(&self, bytes: u64) -> Option<()> {
        let before = self.read.fetch_add(bytes, Ordering::Relaxed);
        (before + bytes <= MAX_READ).then_some(())
    }

    /// The document `data` holds, gunzipped when gzip-compressed, then
    /// parsed; `None` when either fails or passes a limit, [`MAX_READ`] and
    /// [`MAX_KEPT`] among them. O(n) for n decoded bytes, plus the parse.
    fn parse(&self, data: &[u8]) -> Option<SvgDocument> {
        let limits = Limits {
            input: Inflation::SVG.output as usize,
            ..Limits::DEFAULT
        };
        self.read(data.len() as u64)?;
        let decoded;
        let bytes = if data.starts_with(&[0x1f, 0x8b, 0x08]) {
            decoded = self.gunzip(data, limits.input)?;
            decoded.as_slice()
        } else {
            data
        };
        let document = SvgDocument::parse_as(bytes, &limits, true).ok()?;
        let size = document.bytes() as u64;
        let before = self.kept.fetch_add(size, Ordering::Relaxed);
        if before + size > MAX_KEPT {
            self.kept.fetch_sub(size, Ordering::Relaxed);
            return None;
        }
        Some(document)
    }

    /// One gzip member, at most `limit` bytes of output, each counted as
    /// read, and its Huffman-coded blocks as [`MAX_READ`] says, also when it
    /// fails. O(n + m) for n bytes of input and m of output.
    fn gunzip(&self, data: &[u8], limit: usize) -> Option<Vec<u8>> {
        let left = MAX_READ.saturating_sub(self.read.load(Ordering::Relaxed));
        let mut inflate = Inflate::gzip(Inflation {
            output: limit as u64,
            blocks: left / DEFLATE_BLOCK_WORK,
            ..Inflation::SVG
        });
        let mut out = Vec::new();
        let mut buffer = vec![0; 64 << 10];
        let mut at = 0;
        loop {
            let blocks = inflate.blocks();
            let progress = inflate.decompress(&data[at..], &mut buffer);
            self.read(DEFLATE_BLOCK_WORK * (inflate.blocks() - blocks))?;
            let progress = progress.ok()?;
            self.read(progress.produced as u64)?;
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
}

/// Draws the SVG presentation of `glyph` of `instance` in `style`:
/// [`Rendered::Absent`] when the face has no `SVG ` table, no record holds
/// the glyph, its document does not parse, or it has no element
/// `glyph<N>`. The work it took, also when refused, and its images'
/// decoding strain the face ([`crate::face::Face::strain`]). O(r + as for
/// [`SvgDocument::render`]) for the table's r records, which it checks
/// again, after the document's first parse.
pub fn render(instance: &FaceInstance, glyph: u16, style: &Style) -> Result<Rendered, Error> {
    let Some(element) = element(instance, glyph, style) else {
        return Ok(Rendered::Absent);
    };
    let mut spent = Spent::default();
    let drawn = element
        .document
        .render_element(
            glyph,
            element.em,
            element.palette,
            style.foreground,
            &element.transform,
            &mut spent,
        )
        .map_err(error);
    let (face, pictured) = (instance.face(), matches!(drawn, Ok(Some(_))));
    super::strain(face, style.size, spent.work, pictured);
    face.strain_by(Meter::Decode, spent.decoding, MAX_DECODED, pictured);
    Ok(match drawn? {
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
/// `style` takes, as [`render`] draws it, counted as the paint pipeline
/// counts them without drawing ([`crate::paint::work`]): 0 when it draws
/// nothing, `None` when the face has none, and the limit's [`Error`] when
/// the compilation or the picture passes one. O(as for [`render`]'s
/// compilation and for [`crate::paint::work`]).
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
