//! Glyphs drawn through the atlas (`docs/design.md`, Atlas and Colour
//! glyphs): the form a glyph takes, its key, and its entry.
//!
//! [`GlyphCache::glyph`] takes a face's forms in its order of preference:
//! the colour presentation ([`crate::color::render`]), its picture or
//! colour bitmap in a colour page; else coverage in a coverage page, from
//! the face's `EBDT` strike of exactly the size where embedded bitmaps
//! replace outlines and the strike holds the glyph, else from the outline,
//! which it reports for the caller to find in the shared cache or have
//! [`GlyphCache::outline`] draw. A colour glyph's key holds the text
//! colour only when its picture reads it, so a frame looks for the glyph
//! under the key without it first, then with it, then under its coverage
//! key. What fits no entry, or no page this frame, is drawn this frame
//! alone: coverage as sparse strips, pixels as an image of their own.

use std::ops::Range;

use super::{GlyphCache, Key, Kind, MAX_ENTRY, Slot};
use crate::bitmap::{self, EmbeddedBitmap};
use crate::color::{self, Rendered};
use crate::face::{Face, FaceInstance, Scratch};
use crate::fit::Mode;
use crate::paint::Color;
use crate::raster::{FillRule, Line, Raster};

#[cfg(test)]
mod tests;

/// How a glyph is drawn through the atlas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphStyle {
    /// Device pixels per em, in quarter pixels.
    pub size: u32,
    /// The pen's offset from a whole device pixel, in quarter pixels
    /// right (bits 0 and 1) and down (bits 2 and 3); the higher bits are
    /// ignored.
    pub phase: u8,
    /// How outlines are grid-fitted.
    pub fit: Mode,
    /// The CPAL palette of colour glyphs, palette 0 for one past the
    /// face's palettes.
    pub palette: u16,
    /// The text's colour, which the foreground paints of colour glyphs
    /// take.
    pub foreground: Color,
    /// Whether `EBDT` strikes replace outlines at their sizes.
    pub embedded_bitmap: EmbeddedBitmap,
}

/// What a glyph drawn through the atlas gives the caller this frame.
#[derive(Debug)]
pub enum Drawn {
    /// It covers no pixel.
    Nothing,
    /// Its entry, filled when it was inserted.
    Entry(Slot),
    /// Its outline's coverage, which the atlas lacks: the caller finds it
    /// in the shared cache by its key and inserts the hit, or has
    /// [`GlyphCache::outline`] draw it.
    Outline(Outline),
    /// A new coverage entry, which the caller fills from `lines` of its
    /// line buffer, relative to the slot's top-left pixel, as one job of
    /// the slot's size under nonzero winding, supersampled when
    /// `supersample` ([`crate::raster::RasterBatch::push`],
    /// [`crate::raster::CpuRasterizer::fill`]).
    Rasterise {
        slot: Slot,
        lines: Range<usize>,
        supersample: bool,
    },
    /// A new entry, which the caller fills with `pixels`: the slot's width
    /// × height texels of its page's kind, rows from the top, R8 coverage
    /// of an `EBDT` bitmap or an RGBA8 picture in the atlas encoding.
    Upload { slot: Slot, pixels: Vec<u8> },
    /// Coverage drawn this frame alone, larger than an entry or with no
    /// room in the atlas: the strips and spans of `raster`, whose top-left
    /// pixel lies at its x and y from the pen's whole pixel, which the
    /// scratch holds ([`Scratch::strips`]) until its next glyph.
    Strips(Raster),
    /// Pixels drawn this frame alone, larger than an entry or with no
    /// room in the atlas. Each call draws them anew; a caller that draws
    /// the glyph again keeps them by the glyph and style it asked for.
    Image(Image),
}

/// Pixels drawn as an image of their own: `width` × `height` texels of
/// `kind`, rows from the top, R8 coverage or RGBA8 colour in the atlas
/// encoding, from `origin` pixels right of and below the pen's whole
/// pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub kind: Kind,
    pub width: u32,
    pub height: u32,
    pub origin: [i32; 2],
    pub pixels: Vec<u8>,
}

/// A glyph's outline coverage the atlas lacks, as [`GlyphCache::glyph`]
/// reports it: its key, and the glyph whose outline it draws, its own or,
/// for a colour glyph whose bitmaps fail without an outline, `.notdef`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outline {
    key: Key,
    glyph: u16,
}

impl Outline {
    /// Its [`Key::Glyph`], by which the atlas holds it and the shared cache
    /// finds it.
    pub fn key(&self) -> &Key {
        &self.key
    }
}

/// The forms a face's glyphs take besides their outlines: whether it has
/// a colour presentation in any format, and the sizes, in pixels per em,
/// of its square `EBDT` strikes, which replace outlines at exactly those
/// sizes.
#[derive(Debug)]
pub(crate) struct Formats {
    color: bool,
    ebdt: Vec<u8>,
}

impl Formats {
    /// `face`'s forms. O(as for [`color::has_color`] and
    /// [`bitmap::coverage_sizes`]).
    pub(crate) fn of(face: &Face) -> Formats {
        Formats {
            color: color::has_color(face),
            ebdt: bitmap::coverage_sizes(face),
        }
    }
}

/// The pen's offset from its whole pixel that `phase` (bits 0 to 3 of a
/// key's) stands for, in pixels. O(1).
fn offset(phase: u8) -> [f32; 2] {
    [f32::from(phase & 3) / 4.0, f32::from(phase >> 2 & 3) / 4.0]
}

impl GlyphCache {
    /// Draws `glyph` of `instance` in `style` through the atlas, in the
    /// face's order of preference (`docs/design.md`, Colour glyphs): its
    /// colour presentation, `COLR` version 1, version 0, `SVG `, then the
    /// colour bitmap strikes, keyed by the text colour only when its
    /// picture reads it; else its coverage, from the face's `EBDT` strike
    /// of exactly the size where `style` lets embedded bitmaps replace
    /// outlines and the strike holds the glyph, else from its outline. A
    /// colour glyph past a limit draws its outline, logging one line, and
    /// one whose bitmap records all fail without an outline draws
    /// `.notdef`'s, each under the glyph's own key; one that paints nothing
    /// draws nothing. A bitmap is placed at the whole pixel nearest its
    /// position. The entry the atlas holds is drawn ([`Drawn::Entry`]); a
    /// picture or bitmap drawn is inserted for the caller to upload
    /// ([`Drawn::Upload`]), or, past [`MAX_ENTRY`] a side or with every
    /// page of its kind full and used this frame, given as an image
    /// ([`Drawn::Image`]); an outline the atlas lacks is reported
    /// ([`Drawn::Outline`]). `create` adds pages, as for
    /// [`GlyphCache::insert`]. O(k) for comparing the keys of up to three
    /// lookups, else as for [`color::render`] and
    /// [`bitmap::coverage_glyph`] and an insertion.
    pub fn glyph(
        &mut self,
        instance: &FaceInstance,
        glyph: u16,
        style: &GlyphStyle,
        scratch: &mut Scratch,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Drawn {
        let face = instance.face();
        let formats = face.formats();
        let phase = style.phase & 15;
        let ppem = style.size / 4;
        let embedded = style.embedded_bitmap.0
            && style.size.is_multiple_of(4)
            && u8::try_from(ppem).is_ok_and(|ppem| formats.ebdt.contains(&ppem));
        let color = |foreground: Option<Color>| Key::Color {
            instance: instance.clone(),
            glyph,
            size: style.size,
            phase,
            palette: style.palette,
            foreground: foreground.map(|c| c.map(f32::to_bits)),
        };
        if formats.color {
            for key in [color(None), color(Some(style.foreground))] {
                if let Some(slot) = self.find(&key) {
                    return Drawn::Entry(slot);
                }
            }
        }
        let coverage = Key::Glyph {
            instance: instance.clone(),
            glyph,
            size: style.size,
            phase,
            fit: style.fit,
            embedded,
        };
        if let Some(slot) = self.find(&coverage) {
            return Drawn::Entry(slot);
        }
        let offset = offset(phase);
        let mut drawn = glyph;
        if formats.color {
            let color_style = color::Style {
                size: style.size as f32 / 4.0,
                phase: offset,
                palette: style.palette,
                foreground: style.foreground,
            };
            match color::render(instance, glyph, &color_style, scratch) {
                Ok(Rendered::Absent) => {}
                Ok(Rendered::Nothing) => return Drawn::Nothing,
                Ok(Rendered::Picture(p)) => {
                    let key = color(p.reads_foreground.then_some(style.foreground));
                    let (width, height) = (p.picture.width, p.picture.height);
                    let origin = [p.x, p.y];
                    return self.place(
                        key,
                        Kind::Color,
                        [width, height],
                        origin,
                        p.picture.pixels,
                        create,
                    );
                }
                Ok(Rendered::Bitmap(b)) => {
                    let origin = [
                        (offset[0] + b.left).round() as i32,
                        (offset[1] - b.top).round() as i32,
                    ];
                    return self.place(
                        color(None),
                        Kind::Color,
                        [b.width, b.height],
                        origin,
                        b.pixels,
                        create,
                    );
                }
                Ok(Rendered::Notdef) => drawn = 0,
                Err(error) => eprintln!(
                    "{}: colour glyph {glyph} of face {} draws its outline: {error}",
                    env!("CARGO_PKG_NAME"),
                    face.id(),
                ),
            }
        }
        if embedded {
            let setting = style.embedded_bitmap;
            if let Some(b) = bitmap::coverage_glyph(face, drawn, ppem as f32, setting) {
                let origin = [
                    (offset[0] + b.left as f32).round() as i32,
                    (offset[1] - b.top as f32).round() as i32,
                ];
                return self.place(
                    coverage,
                    Kind::Coverage,
                    [b.width, b.height],
                    origin,
                    b.coverage,
                    create,
                );
            }
        }
        Drawn::Outline(Outline {
            key: coverage,
            glyph: drawn,
        })
    }

    /// Draws `outline`'s coverage, which [`GlyphCache::glyph`] reported
    /// missing: its lines appended to `lines`, relative to its raster's
    /// top-left pixel ([`FaceInstance::raster`]), with its entry inserted
    /// for the caller to fill from them ([`Drawn::Rasterise`]); or, past
    /// [`MAX_ENTRY`] a side or with every coverage page full and used this
    /// frame, its strips and spans in `scratch` ([`Drawn::Strips`]),
    /// `lines` left as it was. `create` adds pages, as for
    /// [`GlyphCache::insert`]. O(as for [`FaceInstance::raster`] and an
    /// insertion, and for building strips when no page has room).
    pub fn outline(
        &mut self,
        outline: &Outline,
        scratch: &mut Scratch,
        lines: &mut Vec<Line>,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Drawn {
        let Key::Glyph {
            instance,
            size,
            phase,
            fit,
            ..
        } = &outline.key
        else {
            unreachable!("an outline holds a glyph key");
        };
        let start = lines.len();
        let size = *size as f32 / 4.0;
        let Some(drawn) =
            instance.raster(outline.glyph, size, offset(*phase), *fit, scratch, lines)
        else {
            return Drawn::Nothing;
        };
        let raster = drawn.raster;
        if raster.width <= MAX_ENTRY && raster.height <= MAX_ENTRY {
            let origin = [raster.x, raster.y];
            let key = outline.key.clone();
            let (width, height) = (raster.width, raster.height);
            if let Some(slot) = self.insert(key, Kind::Coverage, width, height, origin, create) {
                return Drawn::Rasterise {
                    slot,
                    lines: start..lines.len(),
                    supersample: drawn.overlap,
                };
            }
            let strips = scratch.strips_mut();
            strips.build(
                &lines[start..],
                width,
                height,
                drawn.overlap,
                FillRule::NonZero,
            );
        }
        lines.truncate(start);
        Drawn::Strips(raster)
    }

    /// `pixels` of `size` texels of `kind`, starting `origin` pixels from
    /// the pen's whole pixel, inserted as `key`'s entry for the caller to
    /// upload, or past [`MAX_ENTRY`] a side or with no page of room an
    /// image; nothing for no pixels. O(as for an insertion).
    fn place(
        &mut self,
        key: Key,
        kind: Kind,
        [width, height]: [u32; 2],
        origin: [i32; 2],
        pixels: Vec<u8>,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Drawn {
        if width == 0 || height == 0 {
            return Drawn::Nothing;
        }
        if width <= MAX_ENTRY && height <= MAX_ENTRY {
            if let Some(slot) = self.insert(key, kind, width, height, origin, create) {
                return Drawn::Upload { slot, pixels };
            }
        }
        Drawn::Image(Image {
            kind,
            width,
            height,
            origin,
            pixels,
        })
    }
}
