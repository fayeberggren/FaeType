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
//! key. A colour glyph that falls back, to its coverage, `.notdef`, or
//! nothing, and an outline that is refused or covers nothing are
//! remembered by their coverage key, so neither is attempted again while
//! the cache remembers it. An outline that only the CPU draws
//! ([`crate::raster::Shape::is_large`]) gives pixels, as a strike does.
//! What fits no entry, or no page this frame, is drawn without one:
//! coverage as sparse strips each frame, pixels as an image of their own,
//! kept beside the pages within their budget ([`super::images`]) and found
//! there, before any rendering, by the same keys; a kept image found that
//! fits an entry moves into one when an insertion gives it a slot.

use std::sync::Arc;

use super::{GlyphCache, Image, Key, Kind, MAX_ENTRY, Slot};
use crate::bitmap::{self, EmbeddedBitmap};
use crate::color::{self, Rendered};
use crate::face::{Face, FaceInstance, Scratch};
use crate::fit::Mode;
use crate::lookup::Table;
use crate::paint::Color;
use crate::raster::Raster;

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
    /// Whether the glyph is turned a quarter clockwise about its pen, as
    /// a Latin word in a vertical line is.
    pub turned: bool,
    /// How outlines are grid-fitted. Light fitting goes by the reference of
    /// the glyph's own character ([`Reference::of`](crate::fit::Reference::of)),
    /// so it may change from glyph to glyph in a run.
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

impl GlyphStyle {
    /// Its [`phase`](GlyphStyle::phase) as its keys have it, with bit 4 for
    /// a turned glyph. O(1).
    fn key_phase(&self) -> u8 {
        self.phase & 15 | u8::from(self.turned) << 4
    }

    /// The key of `glyph`'s colour picture in this style, with the text's
    /// colour when the picture reads it. O(1).
    fn color_key(&self, instance: &FaceInstance, glyph: u16, reads_foreground: bool) -> Key {
        let foreground = reads_foreground.then_some(self.foreground);
        Key::Color {
            instance: instance.clone(),
            glyph,
            size: self.size,
            phase: self.key_phase(),
            palette: self.palette,
            foreground: foreground.map(|color| color.map(f32::to_bits)),
        }
    }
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
    /// A new coverage entry, which the caller fills with the scratch's
    /// figure ([`Scratch::figure`]) before the scratch's next glyph: on the
    /// CPU ([`Scratch::fill`]), or on the GPU as one job of the slot's size
    /// ([`crate::raster::RasterBatch::push`]).
    Rasterise(Slot),
    /// A new entry, which the caller fills with `pixels`: the slot's width
    /// × height texels of its page's kind, rows from the top, R8 coverage
    /// of an `EBDT` bitmap or of an outline that only the CPU draws, or an
    /// RGBA8 picture in the atlas encoding.
    Upload { slot: Slot, pixels: Vec<u8> },
    /// Coverage drawn this frame alone, larger than an entry or with no
    /// room in the atlas: the scratch's figure, as strips and spans
    /// ([`crate::strips::Tiling::build`]) or on the CPU ([`Scratch::fill`]).
    /// Its raster's top-left pixel lies at its x and y from the pen's whole
    /// pixel.
    Strips(Raster),
    /// Pixels drawn as an image of their own, larger than an entry or
    /// with no room in the atlas: kept beside the pages when the image
    /// budget has room ([`GlyphCache::insert_image`]), so a later frame
    /// gets the same image ([`Arc::ptr_eq`]) without rendering it again. A
    /// caller that keeps a [`std::sync::Weak`] of it beside its upload can
    /// keep the upload while that upgrades to this image, and free it once
    /// the image is dropped.
    Image(Arc<Image>),
}

/// A glyph's outline coverage the atlas lacks, as [`GlyphCache::glyph`]
/// reports it: the [`Key::Glyph`] of the glyph whose outline draws, the
/// glyph asked for or, for a colour glyph whose bitmaps fail without an
/// outline and for a glyph the cache remembers as refused, `.notdef`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outline(Key);

impl Outline {
    /// Its key, by which the atlas holds it and the shared cache finds it.
    pub fn key(&self) -> &Key {
        &self.0
    }
}

/// What a glyph draws instead of its colour presentation or its outline: by
/// its coverage key, the glyph whose coverage it draws, its own or
/// `.notdef`, or `None` for nothing.
#[derive(Debug)]
pub(super) struct Fallback {
    key: Key,
    drawn: Option<u16>,
}

/// The fallbacks a cache remembers before it forgets them all, each then
/// costing one more attempt at its picture or outline.
const FALLBACKS: usize = 4096;

/// The forms a face's glyphs take besides their outlines: whether it has
/// a colour presentation in any format, and by size, in pixels per em,
/// whether it has a square `EBDT` strike, which replaces outlines at
/// exactly that size.
#[derive(Debug)]
pub(crate) struct Formats {
    color: bool,
    ebdt: [bool; 256],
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

/// Whether the glyph of a key's `phase` is turned.
fn is_turned(phase: u8) -> bool {
    phase >> 4 != 0
}

/// The pen's offset from its whole pixel that `phase` (bits 0 to 3 of a
/// key's) stands for, in pixels. O(1).
fn offset(phase: u8) -> [f32; 2] {
    [f32::from(phase & 3) / 4.0, f32::from(phase >> 2 & 3) / 4.0]
}

/// The pen's offset at which a picture is drawn upright for `phase`: that of
/// `phase`, or the one that [`turn`] brings to it. O(1).
fn picture_offset(phase: u8) -> [f32; 2] {
    match offset(phase) {
        [x, y] if is_turned(phase) => [y, (1.0 - x).fract()],
        offset => offset,
    }
}

/// `image`, drawn at [`picture_offset`], as `phase` asks for it: where it is
/// turned, its row y becomes the column y from the right. O(p) for its p
/// pixels.
fn turn(image: Image, phase: u8) -> Image {
    if !is_turned(phase) {
        return image;
    }
    let (width, height) = (image.width as usize, image.height as usize);
    let texel = image.pixels.len() / (width * height).max(1);
    let mut pixels = Vec::with_capacity(image.pixels.len());
    for x in 0..width {
        for y in (0..height).rev() {
            let at = (y * width + x) * texel;
            pixels.extend_from_slice(&image.pixels[at..at + texel]);
        }
    }
    // The pixels below the pen's own row end up left of its column, which is
    // the next one where the two offsets add up to a pixel.
    let column = i32::from(phase & 3 != 0);
    let [x, y] = image.origin;
    Image {
        width: image.height,
        height: image.width,
        origin: [column - y - image.height as i32, x],
        pixels,
        ..image
    }
}

/// Where a bitmap `left` pixels right of the pen and `top` above it starts
/// from the pen's whole pixel, at `phase` before it is [turned](turn): the
/// whole pixel nearest its position. O(1).
fn bitmap_origin(phase: u8, left: f32, top: f32) -> [i32; 2] {
    let [x, y] = picture_offset(phase);
    [(x + left).round() as i32, (y - top).round() as i32]
}

impl GlyphCache {
    /// Draws `glyph` of `instance` in `style` through the atlas, in the
    /// face's order of preference (`docs/design.md`, Colour glyphs): its
    /// colour presentation, `COLR` version 1, version 0, `SVG `, then the
    /// colour bitmap strikes, keyed by the text colour only when its
    /// picture reads it; else its coverage, from the face's `EBDT` strike
    /// of exactly the size where `style` lets embedded bitmaps replace
    /// outlines and the strike holds the glyph, else from its outline. A
    /// colour glyph past a limit draws that coverage, logging one line;
    /// one whose bitmap records all fail without an outline draws
    /// `.notdef`'s colour bitmap under the glyph's own colour key, or
    /// without one `.notdef`'s coverage under `.notdef`'s key; one that
    /// paints nothing draws nothing; and a glyph whose outline
    /// [`GlyphCache::outline`] found refused draws `.notdef`'s coverage under
    /// `.notdef`'s key, or nothing when that is refused too. The cache
    /// remembers each fallback by the glyph's coverage key, at most
    /// `FALLBACKS` of them, so neither picture nor outline is attempted
    /// again meanwhile. A bitmap is placed at the whole pixel nearest its
    /// position. The entry the atlas holds is drawn ([`Drawn::Entry`]), and
    /// an image kept beside the pages is drawn again, or moved into a new
    /// entry when it fits one and an insertion gives it a slot; a picture or
    /// bitmap drawn is inserted for the caller to upload
    /// ([`Drawn::Upload`]), or, past [`MAX_ENTRY`] a side or with every
    /// page of its kind full and used this frame, given as an image and
    /// kept within the image budget ([`Drawn::Image`]); an outline the
    /// atlas lacks is reported ([`Drawn::Outline`]). `create` adds pages,
    /// as for [`GlyphCache::insert`]. O(k + log n) for comparing the keys
    /// of up to nine lookups among the entries, the images, of which n are
    /// kept, and the fallbacks, plus O(p) for copying a kept image's p
    /// pixels that the caller still holds when it moves into an entry;
    /// else as for [`color::render`] and [`bitmap::coverage_glyph`], and an
    /// insertion or [`GlyphCache::insert_image`].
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
        let ppem = style.size / 4;
        let embedded = style.embedded_bitmap.0
            && style.size.is_multiple_of(4)
            && formats.ebdt.get(ppem as usize) == Some(&true);
        let phase = style.key_phase();
        let coverage = |glyph| Key::Glyph {
            instance: instance.clone(),
            glyph,
            size: style.size,
            phase,
            fit: style.fit,
            embedded,
        };
        let color = |reads_foreground| style.color_key(instance, glyph, reads_foreground);
        if formats.color {
            for key in [color(false), color(true)] {
                if let Some(slot) = self.find(&key) {
                    return Drawn::Entry(slot);
                }
            }
        }
        let own = coverage(glyph);
        if let Some(slot) = self.find(&own) {
            return Drawn::Entry(slot);
        }
        if formats.color {
            for key in [color(false), color(true)] {
                if let Some(image) = self.find_image(&key) {
                    return self.kept(key, image, create);
                }
            }
        }
        let drawn = match self.fallback(&own) {
            Some(fallback) => fallback,
            None if formats.color => {
                match self.color_glyph(instance, glyph, style, &own, scratch, create) {
                    Ok(picture) => return picture,
                    Err(fallback) => fallback,
                }
            }
            None => Some(glyph),
        };
        match drawn {
            Some(drawn) if drawn == glyph => self.coverage(own, create),
            Some(drawn) => self.coverage(coverage(drawn), create),
            None => Drawn::Nothing,
        }
    }

    /// The coverage of `key`, a [`Key::Glyph`]'s: its entry; its image kept
    /// beside the pages; its bitmap, where an `EBDT` strike replaces outlines; nothing when the cache remembers that it draws nothing; or
    /// its outline, which the atlas lacks. O(as for [`GlyphCache::glyph`]).
    fn coverage(&mut self, key: Key, create: &mut dyn FnMut(usize, Kind) -> bool) -> Drawn {
        if let Some(slot) = self.find(&key) {
            return Drawn::Entry(slot);
        }
        let Key::Glyph {
            instance,
            glyph,
            size,
            phase,
            embedded,
            ..
        } = &key
        else {
            unreachable!("coverage is a glyph's");
        };
        if let Some(image) = self.find_image(&key) {
            return self.kept(key, image, create);
        }
        if *embedded {
            let ppem = (size / 4) as f32;
            if let Some(b) =
                bitmap::coverage_glyph(instance.face(), *glyph, ppem, EmbeddedBitmap(true))
            {
                let image = Image {
                    kind: Kind::Coverage,
                    width: b.width,
                    height: b.height,
                    origin: bitmap_origin(*phase, b.left as f32, b.top as f32),
                    pixels: b.coverage,
                };
                let image = turn(image, *phase);
                return self.place(key, image, create);
            }
        }
        match self.fallback(&key) {
            Some(None) => Drawn::Nothing,
            _ => Drawn::Outline(Outline(key)),
        }
    }

    /// Draws `glyph`'s colour presentation, which the atlas does not hold,
    /// or gives what draws instead: the coverage of `glyph` or `.notdef`, or
    /// nothing, which the cache then remembers under `own`, `glyph`'s
    /// coverage key. O(as for [`color::render`], and an insertion or
    /// [`GlyphCache::insert_image`]).
    fn color_glyph(
        &mut self,
        instance: &FaceInstance,
        glyph: u16,
        style: &GlyphStyle,
        own: &Key,
        scratch: &mut Scratch,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Result<Drawn, Option<u16>> {
        #[cfg(test)]
        tests::RENDERS.with(|renders| renders.set(renders.get() + 1));
        let phase = style.key_phase();
        let color_style = color::Style {
            size: style.size as f32 / 4.0,
            phase: picture_offset(phase),
            palette: style.palette,
            foreground: style.foreground,
        };
        let fallback = match color::render(instance, glyph, &color_style, scratch) {
            Ok(Rendered::Absent) => Some(glyph),
            Ok(Rendered::Picture(p)) => {
                let image = Image {
                    kind: Kind::Color,
                    width: p.picture.width,
                    height: p.picture.height,
                    origin: [p.x, p.y],
                    pixels: p.picture.pixels,
                };
                let key = style.color_key(instance, glyph, p.reads_foreground);
                return Ok(self.place(key, turn(image, phase), create));
            }
            Ok(Rendered::Bitmap(b)) => {
                let image = Image {
                    kind: Kind::Color,
                    width: b.width,
                    height: b.height,
                    origin: bitmap_origin(phase, b.left, b.top),
                    pixels: b.pixels,
                };
                let key = style.color_key(instance, glyph, false);
                return Ok(self.place(key, turn(image, phase), create));
            }
            Ok(Rendered::Nothing) => None,
            Ok(Rendered::Notdef) => Some(0),
            Err(error) => {
                crate::log::line(format_args!(
                    "colour glyph {glyph} of face {} draws its coverage: {error}",
                    instance.face().id()
                ));
                Some(glyph)
            }
        };
        self.remember(own.clone(), fallback);
        Err(fallback)
    }

    /// What the glyph of coverage key `key` fell back to, if the cache
    /// remembers it. O(k) for comparing the key with each of the
    /// boundedly many fallbacks of its hash.
    fn fallback(&self, key: &Key) -> Option<Option<u16>> {
        let (hash, _) = key.lookup(&self.seed);
        let fallback = self.fallbacks.find(hash, |fallback| fallback.key == *key)?;
        Some(fallback.drawn)
    }

    /// Remembers that the glyph of coverage key `key` fell back to `drawn`,
    /// in place of what it fell back to before, forgetting every fallback
    /// first when it holds [`FALLBACKS`]. O(k) amortised.
    fn remember(&mut self, key: Key, drawn: Option<u16>) {
        if self.fallbacks.len() >= FALLBACKS {
            self.fallbacks = Table::default();
        }
        let (hash, _) = key.lookup(&self.seed);
        self.fallbacks.remove(hash, |fallback| fallback.key == key);
        self.fallbacks.insert(hash, Fallback { key, drawn });
    }

    /// Draws `outline`'s coverage, which [`GlyphCache::glyph`] reported
    /// missing: `scratch`'s figure becomes what fills it
    /// ([`FaceInstance::raster`]), with its entry inserted for the caller to
    /// fill with that ([`Drawn::Rasterise`]); or, past [`MAX_ENTRY`] a side
    /// or with every coverage page full and used this frame, for the caller
    /// to draw as strips ([`Drawn::Strips`]). An outline that only the CPU
    /// draws ([`crate::raster::Shape::is_large`]) is drawn here, for the
    /// caller to upload ([`Drawn::Upload`]), or as an image
    /// ([`Drawn::Image`]). One that covers no pixel draws nothing, and one
    /// that is refused `.notdef`'s coverage under `.notdef`'s key, as the
    /// entry or pixels the atlas has of it or drawn likewise, or nothing
    /// when that is refused too; the cache remembers either, so that
    /// [`GlyphCache::glyph`] does not report that outline again. `create`
    /// adds pages, as for [`GlyphCache::insert`]. O(as for
    /// [`FaceInstance::raster`] and an insertion, and [`Scratch::fill`] for
    /// one that only the CPU draws).
    pub fn outline(
        &mut self,
        outline: &Outline,
        scratch: &mut Scratch,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Drawn {
        let Key::Glyph {
            instance,
            glyph,
            size,
            phase,
            fit,
            ..
        } = &outline.0
        else {
            unreachable!("an outline holds a glyph key");
        };
        let size = *size as f32 / 4.0;
        #[cfg(test)]
        tests::RASTERS.with(|rasters| rasters.set(rasters.get() + 1));
        let placed = instance.placed(size, offset(*phase), is_turned(*phase));
        let drawn = instance.set_figure(*glyph, size, placed, *fit, scratch);
        let refused = drawn.is_err() && *glyph != 0;
        let Ok(Some(raster)) = drawn else {
            self.remember(outline.0.clone(), refused.then_some(0));
            if !refused {
                return Drawn::Nothing;
            }
            let mut notdef = outline.0.clone();
            if let Key::Glyph { glyph, .. } = &mut notdef {
                *glyph = 0;
            }
            return match self.coverage(notdef, create) {
                Drawn::Outline(notdef) => self.outline(&notdef, scratch, create),
                drawn => drawn,
            };
        };
        let Raster {
            x,
            y,
            width,
            height,
        } = raster;
        let (key, kind, origin) = (outline.0.clone(), Kind::Coverage, [x, y]);
        if scratch.figure().shape().is_large() {
            let mut pixels = vec![0; width as usize * height as usize];
            scratch.fill(&mut pixels, width as usize);
            let image = Image {
                kind,
                width,
                height,
                origin,
                pixels,
            };
            return self.place(key, image, create);
        }
        if width <= MAX_ENTRY && height <= MAX_ENTRY {
            if let Some(slot) = self.insert(key, kind, width, height, origin, create) {
                return Drawn::Rasterise(slot);
            }
        }
        self.outside = self.now;
        Drawn::Strips(raster)
    }

    /// `image`, kept beside the pages as `key`'s and found there: moved
    /// into a new entry for the caller to upload when it fits one and an
    /// insertion gives it a slot, which may add a page through `create` or
    /// clear the least recently used page this frame has not used, else
    /// drawn as it is. O(as for an insertion, plus k + log n for no longer
    /// keeping it among n images, and p for copying its p pixels when the
    /// caller still holds it).
    fn kept(
        &mut self,
        key: Key,
        image: Arc<Image>,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Drawn {
        let Some(slot) = self.enter(&key, &image, create) else {
            return Drawn::Image(image);
        };
        let (hash, _) = key.lookup(&self.seed);
        self.images.remove(hash, &key);
        let pixels = Arc::unwrap_or_clone(image).pixels;
        Drawn::Upload { slot, pixels }
    }

    /// `image`, just drawn, inserted as `key`'s entry for the caller to
    /// upload, or past [`MAX_ENTRY`] a side or with no page of room as it
    /// is, kept beside the pages within the image budget; nothing for no
    /// pixels. O(as for an insertion, or for keeping an image).
    fn place(
        &mut self,
        key: Key,
        image: Image,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Drawn {
        if image.width == 0 || image.height == 0 {
            return Drawn::Nothing;
        }
        match self.enter(&key, &image, create) {
            Some(slot) => Drawn::Upload {
                slot,
                pixels: image.pixels,
            },
            None => Drawn::Image(self.insert_image(key, image)),
        }
    }

    /// A slot for `image` as `key`'s entry, when it fits one and an
    /// insertion gives it a slot. O(as for an insertion).
    fn enter(
        &mut self,
        key: &Key,
        image: &Image,
        create: &mut dyn FnMut(usize, Kind) -> bool,
    ) -> Option<Slot> {
        let &Image {
            kind,
            width,
            height,
            origin,
            ..
        } = image;
        if width > MAX_ENTRY || height > MAX_ENTRY {
            return None;
        }
        self.insert(key.clone(), kind, width, height, origin, create)
    }
}
