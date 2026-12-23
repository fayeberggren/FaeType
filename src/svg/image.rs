//! `image` elements (SVG 2, "Embedded Content"; `docs/design.md`,
//! Embedded images): only an `href` that is a `data:image/png;base64,` or
//! `data:image/jpeg;base64,` URI draws, decoded by [`crate::image`]
//! within its untrusted-input limits as straight sRGB-encoded RGBA8 into its
//! `x`, `y`, `width`, and `height` (`auto` taking the image's size) under
//! `preserveAspectRatio`, clipped to that viewport. An image that fails to
//! decode or passes a limit is skipped.
//!
//! What an image takes follows what is drawn of it, not its own size: it
//! decodes into the pixels that show, and, drawn at half its size or smaller
//! along an axis, into averages of several along it ([`part_shown`]). An
//! image drawn again takes the pixels already decoded when they hold those
//! that show. Their bytes count toward the picture's memory
//! ([`Compiler::hold`]) before they decode, whether they do or not, and
//! passing that abandons the picture. The work of reading and decoding an
//! image's data ([`image::Work`]), each time it decodes, goes into
//! [`Compiler::decoding`], within [`image::MAX_WORK`] a glyph's picture and
//! [`image::document_work`] a document's, an image that would pass it being
//! skipped too. An SVG glyph's face meters that work
//! ([`crate::face::Meter::Decode`]), which is no part of the picture's pixel
//! operations.

use std::borrow::Cow;
use std::sync::Arc;

use super::element;
use super::render::{Compiler, Extent, State, Tried, map_rect, user_sides};
use super::style::Style;
use super::units;
use super::{Error, path};
use crate::image::part::Part;
use crate::image::{self, Form, Size, Work, jpeg, png};
use crate::paint::{self, Affine, Extend, Image, ImagePaint, Op, invert, multiply};

/// The bytes of base64 `text`, whitespace skipped and padding optional;
/// `None` for any other character or a dangling one. O(n).
pub(super) fn base64(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0;
    let mut padding = false;
    for &byte in text {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                padding = true;
                continue;
            }
            b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' => continue,
            _ => return None,
        };
        if padding {
            return None;
        }
        buffer = buffer << 6 | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    // Six leftover bits cannot end a byte.
    (bits < 6).then_some(out)
}

/// The bytes of URI `text` with its percent-encoded octets decoded
/// (RFC 3986, 2.1); a `%` two hexadecimal digits do not follow stands for
/// itself. O(n).
fn percent_decoded(text: &str) -> Cow<'_, [u8]> {
    if !text.contains('%') {
        return Cow::Borrowed(text.as_bytes());
    }
    let digit = |b: &u8| char::from(*b).to_digit(16).map(|d| d as u8);
    let mut out = Vec::with_capacity(text.len());
    let mut rest = text.as_bytes();
    while let [byte, after @ ..] = rest {
        rest = after;
        let octet = match after {
            [high, low, ..] if *byte == b'%' => digit(high).zip(digit(low)),
            _ => None,
        };
        match octet {
            Some((high, low)) => {
                out.push(high << 4 | low);
                rest = &after[2..];
            }
            None => out.push(*byte),
        }
    }
    Cow::Owned(out)
}

/// The format and data of a supported `data:` URI, whose data is
/// percent-decoded before its base64 (RFC 2397). O(n).
fn data_uri(href: &str) -> Option<(bool, Vec<u8>)> {
    let href = href.trim();
    let (head, data) = href.split_once(',')?;
    let head = head.to_ascii_lowercase();
    let jpeg = match head.as_str() {
        "data:image/png;base64" => false,
        "data:image/jpeg;base64" => true,
        _ => return None,
    };
    Some((jpeg, base64(&percent_decoded(data))?))
}

/// The image file an `href` holds.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Embedded {
    jpeg: bool,
    /// The image's size, as its header declares it.
    size: Size,
    pub data: Vec<u8>,
}

impl Embedded {
    /// The image file in `href`, `None` when it is none FæType draws. O(n).
    pub fn read(href: &str) -> Option<Embedded> {
        let (jpeg, data) = data_uri(href)?;
        let size = if jpeg {
            jpeg::size(&data)
        } else {
            png::size(&data)
        };
        Some(Embedded {
            jpeg,
            size: size.ok()?,
            data,
        })
    }

    /// The pixels of `part` of it, `None` when it fails or passes a limit,
    /// `work`'s among them, which it charges for reading and decoding it.
    /// O(b + p + k) for its b bytes, p pixels, and the k blocks a JPEG's
    /// scans code.
    fn decode(&self, part: &Part, work: &mut Work) -> Option<Image> {
        let reading = image::read_work(self.data.len(), self.jpeg);
        work.charge(reading).ok()?;
        let mut pixels = vec![0; part.size.bytes()];
        let decoded = if self.jpeg {
            jpeg::decode(&self.data, part, Form::Straight, work, &mut pixels)
        } else {
            png::decode(&self.data, part, Form::Straight, work, &mut pixels)
        };
        decoded.ok()?;
        Image::new(part.size.width, part.size.height, pixels)
    }
}

/// The part of an image of `size`, its pixels mapped to the device's by
/// `placed`, that the device pixels `shown` show, `None` when they show none.
/// Along an axis of which a device pixel holds r pixels it has averages of
/// ⌊(r + 1) / 1,5⌋: single pixels until the image draws at half its size, and
/// below that nearly r / 1,5, as the bilinear filter that then samples them
/// averages neighbours too. So it holds at most two along an axis for each
/// device pixel. O(1).
fn part_shown(size: Size, placed: &Affine, shown: [f64; 4]) -> Option<Part> {
    if !(shown[2] > shown[0] && shown[3] > shown[1]) {
        return None;
    }
    let [x0, y0, x1, y1] = map_rect(shown, &invert(placed)?);
    let [a, b, c, d, ..] = *placed;
    let factor = |scale: f64, side: u32| {
        let held = 1.0 / scale;
        ((held + 1.0) / 1.5).clamp(1.0, side.into()) as u32
    };
    let factor = [
        factor(a.hypot(b), size.width),
        factor(c.hypot(d), size.height),
    ];
    let mut part = Part::reduced(size, factor);
    let [across, down] = factor.map(f64::from);
    // The pixels either side of a point weigh into it.
    let window = |from: f64, to: f64, side: u32| {
        let clamp = |v: f64| v.clamp(0.0, side.into()) as u32;
        (clamp(from.floor() - 1.0), clamp(to.ceil() + 1.0))
    };
    let (left, right) = window(x0 / across, x1 / across, part.size.width);
    let (top, bottom) = window(y0 / down, y1 / down, part.size.height);
    part.from = [left, top];
    part.size = Size {
        width: right.saturating_sub(left),
        height: bottom.saturating_sub(top),
    };
    (part.size.bytes() > 0).then_some(part)
}

impl Compiler<'_> {
    /// Decoded pixels of `embedded`, element `node`'s, that hold `part` of
    /// it, and which part they are; `None` when it fails to decode, which it
    /// is tried once for at each reduction. An image drawn a second time
    /// decodes whole, for the next times to find, while that fits in
    /// [`paint::MEMORY`]. O(k) for the k parts of it decoded so far with this
    /// reduction, more than two only of an image over that memory, and as for
    /// [`Embedded::decode`] when none of them holds this one.
    fn decoded(
        &mut self,
        node: usize,
        embedded: &Embedded,
        mut part: Part,
    ) -> Result<Option<(Part, Arc<Image>)>, Error> {
        let key = (node, part.factor);
        if let Some(parts) = self.images.get(&key) {
            let fits = |(held, image): &&Tried| image.is_none() || held.holds(&part);
            if let Some((held, image)) = parts.iter().find(fits) {
                return Ok(image.clone().map(|image| (*held, image)));
            }
            let whole = Part::reduced(embedded.size, part.factor);
            if self.images_alive()? + whole.size.bytes() as u64 <= paint::MEMORY {
                part = whole;
            }
        }
        self.hold(part.size.bytes() as u64)?;
        let image = embedded.decode(&part, &mut self.decoding).map(Arc::new);
        let parts = self.images.entry(key).or_default();
        parts.push((part, image.clone()));
        Ok(image.map(|image| (part, image)))
    }

    /// Draws image `node`, `own`. O(as for [`Self::decoded`]).
    pub fn image(
        &mut self,
        node: usize,
        own: &element::Image,
        style: &Style,
        state: &State,
    ) -> Result<Extent, Error> {
        if !style.visible || self.leave_out("image") {
            return Ok(None);
        }
        let Some(embedded) = &own.embedded else {
            return Ok(None);
        };
        let Some([x, y, w, h]) = own.rect(state.viewport) else {
            return Ok(None);
        };
        let size = embedded.size;
        let (iw, ih) = (f64::from(size.width), f64::from(size.height));
        let Some(fit) = units::fit([0.0, 0.0, iw, ih], own.ratio, [x, y, w, h]) else {
            return Ok(None);
        };
        // The drawn image within its viewport.
        let [ix0, iy0] = [fit[4], fit[5]];
        let [ix1, iy1] = [fit[4] + fit[0] * iw, fit[5] + fit[3] * ih];
        let rect = [ix0.max(x), iy0.max(y), ix1.min(x + w), iy1.min(y + h)];
        if !(rect[2] > rect[0] && rect[3] > rect[1]) {
            return Ok(None);
        }
        let [x0, y0, x1, y1] = rect;
        let outline = path::polyline([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], true);
        let Some((mut shape, bounds)) = self.fill_shape(
            &outline.commands,
            &state.transform,
            crate::raster::FillRule::NonZero,
        )?
        else {
            return Ok(None);
        };
        shape.supersample = false;
        let placed = multiply(&state.transform, &fit);
        // The device pixels that show it, those that its edges only touch
        // too, whose centres lie up to a pixel outside.
        let [x0, y0, x1, y1] = bounds;
        let mut shown = [x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0];
        if let Some([x0, y0, x1, y1]) = self.area {
            let [left, top, right, bottom] = shown;
            shown = [left.max(x0), top.max(y0), right.min(x1), bottom.min(y1)];
        }
        let Some(part) = part_shown(size, &placed, shown) else {
            self.cut = true;
            return Ok(Some(bounds));
        };
        let Some((part, image)) = self.decoded(node, embedded, part)? else {
            return Ok(None);
        };
        self.cut |= part != Part::reduced(size, part.factor);
        let [across, down] = part.factor.map(f64::from);
        let [left, top] = part.from.map(f64::from);
        let pixels = [across, 0.0, 0.0, down, across * left, down * top];
        self.emit(Op::Fill {
            shape: Some(shape),
            paint: paint::Paint::Image(ImagePaint {
                image,
                transform: multiply(&placed, &pixels),
                extend: Extend::Pad,
            }),
        })?;
        Ok(Some(bounds))
    }
}

impl element::Image {
    /// Its viewport `[x, y, width, height]` in its user space, `auto` sides
    /// taking the image's own; `None` when it draws nothing. O(1).
    pub fn rect(&self, viewport: [f64; 2]) -> Option<[f64; 4]> {
        let [x, y, w, h] = user_sides(&self.sides, viewport);
        let (x, y) = (x.unwrap_or(0.0), y.unwrap_or(0.0));
        let (w, h) = match (w, h) {
            (Some(w), Some(h)) => (w, h),
            _ => {
                let size = self.embedded.as_ref()?.size;
                let (iw, ih) = (f64::from(size.width), f64::from(size.height));
                match (w, h) {
                    (Some(w), None) => (w, w * ih / iw),
                    (None, Some(h)) => (h * iw / ih, h),
                    _ => (iw, ih),
                }
            }
        };
        (w > 0.0 && h > 0.0).then_some([x, y, w, h])
    }
}
