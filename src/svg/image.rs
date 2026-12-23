//! `image` elements (SVG 2, "Embedded Content"; `docs/design.md`,
//! Embedded images): only an `href` that is a `data:image/png;base64,` or
//! `data:image/jpeg;base64,` URI draws, decoded by [`crate::image`]
//! within its untrusted-input limits as straight sRGB-encoded RGBA8, once
//! per element per picture, into its `x`, `y`, `width`, and `height`
//! (`auto` taking the image's size) under `preserveAspectRatio`, clipped
//! to that viewport. An image that fails to decode or passes a limit is
//! skipped. Each image's bytes, as its header declares them, count toward
//! its picture's [`MEMORY`](crate::paint::MEMORY) before it decodes,
//! whether it decodes or not, and passing that abandons the picture,
//! whatever size it draws at. The work of reading its `href`
//! ([`HREF_WORK`]) and of reading and decoding its data
//! ([`image::Work`]) goes into [`Compiler::decoding`], within
//! [`image::MAX_WORK`] a glyph's picture and [`image::MAX_DOCUMENT_WORK`] a
//! document's, an image that would pass it being skipped too. An SVG
//! glyph's face meters that work ([`crate::face::Meter::Decode`]), which is
//! no part of the picture's pixel operations.

use std::sync::Arc;

use super::element;
use super::render::{Compiler, Extent, State, user_sides};
use super::style::Style;
use super::units;
use super::{Error, path};
use crate::image::part::Part;
use crate::image::{self, Form, MAX_DIMENSION, Size, Work, jpeg, png};
use crate::paint::{self, Extend, Image, ImagePaint, Op, multiply};

/// The characters of an `href` that take one unit of [`image::Work`] to
/// read as base64: 41 instructions each at most.
const HREF_WORK: usize = 2;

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
fn percent_decoded(text: &str) -> Vec<u8> {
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
    out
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

/// The size the header of `data` declares, `None` when it fails or passes
/// a limit, `work`'s among them, which it charges for reading `data`.
/// O(the header).
fn header(jpeg: bool, data: &[u8], work: &mut Work) -> Option<Size> {
    work.charge(image::read_work(data.len(), jpeg)).ok()?;
    if jpeg {
        jpeg::size(data)
    } else {
        png::size(data)
    }
    .ok()
    .filter(|size| size.width.max(size.height) <= MAX_DIMENSION)
}

/// The image of `data`, whose header declares `size`, `None` when it
/// fails or passes a limit, `work`'s among them, which it charges for
/// decoding `data`. O(b + p + k) for its b bytes, p pixels, and the k
/// blocks a JPEG's scans code.
fn decode(jpeg: bool, data: &[u8], size: Size, work: &mut Work) -> Option<Image> {
    let part = Part::whole(size);
    let mut pixels = vec![0; size.bytes()];
    let decoded = if jpeg {
        jpeg::decode(data, &part, Form::Straight, work, &mut pixels)
    } else {
        png::decode(data, &part, Form::Straight, work, &mut pixels)
    };
    decoded.ok()?;
    Image::new(size.width, size.height, pixels)
}

impl Compiler<'_> {
    /// The decoded image of `own`, element `node`, once per picture, its
    /// failure included. O(as for [`Self::try_decode`]) once.
    fn decoded(&mut self, node: usize, own: &element::Image) -> Result<Option<Arc<Image>>, Error> {
        if let Some(image) = self.images.get(&node) {
            return image.clone();
        }
        let image = own.href.as_deref().map(|href| self.try_decode(href));
        let image = image.transpose().map(Option::flatten);
        self.images.insert(node, image.clone());
        image
    }

    /// The image of `href`, `None` when it is none FæType draws or fails to
    /// decode. O(h + b + p + k) for the h bytes of `href`, the b of its image
    /// data, its p pixels, and the k blocks a JPEG's scans code.
    fn try_decode(&mut self, href: &str) -> Result<Option<Arc<Image>>, Error> {
        let units = href.len().div_ceil(HREF_WORK) as u64;
        if self.decoding.charge(units).is_err() {
            return Ok(None);
        }
        let Some((jpeg, data)) = data_uri(href) else {
            return Ok(None);
        };
        let Some(size) = header(jpeg, &data, &mut self.decoding) else {
            return Ok(None);
        };
        self.hold(size.bytes() as u64)?;
        Ok(decode(jpeg, &data, size, &mut self.decoding).map(Arc::new))
    }

    /// The viewport `[x, y, width, height]` of image `node`, `own`, in its
    /// user space, `auto` sides taking the image's own; `None` when it draws
    /// nothing. O(as for the decode).
    pub fn image_rect(
        &mut self,
        node: usize,
        own: &element::Image,
        viewport: [f64; 2],
    ) -> Option<[f64; 4]> {
        let [x, y, w, h] = user_sides(&own.sides, viewport);
        let (x, y) = (x.unwrap_or(0.0), y.unwrap_or(0.0));
        let (w, h) = match (w, h) {
            (Some(w), Some(h)) => (w, h),
            _ => {
                // One past the picture's memory abandons it where it draws,
                // not where it is only measured.
                let image = self.decoded(node, own).ok()??;
                let (iw, ih) = (f64::from(image.width()), f64::from(image.height()));
                match (w, h) {
                    (Some(w), None) => (w, w * ih / iw),
                    (None, Some(h)) => (h * iw / ih, h),
                    _ => (iw, ih),
                }
            }
        };
        (w > 0.0 && h > 0.0).then_some([x, y, w, h])
    }

    /// Draws image `node`, `own`. O(the decode, once).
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
        let Some(image) = self.decoded(node, own)? else {
            return Ok(None);
        };
        let Some([x, y, w, h]) = self.image_rect(node, own, state.viewport) else {
            return Ok(None);
        };
        let (iw, ih) = (f64::from(image.width()), f64::from(image.height()));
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
        self.emit(Op::Fill {
            shape: Some(shape),
            paint: paint::Paint::Image(ImagePaint {
                image,
                transform: multiply(&state.transform, &fit),
                extend: Extend::Pad,
            }),
        })?;
        Ok(Some(bounds))
    }
}
