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
//! whatever size it draws at. The work of reading its `href`, decoded or
//! not ([`read_work`](crate::image::read_work)), and of decoding it
//! ([`decode_work`](crate::image::decode_work)) goes into
//! [`Compiler::decoding`], which an SVG glyph's face meters
//! ([`crate::face::Meter::Decode`]), and not into the picture's pixel
//! operations.

use std::sync::Arc;

use super::Error;
use super::render::{Compiler, Extent, State, length};
use super::style::Style;
use super::tree::Attr;
use super::units::{self, Axis};
use crate::image::{self, Form, Size, jpeg, png};
use crate::paint::{self, Extend, Image, ImagePaint, Op, multiply};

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

/// The size the header of `data` declares, `None` when it fails or
/// passes a limit. O(the header).
fn header(jpeg: bool, data: &[u8]) -> Option<Size> {
    if jpeg {
        jpeg::size(data)
    } else {
        png::size(data)
    }
    .ok()
}

/// The image of `data`, whose header declares `size`, `None` when it
/// fails or passes a limit. O(b + p + k) for its b bytes, p pixels, and
/// the k blocks a JPEG's scans code.
fn decode(jpeg: bool, data: &[u8], size: Size) -> Option<Image> {
    let mut pixels = vec![0; size.bytes()];
    let decoded = if jpeg {
        jpeg::decode(data, Form::Straight, &mut pixels)
    } else {
        png::decode(data, Form::Straight, &mut pixels)
    };
    decoded.ok()?;
    Image::new(size.width, size.height, pixels)
}

impl Compiler<'_> {
    /// The decoded image of element `node`, once per picture. O(h + b + p +
    /// k) once, for the h bytes of its `href`, the b of its image data, its
    /// p pixels, and the k blocks a JPEG's scans code.
    fn decoded(&mut self, node: usize) -> Result<Option<Arc<Image>>, Error> {
        if let Some(image) = self.images.get(&node) {
            return Ok(image.clone());
        }
        let href = self.tree.nodes[node].attribute(Attr::Href);
        if let Some(href) = href {
            let work = image::read_work(href.len());
            self.decoding = self.decoding.saturating_add(work);
        }
        let image = match href.and_then(data_uri) {
            Some((jpeg, data)) => match header(jpeg, &data) {
                Some(size) => {
                    self.image_bytes += size.bytes() as u64;
                    if self.image_bytes > paint::MEMORY {
                        return Err(Error::Paint(paint::Error::Memory));
                    }
                    let work = image::decode_work(&data, jpeg, size);
                    self.decoding = self.decoding.saturating_add(work);
                    decode(jpeg, &data, size).map(Arc::new)
                }
                None => None,
            },
            None => None,
        };
        self.images.insert(node, image.clone());
        Ok(image)
    }

    /// The viewport `[x, y, width, height]` of image `node` in its user
    /// space, `auto` sides taking the image's own; `None` when it draws
    /// nothing. O(as for the decode).
    pub fn image_rect(&mut self, node: usize, viewport: [f64; 2]) -> Option<[f64; 4]> {
        let n = &self.tree.nodes[node];
        let x = length(n, Attr::X).map_or(0.0, |l| l.resolve(Axis::X, viewport));
        let y = length(n, Attr::Y).map_or(0.0, |l| l.resolve(Axis::Y, viewport));
        let w = length(n, Attr::Width).map(|l| l.resolve(Axis::X, viewport));
        let h = length(n, Attr::Height).map(|l| l.resolve(Axis::Y, viewport));
        let (w, h) = match (w, h) {
            (Some(w), Some(h)) => (w, h),
            _ => {
                let image = self.decoded(node).ok().flatten()?;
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

    /// Draws image `node`. O(the decode, once).
    pub fn image(&mut self, node: usize, style: &Style, state: &State) -> Result<Extent, Error> {
        if !style.visible {
            return Ok(None);
        }
        let Some(image) = self.decoded(node)? else {
            return Ok(None);
        };
        let Some([x, y, w, h]) = self.image_rect(node, state.viewport) else {
            return Ok(None);
        };
        let ratio = self.tree.nodes[node]
            .attribute(Attr::PreserveAspectRatio)
            .and_then(units::aspect_ratio)
            .unwrap_or_default();
        let (iw, ih) = (f64::from(image.width()), f64::from(image.height()));
        let Some(fit) = units::fit([0.0, 0.0, iw, ih], ratio, [x, y, w, h]) else {
            return Ok(None);
        };
        // The drawn image within its viewport.
        let [ix0, iy0] = [fit[4], fit[5]];
        let [ix1, iy1] = [fit[4] + fit[0] * iw, fit[5] + fit[3] * ih];
        let rect = [ix0.max(x), iy0.max(y), ix1.min(x + w), iy1.min(y + h)];
        if !(rect[2] > rect[0] && rect[3] > rect[1]) {
            return Ok(None);
        }
        let outline = vec![
            crate::outline::Command::Move([rect[0] as f32, rect[1] as f32]),
            crate::outline::Command::Line([rect[2] as f32, rect[1] as f32]),
            crate::outline::Command::Line([rect[2] as f32, rect[3] as f32]),
            crate::outline::Command::Line([rect[0] as f32, rect[3] as f32]),
            crate::outline::Command::Close,
        ];
        let Some((mut shape, bounds)) =
            self.fill_shape(&outline, &state.transform, crate::raster::FillRule::NonZero)?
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
