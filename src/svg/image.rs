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
//! image drawn again takes the same pixels when they hold those that show.
//! It decodes once the picture comes to draw it ([`paint::Images`]), within
//! the reading and decoding work ([`crate::image::Work`]) of
//! [`crate::image::MAX_WORK`] a glyph's picture and
//! [`crate::image::document_work`] a document's, an image that would pass it
//! being skipped too. That work is no part of the picture's pixel operations.

use std::borrow::Cow;
use std::sync::Arc;

use super::Error;
use super::element;
use super::render::{Compiler, Extent, State, map_rect, user_sides};
use super::style::Style;
use super::units;
use crate::image::part::Part;
use crate::image::{Encoded, Size};
use crate::paint::{self, Affine, Extend, Image, ImagePaint, Op, invert, multiply};

/// Sentinel entries in [`DECODE`] for whitespace, padding, and invalid bytes.
const SPACE: u8 = 0xFD;
const PAD: u8 = 0xFE;
const BAD: u8 = 0xFF;

/// Maps each byte to its 6-bit base64 value (`0..=63`), [`SPACE`], [`PAD`], or [`BAD`].
const DECODE: [u8; 256] = {
    let mut table = [BAD; 256];
    let mut i = 0u8;
    while i < 26 {
        table[(b'A' + i) as usize] = i;
        table[(b'a' + i) as usize] = i + 26;
        i += 1;
    }
    let mut i = 0u8;
    while i < 10 {
        table[(b'0' + i) as usize] = i + 52;
        i += 1;
    }
    table[b'+' as usize] = 62;
    table[b'/' as usize] = 63;
    table[b' ' as usize] = SPACE;
    table[b'\t' as usize] = SPACE;
    table[b'\n' as usize] = SPACE;
    table[b'\r' as usize] = SPACE;
    table[b'\x0c' as usize] = SPACE;
    table[b'=' as usize] = PAD;
    table
};

/// Decodes leading contiguous 32-byte runs of valid base64 bytes from `rem`
/// into `out` using the Muła–Lemire AVX2 lookup and pack sequence, stopping at
/// the first chunk containing any non-base64 byte or when fewer than 32 bytes
/// remain. Leaves `out` holding only valid decoded bytes (each store writes 24
/// decoded bytes plus 8 scratch bytes inside reserved capacity). O(n).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2_run<'a>(mut rem: &'a [u8], out: &mut Vec<u8>) -> &'a [u8] {
    use std::arch::x86_64::*;

    // Low- and high-nibble bitmasks: a byte is invalid iff (lut_lo[lo] & lut_hi[hi]) != 0.
    // Bit 0: '@'/'`' (hi 4,6 & lo 0). Bit 1: 0x5B..=0x5F / 0x7B..=0x7F (hi 5,7 & lo B..=F).
    // Bit 2: 0x20..=0x2A (hi 2 & lo 0..=A). Bit 3: 0x2C..=0x2E (hi 2 & lo C..=E).
    // Bit 4: hi in {0,1,8..=F} (all lo). Bit 5: 0x3A..=0x3F (hi 3 & lo A..=F).
    let lut_lo = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x15, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x34, 0x32, 0x3A, 0x3A, 0x3A,
        0x32,
    ));
    let lut_hi = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x10, 0x10, 0x0C, 0x20, 0x01, 0x02, 0x01, 0x02, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
        0x10,
    ));
    // Signed offset added to each valid byte, indexed by (hi_nibble + (byte == '/')).
    // '/' (0x2F) maps to index 1, '+' (0x2B) to 2, '0'-'9' to 3, 'A'-'Z' to 4..=5, 'a'-'z' to 6..=7.
    let lut_roll = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0,
    ));
    let mask_0f = _mm256_set1_epi8(0x0F);
    let slash = _mm256_set1_epi8(b'/' as i8);
    let merge_ab_and_bc = _mm256_set1_epi32(0x0140_0140);
    let merge_abcd = _mm256_set1_epi32(0x0001_1000);
    let pack_shuffle = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1,
    ));
    let pack_lanes = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 7);

    while rem.len() >= 32 {
        // SAFETY: `rem.len() >= 32`, so 32 readable bytes start at `rem.as_ptr()`.
        let input = unsafe { _mm256_loadu_si256(rem.as_ptr().cast()) };
        let lo_nibble = _mm256_and_si256(input, mask_0f);
        let hi_nibble = _mm256_and_si256(_mm256_srli_epi32::<4>(input), mask_0f);
        let lo_mask = _mm256_shuffle_epi8(lut_lo, lo_nibble);
        let hi_mask = _mm256_shuffle_epi8(lut_hi, hi_nibble);
        if _mm256_testz_si256(lo_mask, hi_mask) == 0 {
            break;
        }
        let roll_idx = _mm256_add_epi8(hi_nibble, _mm256_cmpeq_epi8(input, slash));
        let values = _mm256_add_epi8(input, _mm256_shuffle_epi8(lut_roll, roll_idx));
        let merged = _mm256_maddubs_epi16(values, merge_ab_and_bc);
        let grouped = _mm256_madd_epi16(merged, merge_abcd);
        let shuffled = _mm256_shuffle_epi8(grouped, pack_shuffle);
        let packed = _mm256_permutevar8x32_epi32(shuffled, pack_lanes);

        if out.capacity() - out.len() < 32 {
            out.reserve(32);
        }
        let len = out.len();
        // SAFETY: `out` has at least 32 bytes of spare capacity above, and
        // `packed` contains 24 valid decoded bytes followed by 8 zero bytes.
        unsafe {
            _mm256_storeu_si256(out.as_mut_ptr().add(len).cast(), packed);
            out.set_len(len + 24);
        }
        rem = &rem[32..];
    }
    rem
}

/// Decodes base64 `text`, using the AVX2 fast path when `kernel` is
/// [`crate::simd::Level::Avx2`]. O(n).
pub(super) fn base64_with(text: &[u8], kernel: crate::simd::Kernel) -> Option<Vec<u8>> {
    if text.is_empty() {
        return Some(Vec::new());
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = kernel.level() == crate::simd::Level::Avx2;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = {
        let _ = kernel;
        false
    };
    let extra = if use_avx2 && text.len() >= 32 { 32 } else { 0 };
    let mut out = Vec::with_capacity((text.len() / 4).saturating_mul(3).saturating_add(extra));
    let mut rem = text;
    let mut buffer = 0u32;
    let mut bits = 0u32;
    let mut padding = false;

    // Loop invariant: `bits == 0 && !padding` at the top of each iteration.
    while !rem.is_empty() {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && rem.len() >= 32 {
            // SAFETY: `Kernel` only holds `Level::Avx2` after runtime AVX2
            // detection (checked above via `kernel.level()`).
            rem = unsafe { decode_avx2_run(rem, &mut out) };
        }
        while rem.len() >= 4 {
            let v0 = DECODE[rem[0] as usize];
            let v1 = DECODE[rem[1] as usize];
            let v2 = DECODE[rem[2] as usize];
            let v3 = DECODE[rem[3] as usize];
            if (v0 | v1 | v2 | v3) >= 64 {
                break;
            }
            let word = (u32::from(v0) << 18)
                | (u32::from(v1) << 12)
                | (u32::from(v2) << 6)
                | u32::from(v3);
            out.extend_from_slice(&[(word >> 16) as u8, (word >> 8) as u8, word as u8]);
            rem = &rem[4..];
        }
        while let Some((&byte, rest)) = rem.split_first() {
            rem = rest;
            let value = DECODE[byte as usize];
            if value < 64 {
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
                if bits == 0 && rem.len() >= 4 && DECODE[rem[0] as usize] < 64 {
                    break;
                }
            } else if value == SPACE {
                if bits == 0 && !padding && rem.len() >= 4 && DECODE[rem[0] as usize] < 64 {
                    break;
                }
            } else if value == PAD {
                padding = true;
            } else {
                return None;
            }
        }
    }
    // Six leftover bits cannot end a byte.
    (bits < 6).then_some(out)
}

/// The bytes of base64 `text`, whitespace skipped and padding optional;
/// `None` for any other character or a dangling one. O(n).
pub(super) fn base64(text: &[u8]) -> Option<Vec<u8>> {
    base64_with(text, crate::simd::Kernel::chosen())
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

/// The image in `href`, `None` when it is none FæType draws. O(n).
pub(super) fn read(href: &str) -> Option<Encoded> {
    let (jpeg, data) = data_uri(href)?;
    Encoded::new(data, jpeg)
}

/// The part of an image of `size`, its pixels mapped to the device's by
/// `placed`, that the device pixels `shown` show, `None` when they show none.
/// Along an axis of which a device pixel holds r pixels it has averages of
/// ⌊(r + 1) / 1,5⌋: single pixels until the image draws at half its size, and
/// below that nearly r / 1,5, as the bilinear filter that then samples them
/// averages neighbours too. So it holds at most two along an axis for each
/// device pixel. Where it would pass `most` bytes, as under a rotation or skew,
/// which show pixels between those, it has averages of more.
/// O(√(b / `most`)) for the b bytes it would take.
fn part_shown(size: Size, placed: &Affine, shown: [f64; 4], most: u64) -> Option<Part> {
    if !(shown[2] > shown[0] && shown[3] > shown[1]) {
        return None;
    }
    let [x0, y0, x1, y1] = map_rect(shown, &invert(placed)?);
    let [a, b, c, d, ..] = *placed;
    let factor = |scale: f64, side: u32| {
        let held = 1.0 / scale;
        ((held + 1.0) / 1.5).clamp(1.0, side.into()) as u32
    };
    let mut factor = [
        factor(a.hypot(b), size.width),
        factor(c.hypot(d), size.height),
    ];
    // The pixels either side of a point weigh into it.
    let window = |from: f64, to: f64, side: u32| {
        let clamp = |v: f64| v.clamp(0.0, side.into()) as u32;
        (clamp(from.floor() - 1.0), clamp(to.ceil() + 1.0))
    };
    loop {
        let mut part = Part::reduced(size, factor);
        let [across, down] = factor.map(f64::from);
        let (left, right) = window(x0 / across, x1 / across, part.size.width);
        let (top, bottom) = window(y0 / down, y1 / down, part.size.height);
        part.from = [left, top];
        part.size = Size {
            width: right.saturating_sub(left),
            height: bottom.saturating_sub(top),
        };
        if part.size.bytes() as u64 <= most {
            return (part.size.bytes() > 0).then_some(part);
        }
        factor = factor.map(|pixels| pixels + 1);
    }
}

/// A part of an image, and that part as an image to draw.
pub(super) type Shown = (Part, Arc<Image>);

impl Compiler<'_> {
    /// `part` of `encoded`, element `node`'s, or one that holds it. The one that
    /// the last use of it at this reduction draws serves again where it holds
    /// this part. Where it does not, this use takes the whole, for the next
    /// ones, unless that passes [`paint::max_image`]. O(1) expected.
    fn part_of(&mut self, node: usize, encoded: &Arc<Encoded>, mut part: Part) -> Shown {
        let key = (node, part.factor);
        if let Some((held, image)) = self.images.get(&key) {
            if held.holds(&part) {
                return (*held, image.clone());
            }
            let whole = Part::reduced(encoded.size(), part.factor);
            if whole.size.bytes() as u64 <= paint::max_image(self.size) {
                part = whole;
            }
        }
        let image = Arc::new(Image::encoded(encoded.clone(), part));
        self.images.insert(key, (part, image.clone()));
        (part, image)
    }

    /// Draws image `node`, `own`. O(1) expected, and as for [`part_shown`].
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
        let Some(encoded) = &own.encoded else {
            return Ok(None);
        };
        let Some([x, y, w, h]) = own.rect(state.viewport) else {
            return Ok(None);
        };
        let size = encoded.size();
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
        let (shape, bounds) = self.rectangle(rect, &state.transform)?;
        let Some(bounds) = bounds else {
            return Ok(None);
        };
        let placed = multiply(&state.transform, &fit);
        // The device pixels that show it, those that its edges only touch
        // too, whose centres lie up to a pixel outside.
        let [x0, y0, x1, y1] = bounds;
        let mut shown = [x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0];
        if let Some([x0, y0, x1, y1]) = self.area {
            let [left, top, right, bottom] = shown;
            shown = [left.max(x0), top.max(y0), right.min(x1), bottom.min(y1)];
        }
        let Some(part) = part_shown(size, &placed, shown, paint::max_image(self.size)) else {
            self.cut = true;
            return Ok(Some(bounds));
        };
        let (part, image) = self.part_of(node, encoded, part);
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
                let size = self.encoded.as_ref()?.size();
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
