//! SVG's basic data types: numbers, lengths and their units, number
//! lists, transform lists, `viewBox`, and `preserveAspectRatio` (SVG 2,
//! "Basic Data Types" and "Coordinate Systems, Transformations and
//! Units").
//!
//! Numbers follow CSS: a sign, digits with an optional fraction, and an
//! optional exponent, which needs a digit after its `e`, so `1em` is one
//! with a unit; a trailing decimal point is accepted, as SVG 2 allows user
//! agents to. A length is a number and an ASCII case-insensitive unit:
//! user units, `px`, `pt`, `pc`, `mm`, `cm`, `in`, `%`, `em` at 16 px, and
//! `ex` at half an em.

use crate::paint::{Affine, IDENTITY, multiply};

/// A reader of an attribute value's bytes.
pub(super) struct Cursor<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(text: &'a str) -> Cursor<'a> {
        Cursor {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    pub fn at_end(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    pub fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Skips whitespace. O(w).
    pub fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r' | b'\x0c')) {
            self.pos += 1;
        }
    }

    /// Skips whitespace with at most one comma in it. O(w).
    pub fn skip_comma(&mut self) {
        self.skip_space();
        if self.peek() == Some(b',') {
            self.pos += 1;
            self.skip_space();
        }
    }

    /// Reads the digits from `at` on onto the end of the whole number `value`,
    /// which wraps, and gives where they end. O(d) for d digits.
    #[inline(always)]
    fn digits(&self, mut at: usize, value: &mut i64) -> usize {
        while let Some(&b) = self.bytes.get(at)
            && b.wrapping_sub(b'0') <= 9
        {
            *value = value.wrapping_mul(10).wrapping_add((b - b'0').into());
            at += 1;
        }
        at
    }

    /// Reads a number, `None` leaving the position when there is none.
    /// O(l) for l bytes.
    #[inline(always)]
    pub fn number(&mut self) -> Option<f64> {
        let byte = |at: usize| self.bytes.get(at).copied().unwrap_or_default();
        let signed = |at: usize| at + usize::from(matches!(byte(at), b'+' | b'-'));
        let start = self.pos;
        let first = signed(start);
        let mut value = 0;
        let mut end = self.digits(first, &mut value);
        let (mut digits, mut places) = (end - first, 0);
        if byte(end) == b'.' {
            let point = end + 1;
            end = self.digits(point, &mut value);
            places = end - point;
            digits += places;
        }
        if digits == 0 {
            return None;
        }
        self.pos = end;
        if matches!(byte(end), b'e' | b'E') {
            let exponent = signed(end + 1);
            let past = self.digits(exponent, &mut value);
            self.pos = if past > exponent { past } else { end };
        }
        if digits < POWERS.len() && self.pos == end {
            // The quotient of two whole numbers below 2⁵³ rounds once.
            let value = value as f64 / POWERS[places];
            return Some(if byte(start) == b'-' { -value } else { value });
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        text.parse().ok().filter(|value: &f64| value.is_finite())
    }

    /// Reads a length: a number and its unit. O(l).
    pub fn length(&mut self) -> Option<Length> {
        let value = self.number()?;
        let (unit, bytes) = match self.bytes[self.pos..] {
            [b'%', ..] => (Unit::Percent, 1),
            [a, b, ..] => match &[a, b].map(|b| b.to_ascii_lowercase()) {
                b"px" => (Unit::Px, 2),
                b"pt" => (Unit::Pt, 2),
                b"pc" => (Unit::Pc, 2),
                b"mm" => (Unit::Mm, 2),
                b"cm" => (Unit::Cm, 2),
                b"in" => (Unit::In, 2),
                b"em" => (Unit::Em, 2),
                b"ex" => (Unit::Ex, 2),
                _ => (Unit::None, 0),
            },
            _ => (Unit::None, 0),
        };
        self.pos += bytes;
        Some(Length { value, unit })
    }
}

/// The powers of ten from 0 to 15.
const POWERS: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

/// A whole value that is one number, surrounded by whitespace at most.
/// O(l).
pub(super) fn number(text: &str) -> Option<f64> {
    let mut cursor = Cursor::new(text);
    cursor.skip_space();
    let value = cursor.number()?;
    cursor.skip_space();
    cursor.at_end().then_some(value)
}

/// A whole value that is one length. O(l).
pub(super) fn length(text: &str) -> Option<Length> {
    let mut cursor = Cursor::new(text);
    cursor.skip_space();
    let value = cursor.length()?;
    cursor.skip_space();
    cursor.at_end().then_some(value)
}

/// A number or a percentage as a proportion, clamped to 0 to 1. O(l).
pub(super) fn proportion(text: &str) -> Option<f32> {
    let length = length(text)?;
    let v = match length.unit {
        Unit::None => length.value,
        Unit::Percent => length.value / 100.0,
        _ => return None,
    };
    Some(v.clamp(0.0, 1.0) as f32)
}

/// A list of numbers separated by whitespace and commas, `None` when an
/// item is not one. O(l).
pub(super) fn numbers(text: &str) -> Option<Vec<f64>> {
    let mut cursor = Cursor::new(text);
    let mut out = Vec::new();
    cursor.skip_space();
    while !cursor.at_end() {
        out.push(cursor.number()?);
        cursor.skip_comma();
    }
    Some(out)
}

/// A list of lengths separated by whitespace and commas. O(l).
pub(super) fn lengths(text: &str) -> Option<Vec<Length>> {
    let mut cursor = Cursor::new(text);
    let mut out = Vec::new();
    cursor.skip_space();
    while !cursor.at_end() {
        out.push(cursor.length()?);
        cursor.skip_comma();
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unit {
    None,
    Px,
    Pt,
    Pc,
    Mm,
    Cm,
    In,
    Em,
    Ex,
    Percent,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Length {
    pub value: f64,
    pub unit: Unit,
}

/// The axis a percentage refers to: the viewport's width, its height, or
/// its normalised diagonal √((w² + h²) / 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Axis {
    X,
    Y,
    Other,
}

/// The em size: 16 px, the design's default font size.
pub(super) const EM: f64 = 16.0;

impl Length {
    pub const ZERO: Length = Length {
        value: 0.0,
        unit: Unit::None,
    };

    pub fn user(value: f64) -> Length {
        Length {
            value,
            unit: Unit::None,
        }
    }

    pub fn percent(value: f64) -> Length {
        Length {
            value,
            unit: Unit::Percent,
        }
    }

    /// The length in user units, a percentage of `viewport` along `axis`.
    /// O(1).
    pub fn resolve(&self, axis: Axis, viewport: [f64; 2]) -> f64 {
        let v = self.value;
        match self.unit {
            Unit::None | Unit::Px => v,
            Unit::Pt => v * 4.0 / 3.0,
            Unit::Pc => v * 16.0,
            Unit::Mm => v * 96.0 / 25.4,
            Unit::Cm => v * 96.0 / 2.54,
            Unit::In => v * 96.0,
            Unit::Em => v * EM,
            Unit::Ex => v * EM / 2.0,
            Unit::Percent => {
                let base = match axis {
                    Axis::X => viewport[0],
                    Axis::Y => viewport[1],
                    Axis::Other => {
                        ((viewport[0] * viewport[0] + viewport[1] * viewport[1]) / 2.0).sqrt()
                    }
                };
                v / 100.0 * base
            }
        }
    }

    /// The length as a fraction of an object bounding box, as
    /// `objectBoundingBox` units read it: a percentage over 100, and
    /// anything else as a plain number. O(1).
    pub fn fraction(&self) -> f64 {
        match self.unit {
            Unit::Percent => self.value / 100.0,
            _ => self.resolve(Axis::Other, [0.0, 0.0]),
        }
    }
}

/// A `transform` list, `None` when it is malformed. O(l).
pub(super) fn transform(text: &str) -> Option<Affine> {
    let mut cursor = Cursor::new(text);
    let mut out = IDENTITY;
    cursor.skip_space();
    while !cursor.at_end() {
        let start = cursor.pos;
        while cursor.peek().is_some_and(|b| b.is_ascii_alphabetic()) {
            cursor.pos += 1;
        }
        let name = &cursor.bytes[start..cursor.pos];
        cursor.skip_space();
        if cursor.peek() != Some(b'(') {
            return None;
        }
        cursor.pos += 1;
        let mut args = [0.0; 6];
        let mut count = 0;
        cursor.skip_space();
        while cursor.peek() != Some(b')') {
            if count == 6 {
                return None;
            }
            args[count] = cursor.number()?;
            count += 1;
            cursor.skip_comma();
        }
        cursor.pos += 1;
        let a = &args[..count];
        let m = match (name, count) {
            (b"matrix", 6) => [a[0], a[1], a[2], a[3], a[4], a[5]],
            (b"translate", 1) => [1.0, 0.0, 0.0, 1.0, a[0], 0.0],
            (b"translate", 2) => [1.0, 0.0, 0.0, 1.0, a[0], a[1]],
            (b"scale", 1) => [a[0], 0.0, 0.0, a[0], 0.0, 0.0],
            (b"scale", 2) => [a[0], 0.0, 0.0, a[1], 0.0, 0.0],
            (b"rotate", 1 | 3) => {
                let (s, c) = a[0].to_radians().sin_cos();
                let rotation = [c, s, -s, c, 0.0, 0.0];
                if count == 3 {
                    let (x, y) = (a[1], a[2]);
                    let to = [1.0, 0.0, 0.0, 1.0, x, y];
                    let back = [1.0, 0.0, 0.0, 1.0, -x, -y];
                    multiply(&multiply(&to, &rotation), &back)
                } else {
                    rotation
                }
            }
            (b"skewX", 1) => [1.0, 0.0, a[0].to_radians().tan(), 1.0, 0.0, 0.0],
            (b"skewY", 1) => [1.0, a[0].to_radians().tan(), 0.0, 1.0, 0.0, 0.0],
            _ => return None,
        };
        out = multiply(&out, &m);
        cursor.skip_comma();
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// A `viewBox`: x, y, width, and height, `None` when malformed or when
/// the width or height is negative. O(l).
pub(super) fn view_box(text: &str) -> Option<[f64; 4]> {
    let mut cursor = Cursor::new(text);
    cursor.skip_space();
    let mut sides = [0.0; 4];
    for side in &mut sides {
        *side = cursor.number()?;
        cursor.skip_comma();
    }
    (cursor.at_end() && sides[2] >= 0.0 && sides[3] >= 0.0).then_some(sides)
}

/// Where a `viewBox` aligns along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Align {
    Min,
    Mid,
    Max,
}

/// A `preserveAspectRatio`: the alignment, `None` for `none`, and
/// whether it slices rather than meets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AspectRatio {
    pub align: Option<(Align, Align)>,
    pub slice: bool,
}

impl Default for AspectRatio {
    /// `xMidYMid meet`.
    fn default() -> AspectRatio {
        AspectRatio {
            align: Some((Align::Mid, Align::Mid)),
            slice: false,
        }
    }
}

/// A `preserveAspectRatio` value, `None` when malformed. O(l).
pub(super) fn aspect_ratio(text: &str) -> Option<AspectRatio> {
    let mut words = text.split_ascii_whitespace();
    let mut word = words.next()?;
    if word == "defer" {
        word = words.next()?;
    }
    let align = match word {
        "none" => None,
        name if name.len() == 8 && name.is_ascii() => {
            let axis = |part: &str| match part {
                "Min" => Some(Align::Min),
                "Mid" => Some(Align::Mid),
                "Max" => Some(Align::Max),
                _ => None,
            };
            let (x, y) = (&name[..4], &name[4..]);
            Some((
                x.strip_prefix('x').and_then(axis)?,
                y.strip_prefix('Y').and_then(axis)?,
            ))
        }
        _ => return None,
    };
    let slice = match words.next() {
        None | Some("meet") => false,
        Some("slice") => true,
        Some(_) => return None,
    };
    words
        .next()
        .is_none()
        .then_some(AspectRatio { align, slice })
}

/// The transform that maps `view_box` into the viewport `[x, y, width,
/// height]` under `ratio`, SVG 2's "equivalent transform of an SVG
/// viewport"; `None` for an empty view box. O(1).
pub(super) fn fit(view_box: [f64; 4], ratio: AspectRatio, viewport: [f64; 4]) -> Option<Affine> {
    let [vx, vy, vw, vh] = view_box;
    let [ex, ey, ew, eh] = viewport;
    if !(vw > 0.0 && vh > 0.0) {
        return None;
    }
    let (mut sx, mut sy) = (ew / vw, eh / vh);
    if ratio.align.is_some() {
        let s = if ratio.slice { sx.max(sy) } else { sx.min(sy) };
        sx = s;
        sy = s;
    }
    let mut tx = ex - vx * sx;
    let mut ty = ey - vy * sy;
    if let Some((ax, ay)) = ratio.align {
        let shift = |align: Align, room: f64| match align {
            Align::Min => 0.0,
            Align::Mid => room / 2.0,
            Align::Max => room,
        };
        tx += shift(ax, ew - vw * sx);
        ty += shift(ay, eh - vh * sy);
    }
    let m = [sx, 0.0, 0.0, sy, tx, ty];
    m.iter().all(|v| v.is_finite()).then_some(m)
}
