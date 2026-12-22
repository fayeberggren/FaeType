//! `COLR`: colour glyphs, versions 0 and 1 (OpenType 1.9, COLR).
//!
//! Version 0 maps a base glyph to a slice of layer records, each a glyph
//! and a palette entry. Version 1 maps a base glyph, through its
//! `BaseGlyphList`, to the root of a graph of paint tables, whose
//! `PaintColrLayers` tables take slices of the `LayerList`; its `ClipList`
//! gives clip boxes to ranges of base glyphs. [`Colr::paint`] decodes one
//! paint table at a time, its variable fields moved by their deltas: a
//! field's delta-set index is `varIndexBase` plus its place among the
//! table's variable fields, mapped through the table's `DeltaSetIndexMap`
//! (the last entry past its end) or else taken as outer and inner index
//! directly, and none for a `varIndexBase` of 0xFFFFFFFF, for an index
//! that would pass 0xFFFFFFFF, or without an item variation store. A
//! delta adds to an F2DOT14 or Fixed field's raw integer. The transform
//! formats resolve to their matrices, angles in counter-clockwise
//! degrees, 180° per 1,0.
//!
//! Every offset is checked against the table, so a malformed paint fails
//! its own decode. Following links, cycle detection, and limits belong to
//! the renderer ([`crate::color`]).

use super::var::{Store, map_index};
use super::{Error, Reader, Result, TRUNCATED, from, slice, u16_at, u32_at};

/// A colour reference: a palette entry, 0xFFFF for the text's colour, and
/// an alpha that multiplies the entry's, unclamped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorIndex {
    pub palette_index: u16,
    pub alpha: f32,
}

/// The palette entry index of the text's foreground colour.
pub const FOREGROUND: u16 = 0xFFFF;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorStop {
    pub offset: f32,
    pub color: ColorIndex,
}

/// A colour line: its raw extend value (0 pad, 1 repeat, 2 reflect) and
/// its stops in the order given.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorLine {
    pub extend: u8,
    pub stops: Vec<ColorStop>,
}

/// A decoded paint table. Children are offsets from the table's start;
/// transforms are 2 × 3 matrices, `[xx, yx, xy, yy, dx, dy]`.
#[derive(Clone, Debug, PartialEq)]
pub enum Paint {
    /// Format 1: `count` layers of the `LayerList` from `first`.
    Layers { first: u32, count: u8 },
    /// Formats 2 and 3.
    Solid(ColorIndex),
    /// Formats 4 and 5.
    Linear {
        line: ColorLine,
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
    },
    /// Formats 6 and 7.
    Radial {
        line: ColorLine,
        c0: [f32; 2],
        r0: f32,
        c1: [f32; 2],
        r1: f32,
    },
    /// Formats 8 and 9, angles in degrees.
    Sweep {
        line: ColorLine,
        center: [f32; 2],
        start: f32,
        end: f32,
    },
    /// Format 10.
    Glyph { glyph: u16, paint: usize },
    /// Format 11.
    ColrGlyph { glyph: u16 },
    /// Formats 12 to 31.
    Transform { paint: usize, matrix: [f64; 6] },
    /// Format 32, its raw mode.
    Composite {
        source: usize,
        mode: u8,
        backdrop: usize,
    },
}

/// The table's header, its arrays and lists checked to fit.
#[derive(Clone, Copy, Debug)]
pub struct Colr<'a> {
    data: &'a [u8],
    base_records: &'a [u8],
    layer_records: &'a [u8],
    /// BaseGlyphList's offset and record count.
    base_list: Option<(usize, u32)>,
    layer_list: Option<(usize, u32)>,
    clip_list: Option<(usize, u32)>,
    map: Option<&'a [u8]>,
    store: Option<Store<'a>>,
}

impl<'a> Colr<'a> {
    /// The table; one whose version 0 arrays, lists, map, or store do not
    /// fit it is rejected. A ClipList of an unknown format reads as
    /// absent. O(1).
    pub fn new(data: &'a [u8]) -> Result<Colr<'a>> {
        let mut reader = Reader::new(data);
        let version = reader.u16()?;
        let base_count = usize::from(reader.u16()?);
        let base_at = reader.u32()? as usize;
        let layers_at = reader.u32()? as usize;
        let layer_count = usize::from(reader.u16()?);
        let base_records = if base_count == 0 {
            &[][..]
        } else {
            slice(data, base_at, 6 * base_count)?
        };
        let layer_records = if layer_count == 0 {
            &[][..]
        } else {
            slice(data, layers_at, 4 * layer_count)?
        };
        let mut colr = Colr {
            data,
            base_records,
            layer_records,
            base_list: None,
            layer_list: None,
            clip_list: None,
            map: None,
            store: None,
        };
        if version == 0 {
            return Ok(colr);
        }
        let list = |at: usize, size: usize| -> Result<Option<(usize, u32)>> {
            if at == 0 {
                return Ok(None);
            }
            let count = u32_at(data, at)?;
            slice(data, at + 4, size * count as usize)?;
            Ok(Some((at, count)))
        };
        colr.base_list = list(reader.u32()? as usize, 6)?;
        colr.layer_list = list(reader.u32()? as usize, 4)?;
        let clip_at = reader.u32()? as usize;
        if clip_at != 0 && data.get(clip_at) == Some(&1) {
            colr.clip_list = list(clip_at + 1, 7)?.map(|(at, count)| (at - 1, count));
        }
        let map_at = reader.u32()? as usize;
        let store_at = reader.u32()? as usize;
        if store_at != 0 {
            colr.store = Some(Store::new(from(data, store_at)?)?);
            if map_at != 0 {
                colr.map = Some(from(data, map_at)?);
            }
        }
        Ok(colr)
    }

    /// The item variation store, whose region scalars at an instance the
    /// readers below take.
    pub fn store(&self) -> Option<Store<'a>> {
        self.store
    }

    /// Version 0's first layer record and count of `glyph`, `None` when it
    /// has none. O(log n) for n base glyph records.
    pub fn layers(&self, glyph: u16) -> Option<(u16, u16)> {
        let index = search(
            self.base_records,
            6,
            |record| u16_at(record, 0).unwrap_or(0),
            glyph,
        )?;
        let record = &self.base_records[6 * index..6 * index + 6];
        Some((u16_at(record, 2).ok()?, u16_at(record, 4).ok()?))
    }

    /// Version 0's layer record `index`: its glyph and palette entry.
    /// O(1).
    pub fn layer_record(&self, index: usize) -> Result<(u16, u16)> {
        let record = slice(self.layer_records, 4 * index, 4)?;
        Ok((u16_at(record, 0)?, u16_at(record, 2)?))
    }

    /// The offset of the root paint of `glyph` in the BaseGlyphList,
    /// `None` when it has none. O(log n) for n records.
    pub fn base_paint(&self, glyph: u16) -> Option<usize> {
        let (at, count) = self.base_list?;
        let records = slice(self.data, at + 4, 6 * count as usize).ok()?;
        let index = search(records, 6, |record| u16_at(record, 0).unwrap_or(0), glyph)?;
        let offset = u32_at(records, 6 * index + 2).ok()? as usize;
        at.checked_add(offset)
    }

    /// The paint offset of LayerList entry `index`. O(1).
    pub fn layer(&self, index: u32) -> Result<usize> {
        let (at, count) = self.layer_list.ok_or(Error::Malformed("no LayerList"))?;
        if index >= count {
            return Err(Error::Malformed("layer past the LayerList"));
        }
        let offset = u32_at(self.data, at + 4 + 4 * index as usize)? as usize;
        at.checked_add(offset).ok_or(TRUNCATED)
    }

    /// The clip box of `glyph`, `[x_min, y_min, x_max, y_max]` in font
    /// units, a variable one moved by its deltas under the store's region
    /// `scalars` and rounded outward; `None` when it has none or its box
    /// is malformed. O(log c + k) for c clip records and its delta sets' k
    /// regions.
    pub fn clip_box(&self, glyph: u16, scalars: &[f32]) -> Option<[f32; 4]> {
        let (at, count) = self.clip_list?;
        let records = slice(self.data, at + 5, 7 * count as usize).ok()?;
        // The last range starting at or before the glyph.
        let n = count as usize;
        let start = |i: usize| u16_at(records, 7 * i).unwrap_or(u16::MAX);
        let (mut low, mut high) = (0, n);
        while low < high {
            let middle = (low + high) / 2;
            if start(middle) <= glyph {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        let index = low.checked_sub(1)?;
        let record = &records[7 * index..7 * index + 7];
        if u16_at(record, 2).ok()? < glyph {
            return None;
        }
        let offset = Reader::at(record, 4).ok()?.u24().ok()? as usize;
        let mut reader = Reader::at(self.data, at.checked_add(offset)?).ok()?;
        let format = reader.u8().ok()?;
        let mut values = [0.0f32; 4];
        for value in &mut values {
            *value = f32::from(reader.i16().ok()?);
        }
        match format {
            1 => Some(values),
            2 => {
                let base = reader.u32().ok()?;
                for (k, value) in values.iter_mut().enumerate() {
                    *value += self.delta(scalars, base, k as u32);
                }
                Some([
                    values[0].floor(),
                    values[1].floor(),
                    values[2].ceil(),
                    values[3].ceil(),
                ])
            }
            _ => None,
        }
    }

    /// The delta of variable field `k` of a table whose `varIndexBase` is
    /// `base`, under the store's region `scalars`. O(r) for the delta
    /// set's r regions, at most [`Store::max_regions`].
    pub fn delta(&self, scalars: &[f32], base: u32, k: u32) -> f32 {
        let Some(store) = &self.store else {
            return 0.0;
        };
        if scalars.is_empty() || base == u32::MAX {
            return 0.0;
        }
        let Some(index) = base.checked_add(k) else {
            return 0.0;
        };
        let index = match self.map {
            Some(map) => map_index(map, index),
            None => index,
        };
        store.delta(index, scalars)
    }

    /// The variable fields the paint table at `offset` reads deltas for:
    /// a variable format's own, two per stop of a variable colour line,
    /// and none for a non-variable format; each costs at most
    /// [`Store::max_regions`] when it varies. O(1).
    pub fn variable_fields(&self, offset: usize) -> Result<usize> {
        let format = Reader::at(self.data, offset)?.u8()?;
        let stops = || -> Result<usize> {
            let line = offset + Reader::at(self.data, offset + 1)?.u24()? as usize;
            Ok(2 * usize::from(Reader::at(self.data, line + 1)?.u16()?))
        };
        Ok(match format {
            3 | 21 | 25 => 1,
            15 | 17 | 29 => 2,
            23 | 27 => 3,
            19 | 31 => 4,
            13 => 6,
            5 | 7 => 6 + stops()?,
            9 => 4 + stops()?,
            _ => 0,
        })
    }

    /// The paint table at `offset`, under the store's region `scalars`.
    /// O(s × (k + 1)) for the s stops of its colour line and k regions per
    /// delta, 0 when nothing varies; O(k + 1) without a colour line.
    pub fn paint(&self, offset: usize, scalars: &[f32]) -> Result<Paint> {
        let mut r = Reader::at(self.data, offset)?;
        let format = r.u8()?;
        let variable =
            format != 1 && format != 10 && format != 11 && format != 32 && format % 2 == 1;
        // The varIndexBase after the table's fixed fields, read on demand.
        let base = |size: usize| -> Result<u32> {
            if variable {
                Reader::at(self.data, offset + size)?.u32()
            } else {
                Ok(u32::MAX)
            }
        };
        // A subtable's offset, which must not be null.
        let child = |at: u32| -> Result<usize> {
            if at == 0 {
                return Err(Error::Malformed("null offset"));
            }
            Ok(offset + at as usize)
        };
        let fword = |r: &mut Reader, base: u32, k: u32| -> Result<f32> {
            Ok(f32::from(r.i16()?) + self.delta(scalars, base, k))
        };
        let ufword = |r: &mut Reader, base: u32, k: u32| -> Result<f32> {
            Ok(f32::from(r.u16()?) + self.delta(scalars, base, k))
        };
        let f2dot14 = |r: &mut Reader, base: u32, k: u32| -> Result<f32> {
            Ok((f32::from(r.i16()?) + self.delta(scalars, base, k)) / 16384.0)
        };
        Ok(match format {
            1 => {
                let count = r.u8()?;
                let first = r.u32()?;
                Paint::Layers { first, count }
            }
            2 | 3 => {
                let base = base(5)?;
                let palette_index = r.u16()?;
                let alpha = f2dot14(&mut r, base, 0)?;
                Paint::Solid(ColorIndex {
                    palette_index,
                    alpha,
                })
            }
            4 | 5 => {
                let base = base(16)?;
                let line = self.color_line(child(r.u24()?)?, format == 5, scalars)?;
                let mut v = [0.0; 6];
                for (k, value) in v.iter_mut().enumerate() {
                    *value = fword(&mut r, base, k as u32)?;
                }
                Paint::Linear {
                    line,
                    p0: [v[0], v[1]],
                    p1: [v[2], v[3]],
                    p2: [v[4], v[5]],
                }
            }
            6 | 7 => {
                let base = base(16)?;
                let line = self.color_line(child(r.u24()?)?, format == 7, scalars)?;
                let c0 = [fword(&mut r, base, 0)?, fword(&mut r, base, 1)?];
                let r0 = ufword(&mut r, base, 2)?;
                let c1 = [fword(&mut r, base, 3)?, fword(&mut r, base, 4)?];
                let r1 = ufword(&mut r, base, 5)?;
                Paint::Radial {
                    line,
                    c0,
                    r0,
                    c1,
                    r1,
                }
            }
            8 | 9 => {
                let base = base(12)?;
                let line = self.color_line(child(r.u24()?)?, format == 9, scalars)?;
                let center = [fword(&mut r, base, 0)?, fword(&mut r, base, 1)?];
                let start = (f2dot14(&mut r, base, 2)? + 1.0) * 180.0;
                let end = (f2dot14(&mut r, base, 3)? + 1.0) * 180.0;
                Paint::Sweep {
                    line,
                    center,
                    start,
                    end,
                }
            }
            10 => {
                let paint = child(r.u24()?)?;
                Paint::Glyph {
                    glyph: r.u16()?,
                    paint,
                }
            }
            11 => Paint::ColrGlyph { glyph: r.u16()? },
            12 | 13 => {
                let paint = child(r.u24()?)?;
                let at = child(r.u24()?)?;
                let mut affine = Reader::at(self.data, at)?;
                let base = if format == 13 {
                    Reader::at(self.data, at + 24)?.u32()?
                } else {
                    u32::MAX
                };
                let mut m = [0.0; 6];
                for (k, value) in m.iter_mut().enumerate() {
                    let raw = f64::from(affine.i32()?);
                    *value = (raw + f64::from(self.delta(scalars, base, k as u32))) / 65536.0;
                }
                Paint::Transform { paint, matrix: m }
            }
            14..=31 => {
                let paint = child(r.u24()?)?;
                let size = match format {
                    14 | 15 | 16 | 17 | 28 | 29 => 8,
                    18 | 19 | 30 | 31 => 12,
                    20 | 21 | 24 | 25 => 6,
                    _ => 10,
                };
                let base = base(size)?;
                let mut k = 0;
                let mut next = |r: &mut Reader, fixed: bool| -> Result<f64> {
                    let value = if fixed {
                        f2dot14(r, base, k)?
                    } else {
                        fword(r, base, k)?
                    };
                    k += 1;
                    Ok(f64::from(value))
                };
                let matrix = match format {
                    14 | 15 => {
                        let (dx, dy) = (next(&mut r, false)?, next(&mut r, false)?);
                        [1.0, 0.0, 0.0, 1.0, dx, dy]
                    }
                    16..=23 => {
                        let uniform = format >= 20;
                        let sx = next(&mut r, true)?;
                        let sy = if uniform { sx } else { next(&mut r, true)? };
                        let center = matches!(format, 18 | 19 | 22 | 23);
                        let c = if center {
                            [next(&mut r, false)?, next(&mut r, false)?]
                        } else {
                            [0.0, 0.0]
                        };
                        around([sx, 0.0, 0.0, sy, 0.0, 0.0], c)
                    }
                    24..=27 => {
                        let angle = (next(&mut r, true)? * 180.0).to_radians();
                        let c = if format >= 26 {
                            [next(&mut r, false)?, next(&mut r, false)?]
                        } else {
                            [0.0, 0.0]
                        };
                        let (sin, cos) = angle.sin_cos();
                        around([cos, sin, -sin, cos, 0.0, 0.0], c)
                    }
                    _ => {
                        let x = (next(&mut r, true)? * 180.0).to_radians();
                        let y = (next(&mut r, true)? * 180.0).to_radians();
                        let c = if format >= 30 {
                            [next(&mut r, false)?, next(&mut r, false)?]
                        } else {
                            [0.0, 0.0]
                        };
                        around([1.0, y.tan(), -x.tan(), 1.0, 0.0, 0.0], c)
                    }
                };
                Paint::Transform { paint, matrix }
            }
            32 => {
                let source = child(r.u24()?)?;
                let mode = r.u8()?;
                let backdrop = child(r.u24()?)?;
                Paint::Composite {
                    source,
                    mode,
                    backdrop,
                }
            }
            _ => return Err(Error::Unsupported("paint format")),
        })
    }

    /// The colour line at `offset`, variable when `variable`. O(s × (k + 1))
    /// for s stops and their delta sets' k regions.
    fn color_line(&self, offset: usize, variable: bool, scalars: &[f32]) -> Result<ColorLine> {
        let mut r = Reader::at(self.data, offset)?;
        let extend = r.u8()?;
        let count = usize::from(r.u16()?);
        let size = if variable { 10 } else { 6 };
        let mut stops = Reader::new(slice(self.data, offset + 3, size * count)?);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let offset = stops.i16()?;
            let palette_index = stops.u16()?;
            let alpha = stops.i16()?;
            let base = if variable { stops.u32()? } else { u32::MAX };
            out.push(ColorStop {
                offset: (f32::from(offset) + self.delta(scalars, base, 0)) / 16384.0,
                color: ColorIndex {
                    palette_index,
                    alpha: (f32::from(alpha) + self.delta(scalars, base, 1)) / 16384.0,
                },
            });
        }
        Ok(ColorLine { extend, stops: out })
    }
}

/// `m` about `center`: translate the centre to the origin, apply `m`,
/// translate back. O(1).
fn around(m: [f64; 6], [cx, cy]: [f64; 2]) -> [f64; 6] {
    [
        m[0],
        m[1],
        m[2],
        m[3],
        cx - (m[0] * cx + m[2] * cy),
        cy - (m[1] * cx + m[3] * cy),
    ]
}

/// The index of the record of `records`, `size` bytes each and sorted by
/// `key`, whose key is `glyph`. O(log n) for n records.
fn search(records: &[u8], size: usize, key: impl Fn(&[u8]) -> u16, glyph: u16) -> Option<usize> {
    let n = records.len() / size;
    let (mut low, mut high) = (0, n);
    while low < high {
        let middle = (low + high) / 2;
        match key(&records[size * middle..]).cmp(&glyph) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => return Some(middle),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// The item variation store of one axis, whose one region peaks at
    /// 1,0, and whose 40 delta sets move by 10 × their inner index.
    fn store() -> Vec<u8> {
        let mut s = Bytes::default();
        s.u16(1).u32(12).u16(1).u32(22);
        s.u16(1).u16(1).i16(0).i16(0x4000).i16(0x4000);
        s.u16(40).u16(1).u16(1).u16(0);
        for inner in 0..40 {
            s.i16(10 * inner);
        }
        s.0
    }

    /// A delta-set index map sending index i to inner index i + 1, for i
    /// below 32.
    fn map() -> Vec<u8> {
        let mut m = Bytes::default();
        m.u8(0).u8(0x1F).u16(32);
        for i in 0..32 {
            m.u16(i + 1);
        }
        m.0
    }

    /// The delta of variation index `index` through the map at 1,0.
    fn delta(index: u32) -> f32 {
        10.0 * (index.min(31) + 1) as f32
    }

    /// A version 1 table holding `paints` after its header, its map and
    /// store when `variable`, and a ClipList of `clips`; with each paint's
    /// offset.
    fn table(
        paints: &[Vec<u8>],
        clips: &[(u16, u16, Vec<u8>)],
        variable: bool,
    ) -> (Vec<u8>, Vec<usize>) {
        let mut t = Bytes::default();
        t.bytes(&[0; 34]);
        let (map_at, store_at) = if variable {
            let map_at = t.len();
            t.bytes(&map());
            let store_at = t.len();
            t.bytes(&store());
            (map_at, store_at)
        } else {
            (0, 0)
        };
        let clip_at = t.len();
        if !clips.is_empty() {
            t.u8(1).u32(clips.len() as u32);
            let mut boxes = 5 + 7 * clips.len();
            for (start, end, data) in clips {
                t.u16(*start).u16(*end).u24(boxes as u32);
                boxes += data.len();
            }
            for (_, _, data) in clips {
                t.bytes(data);
            }
        }
        let mut offsets = Vec::new();
        for paint in paints {
            offsets.push(t.len());
            t.bytes(paint);
        }
        let mut h = Bytes::default();
        h.u16(1).u16(0).u32(0).u32(0).u16(0).u32(0).u32(0);
        h.u32(if clips.is_empty() { 0 } else { clip_at as u32 });
        h.u32(map_at as u32).u32(store_at as u32);
        t.0[..34].copy_from_slice(&h.0);
        (t.0, offsets)
    }

    fn bytes(build: impl FnOnce(&mut Bytes)) -> Vec<u8> {
        let mut b = Bytes::default();
        build(&mut b);
        b.0
    }

    /// A reflected colour line of two stops, variable with bases 20 and
    /// 21.
    fn line(b: &mut Bytes, variable: bool) {
        b.u8(2).u16(2);
        for (index, (offset, palette)) in [(0x1000i16, 4u16), (0x3000, 5)].into_iter().enumerate() {
            b.i16(offset).u16(palette).i16(0x2000);
            if variable {
                b.u32(20 + index as u32);
            }
        }
    }

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9)
    }

    fn matrix(paint: Paint) -> [f64; 6] {
        match paint {
            Paint::Transform { matrix, .. } => matrix,
            other => panic!("not a transform: {other:?}"),
        }
    }

    #[test]
    fn decodes_every_paint_format() {
        let solid = |b: &mut Bytes| {
            b.u8(2).u16(0).i16(0x4000);
        };
        let paints = vec![
            bytes(|b| {
                b.u8(1).u8(3).u32(7);
            }),
            bytes(|b| {
                b.u8(2).u16(3).i16(0x2000);
            }),
            bytes(|b| {
                b.u8(4).u24(16);
                for v in [1, 2, 3, 4, 5, 6] {
                    b.i16(v);
                }
                line(b, false);
            }),
            bytes(|b| {
                b.u8(6).u24(16).i16(1).i16(2).u16(3).i16(4).i16(5).u16(6);
                line(b, false);
            }),
            bytes(|b| {
                b.u8(8).u24(12).i16(10).i16(20).i16(-0x4000).i16(0x2000);
                line(b, false);
            }),
            bytes(|b| {
                b.u8(10).u24(6).u16(9);
                solid(b);
            }),
            bytes(|b| {
                b.u8(11).u16(12);
            }),
            bytes(|b| {
                b.u8(12).u24(7).u24(12);
                solid(b);
                for v in [0x10000, 0x8000, -0x8000, 0x20000, 0x30000, -0x10000] {
                    b.i32(v);
                }
            }),
            bytes(|b| {
                b.u8(14).u24(8).i16(-3).i16(4);
            }),
            bytes(|b| {
                b.u8(16).u24(8).i16(0x2000).i16(-0x4000);
            }),
            bytes(|b| {
                b.u8(18).u24(12).i16(-0x8000).i16(0x4000).i16(10).i16(20);
            }),
            bytes(|b| {
                b.u8(20).u24(6).i16(0x6000);
            }),
            bytes(|b| {
                b.u8(22).u24(10).i16(0x2000).i16(10).i16(20);
            }),
            bytes(|b| {
                b.u8(24).u24(6).i16(0x2000);
            }),
            bytes(|b| {
                b.u8(26).u24(10).i16(0x2000).i16(10).i16(20);
            }),
            bytes(|b| {
                b.u8(28).u24(8).i16(0x1000).i16(-0x1000);
            }),
            bytes(|b| {
                b.u8(30).u24(12).i16(0x1000).i16(0).i16(10).i16(20);
            }),
            bytes(|b| {
                b.u8(32).u24(8).u8(23).u24(13);
                solid(b);
                solid(b);
            }),
        ];
        let (data, at) = table(&paints, &[], false);
        let colr = Colr::new(&data).unwrap();
        let paint = |i: usize| colr.paint(at[i], &[]).unwrap();
        // No format here varies.
        for &offset in &at {
            assert_eq!(colr.variable_fields(offset), Ok(0));
        }
        let stop = |offset, palette_index| ColorStop {
            offset,
            color: ColorIndex {
                palette_index,
                alpha: 0.5,
            },
        };
        let two_stops = ColorLine {
            extend: 2,
            stops: vec![stop(0.25, 4), stop(0.75, 5)],
        };
        assert_eq!(paint(0), Paint::Layers { first: 7, count: 3 });
        assert_eq!(
            paint(1),
            Paint::Solid(ColorIndex {
                palette_index: 3,
                alpha: 0.5
            })
        );
        assert_eq!(
            paint(2),
            Paint::Linear {
                line: two_stops.clone(),
                p0: [1.0, 2.0],
                p1: [3.0, 4.0],
                p2: [5.0, 6.0]
            }
        );
        assert_eq!(
            paint(3),
            Paint::Radial {
                line: two_stops.clone(),
                c0: [1.0, 2.0],
                r0: 3.0,
                c1: [4.0, 5.0],
                r1: 6.0
            }
        );
        // Biased angles: −1,0 is 0°, 0,5 is 270°.
        assert_eq!(
            paint(4),
            Paint::Sweep {
                line: two_stops,
                center: [10.0, 20.0],
                start: 0.0,
                end: 270.0
            }
        );
        assert_eq!(
            paint(5),
            Paint::Glyph {
                glyph: 9,
                paint: at[5] + 6
            }
        );
        assert_eq!(paint(6), Paint::ColrGlyph { glyph: 12 });
        assert_eq!(
            paint(7),
            Paint::Transform {
                paint: at[7] + 7,
                matrix: [1.0, 0.5, -0.5, 2.0, 3.0, -1.0]
            }
        );
        assert_eq!(matrix(paint(8)), [1.0, 0.0, 0.0, 1.0, -3.0, 4.0]);
        assert_eq!(matrix(paint(9)), [0.5, 0.0, 0.0, -1.0, 0.0, 0.0]);
        // Scale (−2, 1) about (10, 20): x ↦ −2x + 30.
        assert_eq!(matrix(paint(10)), [-2.0, 0.0, 0.0, 1.0, 30.0, 0.0]);
        assert_eq!(matrix(paint(11)), [1.5, 0.0, 0.0, 1.5, 0.0, 0.0]);
        assert_eq!(matrix(paint(12)), [0.5, 0.0, 0.0, 0.5, 5.0, 10.0]);
        // 90° counter-clockwise, about the origin and about (10, 20).
        let m = matrix(paint(13));
        assert!(close(&m, &[0.0, 1.0, -1.0, 0.0, 0.0, 0.0]), "{m:?}");
        let m = matrix(paint(14));
        assert!(close(&m, &[0.0, 1.0, -1.0, 0.0, 30.0, 10.0]), "{m:?}");
        // Skews of 45° in x and −45° in y: xy = −tan 45°, yx = tan −45°.
        let m = matrix(paint(15));
        assert!(close(&m, &[1.0, -1.0, -1.0, 1.0, 0.0, 0.0]), "{m:?}");
        // An x skew of 45° about (10, 20): x ↦ x − y + 20.
        let m = matrix(paint(16));
        assert!(close(&m, &[1.0, 0.0, -1.0, 1.0, 20.0, 0.0]), "{m:?}");
        assert_eq!(
            paint(17),
            Paint::Composite {
                source: at[17] + 8,
                mode: 23,
                backdrop: at[17] + 13
            }
        );
    }

    #[test]
    fn variable_paints_add_their_deltas_through_the_map() {
        let s = [1.0f32];
        let solid = |b: &mut Bytes| {
            b.u8(2).u16(0).i16(0x4000);
        };
        let paints = vec![
            bytes(|b| {
                b.u8(3).u16(3).i16(0x2000).u32(0);
            }),
            bytes(|b| {
                b.u8(5).u24(20);
                for v in [1, 2, 3, 4, 5, 6] {
                    b.i16(v);
                }
                b.u32(2);
                line(b, true);
            }),
            bytes(|b| {
                b.u8(7)
                    .u24(20)
                    .i16(1)
                    .i16(2)
                    .u16(3)
                    .i16(4)
                    .i16(5)
                    .u16(6)
                    .u32(2);
                line(b, true);
            }),
            bytes(|b| {
                b.u8(9).u24(16).i16(10).i16(20).i16(0).i16(0).u32(8);
                line(b, true);
            }),
            bytes(|b| {
                b.u8(13).u24(7).u24(12);
                solid(b);
                for v in [0x10000, 0, 0, 0x10000, 0, 0] {
                    b.i32(v);
                }
                b.u32(1);
            }),
            bytes(|b| {
                b.u8(15).u24(12).i16(0).i16(0).u32(0);
                solid(b);
            }),
            bytes(|b| {
                b.u8(19)
                    .u24(16)
                    .i16(0x4000)
                    .i16(0x4000)
                    .i16(0)
                    .i16(0)
                    .u32(4);
                solid(b);
            }),
            bytes(|b| {
                b.u8(23).u24(14).i16(0x4000).i16(0).i16(0).u32(4);
                solid(b);
            }),
            bytes(|b| {
                b.u8(27).u24(14).i16(0).i16(0).i16(0).u32(4);
                solid(b);
            }),
            bytes(|b| {
                b.u8(31).u24(16).i16(0).i16(0).i16(0).i16(0).u32(4);
                solid(b);
            }),
            // No variation, and indices up to 0xFFFFFFFF and past it.
            bytes(|b| {
                b.u8(15).u24(12).i16(1).i16(2).u32(u32::MAX);
                solid(b);
            }),
            bytes(|b| {
                b.u8(19)
                    .u24(16)
                    .i16(0x4000)
                    .i16(0x4000)
                    .i16(0)
                    .i16(0)
                    .u32(u32::MAX - 2);
                solid(b);
            }),
        ];
        let clips = [
            (
                1,
                1,
                bytes(|b| {
                    b.u8(2).i16(0).i16(0).i16(100).i16(100).u32(0);
                }),
            ),
            (
                3,
                5,
                bytes(|b| {
                    b.u8(1).i16(-5).i16(-6).i16(7).i16(8);
                }),
            ),
        ];
        let (data, at) = table(&paints, &clips, true);
        let colr = Colr::new(&data).unwrap();
        let paint = |i: usize| colr.paint(at[i], &s).unwrap();
        // Each format's own fields, and two per stop of the two-stop
        // variable colour lines.
        let fields: Vec<usize> = at
            .iter()
            .map(|&a| colr.variable_fields(a).unwrap())
            .collect();
        assert_eq!(fields, [1, 6 + 4, 6 + 4, 4 + 4, 6, 2, 4, 3, 3, 4, 2, 4]);
        assert_eq!(colr.store().map(|store| store.max_regions()), Some(1));
        let d = delta;
        assert_eq!(
            paint(0),
            Paint::Solid(ColorIndex {
                palette_index: 3,
                alpha: (8192.0 + d(0)) / 16384.0
            })
        );
        let stops = |line: &ColorLine| -> Vec<(f32, f32)> {
            line.stops
                .iter()
                .map(|s| (s.offset, s.color.alpha))
                .collect()
        };
        let varied_stops = vec![
            ((4096.0 + d(20)) / 16384.0, (8192.0 + d(21)) / 16384.0),
            ((12288.0 + d(21)) / 16384.0, (8192.0 + d(22)) / 16384.0),
        ];
        let fields = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .enumerate()
            .map(|(k, v)| v + d(2 + k as u32))
            .collect::<Vec<f32>>();
        let Paint::Linear { line, p0, p1, p2 } = paint(1) else {
            panic!("not a linear gradient")
        };
        assert_eq!([p0, p1, p2].concat(), fields);
        assert_eq!(stops(&line), varied_stops);
        let Paint::Radial { c0, r0, c1, r1, .. } = paint(2) else {
            panic!("not a radial gradient")
        };
        assert_eq!(vec![c0[0], c0[1], r0, c1[0], c1[1], r1], fields);
        let Paint::Sweep {
            center, start, end, ..
        } = paint(3)
        else {
            panic!("not a sweep gradient")
        };
        assert_eq!(center, [10.0 + d(8), 20.0 + d(9)]);
        assert_eq!(start, (d(10) / 16384.0 + 1.0) * 180.0);
        assert_eq!(end, (d(11) / 16384.0 + 1.0) * 180.0);
        let fixed = |k: u32| f64::from(d(k)) / 65536.0;
        assert_eq!(
            matrix(paint(4)),
            [
                1.0 + fixed(1),
                fixed(2),
                fixed(3),
                1.0 + fixed(4),
                fixed(5),
                fixed(6)
            ]
        );
        assert_eq!(
            matrix(paint(5)),
            [1.0, 0.0, 0.0, 1.0, f64::from(d(0)), f64::from(d(1))]
        );
        let scale = |k: u32| f64::from(1.0 + d(k) / 16384.0);
        let (cx, cy) = (f64::from(d(6)), f64::from(d(7)));
        let m = matrix(paint(6));
        let want = [
            scale(4),
            0.0,
            0.0,
            scale(5),
            cx - scale(4) * cx,
            cy - scale(5) * cy,
        ];
        assert!(close(&m, &want), "{m:?}");
        let (cx, cy) = (f64::from(d(5)), f64::from(d(6)));
        let m = matrix(paint(7));
        let want = [
            scale(4),
            0.0,
            0.0,
            scale(4),
            cx - scale(4) * cx,
            cy - scale(4) * cy,
        ];
        assert!(close(&m, &want), "{m:?}");
        let angle = |k: u32| (f64::from(d(k)) / 16384.0 * 180.0).to_radians();
        let m = matrix(paint(8));
        assert!(close(&m[..2], &[angle(4).cos(), angle(4).sin()]), "{m:?}");
        let m = matrix(paint(9));
        assert!(close(&m[1..3], &[angle(5).tan(), -angle(4).tan()]), "{m:?}");
        assert_eq!(matrix(paint(10)), [1.0, 0.0, 0.0, 1.0, 1.0, 2.0]);
        // Indices past the map's end take its last entry; the fourth field
        // of base 0xFFFFFFFD would pass 0xFFFFFFFF and does not vary.
        let (k, c) = (scale(31), f64::from(d(31)));
        let m = matrix(paint(11));
        assert!(close(&m, &[k, 0.0, 0.0, k, c - k * c, 0.0]), "{m:?}");
        // At the default, nothing varies.
        assert_eq!(
            colr.paint(at[0], &[]).unwrap(),
            Paint::Solid(ColorIndex {
                palette_index: 3,
                alpha: 0.5
            })
        );
        // Clip boxes: a variable one rounded outward, a range, and none.
        assert_eq!(
            colr.clip_box(1, &s),
            Some([d(0), d(1), 100.0 + d(2), 100.0 + d(3)])
        );
        assert_eq!(colr.clip_box(1, &[0.25]), Some([2.0, 5.0, 108.0, 110.0]));
        assert_eq!(colr.clip_box(0, &s), None);
        assert_eq!(colr.clip_box(2, &s), None);
        for glyph in 3..=5 {
            assert_eq!(colr.clip_box(glyph, &s), Some([-5.0, -6.0, 7.0, 8.0]));
        }
        assert_eq!(colr.clip_box(6, &s), None);
    }

    #[test]
    fn finds_base_glyphs_and_layers_in_both_versions() {
        let mut t = Bytes::default();
        t.u16(1).u16(2).u32(34).u32(46).u16(3);
        t.u32(58).u32(74).u32(0).u32(0).u32(0);
        // Version 0: glyphs 4 and 9, then three layer records.
        t.u16(4).u16(0).u16(2).u16(9).u16(2).u16(1);
        t.u16(1).u16(0).u16(2).u16(1).u16(3).u16(0xFFFF);
        // BaseGlyphList at 58: glyphs 2 and 9, their paints at 86 and 91.
        t.u32(2).u16(2).u32(28).u16(9).u32(33);
        // LayerList at 74: two layers.
        t.u32(2).u32(12).u32(17);
        t.u8(11).u16(1).u16(0);
        t.u8(11).u16(2);
        let data = t.0;
        assert_eq!(data.len(), 94);
        let colr = Colr::new(&data).unwrap();
        assert_eq!(colr.layers(4), Some((0, 2)));
        assert_eq!(colr.layers(9), Some((2, 1)));
        assert_eq!(colr.layers(5), None);
        assert_eq!(colr.layer_record(2), Ok((3, 0xFFFF)));
        assert!(colr.layer_record(3).is_err());
        assert_eq!(colr.base_paint(2), Some(86));
        assert_eq!(colr.base_paint(9), Some(91));
        assert_eq!(colr.base_paint(4), None);
        assert_eq!(colr.layer(0), Ok(86));
        assert_eq!(colr.layer(1), Ok(91));
        assert!(colr.layer(2).is_err());
        assert_eq!(colr.paint(86, &[]), Ok(Paint::ColrGlyph { glyph: 1 }));
        assert_eq!(colr.paint(91, &[]), Ok(Paint::ColrGlyph { glyph: 2 }));
    }

    #[test]
    fn malformed_tables_and_paints_fail() {
        let (data, at) = table(
            &[
                bytes(|b| {
                    b.u8(10).u24(0).u16(1);
                }),
                bytes(|b| {
                    b.u8(33).u24(0);
                }),
                bytes(|b| {
                    b.u8(4).u24(16);
                    for v in [1, 2, 3, 4, 5, 6] {
                        b.i16(v);
                    }
                    b.u8(0).u16(9);
                }),
                bytes(|b| {
                    b.u8(32).u24(8).u8(1);
                }),
            ],
            &[],
            false,
        );
        let colr = Colr::new(&data).unwrap();
        assert_eq!(colr.paint(at[0], &[]), Err(Error::Malformed("null offset")));
        assert_eq!(
            colr.paint(at[1], &[]),
            Err(Error::Unsupported("paint format"))
        );
        assert_eq!(colr.paint(at[2], &[]), Err(TRUNCATED));
        assert_eq!(colr.paint(at[3], &[]), Err(TRUNCATED));
        assert_eq!(colr.paint(data.len(), &[]), Err(TRUNCATED));
        // Headers whose arrays or lists pass the end.
        let mut bad = data.clone();
        bad[2..4].copy_from_slice(&100u16.to_be_bytes());
        bad[4..8].copy_from_slice(&34u32.to_be_bytes());
        assert!(Colr::new(&bad).is_err());
        let mut bad = data.clone();
        bad[14..18].copy_from_slice(&34u32.to_be_bytes());
        bad[34..38].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(Colr::new(&bad).is_err());
        assert!(Colr::new(&data[..30]).is_err());
        // A version 0 header alone is a table.
        let mut v0 = Bytes::default();
        v0.u16(0).u16(0).u32(0).u32(0).u16(0);
        assert!(Colr::new(&v0.0).is_ok());
    }
}
