//! COLR glyphs against references, from the data `tools/fetch-data.sh`
//! writes into `target/data/`.
//!
//! **Paint graphs.** Every colour glyph of googlefonts/color-fonts'
//! COLRv1 test fonts (static and variable, each with and without a
//! ClipList), and of the variable ones at each axis's extremes, drawn at
//! 40 px per em with the pen a quarter and a half pixel off the grid,
//! must match an `f64` evaluation of the COLR chapter's rendering
//! algorithm written out here: glyph outlines' coverage as the path
//! renderer defines it, computed exactly (each cell's signed area, its
//! magnitude clamped to 1, in 1/4 px cells for an outline the renderer
//! supersamples), the colour line, gradient, and boundedness rules, and
//! the compositing and blending formulas of Compositing and Blending
//! Level 1 in linear light.
//! A pixel matches when, decoded to linear light, each channel lies
//! within half a step of its 8-bit encoding plus 3/255 of the evaluation
//! at its centre or nudged 1/64 px either way, so a pixel on a gradient's
//! discontinuity may take either side; pixels around the picture must
//! evaluate to transparent; a glyph the evaluation finds unbounded
//! without a clip box must draw nothing, and one abandoned for a picture
//! past 4.096 px a side must reach past it.
//!
//! **Variations.** At each axis extreme, the variable font's glyphs must
//! draw as those of HarfBuzz's static instance there do
//! (`tools/colr-instances.lua`), within 6/255 per channel, but for at most
//! 0,5 % of a glyph's pixels, where the instance's rounding of values to
//! whole units moves an edge or a gradient's stop. Where HarfBuzz cannot
//! instance an extreme into a font that draws alike because a rotation
//! passes ±360°, instances at the axis values where each rotated glyph has
//! turned whole turns back stand in for it: `stand-ins.txt` names, for each
//! glyph, the instance it is compared with at the extreme, and each such
//! instance is compared at its own location too. Failing that, the halfway
//! location is compared instead, and nothing where that fails too.
//!
//! **Decoding-work cap.** Every colour glyph of Noto Color Emoji's COLRv1
//! build, of googlefonts/color-fonts' noto, noto_flags, and twemoji
//! builds in glyf, CFF, and CFF2, and of the test fonts and HarfBuzz's
//! BitcountInk.H.ttf at each axis's extremes and at [`places::INSIDE`]
//! places inside the design space, compiled at each of [`CAP_SIZES`] px
//! per em, must spend at most [`MAX_DECODE_WORK`], or the picture's limit
//! at the size ([`paint::max_work`]) when that is smaller, /
//! [`CAP_MARGIN`], so the cap keeps that margin over real colour fonts. It
//! prints its own count and the heaviest glyph at each size.
//!
//! **Picture work.** The same glyphs, and every SVG glyph of HarfBuzz's
//! SVG-in-OpenType test fonts ([`SVG_FONTS`]), drawn at each of
//! [`PICTURE_SIZES`] px per em, must take at most [`paint::max_work`] of
//! the size / [`PICTURE_MARGIN`] in all, compilation, surface, and
//! drawing counted as drawing counts them ([`paint::work`]), up to
//! 1.024 px, and at most [`color::drain`], what each picture lets out of
//! its face's strain, at 2.048 px; at 4.096 px, where the heaviest may pass
//! the limit, they are printed only. A picture abandoned for its memory or
//! size is counted apart, as unmeasured. It prints its own count and the
//! least margin at each size.
//!
//! **Fill work.** Every fill and clip of the same glyphs, at each of
//! [`FILL_SIZES`] px per em, counted within its picture, must take at
//! most [`paint::max_fill_work`] of the size / [`FILL_MARGIN`], so the
//! paint pipeline's fill limit keeps that margin; a glyph whose picture
//! passes 4.096 px a side draws no picture and is passed over. It prints
//! its own count and the least margin at each size.
//!
//! **Atlas.** Every colour glyph of Noto Color Emoji's COLRv1 and CBDT
//! builds, drawn through a `GlyphCache` at 20 px per em with the pen a
//! quarter pixel right of and half a pixel below the grid, must be given
//! to upload in a new entry of a colour page with the pixels and origin of
//! its direct render, a bitmap at the whole pixel nearest its position,
//! and be found in that entry in the next frame. The first [`LARGE`] of
//! them at 300 px per em must be given as images with their direct
//! renders' pixels and origins, and the next frame must be given the very
//! same images, kept beside the atlas rather than rendered again.
//!
//! A suite whose data is absent prints "not run".

mod common;
#[path = "common/places.rs"]
mod places;

use std::borrow::Cow;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use faetype::atlas::{Drawn, GlyphCache, GlyphStyle, Kind, MAX_ENTRY};
use faetype::bitmap::EmbeddedBitmap;
use faetype::color::colr::MAX_DECODE_WORK;
use faetype::color::{self, ColorPicture, Rendered, Style};
use faetype::face::{Face, FaceInstance, Scratch};
use faetype::flatten::Polygons;
use faetype::image::color::{srgb_decode, srgb_encode};
use faetype::paint;
use faetype::tables::Tag;
use faetype::tables::colr::{self, ColorIndex, ColorLine, Colr, Paint};
use faetype::tables::cpal::Cpal;

use common::number;

const SIZE: f32 = 40.0;
const PHASE: [f32; 2] = [0.25, 0.5];
/// A foreground colour the test fonts' foreground glyphs take.
const FOREGROUND: [f32; 4] = [0.2, 0.6, 0.9, 0.8];
const STYLE: Style = Style {
    size: SIZE,
    phase: PHASE,
    palette: 0,
    foreground: FOREGROUND,
};
/// The margin around a picture whose pixels must evaluate to transparent.
const MARGIN: i32 = 2;
/// The evaluation's tolerance, on 0 to 1, besides 8-bit encoding.
const EPSILON: f64 = 3.0 / 255.0;

const FONTS: [&str; 4] = [
    "test_glyphs-glyf_colr_1.ttf",
    "test_glyphs-glyf_colr_1_no_cliplist.ttf",
    "test_glyphs-glyf_colr_1_variable.ttf",
    "test_glyphs-glyf_colr_1_variable_no_cliplist.ttf",
];

#[derive(Default)]
struct Report {
    passed: usize,
    failed: Vec<String>,
}

impl Report {
    fn check(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.passed += 1,
            Err(failure) => self.failed.push(failure),
        }
    }
}

fn open(path: &Path) -> Option<Arc<Face>> {
    let data = fs::read(path).ok()?;
    Face::parse(Cow::Owned(data), 0).ok().map(Arc::new)
}

/// Each pixel's evaluations at the positions of [`NUDGES`], premultiplied
/// linear RGBA.
type Samples = Vec<[[f64; 4]; NUDGES.len()]>;

/// The sample positions within a pixel: its centre and 1/64 px off it.
const NUDGES: [[f64; 2]; 5] = [
    [0.5, 0.5],
    [0.5 + 1.0 / 64.0, 0.5],
    [0.5 - 1.0 / 64.0, 0.5],
    [0.5, 0.5 + 1.0 / 64.0],
    [0.5, 0.5 - 1.0 / 64.0],
];

type Affine = [f64; 6];

fn apply(m: &Affine, [x, y]: [f64; 2]) -> [f64; 2] {
    [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
}

fn multiply(m: &Affine, n: &Affine) -> Affine {
    [
        m[0] * n[0] + m[2] * n[1],
        m[1] * n[0] + m[3] * n[1],
        m[0] * n[2] + m[2] * n[3],
        m[1] * n[2] + m[3] * n[3],
        m[0] * n[4] + m[2] * n[5] + m[4],
        m[1] * n[4] + m[3] * n[5] + m[5],
    ]
}

fn invert(m: &Affine) -> Option<Affine> {
    let det = m[0] * m[3] - m[1] * m[2];
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let (a, b, c, d) = (m[3] / det, -m[1] / det, -m[2] / det, m[0] / det);
    Some([a, b, c, d, -(a * m[4] + c * m[5]), -(b * m[4] + d * m[5])])
}

/// The path renderer's coverage of `polygons`, in 24.8 device pixels, of
/// each pixel of the `width` × `height` area at (`x0`, `y0`), evaluated
/// exactly: each cell's signed area, its magnitude clamped to 1, in cells
/// of 1/4 px averaged per pixel when `supersample`. The signed areas sum
/// by bands at every cell row, vertex, and crossing, within which edges
/// keep their order and each span between neighbours is a trapezoid
/// weighted by its winding. O(e² + b × e log e + c) for e edges, b
/// bands, and c cells.
fn coverage(
    polygons: &Polygons,
    x0: i32,
    y0: i32,
    width: usize,
    height: usize,
    supersample: bool,
) -> Vec<f64> {
    let f = if supersample { 4 } else { 1 };
    let (cells, rows) = (width * f, height * f);
    let mut edges = Vec::new();
    for contour in polygons.contours() {
        for (i, &a) in contour.iter().enumerate() {
            let b = contour[(i + 1) % contour.len()];
            let p = |q: [i32; 2]| {
                [
                    (f64::from(q[0]) / 256.0 - f64::from(x0)) * f as f64,
                    (f64::from(q[1]) / 256.0 - f64::from(y0)) * f as f64,
                ]
            };
            let (a, b) = (p(a), p(b));
            if a[1] != b[1] {
                edges.push((a, b, if b[1] > a[1] { 1.0 } else { -1.0 }));
            }
        }
    }
    let mut ys: Vec<f64> = (0..=rows).map(|y| y as f64).collect();
    for (a, b, _) in &edges {
        ys.extend([a[1], b[1]]);
    }
    for (i, (a, b, _)) in edges.iter().enumerate() {
        for (c, d, _) in &edges[i + 1..] {
            let (r, s) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
            let den = r[0] * s[1] - r[1] * s[0];
            if den == 0.0 {
                continue;
            }
            let t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den;
            let u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                ys.push(a[1] + t * r[1]);
            }
        }
    }
    ys.retain(|y| (0.0..=rows as f64).contains(y));
    ys.sort_by(f64::total_cmp);
    ys.dedup();
    let x_at = |a: [f64; 2], b: [f64; 2], y: f64| a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
    // The area left of x within a band of height h right of an edge from
    // x_top to x_bottom.
    let left_of = |top: f64, bottom: f64, h: f64, x: f64| {
        let (low, high) = (top.min(bottom), top.max(bottom));
        if x <= low {
            0.0
        } else if x >= high {
            h * (x - (top + bottom) * 0.5)
        } else {
            (x - low) * (x - low) * h / (2.0 * (high - low))
        }
    };
    let mut signed = vec![0.0; cells * rows];
    let mut active = Vec::new();
    for band in ys.windows(2) {
        let (top, bottom) = (band[0], band[1]);
        if bottom - top < 1e-12 {
            continue;
        }
        let middle = (top + bottom) * 0.5;
        let row = middle.floor() as usize;
        active.clear();
        for &(a, b, dir) in &edges {
            if a[1].min(b[1]) <= middle && middle < a[1].max(b[1]) {
                active.push((x_at(a, b, middle), x_at(a, b, top), x_at(a, b, bottom), dir));
            }
        }
        active.sort_by(|p, q| p.0.total_cmp(&q.0));
        let mut winding = 0.0;
        for pair in active.windows(2) {
            winding += pair[0].3;
            if winding == 0.0 {
                continue;
            }
            let (l, r) = (pair[0], pair[1]);
            let h = bottom - top;
            let within = |x: f64| left_of(l.1, l.2, h, x) - left_of(r.1, r.2, h, x);
            let first = l.1.min(l.2).floor().max(0.0) as usize;
            let last = (r.1.max(r.2).ceil().max(0.0) as usize).min(cells);
            for column in first..last {
                let x = column as f64;
                signed[row * cells + column] += winding * (within(x + 1.0) - within(x));
            }
        }
    }
    let mut out = vec![0.0; width * height];
    for (index, value) in signed.iter().enumerate() {
        let (row, column) = (index / cells, index % cells);
        out[(row / f) * width + column / f] += value.abs().min(1.0) / (f * f) as f64;
    }
    out
}

// Compositing and Blending Level 1 in f64, straight colours in,
// premultiplied out.

fn lum(c: [f64; 3]) -> f64 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn clip_color(mut c: [f64; 3]) -> [f64; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        c = c.map(|v| l + (v - l) * l / (l - n));
    }
    if x > 1.0 {
        c = c.map(|v| l + (v - l) * (1.0 - l) / (x - l));
    }
    c
}

fn set_lum(c: [f64; 3], l: f64) -> [f64; 3] {
    let d = l - lum(c);
    clip_color(c.map(|v| v + d))
}

fn sat(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    let mut i = [0, 1, 2];
    i.sort_by(|&a, &b| c[a].total_cmp(&c[b]));
    let mut out = [0.0; 3];
    if c[i[2]] > c[i[0]] {
        out[i[1]] = (c[i[1]] - c[i[0]]) * s / (c[i[2]] - c[i[0]]);
        out[i[2]] = s;
    }
    out
}

/// The CompositeMode `mode` of source `s` onto backdrop `b`,
/// premultiplied.
fn composite(mode: u8, s: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let (sa, ba) = (s[3], b[3]);
    let fractions = match mode {
        0 => Some((0.0, 0.0)),
        1 => Some((1.0, 0.0)),
        2 => Some((0.0, 1.0)),
        3 => Some((1.0, 1.0 - sa)),
        4 => Some((1.0 - ba, 1.0)),
        5 => Some((ba, 0.0)),
        6 => Some((0.0, sa)),
        7 => Some((1.0 - ba, 0.0)),
        8 => Some((0.0, 1.0 - sa)),
        9 => Some((ba, 1.0 - sa)),
        10 => Some((1.0 - ba, sa)),
        11 => Some((1.0 - ba, 1.0 - sa)),
        12 => Some((1.0, 1.0)),
        13..=27 => None,
        _ => Some((0.0, 0.0)),
    };
    if let Some((fa, fb)) = fractions {
        let out: [f64; 4] = std::array::from_fn(|i| s[i] * fa + b[i] * fb);
        return out.map(|v| v.min(1.0));
    }
    let straight = |c: [f64; 4]| -> [f64; 3] {
        if c[3] > 0.0 {
            [c[0] / c[3], c[1] / c[3], c[2] / c[3]]
        } else {
            [0.0; 3]
        }
    };
    let (cs, cb) = (straight(s), straight(b));
    let hard = |b: f64, s: f64| {
        if s <= 0.5 {
            b * 2.0 * s
        } else {
            let s = 2.0 * s - 1.0;
            b + s - b * s
        }
    };
    let separable =
        |f: &dyn Fn(f64, f64) -> f64| -> [f64; 3] { std::array::from_fn(|i| f(cb[i], cs[i])) };
    let mixed = match mode {
        13 => separable(&|b, s| b + s - b * s),
        14 => separable(&|b, s| hard(s, b)),
        15 => separable(&|b: f64, s: f64| b.min(s)),
        16 => separable(&|b: f64, s: f64| b.max(s)),
        17 => separable(&|b, s| {
            if b == 0.0 {
                0.0
            } else if s >= 1.0 {
                1.0
            } else {
                (b / (1.0 - s)).min(1.0)
            }
        }),
        18 => separable(&|b, s| {
            if b >= 1.0 {
                1.0
            } else if s == 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - b) / s).min(1.0)
            }
        }),
        19 => separable(&hard),
        20 => separable(&|b: f64, s| {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 {
                    ((16.0 * b - 12.0) * b + 4.0) * b
                } else {
                    b.sqrt()
                };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }),
        21 => separable(&|b: f64, s: f64| (b - s).abs()),
        22 => separable(&|b, s| b + s - 2.0 * b * s),
        23 => separable(&|b, s| b * s),
        24 => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        25 => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        26 => set_lum(cs, lum(cb)),
        _ => set_lum(cb, lum(cs)),
    }
    .map(|v| v.clamp(0.0, 1.0));
    let both = sa * ba;
    let c = |i: usize| s[i] * (1.0 - ba) + b[i] * (1.0 - sa) + both * mixed[i];
    [c(0), c(1), c(2), sa + ba - both]
}

/// A straight sRGB colour premultiplied in linear light.
fn premultiply(c: [f64; 4]) -> [f64; 4] {
    [
        srgb_decode(c[0]) * c[3],
        srgb_decode(c[1]) * c[3],
        srgb_decode(c[2]) * c[3],
        c[3],
    ]
}

/// The colour at `t` of the colour line of `stops`, each an offset and a
/// straight sRGB colour in the font's order, and of extend value
/// `extend`, premultiplied in linear light; `None` when the line draws
/// nothing. O(s log s) for s stops.
fn line_at(stops: &[(f64, [f64; 4])], extend: u8, t: f64) -> Option<[f64; 4]> {
    let mut sorted: Vec<(f64, [f64; 4])> = stops.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = sorted.len();
    if n == 0 {
        return None;
    }
    if n == 1 {
        return Some(premultiply(sorted[0].1));
    }
    let (min, max) = (sorted[0].0, sorted[n - 1].0);
    if min == max && extend != 0 && extend <= 2 {
        return None;
    }
    let t = if t < min || t > max {
        match extend {
            1 => {
                let length = max - min;
                let k = ((t - min) / length).floor();
                let u = t - k * length;
                // Above the interval, (min, max]; below it, [min, max).
                if t > max && u == min { max } else { u }
            }
            2 => {
                let length = max - min;
                let k = ((t - min) / length).floor();
                let u = t - min - k * length;
                if (k as i64).rem_euclid(2) == 0 {
                    min + u
                } else {
                    max - u
                }
            }
            _ => {
                return Some(premultiply(if t < min {
                    sorted[0].1
                } else {
                    sorted[n - 1].1
                }));
            }
        }
    } else {
        t
    };
    let mut i = 0;
    while i + 1 < n && sorted[i + 1].0 <= t {
        i += 1;
    }
    if i + 1 == n || sorted[i].0 > t {
        return Some(premultiply(sorted[i].1));
    }
    let (a, b) = (sorted[i], sorted[i + 1]);
    let f = (t - a.0) / (b.0 - a.0);
    let (ca, cb) = (premultiply(a.1), premultiply(b.1));
    Some(std::array::from_fn(|k| ca[k] + (cb[k] - ca[k]) * f))
}

/// What a graph may paint, in device pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reach {
    Empty,
    Rect([f64; 4]),
    All,
}

impl Reach {
    fn union(self, other: Reach) -> Reach {
        match (self, other) {
            (Reach::All, _) | (_, Reach::All) => Reach::All,
            (Reach::Empty, r) | (r, Reach::Empty) => r,
            (Reach::Rect(a), Reach::Rect(b)) => Reach::Rect([
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]),
        }
    }

    fn intersect(self, other: Reach) -> Reach {
        match (self, other) {
            (Reach::Empty, _) | (_, Reach::Empty) => Reach::Empty,
            (Reach::All, r) | (r, Reach::All) => r,
            (Reach::Rect(a), Reach::Rect(b)) => {
                let r = [
                    a[0].max(b[0]),
                    a[1].max(b[1]),
                    a[2].min(b[2]),
                    a[3].min(b[3]),
                ];
                if r[2] > r[0] && r[3] > r[1] {
                    Reach::Rect(r)
                } else {
                    Reach::Empty
                }
            }
        }
    }
}

/// One glyph's evaluation over an area.
struct Evaluation<'a> {
    instance: &'a FaceInstance,
    colr: Colr<'a>,
    cpal: Cpal<'a>,
    scalars: Vec<f32>,
    palette: u16,
    x0: i32,
    y0: i32,
    width: usize,
    height: usize,
    scratch: Scratch,
    path: Vec<usize>,
}

impl Evaluation<'_> {
    fn clear(&self) -> Samples {
        vec![[[0.0; 4]; NUDGES.len()]; self.width * self.height]
    }

    fn color(&self, c: ColorIndex) -> [f64; 4] {
        let base = if c.palette_index == colr::FOREGROUND {
            FOREGROUND.map(f64::from)
        } else {
            match self.cpal.color(self.palette, c.palette_index) {
                Some(b) => b.map(|v| f64::from(v) / 255.0),
                None => [0.0; 4],
            }
        };
        [
            base[0],
            base[1],
            base[2],
            base[3] * f64::from(c.alpha).clamp(0.0, 1.0),
        ]
    }

    /// Each pixel's samples of `f`, given device points. O(p) for p
    /// pixels.
    fn shade(&self, f: impl Fn([f64; 2]) -> [f64; 4]) -> Samples {
        let mut out = self.clear();
        for y in 0..self.height {
            for x in 0..self.width {
                for (k, nudge) in NUDGES.iter().enumerate() {
                    let p = [
                        f64::from(self.x0) + x as f64 + nudge[0],
                        f64::from(self.y0) + y as f64 + nudge[1],
                    ];
                    out[y * self.width + x][k] = f(p);
                }
            }
        }
        out
    }

    /// The coverage of `polygons`, supersampled when `supersample`.
    /// O(as for [`coverage`]).
    fn cover(&self, polygons: &Polygons, supersample: bool) -> Vec<f64> {
        coverage(
            polygons,
            self.x0,
            self.y0,
            self.width,
            self.height,
            supersample,
        )
    }

    fn glyph_coverage(&mut self, glyph: u16, m: &Affine) -> Option<Vec<f64>> {
        let mut polygons = Polygons::default();
        let t = m.map(|v| v as f32);
        let info = self
            .instance
            .polygons(glyph, t, &mut self.scratch, &mut polygons)
            .ok()?;
        let supersample = !polygons.points.is_empty() && self.instance.overlap(info, &polygons);
        Some(self.cover(&polygons, supersample))
    }

    fn rectangle_coverage(&self, b: [f32; 4], m: &Affine) -> Vec<f64> {
        let [x0, y0, x1, y1] = b.map(f64::from);
        let unit = |v: f64| (v * 256.0).round() as i32;
        let points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            .map(|p| apply(m, p))
            .map(|p| [unit(p[0]), unit(p[1])]);
        let polygons = Polygons {
            points: points.to_vec(),
            ends: vec![4],
        };
        self.cover(&polygons, false)
    }

    fn scale(image: &mut Samples, coverage: &[f64]) {
        for (pixel, &c) in image.iter_mut().zip(coverage) {
            for sample in pixel.iter_mut() {
                *sample = sample.map(|v| v * c.min(1.0));
            }
        }
    }

    fn stops(&self, line: &ColorLine) -> Vec<(f64, [f64; 4])> {
        line.stops
            .iter()
            .map(|s| (f64::from(s.offset), self.color(s.color)))
            .collect()
    }

    /// The paint at `offset` under `m`: what the COLR algorithm draws.
    /// O(v × p) for v paint tables visited and p pixels, plus the
    /// coverage of each outline.
    fn paint(&mut self, offset: usize, m: Affine) -> Samples {
        if self.path.contains(&offset) {
            return self.clear();
        }
        self.path.push(offset);
        let out = self.paint_table(offset, m);
        self.path.pop();
        out
    }

    fn paint_table(&mut self, offset: usize, m: Affine) -> Samples {
        let Ok(paint) = self.colr.paint(offset, &self.scalars) else {
            return self.clear();
        };
        let none = |_: [f64; 2]| [0.0; 4];
        match paint {
            Paint::Layers { first, count } => {
                let layers: Option<Vec<usize>> = (0..u32::from(count))
                    .map(|i| self.colr.layer(first.checked_add(i)?).ok())
                    .collect();
                let mut out = self.clear();
                for layer in layers.unwrap_or_default() {
                    let top = self.paint(layer, m);
                    for (d, s) in out.iter_mut().zip(top) {
                        for k in 0..NUDGES.len() {
                            d[k] = composite(3, s[k], d[k]);
                        }
                    }
                }
                out
            }
            Paint::Solid(c) => {
                let c = premultiply(self.color(c));
                self.shade(|_| c)
            }
            Paint::Linear { line, p0, p1, p2 } => {
                let stops = self.stops(&line);
                let (p0, p1, p2) = (p0.map(f64::from), p1.map(f64::from), p2.map(f64::from));
                let Some(inverse) = invert(&m) else {
                    return self.shade(none);
                };
                let v = [p1[0] - p0[0], p1[1] - p0[1]];
                let w = [p2[0] - p0[0], p2[1] - p0[1]];
                let cross = v[0] * w[1] - v[1] * w[0];
                if v == [0.0, 0.0]
                    || w == [0.0, 0.0]
                    || cross.abs() < 1e-6 * v[0].hypot(v[1]) * w[0].hypot(w[1])
                {
                    return self.shade(none);
                }
                // p₃ − p₀: v projected onto the normal of w.
                let n = [-w[1], w[0]];
                let k = (v[0] * n[0] + v[1] * n[1]) / (n[0] * n[0] + n[1] * n[1]);
                let d = [n[0] * k, n[1] * k];
                self.shade(|p| {
                    let p = apply(&inverse, p);
                    let t = ((p[0] - p0[0]) * d[0] + (p[1] - p0[1]) * d[1])
                        / (d[0] * d[0] + d[1] * d[1]);
                    line_at(&stops, line.extend, t).unwrap_or([0.0; 4])
                })
            }
            Paint::Radial {
                line,
                c0,
                r0,
                c1,
                r1,
            } => {
                let stops = self.stops(&line);
                let (c0, c1, r0, r1) = (
                    c0.map(f64::from),
                    c1.map(f64::from),
                    f64::from(r0),
                    f64::from(r1),
                );
                let Some(inverse) = invert(&m) else {
                    return self.shade(none);
                };
                if r0 == r1 && (c0 == c1 || r0 <= 0.0) {
                    return self.shade(none);
                }
                self.shade(|p| {
                    let p = apply(&inverse, p);
                    let (cx, cy, dr) = (c1[0] - c0[0], c1[1] - c0[1], r1 - r0);
                    let (px, py) = (p[0] - c0[0], p[1] - c0[1]);
                    let a = cx * cx + cy * cy - dr * dr;
                    let b = -2.0 * (px * cx + py * cy + r0 * dr);
                    let c = px * px + py * py - r0 * r0;
                    let mut roots = Vec::new();
                    if a.abs() < 1e-9 * (cx * cx + cy * cy + dr * dr) {
                        if b != 0.0 {
                            roots.push(-c / b);
                        }
                    } else {
                        let disc = b * b - 4.0 * a * c;
                        if disc >= 0.0 {
                            roots.push((-b + disc.sqrt()) / (2.0 * a));
                            roots.push((-b - disc.sqrt()) / (2.0 * a));
                        }
                    }
                    roots.sort_by(|x, y| y.total_cmp(x));
                    match roots.into_iter().find(|w| r0 + w * dr >= 0.0) {
                        Some(w) => line_at(&stops, line.extend, w).unwrap_or([0.0; 4]),
                        None => [0.0; 4],
                    }
                })
            }
            Paint::Sweep {
                line,
                center,
                start,
                end,
            } => {
                let stops = self.stops(&line);
                let (center, start, end) =
                    (center.map(f64::from), f64::from(start), f64::from(end));
                let Some(inverse) = invert(&m) else {
                    return self.shade(none);
                };
                if start == end && (line.extend == 1 || line.extend == 2) {
                    return self.shade(none);
                }
                self.shade(|p| {
                    let p = apply(&inverse, p);
                    let angle = (p[1] - center[1])
                        .atan2(p[0] - center[0])
                        .to_degrees()
                        .rem_euclid(360.0);
                    let t = if start == end {
                        if angle < start {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        (angle - start) / (end - start)
                    };
                    line_at(&stops, line.extend, t).unwrap_or([0.0; 4])
                })
            }
            Paint::Glyph { glyph, paint } => {
                let Some(coverage) = self.glyph_coverage(glyph, &m) else {
                    return self.clear();
                };
                let mut out = self.paint(paint, m);
                Self::scale(&mut out, &coverage);
                out
            }
            Paint::ColrGlyph { glyph } => match self.colr.base_paint(glyph) {
                None => self.clear(),
                Some(root) => self.glyph(glyph, root, m),
            },
            Paint::Transform { paint, matrix } => self.paint(paint, multiply(&m, &matrix)),
            Paint::Composite {
                source,
                mode,
                backdrop,
            } => {
                let b = self.paint(backdrop, m);
                let s = self.paint(source, m);
                b.iter()
                    .zip(&s)
                    .map(|(b, s)| std::array::from_fn(|k| composite(mode, s[k], b[k])))
                    .collect()
            }
        }
    }

    /// Base glyph `glyph`'s graph from `root`, clipped to its clip box, but
    /// for an upright one around all the graph paints.
    fn glyph(&mut self, glyph: u16, root: usize, m: Affine) -> Samples {
        let mut out = self.paint(root, m);
        if let Some(b) = self.colr.clip_box(glyph, &self.scalars) {
            let (around, upright) = box_reach(b, &m);
            let reach = self.reach(root, m);
            if !upright || reach != reach.intersect(around) {
                let coverage = self.rectangle_coverage(b, &m);
                Self::scale(&mut out, &coverage);
            }
        }
        out
    }

    /// The device pixels the graph at `offset` under `m` may paint, by the
    /// chapter's boundedness rules, an ignored table painting none.
    /// O(v) for v paint tables visited, plus their outlines' loads.
    fn reach(&mut self, offset: usize, m: Affine) -> Reach {
        if self.path.contains(&offset) {
            return Reach::Empty;
        }
        self.path.push(offset);
        let result = match self.colr.paint(offset, &self.scalars) {
            Err(_) => Reach::Empty,
            Ok(Paint::Layers { first, count }) => {
                let layers: Option<Vec<usize>> = (0..u32::from(count))
                    .map(|i| self.colr.layer(first.checked_add(i)?).ok())
                    .collect();
                layers
                    .unwrap_or_default()
                    .into_iter()
                    .fold(Reach::Empty, |r, layer| r.union(self.reach(layer, m)))
            }
            Ok(
                Paint::Solid(_) | Paint::Linear { .. } | Paint::Radial { .. } | Paint::Sweep { .. },
            ) => Reach::All,
            Ok(Paint::Glyph { glyph, paint }) => {
                let mut polygons = Polygons::default();
                let t = m.map(|v| v as f32);
                match self
                    .instance
                    .polygons(glyph, t, &mut self.scratch, &mut polygons)
                {
                    Err(_) => Reach::Empty,
                    Ok(_) => match polygons.bounds() {
                        None => Reach::Empty,
                        Some(b) => Reach::Rect(b.map(|v| f64::from(v) / 256.0))
                            .intersect(self.reach(paint, m)),
                    },
                }
            }
            Ok(Paint::ColrGlyph { glyph }) => match self.colr.base_paint(glyph) {
                None => Reach::Empty,
                Some(root) => self.reach_glyph(glyph, root, m),
            },
            Ok(Paint::Transform { paint, matrix }) => self.reach(paint, multiply(&m, &matrix)),
            Ok(Paint::Composite {
                source,
                mode,
                backdrop,
            }) => {
                let (s, b) = (self.reach(source, m), self.reach(backdrop, m));
                match mode {
                    1 | 7 => s,
                    2 | 8 => b,
                    5 | 6 => s.intersect(b),
                    3 | 4 | 9..=27 => s.union(b),
                    _ => Reach::Empty,
                }
            }
        };
        self.path.pop();
        result
    }

    /// What base glyph `glyph`'s graph from `root` may paint, within its
    /// clip box.
    fn reach_glyph(&mut self, glyph: u16, root: usize, m: Affine) -> Reach {
        let reach = self.reach(root, m);
        match self.colr.clip_box(glyph, &self.scalars) {
            None => reach,
            Some(b) => reach.intersect(box_reach(b, &m).0),
        }
    }

    /// Whether the graph at `offset` is bounded, by the chapter's rules,
    /// an ignored table being bounded. O(v) for v paint tables visited.
    fn bounded(&mut self, offset: usize) -> bool {
        if self.path.contains(&offset) {
            return true;
        }
        self.path.push(offset);
        let result = match self.colr.paint(offset, &self.scalars) {
            Err(_) => true,
            Ok(Paint::Layers { first, count }) => {
                let layers: Option<Vec<usize>> = (0..u32::from(count))
                    .map(|i| self.colr.layer(first.checked_add(i)?).ok())
                    .collect();
                match layers {
                    None => true,
                    Some(layers) => layers.into_iter().all(|layer| self.bounded(layer)),
                }
            }
            Ok(
                Paint::Solid(_) | Paint::Linear { .. } | Paint::Radial { .. } | Paint::Sweep { .. },
            ) => false,
            Ok(Paint::Glyph { .. }) => true,
            Ok(Paint::ColrGlyph { glyph }) => match self.colr.base_paint(glyph) {
                None => true,
                Some(root) => {
                    self.colr.clip_box(glyph, &self.scalars).is_some() || self.bounded(root)
                }
            },
            Ok(Paint::Transform { paint, .. }) => self.bounded(paint),
            Ok(Paint::Composite {
                source,
                mode,
                backdrop,
            }) => {
                let (s, b) = (self.bounded(source), self.bounded(backdrop));
                match mode {
                    1 | 7 => s,
                    2 | 8 => b,
                    5 | 6 => s || b,
                    3 | 4 | 9..=27 => s && b,
                    _ => true,
                }
            }
        };
        self.path.pop();
        result
    }
}

/// The rectangle around the clip box `b` under `m`, its corners on 1/256 px
/// as outlines' points are, and whether the box is that rectangle.
fn box_reach([x0, y0, x1, y1]: [f32; 4], m: &Affine) -> (Reach, bool) {
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        .map(|p| apply(m, p.map(f64::from)).map(|v| (v * 256.0).round() / 256.0));
    let [xs, ys] = [0, 1].map(|axis| {
        let values = corners.map(|p| p[axis]);
        let min = values.into_iter().fold(f64::MAX, f64::min);
        [min, values.into_iter().fold(f64::MIN, f64::max)]
    });
    let upright = corners
        .iter()
        .all(|p| xs.contains(&p[0]) && ys.contains(&p[1]));
    (Reach::Rect([xs[0], ys[0], xs[1], ys[1]]), upright)
}

/// Premultiplied linear RGBA of atlas-encoded bytes.
fn decode(pixel: &[u8]) -> [f64; 4] {
    let c = |v: u8| srgb_decode(f64::from(v) / 255.0);
    [
        c(pixel[0]),
        c(pixel[1]),
        c(pixel[2]),
        f64::from(pixel[3]) / 255.0,
    ]
}

/// Half the step between the 8-bit encodings around linear value `v`.
fn half_step(v: f64) -> f64 {
    let e = srgb_encode(v.clamp(0.0, 1.0)) * 255.0;
    let up = srgb_decode(((e + 0.5).min(255.0)) / 255.0);
    let down = srgb_decode(((e - 0.5).max(0.0)) / 255.0);
    (up - down) / 2.0
}

fn matches(actual: [f64; 4], expected: &[[f64; 4]; NUDGES.len()]) -> bool {
    expected.iter().any(|e| {
        (0..3).all(|k| (actual[k] - e[k]).abs() <= half_step(e[k]) + EPSILON)
            && (actual[3] - e[3]).abs() <= 0.5 / 255.0 + EPSILON
    })
}

/// Checks `glyph` of `instance` against the evaluation. O(as for
/// [`Evaluation::paint`]).
fn check_glyph(instance: &FaceInstance, glyph: u16, label: &str) -> Result<(), String> {
    let face = instance.face();
    let font = face.font();
    let (Some(colr), Some(cpal)) = (
        font.table(Tag::new(b"COLR"))
            .and_then(|t| Colr::new(t).ok()),
        font.table(Tag::new(b"CPAL"))
            .and_then(|t| Cpal::new(t).ok()),
    ) else {
        return Err(format!("{label}: no COLR or CPAL"));
    };
    let scale = f64::from(SIZE) / f64::from(face.units_per_em());
    let m = [
        scale,
        0.0,
        0.0,
        -scale,
        f64::from(PHASE[0]),
        f64::from(PHASE[1]),
    ];
    let scalars = match colr.store() {
        Some(store) if instance.coords().iter().any(|&c| c != 0) => {
            store.scalars(instance.coords())
        }
        _ => Vec::new(),
    };
    let root = colr.base_paint(glyph);
    let v0 = colr.layers(glyph);
    let rendered = match color::render(instance, glyph, &STYLE, &mut Scratch::default()) {
        Ok(rendered) => rendered,
        // A picture past 4.096 px a side is abandoned: the graph must reach
        // that far.
        Err(color::Error::Paint(paint::Error::Size)) => {
            let mut evaluation = Evaluation {
                instance,
                colr,
                cpal,
                scalars,
                palette: 0,
                x0: 0,
                y0: 0,
                width: 0,
                height: 0,
                scratch: Scratch::default(),
                path: Vec::new(),
            };
            let reach = match root {
                Some(root) => evaluation.reach_glyph(glyph, root, m),
                None => Reach::Empty,
            };
            return match reach {
                Reach::Rect(r) if r[2] - r[0] > 4096.0 || r[3] - r[1] > 4096.0 => Ok(()),
                other => Err(format!(
                    "{label} glyph {glyph}: abandoned as oversized, but reaches {other:?}"
                )),
            };
        }
        Err(e) => return Err(format!("{label} glyph {glyph}: {e}")),
    };
    let (x0, y0, width, height) = match &rendered {
        Rendered::Picture(p) => (p.x, p.y, p.picture.width as i32, p.picture.height as i32),
        // A glyph that draws nothing is checked over twice its em.
        _ => (
            -(SIZE as i32),
            -(SIZE as i32) * 3 / 2,
            3 * SIZE as i32,
            3 * SIZE as i32,
        ),
    };
    let mut evaluation = Evaluation {
        instance,
        colr,
        cpal,
        scalars,
        palette: 0,
        x0: x0 - MARGIN,
        y0: y0 - MARGIN,
        width: (width + 2 * MARGIN) as usize,
        height: (height + 2 * MARGIN) as usize,
        scratch: Scratch::default(),
        path: Vec::new(),
    };
    let expected = match (root, v0) {
        (Some(root), _) => {
            let bounded =
                colr.clip_box(glyph, &evaluation.scalars).is_some() || evaluation.bounded(root);
            if !bounded {
                return match rendered {
                    Rendered::Nothing => Ok(()),
                    other => Err(format!(
                        "{label} glyph {glyph}: unbounded, but drew {:?}",
                        kind(&other)
                    )),
                };
            }
            evaluation.glyph(glyph, root, m)
        }
        (None, Some((first, count))) => {
            let mut out = evaluation.clear();
            for index in 0..usize::from(count) {
                let Ok((layer, palette_index)) = colr.layer_record(usize::from(first) + index)
                else {
                    continue;
                };
                let Some(coverage) = evaluation.glyph_coverage(layer, &m) else {
                    continue;
                };
                let c = premultiply(evaluation.color(ColorIndex {
                    palette_index,
                    alpha: 1.0,
                }));
                for (d, &cov) in out.iter_mut().zip(&coverage) {
                    let s = c.map(|v| v * cov.min(1.0));
                    for sample in d.iter_mut() {
                        *sample = composite(3, s, *sample);
                    }
                }
            }
            out
        }
        (None, None) => {
            return match rendered {
                Rendered::Absent => Ok(()),
                other => Err(format!(
                    "{label} glyph {glyph}: no colour glyph, but drew {:?}",
                    kind(&other)
                )),
            };
        }
    };
    let picture = match &rendered {
        Rendered::Picture(p) => Some(p),
        Rendered::Nothing => None,
        // The test fonts hold no bitmaps.
        other => return Err(format!("{label} glyph {glyph}: {}", kind(other))),
    };
    let w = evaluation.width;
    for y in 0..evaluation.height {
        for x in 0..w {
            let (px, py) = (x as i32 - MARGIN, y as i32 - MARGIN);
            let inside = picture.is_some() && (0..width).contains(&px) && (0..height).contains(&py);
            let actual = match picture {
                Some(p) if inside => {
                    let at = 4 * (py as usize * p.picture.width as usize + px as usize);
                    decode(&p.picture.pixels[at..at + 4])
                }
                _ => [0.0; 4],
            };
            let e = &expected[y * w + x];
            if !matches(actual, e) {
                return Err(format!(
                    "{label} glyph {glyph}: pixel ({}, {}) is {actual:.4?}, expected {:.4?}{}",
                    x0 + px,
                    y0 + py,
                    e[0],
                    if inside { "" } else { " outside the picture" }
                ));
            }
        }
    }
    Ok(())
}

fn kind(rendered: &Rendered) -> &'static str {
    match rendered {
        Rendered::Absent => "absent",
        Rendered::Nothing => "nothing",
        Rendered::Picture(_) => "a picture",
        Rendered::Bitmap(_) => "a bitmap",
        Rendered::Notdef => ".notdef",
    }
}

/// Every colour glyph of the test fonts against the evaluation. O(f × l
/// × g) glyph checks for f fonts, l locations, and g glyphs.
fn graphs(data: &Path, report: &mut Report) -> Option<String> {
    let dir = data.join("color-fonts/fonts");
    for name in FONTS {
        let Some(face) = open(&dir.join(name)) else {
            return Some(format!("{name} is missing"));
        };
        let mut locations: Vec<Vec<(Tag, f32)>> = vec![Vec::new()];
        for axis in face.axes() {
            locations.push(vec![(axis.tag, axis.min)]);
            locations.push(vec![(axis.tag, axis.max)]);
        }
        for location in &locations {
            let instance = FaceInstance::new(face.clone(), location);
            let label = match location.first() {
                Some((tag, value)) => {
                    format!("{name} at {}={value}", String::from_utf8_lossy(&tag.0))
                }
                None => name.to_string(),
            };
            for glyph in 0..face.glyph_count {
                report.check(check_glyph(&instance, glyph, &label));
            }
        }
    }
    None
}

/// The colour fonts the cap check compiles, under `target/data/`.
const CAP_FONTS: [&str; 15] = [
    "noto-emoji/fonts/Noto-COLRv1.ttf",
    "color-fonts/fonts/noto-glyf_colr_1.ttf",
    "color-fonts/fonts/noto-cff_colr_1.otf",
    "color-fonts/fonts/noto-cff2_colr_1.otf",
    "color-fonts/fonts/noto_flags-glyf_colr_1.ttf",
    "color-fonts/fonts/noto_flags-cff_colr_1.otf",
    "color-fonts/fonts/noto_flags-cff2_colr_1.otf",
    "color-fonts/fonts/twemoji-glyf_colr_1.ttf",
    "color-fonts/fonts/twemoji-cff_colr_1.otf",
    "color-fonts/fonts/twemoji-cff2_colr_1.otf",
    "color-fonts/fonts/test_glyphs-glyf_colr_1.ttf",
    "color-fonts/fonts/test_glyphs-glyf_colr_1_no_cliplist.ttf",
    "color-fonts/fonts/test_glyphs-glyf_colr_1_variable.ttf",
    "color-fonts/fonts/test_glyphs-glyf_colr_1_variable_no_cliplist.ttf",
    "harfbuzz/test/api/fonts/BitcountInk.H.ttf",
];

/// The sizes the cap check compiles at, in pixels per em, up to the
/// largest a colour picture of one em draws.
const CAP_SIZES: [f32; 4] = [20.0, 256.0, 1024.0, 4096.0];

/// The margin every real colour glyph keeps under [`MAX_DECODE_WORK`], as
/// each margin here the least measured, rounded down: the heaviest, glyph 1 of
/// HarfBuzz's BitcountInk.H.ttf at 4.096 px per em inside its design space,
/// spends 1.073.471.
const CAP_MARGIN: u64 = 15;

/// The sizes the fill check draws at, in pixels per em, 2.048 to 3.584
/// among them as a fill's work grows with the size until its picture
/// passes 4.096 px a side, and the margin every real fill keeps under
/// [`paint::max_fill_work`].
const FILL_SIZES: [f32; 10] = [
    8.0, 16.0, 32.0, 64.0, 256.0, 1024.0, 2048.0, 3072.0, 3584.0, 4096.0,
];
const FILL_MARGIN: u64 = 14;

/// The sizes the picture check draws at, in pixels per em, and the margin
/// every real picture keeps under [`paint::max_work`] up to 1.024 px.
const PICTURE_SIZES: [f32; 8] = [8.0, 16.0, 32.0, 64.0, 256.0, 1024.0, 2048.0, 4096.0];
const PICTURE_MARGIN: u64 = 5;

/// HarfBuzz's SVG-in-OpenType test fonts, under `target/data/`, whose
/// glyphs the picture check draws too.
const SVG_FONTS: [&str; 4] = [
    "harfbuzz/test/api/fonts/chromacheck-svg.ttf",
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/TestSVGgzip.otf",
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/TestSVGmultiGlyphs.otf",
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/TestSVGgradientTransform.otf",
];

/// What the picture check found: its count, the pictures abandoned for
/// their memory or size, and the greatest share of the limit at each of
/// [`PICTURE_SIZES`], in 2⁻²⁰, and where.
#[derive(Default)]
struct Pictures {
    report: Report,
    unmeasured: usize,
    heaviest: Heaviest<{ PICTURE_SIZES.len() }>,
}

/// Every picture of [`colour_instances`] and of [`SVG_FONTS`]' glyphs at
/// each of [`PICTURE_SIZES`] within [`paint::max_work`] /
/// [`PICTURE_MARGIN`] up to 1.024 px and within [`color::drain`] at
/// 2.048 px, counted without drawing, the fonts shared among the CPUs; and
/// the fonts that are missing. O(f × l × g × s × c) for f fonts, l
/// locations, g glyphs, s sizes, and c, a compilation's and its count's
/// cost.
fn pictures(data: &Path) -> (Vec<String>, Pictures) {
    let (mut not_run, mut jobs) = colour_instances(data);
    for name in SVG_FONTS {
        match open(&data.join(name)) {
            Some(face) => jobs.push((name, FaceInstance::new(face, &[]), Vec::new())),
            None => not_run.push(format!("{name} is missing")),
        }
    }
    let next = AtomicUsize::new(0);
    let merged = Mutex::new(Pictures::default());
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut own = Pictures::default();
                let mut scratch = Scratch::default();
                while let Some((name, instance, location)) =
                    jobs.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    for glyph in 0..instance.face().glyph_count {
                        for (k, &size) in PICTURE_SIZES.iter().enumerate() {
                            let style = Style { size, ..STYLE };
                            let work = match color::colr::picture_work(
                                instance,
                                glyph,
                                &style,
                                &mut scratch,
                            ) {
                                Ok(None) => color::svg::picture_work(instance, glyph, &style),
                                drawn => drawn,
                            };
                            let what = || {
                                format!("{name} at {location:?} glyph {glyph} at {}", number(size))
                            };
                            let limit = paint::max_work(size);
                            let enforced = size <= 2048.0;
                            let allowed = if size <= 1024.0 {
                                limit / PICTURE_MARGIN
                            } else {
                                color::drain(size)
                            };
                            match work {
                                Ok(None) => {}
                                Ok(Some(work)) => {
                                    let share =
                                        ((u128::from(work) << 20) / u128::from(limit)) as u64;
                                    let candidate = (
                                        share,
                                        format!(
                                            "{} px: {} of {}",
                                            what(),
                                            number(work),
                                            number(limit)
                                        ),
                                    );
                                    if candidate > own.heaviest[k] {
                                        own.heaviest[k] = candidate;
                                    }
                                    if enforced {
                                        own.report.check(if work <= allowed {
                                            Ok(())
                                        } else {
                                            Err(format!(
                                                "{} px: a picture of {}, against {}",
                                                what(),
                                                number(work),
                                                number(allowed)
                                            ))
                                        });
                                    }
                                }
                                Err(color::Error::Paint(
                                    paint::Error::Memory | paint::Error::Size,
                                )) => own.unmeasured += 1,
                                Err(color::Error::Paint(paint::Error::Work)) if !enforced => {
                                    let candidate = (
                                        u64::MAX,
                                        format!("{} px: over {}", what(), number(limit)),
                                    );
                                    if candidate > own.heaviest[k] {
                                        own.heaviest[k] = candidate;
                                    }
                                }
                                Err(error) => {
                                    own.report.check(Err(format!("{} px: {error}", what())));
                                }
                            }
                        }
                    }
                }
                let mut merged = merged.lock().unwrap();
                merged.report.passed += own.report.passed;
                merged.report.failed.extend(own.report.failed);
                merged.unmeasured += own.unmeasured;
                for (all, one) in merged.heaviest.iter_mut().zip(own.heaviest) {
                    if one > *all {
                        *all = one;
                    }
                }
            });
        }
    });
    (not_run, merged.into_inner().unwrap())
}

/// Faces at a location, each named by its font and the location.
type Instances = Vec<(&'static str, FaceInstance, Vec<(Tag, f32)>)>;

/// Each face of [`CAP_FONTS`] at its default location, each axis's
/// extremes, and [`places::INSIDE`] places inside its design space, each
/// named, and the fonts that are missing. O(f × a) for f fonts and a axes.
fn colour_instances(data: &Path) -> (Vec<String>, Instances) {
    let mut not_run = Vec::new();
    let mut jobs = Vec::new();
    for name in CAP_FONTS {
        let Some(face) = open(&data.join(name)) else {
            not_run.push(format!("{name} is missing"));
            continue;
        };
        let mut locations: Vec<Vec<(Tag, f32)>> = vec![Vec::new()];
        for axis in face.axes() {
            locations.push(vec![(axis.tag, axis.min)]);
            locations.push(vec![(axis.tag, axis.max)]);
        }
        locations.extend(places::inside(face.axes()));
        for location in locations {
            jobs.push((name, FaceInstance::new(face.clone(), &location), location));
        }
    }
    (not_run, jobs)
}

/// Every fill and clip of every glyph of [`colour_instances`] at each of
/// [`FILL_SIZES`] within [`paint::max_fill_work`] / [`FILL_MARGIN`], the
/// compilations shared among the CPUs: the greatest share of the limit at
/// each size, in 2⁻²⁰, and where. O(f × l × g × s × c) for f fonts, l
/// locations, g glyphs, s sizes, and c, a compilation's and its fills'
/// count's cost.
fn fills(data: &Path, report: &mut Report) -> (Vec<String>, Heaviest<{ FILL_SIZES.len() }>) {
    let (not_run, jobs) = colour_instances(data);
    let next = AtomicUsize::new(0);
    let merged = Mutex::new((
        Report::default(),
        Heaviest::<{ FILL_SIZES.len() }>::default(),
    ));
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let (mut own, mut heaviest) = (
                    Report::default(),
                    Heaviest::<{ FILL_SIZES.len() }>::default(),
                );
                let mut scratch = Scratch::default();
                while let Some((name, instance, location)) =
                    jobs.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    for glyph in 0..instance.face().glyph_count {
                        for (k, &size) in FILL_SIZES.iter().enumerate() {
                            let style = Style { size, ..STYLE };
                            let what = || format!("{name} at {location:?} glyph {glyph}");
                            let work =
                                match color::colr::fill_work(instance, glyph, &style, &mut scratch)
                                {
                                    Ok(Some(work)) => work,
                                    Ok(None) | Err(color::Error::Paint(paint::Error::Size)) => {
                                        continue;
                                    }
                                    Err(error) => {
                                        own.check(Err(format!(
                                            "{} at {} px: {error}",
                                            what(),
                                            number(size)
                                        )));
                                        continue;
                                    }
                                };
                            let limit = paint::max_fill_work(size);
                            let share = ((u128::from(work) << 20) / u128::from(limit)) as u64;
                            let candidate = (
                                share,
                                format!(
                                    "{} at {} px: {} of {}",
                                    what(),
                                    number(size),
                                    number(work),
                                    number(limit)
                                ),
                            );
                            if candidate > heaviest[k] {
                                heaviest[k] = candidate;
                            }
                            own.check(if work <= limit / FILL_MARGIN {
                                Ok(())
                            } else {
                                Err(format!(
                                    "{} at {} px: a fill of {}, against {}",
                                    what(),
                                    number(size),
                                    number(work),
                                    number(limit)
                                ))
                            });
                        }
                    }
                }
                let mut merged = merged.lock().unwrap();
                merged.0.passed += own.passed;
                merged.0.failed.extend(own.failed);
                for (all, one) in merged.1.iter_mut().zip(heaviest) {
                    if one > *all {
                        *all = one;
                    }
                }
            });
        }
    });
    let (own, heaviest) = merged.into_inner().unwrap();
    report.passed += own.passed;
    report.failed.extend(own.failed);
    (not_run, heaviest)
}

/// The heaviest glyph at each of `N` sizes, [`CAP_SIZES`] or
/// [`FILL_SIZES`]: its work or share of a limit, and where; of equal
/// values, the one named later, so it does not depend on the order the
/// CPUs take the fonts in.
type Heaviest<const N: usize = 4> = [(u64, String); N];

/// Every colour glyph of [`colour_instances`] at each of [`CAP_SIZES`]
/// within [`MAX_DECODE_WORK`] / [`CAP_MARGIN`], the compilations shared
/// among the CPUs. O(f × l × g × s × c) for f fonts, l locations, g glyphs,
/// s sizes, and c, a compilation's cost.
fn cap(data: &Path, report: &mut Report) -> (Vec<String>, Heaviest) {
    let (not_run, jobs) = colour_instances(data);
    let next = AtomicUsize::new(0);
    let merged = Mutex::new((Report::default(), Heaviest::<4>::default()));
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let (mut own, mut heaviest) = (Report::default(), Heaviest::<4>::default());
                let mut scratch = Scratch::default();
                while let Some((name, instance, location)) =
                    jobs.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    for glyph in 0..instance.face().glyph_count {
                        for (k, &size) in CAP_SIZES.iter().enumerate() {
                            let style = Style { size, ..STYLE };
                            let what = || format!("{name} at {location:?} glyph {glyph}");
                            match color::colr::decode_work(instance, glyph, &style, &mut scratch) {
                                Ok(None) => {}
                                Ok(Some(work)) => {
                                    let candidate = (work, what());
                                    if candidate > heaviest[k] {
                                        heaviest[k] = candidate;
                                    }
                                    let cap = MAX_DECODE_WORK.min(paint::max_work(size));
                                    own.check(if work <= cap / CAP_MARGIN {
                                        Ok(())
                                    } else {
                                        Err(format!(
                                            "{} at {} px: {} units",
                                            what(),
                                            number(size),
                                            number(work)
                                        ))
                                    });
                                }
                                Err(error) => own.check(Err(format!(
                                    "{} at {} px: {error}",
                                    what(),
                                    number(size)
                                ))),
                            }
                        }
                    }
                }
                let mut merged = merged.lock().unwrap();
                merged.0.passed += own.passed;
                merged.0.failed.extend(own.failed);
                for (all, one) in merged.1.iter_mut().zip(heaviest) {
                    if one > *all {
                        *all = one;
                    }
                }
            });
        }
    });
    let (own, heaviest) = merged.into_inner().unwrap();
    report.passed += own.passed;
    report.failed.extend(own.failed);
    (not_run, heaviest)
}

/// The variable font at each instanced location against HarfBuzz's
/// instance, and at each extreme with stand-ins against them for the
/// glyphs each covers. O((i + s) × g) drawings for i instances, s
/// stand-ins, and g glyphs.
fn variations(data: &Path, report: &mut Report) -> Option<String> {
    let dir = data.join("colr-instances");
    let Some(face) = open(&data.join("color-fonts/fonts").join(FONTS[2])) else {
        return Some("the variable test font is missing".into());
    };
    let Ok(entries) = fs::read_dir(&dir) else {
        return Some("target/data/colr-instances is missing".into());
    };
    let mut files: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    files.retain(|path| path.extension().is_some_and(|x| x == "ttf"));
    files.sort();
    if files.is_empty() {
        return Some("target/data/colr-instances holds no instance".into());
    }
    for path in files {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        if !stem.contains('=') {
            continue;
        }
        let Some(setting) = location(&stem) else {
            report.failed.push(format!("{stem}: unreadable location"));
            continue;
        };
        let glyphs: Vec<u16> = (0..face.glyph_count).collect();
        compare_glyphs(&stem, &face, setting, &path, &glyphs, report);
    }
    // Each line: an extreme, the instance standing in for it, and the
    // glyphs it stands in for.
    let stand_ins = match fs::read_to_string(dir.join("stand-ins.txt")) {
        Ok(text) => text,
        Err(error) => {
            report.failed.push(format!(
                "target/data/colr-instances/stand-ins.txt: {error}; rerun tools/fetch-data.sh"
            ));
            String::new()
        }
    };
    for line in stand_ins.lines() {
        let mut fields = line.split(' ');
        let (extreme, stand_in) = (fields.next().unwrap_or(""), fields.next().unwrap_or(""));
        let glyphs: Result<Vec<u16>, _> = fields.map(str::parse).collect();
        match (location(extreme), location(stand_in), glyphs) {
            (Some(setting), Some((tag, _)), Ok(glyphs))
                if tag == setting.0
                    && !glyphs.is_empty()
                    && glyphs.iter().all(|&glyph| glyph < face.glyph_count) =>
            {
                let path = dir.join(format!("{stand_in}.ttf"));
                let label = format!("{extreme} through {stand_in}");
                compare_glyphs(&label, &face, setting, &path, &glyphs, report);
            }
            _ => report.failed.push(format!("{line}: unreadable stand-in")),
        }
    }
    None
}

/// The axis setting a location `TAG=VALUE` names. O(1).
fn location(text: &str) -> Option<(Tag, f32)> {
    let (tag, value) = text.split_once('=')?;
    let tag = <[u8; 4]>::try_from(tag.as_bytes()).ok()?;
    Some((Tag(tag), value.parse().ok()?))
}

/// `glyphs` of the variable font at `setting` against the static instance
/// at `path`. O(g) drawings for g glyphs.
fn compare_glyphs(
    label: &str,
    face: &Arc<Face>,
    setting: (Tag, f32),
    path: &Path,
    glyphs: &[u16],
    report: &mut Report,
) {
    let Some(static_face) = open(path) else {
        report
            .failed
            .push(format!("{label}: the instance does not open"));
        return;
    };
    let varied = FaceInstance::new(face.clone(), &[setting]);
    let instanced = FaceInstance::new(static_face, &[]);
    for &glyph in glyphs {
        let draw = |instance: &FaceInstance| {
            color::render(instance, glyph, &STYLE, &mut Scratch::default())
        };
        report.check(
            compare(draw(&varied), draw(&instanced))
                .map_err(|e| format!("{label} glyph {glyph}: {e}")),
        );
    }
}

/// Whether two drawings agree, pictures over the union of their pixels.
/// O(p) for p pixels.
fn compare(
    a: Result<Rendered, color::Error>,
    b: Result<Rendered, color::Error>,
) -> Result<(), String> {
    // Both abandoned alike, as a degenerate skew's pictures are.
    if let (Err(x), Err(y)) = (&a, &b) {
        return if x == y {
            Ok(())
        } else {
            Err(format!("{x} against {y}"))
        };
    }
    let (a, b) = (a.map_err(|e| e.to_string())?, b.map_err(|e| e.to_string())?);
    let pictures = |r: &Rendered| match r {
        Rendered::Picture(p) => Some(p.clone()),
        _ => None,
    };
    let (pa, pb) = (pictures(&a), pictures(&b));
    if pa.is_none() && pb.is_none() {
        return if kind(&a) == kind(&b) {
            Ok(())
        } else {
            Err(format!("{} against {}", kind(&a), kind(&b)))
        };
    }
    let empty = ColorPicture {
        picture: paint::Picture {
            width: 0,
            height: 0,
            pixels: Vec::new(),
        },
        x: 0,
        y: 0,
        reads_foreground: false,
    };
    let (pa, pb) = (pa.unwrap_or_else(|| empty.clone()), pb.unwrap_or(empty));
    let at = |p: &ColorPicture, x: i32, y: i32| -> [f64; 4] {
        let (px, py) = (x - p.x, y - p.y);
        if px < 0 || py < 0 || px >= p.picture.width as i32 || py >= p.picture.height as i32 {
            return [0.0; 4];
        }
        let i = 4 * (py as usize * p.picture.width as usize + px as usize);
        decode(&p.picture.pixels[i..i + 4])
    };
    let left = pa.x.min(pb.x);
    let top = pa.y.min(pb.y);
    let right = (pa.x + pa.picture.width as i32).max(pb.x + pb.picture.width as i32);
    let bottom = (pa.y + pa.picture.height as i32).max(pb.y + pb.picture.height as i32);
    let (mut differing, mut worst) = (0, (0.0f64, 0, 0));
    for y in top..bottom {
        for x in left..right {
            let (ca, cb) = (at(&pa, x, y), at(&pb, x, y));
            let off = (0..4)
                .map(|k| {
                    let step = if k < 3 {
                        half_step(ca[k].max(cb[k]))
                    } else {
                        0.5 / 255.0
                    };
                    ((ca[k] - cb[k]).abs() - step).max(0.0)
                })
                .fold(0.0, f64::max);
            if off > 6.0 / 255.0 {
                differing += 1;
                if off > worst.0 {
                    worst = (off, x, y);
                }
            }
        }
    }
    let total = ((right - left) * (bottom - top)).max(1) as usize;
    if differing * 200 > total && differing > 2 {
        return Err(format!(
            "{} of {} pixels differ, by up to {} at ({}, {})",
            number(differing),
            number(total),
            number(format_args!("{:.4}", worst.0)),
            worst.1,
            worst.2
        ));
    }
    Ok(())
}

/// The emoji fonts the atlas check draws.
const ATLAS_FONTS: [&str; 2] = [
    "noto-emoji/fonts/Noto-COLRv1.ttf",
    "noto-emoji/fonts/NotoColorEmoji.ttf",
];

/// Draws every colour glyph of each of [`ATLAS_FONTS`] through an atlas, a
/// thread per font, against its direct render: the names of fonts absent.
/// O(g) renders for g glyphs.
fn atlas(data: &Path, report: &mut Report) -> Vec<String> {
    let style = GlyphStyle {
        size: 80,
        phase: 1 | 2 << 2,
        fit: faetype::fit::Mode::None,
        palette: 0,
        foreground: FOREGROUND,
        embedded_bitmap: EmbeddedBitmap::default(),
    };
    let direct_style = Style {
        size: 20.0,
        ..STYLE
    };
    let results = std::thread::scope(|scope| {
        let workers: Vec<_> = ATLAS_FONTS
            .iter()
            .map(|name| {
                scope.spawn(move || {
                    let face = open(&data.join(name))?;
                    let instance = FaceInstance::new(face, &[]);
                    Some(atlas_font(name, &instance, &style, &direct_style))
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut not_run = Vec::new();
    for (name, result) in ATLAS_FONTS.iter().zip(results) {
        match result {
            Some(font) => {
                report.passed += font.passed;
                report.failed.extend(font.failed);
            }
            None => not_run.push(format!("atlas: {name} is absent")),
        }
    }
    not_run
}

/// The colour glyphs per font the atlas check also draws at 300 px.
const LARGE: usize = 8;

/// [`atlas`] of one font. O(g) renders for g glyphs.
fn atlas_font(name: &str, instance: &FaceInstance, style: &GlyphStyle, direct: &Style) -> Report {
    let mut report = Report::default();
    let mut cache = GlyphCache::new();
    let mut scratch = Scratch::default();
    let create = &mut |_, kind| kind == Kind::Color;
    let mut entries = Vec::new();
    cache.begin_frame();
    for glyph in 0..instance.face().glyph_count {
        let expected = match color::render(instance, glyph, direct, &mut scratch) {
            Ok(Rendered::Picture(p)) => (p.picture.pixels, [p.x, p.y]),
            Ok(Rendered::Bitmap(b)) => {
                let origin = [(0.25 + b.left).round() as i32, (0.5 - b.top).round() as i32];
                (b.pixels, origin)
            }
            _ => continue,
        };
        let what = format!("{name} glyph {glyph}");
        report.check(
            match cache.glyph(instance, glyph, style, &mut scratch, create) {
                Drawn::Upload { slot, pixels }
                    if pixels == expected.0 && slot.origin == expected.1 =>
                {
                    entries.push((glyph, slot));
                    Ok(())
                }
                Drawn::Upload { .. } => Err(format!("{what}: pixels or origin differ")),
                _ => Err(format!("{what}: not a new entry")),
            },
        );
    }
    cache.begin_frame();
    let glyphs: Vec<u16> = entries.iter().map(|&(glyph, _)| glyph).collect();
    for (glyph, slot) in entries {
        report.check(
            match cache.glyph(instance, glyph, style, &mut scratch, create) {
                Drawn::Entry(found) if found == slot && cache.kind(slot.page) == Kind::Color => {
                    Ok(())
                }
                _ => Err(format!("{name} glyph {glyph} not found in its entry")),
            },
        );
    }
    let large_style = GlyphStyle {
        size: 1200,
        ..*style
    };
    let large_direct = Style {
        size: 300.0,
        ..*direct
    };
    let mut kept = Vec::new();
    cache.begin_frame();
    for glyph in glyphs {
        if kept.len() == LARGE {
            break;
        }
        let what = format!("{name} glyph {glyph} at 300 px");
        let (expected, sides) = match color::render(instance, glyph, &large_direct, &mut scratch) {
            Ok(Rendered::Picture(p)) => (
                (p.picture.pixels, [p.x, p.y]),
                [p.picture.width, p.picture.height],
            ),
            Ok(Rendered::Bitmap(b)) => {
                let origin = [(0.25 + b.left).round() as i32, (0.5 - b.top).round() as i32];
                ((b.pixels, origin), [b.width, b.height])
            }
            _ => {
                report.check(Err(format!("{what}: no picture")));
                continue;
            }
        };
        if sides.iter().all(|&side| side <= MAX_ENTRY) {
            continue;
        }
        report.check(
            match cache.glyph(instance, glyph, &large_style, &mut scratch, create) {
                Drawn::Image(image) if image.pixels == expected.0 && image.origin == expected.1 => {
                    kept.push((glyph, image));
                    Ok(())
                }
                Drawn::Image(_) => Err(format!("{what}: pixels or origin differ")),
                _ => Err(format!("{what}: not an image")),
            },
        );
    }
    report.check(if kept.len() == LARGE {
        Ok(())
    } else {
        Err(format!(
            "{name}: {} pictures past an entry at 300 px",
            number(kept.len())
        ))
    });
    cache.begin_frame();
    for (glyph, image) in kept {
        report.check(
            match cache.glyph(instance, glyph, &large_style, &mut scratch, create) {
                Drawn::Image(again) if Arc::ptr_eq(&again, &image) => Ok(()),
                _ => Err(format!("{name} glyph {glyph} at 300 px not kept")),
            },
        );
    }
    report
}

fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut report = Report::default();
    let mut not_run = Vec::new();
    not_run.extend(graphs(&data, &mut report));
    not_run.extend(variations(&data, &mut report));
    let mut atlas_report = Report::default();
    let atlas_not_run = atlas(&data, &mut atlas_report);
    let mut capped = Report::default();
    let (cap_not_run, heaviest) = cap(&data, &mut capped);
    let mut filled = Report::default();
    let (fills_not_run, shares) = fills(&data, &mut filled);
    let (pictures_not_run, pictures) = pictures(&data);
    // The cap and fill checks compile the same fonts, missing alike.
    for reason in not_run.iter().chain(&cap_not_run) {
        println!("color: not run: {reason}");
    }
    for reason in pictures_not_run.iter().filter(|r| !cap_not_run.contains(r)) {
        println!("color: not run: {reason}");
    }
    let failures = report
        .failed
        .iter()
        .chain(&capped.failed)
        .chain(&filled.failed);
    for failure in failures.chain(&pictures.report.failed).take(60) {
        println!("FAILED: {failure}");
    }
    println!(
        "color: {} passed, {} failed, {} not run",
        number(report.passed),
        number(report.failed.len()),
        number(not_run.len())
    );
    println!(
        "color: cap: {} passed, {} failed, {} not run",
        number(capped.passed),
        number(capped.failed.len()),
        number(cap_not_run.len())
    );
    for (size, (work, what)) in CAP_SIZES.iter().zip(&heaviest) {
        println!(
            "color: cap: the heaviest glyph at {} px spends {} ({what})",
            number(size),
            number(work)
        );
    }
    println!(
        "color: fills: {} passed, {} failed, {} not run",
        number(filled.passed),
        number(filled.failed.len()),
        number(fills_not_run.len())
    );
    for (share, what) in &shares {
        let margin = f64::from(1 << 20) / (*share).max(1) as f64;
        println!(
            "color: fills: the heaviest fill keeps a margin of {} ({what})",
            number(format_args!("{margin:.1}"))
        );
    }
    println!(
        "color: pictures: {} passed, {} failed, {} unmeasured, {} not run",
        number(pictures.report.passed),
        number(pictures.report.failed.len()),
        number(pictures.unmeasured),
        number(pictures_not_run.len())
    );
    for (share, what) in &pictures.heaviest {
        if *share == u64::MAX {
            println!("color: pictures: the heaviest picture passes its limit ({what})");
            continue;
        }
        let margin = f64::from(1 << 20) / (*share).max(1) as f64;
        println!(
            "color: pictures: the heaviest picture keeps a margin of {} ({what})",
            number(format_args!("{margin:.1}"))
        );
    }
    for reason in &atlas_not_run {
        println!("color: not run: {reason}");
    }
    for failure in atlas_report.failed.iter().take(20) {
        println!("FAILED: {failure}");
    }
    println!(
        "color: atlas: {} passed, {} failed, {} not run",
        number(atlas_report.passed),
        number(atlas_report.failed.len()),
        number(atlas_not_run.len())
    );
    let failed = [&report, &capped, &filled, &pictures.report, &atlas_report];
    if failed.iter().all(|report| report.failed.is_empty()) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
