//! The paint pipeline against `f64` evaluations of the formulas it
//! implements: the Porter–Duff and blend formulas of Compositing and
//! Blending Level 1, the OpenType colour line and gradient rules, and
//! bilinear filtering, each written out here independently of the
//! executor.

use super::*;
use crate::bitmap::tests::png;
use crate::image::part::Part;
use crate::image::{self, Encoded};
use crate::outline::Command;
use crate::raster::FillRule;
use crate::test_memory::peak_while;
use pixels::{Block, LANES};
use tiles::{COLUMNS, Place, ROWS, Tile, WHOLE};

/// sRGB decoding and encoding in `f64`.
fn decode(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn encode(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// A premultiplied linear-light colour in the atlas encoding.
fn atlas(c: [f64; 4]) -> [f64; 4] {
    let a = c[3].clamp(0.0, 1.0);
    [
        encode(c[0].clamp(0.0, a)) * 255.0,
        encode(c[1].clamp(0.0, a)) * 255.0,
        encode(c[2].clamp(0.0, a)) * 255.0,
        a * 255.0,
    ]
}

/// A premultiplied sRGB-encoded colour in the atlas encoding.
fn atlas_srgb(c: [f64; 4]) -> [f64; 4] {
    let a = c[3];
    if a <= 0.0 {
        return [0.0; 4];
    }
    atlas([
        decode(c[0] / a) * a,
        decode(c[1] / a) * a,
        decode(c[2] / a) * a,
        a,
    ])
}

/// The size pictures draw at, from which the picture limit stops
/// growing.
const SIZE: f32 = 4096.0;

fn area(width: u32, height: u32) -> Raster {
    Raster {
        x: 0,
        y: 0,
        width,
        height,
    }
}

fn run(ops: &[Op], width: u32, height: u32, space: Space) -> Picture {
    execute(ops, area(width, height), space, SIZE).expect("the picture renders")
}

/// The pixel operations taken of `work` once `ops` have drawn.
fn work(ops: &[Op], area: Raster, space: Space, size: f32, work: Work) -> Result<u64, Error> {
    prepare(ops, area, space, size, work).map(|picture| picture.work.spent)
}

/// An image of `width` × `height` straight RGBA8 `texels`.
fn texture(width: u32, height: u32, texels: &[u8]) -> Arc<Image> {
    let encoded = Encoded::new(png(width, height, texels), false).unwrap();
    let part = Part::whole(encoded.size());
    Arc::new(Image::encoded(Arc::new(encoded), part))
}

/// The plan of drawing `ops` over all of `area`.
fn plan(ops: &[Op], area: Raster, space: Space) -> Plan<'_> {
    let surface = Surface::new(ops, area, space, SIZE);
    Plan::new(ops, &surface, surface.area, 0, &mut Work::unlimited()).unwrap()
}

/// Asserts each pixel of `picture` lies within `tolerance` of one of the
/// references `expected` gives for it, sampled at its centre and nudged
/// 1/64 px each way, so a pixel on a gradient's discontinuity may take
/// either side.
fn check(picture: &Picture, tolerance: f64, expected: impl Fn(f64, f64) -> [f64; 4]) {
    for y in 0..picture.height {
        for x in 0..picture.width {
            let at = 4 * (y * picture.width + x) as usize;
            let actual = &picture.pixels[at..at + 4];
            let (cx, cy) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let nudges = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];
            let fits = nudges.iter().any(|&(dx, dy)| {
                let e = expected(cx + dx / 64.0, cy + dy / 64.0);
                (0..4).all(|k| (f64::from(actual[k]) - e[k]).abs() <= tolerance)
            });
            assert!(
                fits,
                "pixel ({x}, {y}) is {actual:?}, expected {:?}",
                expected(cx, cy)
            );
        }
    }
}

/// Source `s` composited onto backdrop `d` under `mode`, both premultiplied.
fn composite(mode: Mode, s: Pixel, d: Pixel) -> Pixel {
    Block::splat(s).onto(&Block::splat(d), mode).get(5)
}

fn fill(paint: Paint) -> Op {
    Op::Fill { shape: None, paint }
}

/// A rectangle from (`x0`, `y0`) to (`x1`, `y1`) in pixels.
fn rectangle(x0: f64, y0: f64, x1: f64, y1: f64) -> Shape {
    polygon(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

/// The polygon through `points`, in pixels.
fn polygon(points: &[[f64; 2]]) -> Shape {
    shape(&[points], FillRule::NonZero)
}

/// What `polygons`, each through its points in pixels, fill under `rule`.
fn shape(polygons: &[&[[f64; 2]]], rule: FillRule) -> Shape {
    let mut commands = Vec::new();
    for polygon in polygons {
        let points = polygon.iter().map(|point| point.map(|v| v as f32));
        commands.extend(points.map(Command::Line));
        let first = commands.len() - polygon.len();
        if let Command::Line(point) = commands[first] {
            commands[first] = Command::Move(point);
        }
    }
    let shape = Tracer::default()
        .fill(&commands, &IDENTITY, rule, Within::ALL)
        .1;
    shape.unwrap().unwrap_or_default()
}

// The Porter–Duff operators and blend modes, as Compositing and Blending
// Level 1 states them, with straight colours Cs, Cb and alphas αs, αb.

fn porter_duff(mode: Mode, cs: [f64; 3], sa: f64, cb: [f64; 3], da: f64) -> Option<[f64; 4]> {
    // co and αo of § 9.1, per operator.
    let co = |fa: f64, fb: f64| -> [f64; 4] {
        [
            sa * fa * cs[0] + da * fb * cb[0],
            sa * fa * cs[1] + da * fb * cb[1],
            sa * fa * cs[2] + da * fb * cb[2],
            sa * fa + da * fb,
        ]
    };
    Some(match mode {
        Mode::Clear => [0.0; 4],
        Mode::Source => co(1.0, 0.0),
        Mode::Destination => co(0.0, 1.0),
        Mode::SourceOver => co(1.0, 1.0 - sa),
        Mode::DestinationOver => co(1.0 - da, 1.0),
        Mode::SourceIn => co(da, 0.0),
        Mode::DestinationIn => co(0.0, sa),
        Mode::SourceOut => co(1.0 - da, 0.0),
        Mode::DestinationOut => co(0.0, 1.0 - sa),
        Mode::SourceAtop => co(da, 1.0 - sa),
        Mode::DestinationAtop => co(1.0 - da, sa),
        Mode::Xor => co(1.0 - da, 1.0 - sa),
        Mode::Plus => co(1.0, 1.0).map(|v| v.min(1.0)),
        _ => return None,
    })
}

fn lum(c: [f64; 3]) -> f64 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn clip_color(mut c: [f64; 3]) -> [f64; 3] {
    let l = lum(c);
    let n = c.iter().copied().fold(f64::MAX, f64::min);
    let x = c.iter().copied().fold(f64::MIN, f64::max);
    if n < 0.0 {
        for v in &mut c {
            *v = l + (*v - l) * l / (l - n);
        }
    }
    if x > 1.0 {
        for v in &mut c {
            *v = l + (*v - l) * (1.0 - l) / (x - l);
        }
    }
    c
}

fn set_lum(c: [f64; 3], l: f64) -> [f64; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

fn sat(c: [f64; 3]) -> f64 {
    c.iter().copied().fold(f64::MIN, f64::max) - c.iter().copied().fold(f64::MAX, f64::min)
}

fn set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    let mut index = [0usize, 1, 2];
    index.sort_by(|&a, &b| c[a].partial_cmp(&c[b]).unwrap());
    let (lo, mid, hi) = (index[0], index[1], index[2]);
    let mut out = [0.0; 3];
    if c[hi] > c[lo] {
        out[mid] = (c[mid] - c[lo]) * s / (c[hi] - c[lo]);
        out[hi] = s;
    }
    out
}

fn separable(mode: Mode, b: f64, s: f64) -> f64 {
    let multiply = |b: f64, s: f64| b * s;
    let screen = |b: f64, s: f64| b + s - b * s;
    let hard_light = |b: f64, s: f64| {
        if s <= 0.5 {
            multiply(b, 2.0 * s)
        } else {
            screen(b, 2.0 * s - 1.0)
        }
    };
    match mode {
        Mode::Multiply => multiply(b, s),
        Mode::Screen => screen(b, s),
        Mode::Overlay => hard_light(s, b),
        Mode::Darken => b.min(s),
        Mode::Lighten => b.max(s),
        Mode::ColorDodge => {
            if b == 0.0 {
                0.0
            } else if s == 1.0 {
                1.0
            } else {
                (b / (1.0 - s)).min(1.0)
            }
        }
        Mode::ColorBurn => {
            if b == 1.0 {
                1.0
            } else if s == 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - b) / s).min(1.0)
            }
        }
        Mode::HardLight => hard_light(b, s),
        Mode::SoftLight => {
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
        }
        Mode::Difference => (b - s).abs(),
        Mode::Exclusion => b + s - 2.0 * b * s,
        _ => unreachable!(),
    }
}

/// Source over backdrop under `mode`, straight colours in, premultiplied
/// out.
fn reference(mode: Mode, cs: [f64; 3], sa: f64, cb: [f64; 3], da: f64) -> [f64; 4] {
    if let Some(out) = porter_duff(mode, cs, sa, cb, da) {
        return out;
    }
    let mixed = match mode {
        Mode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        Mode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        Mode::Color => set_lum(cs, lum(cb)),
        Mode::Luminosity => set_lum(cb, lum(cs)),
        _ => std::array::from_fn(|i| separable(mode, cb[i], cs[i])),
    }
    .map(|v| v.clamp(0.0, 1.0));
    // § 10: Cs' = (1 − αb) Cs + αb B, then source-over.
    let blended: [f64; 3] = std::array::from_fn(|i| (1.0 - da) * cs[i] + da * mixed[i]);
    [
        sa * blended[0] + da * cb[0] * (1.0 - sa),
        sa * blended[1] + da * cb[1] * (1.0 - sa),
        sa * blended[2] + da * cb[2] * (1.0 - sa),
        sa + da * (1.0 - sa),
    ]
}

const COLORS: [[f64; 3]; 7] = [
    [0.0, 0.0, 0.0],
    [1.0, 1.0, 1.0],
    [0.9, 0.2, 0.1],
    [0.1, 0.6, 0.3],
    [0.25, 0.5, 0.75],
    [0.5, 0.5, 0.5],
    [0.05, 0.95, 0.6],
];

const ALPHAS: [f64; 4] = [0.0, 0.3, 0.75, 1.0];

#[test]
fn every_mode_matches_its_formula() {
    for mode in Mode::ALL {
        for cs in COLORS {
            for cb in COLORS {
                for sa in ALPHAS {
                    for da in ALPHAS {
                        let premultiplied = |c: [f64; 3], a: f64| {
                            [c[0] * a, c[1] * a, c[2] * a, a].map(|v| v as f32)
                        };
                        let got = composite(mode, premultiplied(cs, sa), premultiplied(cb, da));
                        let want = reference(mode, cs, sa, cb, da);
                        for k in 0..4 {
                            assert!(
                                (f64::from(got[k]) - want[k]).abs() < 2e-6,
                                "{mode:?} of {cs:?} × {sa} onto {cb:?} × {da}: {got:?}, expected {want:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn non_separable_modes_stay_finite_on_greys() {
    // Every pair of opaque linear-light greys an 8-bit sRGB value decodes
    // to, where rounding in SetLum can leave a colour's minimum at its
    // luminance.
    let greys: Vec<f64> = (0..=255).map(|v| decode(f64::from(v) / 255.0)).collect();
    for mode in [Mode::Hue, Mode::Saturation, Mode::Color, Mode::Luminosity] {
        for &s in &greys {
            for &b in &greys {
                let got = composite(
                    mode,
                    [s as f32, s as f32, s as f32, 1.0],
                    [b as f32, b as f32, b as f32, 1.0],
                );
                let want = reference(mode, [s; 3], 1.0, [b; 3], 1.0);
                for k in 0..4 {
                    assert!(
                        (f64::from(got[k]) - want[k]).abs() < 1e-5,
                        "{mode:?} of grey {s} onto grey {b}: {got:?}, expected {want:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn nan_inputs_draw_as_zero() {
    let ops = [
        fill(Paint::Solid([f32::NAN, 0.4, 0.4, 1.0])),
        Op::Push(Group {
            opacity: f32::NAN,
            mode: Mode::SourceOver,
            clip: None,
            filter: None,
        }),
        fill(Paint::Solid([1.0, 1.0, 1.0, f32::NAN])),
        Op::Pop,
    ];
    let picture = run(&ops, 1, 1, Space::Linear);
    // sRGB 0,4 decodes and encodes back to byte 102.
    assert_eq!(picture.pixels, [0, 102, 102, 255]);
}

#[test]
fn every_mode_composites_a_group_in_linear_light() {
    // A half-covering backdrop group under a full-width source group.
    let (backdrop, source) = ([0.2f32, 0.5, 0.9, 0.8], [0.9f32, 0.3, 0.1, 0.6]);
    for mode in Mode::ALL {
        let ops = [
            Op::Fill {
                shape: Some(rectangle(0.0, 0.0, 4.0, 4.0)),
                paint: Paint::Solid(backdrop),
            },
            Op::Push(Group::new(mode)),
            Op::Fill {
                shape: Some(rectangle(2.0, 0.0, 8.0, 4.0)),
                paint: Paint::Solid(source),
            },
            Op::Pop,
        ];
        let picture = run(&ops, 8, 4, Space::Linear);
        let straight = |c: [f32; 4]| [0, 1, 2].map(|i| decode(f64::from(c[i])));
        check(&picture, 0.75, |x, _| {
            let (da, sa) = (
                if x < 4.0 { f64::from(backdrop[3]) } else { 0.0 },
                if x >= 2.0 { f64::from(source[3]) } else { 0.0 },
            );
            atlas(reference(
                mode,
                straight(source),
                sa,
                straight(backdrop),
                da,
            ))
        });
    }
}

#[test]
fn every_mode_composites_black_and_white_paints_exactly() {
    // Colour burn and dodge jump at a white or a black backdrop, which has
    // to be white or black still in the space the picture composites in.
    for (mode, space) in Mode::ALL
        .into_iter()
        .flat_map(|mode| [(mode, Space::Linear), (mode, Space::Srgb)])
    {
        for (cs, cb) in COLORS.iter().flat_map(|cs| COLORS.map(|cb| (*cs, cb))) {
            for (sa, da) in [(1.0, 1.0), (0.3, 1.0), (1.0, 0.75), (0.3, 0.75)] {
                let paint = |[r, g, b]: [f64; 3], a: f64| {
                    fill(Paint::Solid([r, g, b, a].map(|v| v as f32)))
                };
                let ops = [
                    paint(cb, da),
                    Op::Push(Group::new(mode)),
                    paint(cs, sa),
                    Op::Pop,
                ];
                let picture = run(&ops, 1, 1, space);
                let (cs, cb, form): (_, _, fn(_) -> _) = match space {
                    Space::Linear => (cs.map(decode), cb.map(decode), atlas),
                    Space::Srgb => (cs, cb, atlas_srgb),
                };
                check(&picture, 0.75, |_, _| form(reference(mode, cs, sa, cb, da)));
            }
        }
    }
}

#[test]
fn burn_and_dodge_take_what_rounding_leaves_of_white_and_black_for_them() {
    let opaque = |v: f32| [v, v, v, 1.0];
    // White dodges black to black, and any other colour to white.
    for (backdrop, dodged) in [(5e-7, 0.0), (1e-5, 1.0)] {
        let dodge = composite(Mode::ColorDodge, opaque(1.0), opaque(backdrop));
        assert_eq!(dodge, opaque(dodged));
        let burn = composite(Mode::ColorBurn, opaque(0.0), opaque(1.0 - backdrop));
        assert_eq!(burn, opaque(1.0 - dodged));
    }
    // White onto white is white under a blend mode, but for the last bits
    // of its colour or its alpha.
    for alphas in 0..=u16::MAX {
        let [sa, da] = alphas.to_le_bytes().map(|a| f32::from(a) / 255.0);
        let white = composite(Mode::Multiply, [sa; 4], [da; 4]);
        let burned = composite(Mode::ColorBurn, opaque(0.0), white);
        assert!((burned[0] - white[3]).abs() < 1e-6, "{sa} {da}: {burned:?}");
    }
}

#[test]
fn a_clip_limits_where_a_clearing_mode_takes_effect() {
    let ops = [
        fill(Paint::Solid([1.0, 0.0, 0.0, 1.0])),
        Op::Push(Group {
            opacity: 1.0,
            mode: Mode::Clear,
            clip: Some(rectangle(0.0, 0.0, 2.0, 1.0)),
            filter: None,
        }),
        Op::Pop,
    ];
    let picture = run(&ops, 4, 1, Space::Linear);
    assert_eq!(&picture.pixels[..8], &[0; 8]);
    assert_eq!(&picture.pixels[8..], &[255, 0, 0, 255, 255, 0, 0, 255]);
}

#[test]
fn opacity_multiplies_and_masks_scale_a_group() {
    let white = [1.0, 1.0, 1.0, 1.0];
    let gray = encode(0.5) as f32;
    let ops = [
        Op::Push(Group {
            opacity: 0.5,
            mode: Mode::SourceOver,
            clip: None,
            filter: None,
        }),
        fill(Paint::Solid(white)),
        Op::Mask(MaskKind::Alpha),
        Op::Fill {
            shape: Some(rectangle(1.0, 0.0, 2.0, 1.0)),
            paint: Paint::Solid([0.0, 0.0, 0.0, 0.5]),
        },
        Op::Pop,
        Op::Push(Group::new(Mode::SourceOver)),
        Op::Fill {
            shape: Some(rectangle(2.0, 0.0, 4.0, 1.0)),
            paint: Paint::Solid(white),
        },
        Op::Mask(MaskKind::Luminance),
        // Luminance 0,5: grey of 0,5 in linear light at alpha 1.
        fill(Paint::Solid([gray, gray, gray, 1.0])),
        Op::Pop,
    ];
    let picture = run(&ops, 4, 1, Space::Linear);
    check(&picture, 0.75, |x, _| match x as u32 {
        0 => [0.0; 4],
        1 => atlas([0.25; 4]),
        _ => atlas([0.5; 4]),
    });
}

#[test]
fn groups_composite_in_srgb_values_in_the_srgb_space() {
    // Black at half opacity over white: 0,5 sRGB-encoded in SVG's space,
    // 0,5 in linear light in COLR's.
    let ops = [
        fill(Paint::Solid([1.0; 4])),
        Op::Push(Group {
            opacity: 0.5,
            mode: Mode::SourceOver,
            clip: None,
            filter: None,
        }),
        fill(Paint::Solid([0.0, 0.0, 0.0, 1.0])),
        Op::Pop,
    ];
    let srgb = run(&ops, 1, 1, Space::Srgb);
    assert_eq!(srgb.pixels, [128, 128, 128, 255]);
    let linear = run(&ops, 1, 1, Space::Linear);
    let half = (encode(0.5) * 255.0).round() as u8;
    assert_eq!(linear.pixels, [half, half, half, 255]);
}

#[test]
fn a_fill_takes_its_coverage_and_shapes_past_the_picture_keep_their_winding() {
    let red = [1.0, 0.0, 0.0, 1.0];
    // Far past every side, with a half-covered column at x = 2,5.
    let ops = [Op::Fill {
        shape: Some(rectangle(-5000.0, -7000.0, 2.5, 9000.0)),
        paint: Paint::Solid(red),
    }];
    let picture = run(&ops, 4, 3, Space::Linear);
    check(&picture, 0.75, |x, _| {
        let coverage = (2.5 - (x - 0.5)).clamp(0.0, 1.0);
        atlas([coverage, 0.0, 0.0, coverage])
    });
    // An even-odd ring.
    let square = |from, to| [[from, from], [to, from], [to, to], [from, to]];
    let ring = shape(&[&square(0.0, 4.0), &square(1.0, 3.0)], FillRule::EvenOdd);
    let picture = run(
        &[Op::Fill {
            shape: Some(ring),
            paint: Paint::Solid(red),
        }],
        4,
        4,
        Space::Linear,
    );
    check(&picture, 0.75, |x, y| {
        let inside = (1.0..3.0).contains(&x) && (1.0..3.0).contains(&y);
        if inside {
            [0.0; 4]
        } else {
            atlas([1.0, 0.0, 0.0, 1.0])
        }
    });
}

#[test]
fn a_picture_offset_from_the_origin_covers_its_own_pixels() {
    let ops = [Op::Fill {
        shape: Some(rectangle(10.0, 20.0, 11.0, 21.0)),
        paint: Paint::Solid([0.0, 1.0, 0.0, 1.0]),
    }];
    let area = Raster {
        x: 9,
        y: 20,
        width: 3,
        height: 1,
    };
    let picture = execute(&ops, area, Space::Linear, SIZE).unwrap();
    assert_eq!(picture.pixels, [0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0]);
}

#[test]
fn a_picture_at_the_end_of_the_device_pixels_draws_those_there_are() {
    for x in (0..20).map(|k| i32::MAX - k) {
        let area = Raster {
            x,
            y: 0,
            width: 20,
            height: 2,
        };
        let picture = execute(&[fill(Paint::Solid([1.0; 4]))], area, Space::Linear, SIZE).unwrap();
        for row in picture.pixels.chunks(4 * 20) {
            let there = 4 * (i32::MAX - x) as usize;
            assert!(row[..there].iter().all(|&v| v == 255), "{x}: {row:?}");
            assert!(row[there..].iter().all(|&v| v == 0), "{x}: {row:?}");
        }
    }
}

// Colour lines.

/// A colour line as the OpenType COLR chapter defines it, interpolated
/// premultiplied in linear light: the colour at `t`.
fn line_at(stops: &[(f64, [f64; 4])], extend: Extend, t: f64) -> [f64; 4] {
    let mut sorted = stops.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let premultiplied = |c: [f64; 4]| {
        [
            decode(c[0]) * c[3],
            decode(c[1]) * c[3],
            decode(c[2]) * c[3],
            c[3],
        ]
    };
    if sorted.len() == 1 {
        return premultiplied(sorted[0].1);
    }
    let (min, max) = (sorted[0].0, sorted[sorted.len() - 1].0);
    let length = max - min;
    let t = if t < min || t > max {
        match extend {
            Extend::Pad => {
                return premultiplied(if t < min {
                    sorted[0].1
                } else {
                    sorted[sorted.len() - 1].1
                });
            }
            Extend::Repeat => {
                let mut u = t;
                while u > max {
                    u -= length;
                }
                while u < min {
                    u += length;
                }
                u
            }
            Extend::Reflect => {
                let period = ((t - min) / length).floor();
                let within = t - min - period * length;
                if period.rem_euclid(2.0) == 0.0 {
                    min + within
                } else {
                    max - within
                }
            }
        }
    } else {
        t
    };
    // The last stop at or below t.
    let mut i = 0;
    while i + 1 < sorted.len() && sorted[i + 1].0 <= t {
        i += 1;
    }
    if i + 1 == sorted.len() || sorted[i].0 > t {
        return premultiplied(sorted[i].1);
    }
    let (a, b) = (sorted[i], sorted[i + 1]);
    let f = (t - a.0) / (b.0 - a.0);
    let (ca, cb) = (premultiplied(a.1), premultiplied(b.1));
    std::array::from_fn(|k| ca[k] + (cb[k] - ca[k]) * f)
}

fn stops() -> Vec<(f64, [f64; 4])> {
    vec![
        (0.2, [1.0, 0.0, 0.0, 1.0]),
        (0.5, [1.0, 1.0, 0.0, 0.5]),
        (0.5, [0.0, 0.5, 1.0, 1.0]),
        (0.9, [0.0, 0.0, 1.0, 0.25]),
    ]
}

fn color_line(extend: Extend) -> ColorLine {
    ColorLine {
        stops: stops()
            .into_iter()
            .map(|(offset, color)| Stop {
                offset: offset as f32,
                color: color.map(|v| v as f32),
            })
            .collect(),
        extend,
        interpolation: Interpolation::LinearPremultiplied,
    }
}

const EXTENDS: [Extend; 3] = [Extend::Pad, Extend::Repeat, Extend::Reflect];

/// A transform with a rotation and an uneven scale, from paint space
/// onto a 24 × 24 picture.
const SKEWED: Affine = [0.8, 0.3, -0.25, 0.9, 12.0, 11.0];

fn paint_point(x: f64, y: f64) -> [f64; 2] {
    apply(&invert(&SKEWED).unwrap(), [x, y])
}

#[test]
fn linear_gradients_project_onto_p0_p3_in_every_extend_mode() {
    let (p0, p1, p2) = ([-4.0, -2.0], [6.0, 3.0], [-2.0, 7.0]);
    for extend in EXTENDS {
        let paint = Paint::Linear(Linear {
            p0,
            p1,
            p2,
            line: color_line(extend),
            transform: SKEWED,
        });
        let picture = run(&[fill(paint)], 24, 24, Space::Linear);
        check(&picture, 0.75, |x, y| {
            let p = paint_point(x, y);
            // p₃ − p₀: the component of p₁ − p₀ perpendicular to p₂ − p₀.
            let (v, w) = (
                [p1[0] - p0[0], p1[1] - p0[1]],
                [p2[0] - p0[0], p2[1] - p0[1]],
            );
            let n = [-w[1], w[0]];
            let along = (v[0] * n[0] + v[1] * n[1]) / (n[0] * n[0] + n[1] * n[1]);
            let d = [n[0] * along, n[1] * along];
            let t = ((p[0] - p0[0]) * d[0] + (p[1] - p0[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]);
            atlas(line_at(&stops(), extend, t))
        });
    }
}

#[test]
fn two_point_linear_gradients_run_along_their_points() {
    let paint = Paint::Linear(Linear::two_point(
        [0.0, 0.0],
        [8.0, 0.0],
        color_line(Extend::Pad),
        IDENTITY,
    ));
    let picture = run(&[fill(paint)], 8, 2, Space::Linear);
    check(&picture, 0.75, |x, _| {
        atlas(line_at(&stops(), Extend::Pad, x / 8.0))
    });
}

/// The colour of the COLR chapter's two-circle gradient at `p`: the
/// largest ω with r(ω) ≥ 0 whose circle passes through `p`.
fn radial_at(
    c0: [f64; 2],
    r0: f64,
    c1: [f64; 2],
    r1: f64,
    extend: Extend,
    p: [f64; 2],
) -> [f64; 4] {
    // |p − c(ω)|² − r(ω)² = A ω² + B ω + C.
    let (dx, dy, dr) = (c1[0] - c0[0], c1[1] - c0[1], r1 - r0);
    let (px, py) = (p[0] - c0[0], p[1] - c0[1]);
    let a = dx * dx + dy * dy - dr * dr;
    let b = -2.0 * (px * dx + py * dy + r0 * dr);
    let c = px * px + py * py - r0 * r0;
    let roots: Vec<f64> = if a.abs() < 1e-9 {
        vec![-c / b]
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            vec![]
        } else {
            let mut r = vec![
                (-b + disc.sqrt()) / (2.0 * a),
                (-b - disc.sqrt()) / (2.0 * a),
            ];
            r.sort_by(|x, y| y.partial_cmp(x).unwrap());
            r
        }
    };
    match roots.into_iter().find(|w| r0 + w * dr >= 0.0) {
        Some(w) => line_at(&stops(), extend, w),
        None => [0.0; 4],
    }
}

#[test]
fn radial_gradients_draw_the_largest_circle_through_each_point() {
    // Contained circles, a cone, a strip of equal radii, and circles
    // touching from inside, where the equation is linear.
    let cases: [([f64; 2], f64, [f64; 2], f64); 4] = [
        ([1.0, 1.0], 1.5, [-1.0, 0.0], 9.0),
        ([-6.0, -2.0], 1.0, [4.0, 3.0], 3.0),
        ([-5.0, 0.0], 3.0, [5.0, 2.0], 3.0),
        ([2.0, 0.0], 2.0, [0.0, 0.0], 4.0),
    ];
    for (c0, r0, c1, r1) in cases {
        for extend in EXTENDS {
            let paint = Paint::Radial(Radial {
                c0,
                r0,
                c1,
                r1,
                line: color_line(extend),
                transform: SKEWED,
            });
            let picture = run(&[fill(paint)], 24, 24, Space::Linear);
            check(&picture, 0.75, |x, y| {
                atlas(radial_at(c0, r0, c1, r1, extend, paint_point(x, y)))
            });
        }
    }
}

#[test]
fn radial_gradients_paint_the_tip_of_their_cone() {
    // A start circle of radius 0 on pixel (4, 3)'s centre, inside the end
    // circle and outside it: the tip takes the colour at ω = 0, the
    // first stop's, as the pixels around it come near it.
    for c1 in [[6.0, 5.0], [30.0, 3.5]] {
        let paint = Paint::Radial(Radial {
            c0: [4.5, 3.5],
            r0: 0.0,
            c1,
            r1: 6.0,
            line: color_line(Extend::Pad),
            transform: IDENTITY,
        });
        let picture = run(&[fill(paint)], 12, 8, Space::Linear);
        check(&picture, 0.75, |x, y| {
            atlas(radial_at([4.5, 3.5], 0.0, c1, 6.0, Extend::Pad, [x, y]))
        });
        let tip = atlas(line_at(&stops(), Extend::Pad, 0.0));
        let at = 4 * (3 * 12 + 4);
        for (k, &v) in picture.pixels[at..at + 4].iter().enumerate() {
            assert!((f64::from(v) - tip[k]).abs() <= 0.75, "{c1:?} {k}: {v}");
        }
    }
}

#[test]
fn sweep_gradients_run_counter_clockwise_from_their_start_angle() {
    // Forward, reversed, past 360°, and coincident angles.
    for (start, end) in [(30.0, 250.0), (300.0, 45.0), (-90.0, 400.0), (120.0, 120.0)] {
        for extend in EXTENDS {
            let paint = Paint::Sweep(Sweep {
                center: [0.5, -0.25],
                start,
                end,
                line: color_line(extend),
                transform: SKEWED,
            });
            let picture = run(&[fill(paint)], 24, 24, Space::Linear);
            if start == end && extend != Extend::Pad {
                assert!(picture.pixels.iter().all(|&v| v == 0));
                continue;
            }
            check(&picture, 0.75, |x, y| {
                let p = paint_point(x, y);
                let angle = (p[1] + 0.25)
                    .atan2(p[0] - 0.5)
                    .to_degrees()
                    .rem_euclid(360.0);
                let t = if start == end {
                    if angle < start { -1e9 } else { 1e9 }
                } else {
                    (angle - start) / (end - start)
                };
                atlas(line_at(&stops(), extend, t))
            });
        }
    }
}

#[test]
fn ill_formed_paints_draw_nothing() {
    let all_at = |offset: f32, extend| ColorLine {
        stops: vec![
            Stop {
                offset,
                color: [1.0; 4],
            },
            Stop {
                offset,
                color: [0.0, 0.0, 0.0, 1.0],
            },
        ],
        extend,
        interpolation: Interpolation::LinearPremultiplied,
    };
    let none = ColorLine {
        stops: Vec::new(),
        extend: Extend::Pad,
        interpolation: Interpolation::LinearPremultiplied,
    };
    let linear = |p1: [f64; 2], p2: [f64; 2], line: ColorLine| {
        Paint::Linear(Linear {
            p0: [0.0, 0.0],
            p1,
            p2,
            line,
            transform: IDENTITY,
        })
    };
    let paints = [
        linear([0.0, 0.0], [0.0, 1.0], color_line(Extend::Pad)),
        linear([1.0, 0.0], [0.0, 0.0], color_line(Extend::Pad)),
        linear([1.0, 1.0], [2.0, 2.0], color_line(Extend::Pad)),
        linear([1.0, 0.0], [0.0, 1.0], none),
        linear([1.0, 0.0], [0.0, 1.0], all_at(0.5, Extend::Repeat)),
        linear([1.0, 0.0], [0.0, 1.0], all_at(0.5, Extend::Reflect)),
        Paint::Radial(Radial {
            c0: [1.0, 1.0],
            r0: 2.0,
            c1: [1.0, 1.0],
            r1: 2.0,
            line: color_line(Extend::Pad),
            transform: IDENTITY,
        }),
        // Both radii 0: every r(ω) is 0, even on the line through the
        // centres, which runs through pixel centres.
        Paint::Radial(Radial {
            c0: [0.5, 0.5],
            r0: 0.0,
            c1: [3.5, 3.5],
            r1: 0.0,
            line: color_line(Extend::Pad),
            transform: IDENTITY,
        }),
        // A transform that flattens the plane.
        Paint::Radial(Radial {
            c0: [1.0, 1.0],
            r0: 2.0,
            c1: [1.0, 1.0],
            r1: 4.0,
            line: color_line(Extend::Pad),
            transform: [1.0, 2.0, 2.0, 4.0, 0.0, 0.0],
        }),
        // Equal sweep angles repeated, even of one stop.
        Paint::Sweep(Sweep {
            center: [0.0, 0.0],
            start: 90.0,
            end: 90.0,
            line: ColorLine {
                stops: vec![Stop {
                    offset: 0.5,
                    color: [1.0; 4],
                }],
                extend: Extend::Repeat,
                interpolation: Interpolation::LinearPremultiplied,
            },
            transform: IDENTITY,
        }),
    ];
    for paint in paints {
        let picture = run(&[fill(paint.clone())], 4, 4, Space::Linear);
        assert!(picture.pixels.iter().all(|&v| v == 0), "{paint:?} drew");
    }
    // Every stop at one offset pads with the first below it and the last
    // from it on.
    let paint = linear([4.0, 0.0], [0.0, 1.0], all_at(0.5, Extend::Pad));
    let picture = run(&[fill(paint)], 4, 1, Space::Linear);
    assert_eq!(
        picture.pixels,
        [
            255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255
        ]
    );
}

#[test]
fn srgb_interpolations_mix_encoded_values() {
    let line = |interpolation| ColorLine {
        stops: vec![
            Stop {
                offset: 0.0,
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Stop {
                offset: 1.0,
                color: [0.0, 0.0, 1.0, 0.2],
            },
        ],
        extend: Extend::Pad,
        interpolation,
    };
    for interpolation in [
        Interpolation::SrgbStraight,
        Interpolation::SrgbPremultiplied,
        Interpolation::LinearPremultiplied,
    ] {
        for space in [Space::Srgb, Space::Linear] {
            let paint = Paint::Linear(Linear::two_point(
                [0.0, 0.0],
                [16.0, 0.0],
                line(interpolation),
                IDENTITY,
            ));
            let picture = run(&[fill(paint)], 16, 1, space);
            check(&picture, 0.75, |x, _| {
                let f = x / 16.0;
                let (a0, a1) = (1.0, 0.2);
                let a = a0 + (a1 - a0) * f;
                let (r, b) = match interpolation {
                    // Straight sRGB values, mixed, then premultiplied.
                    Interpolation::SrgbStraight => (1.0 - f, f),
                    // Premultiplied sRGB values, mixed, unpremultiplied.
                    Interpolation::SrgbPremultiplied => (a0 * (1.0 - f) / a, a1 * f / a),
                    Interpolation::LinearPremultiplied => {
                        let lr = a0 * (1.0 - f) / a;
                        let lb = a1 * f / a;
                        (encode(lr), encode(lb))
                    }
                };
                atlas_srgb([r * a, 0.0, b * a, a])
            });
        }
    }
}

#[test]
fn images_sample_bilinearly_in_premultiplied_values() {
    // 2 × 2 texels drawn over 8 × 8 pixels.
    let texels: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 128],
        [0, 0, 255, 255],
        [255, 255, 255, 0],
    ];
    let image = texture(2, 2, &texels.concat());
    let paint = Paint::Image(ImagePaint {
        image,
        transform: [4.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        extend: Extend::Pad,
    });
    let picture = run(&[fill(paint)], 8, 8, Space::Linear);
    let texel = |x: i64, y: i64| -> [f64; 4] {
        let t = texels[(y.clamp(0, 1) * 2 + x.clamp(0, 1)) as usize];
        let a = f64::from(t[3]) / 255.0;
        let c = |k: usize| decode(f64::from(t[k]) / 255.0) * a;
        [c(0), c(1), c(2), a]
    };
    check(&picture, 0.75, |x, y| {
        let (u, v) = (x / 4.0 - 0.5, y / 4.0 - 0.5);
        let (x0, y0) = (u.floor(), v.floor());
        let (fx, fy) = (u - x0, v - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let mut out = [0.0; 4];
        for (dx, dy, w) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let t = texel(x0 + dx, y0 + dy);
            for k in 0..4 {
                out[k] += t[k] * w;
            }
        }
        atlas(out)
    });
}

#[test]
fn limits_abandon_the_picture() {
    let push = || Op::Push(Group::new(Mode::SourceOver));
    let mut ops: Vec<Op> = (0..MAX_DEPTH).map(|_| push()).collect();
    ops.extend((0..MAX_DEPTH).map(|_| Op::Pop));
    assert!(execute(&ops, area(1, 1), Space::Linear, SIZE).is_ok());
    ops.insert(0, push());
    ops.push(Op::Pop);
    assert_eq!(
        execute(&ops, area(1, 1), Space::Linear, SIZE),
        Err(Error::Depth)
    );
    for (width, height) in [(4097, 1), (u32::MAX, u32::MAX)] {
        assert_eq!(
            execute(&[], area(width, height), Space::Linear, SIZE),
            Err(Error::Size)
        );
    }
    // Ten layers of a band's 4.096 × 32 pixels, which the least part of 64
    // rows still draws, take 20 MiB, or half where their content paints half
    // the width, over a picture with something in it.
    let whole = || fill(Paint::Solid([1.0; 4]));
    let nested = |content: Op, left: u64| {
        let mut ops = vec![whole()];
        ops.extend((0..10).flat_map(|_| [push(), content.clone()]));
        ops.extend((0..10).map(|_| Op::Pop));
        let mut surface = Surface::new(&ops, area(4096, 4096), Space::Linear, SIZE);
        surface.drawn = image_memory(SIZE) + MEMORY - left;
        surface.plan(&ops, &mut Work::new(SIZE)).map(|_| ())
    };
    assert_eq!(nested(whole(), 20 << 20), Ok(()));
    assert_eq!(nested(whole(), (20 << 20) - 1), Err(Error::Memory));
    let half = || Op::Fill {
        shape: Some(rectangle(1024.0, 0.0, 3072.0, 4096.0)),
        paint: Paint::Solid([1.0; 4]),
    };
    assert_eq!(nested(half(), 10 << 20), Ok(()));
    assert_eq!(nested(half(), (10 << 20) - 1), Err(Error::Memory));
    // Groups closed in turn free their layers.
    let mut ops = Vec::new();
    for _ in 0..8 {
        ops.extend([push(), whole(), Op::Pop]);
    }
    assert!(execute(&ops, area(1024, 1024), Space::Linear, SIZE).is_ok());
    // Images count too, each once, past what the size allows them beside.
    let image = Arc::new(Image::drawn(4096, 4096, Vec::new()));
    let draw = || Op::Fill {
        shape: None,
        paint: Paint::Image(ImagePaint {
            image: image.clone(),
            transform: IDENTITY,
            extend: Extend::Pad,
        }),
    };
    assert!(execute(&[draw(), draw()], area(1, 1), Space::Linear, SIZE).is_ok());
    let ops = [draw(), push(), whole(), Op::Pop];
    assert!(execute(&ops, area(1, 1), Space::Linear, SIZE).is_ok());
    assert_eq!(
        execute(&ops, area(1, 1), Space::Linear, 1.0),
        Err(Error::Memory)
    );
    // 388 × 2²⁰ pixel operations at 1.024 px: a 1.024² picture's own surface
    // and 386 whole fills of it, which count more to read.
    let ops: Vec<Op> = (0..386).map(|_| whole()).collect();
    assert!(execute(&ops, area(1024, 1024), Space::Linear, 1024.0).is_ok());
    let ops: Vec<Op> = (0..387).map(|_| whole()).collect();
    assert_eq!(
        execute(&ops, area(1024, 1024), Space::Linear, 1024.0),
        Err(Error::Work)
    );
    // Unbalanced ops.
    for ops in [
        vec![Op::Pop],
        vec![push()],
        vec![Op::Mask(MaskKind::Alpha)],
        vec![
            push(),
            Op::Mask(MaskKind::Alpha),
            Op::Mask(MaskKind::Alpha),
            Op::Pop,
        ],
    ] {
        assert_eq!(
            execute(&ops, area(1, 1), Space::Linear, SIZE),
            Err(Error::Unbalanced)
        );
    }
}

#[test]
fn a_fill_whose_lines_pass_the_limit_abandons_the_picture() {
    // A zigzag of n lines down a 1.024 px picture, each of which steps through
    // its rows.
    let zigzag = |n: i32| {
        let point = |i| [f64::from(i) / 50.0, f64::from(i % 2) * 1024.0];
        polygon(&(0..n).map(point).collect::<Vec<_>>())
    };
    let walked = |n| zigzag(n).work(&area(1024, 1024));
    let draw = |shape: Shape, size: f32| {
        let op = Op::Fill {
            shape: Some(shape),
            paint: Paint::Solid([1.0; 4]),
        };
        execute(&[op], area(1024, 1024), Space::Linear, size).map(|_| ())
    };
    // 1.000 lines fill a picture drawn at 1.024 px per em, but not one at 16 px.
    assert!(walked(1_000) < max_work(1024.0) && walked(1_000) > max_work(16.0));
    assert_eq!(draw(zigzag(1_000), 1024.0), Ok(()));
    assert_eq!(draw(zigzag(1_000), 16.0), Err(Error::Work));
    // 400.000 lines pass the limit at any size, as a clip too.
    for size in [2048.0, 4096.0, 1e6] {
        assert!(walked(400_000) > max_work(size));
        assert_eq!(draw(zigzag(400_000), size), Err(Error::Work));
    }
    let mut clipped = Group::new(Mode::SourceOver);
    clipped.clip = Some(zigzag(400_000));
    let whole = fill(Paint::Solid([1.0; 4]));
    let ops = [Op::Push(clipped), whole, Op::Pop];
    assert_eq!(
        execute(&ops, area(1024, 1024), Space::Linear, 2048.0),
        Err(Error::Work)
    );
}

#[test]
fn each_band_after_the_first_counts_a_shape_s_pieces_again() {
    // A bar 7,5 px wide and of all the rows, with `more` points along its top,
    // where they add nothing to the rows and columns its lines cross.
    let taken = |more: usize, rows: u32| {
        let top = (0..=more).map(|i| [7.5 * i as f64 / 2000.0, 0.0]);
        let bottom = f64::from(rows);
        let points = top.chain([[7.5, 0.0], [7.5, bottom], [0.0, bottom]]);
        let op = Op::Fill {
            shape: Some(polygon(&points.collect::<Vec<_>>())),
            paint: Paint::Solid([1.0; 4]),
        };
        work(&[op], area(16, rows), Space::Linear, SIZE, Work::new(SIZE)).unwrap()
    };
    // Reading the shape counts each once, however many rows it covers, and each
    // band after the first counts every eight.
    let more = |rows| taken(2000, rows) - taken(0, rows);
    assert_eq!(more(BAND as u32 - 1), 2000);
    assert_eq!(more(10 * BAND as u32), 2000 + 10 * 2000 / 8);
}

#[test]
fn long_thin_shapes_stay_far_within_the_picture_limit() {
    // A line 2 px high through `points`.
    let thin = |points: Vec<[f64; 2]>| {
        let edge = |down: f64| points.iter().map(move |&[x, y]| [x, y + down]);
        let around = edge(0.0).chain(edge(2.0).rev());
        Op::Fill {
            shape: Some(polygon(&around.collect::<Vec<_>>())),
            paint: Paint::Solid([0.0, 0.0, 0.0, 1.0]),
        }
    };
    let diagonals = |count: u32, side: f64| -> Vec<Op> {
        let line = |i: u32| thin(vec![[0.0, 3.0 * f64::from(i)], [side, side]]);
        (0..count).map(line).collect()
    };
    let graph = |of: usize| {
        let at = |i: usize| [i * 64, (i * 37 + of * 11) % 64 * 64].map(|v| v as f64);
        thin((0..=64).map(at).collect())
    };
    for (ops, side) in [
        (diagonals(6, 4096.0), 4096),
        ((0..8).map(graph).collect(), 4096),
        (diagonals(70, 512.0), 512),
    ] {
        let size = side as f32;
        let taken = work(&ops, area(side, side), Space::Linear, size, Work::new(size)).unwrap();
        assert!(taken < max_work(size) / 4, "{side}: {taken}");
    }
}

#[test]
fn a_shape_resolves_only_the_rows_its_layer_holds() {
    // A mask of 2 rows leaves a group's content 2 of its 64.
    let (tall, mask) = (
        rectangle(0.0, 0.0, 63.5, 64.0),
        rectangle(0.0, 10.0, 63.5, 12.0),
    );
    let solid = |shape: &Shape| Op::Fill {
        shape: Some(shape.clone()),
        paint: Paint::Solid([1.0; 4]),
    };
    let ops = [
        Op::Push(Group::new(Mode::SourceOver)),
        solid(&tall),
        Op::Mask(MaskKind::Alpha),
        solid(&mask),
        Op::Pop,
    ];
    let walk = |shape: &Shape| {
        shape.work(&Raster {
            y: 10,
            ..area(64, 2)
        })
    };
    // Reading the operations, the surface, both shapes' steps there, and the
    // 2 rows of both layers cleared and covered, then composited.
    let read = plan::reading(&ops);
    assert_eq!(
        work(&ops, area(64, 64), Space::Linear, SIZE, Work::new(SIZE)),
        Ok(read + 64 * 64 + walk(&tall) + walk(&mask) + 5 * 2 * 64)
    );
}

#[test]
fn each_paint_and_mode_counts_what_it_costs() {
    let solid = Paint::Solid([1.0; 4]);
    let image = |transform| {
        Paint::Image(ImagePaint {
            image: texture(1, 1, &[255; 4]),
            transform,
            extend: Extend::Pad,
        })
    };
    let turned = image([0.0, 1.0, -1.0, 0.0, 0.0, 0.0]);
    let line = |stops: usize, extend| ColorLine {
        stops: (0..stops)
            .map(|i| Stop {
                offset: i as f32,
                color: [1.0; 4],
            })
            .collect(),
        extend,
        interpolation: Interpolation::SrgbStraight,
    };
    let linear = |stops, extend| {
        Paint::Linear(Linear::two_point(
            [0.0; 2],
            [8.0, 0.0],
            line(stops, extend),
            IDENTITY,
        ))
    };
    let sweep = Paint::Sweep(Sweep {
        center: [4.0, 2.0],
        start: 0.0,
        end: 360.0,
        line: line(2, Extend::Pad),
        transform: IDENTITY,
    });
    // Of 8 × 4 pixels, without reading them and the picture's own.
    let of = |ops: &[Op]| {
        work(ops, area(8, 4), Space::Linear, SIZE, Work::new(SIZE)).unwrap()
            - 32
            - plan::reading(ops)
    };
    for (paint, each) in [
        (solid.clone(), 1),
        (linear(13, Extend::Pad), 1),
        (linear(14, Extend::Pad), 2),
        (linear(254, Extend::Pad), 3),
        (linear(2, Extend::Repeat), 2),
        (sweep, 3),
        (image(IDENTITY), 1),
        (turned.clone(), 8),
    ] {
        assert_eq!(of(&[fill(paint.clone())]), each * 32, "{paint:?}");
    }
    // A shape counts its steps and, once for its coverage and its colour, all
    // eight pixels of each block that holds some of it.
    let bar = rectangle(0.0, 0.0, 1.5, 4.0);
    let walk = bar.work(&bar.pixels());
    for (paint, each) in [(solid.clone(), 1), (linear(2, Extend::Pad), 1), (turned, 8)] {
        let shaped = Op::Fill {
            shape: Some(bar.clone()),
            paint,
        };
        assert_eq!(of(&[shaped]), walk + each * 32);
    }
    // A layer and its fill, and its composite.
    for (mode, each) in [(Mode::Xor, 3), (Mode::Multiply, 4), (Mode::Saturation, 4)] {
        let ops = [Op::Push(Group::new(mode)), fill(solid.clone()), Op::Pop];
        assert_eq!(of(&ops), each * 32, "{mode:?}");
    }
}

#[test]
fn a_picture_without_pixels_is_empty() {
    let ops = [fill(Paint::Solid([1.0; 4]))];
    for (width, height) in [(0, 0), (0, 3), (3, 0)] {
        let size = area(width, height);
        let picture = execute(&ops, size, Space::Linear, SIZE).unwrap();
        assert_eq!((picture.width, picture.height), (width, height));
        assert!(picture.pixels.is_empty());
        assert_eq!(
            image(&ops, size, SIZE, 0, &mut Work::new(SIZE)),
            Ok(Vec::new())
        );
    }
}

#[test]
fn a_picture_drawn_in_bands_is_the_one_drawn_whole() {
    let mut seed = 0x2545_f491_u32;
    let mut random = |range: f64| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed % 1_000_000) / 1e6 * range - 20.0
    };
    let mut star = |rule| {
        let points = (0..31).map(|_| [random(150.0), random(140.0)]);
        Some(shape(&[&points.collect::<Vec<_>>()], rule))
    };
    let paint = |color| Paint::Solid(color);
    let mut ops = vec![
        Op::Fill {
            shape: star(FillRule::NonZero),
            paint: paint([0.9, 0.3, 0.1, 0.8]),
        },
        Op::Push(Group {
            opacity: 0.6,
            mode: Mode::Multiply,
            clip: star(FillRule::EvenOdd),
            filter: None,
        }),
        Op::Fill {
            shape: star(FillRule::EvenOdd),
            paint: paint([0.2, 0.7, 0.5, 0.9]),
        },
        Op::Mask(MaskKind::Luminance),
        Op::Fill {
            shape: star(FillRule::NonZero),
            paint: paint([1.0, 1.0, 1.0, 0.7]),
        },
        Op::Pop,
    ];
    // Groups that start and end in any band, one in another.
    for k in 0..12 {
        let (x, y) = (random(90.0), random(110.0));
        let shape = |inset| Some(rectangle(x + inset, y, x + 30.0, y + 9.0 * f64::from(k)));
        let group = |opacity, mode| {
            Op::Push(Group {
                opacity,
                ..Group::new(mode)
            })
        };
        let solid = |inset, color| Op::Fill {
            shape: shape(inset),
            paint: paint(color),
        };
        ops.extend([
            group(0.9, Mode::Difference),
            solid(0.5, [0.8, 0.2, f32::from(k as u8) / 12.0, 0.6]),
            group(0.7, Mode::SourceAtop),
            solid(5.0, [0.1, 0.9, 0.4, 1.0]),
            Op::Pop,
            Op::Pop,
        ]);
    }
    // A filter makes the picture draw whole, here one that paints nothing
    // an eight-bit value shows.
    let faint = filter::Kind::Flood {
        color: [0.0, 0.0, 0.0, 1e-7],
    };
    let mut filtered = Group::new(Mode::SourceOver);
    filtered.filter = Some(Arc::new(square_filter(4, vec![faint])));
    let whole: Vec<Op> = ops
        .iter()
        .cloned()
        .chain([Op::Push(filtered), Op::Pop])
        .collect();
    for (x, y, width, height) in [(0, 0, 100, 97), (3, -5, 90, 64), (-9, 30, 40, 33)] {
        let area = Raster {
            x,
            y,
            width,
            height,
        };
        for space in [Space::Linear, Space::Srgb] {
            let draw = |ops| execute(ops, area, space, SIZE).unwrap();
            assert!(draw(&ops) == draw(&whole), "{area:?}, {space:?}");
        }
    }
}

#[test]
fn a_layer_that_changes_nothing_draws_as_one_that_is_held() {
    // Content over pixels nothing has painted, under a clip that covers
    // it whole, draws into the layer below; under a mask of 1 it keeps its
    // own.
    let solid = |x0, color| Op::Fill {
        shape: Some(rectangle(x0, 1.25, x0 + 6.5, 9.5)),
        paint: Paint::Solid(color),
    };
    let group = |clip| {
        Op::Push(Group {
            opacity: 1.0,
            mode: Mode::SourceOver,
            clip,
            filter: None,
        })
    };
    let ops = |mask: bool| {
        let mut ops = vec![
            solid(1.5, [0.9, 0.3, 0.1, 0.8]),
            group(Some(rectangle(10.0, 0.0, 24.0, 12.0))),
            solid(11.5, [0.2, 0.7, 0.5, 0.9]),
            solid(14.25, [0.6, 0.1, 0.4, 0.5]),
        ];
        if mask {
            ops.extend([Op::Mask(MaskKind::Alpha), fill(Paint::Solid([1.0; 4]))]);
        }
        ops.push(Op::Pop);
        ops
    };
    for space in [Space::Linear, Space::Srgb] {
        let layers = |ops: &[Op]| {
            let layer = |step: &&plan::Step| matches!(step, plan::Step::Layer { .. });
            let plan = plan(ops, area(24, 12), space);
            plan.scene.steps.iter().filter(layer).count()
        };
        assert_eq!((layers(&ops(false)), layers(&ops(true))), (0, 2));
        assert_eq!(
            run(&ops(false), 24, 12, space),
            run(&ops(true), 24, 12, space)
        );
    }
}

#[test]
fn tiles_of_one_colour_draw_as_their_pixels_do() {
    let solid = |c: f32, a| Paint::Solid([c, 0.5, 1.0 - c, a]);
    let gradient = |a| {
        let stops = [(0.0, [1.0, 0.0, 0.2, a]), (1.0, [0.0, 0.3, 1.0, a])];
        let line = ColorLine {
            stops: stops.map(|(offset, color)| Stop { offset, color }).into(),
            extend: Extend::Reflect,
            interpolation: Interpolation::SrgbStraight,
        };
        Paint::Linear(Linear::two_point([5.0, 3.0], [61.0, 20.0], line, IDENTITY))
    };
    let within = |[x0, y0, x1, y1]: [f64; 4], paint| Op::Fill {
        shape: Some(rectangle(x0, y0, x1, y1)),
        paint,
    };
    // Grounds of a colour, and of a gradient, that end within a tile, and each
    // kind of group over both and over nothing.
    let grounds = [
        within([0.0, 0.0, 40.0, 20.0], solid(0.2, 1.0)),
        within([48.0, 0.0, 84.5, 24.0], gradient(1.0)),
    ];
    let group = |opacity, mode, mask: Option<MaskKind>| {
        let mut ops = vec![
            Op::Push(Group {
                opacity,
                ..Group::new(mode)
            }),
            within([3.0, 0.0, 70.0, 16.0], solid(0.9, 0.7)),
            within([24.0, 8.0, 128.0, 24.0], gradient(0.6)),
            within([32.0, 0.0, 64.0, 24.0], solid(0.4, 1.0)),
        ];
        if let Some(kind) = mask {
            ops.extend([
                Op::Mask(kind),
                within([0.0, 0.0, 100.0, 17.0], solid(0.6, 0.5)),
                within([48.0, 0.0, 128.0, 24.0], gradient(0.8)),
            ]);
        }
        ops.push(Op::Pop);
        ops
    };
    // Nothing, through half a pixel of each row of each tile. It changes no pixel, but
    // a tile then holds its own.
    let comb = {
        let tooth = |x: f64| [[x, 0.0], [x, 27.0], [x + 0.5, 27.0], [x + 0.5, 0.0]];
        let teeth: Vec<[[f64; 2]; 4]> = (0..8).map(|x| tooth(f64::from(x * 16))).collect();
        let slices: Vec<&[[f64; 2]]> = teeth.iter().map(|t| t.as_slice()).collect();
        Op::Fill {
            shape: Some(shape(&slices, FillRule::NonZero)),
            paint: solid(0.0, 0.0),
        }
    };
    for ops in [
        group(1.0, Mode::SourceOver, None),
        group(0.5, Mode::SourceOver, None),
        group(1.0, Mode::SourceOver, Some(MaskKind::Alpha)),
        group(0.8, Mode::SourceOver, Some(MaskKind::Luminance)),
        group(1.0, Mode::SourceIn, None),
        group(0.6, Mode::Multiply, Some(MaskKind::Alpha)),
    ] {
        let ops = [&grounds[..], &ops].concat();
        let whole = drawn_in(32, &ops, area(128, 27), Space::Srgb);
        let held = ops.iter().flat_map(|op| match op {
            Op::Pop => vec![op.clone()],
            _ => vec![op.clone(), comb.clone()],
        });
        let held: Vec<Op> = held.collect();
        let same = whole == drawn_in(32, &held, area(128, 27), Space::Srgb);
        assert!(same, "{ops:?}, each pixel alone");
        // A tile is of one colour too where the picture has a part of it alone.
        for x in (0..125).step_by(5) {
            let column = Raster {
                x,
                width: 5,
                ..area(128, 27)
            };
            let from = 4 * x as usize;
            let own = whole
                .chunks_exact(4 * 128)
                .flat_map(|row| &row[from..from + 20]);
            let alone = drawn_in(32, &ops, column, Space::Srgb);
            assert!(own.eq(&alone), "{ops:?}, from {x} on");
        }
    }
    // A ground does leave tiles of one colour.
    let ops = [fill(solid(0.2, 1.0))];
    let plan = plan(&ops, area(128, 32), Space::Srgb);
    let mut emit = |band: &Tiles, _: &mut Vec<tiles::Pixels>| {
        assert!(matches!(band.tile([7, 3]), Tile::One([0.2, 0.5, 0.8, 1.0])));
    };
    draw(
        &plan,
        &mut Images::default(),
        &mut Drawer::default(),
        &mut PaintScratch::default(),
        &mut emit,
    )
    .unwrap();
}

#[test]
fn a_group_is_transparent_past_its_content() {
    // Its layer ends within a tile, all it has of which the content covers, and its
    // composite reaches further.
    let white = Op::Fill {
        shape: Some(rectangle(0.0, 0.0, 20.0, 11.0)),
        paint: Paint::Solid([1.0; 4]),
    };
    for mode in [
        Mode::Source,
        Mode::SourceIn,
        Mode::DestinationIn,
        Mode::DestinationAtop,
    ] {
        let ground = fill(Paint::Solid([0.2, 0.5, 0.8, 1.0]));
        let ops = [ground, Op::Push(Group::new(mode)), white.clone(), Op::Pop];
        let picture = run(&ops, 40, 20, Space::Srgb);
        for (i, pixel) in picture.pixels.chunks_exact(4).enumerate() {
            let within = i % 40 < 20 && i / 40 < 11;
            assert_eq!(pixel != [0; 4], within, "{mode:?}, pixel {i}");
        }
    }
}

#[test]
fn images_repeat_and_reflect_past_their_edges() {
    // Texels red, green, blue, drawn one per pixel from x = 0.
    let texels = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    let image = texture(3, 1, &texels.concat());
    let row = |extend: Extend| {
        let paint = Paint::Image(ImagePaint {
            image: image.clone(),
            transform: IDENTITY,
            extend,
        });
        let picture = run(&[fill(paint)], 9, 1, Space::Srgb);
        picture
            .pixels
            .chunks_exact(4)
            .map(|p| p.iter().position(|&v| v == 255).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(row(Extend::Repeat), [0, 1, 2, 0, 1, 2, 0, 1, 2]);
    assert_eq!(row(Extend::Reflect), [0, 1, 2, 2, 1, 0, 0, 1, 2]);
    assert_eq!(row(Extend::Pad), [0, 1, 2, 2, 2, 2, 2, 2, 2]);
    // Extreme and degenerate coordinates stay in bounds without overflowing or
    // introducing NaN pixels, both upright and turned.
    for transform in [
        [1.0, 0.0, 0.0, 1.0, -1e17, -1e17],
        [1e-200, 0.0, 0.0, 1e-200, 0.0, 0.0],
        [1e-200, 1e-200, -1e-200, 1e-200, 0.0, 0.0],
        [0.0, 1.0, -1.0, 0.0, -1e17, 1e17],
    ] {
        for extend in [Extend::Pad, Extend::Repeat, Extend::Reflect] {
            let paint = Paint::Image(ImagePaint {
                image: image.clone(),
                transform,
                extend,
            });
            let picture = run(&[fill(paint)], 16, 4, Space::Srgb);
            assert_eq!(picture.pixels.len(), 16 * 4 * 4);
        }
    }
    let empty = Arc::new(Image::drawn(0, 0, Vec::new()));
    let picture = run(
        &[fill(Paint::Image(ImagePaint {
            image: empty,
            transform: IDENTITY,
            extend: Extend::Repeat,
        }))],
        8,
        2,
        Space::Srgb,
    );
    assert!(picture.pixels.iter().all(|&b| b == 0));
}

#[test]
fn the_picture_limit_scales_with_its_size() {
    assert_eq!(max_work(16.0), (1 << 22) + (16 << 17) + (256 << 8));
    assert_eq!(max_work(15.2), max_work(16.0));
    assert_eq!(max_work(f32::NAN), 1 << 22);
    assert!(max_work(2648.0) < MAX_WORK);
    assert_eq!(max_work(2649.0), MAX_WORK);
    assert_eq!(max_work(1e9), MAX_WORK);
    // The heaviest picture known of a real font draws at each size with a
    // quarter of its work to spare (`docs/design.md`, Margins of real fonts).
    for (size, heaviest) in [
        (8.0, 2_545_954),
        (20.0, 3_264_032),
        (256.0, 23_095_951),
        (1024.0, 222_855_016),
        (2900.0, 1_605_659_876),
    ] {
        assert!(max_work(size) > heaviest / 4 * 5, "{size}");
    }
    // At 16 px a 64² picture takes its own surface and 1.538 whole fills
    // of it, within 6.356.992 pixel operations, and not 1.539; at 1.024 px
    // all.
    let whole = || fill(Paint::Solid([1.0; 4]));
    let fills = |n| (0..n).map(|_| whole()).collect::<Vec<Op>>();
    let drawn = |n, size| execute(&fills(n), area(64, 64), Space::Linear, size).map(|_| ());
    assert_eq!(drawn(1538, 16.0), Ok(()));
    assert_eq!(drawn(1539, 16.0), Err(Error::Work));
    assert_eq!(drawn(1539, 1024.0), Ok(()));
    let taken = |n| {
        work(
            &fills(n),
            area(64, 64),
            Space::Srgb,
            1024.0,
            Work::new(1024.0),
        )
        .unwrap()
    };
    assert!(taken(1538) <= max_work(16.0) && taken(1539) > max_work(16.0));
    // A picture whose own surface passes it draws nothing.
    assert_eq!(
        execute(&[], area(4096, 4096), Space::Linear, 16.0).map(|_| ()),
        Err(Error::Work)
    );
}

/// A shape covers a tile as it covers those pixels of the whole picture, along
/// edges slanted any way, past the picture's sides, and longer than the lines
/// that the rasteriser takes.
#[test]
fn a_shape_covers_a_tile_as_it_does_the_whole() {
    let turned = |[x, y]: [f64; 2], radius: f64, corners: u32, angle: f64| {
        let corner = |i| {
            let (sin, cos) =
                (angle + f64::from(i) * std::f64::consts::TAU / f64::from(corners)).sin_cos();
            [x + radius * cos, y + radius * sin]
        };
        polygon(&(0..corners).map(corner).collect::<Vec<_>>())
    };
    let shapes = [
        turned([60.0, 40.0], 38.0, 5, 0.1),
        turned([10.0, 70.0], 90.0, 4, 0.3),
        turned([60.0, 40.0], 5.0, 7, 0.9),
        // One whose edges are 3.000 px long, whole in a picture this wide,
        // and one of 100.000.
        polygon(&[[2.0, 3.0], [3000.0, 70.0], [2990.0, 85.5], [5.0, 30.25]]),
        turned([70_000.0, 30.0], 70_710.0, 4, 0.01),
    ];
    for (shape, width) in shapes.into_iter().zip([120, 120, 120, 3000, 120]) {
        {
            let ops = [Op::Fill {
                shape: Some(shape.clone()),
                paint: Paint::Solid([1.0; 4]),
            }];
            let draw = |area| execute(&ops, area, Space::Srgb, SIZE).unwrap().pixels;
            let whole = draw(area(width, 90));
            assert!(whole.iter().any(|v| !matches!(v, 0 | 255)));
            for [x, y] in [[0, 0], [7, 13], [40, 32], [83, 50], [89, 1]] {
                let tile = draw(Raster {
                    x,
                    y,
                    width: 31,
                    height: 40,
                });
                for (row, tile) in tile.chunks(4 * 31).enumerate() {
                    let at = 4 * ((y as usize + row) * width as usize + x as usize);
                    assert!(tile == &whole[at..][..4 * 31], "{shape:?} at {x}, {y}");
                }
            }
        }
    }
}

/// Encoded images draw alike whether the memory holds them all, or they take
/// turns in a picture of one part or of two that share the decoding work; and
/// one that the layers leave no room for is left out alone.
#[test]
fn images_past_the_memory_take_turns() {
    const ANY: u64 = 1 << 40;
    let encoded = |side: u32, seed: u32| {
        let texel = |i: u32| {
            let [r, g, b, _] = (i + seed).wrapping_mul(0x9e37_79b1).to_be_bytes();
            [r, g, b, 90]
        };
        let texels: Vec<u8> = (0..side * side).flat_map(texel).collect();
        fill(Paint::Image(ImagePaint {
            image: texture(side, side, &texels),
            transform: IDENTITY,
            extend: Extend::Pad,
        }))
    };
    // What `ops` draw over 200 × 200 pixels where `left` bytes of the memory
    // are, with `images`, or with `work` for them; and the work these took.
    let draw = |ops: &[Op], left: u64, images: &mut Images| {
        let mut surface = Surface::new(ops, area(200, 200), Space::Srgb, SIZE);
        surface.drawn = image_memory(SIZE) + MEMORY - left;
        let parts = surface.plan(ops, &mut Work::new(SIZE))?;
        let mut pixels = vec![0; 200 * 200 * 4];
        let rows = pixels.chunks_exact_mut(200 * 4);
        let done = surface.draw(
            ops,
            parts,
            images,
            (&mut Drawer::default(), &mut PaintScratch::default()),
            Form::Srgb,
            true,
            rows,
        );
        done.map(|()| (pixels, images.work.spent()))
    };
    let drawn = |ops: &[Op], left, work| draw(ops, left, &mut Images::new(image::Work::new(work)));
    // Twelve images of 160.000 bytes, the last drawn twice.
    let mut ops: Vec<Op> = (0..12).map(|seed| encoded(200, seed)).collect();
    ops.push(ops[11].clone());
    let (all, once) = drawn(&ops, 4 << 20, ANY).unwrap();
    assert_eq!(drawn(&ops, 1 << 20, once), Ok((all, once)));
    // Two layers of 640.000 bytes fit beside one image in halves.
    let nest = |ops: &[Op]| {
        let push = || Op::Push(Group::new(Mode::Multiply));
        let ground = fill(Paint::Solid([0.9, 0.8, 0.7, 1.0]));
        let mut nested = vec![ground.clone(), push(), ground, push()];
        nested.extend_from_slice(ops);
        nested.extend([Op::Pop, Op::Pop]);
        nested
    };
    let (all, _) = drawn(&nest(&ops), 4 << 20, ANY).unwrap();
    assert_eq!(drawn(&nest(&ops), 1 << 20, 2 * once), Ok((all, 2 * once)));
    // All twelve fit beside four layers of a part's 25 rows, but not of a band's
    // 32: the parts then draw the images decoded once.
    let deep = nest(&nest(&ops));
    let (all, _) = drawn(&deep, 4 << 20, ANY).unwrap();
    assert_eq!(drawn(&deep, 2_260_000, once), Ok((all, once)));
    // An image that half of the work has no room for draws in neither half.
    let (all, _) = drawn(&nest(&ops[..11]), 4 << 20, ANY).unwrap();
    let (fewer, _) = drawn(&nest(&ops), 1 << 20, 2 * once - 2).unwrap();
    assert!(all == fewer);
    let mut ops: Vec<Op> = [100, 200, 60].map(|side| encoded(side, 0)).into();
    let (all, _) = drawn(&ops, 100_000, ANY).unwrap();
    ops.remove(1);
    assert!(all == drawn(&ops, 100_000, ANY).unwrap().0);
    // One that a drawing decoded makes room for what the next needs.
    let mut images = Images::default();
    let ops = [encoded(200, 0)];
    let Op::Fill { paint, .. } = &ops[0] else {
        unreachable!()
    };
    let Paint::Image(ImagePaint { image, .. }) = paint else {
        unreachable!()
    };
    for (ops, left, held) in [(&ops[..], 4 << 20, 1), (&[], 160_000, 1), (&[], 159_999, 0)] {
        draw(ops, left, &mut images).unwrap();
        assert_eq!(Arc::strong_count(image), 1 + held, "{left}");
    }
}

/// The pixels that `ops` draw into an image, beside `drawn` bytes of those drawn
/// beforehand, its own among them.
fn image(
    ops: &[Op],
    area: Raster,
    size: f32,
    drawn: u64,
    work: &mut Work,
) -> Result<Vec<u8>, Error> {
    let parts = [(area, [0; 2])];
    let planned = Planned::new(
        ops,
        &parts,
        Space::Srgb,
        size,
        Some([drawn, 0]),
        PlanLimits::DEFAULT,
        work,
    )?;
    let row = area.width as usize * 4;
    let (mut pixels, bytes) = (Vec::new(), row * area.height as usize);
    let images = &mut Images::default();
    planned.draw(
        images,
        (&mut Drawer::default(), &mut PaintScratch::default()),
        Form::Straight,
        &mut pixels,
        bytes,
        row,
    )?;
    Ok(pixels)
}

#[test]
fn ops_draw_into_straight_images_within_the_pictures_budget() {
    let ops = [fill(Paint::Solid([1.0, 0.5, 0.0, 0.5]))];
    let mut spent = Work::new(SIZE);
    spent.spend(10).unwrap();
    let pixels = image(&ops, area(2, 1), SIZE, 8, &mut spent).unwrap();
    assert_eq!(pixels, [255, 128, 0, 128, 255, 128, 0, 128]);
    // The 10 spent, reading the fill, the 8 pixels of the block that holds
    // the image's own 2, and those of the fill's.
    let read = plan::reading(&ops);
    assert_eq!(spent.spent, 10 + read + 2 * 8);
    // The rows of its surface alive count against the memory past the
    // picture's own, of 100 pixels for one 10 px large, beside the images
    // alive past what that size allows them.
    let mut work_10 = Work::new(10.0);
    let parts = [(area(2, 1), [0; 2])];
    let planned = Planned::new(
        &ops,
        &parts,
        Space::Srgb,
        10.0,
        Some([0; 2]),
        PlanLimits::DEFAULT,
        &mut work_10,
    );
    assert_eq!(planned.unwrap().surfaces[0].0.uncounted, 100);
    let most = MEMORY + image_memory(10.0);
    let surface_fits = |width, drawn| {
        let surface = Surface {
            drawn,
            uncounted: 100,
            ..Surface::new(&ops, area(width, 1), Space::Srgb, 10.0)
        };
        surface.plan(&ops, &mut Work::new(10.0)).map(|_| ())
    };
    assert_eq!(surface_fits(100, most), Ok(()));
    assert_eq!(surface_fits(101, most - 16), Ok(()));
    assert_eq!(surface_fits(101, most - 15), Err(Error::Memory));
    assert_eq!(surface_fits(1, most + 1), Err(Error::Memory));
    // Images drawn beforehand may take at most `max_image` together.
    let cap = max_image(10.0);
    assert_eq!(
        image(&ops, area(1, 1), 10.0, cap, &mut Work::new(10.0)).map(|_| ()),
        Ok(())
    );
    assert_eq!(
        image(&ops, area(1, 1), 10.0, cap + 1, &mut Work::new(10.0)).map(|_| ()),
        Err(Error::Memory)
    );
    // Work already spent counts against the picture's limit.
    let mut spent = Work::new(SIZE);
    spent.spend(MAX_WORK - 1).unwrap();
    let refused = work(&ops, area(2, 1), Space::Srgb, SIZE, spent);
    assert_eq!(refused, Err(Error::Work));
}

/// The images that a picture draws beforehand, one inside another, one's parts
/// by the same ops, are planned before any of them draws, each once.
#[test]
fn images_draw_before_the_picture_that_shows_them() {
    let shown = |image: &Arc<Image>, x: f64| Op::Fill {
        shape: Some(rectangle(x, 0.0, x + f64::from(image.size().width), 1.0)),
        paint: Paint::Image(ImagePaint {
            image: image.clone(),
            transform: [1.0, 0.0, 0.0, 1.0, x, 0.0],
            extend: Extend::Pad,
        }),
    };
    let solid = |x0, x1, color| Op::Fill {
        shape: Some(rectangle(x0, 0.0, x1, 1.0)),
        paint: Paint::Solid(color),
    };
    let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    let ops = vec![solid(0.0, 1.0, red)];
    let parts = vec![(area(2, 1), [0; 2])];
    let inner_ops = ops.clone();
    let inner = Arc::new(Image::drawn(2, 1, vec![Drawing { ops, parts }]));
    // The pixels 1 and 0 of the inner image, and then blue ones.
    let at = |x| Raster { x, ..area(1, 1) };
    let ops = vec![shown(&inner, 0.0)];
    let shared = Drawing {
        ops,
        parts: vec![(at(1), [0, 0]), (at(0), [1, 0])],
    };
    let ops = vec![solid(0.0, 9.0, blue)];
    let parts = vec![(area(2, 1), [2, 0])];
    let last = Drawing { ops, parts };
    let outer = Arc::new(Image::drawn(4, 1, vec![shared.clone(), last.clone()]));
    let ops = [shown(&outer, 0.0), shown(&outer, 4.0)];
    let picture = run(&ops, 8, 1, Space::Srgb);
    let [clear, red, blue] = [[0; 4], [255, 0, 0, 255], [0, 0, 255, 255]];
    assert_eq!(
        picture.pixels,
        [clear, red, blue, blue, clear, red, blue, blue].concat()
    );
    let taken = |ops: &[Op], pixels| {
        let work = &mut Work::new(SIZE);
        let surface = Surface::new(ops, pixels, Space::Srgb, SIZE);
        surface.plan(ops, work).unwrap();
        work.spent
    };
    let all = taken(&inner_ops, area(2, 1))
        + taken(&shared.ops, at(1))
        + taken(&shared.ops, at(0))
        + taken(&last.ops, area(2, 1))
        + taken(&ops, area(8, 1));
    let mut left = Work::new(SIZE);
    left.spend(left.limit - all).unwrap();
    let prepared = |work| prepare(&ops, area(8, 1), Space::Srgb, SIZE, work).map(|_| ());
    assert_eq!(prepared(left), Ok(()));
    left.spend(1).unwrap();
    assert_eq!(prepared(left), Err(Error::Work));
    // A part drawn to the left of another leaves the right part's pixels as
    // they were, even across identical rows where the left part copies the row
    // above it.
    let (red_f, green_f, blue_f) = (
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    );
    let right = Drawing {
        ops: vec![
            Op::Fill {
                shape: Some(rectangle(0.0, 0.0, 3.0, 1.0)),
                paint: Paint::Solid(red_f),
            },
            Op::Fill {
                shape: Some(rectangle(0.0, 1.0, 3.0, 2.0)),
                paint: Paint::Solid(green_f),
            },
        ],
        parts: vec![(area(3, 2), [3, 0])],
    };
    let left_part = Drawing {
        ops: vec![fill(Paint::Solid(blue_f))],
        parts: vec![(area(3, 2), [0, 0])],
    };
    let split = Arc::new(Image::drawn(6, 2, vec![right, left_part]));
    let picture = run(
        &[fill(Paint::Image(ImagePaint {
            image: split,
            transform: IDENTITY,
            extend: Extend::Pad,
        }))],
        6,
        2,
        Space::Srgb,
    );
    let [red, green, blue] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    assert_eq!(
        picture.pixels,
        [
            blue, blue, blue, red, red, red, //
            blue, blue, blue, green, green, green,
        ]
        .concat()
    );
}

/// An image's pixels exist from when those that it shows have drawn until what
/// shows it has, so that a chain of any length takes the memory of two.
#[test]
fn a_chain_of_images_takes_the_memory_of_two() {
    let shown = |images: Vec<Arc<Image>>| -> Vec<Op> {
        let paint = |image| {
            fill(Paint::Image(ImagePaint {
                image,
                transform: IDENTITY,
                extend: Extend::Pad,
            }))
        };
        images.into_iter().map(paint).collect()
    };
    // Images of 20 MiB, of which the pictures of a pixel may hold 56 MiB, that
    // draw their first pixel.
    let image = |ops| {
        let parts = vec![(area(1, 1), [0; 2])];
        Arc::new(Image::drawn(2560, 2048, vec![Drawing { ops, parts }]))
    };
    let red = || image(vec![fill(Paint::Solid([1.0, 0.0, 0.0, 1.0]))]);
    let draw = |ops: &[Op]| {
        let prepared = prepare(ops, area(1, 1), Space::Srgb, 1.0, Work::new(1.0))?;
        prepared.picture(Images::default())
    };
    let chain = shown(vec![
        (0..4).fold(red(), |inner, _| image(shown(vec![inner]))),
    ]);
    let (picture, peak) = peak_while(|| draw(&chain));
    assert_eq!(picture.unwrap().pixels, [255, 0, 0, 255]);
    assert!(peak < 41 << 20, "{peak} bytes");
    // Two inside one are alive beside it.
    let pair = shown(vec![image(shown(vec![red(), red()]))]);
    assert_eq!(draw(&pair), Err(Error::Memory));
}

/// A filter of `kinds` over the first `side` × `side` pixels, in linear
/// light.
fn square_filter(side: i32, kinds: Vec<filter::Kind>) -> Filter {
    let region = [0, 0, side, side];
    Filter {
        region,
        primitives: kinds
            .into_iter()
            .map(|kind| filter::Primitive {
                kind,
                subregion: region,
                space: Space::Linear,
            })
            .collect(),
    }
}

/// Ops whose whole fill the filter of `kinds` draws over the first `side` ×
/// `side` pixels.
fn filter_ops(side: u32, kinds: Vec<filter::Kind>) -> [Op; 3] {
    let mut group = Group::new(Mode::SourceOver);
    group.filter = Some(Arc::new(square_filter(side as i32, kinds)));
    [Op::Push(group), fill(Paint::Solid([1.0; 4])), Op::Pop]
}

/// How many parts a picture of `ops`, which have a filter, over `area` draws
/// in.
fn parts(ops: &[Op], area: Raster) -> Result<usize, Error> {
    let surface = Surface::new(ops, area, Space::Linear, SIZE);
    let parts = surface.plan(ops, &mut Work::new(SIZE))?;
    Ok(parts.rows.len())
}

#[test]
fn filters_charge_the_work_and_the_memory_they_take() {
    use filter::{Input, Kind, Operator};
    let (input, last) = (Input::Source, Input::Result(0));
    let blur = |sigma| Kind::Blur { input, sigma };
    let moved = |offset| Kind::Offset { input, offset };
    let shadow = |input, sigma, offset| Kind::DropShadow {
        input,
        sigma,
        offset,
        color: [0.1, 0.2, 0.3, 0.8],
    };
    let flood = Kind::Flood {
        color: [0.9, 0.6, 0.2, 0.5],
    };
    let two = |second| vec![flood.clone(), second];
    // For each pixel: the picture's and the group's composite; the layer's
    // and its fill's where the filter reads it; for each primitive its
    // result's, 2 where it blends, or 2 or 4 where it moves an image by a
    // fraction of a pixel, and one more an input; and one where it turns the
    // flood, in sRGB-encoded values, into linear light.
    let cases = [
        (vec![flood.clone()], 2 + 1 + 1),
        (vec![blur([0.0; 2])], 4 + 2),
        (vec![moved([1.0, 0.0])], 4 + 2),
        (vec![moved([0.5, 0.0])], 4 + 3),
        (vec![moved([0.5, 0.25])], 4 + 5),
        (vec![shadow(input, [0.0; 2], [0.5, 0.25])], 4 + 5),
        (two(Kind::Pass { input: last }), 2 + 1 + 2 + 1),
        (
            two(Kind::Composite {
                input,
                input2: last,
                operator: Operator::Mode(Mode::SourceOver),
            }),
            4 + 1 + 3 + 1,
        ),
        (
            two(Kind::Blend {
                input,
                input2: last,
                mode: Mode::Multiply,
            }),
            4 + 1 + 4 + 1,
        ),
        (
            two(Kind::Merge {
                inputs: vec![last, input, last],
            }),
            4 + 1 + 4 + 1,
        ),
    ];
    for (kinds, each) in cases {
        let ops = filter_ops(32, kinds.clone());
        let work = work(&ops, area(32, 32), Space::Linear, SIZE, Work::new(SIZE));
        let read = plan::reading(&ops);
        assert_eq!(work, Ok(read + each * 32 * 32), "{kinds:?}");
    }
    // A blur counts one more for four sums, of the pixels read and of those
    // given for each round of nine values a sum takes along y; and along x, of
    // both in each of the rows, or the samples of 32, that y's sums take. A
    // shadow blurs one component of the four.
    let sums = [
        ([3.0, 2.0], 31 * 64 + 32 * 64),
        ([1.5, 0.8], 40 * 64 * 2 + 32 * 64),
        ([0.8, 1.5], 49 * 64 + 32 * 64 * 2),
    ];
    for (sigma, sums) in sums {
        for (kind, sums) in [
            (blur(sigma), sums),
            (shadow(input, sigma, [0.0; 2]), sums / 4),
        ] {
            let ops = filter_ops(32, vec![kind]);
            let work = work(&ops, area(32, 32), Space::Linear, SIZE, Work::new(SIZE));
            let rest = plan::reading(&ops) + (4 + 2) * 32 * 32;
            assert_eq!(work, Ok(rest + sums), "{sigma:?}");
        }
    }
    // Of a chain of five shadows each image holds the rows that the next one's blur
    // reaches, of 4.096 pixels: far less than the 256 MiB of one whole.
    let mut chain = vec![shadow(input, [20.0; 2], [8.0; 2])];
    chain.extend((0..4).map(|i| shadow(Input::Result(i), [20.0; 2], [8.0; 2])));
    assert_eq!(parts(&filter_ops(4096, chain), area(4096, 4096)), Ok(1));
    // A 4.096 × 4.096 blurred or drop-shadowed picture fits in one part via streaming
    // flows, well within the 64 MiB memory limit, and draws cleanly.
    let big_blur = filter_ops(4096, vec![blur([40.0; 2])]);
    assert_eq!(parts(&big_blur, area(4096, 4096)), Ok(1));
    let big_shadow = filter_ops(4096, vec![shadow(input, [12.0; 2], [8.0; 2])]);
    assert_eq!(parts(&big_shadow, area(4096, 4096)), Ok(1));
    let drawn = execute(&big_shadow, area(4096, 4096), Space::Srgb, 4096.0).unwrap();
    assert_eq!((drawn.width, drawn.height), (4096, 4096));
    assert!(drawn.pixels.chunks_exact(4).any(|px| px[3] > 0));
    // Whole-pixel offsets at every horizontal phase within a tile (0 to 15) match
    // drawing the shifted shape directly.
    for dx in 0..16 {
        let offset = Op::Push(Group {
            filter: Some(Arc::new(square_filter(
                48,
                vec![Kind::Offset {
                    input,
                    offset: [f64::from(dx), 3.0],
                }],
            ))),
            ..Group::new(Mode::SourceOver)
        });
        let moved = run(
            &[
                offset,
                Op::Fill {
                    shape: Some(rectangle(5.0, 4.0, 27.0, 21.0)),
                    paint: Paint::Solid([0.8, 0.3, 0.2, 0.7]),
                },
                Op::Pop,
            ],
            48,
            32,
            Space::Srgb,
        );
        let direct = run(
            &[Op::Fill {
                shape: Some(rectangle(
                    5.0 + f64::from(dx),
                    7.0,
                    27.0 + f64::from(dx),
                    24.0,
                )),
                paint: Paint::Solid([0.8, 0.3, 0.2, 0.7]),
            }],
            48,
            32,
            Space::Srgb,
        );
        assert_eq!(moved, direct, "offset dx={dx}");
    }
}

#[test]
fn a_primitive_draws_alike_in_the_image_it_reads_and_in_a_copy() {
    use filter::{Input, Kind, Operator};
    let (source, input) = (Input::Source, Input::Result(0));
    let matrix = std::array::from_fn(|i| (i % 7) as f32 / 8.0);
    let blend = |input, input2, mode| Kind::Blend {
        input,
        input2,
        mode,
    };
    for kind in [
        Kind::Pass { input },
        Kind::ColorMatrix { input, matrix },
        blend(input, source, Mode::Multiply),
        blend(input, input, Mode::Multiply),
        Kind::Composite {
            input,
            input2: input,
            operator: Operator::Arithmetic([0.5, 0.25, -0.5, 0.125]),
        },
    ] {
        // Its result, over the image it reads, or over another like it.
        let over = |result, below| {
            let [result, below] = [result, below].map(Input::Result);
            blend(result, below, Mode::SourceOver)
        };
        let blur = Kind::Blur {
            input: source,
            sigma: [2.0; 2],
        };
        let drawn = |kinds| run(&filter_ops(24, kinds), 24, 24, Space::Srgb);
        let copy = drawn(vec![blur.clone(), kind.clone(), over(1, 0)]);
        let own = drawn(vec![blur.clone(), blur, kind.clone(), over(2, 1)]);
        assert!(own == copy, "{kind:?}");
    }
}

/// `ops` with a transparent fill of the whole layer at the start of each
/// layer, the picture's too, which paints nothing and makes each layer hold
/// all the pixels the layers below use.
fn held_whole(ops: &[Op]) -> Vec<Op> {
    let clear = || fill(Paint::Solid([0.0; 4]));
    let mut out = vec![clear()];
    for op in ops {
        out.push(op.clone());
        if matches!(op, Op::Push(_) | Op::Mask(_)) {
            out.push(clear());
        }
    }
    out
}

/// Pictures of 14 × 12 pixels, each with a group of one mode, with and
/// without a clip, a mask that draws through a group, and a clipped group
/// around it.
fn groups() -> Vec<Vec<Op>> {
    let solid = |shape: Shape, color: Color| Op::Fill {
        shape: Some(shape),
        paint: Paint::Solid(color),
    };
    let clip = || rectangle(2.5, 1.0, 10.0, 9.25);
    let mut pictures = Vec::new();
    for mode in Mode::ALL {
        for (clipped, masked, nested) in (0..8).map(|k| (k & 1 != 0, k & 2 != 0, k & 4 != 0)) {
            let mut ops = Vec::new();
            if nested {
                ops.push(Op::Push(Group {
                    opacity: 0.75,
                    mode: Mode::SourceOver,
                    clip: Some(rectangle(0.0, 2.5, 11.0, 12.0)),
                    filter: None,
                }));
            }
            ops.push(solid(rectangle(4.5, 3.0, 13.0, 8.5), [0.9, 0.3, 0.1, 0.8]));
            ops.push(Op::Push(Group {
                opacity: 0.6,
                mode,
                clip: clipped.then(clip),
                filter: None,
            }));
            ops.push(solid(rectangle(1.0, 0.5, 7.0, 6.0), [0.2, 0.7, 0.5, 0.9]));
            if masked {
                ops.push(Op::Mask(MaskKind::Alpha));
                ops.push(Op::Push(Group::new(Mode::SourceOver)));
                ops.push(solid(rectangle(3.0, 2.0, 8.0, 11.0), [1.0, 1.0, 1.0, 0.7]));
                ops.push(Op::Pop);
            }
            ops.push(Op::Pop);
            ops.extend(nested.then_some(Op::Pop));
            pictures.push(ops);
        }
    }
    pictures
}

#[test]
fn a_layer_cut_to_what_it_paints_and_shows_draws_as_a_whole_one() {
    for ops in groups() {
        for space in [Space::Linear, Space::Srgb] {
            assert_eq!(
                run(&ops, 14, 12, space),
                run(&held_whole(&ops), 14, 12, space),
                "{ops:?}"
            );
        }
    }
}

/// Random groups of random modes, clips, and masks, around random shapes,
/// each from its own `seed`.
fn random_ops(seed: u32) -> Vec<Op> {
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    let mut random = move |below: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) % below
    };
    let mut ops = Vec::new();
    // For each open group, whether it draws its mask.
    let mut open: Vec<bool> = Vec::new();
    for _ in 0..12 {
        let mut any = || {
            let mut at =
                || [random(26 * 256), random(20 * 256)].map(|v| f64::from(v) / 256.0 - 2.0);
            let points = [at(), at(), at()];
            let [[x0, y0], [x1, y1]] = [at(), at()];
            match random(3) {
                0 => polygon(&points),
                1 => rectangle(x0, y0, x1, y1),
                _ => rectangle(x0.round(), y0.round(), x1.round(), y1.round()),
            }
        };
        let (shape, clip) = (any(), any());
        let mut byte = || [0, 130, 201, 255, 255, 255][random(6) as usize] as f32 / 255.0;
        let (color, opacity) = ([byte(), byte(), byte(), byte()], byte());
        match random(8) {
            0..3 => ops.push(Op::Fill {
                shape: (random(4) > 0).then_some(shape),
                paint: Paint::Solid(color),
            }),
            3..6 => {
                open.push(false);
                ops.push(Op::Push(Group {
                    opacity,
                    // Often the mode that joins a group to the layer below,
                    // or one that clears past its source.
                    mode: match random(3) {
                        0 => Mode::SourceOver,
                        1 => Mode::SourceIn,
                        _ => Mode::ALL[random(Mode::ALL.len() as u32) as usize],
                    },
                    clip: (random(2) == 0).then_some(clip),
                    filter: None,
                }));
            }
            6 if open.last() == Some(&false) => {
                *open.last_mut().unwrap() = true;
                let kinds = [MaskKind::Alpha, MaskKind::Luminance];
                ops.push(Op::Mask(kinds[random(2) as usize]));
            }
            _ => ops.extend(open.pop().map(|_| Op::Pop)),
        }
    }
    ops.extend(open.iter().map(|_| Op::Pop));
    ops
}

#[test]
fn a_mode_that_clears_past_its_source_leaves_nothing_beside_a_layer() {
    let bar = |x1, color| Op::Fill {
        shape: Some(rectangle(0.0, 0.0, x1, 1.0)),
        paint: Paint::Solid(color),
    };
    let ops = [
        Op::Push(Group::new(Mode::SourceOver)),
        bar(8.0, [1.0, 0.0, 0.0, 1.0]),
        Op::Push(Group::new(Mode::SourceIn)),
        bar(4.0, [0.0, 1.0, 0.0, 1.0]),
        Op::Pop,
        Op::Pop,
    ];
    let expected = [[0, 255, 0, 255]; 4].into_iter().chain([[0; 4]; 4]);
    let picture = run(&ops, 8, 1, Space::Linear);
    assert_eq!(picture.pixels, expected.flatten().collect::<Vec<u8>>());
    for seed in 0..1_000 {
        let ops = random_ops(seed);
        let space = [Space::Linear, Space::Srgb][seed as usize % 2];
        assert!(
            run(&ops, 21, 17, space) == run(&held_whole(&ops), 21, 17, space),
            "seed {seed}: {ops:?}"
        );
    }
}

/// Filters of each primitive over `region`, among them narrow and wide blurs
/// and results read from beyond the pixels they show.
fn filters(region: [i32; 4]) -> Vec<Filter> {
    use filter::{Input, Kind, Operator};
    let (source, last) = (Input::Source, Input::Result(0));
    let blur = |input, sigma| Kind::Blur { input, sigma };
    let shadow = |sigma| Kind::DropShadow {
        input: source,
        sigma,
        offset: [6.25, -5.0],
        color: [0.1, 0.2, 0.3, 0.8],
    };
    let flood = Kind::Flood {
        color: [0.9, 0.6, 0.2, 0.5],
    };
    let mut matrix = [0.0; 20];
    (matrix[1], matrix[5], matrix[12], matrix[18]) = (1.0, 0.5, 1.0, 0.9);
    let mut lifted = matrix;
    lifted[19] = 0.25;
    let two = |second| vec![blur(source, [2.5, 1.5]), second];
    let mut filters: Vec<Filter> = [
        vec![blur(source, [3.0, 2.0])],
        vec![blur(source, [3.0, 0.0])],
        vec![blur(source, [1.5, 0.8])],
        vec![blur(source, [0.0, 1.0])],
        vec![shadow([2.0, 4.0])],
        vec![shadow([0.7, 1.2])],
        two(Kind::Offset {
            input: last,
            offset: [-9.0, 7.5],
        }),
        two(Kind::Composite {
            input: source,
            input2: last,
            operator: Operator::Mode(Mode::SourceOut),
        }),
        two(Kind::Composite {
            input: last,
            input2: Input::SourceAlpha,
            operator: Operator::Arithmetic([0.5, 0.25, -0.5, 0.125]),
        }),
        two(Kind::Merge {
            inputs: vec![last, source],
        }),
        two(Kind::Blend {
            input: source,
            input2: last,
            mode: Mode::Multiply,
        }),
        two(blur(last, [1.0, 1.0])),
        vec![Kind::ColorMatrix {
            input: source,
            matrix,
        }],
        vec![
            Kind::ColorMatrix {
                input: source,
                matrix: lifted,
            },
            blur(last, [2.0, 2.0]),
        ],
        vec![
            flood,
            Kind::Composite {
                input: last,
                input2: source,
                operator: Operator::Mode(Mode::SourceIn),
            },
        ],
        two(Kind::Pass { input: last }),
        two(Kind::Transparent),
    ]
    .into_iter()
    .map(|kinds| Filter {
        region,
        primitives: kinds
            .into_iter()
            .enumerate()
            .map(|(k, kind)| filter::Primitive {
                kind,
                subregion: region,
                space: [Space::Linear, Space::Srgb][k % 2],
            })
            .collect(),
    })
    .collect();
    // A narrow input at the picture's edge, whose blur runs past both.
    filters.push(filters[14].clone());
    let primitives = &mut filters.last_mut().expect("the filter").primitives;
    primitives[0].subregion = [3, 2, 8, 4];
    primitives[1].kind = blur(last, [9.0, 6.0]);
    // A blur over a few rows, in another space than what reads the source as
    // well, over all.
    filters.push(filters[9].clone());
    let primitives = &mut filters.last_mut().expect("the filter").primitives;
    primitives[0].subregion = [2, 14, 20, 20];
    filters
}

/// A small shape at (`x`, `y`) filtered by `filter`, over a backdrop.
fn filtered(filter: Filter, x: f64, y: f64) -> Vec<Op> {
    let solid = |shape: Shape, color: Color| Op::Fill {
        shape: Some(shape),
        paint: Paint::Solid(color),
    };
    vec![
        solid(rectangle(0.0, 0.0, 9.0, 24.0), [0.3, 0.9, 0.4, 0.6]),
        Op::Push(Group {
            opacity: 0.9,
            mode: Mode::SourceOver,
            clip: Some(rectangle(3.0, 2.0, 22.0, 20.5)),
            filter: Some(Arc::new(filter)),
        }),
        solid(rectangle(x, y, x + 6.0, y + 4.5), [0.8, 0.2, 0.6, 0.9]),
        solid(
            rectangle(x + 2.0, y + 3.25, x + 9.0, y + 5.0),
            [0.1, 0.4, 0.9, 1.0],
        ),
        Op::Pop,
    ]
}

#[test]
fn a_filter_whose_images_are_cut_to_what_is_read_draws_as_a_whole_one() {
    for filter in filters([-12, -10, 40, 36]) {
        for (x, y) in [(8.0, 9.0), (-7.5, 3.0), (19.25, 21.0)] {
            let ops = filtered(filter.clone(), x, y);
            for space in [Space::Linear, Space::Srgb] {
                assert_eq!(
                    run(&ops, 24, 24, space),
                    run(&held_whole(&ops), 24, 24, space),
                    "{:?} at {x}, {y}",
                    filter.primitives
                );
            }
        }
    }
}

/// The tile that holds a pixel of the device's, and its block and place there.
fn at([x, y]: [i32; 2]) -> (Place, usize, usize) {
    let [side, across, down] = [LANES, COLUMNS * LANES, ROWS].map(|n| n as i32);
    let place = [x.div_euclid(across), y.div_euclid(down)];
    let block = y.rem_euclid(down) * COLUMNS as i32 + x.rem_euclid(across) / side;
    (place, block as usize, x.rem_euclid(side) as usize)
}

/// The colour that `tiles` has for a pixel in the tiles its window reaches into.
pub(super) fn pixel(tiles: &Tiles, pixel: [i32; 2]) -> Pixel {
    let (place, block, i) = at(pixel);
    let mut one = [Block::default(); COLUMNS * ROWS];
    match tiles.tile(place) {
        Tile::One(color) => color,
        Tile::Shade(gradient) => {
            gradient.paint(place, &WHOLE, &mut one);
            one[block].get(i)
        }
        Tile::Held(_) => tiles.look(place, &mut one[0])[block].get(i),
    }
}

/// Has `tiles` hold `color` for a pixel in the tiles its window reaches into.
pub(super) fn set(tiles: &mut Tiles, pixel: [i32; 2], color: Pixel) {
    let (place, block, i) = at(pixel);
    tiles.hold(place)[block].set(i, color);
}

/// The bits of the colour of `ops` over `area`, drawn in parts of `rows`
/// rows.
fn drawn_in(rows: i32, ops: &[Op], area: Raster, space: Space) -> Vec<u32> {
    let surface = Surface::new(ops, area, space, SIZE);
    let all = surface.area;
    let mut bits = Vec::new();
    for y0 in (all.y0..all.y1).step_by(rows as usize) {
        let part = Bounds {
            y0,
            y1: all.y1.min(y0 + rows),
            ..all
        };
        let plan = Plan::new(ops, &surface, part, 0, &mut Work::unlimited()).unwrap();
        let mut emit = |band: &Tiles, _: &mut Vec<tiles::Pixels>| {
            for y in band.window().y0..band.window().y1 {
                bits.extend((part.x0..part.x1).flat_map(|x| pixel(band, [x, y]).map(f32::to_bits)));
            }
        };
        draw(
            &plan,
            &mut Images::default(),
            &mut Drawer::default(),
            &mut PaintScratch::default(),
            &mut emit,
        )
        .unwrap();
    }
    bits
}

#[test]
fn a_picture_draws_in_parts_as_it_does_whole() {
    for filter in filters([-12, -10, 40, 36]) {
        for (x, y) in [(8.0, 9.0), (-7.5, 3.0), (19.25, 21.0)] {
            let ops = filtered(filter.clone(), x, y);
            for space in [Space::Linear, Space::Srgb] {
                let whole = drawn_in(24, &ops, area(24, 24), space);
                for rows in [12, 5] {
                    assert!(
                        drawn_in(rows, &ops, area(24, 24), space) == whole,
                        "{:?} at {x}, {y}, {rows} rows a part",
                        filter.primitives
                    );
                }
            }
        }
    }
}

#[test]
fn a_picture_whose_filters_pass_the_memory_draws_in_parts() {
    // A filter that lays its content over that content 1.024 rows further down holds
    // these rows between the two, of 512 pixels 8 MiB, and so does each that others
    // draw beside. All rows of two group layers around them take 64 MiB.
    let bar = |y0| Op::Fill {
        shape: Some(rectangle(10.0, y0, 500.0, y0 + 3000.0)),
        paint: Paint::Solid([0.2, 0.5, 0.8, 1.0]),
    };
    let stripe = Op::Fill {
        shape: Some(rectangle(10.0, 5.0, 11.0, 4029.0)),
        paint: Paint::Solid([0.2, 0.5, 0.8, 1.0]),
    };
    let input = filter::Input::Source;
    let filtered = |filter| {
        let mut group = Group::new(Mode::SourceOver);
        group.filter = Some(Arc::new(filter));
        Op::Push(group)
    };
    let below = filter::Kind::Offset {
        input,
        offset: [0.0, 1024.0],
    };
    let both = filter::Kind::Merge {
        inputs: vec![filter::Input::Result(0), input],
    };
    let filter = square_filter(4096, vec![below, both]);
    let beside = |count, layers| {
        let mut ops = Vec::new();
        for _ in 0..layers {
            ops.extend([Op::Push(Group::new(Mode::Source)), stripe.clone()]);
        }
        for _ in 0..count {
            ops.push(filtered(filter.clone()));
            ops.extend((0..4).map(|_| bar(5.0)));
            ops.push(Op::Pop);
        }
        ops.extend(vec![Op::Pop; layers]);
        ops
    };
    let tall = area(512, 4096);
    assert_eq!(parts(&beside(4, 2), tall), Ok(1));
    let nested = beside(8, 2);
    assert_eq!(parts(&nested, tall), Ok(2));
    let size = 4096.0;
    let prepared = prepare(&nested, tall, Space::Srgb, size, Work::new(size)).unwrap();
    let spent = prepared.work.spent;
    let picture = prepared.picture(Images::default()).unwrap();
    let alone = [bar(5.0), bar(1029.0)];
    assert!(picture == execute(&alone, tall, Space::Srgb, size).unwrap());
    let image = |ops, area, size| image(ops, area, size, 0, &mut Work::new(size)).unwrap();
    assert!(image(&nested, tall, size) == image(&alone, tall, size));
    // An image drawn beforehand does not where each part would read far more rows
    // around it again than it draws, as a picture may.
    let planned = |layers, drawn| {
        let (ops, parts) = (beside(8, layers), [(tall, [0; 2])]);
        let work = &mut Work::new(size);
        Planned::new(
            &ops,
            &parts,
            Space::Srgb,
            size,
            drawn,
            PlanLimits::DEFAULT,
            work,
        )
        .map(|_| ())
    };
    assert_eq!(planned(2, Some([0; 2])), Ok(()));
    assert_eq!(planned(60, None), Ok(()));
    assert_eq!(planned(60, Some([0; 2])), Err(Error::Memory));
    // Reading its ops counts in the whole work too, so one that splits in two
    // without rereading rows fits.
    let mut many = vec![filtered(square_filter(
        2,
        vec![filter::Kind::Offset {
            input,
            offset: [0.0; 2],
        }],
    ))];
    many.extend((0..10).map(|_| Op::Fill {
        shape: Some(rectangle(10.0, 10.0, 11.0, 11.0)),
        paint: Paint::Solid([1.0; 4]),
    }));
    many.push(Op::Fill {
        shape: Some(rectangle(0.0, 0.0, 1.0, 2.0)),
        paint: Paint::Solid([1.0; 4]),
    });
    many.push(Op::Pop);
    let surface = Surface {
        drawn: MEMORY + image_memory(1.0) - 4096,
        uncounted: 1,
        ..Surface::new(&many, area(1, 2), Space::Srgb, 1.0)
    };
    assert_eq!(
        surface.plan(&many, &mut Work::new(1.0)).unwrap().rows.len(),
        2
    );
    // One whose filter reads more rows than a side may have fits.
    let mut long = square_filter(
        8,
        vec![filter::Kind::Blur {
            input,
            sigma: [12.0; 2],
        }],
    );
    let region = [0, -99, 8, 4195];
    (long.region, long.primitives[0].subregion) = (region, region);
    let ops = [filtered(long), alone[0].clone(), Op::Pop];
    assert_eq!(parts(&ops, area(8, 4096)), Ok(1));
    // The whole counts what it read, and each half too.
    let mut surface = Surface::new(&nested, tall, Space::Srgb, size);
    let mut halved = Work::unlimited();
    halved.spent = 3 * plan::reading(&nested);
    for part in surface.area.halves() {
        Plan::new(&nested, &surface, part, 0, &mut halved).unwrap();
    }
    assert_eq!(spent, halved.spent);
    // Where the second half passes the limit, the first does not draw either.
    let mut taken = Work::new(size);
    taken.spend(taken.limit - spent + 1).unwrap();
    let refused = work(&nested, tall, Space::Srgb, size, taken);
    assert_eq!(refused, Err(Error::Work));
    // Images too large in any part stop it.
    surface.drawn = image_memory(size) + MEMORY + 1;
    let refused = surface.plan(&nested, &mut Work::new(size));
    assert_eq!(refused.map(|_| ()), Err(Error::Memory));
}

#[test]
fn a_part_counts_all_that_it_reads() {
    // 32 for an op and a primitive, and one for a point, a contour's first
    // again as it ends there, a gradient stop, and a primitive's input.
    let gradient = |count: usize| {
        let mut line = color_line(Extend::Pad);
        line.stops.truncate(count);
        fill(Paint::Linear(Linear::two_point(
            [0.0; 2],
            [8.0, 0.0],
            line,
            IDENTITY,
        )))
    };
    let filtered = |kinds| plan::reading(&filter_ops(8, kinds));
    let merge = |inputs| filter::Kind::Merge { inputs };
    let source = filter::Input::Source;
    assert_eq!(plan::reading(&[gradient(3)]), 32 + 3 * 8);
    assert_eq!(filtered(vec![merge(vec![])]), 4 * 32);
    assert_eq!(filtered(vec![merge(vec![]); 2]), 5 * 32);
    assert_eq!(filtered(vec![merge(vec![source; 3])]), 4 * 32 + 3);
    let square = Op::Fill {
        shape: Some(rectangle(0.0, 0.0, 4.0, 4.0)),
        paint: Paint::Solid([1.0; 4]),
    };
    assert_eq!(plan::reading(&[square]), 32 + 8);
}

#[test]
fn a_filtered_group_leaves_what_lies_past_its_region() {
    let backdrop = Op::Fill {
        shape: Some(rectangle(2.0, 2.0, 18.0, 18.0)),
        paint: Paint::Solid([0.9, 0.3, 0.1, 0.8]),
    };
    let alone = run(std::slice::from_ref(&backdrop), 20, 20, Space::Linear);
    let pass = filter::Kind::Pass {
        input: filter::Input::Source,
    };
    // Whichever pixels of a layer the mode clears, a region of 8² holds.
    for mode in Mode::ALL {
        let mut group = Group::new(mode);
        group.filter = Some(Arc::new(square_filter(8, vec![pass.clone()])));
        let ops = [
            Op::Push(Group::new(Mode::SourceOver)),
            backdrop.clone(),
            Op::Push(group),
            fill(Paint::Solid([0.2, 0.7, 0.5, 0.9])),
            Op::Pop,
            Op::Pop,
        ];
        let drawn = run(&ops, 20, 20, Space::Linear);
        let pixels = drawn.pixels.chunks(4).zip(alone.pixels.chunks(4));
        for (at, (drawn, alone)) in pixels.enumerate() {
            let (x, y) = (at % 20, at / 20);
            assert!(x < 8 && y < 8 || drawn == alone, "{mode:?} at {x}, {y}");
        }
    }
}

#[test]
fn a_filter_draws_a_part_of_its_region_as_all_of_it() {
    // A tile of 24² pixels and a picture that shows the whole region, down to
    // the bits of each pixel.
    let region = [-140, -150, 160, 150];
    let around = Raster {
        x: -144,
        y: -152,
        width: 312,
        height: 304,
    };
    for filter in filters(region) {
        for (x, y) in [(8.0, 9.0), (-7.5, 3.0), (19.25, 21.0)] {
            let ops = filtered(filter.clone(), x, y);
            let all = drawn_in(304, &ops, around, Space::Srgb);
            let rows = all.chunks_exact(312 * 4).skip(152).take(24);
            let shown: Vec<u32> = rows
                .flat_map(|row| &row[144 * 4..168 * 4])
                .copied()
                .collect();
            assert!(
                drawn_in(24, &ops, area(24, 24), Space::Srgb) == shown,
                "{:?} at {x}, {y}",
                filter.primitives
            );
        }
    }
    // One of any size draws.
    let far = i32::MAX;
    let filter = filters([-far, -far, far, far]).swap_remove(0);
    let near = filters(region).swap_remove(0);
    let draw = |filter| execute(&filtered(filter, 8.0, 9.0), area(24, 24), Space::Srgb, 24.0);
    assert_eq!(draw(filter), draw(near));
}

#[test]
fn a_blur_of_any_deviation_draws_over_any_region() {
    use filter::{Input, Kind};
    let (least, most) = (i32::MIN, i32::MAX);
    let regions = [
        [least, least, most, most],
        [least, 0, 1, most],
        [most - 9, least, most, least + 9],
        [0, 0, 24, 24],
        [5, 5, 5, 9],
        [9, 9, 2, 2],
    ];
    let odd = [
        f64::NAN,
        -1.0,
        -0.0,
        1e-30,
        0.2,
        1e30,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for region in regions {
        for sigma in odd.into_iter().zip(odd.into_iter().cycle().skip(3)) {
            for sigma in [[sigma.0, sigma.1], [sigma.1, sigma.0]] {
                for offset in [
                    [0.0; 2],
                    [least.into(), most.into()],
                    [-7.5, f64::NEG_INFINITY],
                    [f64::NAN, 1e30],
                ] {
                    let input = Input::Source;
                    let color = [0.1, 0.2, 0.3, 0.8];
                    let shadow = Kind::DropShadow {
                        input,
                        sigma,
                        offset,
                        color,
                    };
                    let moved = Kind::Offset {
                        input: Input::Result(0),
                        offset,
                    };
                    for kinds in [vec![Kind::Blur { input, sigma }, moved], vec![shadow]] {
                        let mut filter = square_filter(24, kinds);
                        filter.region = region;
                        filter
                            .primitives
                            .iter_mut()
                            .for_each(|p| p.subregion = region);
                        let ops = filtered(filter, 8.0, 9.0);
                        let spent = work(&ops, area(24, 24), Space::Srgb, 24.0, Work::new(24.0));
                        assert!(
                            spent.is_ok(),
                            "{region:?}, {sigma:?}, {offset:?}: {spent:?}"
                        );
                        execute(&ops, area(24, 24), Space::Srgb, 24.0).unwrap();
                    }
                }
            }
        }
    }
    // One of 0, or less, or NaN, changes nothing.
    let drawn = |sigma| {
        let kind = Kind::Blur {
            input: Input::Source,
            sigma,
        };
        run(
            &filtered(square_filter(24, vec![kind]), 8.25, 9.5),
            24,
            24,
            Space::Srgb,
        )
    };
    for sigma in [f64::NAN, -1.0, -0.0, 1e-30, 0.01] {
        assert_eq!(drawn([sigma; 2]), drawn([0.0; 2]), "{sigma}");
    }
}

#[test]
fn a_filter_over_every_device_pixel_passes_the_work_limit() {
    use filter::{Input, Kind};
    let all = [i32::MIN, i32::MIN, i32::MAX, i32::MAX];
    // The first primitive lights every pixel, and each of the others reads 10⁸
    // px further around the picture.
    let mut matrix = [0.0; 20];
    matrix[19] = 1.0;
    let input = Input::Source;
    let mut kinds = vec![Kind::ColorMatrix { input, matrix }];
    kinds.extend((0..30).map(|i| Kind::Blur {
        input: Input::Result(i),
        sigma: [1e30; 2],
    }));
    let mut filter = square_filter(24, kinds);
    filter.region = all;
    filter.primitives.iter_mut().for_each(|p| p.subregion = all);
    let ops = filtered(filter, 8.0, 9.0);
    let work = work(&ops, area(24, 24), Space::Srgb, 24.0, Work::new(24.0));
    assert_eq!(work, Err(Error::Work));
}

#[test]
fn a_filtered_page_larger_than_its_picture_draws() {
    // Whole, the 2.040² pixels around a page of 1.700 would take 20 times
    // 16 MiB; one of its quarters draws.
    let mut filter = square_filter(
        1870,
        vec![filter::Kind::Blur {
            input: filter::Input::Source,
            sigma: [1.5, 1.5],
        }],
    );
    filter.region = [-170, -170, 1870, 1870];
    let mut group = Group::new(Mode::SourceOver);
    group.filter = Some(Arc::new(filter));
    let page = Op::Fill {
        shape: Some(rectangle(0.0, 0.0, 1700.0, 1700.0)),
        paint: Paint::Solid([1.0; 4]),
    };
    let ops = [Op::Push(group), page, Op::Pop];
    assert!(
        work(
            &ops,
            area(1024, 1024),
            Space::Srgb,
            1024.0,
            Work::new(1024.0)
        )
        .is_ok()
    );
}

#[test]
fn hostile_tile_windows_and_filter_streams_do_not_overflow_or_corrupt() {
    // 1. A linear gradient whose transformed slope underflows to [0, 0] repeats along
    // both axes; encoding a horizontal run of its tiles must not copy unrelated pixels
    // from the row above into later tiles of the run.
    let line = ColorLine {
        stops: vec![
            Stop {
                offset: 0.0,
                color: [0.0, 0.0, 1.0, 1.0],
            },
            Stop {
                offset: 1.0,
                color: [0.0, 1.0, 0.0, 1.0],
            },
        ],
        extend: Extend::Pad,
        interpolation: Interpolation::SrgbStraight,
    };
    let flat_grad = Paint::Linear(Linear::two_point(
        [0.0, 0.0],
        [1.0, 1.0],
        line,
        [1e200, 0.0, 0.0, 1e200, 0.0, 0.0],
    ));
    let ops = [
        Op::Fill {
            shape: Some(rectangle(0.0, 0.0, 16.0, 16.0)),
            paint: flat_grad.clone(),
        },
        Op::Fill {
            shape: Some(rectangle(16.0, 0.0, 32.0, 8.0)),
            paint: Paint::Solid([1.0, 0.0, 0.0, 1.0]),
        },
        Op::Fill {
            shape: Some(rectangle(16.0, 8.0, 32.0, 16.0)),
            paint: flat_grad,
        },
    ];
    let pic = run(&ops, 32, 16, Space::Srgb);
    // Bottom-right tile [1, 1] must hold the gradient's colour, not red from [1, 0].
    let bottom_left = &pic.pixels[8 * 32 * 4..8 * 32 * 4 + 4];
    let bottom_right = &pic.pixels[(8 * 32 + 16) * 4..(8 * 32 + 16) * 4 + 4];
    assert_eq!(bottom_right, bottom_left);

    // 2. Out-of-bounds Drawing::parts placement must clip safely instead of panicking,
    // and an oversized part must return Error::Size.
    let shifted = Arc::new(Image::drawn(
        8,
        8,
        vec![Drawing {
            ops: vec![fill(Paint::Solid([0.2, 0.4, 0.6, 1.0]))],
            parts: vec![(area(8, 8), [6, 6]), (area(8, 8), [100, 100])],
        }],
    ));
    let _ = run(
        &[fill(Paint::Image(ImagePaint {
            image: shifted,
            transform: IDENTITY,
            extend: Extend::Pad,
        }))],
        8,
        8,
        Space::Srgb,
    );
    let oversized = Arc::new(Image::drawn(
        8,
        8,
        vec![Drawing {
            ops: vec![],
            parts: vec![(area(WIDEST + 1, 1), [0, 0])],
        }],
    ));
    let err = execute(
        &[fill(Paint::Image(ImagePaint {
            image: oversized,
            transform: IDENTITY,
            extend: Extend::Pad,
        }))],
        area(8, 8),
        Space::Srgb,
        8.0,
    );
    assert_eq!(err, Err(Error::Size));

    // 3. Tiles::put / holds must not overflow i32 when a window spans negative
    // coordinates to i32::MAX (tested horizontally directly via holds without
    // allocating an i32::MAX-wide tile buffer, and vertically via Tiles::put).
    assert!(tiles::holds(&Bounds::new([-16, -8, i32::MAX, 8]), [-1, -1]));
    let mut tiles = Tiles::default();
    tiles.begin(Bounds::new([-16, -8, 16, i32::MAX]));
    let new = tiles.flow(-1, 8);
    assert_eq!(new, -1..1);
    let mut one = [Block::splat([1.0, 0.0, 0.0, 1.0]); COLUMNS * ROWS];
    tiles.put([-1, -1], &mut one, 1);
    assert!(matches!(tiles.tile([-1, -1]), Tile::One(_)));

    // 4. Chained extreme offsets must not collide with an unread sentinel, and blurs
    // near i32::MIN must not overflow Blurring::next.
    use filter::{Input, Kind};
    let all = [i32::MIN, i32::MIN, i32::MAX, i32::MAX];
    let mut chain = square_filter(
        16,
        vec![
            Kind::Offset {
                input: Input::Source,
                offset: [0.0, 16.0],
            },
            Kind::Offset {
                input: Input::Result(0),
                offset: [0.0, f64::from(i32::MAX)],
            },
        ],
    );
    chain.region = all;
    chain.primitives.iter_mut().for_each(|p| p.subregion = all);
    let mut group = Group::new(Mode::SourceOver);
    group.filter = Some(Arc::new(chain));
    let ops = [
        Op::Push(group),
        Op::Fill {
            shape: None,
            paint: Paint::Solid([0.0, 1.0, 0.0, 1.0]),
        },
        Op::Pop,
    ];
    let area_min = Raster {
        x: 0,
        y: 0,
        width: 16,
        height: 16,
    };
    let pic = execute(&ops, area_min, Space::Srgb, 16.0).unwrap();
    // Row 0 reads y = -2^31 - 15 (past i32::MIN), while row 15 reads y = i32::MIN.
    assert_eq!(pic.pixels[..4], [0, 0, 0, 0]);
    assert_eq!(pic.pixels[15 * 16 * 4..15 * 16 * 4 + 4], [0, 255, 0, 255]);

    // Blur at i32::MIN with huge sigma.
    let mut min_blur = square_filter(
        16,
        vec![Kind::Blur {
            input: Input::Source,
            sigma: [1e9, 1e9],
        }],
    );
    min_blur.region = [0, i32::MIN, 16, i32::MIN + 16];
    min_blur.primitives[0].subregion = min_blur.region;
    let mut group = Group::new(Mode::SourceOver);
    group.filter = Some(Arc::new(min_blur));
    let ops = [
        Op::Push(group),
        Op::Fill {
            shape: None,
            paint: Paint::Solid([1.0; 4]),
        },
        Op::Pop,
    ];
    let near_min = Raster {
        x: 0,
        y: i32::MIN,
        width: 16,
        height: 16,
    };
    let _ = execute(&ops, near_min, Space::Srgb, 16.0).unwrap();

    // 5. A very tall filter content scene with nested filters must plan and draw in O(f)
    // memory without allocating per band of its height or overflowing i32.
    let mut outer = square_filter(
        16,
        vec![Kind::Blur {
            input: Input::Source,
            sigma: [1e9, 1e9],
        }],
    );
    outer.region = [0, -100_000_000, 1, 100_000_000];
    outer.primitives[0].subregion = outer.region;
    let inner = |y: i32| {
        let mut f = square_filter(
            1,
            vec![Kind::Flood {
                color: [1.0, 0.0, 0.0, 1.0],
            }],
        );
        f.region = [0, y, 1, y + 1];
        f.primitives[0].subregion = f.region;
        let mut g = Group::new(Mode::SourceOver);
        g.filter = Some(Arc::new(f));
        [Op::Push(g), Op::Pop]
    };
    let mut outer_group = Group::new(Mode::SourceOver);
    outer_group.filter = Some(Arc::new(outer));
    let mut tall_ops = vec![Op::Push(outer_group)];
    tall_ops.extend(inner(-50_000_000));
    tall_ops.extend(inner(50_000_000));
    tall_ops.push(Op::Pop);
    let (_, peak) = peak_while(|| {
        let _ = execute(&tall_ops, area(1, 1), Space::Srgb, 4096.0);
    });
    assert!(peak < 16 << 20, "tall content scene allocated {peak} bytes");

    // 6. Multi-reader DAG combining blurs whose lookahead is a multiple of ROWS (sigma
    // 1,5 -> past 8; sigma 2,5 -> past 16), non-aligned offsets, and spare tile reuse
    // matches whole-picture drawing bit-for-bit.
    let dag = square_filter(
        96,
        vec![
            Kind::Blur {
                input: Input::Source,
                sigma: [1.5, 1.5],
            },
            Kind::Offset {
                input: Input::Result(0),
                offset: [3.0, 3.0],
            },
            Kind::Blur {
                input: Input::Source,
                sigma: [2.5, 2.5],
            },
            Kind::Offset {
                input: Input::Result(2),
                offset: [-3.5, -3.5],
            },
            Kind::Merge {
                inputs: vec![Input::Result(3), Input::Result(1), Input::Source],
            },
        ],
    );
    let mut group = Group::new(Mode::SourceOver);
    group.filter = Some(Arc::new(dag));
    let dag_ops = [
        Op::Push(group),
        Op::Fill {
            shape: Some(rectangle(5.0, 7.0, 61.0, 73.0)),
            paint: Paint::Solid([0.8, 0.2, 0.4, 0.9]),
        },
        Op::Fill {
            shape: Some(rectangle(20.0, 29.0, 83.0, 89.0)),
            paint: Paint::Solid([0.1, 0.7, 0.5, 0.7]),
        },
        Op::Pop,
    ];
    assert_eq!(
        drawn_in(96, &dag_ops, area(96, 96), Space::Srgb),
        drawn_in(16, &dag_ops, area(96, 96), Space::Srgb),
    );
}

#[test]
fn non_nested_radial_uniform_stops_keep_outside_transparent() {
    let target = area(32, 32);
    for stops in [
        vec![Stop {
            offset: 0.0,
            color: [1.0, 0.2, 0.1, 1.0],
        }],
        vec![
            Stop {
                offset: 0.0,
                color: [1.0, 0.2, 0.1, 1.0],
            },
            Stop {
                offset: 1.0,
                color: [1.0, 0.2, 0.1, 1.0],
            },
        ],
    ] {
        let radial = Paint::Radial(Radial {
            c0: [4.0, 16.0],
            r0: 4.0,
            c1: [24.0, 16.0],
            r1: 4.0,
            line: ColorLine {
                stops,
                extend: Extend::Pad,
                interpolation: Interpolation::SrgbPremultiplied,
            },
            transform: IDENTITY,
        });
        let ops = [Op::Fill {
            shape: Some(rectangle(0.0, 0.0, 32.0, 32.0)),
            paint: radial.clone(),
        }];
        let expected = execute(&ops, target, Space::Srgb, 32.0).unwrap();
        // Corner pixel (0, 0) lies outside the parallel-radius cone.
        assert_eq!(&expected.pixels[0..4], &[0, 0, 0, 0]);
        // Streamed small canvas must match Plan/Tiles bit-for-bit.
        let mut stream = Stream::new(target, Space::Srgb, 32.0, Images::default());
        stream
            .fill(
                Some(&rectangle(0.0, 0.0, 32.0, 32.0)),
                &radial,
                &mut Work::new(32.0),
            )
            .unwrap();
        let streamed = stream.finish(Form::Srgb);
        assert_eq!(streamed, expected);
    }
}

#[test]
fn stream_enforces_max_depth_across_streamed_and_buffered_ops() {
    let target = area(16, 16);
    let buffered_push = [Op::Push(Group::new(Mode::SourceOver)), Op::Pop];
    let nested_two = [
        Op::Push(Group::new(Mode::SourceOver)),
        Op::Push(Group::new(Mode::SourceOver)),
        Op::Pop,
        Op::Pop,
    ];

    // 64 streamed groups open: buffered Op::Push must fail with Error::Depth.
    let mut stream = Stream::new(target, Space::Srgb, 16.0, Images::default());
    let mut work = Work::new(16.0);
    for _ in 0..MAX_DEPTH {
        stream
            .push_group(1.0, Mode::SourceOver, None, None, &mut work)
            .unwrap();
    }
    assert_eq!(
        stream.push_group(1.0, Mode::SourceOver, None, None, &mut work),
        Err(Error::Depth)
    );
    assert_eq!(
        stream.flush_ops(&buffered_push, &mut work),
        Err(Error::Depth)
    );

    // 63 streamed groups open: 1 buffered push succeeds, 2 nested fail.
    stream.pop_group(None, &mut work).unwrap();
    assert_eq!(stream.flush_ops(&buffered_push, &mut work), Ok(()));
    assert_eq!(stream.flush_ops(&nested_two, &mut work), Err(Error::Depth));

    // Masked group at depth 64: push inside mask fails with Error::Depth.
    let mask = Some((MaskKind::Alpha, buffered_push.to_vec()));
    stream
        .push_group(1.0, Mode::SourceOver, None, mask, &mut work)
        .unwrap();
    stream
        .fill(None, &Paint::Solid([1.0; 4]), &mut work)
        .unwrap();
    assert_eq!(
        stream.pop_group(Some([0.0, 0.0, 16.0, 16.0]), &mut work),
        Err(Error::Depth)
    );
}

#[test]
fn stream_finish_sub_handles_empty_rect_with_positive_origin() {
    let win = Raster {
        x: 10,
        y: 20,
        width: 16,
        height: 16,
    };
    let stream = Stream::new(win, Space::Linear, 16.0, Images::default());
    let empty = Raster {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
    };
    let pic = stream.finish_sub(empty, Form::Linear, None);
    assert_eq!(pic.width, 0);
    assert_eq!(pic.height, 0);
    assert!(pic.pixels.is_empty());
}

#[test]
fn stream_reuses_drawn_pattern_image_across_fills() {
    let tile_area = area(128, 128);
    let tile_ops = vec![
        Op::Fill {
            shape: None,
            paint: Paint::Solid([0.8, 0.2, 0.1, 1.0]),
        },
        Op::Fill {
            shape: Some(rectangle(2.0, 2.0, 126.0, 126.0)),
            paint: Paint::Solid([0.1, 0.6, 0.9, 1.0]),
        },
        Op::Fill {
            shape: Some(rectangle(6.0, 6.0, 120.0, 120.0)),
            paint: Paint::Solid([0.2, 0.9, 0.3, 1.0]),
        },
    ];
    let pattern = Arc::new(Image::drawn(
        128,
        128,
        vec![Drawing {
            ops: tile_ops,
            parts: vec![(tile_area, [0, 0])],
        }],
    ));
    let paint = Paint::Image(ImagePaint {
        image: pattern,
        transform: IDENTITY,
        extend: Extend::Repeat,
    });
    let target = area(32, 32);
    let first_shape = rectangle(0.0, 0.0, 4.0, 4.0);
    let one_ops = [Op::Fill {
        shape: Some(first_shape.clone()),
        paint: paint.clone(),
    }];
    let one_prepared = prepare(&one_ops, target, Space::Srgb, 32.0, Work::new(32.0)).unwrap();
    let one_work = one_prepared.work.spent;
    // Repeating the same pattern across 8 fills must render the drawn image once.
    let mut stream = Stream::new(target, Space::Srgb, 32.0, Images::default());
    let mut work = Work {
        spent: 0,
        limit: one_work * 2,
    };
    let mut ops = Vec::new();
    for i in 0..8 {
        let x = (i * 4) as f64;
        let shape = rectangle(x, 0.0, x + 4.0, 4.0);
        stream.fill(Some(&shape), &paint, &mut work).unwrap();
        ops.push(Op::Fill {
            shape: Some(shape),
            paint: paint.clone(),
        });
    }
    assert!(
        work.spent < 2 * one_work,
        "spent {} vs 2 * {}",
        work.spent,
        one_work
    );
    let streamed = stream.finish(Form::Srgb);
    let expected = execute(&ops, target, Space::Srgb, 32.0).unwrap();
    assert_eq!(streamed, expected);
}

#[test]
fn stream_fill_matches_plan_work_for_shaped_fills() {
    let target = area(32, 32);
    let shape = rectangle(4.0, 4.0, 28.0, 28.0);
    let paints = [
        Paint::Solid([0.3, 0.5, 0.7, 0.8]),
        Paint::Linear(Linear::two_point(
            [0.0, 0.0],
            [32.0, 32.0],
            ColorLine {
                stops: vec![
                    Stop {
                        offset: 0.0,
                        color: [1.0, 0.0, 0.0, 1.0],
                    },
                    Stop {
                        offset: 1.0,
                        color: [0.0, 0.0, 1.0, 1.0],
                    },
                ],
                extend: Extend::Pad,
                interpolation: Interpolation::SrgbPremultiplied,
            },
            IDENTITY,
        )),
    ];
    for paint in paints {
        let ops = [Op::Fill {
            shape: Some(shape.clone()),
            paint: paint.clone(),
        }];
        let mut plan_work = Work::new(32.0);
        let surface = Surface::new(&ops, target, Space::Srgb, 32.0);
        Plan::new(&ops, &surface, Bounds::of(target), 0, &mut plan_work).unwrap();
        // `Stream::fill` includes `plan::reading(&ops)` and excludes the surface's own pixels.
        let expected_fill_work =
            plan::reading(&ops) + plan_work.spent - pixels::worked(&Bounds::of(target));

        let mut stream = Stream::new(target, Space::Srgb, 32.0, Images::default());
        let mut stream_work = Work::new(32.0);
        stream.fill(Some(&shape), &paint, &mut stream_work).unwrap();
        assert_eq!(stream_work.spent, expected_fill_work);
    }
}

#[test]
fn simd_offset_colormatrix_and_arithmetic_match_exact_semantics() {
    use filter::{Input, Kind, Operator};

    // 1. Flat-row integer offset: normal, negative, huge offsets, 0×0 and 1×1.
    let src: Vec<u8> = (0..(4 * 3 * 4)).map(|i| i as u8).collect();
    let mut dst = vec![99u8; src.len()];
    filter::offset_flat_rgba(&src, &mut dst, 4, 3, 2, 1);
    assert_eq!(&dst[..16], &[0; 16]);
    assert_eq!(&dst[16..24], &[0; 8]);
    assert_eq!(&dst[24..32], &src[0..8]);
    filter::offset_flat_rgba(&src, &mut dst, 4, 3, -2, -1);
    assert_eq!(&dst[0..8], &src[24..32]);
    assert_eq!(&dst[8..16], &[0; 8]);
    filter::offset_flat_rgba(&src, &mut dst, 4, 3, i32::MAX, i32::MIN);
    assert!(dst.iter().all(|&b| b == 0));
    let mut empty = Vec::new();
    filter::offset_flat_rgba(&[], &mut empty, 0, 0, 5, -5);
    let mut one = [0u8; 4];
    filter::offset_flat_rgba(&[1, 2, 3, 4], &mut one, 1, 1, 0, 0);
    assert_eq!(one, [1, 2, 3, 4]);

    // 2. ColorMatrix across AlphaScale (including >1), Commutes, General, and non-finite entries.
    let alpha_scale_hi = {
        let mut m = [0.0f32; 20];
        m[18] = 127.0;
        m
    };
    let alpha_scale_lo = {
        let mut m = [0.0f32; 20];
        m[18] = 0.25;
        m
    };
    let saturate = [
        0.513, 0.431, 0.056, 0.0, 0.0, 0.130, 0.814, 0.056, 0.0, 0.0, 0.130, 0.431, 0.439, 0.0,
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let general_bias = [
        0.6, 0.2, 0.1, 0.1, 0.05, 0.1, 0.7, 0.1, 0.0, -0.02, 0.1, 0.1, 0.8, 0.2, 0.01, 0.0, 0.0,
        0.0, 0.9, 0.1,
    ];
    let non_finite = {
        let mut m = saturate;
        m[4] = f32::NAN;
        m[19] = f32::NEG_INFINITY;
        m
    };
    for space in [Space::Srgb, Space::Linear] {
        for (is_non_finite, matrix) in [
            (false, alpha_scale_hi),
            (false, alpha_scale_lo),
            (false, saturate),
            (false, general_bias),
            (true, non_finite),
        ] {
            let mut f = square_filter(
                32,
                vec![Kind::ColorMatrix {
                    input: Input::Source,
                    matrix,
                }],
            );
            f.primitives[0].space = space;
            let ops = [
                Op::Push(Group {
                    filter: Some(Arc::new(f)),
                    ..Group::new(Mode::SourceOver)
                }),
                Op::Fill {
                    shape: Some(rectangle(2.0, 2.0, 26.0, 26.0)),
                    paint: Paint::Solid([0.8, 0.3, 0.2, 0.6]),
                },
                Op::Pop,
            ];
            let pic = run(&ops, 32, 32, space);
            assert_eq!((pic.width, pic.height), (32, 32));
            if is_non_finite {
                assert!(pic.pixels.iter().all(|&b| b == 0));
            } else {
                assert!(pic.pixels.chunks_exact(4).any(|px| px[3] > 0));
            }
        }
    }

    // 3. Composite(Arithmetic) preserves alpha >= premultiplied RGB (in sRGB-encoded
    // atlas form, rgb <= srgb_encode(alpha)) and matches the exact formula.
    let mut f_arith = square_filter(
        32,
        vec![
            Kind::Flood {
                color: [0.9, 0.2, 0.1, 0.8],
            },
            Kind::Composite {
                input: Input::Source,
                input2: Input::Result(0),
                operator: Operator::Arithmetic([0.5, 0.7, 0.6, 0.1]),
            },
        ],
    );
    f_arith.primitives[1].space = Space::Srgb;
    let ops = [
        Op::Push(Group {
            filter: Some(Arc::new(f_arith)),
            ..Group::new(Mode::SourceOver)
        }),
        Op::Fill {
            shape: Some(rectangle(4.0, 4.0, 28.0, 28.0)),
            paint: Paint::Solid([0.2, 0.7, 0.9, 0.5]),
        },
        Op::Pop,
    ];
    let pic = run(&ops, 32, 32, Space::Srgb);
    let exp_a = (0.5f32 * 0.5 * 0.8 + 0.7 * 0.5 + 0.6 * 0.8 + 0.1).clamp(0.0, 1.0);
    let exp_r = (0.5f32 * 0.1 * 0.72 + 0.7 * 0.1 + 0.6 * 0.72 + 0.1).clamp(0.0, exp_a);
    let enc = |c: f32, a: f32| {
        let s = crate::image::color::srgb_decode(f64::from(c / a)) * f64::from(a);
        (crate::image::color::srgb_encode(s) * 255.0).round() as u8
    };
    let center = &pic.pixels[(16 * 32 + 16) * 4..][..4];
    assert!(
        center[3].abs_diff((exp_a * 255.0).round() as u8) <= 1,
        "center={center:?}"
    );
    assert!(
        center[0].abs_diff(enc(exp_r, exp_a)) <= 1,
        "center={center:?}"
    );
    for px in pic.pixels.chunks_exact(4) {
        let a_lin = f64::from(px[3]) / 255.0;
        let max_enc =
            ((crate::image::color::srgb_encode(a_lin) * 255.0).ceil() as u8).saturating_add(1);
        assert!(
            px[0] <= max_enc && px[1] <= max_enc && px[2] <= max_enc,
            "px={px:?} max_enc={max_enc}"
        );
    }
}

/// Regression test for `#332`: a `4.096 × 4.096` picture with a wide
/// `feDropShadow` (`σ = 341`) and a Figma-style `hardAlpha` + `feComposite(out)`
/// shadow chain must render cleanly within `paint::MEMORY` (`64 MiB`) via
/// live-range splitting and fused alpha-only `DropShadow`, with zero
/// `Error::Memory`.
#[test]
fn wide_dropshadow_and_figma_chain_fit_memory_at_4096() {
    use super::filter::{Filter, Input, Kind, Operator, Primitive};
    let size = 4096u32;
    let region = [0, 0, size as i32, size as i32];
    let rect = rectangle(1024.0, 1024.0, 3072.0, 3072.0);

    // 1. Explicit `Kind::DropShadow` with σ = 341 at 4.096 × 4.096.
    let ds = Filter {
        region,
        primitives: vec![Primitive {
            kind: Kind::DropShadow {
                input: Input::Source,
                sigma: [341.0, 341.0],
                offset: [0.0, 16.0],
                color: [0.0, 0.0, 0.0, 0.5],
            },
            subregion: region,
            space: Space::Srgb,
        }],
    };
    let ops = [
        Op::Push(Group {
            filter: Some(Arc::new(ds)),
            ..Group::new(Mode::SourceOver)
        }),
        Op::Fill {
            shape: Some(rect.clone()),
            paint: Paint::Solid([0.9, 0.4, 0.2, 1.0]),
        },
        Op::Pop,
    ];
    let area = Raster {
        x: 0,
        y: 0,
        width: size,
        height: size,
    };
    let pic = execute(&ops, area, Space::Srgb, size as f32).expect("4096 DropShadow fits MEMORY");
    let center = &pic.pixels[(2048 * size as usize + 2048) * 4..][..4];
    assert!(center[3] == 255 && center[0] > 200, "center={center:?}");
    let shadow_px = &pic.pixels[(3200 * size as usize + 2048) * 4..][..4];
    assert!(
        shadow_px[3] > 0 && shadow_px[3] < 255,
        "shadow={shadow_px:?}"
    );

    // 2. Figma-style `hardAlpha` + `feOffset` + `feGaussianBlur(σ = 341)` +
    //    `feComposite(out, in2=hardAlpha)` + tint + `feBlend(SourceGraphic)`.
    let mut hard_alpha = [0.0f32; 20];
    hard_alpha[18] = 127.0;
    let mut tint = [0.0f32; 20];
    tint[18] = 0.25;
    let figma = Filter {
        region,
        primitives: vec![
            Primitive {
                kind: Kind::Flood {
                    color: [0.0, 0.0, 0.0, 0.0],
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::ColorMatrix {
                    input: Input::SourceAlpha,
                    matrix: hard_alpha,
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::Offset {
                    input: Input::Result(1),
                    offset: [0.0, 16.0],
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::Blur {
                    input: Input::Result(2),
                    sigma: [341.0, 341.0],
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::Composite {
                    input: Input::Result(3),
                    input2: Input::Result(1),
                    operator: Operator::Mode(Mode::SourceOut),
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::ColorMatrix {
                    input: Input::Result(4),
                    matrix: tint,
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::Blend {
                    input: Input::Result(5),
                    input2: Input::Result(0),
                    mode: Mode::SourceOver,
                },
                subregion: region,
                space: Space::Srgb,
            },
            Primitive {
                kind: Kind::Blend {
                    input: Input::Source,
                    input2: Input::Result(6),
                    mode: Mode::SourceOver,
                },
                subregion: region,
                space: Space::Srgb,
            },
        ],
    };
    let ops = [
        Op::Push(Group {
            filter: Some(Arc::new(figma)),
            ..Group::new(Mode::SourceOver)
        }),
        Op::Fill {
            shape: Some(rect),
            paint: Paint::Solid([0.9, 0.4, 0.2, 1.0]),
        },
        Op::Pop,
    ];
    let pic = execute(&ops, area, Space::Srgb, size as f32).expect("4096 Figma chain fits MEMORY");
    let center = &pic.pixels[(2048 * size as usize + 2048) * 4..][..4];
    assert!(center[3] == 255 && center[0] > 200, "center={center:?}");
    let shadow_px = &pic.pixels[(3200 * size as usize + 2048) * 4..][..4];
    assert!(
        shadow_px[3] > 0 && shadow_px[3] < 255,
        "shadow={shadow_px:?}"
    );
}

/// Regression test for `#308`: a `2.656 × 2.656` blurred element renders
/// cleanly within `paint::MEMORY` with constant-in-σ blur rings.
#[test]
fn wide_blur_at_2656_fits_memory() {
    use super::filter::{Filter, Input, Kind, Primitive};
    let size = 2656u32;
    let region = [0, 0, size as i32, size as i32];
    let f = Filter {
        region,
        primitives: vec![Primitive {
            kind: Kind::Blur {
                input: Input::Source,
                sigma: [120.0, 120.0],
            },
            subregion: region,
            space: Space::Srgb,
        }],
    };
    let ops = [
        Op::Push(Group {
            filter: Some(Arc::new(f)),
            ..Group::new(Mode::SourceOver)
        }),
        Op::Fill {
            shape: Some(rectangle(600.0, 600.0, 2056.0, 2056.0)),
            paint: Paint::Solid([0.2, 0.6, 0.9, 1.0]),
        },
        Op::Pop,
    ];
    let area = Raster {
        x: 0,
        y: 0,
        width: size,
        height: size,
    };
    let pic = execute(&ops, area, Space::Srgb, size as f32).expect("2656 blur fits MEMORY");
    let center = &pic.pixels[(1328 * size as usize + 1328) * 4..][..4];
    assert!(center[3] > 250, "center={center:?}");
    let halo = &pic.pixels[(480 * size as usize + 1328) * 4..][..4];
    assert!(halo[3] > 0 && halo[3] < 255, "halo={halo:?}");
}

/// Regression test for all 3 Phase-2 live-range splitting scenarios caught in
/// review: (1) `Source -> Composite -> Blur(σ=50) -> Blend(Blur, Composite)`
/// glow filter (must not split against `c_kept`), (2) split child with
/// non-split parent bridged by a second blur, and (3) multi-tier split
/// `Source -> Matrix -> Blur(200) & Blur(160)` + direct `Source` read.
#[test]
fn phase2_live_range_splitting_scenarios_preserve_exact_pixels() {
    use super::filter::{Filter, Input, Kind, Operator, Primitive};
    let size = 512u32;
    let region = [0, 0, size as i32, size as i32];
    let rect = rectangle(128.0, 128.0, 384.0, 384.0);
    let fill = Op::Fill {
        shape: Some(rect),
        paint: Paint::Solid([0.9, 0.2, 0.1, 1.0]),
    };
    let area = Raster {
        x: 0,
        y: 0,
        width: size,
        height: size,
    };
    let prim = |kind| Primitive {
        kind,
        subregion: region,
        space: Space::Srgb,
    };

    // 1. Glow filter: `Source -> Composite(SourceOver, Flood) -> Blur(σ=50) -> Blend(Blur, Composite)`.
    let glow = Filter {
        region,
        primitives: vec![
            prim(Kind::Flood {
                color: [0.1, 0.3, 0.9, 0.5],
            }),
            prim(Kind::Composite {
                input: Input::Source,
                input2: Input::Result(0),
                operator: Operator::Mode(Mode::SourceOver),
            }),
            prim(Kind::Blur {
                input: Input::Result(1),
                sigma: [50.0, 50.0],
            }),
            prim(Kind::Blend {
                input: Input::Result(2),
                input2: Input::Result(1),
                mode: Mode::SourceOver,
            }),
        ],
    };
    let ops = [
        Op::Push(Group {
            filter: Some(Arc::new(glow)),
            ..Group::new(Mode::SourceOver)
        }),
        fill.clone(),
        Op::Pop,
    ];
    let pic = execute(&ops, area, Space::Srgb, size as f32).expect("glow renders");
    let center = &pic.pixels[(256 * size as usize + 256) * 4..][..4];
    assert!(
        center[3] == 255 && center[0] > 200,
        "glow center lost Source: {center:?}"
    );
    let corner = &pic.pixels[(64 * size as usize + 64) * 4..][..4];
    assert!(
        corner[3] > 0 && corner[2] > corner[0],
        "glow backdrop missing: {corner:?}"
    );
    let halo = &pic.pixels[(100 * size as usize + 256) * 4..][..4];
    assert!(
        halo[0] > corner[0] && halo[3] > corner[3],
        "glow blur halo missing: halo={halo:?} corner={corner:?}"
    );

    // 2. Split child with non-split parent bridged by a second blur (`past` in gap).
    let mut id_mat = [0.0f32; 20];
    (id_mat[0], id_mat[6], id_mat[12], id_mat[18]) = (1.0, 1.0, 1.0, 1.0);
    let bridged = Filter {
        region,
        primitives: vec![
            prim(Kind::ColorMatrix {
                input: Input::Source,
                matrix: id_mat,
            }),
            prim(Kind::Blur {
                input: Input::Result(0),
                sigma: [50.0, 50.0],
            }),
            prim(Kind::Blur {
                input: Input::Source,
                sigma: [9.0, 9.0],
            }),
            prim(Kind::Blend {
                input: Input::Result(1),
                input2: Input::Result(2),
                mode: Mode::SourceOver,
            }),
            prim(Kind::Blend {
                input: Input::Result(0),
                input2: Input::Result(3),
                mode: Mode::SourceOver,
            }),
        ],
    };
    let ops = [
        Op::Push(Group {
            filter: Some(Arc::new(bridged)),
            ..Group::new(Mode::SourceOver)
        }),
        fill.clone(),
        Op::Pop,
    ];
    let pic = execute(&ops, area, Space::Srgb, size as f32).expect("bridged renders");
    let center = &pic.pixels[(256 * size as usize + 256) * 4..][..4];
    assert!(
        center[3] == 255 && center[0] > 200,
        "bridged center wrong: {center:?}"
    );
    let halo = &pic.pixels[(100 * size as usize + 256) * 4..][..4];
    assert!(halo[3] > 0 && halo[0] > 0, "bridged halo wrong: {halo:?}");

    // 3. Multi-tier split: `Source -> Matrix -> Blur(200) & Blur(160)` + direct `Source` read.
    let size_mt = 1024u32;
    let region_mt = [0, 0, size_mt as i32, size_mt as i32];
    let prim_mt = |kind| Primitive {
        kind,
        subregion: region_mt,
        space: Space::Srgb,
    };
    let rect_mt = rectangle(256.0, 256.0, 768.0, 768.0);
    let multitier = Filter {
        region: region_mt,
        primitives: vec![
            prim_mt(Kind::ColorMatrix {
                input: Input::Source,
                matrix: id_mat,
            }),
            prim_mt(Kind::Blur {
                input: Input::Result(0),
                sigma: [200.0, 200.0],
            }),
            prim_mt(Kind::Blur {
                input: Input::Result(0),
                sigma: [160.0, 160.0],
            }),
            prim_mt(Kind::Blend {
                input: Input::Result(1),
                input2: Input::Result(2),
                mode: Mode::SourceOver,
            }),
            prim_mt(Kind::Blend {
                input: Input::Result(0),
                input2: Input::Result(3),
                mode: Mode::SourceOver,
            }),
            prim_mt(Kind::Blend {
                input: Input::Source,
                input2: Input::Result(4),
                mode: Mode::SourceOver,
            }),
        ],
    };
    let ops_mt = [
        Op::Push(Group {
            filter: Some(Arc::new(multitier)),
            ..Group::new(Mode::SourceOver)
        }),
        Op::Fill {
            shape: Some(rect_mt),
            paint: Paint::Solid([0.9, 0.2, 0.1, 1.0]),
        },
        Op::Pop,
    ];
    let area_mt = Raster {
        x: 0,
        y: 0,
        width: size_mt,
        height: size_mt,
    };
    let pic_mt = execute(&ops_mt, area_mt, Space::Srgb, size_mt as f32).expect("multitier renders");
    let center = &pic_mt.pixels[(512 * size_mt as usize + 512) * 4..][..4];
    assert!(
        center[3] == 255 && center[0] > 200,
        "multitier center wrong: {center:?}"
    );
    let halo = &pic_mt.pixels[(150 * size_mt as usize + 512) * 4..][..4];
    assert!(halo[3] > 0 && halo[0] > 0, "multitier halo wrong: {halo:?}");
}

#[test]
fn texture_kernels_match_bit_for_bit_and_over_clear_overwrites_all() {
    use super::pixels::CLEAR;
    use super::texture::Texture;
    use super::tiles::{Brush, Covers, Drawn, Pixels};
    use crate::simd::{Kernel, Task};

    struct Run<F>(F);
    impl<F: FnOnce()> Task for Run<F> {
        #[inline(always)]
        fn run(self) {
            (self.0)();
        }
    }

    fn assert_pixels_eq(got: &Pixels, want: &Pixels, ctx: &str) {
        for b in 0..got.len() {
            for c in 0..4 {
                for i in 0..LANES {
                    assert_eq!(
                        got[b].0[c][i].to_bits(),
                        want[b].0[c][i].to_bits(),
                        "{ctx}: block {b} channel {c} lane {i}"
                    );
                }
            }
        }
    }

    // 7 × 5 varied straight RGBA texels (transparent, translucent, opaque).
    let (w, h) = (7u32, 5u32);
    let texels: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let r = ((i * 53 + 11) % 256) as u8;
            let g = ((i * 97 + 29) % 256) as u8;
            let b = ((i * 151 + 71) % 256) as u8;
            let a = match i % 5 {
                0 => 0,
                1 => 255,
                _ => ((i * 41 + 17) % 254 + 1) as u8,
            };
            [r, g, b, a]
        })
        .collect();
    let img = texture(w, h, &texels);
    let raw_bytes = texels;

    let mut partial_covers: Covers = [[0; LANES]; 16];
    for (b, cov) in partial_covers.iter_mut().enumerate() {
        *cov = match b % 4 {
            0 => [0; LANES],
            1 => [255; LANES],
            2 => [0, 32, 64, 128, 192, 224, 254, 255],
            _ => [255, 0, 17, 0, 128, 255, 1, 0],
        };
    }

    let sentinel = Block([
        [f32::from_bits(0x7fc0_1234); LANES],
        [-9.5; LANES],
        [3.25; LANES],
        [0.77; LANES],
    ]);
    let clear_tile = [CLEAR; 16];
    let dirty_tile = [sentinel; 16];

    let transforms: &[(&str, Affine)] = &[
        ("upright_1x", IDENTITY),
        ("upright_shifted", [1.0, 0.0, 0.0, 1.0, 2.3, -1.7]),
        ("upscaled", [3.5, 0.0, 0.0, 2.75, -1.2, 0.4]),
        ("downscaled", [0.3, 0.0, 0.0, 0.4, 1.0, 0.5]),
        ("mirrored", [-1.5, 0.0, 0.0, -0.8, 10.0, 6.0]),
        ("skewed", SKEWED),
    ];

    let kernels = Kernel::supported();
    for &(tname, transform) in transforms {
        for &extend in &[Extend::Pad, Extend::Repeat, Extend::Reflect] {
            for &space in &[Space::Srgb, Space::Linear] {
                let paint = ImagePaint {
                    image: img.clone(),
                    transform,
                    extend,
                };
                let tex = Texture::new(&paint, space).unwrap();
                for &(cname, covers, start_x) in &[
                    ("partial", &partial_covers, 0),
                    ("whole", &WHOLE, 0),
                    ("clipped_col", &WHOLE, 16),
                ] {
                    let region = Bounds {
                        x0: start_x,
                        y0: 0,
                        x1: 16,
                        y1: 8,
                    };
                    let mut ref_over_clear = None::<Pixels>;
                    let mut ref_onto_clear = None::<Pixels>;
                    let mut ref_onto_dirty = None::<Pixels>;
                    for &kernel in &kernels {
                        let mut over_clear = dirty_tile;
                        let mut onto_clear = clear_tile;
                        let mut onto_dirty = [Block::splat([0.2, 0.4, 0.6, 0.5]); 16];
                        kernel.run(Run(|| {
                            let mut b = tex.brush(&raw_bytes);
                            b.start(&region);
                            let _ = b.tile([0, 0], None);
                            b.pixels_over_clear([0, 0], covers, &mut over_clear);

                            let mut b = tex.brush(&raw_bytes);
                            b.start(&region);
                            let _ = b.tile([0, 0], None);
                            b.pixels([0, 0], covers, &mut onto_clear);

                            let mut b = tex.brush(&raw_bytes);
                            b.start(&region);
                            let _ = b.tile([0, 0], None);
                            b.pixels([0, 0], covers, &mut onto_dirty);
                        }));
                        let ctx = format!("{tname}/{extend:?}/{space:?}/{cname}/{}", kernel.name());
                        // Every sentinel bit must be overwritten by `pixels_over_clear`.
                        assert_pixels_eq(&over_clear, &onto_clear, &format!("{ctx} over_clear"));
                        match (&ref_over_clear, &ref_onto_clear, &ref_onto_dirty) {
                            (Some(r1), Some(r2), Some(r3)) => {
                                assert_pixels_eq(&over_clear, r1, &format!("{ctx} k_over"));
                                assert_pixels_eq(&onto_clear, r2, &format!("{ctx} k_clear"));
                                assert_pixels_eq(&onto_dirty, r3, &format!("{ctx} k_dirty"));
                            }
                            _ => {
                                ref_over_clear = Some(over_clear);
                                ref_onto_clear = Some(onto_clear);
                                ref_onto_dirty = Some(onto_dirty);
                            }
                        }
                    }
                }
            }
        }
    }

    // Flat-tile rejection when only one corner/neighbour differs.
    let base_color = [10u8, 20, 30, 255];
    let diff_color = [10u8, 20, 31, 255];
    let side = 16u32;
    for &(label, dx, dy) in &[
        ("top_right", side - 1, 0),
        ("bottom_left", 0, 7),
        ("bottom_right", side - 1, 7),
        ("left_plus_one", 1, 0),
        ("interior", 7, 3),
    ] {
        let mut buf = base_color.repeat((side * 8) as usize);
        let idx = ((dy * side + dx) * 4) as usize;
        buf[idx..idx + 4].copy_from_slice(&diff_color);
        let img = texture(side, 8, &buf);
        let tex = Texture::new(
            &ImagePaint {
                image: img,
                transform: IDENTITY,
                extend: Extend::Pad,
            },
            Space::Srgb,
        )
        .unwrap();
        let mut b = tex.brush(&buf);
        b.start(&Bounds {
            x0: 0,
            y0: 0,
            x1: 16,
            y1: 8,
        });
        assert!(
            matches!(b.tile([0, 0], None), Drawn::Pixels),
            "{label} falsely reported flat"
        );
    }

    // Flat opaque tile: `pixels_over_clear` still overwrites every sentinel lane.
    let flat_buf = [40u8, 80, 120, 255].repeat((side * 8) as usize);
    let flat_img = texture(side, 8, &flat_buf);
    let flat_tex = Texture::new(
        &ImagePaint {
            image: flat_img,
            transform: IDENTITY,
            extend: Extend::Pad,
        },
        Space::Linear,
    )
    .unwrap();
    let mut b = flat_tex.brush(&flat_buf);
    b.start(&Bounds {
        x0: 0,
        y0: 0,
        x1: 16,
        y1: 8,
    });
    let _ = b.tile([0, 0], None);
    let mut over_clear = dirty_tile;
    let mut onto_clear = clear_tile;
    b.pixels_over_clear([0, 0], &partial_covers, &mut over_clear);
    b.pixels([0, 0], &partial_covers, &mut onto_clear);
    assert_pixels_eq(&over_clear, &onto_clear, "flat solid over_clear");

    // Zero-size texture: `pixels_over_clear` writes CLEAR to every block.
    let empty_tex = Texture::new(
        &ImagePaint {
            image: Arc::new(Image::drawn(0, 0, Vec::new())),
            transform: IDENTITY,
            extend: Extend::Pad,
        },
        Space::Srgb,
    )
    .unwrap();
    let mut b = empty_tex.brush(&[]);
    b.start(&Bounds {
        x0: 0,
        y0: 0,
        x1: 16,
        y1: 8,
    });
    let mut over_clear = dirty_tile;
    b.pixels_over_clear([0, 0], &WHOLE, &mut over_clear);
    assert_pixels_eq(&over_clear, &clear_tile, "zero-size over_clear");
}
