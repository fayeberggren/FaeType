//! The paint pipeline against `f64` evaluations of the formulas it
//! implements: the Porter–Duff and blend formulas of Compositing and
//! Blending Level 1, the OpenType colour line and gradient rules, and
//! bilinear filtering, each written out here independently of the
//! executor.

use super::*;
use crate::raster::FillRule;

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

/// The size pictures draw at, from which the fill-work limit stops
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

fn fill(paint: Paint) -> Op {
    Op::Fill { shape: None, paint }
}

/// A rectangle from (`x0`, `y0`) to (`x1`, `y1`) in pixels.
fn rectangle(x0: f64, y0: f64, x1: f64, y1: f64) -> Shape {
    polygon(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

/// The polygon through `points`, in pixels.
fn polygon(points: &[[f64; 2]]) -> Shape {
    let unit = |v: f64| (v * 256.0).round() as i32;
    Shape {
        polygons: Polygons {
            points: points.iter().map(|point| point.map(unit)).collect(),
            ends: vec![points.len()],
        },
        rule: FillRule::NonZero,
        supersample: false,
    }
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
                        let got =
                            blend::composite(mode, premultiplied(cs, sa), premultiplied(cb, da));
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
                let got = blend::composite(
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
        fill(Paint::Solid([f32::NAN, 0.5, 0.5, 1.0])),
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
    // sRGB 0,5 decodes and encodes back to byte 128.
    assert_eq!(picture.pixels, [0, 128, 128, 255]);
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
    // A supersampled shape and an even-odd one.
    let mut ring = rectangle(0.0, 0.0, 4.0, 4.0);
    ring.polygons
        .points
        .extend([[256, 256], [768, 256], [768, 768], [256, 768]]);
    ring.polygons.ends.push(8);
    ring.rule = FillRule::EvenOdd;
    ring.supersample = true;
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
    let image = Arc::new(Image::new(2, 2, texels.concat()).unwrap());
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
    assert_eq!(
        execute(&[], area(4097, 1), Space::Linear, SIZE),
        Err(Error::Size)
    );
    // Layers of 4.096² take 4 MiB each in a part of 64 rows, the least:
    // sixteen fit the 64 MiB.
    let whole = || fill(Paint::Solid([1.0; 4]));
    let nested = |n: usize| {
        let mut ops: Vec<Op> = (0..n).flat_map(|_| [push(), whole()]).collect();
        ops.extend((0..n).map(|_| Op::Pop));
        work(&ops, area(4096, 4096), Space::Linear, SIZE, 0).map(|_| ())
    };
    assert_eq!(nested(16), Ok(()));
    assert_eq!(nested(17), Err(Error::Memory));
    // Groups closed in turn free their layers.
    let mut ops = Vec::new();
    for _ in 0..8 {
        ops.extend([push(), whole(), Op::Pop]);
    }
    assert!(execute(&ops, area(1024, 1024), Space::Linear, SIZE).is_ok());
    // Images count too, each once.
    let image = Arc::new(Image::new(4096, 4096, vec![0; 4096 * 4096 * 4]).unwrap());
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
    assert_eq!(
        execute(&ops, area(1, 1), Space::Linear, SIZE),
        Err(Error::Memory)
    );
    // 2³⁰ pixel operations: a 1.024² picture's own surface and 1.023
    // whole fills of it.
    let ops: Vec<Op> = (0..1023).map(|_| whole()).collect();
    assert!(execute(&ops, area(1024, 1024), Space::Linear, SIZE).is_ok());
    let ops: Vec<Op> = (0..1024).map(|_| whole()).collect();
    assert_eq!(
        execute(&ops, area(1024, 1024), Space::Linear, SIZE),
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
fn a_fill_whose_lines_pass_the_fill_limit_abandons_the_picture() {
    // A supersampled zigzag of n lines down a 1.024 px picture: each line
    // crosses 4.096 raster rows in four 1.024-row pieces, 32.832 units.
    let zigzag = |n: i32| Shape {
        polygons: Polygons {
            points: (0..n)
                .map(|i| [i * 6, if i % 2 == 0 { 0 } else { 1024 * 256 }])
                .collect(),
            ends: vec![n as usize],
        },
        rule: FillRule::NonZero,
        supersample: true,
    };
    let walked = |n: i32| {
        let mut lines = Vec::new();
        zigzag(n)
            .polygons
            .lines_within([0, 0], 4, &mut lines, u64::MAX)
            .unwrap()
    };
    let draw = |shape: Shape, size: f32| {
        let op = Op::Fill {
            shape: Some(shape),
            paint: Paint::Solid([1.0; 4]),
        };
        execute(&[op], area(1024, 1024), Space::Linear, size).map(|_| ())
    };
    // 400 lines, 1,3 × 10⁷ units, fill a picture drawn at 1.024 px per
    // em, but not one at 16 px, whose limit is 3,2 × 10⁶.
    assert!(walked(400) < max_fill_work(1024.0) && walked(400) > max_fill_work(16.0));
    assert_eq!(draw(zigzag(400), 1024.0), Ok(()));
    assert_eq!(draw(zigzag(400), 16.0), Err(Error::Fill));
    // 40.000 lines, 1,3 × 10⁹, pass the limit up to 3.196 px, as a clip
    // too, and from there the picture's budget, the smaller, at any size.
    assert!(walked(40_000) > max_fill_work(3196.0) && walked(40_000) > MAX_WORK);
    assert_eq!(draw(zigzag(40_000), 2048.0), Err(Error::Fill));
    for size in [4096.0, 1e6] {
        assert_eq!(draw(zigzag(40_000), size), Err(Error::Work));
    }
    let mut clipped = Group::new(Mode::SourceOver);
    clipped.clip = Some(zigzag(40_000));
    let whole = fill(Paint::Solid([1.0; 4]));
    let ops = [Op::Push(clipped), whole, Op::Pop];
    assert_eq!(
        execute(&ops, area(1024, 1024), Space::Linear, 2048.0),
        Err(Error::Fill)
    );
    // The charge comes before the coverage: the rasterizer stops making
    // lines once they pass the fill's limit, and resolves no band; past
    // what is left of the picture's budget instead, the picture's limit.
    let extent = Bounds {
        x0: 0,
        y0: 0,
        x1: 1024,
        y1: 1024,
    };
    let mut rasterizer = Rasterizer::default();
    let shape = zigzag(40_000);
    let bounds = shape.pixels().intersect(&extent);
    assert_eq!(
        rasterizer.rasterize(&shape, bounds, bounds, MAX_WORK, max_fill_work(16.0), true),
        Err(Error::Fill)
    );
    assert!(rasterizer.lines.len() < 1000, "{}", rasterizer.lines.len());
    assert!(rasterizer.cover.values().is_empty());
    assert_eq!(
        rasterizer.rasterize(&shape, bounds, bounds, 1 << 24, max_fill_work(4096.0), true),
        Err(Error::Work)
    );
    // Counted alone, within the picture, it takes what walking it takes
    // and the cells of its 10 × 1.024 px bounds, one band of rows, less
    // than its strips, whose tiles cover 16 px a row and whose lines each
    // cross all 64 tile rows, and 8 for each of those 64 hits a line that
    // tiling them gathered.
    let op = Op::Fill {
        shape: Some(zigzag(400)),
        paint: Paint::Solid([1.0; 4]),
    };
    let banded = walked(400) + 10 * 1024 * 16;
    assert_eq!(
        fill_work(&[op], area(1024, 1024)),
        banded + CROSSING * 400 * 64
    );
    // Within a limit its bands fit but tiling them could pass, it does not
    // tile them, and counts its bands alone.
    let mut rasterizer = Rasterizer::default();
    let shape = zigzag(400);
    let bounds = shape.pixels().intersect(&extent);
    assert!(matches!(
        rasterizer.count(&shape, bounds, &(0..1024), banded),
        Ok((work, Fill::Bands(_))) if work == banded
    ));
    // A picture-wide square, supersampled, fills as strips: the walks of
    // its two sides, each 4.096 raster rows in four pieces, and of its top
    // edge, in four pieces too, which strips take though it covers
    // nothing; 8 for each of their hits on the 64 tile rows, 16 for each
    // side's piece and one for each of the top's; and the cells of the
    // strips' tiles, the top row's 64 and the sides' 63 more each. In
    // bands, of five of up to 252 rows, it would take its sides' walks, 8
    // for each piece each band after the first sets up again, and every
    // cell.
    let wide = Shape {
        supersample: true,
        ..rectangle(0.0, 0.0, 1024.0, 1024.0)
    };
    let op = Op::Fill {
        shape: Some(wide),
        paint: Paint::Solid([1.0; 4]),
    };
    let pieces = 2 * 4;
    let banded = pieces * CROSSING * (1 + 1024) + CROSSING * pieces * (5 - 1) + 1024 * 1024 * 16;
    let tiles = 64 + 2 * 63;
    let expected =
        (pieces + 4) * CROSSING * (1 + 1024) + CROSSING * (pieces * 16 + 4) + tiles * 16 * 16 * 16;
    assert_eq!(fill_work(&[op], area(1024, 1024)), expected);
    assert!(expected < banded / 19);
}

/// The coverage of `shape`, supersampled, within `extent` as bands of up
/// to `band` rows fill it, one job each: its lines within its bounds, as
/// the rasterizer makes them for bands. O(p + l × b + c + r) for p points,
/// l lines, b bands, c cells crossed, and r raster pixels.
fn banded(shape: &Shape, extent: Bounds, band: usize) -> Vec<u8> {
    let bounds = shape.pixels().intersect(&extent);
    let (width, height) = (bounds.width(), bounds.height());
    let unit = f64::from(UNIT * 4);
    let at = |[x, y]: [i32; 2]| {
        [
            f64::from((x - bounds.x0 * UNIT) * 4),
            f64::from((y - bounds.y0 * UNIT) * 4),
        ]
    };
    let mut lines = Vec::new();
    for contour in shape.polygons.contours() {
        for (index, &point) in contour.iter().enumerate() {
            let next = contour[(index + 1) % contour.len()];
            let (right, bottom) = (width as f64 * unit, height as f64 * unit);
            clip_edge(
                at(point),
                at(next),
                right,
                [0.0, bottom],
                |from, to, past| {
                    if !past {
                        crate::raster::push_line(&mut lines, from, to);
                    }
                },
            );
        }
    }
    let (mut batch, mut executor) = (RasterBatch::default(), CpuRasterizer::default());
    let mut cover = vec![0; width * height];
    for top in (0..height).step_by(band) {
        let rows = band.min(height - top) as u32;
        batch.clear();
        let offset = [0, top as i32 * UNIT * 4];
        batch.push(width as u32, rows, shape.rule, true, 0, &lines, offset);
        executor.job(&batch, 0, &mut cover[top * width..], width);
    }
    cover
}

#[test]
fn strips_cover_a_supersampled_fill_as_its_bands_do() {
    let unit = |v: f64| (v * 256.0).round() as i32;
    let shape = |contours: &[Vec<[f64; 2]>], rule| {
        let mut polygons = Polygons::default();
        for contour in contours {
            polygons
                .points
                .extend(contour.iter().map(|&[x, y]| [unit(x), unit(y)]));
            polygons.ends.push(polygons.points.len());
        }
        Shape {
            polygons,
            rule,
            supersample: true,
        }
    };
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    // A frame, its inner edges reversed, whose horizontal edges part the
    // windings of tile rows 1 and 62 at 20,5 and 979,5 px; a polygon past
    // every side of the picture; and stars of random points around it.
    let mut inner = rect(20.5, 20.5, 1003.5, 979.5);
    inner.reverse();
    let mut shapes = vec![
        shape(&[rect(0.5, 0.5, 1023.5, 999.5), inner], FillRule::NonZero),
        shape(
            &[vec![
                [-300.0, -200.0],
                [1500.0, 90.3],
                [1300.0, 1300.0],
                [-80.0, 700.0],
            ]],
            FillRule::NonZero,
        ),
    ];
    let mut seed = 0x2545_f491_u32;
    let mut random = |range: f64| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed % 1_000_000) / 1e6 * range - 200.0
    };
    for rule in [FillRule::NonZero, FillRule::EvenOdd, FillRule::EvenOdd] {
        let star: Vec<[f64; 2]> = (0..31).map(|_| [random(1500.0), random(1400.0)]).collect();
        shapes.push(shape(&[star], rule));
    }
    let extents = [
        Bounds {
            x0: 0,
            y0: 0,
            x1: 1024,
            y1: 1000,
        },
        Bounds {
            x0: 3,
            y0: 5,
            x1: 1021,
            y1: 997,
        },
        Bounds {
            x0: -40,
            y0: 100,
            x1: 660,
            y1: 617,
        },
        Bounds {
            x0: 0,
            y0: 0,
            x1: 300,
            y1: 1500,
        },
    ];
    let mut rasterizer = Rasterizer::default();
    for shape in &shapes {
        for extent in extents {
            let bounds = shape.pixels().intersect(&extent);
            assert!(!bounds.is_empty(), "{extent:?} covers part of {shape:?}");
            let rows = 0..bounds.height();
            let (_, fill) = rasterizer.count(shape, bounds, &rows, u64::MAX).unwrap();
            assert_eq!(fill, Fill::Strips, "{extent:?}");
            let whole = banded(shape, extent, 252);
            assert!(whole == banded(shape, extent, 13), "{extent:?}");
            // All its rows, and some, as strips and, of a few, as bands.
            for (from, to) in [(0, 0), (0, 200), (7, 133), (130, 5), (90, 91)] {
                let drawn = Bounds {
                    y0: bounds.y0 + from,
                    y1: bounds.y1 - to,
                    ..bounds
                };
                if drawn.is_empty() {
                    continue;
                }
                rasterizer
                    .rasterize(shape, bounds, drawn, u64::MAX, u64::MAX, true)
                    .unwrap();
                for y in drawn.y0..drawn.y1 {
                    let row = &whole[(y - bounds.y0) as usize * bounds.width()..];
                    assert!(
                        rasterizer.cover.span(y, bounds.x0, bounds.x1) == &row[..bounds.width()],
                        "{extent:?}, row {y} of {drawn:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_shape_resolves_only_the_rows_its_layer_holds() {
    // A mask of 2 rows leaves a group's content 2 of its 64.
    let (tall, mask) = (
        rectangle(0.0, 0.0, 64.0, 64.0),
        rectangle(0.0, 10.0, 64.0, 12.0),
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
    let mut rasterizer = Rasterizer::default();
    let mut cover = |shape: &Shape, rows| {
        let count = rasterizer.count(shape, shape.pixels(), &rows, u64::MAX);
        count.unwrap().0
    };
    // The surface, both coverages, and the 2 rows of both layers cleared
    // and filled, then composited.
    let shapes = cover(&tall, 10..12) + cover(&mask, 0..2);
    assert_eq!(
        work(&ops, area(64, 64), Space::Linear, SIZE, 0),
        Ok(64 * 64 + shapes + 5 * 2 * 64)
    );
    // Bands resolve those rows alone.
    let (bounds, limit) = (tall.pixels(), u64::MAX);
    let drawn = Bounds {
        y0: 10,
        y1: 12,
        ..bounds
    };
    let work = rasterizer.rasterize(&tall, bounds, drawn, limit, limit, true);
    assert!(matches!(
        rasterizer.count(&tall, bounds, &(10..12), limit),
        Ok((counted, Fill::Bands(_))) if work == Ok(counted)
    ));
    assert_eq!(rasterizer.cover.window(), drawn);
}

#[test]
fn strips_take_no_more_memory_than_a_band_s_scratch() {
    // A block whose top edge saws up and down in n short lines, each a hit
    // on one tile row: its strips, the top and bottom rows' 64 tiles and
    // the sides', count far less than its bands' every cell, but at 2 hits
    // a line, besides one for each 64 rows its walks count, at 280 bytes
    // each, its tiling could pass the 16 MiB scratch from about 29.200
    // lines, so it then keeps bands.
    let saw = |n: i32| {
        let mut points: Vec<[i32; 2]> = (0..=n)
            .map(|i| {
                let x = i64::from(i) * 1024 * 256 / i64::from(n);
                [x as i32, 10 * 256 + i % 2 * 64]
            })
            .collect();
        points.extend([[1024 * 256, 1000 * 256], [0, 1000 * 256]]);
        Shape {
            polygons: Polygons {
                ends: vec![points.len()],
                points,
            },
            rule: FillRule::NonZero,
            supersample: true,
        }
    };
    let extent = Bounds {
        x0: 0,
        y0: 0,
        x1: 1024,
        y1: 1024,
    };
    let mut rasterizer = Rasterizer::default();
    let mut fill = |n| {
        let shape = saw(n);
        let bounds = shape.pixels().intersect(&extent);
        rasterizer
            .count(&shape, bounds, &(0..bounds.height()), u64::MAX)
            .unwrap()
            .1
    };
    assert_eq!(fill(25_000), Fill::Strips);
    assert!(matches!(fill(35_000), Fill::Bands(_)));
    // The lines its strips need beyond its bounds count toward that as
    // they are made: past the extent's right side, a saw of 200.000 short
    // edges would each make one there, but it stops making them once its
    // tiling could pass the scratch.
    let mut shape = Shape {
        supersample: true,
        ..rectangle(0.0, 0.0, 1024.0, 1024.0)
    };
    let points = &mut shape.polygons.points;
    points.extend((0..200_000).map(|i| [1100 * 256 + i % 2 * 2560, i]));
    shape.polygons.ends.push(points.len());
    let bounds = shape.pixels().intersect(&extent);
    assert!(matches!(
        rasterizer.count(&shape, bounds, &(0..bounds.height()), u64::MAX),
        Ok((_, Fill::Bands(_)))
    ));
    assert!(
        rasterizer.beyond.capacity() < 100_000,
        "{}",
        rasterizer.beyond.capacity()
    );
}

#[test]
fn images_repeat_and_reflect_past_their_edges() {
    // Texels red, green, blue, drawn one per pixel from x = 0.
    let texels = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    let image = Arc::new(Image::new(3, 1, texels.concat()).unwrap());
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
}

#[test]
fn the_picture_limit_scales_with_its_size() {
    assert_eq!(max_work(16.0), (1 << 22) + 256 * 1024);
    assert_eq!(max_work(15.2), max_work(16.0));
    assert_eq!(max_work(f32::NAN), 1 << 22);
    assert!(max_work(1021.0) < MAX_WORK);
    assert_eq!(max_work(1022.0), MAX_WORK);
    assert_eq!(max_work(1e9), MAX_WORK);
    // At 16 px a 64² picture takes its own surface and 1.087 whole fills
    // of it, 4.456.448 pixel operations, and not 1.088; at 1.024 px all.
    let whole = || fill(Paint::Solid([1.0; 4]));
    let fills = |n| (0..n).map(|_| whole()).collect::<Vec<Op>>();
    assert_eq!(1088 * 64 * 64, max_work(16.0));
    let drawn = |n, size| execute(&fills(n), area(64, 64), Space::Linear, size).map(|_| ());
    assert_eq!(drawn(1087, 16.0), Ok(()));
    assert_eq!(drawn(1088, 16.0), Err(Error::Work));
    assert_eq!(drawn(1088, 1024.0), Ok(()));
    assert_eq!(
        work(&fills(1087), area(64, 64), Space::Srgb, 16.0, 0),
        Ok(max_work(16.0))
    );
    // A picture whose own surface passes it draws nothing.
    assert_eq!(
        execute(&[], area(4096, 4096), Space::Linear, 16.0).map(|_| ()),
        Err(Error::Work)
    );
}

/// The pixels that [`execute_image`] draws beside `images` bytes of images.
fn image(
    ops: &[Op],
    area: Raster,
    size: f32,
    images: u64,
    spent: &mut u64,
) -> Result<Vec<u8>, Error> {
    let pixels = vec![0; (area.width * area.height * 4) as usize];
    let mut image = Image::new(area.width, area.height, pixels).unwrap();
    let rows = image.rows_mut([0, 0]);
    execute_image(ops, area, size, images, spent, rows).map(|()| image.pixels)
}

#[test]
fn pictures_draw_into_straight_images_within_a_shared_budget() {
    let ops = [fill(Paint::Solid([1.0, 0.5, 0.0, 0.5]))];
    let mut work = 10;
    let pixels = image(&ops, area(2, 1), SIZE, 8, &mut work).unwrap();
    assert_eq!(pixels, [255, 128, 0, 128, 255, 128, 0, 128]);
    // The 10 spent, the image's own 2 pixels, and the fill's 2.
    assert_eq!(work, 14);
    // Its surface counts against the memory past the picture's own, of 100
    // pixels for one 10 px large, beside the images alive.
    let drawn = |width, images| image(&ops, area(width, 1), 10.0, images, &mut 0).map(|_| ());
    assert_eq!(drawn(100, MEMORY), Ok(()));
    assert_eq!(drawn(101, MEMORY - 16), Ok(()));
    assert_eq!(drawn(101, MEMORY - 15), Err(Error::Memory));
    assert_eq!(drawn(1, MEMORY + 1), Err(Error::Memory));
    // Work already spent counts against the picture's limit.
    let mut spent = MAX_WORK - 1;
    let drawn = execute_spent(&ops, area(2, 1), Space::Srgb, SIZE, &mut spent);
    assert_eq!(drawn.map(|_| ()), Err(Error::Work));
    // A refused picture still adds what it took: its own 2 pixels and the
    // fill's 2 before an unbalanced pop.
    let mut spent = 0;
    let unbalanced = [ops[0].clone(), Op::Pop];
    let drawn = execute_spent(&unbalanced, area(2, 1), Space::Srgb, SIZE, &mut spent);
    assert_eq!(drawn.map(|_| ()), Err(Error::Unbalanced));
    assert_eq!(spent, 4);
}

#[test]
fn counting_takes_the_work_drawing_takes() {
    let shape = |x0, y0, x1, y1, supersample| Shape {
        supersample,
        ..rectangle(x0, y0, x1, y1)
    };
    let group = |clip: Option<Shape>, filter: Option<Arc<Filter>>| {
        Op::Push(Group {
            opacity: 0.5,
            mode: Mode::Multiply,
            clip,
            filter,
        })
    };
    let blur = |sigma: f64| {
        Arc::new(Filter {
            region: [2, 2, 40, 30],
            primitives: vec![
                filter::Primitive {
                    kind: filter::Kind::Blur {
                        input: filter::Input::Source,
                        sigma: [sigma, sigma],
                    },
                    subregion: [0, 0, 64, 64],
                    space: Space::Linear,
                },
                filter::Primitive {
                    kind: filter::Kind::Merge {
                        inputs: vec![filter::Input::Result(0), filter::Input::SourceAlpha],
                    },
                    subregion: [4, 4, 30, 30],
                    space: Space::Srgb,
                },
            ],
        })
    };
    // A primitive of each other kind.
    let (input, input2) = (filter::Input::Source, filter::Input::Result(0));
    let color = [0.9, 0.1, 0.3, 0.5];
    let kinds = [
        filter::Kind::Transparent,
        filter::Kind::Flood { color },
        filter::Kind::Pass { input },
        filter::Kind::Offset {
            input,
            offset: [3, -2],
        },
        filter::Kind::ColorMatrix {
            input,
            matrix: [0.25; 20],
        },
        filter::Kind::Blend {
            input,
            input2,
            mode: Mode::Screen,
        },
        filter::Kind::Composite {
            input,
            input2,
            operator: filter::Operator::Arithmetic([0.5; 4]),
        },
        filter::Kind::DropShadow {
            input,
            sigma: [1.0, 4.0],
            offset: [2, 2],
            color,
        },
    ];
    let others = Arc::new(Filter {
        region: [2, 2, 40, 30],
        primitives: kinds
            .into_iter()
            .map(|kind| filter::Primitive {
                kind,
                subregion: [4, 4, 30, 30],
                space: Space::Linear,
            })
            .collect(),
    });
    let solid = |shape: Option<Shape>| Op::Fill {
        shape,
        paint: Paint::Solid([0.2, 0.4, 0.6, 0.8]),
    };
    let ops = vec![
        solid(None),
        solid(Some(shape(3.5, 4.25, 30.0, 20.5, false))),
        group(None, Some(others)),
        Op::Pop,
        group(Some(shape(1.0, 1.0, 20.0, 25.0, true)), None),
        solid(Some(shape(-5.0, 2.0, 70.0, 9.0, true))),
        Op::Mask(MaskKind::Luminance),
        solid(Some(shape(0.0, 0.0, 12.0, 12.0, false))),
        Op::Pop,
        group(Some(shape(6.0, 6.0, 26.0, 18.0, false)), Some(blur(3.0))),
        solid(Some(shape(8.0, 8.0, 16.0, 16.0, true))),
        group(None, Some(blur(0.5))),
        solid(None),
        Op::Pop,
        Op::Pop,
    ];
    for space in [Space::Linear, Space::Srgb] {
        for spent in [0, 1000] {
            let mut drawn = spent;
            assert!(execute_spent(&ops, area(48, 40), space, 32.0, &mut drawn).is_ok());
            assert_eq!(work(&ops, area(48, 40), space, 32.0, spent), Ok(drawn));
        }
        // It holds no pixels, however many the picture has.
        let mut executor = Executor::new(&ops, area(48, 40), space, 32.0).unwrap();
        let counted = executor.run(Pass::Count, &mut 0, |part| assert!(part.is_empty()));
        assert_eq!(counted, Ok(()));
    }
    // Counting stops at the limits drawing stops at.
    let spent = max_work(32.0) - 2000;
    assert_eq!(
        work(&ops, area(48, 40), Space::Linear, 32.0, spent),
        Err(Error::Work)
    );
    let mut drawn = spent;
    assert_eq!(
        execute_spent(&ops, area(48, 40), Space::Linear, 32.0, &mut drawn).map(|_| ()),
        Err(Error::Work)
    );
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

/// How many parts a picture of `ops` over `area` draws in.
fn parts(ops: &[Op], area: Raster) -> Result<usize, Error> {
    let mut count = 0;
    let mut executor = Executor::new(ops, area, Space::Linear, SIZE)?;
    executor.run(Pass::Count, &mut 0, |_| count += 1)?;
    Ok(count)
}

#[test]
fn filters_charge_the_work_and_the_memory_they_take() {
    use filter::{Input, Kind, Operator};
    let (input, last) = (Input::Source, Input::Result(0));
    let blur = |sigma| Kind::Blur { input, sigma };
    let shadow = |input, sigma| Kind::DropShadow {
        input,
        sigma,
        offset: [0; 2],
        color: [0.1, 0.2, 0.3, 0.8],
    };
    let flood = Kind::Flood {
        color: [0.9, 0.6, 0.2, 0.5],
    };
    let two = |second| vec![flood.clone(), second];
    // For each pixel: the picture's and the group's composite; the layer's
    // and its fill's where the filter reads it; for each primitive its
    // result's, one more an input, and a blur's passes; and 4 for each time
    // it turns the flood, in sRGB-encoded values, into linear light.
    let cases = [
        (vec![flood.clone()], 2 + 1 + 4),
        (vec![blur([0.0; 2])], 4 + 2),
        (vec![blur([3.0, 2.0])], 4 + 2 + 10),
        (vec![blur([1.5, 0.8])], 4 + 2 + 16),
        (vec![shadow(input, [3.0, 2.0])], 4 + 2 + 10),
        (vec![shadow(input, [1.5, 0.8])], 4 + 2 + 16),
        (two(Kind::Pass { input: last }), 2 + 1 + 2 + 4),
        (
            two(Kind::Composite {
                input,
                input2: last,
                operator: Operator::Mode(Mode::SourceOver),
            }),
            4 + 1 + 3 + 4,
        ),
        (
            two(Kind::Merge {
                inputs: vec![last, input, last],
            }),
            4 + 1 + 4 + 2 * 4,
        ),
    ];
    for (kinds, each) in cases {
        let ops = filter_ops(32, kinds.clone());
        let work = work(&ops, area(32, 32), Space::Linear, SIZE, 0);
        assert_eq!(work, Ok(each * 32 * 32), "{kinds:?}");
    }
    // Recursive passes hold their input and result, 16 bytes a pixel each,
    // and their own 8: 64 MiB for 1.677.721 pixels.
    let count = |side, kinds| parts(&filter_ops(side, kinds), area(side, side));
    assert_eq!(count(1295, vec![blur([1.5, 0.8])]), Ok(1));
    assert_eq!(count(1296, vec![blur([1.5, 0.8])]), Ok(2));
    // A drop shadow frees its shadow: 1.024² images take 16 MiB each, and
    // each primitive of a chain holds three of them.
    let mut chain = vec![shadow(input, [0.0; 2])];
    chain.extend((0..4).map(|i| shadow(Input::Result(i), [0.0; 2])));
    assert_eq!(count(1024, chain), Ok(1));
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

/// Filters of each primitive over `region`, among them blurs of both kinds
/// and results read from beyond the pixels they show.
fn filters(region: [i32; 4]) -> Vec<Filter> {
    use filter::{Input, Kind, Operator};
    let (source, last) = (Input::Source, Input::Result(0));
    let blur = |input, sigma| Kind::Blur { input, sigma };
    let shadow = |sigma| Kind::DropShadow {
        input: source,
        sigma,
        offset: [6, -5],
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
            offset: [-9, 7],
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

/// The bits of the colour of `ops` over `area`, drawn in parts of `rows`
/// rows.
fn drawn_in(rows: usize, ops: &[Op], area: Raster, space: Space) -> Vec<[u32; 4]> {
    let mut executor = Executor::new(ops, area, space, SIZE).unwrap();
    let area = Bounds::of(area);
    let mut colors = Vec::new();
    for y0 in (area.y0..area.y1).step_by(rows) {
        let part = Bounds {
            y0,
            y1: area.y1.min(y0 + rows as i32),
            ..area
        };
        executor.windows = window::windows(&executor.extents, area, part, SIZE);
        let root = executor.part(part, Pass::Draw).unwrap();
        colors.extend(root.values().iter().map(|color| color.map(f32::to_bits)));
    }
    colors
}

#[test]
fn a_picture_draws_in_parts_as_it_does_whole() {
    let check = |ops: &[Op], area: Raster, rows: &[usize]| {
        for space in [Space::Linear, Space::Srgb] {
            let whole = drawn_in(area.height as usize, ops, area, space);
            for &rows in rows {
                assert!(
                    drawn_in(rows, ops, area, space) == whole,
                    "{space:?}, {rows} rows a part: {ops:?}"
                );
            }
        }
    };
    for ops in groups() {
        check(&ops, area(14, 12), &[6, 1]);
    }
    for filter in filters([-12, -10, 40, 36]) {
        for (x, y) in [(8.0, 9.0), (-7.5, 3.0), (19.25, 21.0)] {
            check(&filtered(filter.clone(), x, y), area(24, 24), &[12, 5]);
        }
    }
    // Slanted edges, past the picture's sides too, filled as bands and,
    // supersampled past an atlas entry, as strips.
    let star = |supersample| {
        let point = |k: i32| {
            let angle = f64::from(k) * 0.8 * std::f64::consts::PI + 0.3;
            [330.0 + 345.0 * angle.cos(), 300.0 + 345.0 * angle.sin()]
        };
        Shape {
            supersample,
            ..polygon(&std::array::from_fn::<_, 5, _>(|k| point(k as i32)))
        }
    };
    for supersample in [false, true] {
        let mut group = Group::new(Mode::Multiply);
        group.clip = Some(star(supersample));
        let ops = [
            fill(Paint::Solid([0.9, 0.7, 0.2, 0.8])),
            Op::Push(group),
            Op::Fill {
                shape: Some(star(supersample)),
                paint: Paint::Solid([0.3, 0.8, 0.6, 0.7]),
            },
            Op::Pop,
        ];
        check(&ops, area(640, 620), &[310, 77]);
    }
}

#[test]
fn a_picture_whose_layers_pass_the_memory_draws_in_parts() {
    // Five layers of 1.024² pixels take 16 MiB each: whole, one too many
    // for the 64 MiB. Opaque, they show their shape as it is.
    let triangle = Op::Fill {
        shape: Some(polygon(&[[-100.0, 40.0], [1100.0, 0.0], [500.0, 1024.0]])),
        paint: Paint::Solid([0.2, 0.5, 0.8, 1.0]),
    };
    let alone = [triangle];
    let nested = |n| {
        let mut ops = vec![Op::Push(Group::new(Mode::SourceOver)); n];
        ops.extend(alone.clone());
        ops.extend(vec![Op::Pop; n]);
        held_whole(&ops)
    };
    let square = area(1024, 1024);
    assert_eq!(parts(&nested(4), square), Ok(1));
    let nested = nested(5);
    assert_eq!(parts(&nested, square), Ok(2));
    let mut spent = 0;
    let picture = execute_spent(&nested, square, Space::Srgb, SIZE, &mut spent).unwrap();
    assert!(picture == execute(&alone, square, Space::Srgb, SIZE).unwrap());
    assert_eq!(work(&nested, square, Space::Srgb, SIZE, 0), Ok(spent));
    let image = |ops, area, size| image(ops, area, size, 0, &mut 0).unwrap();
    assert!(image(&nested, square, SIZE) == image(&alone, square, SIZE));
    // So does an image whose surface alone passes it, 16 bytes for each
    // pixel past a picture's own 64², as a pattern's skewed tile's may.
    let tile = area(2048, 2100);
    assert!(image(&alone, tile, 64.0) == image(&alone, tile, SIZE));
    // And so does one with a filter that reads more rows than a side has.
    let blur = filter::Kind::Blur {
        input: filter::Input::Source,
        sigma: [12.0; 2],
    };
    let mut tall = square_filter(8, vec![blur]);
    let region = [0, -99, 8, 4195];
    (tall.region, tall.primitives[0].subregion) = (region, region);
    let mut group = Group::new(Mode::SourceOver);
    group.filter = Some(Arc::new(tall));
    let ops = [Op::Push(group), alone[0].clone(), Op::Pop];
    assert_eq!(parts(&ops, area(8, 4096)), Ok(2));
    // Halving counts what each half reads again, here for 17 ops with 3
    // points.
    let mut executor = Executor::new(&nested, square, Space::Srgb, SIZE).unwrap();
    assert_eq!(executor.part_work(), 17 * PLAN_WORK + 3);
    for part in executor.area.halves() {
        executor.windows = window::windows(&executor.extents, executor.area, part, SIZE);
        executor.part(part, Pass::Count).unwrap();
    }
    assert_eq!(
        spent,
        1024 * 1024 + executor.work + 2 * (17 * PLAN_WORK + 3)
    );
    // A picture that halving cannot make fit ends within its limit.
    executor.images = MEMORY + 1;
    executor.limit = 1024 * 1024 + 2 * executor.part_work() - 1;
    let halved = executor.run(Pass::Draw, &mut 0, |_| {});
    assert_eq!(halved, Err(Error::Work));
}

#[test]
fn a_part_counts_all_that_it_reads_again() {
    // An op, a primitive, a point, a gradient stop, and a primitive's input
    // each.
    let work = |ops: &[Op]| {
        let executor = Executor::new(ops, area(8, 8), Space::Linear, SIZE).unwrap();
        executor.part_work()
    };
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
    let filtered = |kinds| work(&filter_ops(8, kinds));
    let merge = |inputs| filter::Kind::Merge { inputs };
    let source = filter::Input::Source;
    assert_eq!(work(&[gradient(3)]), PLAN_WORK + 3);
    assert_eq!(filtered(vec![merge(vec![])]), 4 * PLAN_WORK);
    assert_eq!(filtered(vec![merge(vec![]); 2]), 5 * PLAN_WORK);
    assert_eq!(filtered(vec![merge(vec![source; 3])]), 4 * PLAN_WORK + 3);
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
fn a_filter_region_too_large_to_run_whole_draws_as_a_whole_one() {
    // 300² pixels are more than 4 × 24² and less than 4 × 4.096².
    let region = [-140, -150, 160, 150];
    for filter in filters(region) {
        assert!(!filter::runs_whole(region, 24.0) && filter::runs_whole(region, SIZE));
        for (x, y) in [(8.0, 9.0), (-7.5, 3.0), (19.25, 21.0)] {
            let ops = filtered(filter.clone(), x, y);
            let cut = execute(&ops, area(24, 24), Space::Srgb, 24.0).unwrap();
            let whole = execute(&ops, area(24, 24), Space::Srgb, SIZE).unwrap();
            assert!(
                (cut.pixels.iter().zip(&whole.pixels)).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{:?} at {x}, {y}",
                filter.primitives
            );
        }
    }
    // One over 4.096 px a side draws, whatever its size.
    let far = 1 << 24;
    let filter = filters([-far, -far, far, far]).swap_remove(0);
    let near = filters(region).swap_remove(0);
    let draw = |filter| execute(&filtered(filter, 8.0, 9.0), area(24, 24), Space::Srgb, 24.0);
    assert_eq!(draw(filter), draw(near));
}

#[test]
fn a_cut_recursive_blur_keeps_every_alpha_a_later_primitive_can_show() {
    use filter::{Input, Kind};
    // Opaque wherever it is, a pixel keeps its colour however faint its
    // alpha: 70 to 94 px from the square, past where an `f32` holds one.
    let mut opaque = [0.0; 20];
    (opaque[0], opaque[6], opaque[12], opaque[19]) = (1.0, 1.0, 1.0, 1.0);
    let region = [-140, -150, 160, 150];
    for sigma in [[1.8, 1.8], [1.999, 0.7], [1.999, 0.0]] {
        let kinds = [
            Kind::Blur {
                input: Input::Source,
                sigma,
            },
            Kind::ColorMatrix {
                input: Input::Result(0),
                matrix: opaque,
            },
        ];
        let mut group = Group::new(Mode::SourceOver);
        group.filter = Some(Arc::new(Filter {
            region,
            primitives: kinds
                .map(|kind| filter::Primitive {
                    kind,
                    subregion: region,
                    space: Space::Srgb,
                })
                .to_vec(),
        }));
        let square = Op::Fill {
            shape: Some(rectangle(-130.0, -45.5, -70.0, 14.5)),
            paint: Paint::Solid([0.1, 0.5, 1.0, 1.0]),
        };
        let ops = [Op::Push(group), square, Op::Pop];
        let draw = |size| execute(&ops, area(24, 24), Space::Srgb, size).unwrap();
        let (cut, whole) = (draw(24.0), draw(SIZE));
        assert!(cut == whole, "σ {sigma:?}");
        let lit = |p: &[u8]| p[2] != 0;
        assert!(whole.pixels.chunks(4).any(lit) && !whole.pixels.chunks(4).all(lit));
    }
}

#[test]
fn a_filter_runs_whole_only_where_its_images_fit_the_memory() {
    let square = |side| filter::runs_whole([0, 0, side, side], SIZE);
    assert!(square(915) && !square(916));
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
    assert!(work(&ops, area(1024, 1024), Space::Srgb, 1024.0, 0).is_ok());
}
