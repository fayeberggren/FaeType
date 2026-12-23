//! COLR glyphs of hand-built faces: version preference, palettes and the
//! foreground colour, boundedness, ignored subgraphs, and limits.

use std::borrow::Cow;
use std::sync::Arc;

use super::*;
use crate::face::{Face, FaceInstance, Meter, Scratch};
use crate::outline::Command;
use crate::outline::glyf::tests::{composite, simple_glyph, tables};
use crate::tables::sbix::tests::sbix;
use crate::tables::tests::{Bytes, sfnt};

/// A paint graph to serialise; children follow their parents.
#[derive(Clone)]
pub(crate) enum P {
    Layers(u32, u8),
    Solid(u16, i16),
    /// A PaintVarSolid of variation index base 0.
    VarSolid(u16, i16),
    Glyph(u16, Box<P>),
    ColrGlyph(u16),
    Translate(i16, i16, Box<P>),
    /// A PaintTransform of a 16.16 matrix.
    Transform([i32; 6], Box<P>),
    Composite(u8, Box<P>, Box<P>),
    Linear([i16; 6], Vec<(i16, u16)>),
    /// A table of an unknown format.
    Unknown,
}

/// The offset in `out` of `p` written there, its children after it.
fn write(p: &P, out: &mut Bytes) -> usize {
    let at = out.len();
    let patch = |out: &mut Bytes, field: usize, child: usize| {
        let offset = (child - at) as u32;
        out.0[field..field + 3].copy_from_slice(&offset.to_be_bytes()[1..]);
    };
    match p {
        P::Layers(first, count) => {
            out.u8(1).u8(*count).u32(*first);
        }
        P::Solid(palette, alpha) => {
            out.u8(2).u16(*palette).i16(*alpha);
        }
        P::VarSolid(palette, alpha) => {
            out.u8(3).u16(*palette).i16(*alpha).u32(0);
        }
        P::Glyph(glyph, child) => {
            out.u8(10).u24(0).u16(*glyph);
            let c = write(child, out);
            patch(out, at + 1, c);
        }
        P::ColrGlyph(glyph) => {
            out.u8(11).u16(*glyph);
        }
        P::Translate(dx, dy, child) => {
            out.u8(14).u24(0).i16(*dx).i16(*dy);
            let c = write(child, out);
            patch(out, at + 1, c);
        }
        P::Transform(matrix, child) => {
            out.u8(12).u24(0).u24(7);
            for &v in matrix {
                out.i32(v);
            }
            let c = write(child, out);
            patch(out, at + 1, c);
        }
        P::Composite(mode, source, backdrop) => {
            out.u8(32).u24(0).u8(*mode).u24(0);
            let s = write(source, out);
            patch(out, at + 1, s);
            let b = write(backdrop, out);
            patch(out, at + 5, b);
        }
        P::Linear(points, stops) => {
            out.u8(4).u24(16);
            for &v in points {
                out.i16(v);
            }
            out.u8(0).u16(stops.len() as u16);
            for &(offset, palette) in stops {
                out.i16(offset).u16(palette).i16(0x4000);
            }
        }
        P::Unknown => {
            out.u8(200).u32(0);
        }
    }
    at
}

/// A COLR table: version 1 base glyphs and their paints, layers (each a
/// paint referenced `n` times in a row), clip boxes, and version 0 base
/// glyphs and layer records.
pub(crate) fn colr(
    bases: &[(u16, P)],
    layers: &[(P, usize)],
    clips: &[(u16, u16, [i16; 4])],
    v0: &[(u16, u16, u16)],
    v0_layers: &[(u16, u16)],
) -> Vec<u8> {
    let mut out = Bytes::default();
    let header = 34;
    out.bytes(&[0; 34]);
    let v0_at = out.len();
    for &(glyph, first, count) in v0 {
        out.u16(glyph).u16(first).u16(count);
    }
    let v0_layers_at = out.len();
    for &(glyph, palette) in v0_layers {
        out.u16(glyph).u16(palette);
    }
    let base_list = out.len();
    out.u32(bases.len() as u32);
    for &(glyph, _) in bases {
        out.u16(glyph).u32(0);
    }
    let layer_list = out.len();
    let total: usize = layers.iter().map(|(_, n)| n).sum();
    out.u32(total as u32);
    out.bytes(&vec![0; 4 * total]);
    let clip_list = out.len();
    out.u8(1).u32(clips.len() as u32);
    for &(start, end, _) in clips {
        out.u16(start).u16(end).u24(0);
    }
    for (index, &(_, _, b)) in clips.iter().enumerate() {
        let at = (out.len() - clip_list) as u32;
        let field = clip_list + 5 + 7 * index + 4;
        out.0[field..field + 3].copy_from_slice(&at.to_be_bytes()[1..]);
        out.u8(1).i16(b[0]).i16(b[1]).i16(b[2]).i16(b[3]);
    }
    for (index, (_, paint)) in bases.iter().enumerate() {
        let at = (write(paint, &mut out) - base_list) as u32;
        let field = base_list + 4 + 6 * index + 2;
        out.0[field..field + 4].copy_from_slice(&at.to_be_bytes());
    }
    let mut index = 0;
    for (paint, n) in layers {
        let at = (write(paint, &mut out) - layer_list) as u32;
        for _ in 0..*n {
            let field = layer_list + 4 + 4 * index;
            out.0[field..field + 4].copy_from_slice(&at.to_be_bytes());
            index += 1;
        }
    }
    let mut h = Bytes::default();
    h.u16(1)
        .u16(v0.len() as u16)
        .u32(if v0.is_empty() { 0 } else { v0_at as u32 })
        .u32(if v0_layers.is_empty() {
            0
        } else {
            v0_layers_at as u32
        })
        .u16(v0_layers.len() as u16)
        .u32(base_list as u32)
        .u32(layer_list as u32)
        .u32(if clips.is_empty() {
            0
        } else {
            clip_list as u32
        })
        .u32(0)
        .u32(0);
    assert_eq!(h.len(), header);
    out.0[..header].copy_from_slice(&h.0);
    out.0
}

/// A CPAL table of one palette: opaque red, half-transparent green, and
/// opaque blue.
pub(crate) fn cpal() -> Vec<u8> {
    let mut t = Bytes::default();
    t.u16(0).u16(3).u16(1).u16(3).u32(14).u16(0);
    t.bytes(&[0, 0, 255, 255, 0, 255, 0, 128, 255, 0, 0, 255]);
    t.0
}

/// A face of upem 1.000 whose glyph 1 is a square from (0, 0) to (1.000,
/// 1.000), glyph 2 one of 500 units drawn from (0, 250), at its `hmtx`
/// bearing of 0, and glyph 3 a zigzag of curves, with `extra` tables.
pub(crate) fn face(extra: &[(&[u8; 4], Vec<u8>)]) -> FaceInstance {
    let square = |a: i16, b: i16| {
        simple_glyph(
            &[vec![(a, a, true), (a, b, true), (b, b, true), (b, a, true)]],
            false,
        )
    };
    // Glyph 3: a zigzag of 12.000 quadratic curves.
    let mut zigzag = vec![(0, 0, true)];
    for i in 0..12_000i16 {
        zigzag.push((i, if i % 2 == 0 { 1000 } else { -1000 }, false));
        zigzag.push((i + 1, 0, true));
    }
    let glyphs = [
        vec![],
        square(0, 1000),
        square(250, 750),
        simple_glyph(&[zigzag], false),
    ];
    face_of(&glyphs, extra)
}

/// A face of upem 1.000 holding `glyphs`, each advancing 500 units, with
/// `extra` tables.
pub(crate) fn face_of(glyphs: &[Vec<u8>], extra: &[(&[u8; 4], Vec<u8>)]) -> FaceInstance {
    let count = glyphs.len() as u16;
    let (glyf, loca, hmtx) = tables(glyphs);
    let mut head = Bytes::default();
    head.u32(0x0001_0000)
        .u32(0)
        .u32(0)
        .u32(0x5f0f_3cf5)
        .u16(0)
        .u16(1000);
    head.bytes(&[0; 16])
        .i16(0)
        .i16(0)
        .i16(1000)
        .i16(1000)
        .u16(0)
        .u16(8)
        .i16(2)
        .i16(0)
        .i16(0);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000)
        .i16(800)
        .i16(-200)
        .i16(90)
        .bytes(&[0; 24])
        .u16(count);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(count);
    let mut list = vec![
        (b"glyf", glyf),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp.0),
    ];
    list.extend(extra.iter().cloned());
    list.sort_by_key(|(tag, _)| **tag);
    let data = sfnt(0x0001_0000, &list);
    FaceInstance::new(Arc::new(Face::parse(Cow::Owned(data), 0).unwrap()), &[])
}

/// 10 px per em, the pen on a whole pixel, palette 0, white text.
const STYLE: Style = Style {
    size: 10.0,
    phase: [0.0, 0.0],
    palette: 0,
    foreground: [1.0, 1.0, 1.0, 1.0],
};

fn draw(instance: &FaceInstance, glyph: u16) -> std::result::Result<Rendered, Error> {
    render(instance, glyph, &STYLE, &mut Scratch::default())
}

/// [`STYLE`] at 256 px per em, where the picture's own limit
/// ([`crate::paint::max_work`]), 205.520.896, leaves a glyph all of
/// [`MAX_DECODE_WORK`] and room to draw.
///
/// [`MAX_DECODE_WORK`]: crate::color::colr::MAX_DECODE_WORK
const CAPPED: Style = Style {
    size: 256.0,
    ..STYLE
};

fn draw_capped(instance: &FaceInstance, glyph: u16) -> std::result::Result<Rendered, Error> {
    render(instance, glyph, &CAPPED, &mut Scratch::default())
}

fn picture(rendered: Rendered) -> ColorPicture {
    match rendered {
        Rendered::Picture(picture) => picture,
        other => panic!("expected a picture, got {other:?}"),
    }
}

/// The RGBA of pixel (`x`, `y`), relative to the pen's pixel.
fn pixel(p: &ColorPicture, x: i32, y: i32) -> [u8; 4] {
    let (px, py) = (x - p.x, y - p.y);
    assert!(px >= 0 && py >= 0 && (px as u32) < p.picture.width && (py as u32) < p.picture.height);
    let at = 4 * (py as usize * p.picture.width as usize + px as usize);
    p.picture.pixels[at..at + 4].try_into().unwrap()
}

fn glyph_fill(glyph: u16, palette: u16) -> P {
    P::Glyph(glyph, Box::new(P::Solid(palette, 0x4000)))
}

#[test]
fn version_0_layers_stack_in_linear_light_and_version_1_is_preferred() {
    let table = colr(
        &[(3, glyph_fill(2, 2))],
        &[],
        &[],
        &[(1, 0, 2), (2, 1, 9), (3, 0, 1)],
        &[(1, 0), (2, 1)],
    );
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(
        (p.x, p.y, p.picture.width, p.picture.height),
        (0, -10, 10, 10)
    );
    assert_eq!(pixel(&p, 0, -1), [255, 0, 0, 255]);
    // Half-transparent green over red, in linear light.
    let encode = |v: f64| (crate::image::color::srgb_encode(v) * 255.0).round() as u8;
    let alpha = 128.0 / 255.0;
    assert_eq!(
        pixel(&p, 2, -5),
        [encode(1.0 - alpha), encode(alpha), 0, 255]
    );
    // Glyph 3 has both: version 1's blue square wins.
    let p = picture(draw(&instance, 3).unwrap());
    assert_eq!((p.x, p.y, p.picture.width, p.picture.height), (0, -8, 5, 6));
    assert_eq!(pixel(&p, 4, -4), [0, 0, 255, 255]);
    // Glyph 2's records run past the table.
    assert_eq!(draw(&instance, 2), Ok(Rendered::Absent));
}

#[test]
fn colour_references_take_the_palette_and_the_foreground() {
    let table = colr(
        &[
            (1, P::Glyph(1, Box::new(P::Solid(0xFFFF, 0x2000)))),
            (2, P::Glyph(1, Box::new(P::Solid(7, 0x4000)))),
        ],
        &[],
        &[],
        &[],
        &[],
    );
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let style = Style {
        foreground: [1.0, 1.0, 1.0, 0.5],
        palette: 9,
        ..STYLE
    };
    let rendered = render(&instance, 1, &style, &mut Scratch::default()).unwrap();
    let p = picture(rendered);
    // White at alpha 0,5 × 0,5, premultiplied in linear light.
    let c = (crate::image::color::srgb_encode(0.25) * 255.0).round() as u8;
    assert_eq!(pixel(&p, 5, -5), [c, c, c, 64]);
    assert!(p.reads_foreground);
    // An entry past the palette is transparent.
    let p = picture(draw(&instance, 2).unwrap());
    assert!(p.picture.pixels.iter().all(|&v| v == 0));
    assert!(!p.reads_foreground);
}

#[test]
fn glyphs_without_a_clip_box_draw_only_when_bounded() {
    let solid = || Box::new(P::Solid(0, 0x4000));
    let composite = |mode| P::Composite(mode, solid(), Box::new(glyph_fill(2, 2)));
    let bases = [
        (1, P::Solid(0, 0x4000)),
        (2, P::Translate(10, 0, solid())),
        // SRC, DEST, SRC_IN, SRC_OVER, CLEAR, DEST_OUT, XOR.
        (3, composite(1)),
        (4, composite(2)),
        (5, composite(5)),
        (6, composite(3)),
        (7, composite(0)),
        (8, composite(8)),
        (9, composite(11)),
        (10, P::Layers(0, 2)),
        (11, P::ColrGlyph(1)),
        (12, P::Solid(1, 0x4000)),
        (13, P::ColrGlyph(12)),
    ];
    let layers = [(glyph_fill(1, 0), 1), (P::Solid(1, 0x4000), 1)];
    let table = colr(&bases, &layers, &[(12, 12, [0, 0, 500, 500])], &[], &[]);
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    for glyph in [1, 2, 3, 6, 9, 10, 11] {
        assert_eq!(
            draw(&instance, glyph),
            Ok(Rendered::Nothing),
            "glyph {glyph}"
        );
    }
    // DEST and DEST_OUT keep the backdrop, the small blue square; SRC_IN
    // gives red within it.
    for (glyph, color) in [
        (4, [0, 0, 255, 255]),
        (8, [0, 0, 0, 0]),
        (5, [255, 0, 0, 255]),
    ] {
        let p = picture(draw(&instance, glyph).unwrap());
        assert_eq!(
            (p.x, p.y, p.picture.width, p.picture.height),
            (0, -8, 5, 6),
            "glyph {glyph}"
        );
        assert_eq!(pixel(&p, 4, -4), color, "glyph {glyph}");
    }
    assert_eq!(draw(&instance, 7), Ok(Rendered::Nothing));
    // A clip box bounds a glyph's unbounded fill, and the glyph's where
    // another references it.
    let half = (crate::image::color::srgb_encode(0.5) * 255.0).round() as u8;
    for glyph in [12, 13] {
        let p = picture(draw(&instance, glyph).unwrap());
        assert_eq!((p.x, p.y, p.picture.width, p.picture.height), (0, -5, 5, 5));
        assert_eq!(pixel(&p, 2, -2), [0, half, 0, 128]);
    }
}

#[test]
fn a_clip_box_clips_the_glyph() {
    let table = colr(
        &[(1, P::Solid(2, 0x4000)), (2, glyph_fill(1, 0))],
        &[],
        &[(1, 2, [100, 100, 450, 1000])],
        &[],
        &[],
    );
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    for glyph in [1, 2] {
        let p = picture(draw(&instance, glyph).unwrap());
        assert_eq!(
            (p.x, p.y, p.picture.width, p.picture.height),
            (1, -10, 4, 9)
        );
        // The clip box's right edge at 4,5 px.
        assert_eq!(pixel(&p, 4, -5)[3], 128);
        assert_eq!(pixel(&p, 3, -5)[3], 255);
    }
}

#[test]
fn a_clip_box_around_an_outline_leaves_its_edges_as_they_are() {
    // Glyph 2 of the face covers 5 × 5 px from half a pixel up, boxed by
    // itself, by more, and half a pixel short of its right side.
    let boxes = [[0, 250, 500, 750], [-100, 0, 1000, 1000], [0, 0, 450, 1000]];
    let edges = [[128, 255], [128, 255], [64, 128]];
    for (clip, edge) in boxes.into_iter().zip(edges) {
        let table = colr(&[(1, glyph_fill(2, 0))], &[], &[(1, 1, clip)], &[], &[]);
        let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
        let p = picture(draw(&instance, 1).unwrap());
        assert_eq!(pixel(&p, 2, -3)[3], 128, "{clip:?}");
        assert_eq!([-3, -5].map(|y| pixel(&p, 4, y)[3]), edge, "{clip:?}");
    }
}

#[test]
fn a_glyph_far_past_the_coordinate_limit_draws_as_a_near_one_does() {
    // The unit square as a band across the clip box, turned by 20°, its
    // ends 150 px and 4,5 × 10⁹ px away, past where `f32` places pixels.
    let one = 1 << 16;
    let turn = [61_584, 22_415, -22_415, 61_584, 500 * one, 300 * one];
    let widen = |by: i32, child: P| P::Transform([by * one, 0, 0, one, 0, 0], Box::new(child));
    let band = |child: P| P::Transform(turn, Box::new(child));
    let square = || P::Translate(-500, 0, Box::new(glyph_fill(1, 0)));
    let table = colr(
        &[
            (1, band(widen(30, square()))),
            (2, band(widen(30_000, widen(30_000, square())))),
        ],
        &[],
        &[(1, 2, [0, 0, 1000, 1000])],
        &[],
        &[],
    );
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let [near, far] = [1, 2].map(|glyph| picture(draw(&instance, glyph).unwrap()));
    assert_eq!(
        [(5, -6), (1, -1)].map(|(x, y)| pixel(&near, x, y)[3]),
        [255, 0]
    );
    let mut apart = near.picture.pixels.iter().zip(&far.picture.pixels);
    assert!(apart.all(|(a, b)| a.abs_diff(*b) <= 2));
}

#[test]
fn a_glyph_scaled_far_past_the_coordinate_limit_keeps_the_end_that_is_near() {
    // The unit square from 297 px and 9 × 10⁹ px left of the clip box to
    // 3 px inside it, where two terms that `f32` rounds cancel.
    let one = 1 << 16;
    let widen = |by: i32, child: P| P::Transform([by * one, 0, 0, one, 0, 0], Box::new(child));
    let ending = |child: P| P::Translate(300, 0, Box::new(child));
    let square = || P::Translate(-1000, 0, Box::new(glyph_fill(1, 0)));
    let table = colr(
        &[
            (1, ending(widen(30, square()))),
            (2, ending(widen(30_000, widen(30_000, square())))),
        ],
        &[],
        &[(1, 2, [0, 0, 1000, 1000])],
        &[],
        &[],
    );
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let [near, far] = [1, 2].map(|glyph| picture(draw(&instance, glyph).unwrap()));
    assert_eq!(pixel(&near, 2, -1)[3], 255);
    assert_eq!(near.picture, far.picture);
}

#[test]
fn ill_formed_and_cyclic_paints_are_ignored_with_their_subgraphs() {
    let bases = [
        // A cycle through PaintColrLayers: layer 1 is the root itself.
        (1, P::Layers(0, 2)),
        // A cycle through PaintColrGlyph, glyph 2 → 3 → 2.
        (2, P::Layers(2, 2)),
        (3, P::ColrGlyph(2)),
        // Layers past the LayerList, an unknown format, a missing base
        // glyph, and a glyph past maxp's count, beside a good layer.
        (4, P::Layers(5, 9)),
        (5, P::Layers(4, 5)),
    ];
    let layers = [
        (glyph_fill(1, 0), 1),
        (P::Layers(0, 2), 1),
        (glyph_fill(2, 2), 1),
        (P::ColrGlyph(3), 1),
        (glyph_fill(2, 2), 1),
        (P::Unknown, 1),
        (P::ColrGlyph(40), 1),
        (glyph_fill(400, 0), 1),
        (glyph_fill(2, 0xFFFF), 1),
    ];
    let table = colr(&bases, &layers, &[], &[], &[]);
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    // Layer 1, a PaintColrLayers equal to the root but a separate table,
    // draws the red square once more before meeting the cycle.
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(pixel(&p, 5, -5), [255, 0, 0, 255]);
    let p = picture(draw(&instance, 2).unwrap());
    assert_eq!((p.x, p.y, p.picture.width, p.picture.height), (0, -8, 5, 6));
    assert_eq!(pixel(&p, 4, -4), [0, 0, 255, 255]);
    assert_eq!(draw(&instance, 4), Ok(Rendered::Nothing));
    let p = picture(draw(&instance, 5).unwrap());
    assert_eq!(pixel(&p, 4, -4), [255, 255, 255, 255]);
    // A COLR table without CPAL, or a truncated one, is ignored.
    let table = colr(&bases, &layers, &[], &[], &[]);
    let instance = face(&[(b"COLR", table.clone())]);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Absent));
    let instance = face(&[(b"COLR", table[..20].to_vec()), (b"CPAL", cpal())]);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Absent));
}

#[test]
fn deep_or_wide_graphs_abandon_the_glyph() {
    let nested = |n: usize| {
        let mut p = glyph_fill(2, 0);
        for _ in 0..n {
            p = P::Translate(0, 0, Box::new(p));
        }
        p
    };
    // The solid sits at depth n + 2.
    let table = colr(&[(1, nested(62)), (2, nested(63))], &[], &[], &[], &[]);
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    assert!(matches!(draw(&instance, 1), Ok(Rendered::Picture(_))));
    assert_eq!(draw(&instance, 2), Err(Error::Graph("paint graph depth")));
    // n layers each of n leaves: 1 + n + 2n² visits.
    let wide = |n: u8| {
        let layers = [
            (P::Layers(u32::from(n), n), usize::from(n)),
            (glyph_fill(2, 0), usize::from(n)),
        ];
        let table = colr(&[(1, P::Layers(0, n))], &layers, &[], &[], &[]);
        face(&[(b"COLR", table), (b"CPAL", cpal())])
    };
    assert!(matches!(draw(&wide(100), 1), Ok(Rendered::Picture(_))));
    assert_eq!(
        draw(&wide(255), 1),
        Err(Error::Graph("paint tables per glyph"))
    );
    // At 100 px per em 9 layers of 12.000 curves each compile to 24 MiB, as
    // the heaviest real glyph does at 2.200, and 25 to 66, past the limit.
    // The clip box, left of them, shows none.
    let curves = |n: u8| {
        let clip = [(1, 1, [-200, 0, -100, 100])];
        let layers = [(glyph_fill(3, 0), usize::from(n))];
        let table = colr(&[(1, P::Layers(0, n))], &layers, &clip, &[], &[]);
        let style = Style {
            size: 100.0,
            ..STYLE
        };
        let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
        render(&instance, 1, &style, &mut Scratch::default())
    };
    assert_eq!(curves(9), Ok(Rendered::Nothing));
    assert_eq!(curves(25), Err(Error::Graph("compiled size")));
}

#[test]
fn gradients_fill_in_paint_space() {
    // Red at x = 0 to blue at x = 1.000, under the glyph.
    let gradient = P::Linear([0, 0, 1000, 0, 0, 1000], vec![(0, 0), (0x4000, 2)]);
    let table = colr(&[(1, P::Glyph(1, Box::new(gradient)))], &[], &[], &[], &[]);
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let p = picture(draw(&instance, 1).unwrap());
    let encode = |v: f64| (crate::image::color::srgb_encode(v) * 255.0).round() as u8;
    for x in 0..10 {
        let t = (f64::from(x) + 0.5) / 10.0;
        assert_eq!(pixel(&p, x, -3), [encode(1.0 - t), 0, encode(t), 255]);
    }
}

#[test]
fn colr_is_preferred_to_colour_bitmaps() {
    let png = crate::bitmap::tests::solid(2, 2, [0, 255, 0]);
    let record = Some(([0, 0], *b"png ", png));
    let strikes = sbix(0, 4, &[(10, vec![None, record.clone(), record, None])]);
    let table = colr(&[(1, glyph_fill(1, 2))], &[], &[], &[], &[]);
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal()), (b"sbix", strikes)]);
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(pixel(&p, 5, -5), [0, 0, 255, 255]);
    match draw(&instance, 2) {
        Ok(Rendered::Bitmap(bitmap)) => {
            assert_eq!((bitmap.width, bitmap.height), (2, 2));
            assert_eq!(&bitmap.pixels[..4], [0, 255, 0, 255]);
        }
        other => panic!("expected the bitmap, got {other:?}"),
    }
    assert_eq!(draw(&instance, 3), Ok(Rendered::Absent));
}

/// Glyphs whose outlines are heavy to load or to transform but draw
/// little: 1 empty; 2 to 14 a binary tree of composites over it; 15 a
/// composite of the tree twice, too large to load; then [`HEAVY`] roots,
/// each a composite of the tree's top, loading 2¹⁴ glyphs; [`HEAVY`]
/// failing roots, each a composite of glyph 15; and a glyph of 1.000
/// points at one place.
fn heavy_glyphs() -> Vec<Vec<u8>> {
    let xy = 0x0002;
    let pair = |below: u16| composite(&[(below, xy, [0, 0], vec![]), (below, xy, [0, 0], vec![])]);
    let mut glyphs = vec![vec![], vec![]];
    for level in 2..=15u16 {
        glyphs.push(pair(level - 1));
    }
    for top in [14, 15] {
        for _ in 0..HEAVY {
            glyphs.push(composite(&[(top, xy, [0, 0], vec![])]));
        }
    }
    glyphs.push(simple_glyph(&[vec![(0, 0, true); 1000]], false));
    glyphs
}

const HEAVY: u16 = 600;
const ROOTS: u16 = 16;
const FAILING: u16 = ROOTS + HEAVY;
const DENSE: u16 = FAILING + HEAVY;

/// Appends to `layers` groups of at most 255 layers that together draw
/// the `count` layers from `first`, and returns the paint drawing them.
/// O(count / 255).
fn cover(first: usize, count: usize, layers: &mut Vec<(P, usize)>) -> P {
    let start: usize = layers.iter().map(|(_, n)| n).sum();
    let mut groups = 0;
    for at in (0..count).step_by(255) {
        let n = (count - at).min(255) as u8;
        layers.push((P::Layers((first + at) as u32, n), 1));
        groups += 1;
    }
    P::Layers(start as u32, groups)
}

#[test]
fn outline_work_past_its_limit_abandons_the_glyph() {
    use crate::color::colr::MAX_DECODE_WORK;
    let glyphs = heavy_glyphs();
    // What each kind of glyph costs, from its decoder's work.
    let plain = face_of(&glyphs, &[]);
    let mut scratch = Scratch::default();
    let mut commands = Vec::new();
    let mut load = |glyph: u16, commands: &mut Vec<Command>| {
        commands.clear();
        let loaded = plain.outline(glyph, crate::outline::IDENTITY, &mut scratch, commands);
        (loaded.is_ok(), scratch.work())
    };
    let (root_ok, root) = load(ROOTS, &mut commands);
    assert!(root_ok && commands.is_empty());
    // 2¹⁴ glyphs visited and 2¹⁴ − 1 component records read, at 6 units.
    assert_eq!(root, (1 << 14) + 6 * ((1 << 14) - 1));
    let (failing_ok, failing) = load(FAILING, &mut commands);
    assert!(!failing_ok && failing > 1 << 14, "{failing}");
    let (_, dense) = load(DENSE, &mut commands);
    let mut points = crate::flatten::Polygons::default();
    let sampled = crate::flatten::flatten_within(&commands, &mut points, usize::MAX).unwrap();
    assert_eq!(points.points.len(), 1);
    let visit = (commands.len() + sampled) as u64;
    // The most of each that fit the limit.
    let roots = (MAX_DECODE_WORK / root) as usize;
    let failures = (MAX_DECODE_WORK / failing) as usize;
    let groups = ((MAX_DECODE_WORK - dense) / (255 * visit)) as u8;
    assert!(roots < usize::from(HEAVY) && failures < usize::from(HEAVY) && groups < 254);
    // Layers from 0: the roots, then the failing roots; from 1200: the
    // dense glyph 255 times; from 1455: glyphs past maxp's count; from
    // 1710: one root 255 times; from 1965: 254 groups of the 255 dense
    // layers; then the groups that cover the roots and failing roots.
    let heavy = 2 * usize::from(HEAVY);
    let mut layers: Vec<(P, usize)> = (0..heavy)
        .map(|i| (glyph_fill(ROOTS + i as u16, 0), 1))
        .collect();
    layers.push((glyph_fill(DENSE, 0), 255));
    layers.extend((0..255).map(|i| (glyph_fill(60_000 + i, 0), 1)));
    layers.push((glyph_fill(ROOTS, 0), 255));
    layers.push((P::Layers(heavy as u32, 255), 254));
    let failing_at = usize::from(HEAVY);
    let bases = [
        (1, cover(0, roots, &mut layers)),
        (2, cover(0, roots + 1, &mut layers)),
        (3, cover(failing_at, failures, &mut layers)),
        (4, cover(failing_at, failures + 1, &mut layers)),
        (5, P::Layers(heavy as u32 + 765, groups)),
        (6, P::Layers(heavy as u32 + 765, groups + 1)),
        // Glyphs past maxp's count cost nothing, and one glyph loads once.
        (7, P::Layers(heavy as u32 + 255, 255)),
        (8, P::Layers(heavy as u32 + 510, 255)),
    ];
    let table = colr(&bases, &layers, &[], &[], &[]);
    let fresh = || face_of(&glyphs, &[(b"COLR", table.clone()), (b"CPAL", cpal())]);
    let instance = fresh();
    for glyph in [1, 3, 5, 7, 8] {
        assert!(draw_capped(&instance, glyph).is_ok(), "glyph {glyph}");
    }
    // The roots' loads are all glyph 1 spends; glyph 9 has no COLR
    // presentation.
    let work = |glyph| colr::decode_work(&instance, glyph, &CAPPED, &mut Scratch::default());
    assert_eq!(work(1), Ok(Some(roots as u64 * root)));
    assert_eq!(work(2), Err(Error::Graph("decoding work")));
    assert_eq!(work(9), Ok(None));
    for glyph in [2, 4, 6] {
        assert_eq!(
            draw_capped(&instance, glyph),
            Err(Error::Graph("decoding work")),
            "glyph {glyph}"
        );
    }
    // Decoding work within its limit, or a unit past it, stays under what a
    // picture lets out at 256 px, and leaves the strain at 0.
    assert!(MAX_DECODE_WORK < super::drain(CAPPED.size));
    assert_eq!(instance.face().strain(Meter::Picture), 0);
    // The load past the cap stops within a record past what the glyph had
    // left, not at the end of its 2¹⁴ visits.
    let mut scratch = Scratch::default();
    assert_eq!(
        render(&fresh(), 2, &CAPPED, &mut scratch),
        Err(Error::Graph("decoding work"))
    );
    let left = MAX_DECODE_WORK - roots as u64 * root;
    assert!((left + 1..=left + 6).contains(&scratch.work()));
}

#[test]
fn layers_past_the_table_strain_their_face_by_the_work_before_them() {
    // Glyph 1's version 0 layers load 40 heavy roots; glyph 2's load the
    // same roots, then run past the table's records.
    let count = 40;
    let records: Vec<(u16, u16)> = (0..count).map(|i| (ROOTS + i, 0)).collect();
    let table = colr(&[], &[], &[], &[(1, 0, count), (2, 0, count + 1)], &records);
    let instance = face_of(&heavy_glyphs(), &[(b"COLR", table), (b"CPAL", cpal())]);
    let work = colr::decode_work(&instance, 1, &STYLE, &mut Scratch::default());
    let work = work.unwrap().unwrap();
    let (limit, drain) = (crate::paint::max_work(STYLE.size), super::drain(STYLE.size));
    assert!(work > drain && work < limit, "{work}");
    assert_eq!(instance.face().strain(Meter::Picture), 0);
    assert_eq!(draw(&instance, 2), Ok(Rendered::Absent));
    let level = instance.face().strain(Meter::Picture);
    assert_eq!(level, 32 * (work - drain));
}

#[test]
fn pictures_that_draw_nothing_let_out_no_more_than_they_add() {
    // Glyph 1's version 0 layers load 40 heavy roots, which draw
    // nothing; glyph 2's load the empty glyph 1, then run past the
    // table's records, which no atlas remembers.
    let count = 40;
    let mut records: Vec<(u16, u16)> = (0..count).map(|i| (ROOTS + i, 0)).collect();
    records.push((1, 0));
    let table = colr(&[], &[], &[], &[(1, 0, count), (2, count, 2)], &records);
    let instance = face_of(&heavy_glyphs(), &[(b"COLR", table), (b"CPAL", cpal())]);
    let level = || instance.face().strain(Meter::Picture);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Nothing));
    let heavy = level();
    assert!(heavy > 0);
    let mut scratch = Scratch::default();
    for _ in 0..3 {
        assert_eq!(
            render(&instance, 2, &STYLE, &mut scratch),
            Ok(Rendered::Absent)
        );
        assert!(scratch.work() > 0);
        assert_eq!(level(), heavy);
    }
}

/// Glyph `comb`, a sawtooth of 390 teeth 3.000 units high, each 20 wide,
/// over a base 100 units deep, and `pair`, a composite of two such combs
/// apart, whose two components make its overlap test run: nearly every one
/// of its 1.566 points is a lowest or a highest of its contour, and the
/// test takes 16.901 units of work at 10 px per em.
fn combs() -> Vec<Vec<u8>> {
    let mut comb: Vec<(i16, i16, bool)> = Vec::new();
    for tooth in 0..390 {
        comb.push((20 * tooth, 0, true));
        comb.push((20 * tooth + 10, 3000, true));
    }
    comb.extend([(7800, 0, true), (7800, -100, true), (0, -100, true)]);
    let xy = 0x0002;
    vec![
        vec![],
        simple_glyph(&[comb], false),
        composite(&[(1, xy, [0, 0], vec![]), (1, xy, [8000, 0], vec![])]),
    ]
}

#[test]
fn the_overlap_test_runs_once_per_glyph_within_the_cap() {
    use crate::color::colr::MAX_DECODE_WORK;
    // Glyphs 1 and 2 draw the pair once and twice; glyph 3 510 times.
    let mut layers = vec![(glyph_fill(2, 0), 510)];
    let bases = [
        (1, P::Layers(0, 1)),
        (2, P::Layers(0, 2)),
        (3, cover(0, 510, &mut layers)),
    ];
    let table = colr(&bases, &layers, &[], &[], &[]);
    let glyphs = combs();
    let instance = face_of(&glyphs, &[(b"COLR", table), (b"CPAL", cpal())]);
    let work = |glyph| {
        colr::decode_work(&instance, glyph, &STYLE, &mut Scratch::default())
            .unwrap()
            .unwrap()
    };
    // The pair's load, its visit, and its overlap test, as the compiler
    // takes them at 10 px per em.
    let plain = face_of(&glyphs, &[]);
    let mut scratch = Scratch::default();
    let mut commands = Vec::new();
    plain
        .outline(2, crate::outline::IDENTITY, &mut scratch, &mut commands)
        .unwrap();
    let load = scratch.work();
    commands.clear();
    let at = [0.01, 0.0, 0.0, -0.01, 0.0, 0.0];
    let info = plain.outline(2, at, &mut scratch, &mut commands).unwrap();
    let mut polygons = crate::flatten::Polygons::default();
    let sampled = crate::flatten::flatten_within(&commands, &mut polygons, usize::MAX).unwrap();
    let visit = (commands.len() + sampled) as u64;
    let (flagged, test) = plain.overlap_within(info, &polygons, u64::MAX, &mut scratch);
    assert!(!flagged && test > visit, "{test}");
    // The test is charged on the first visit only.
    assert_eq!(work(1), load + visit + test);
    assert_eq!(work(2), load + 2 * visit + test);
    assert_eq!(work(3), load + 510 * visit + test);
    // Charged on every visit, it would pass the picture's limit, which is
    // the smaller at 10 px per em.
    let limit = paint::max_work(STYLE.size);
    assert!(
        limit < MAX_DECODE_WORK && 510 * (visit + test) > limit,
        "{test}"
    );
}

/// A COLR table `table` with the item variation store whose one region
/// peaks at 1 on one axis and whose one delta set sums that region
/// `regions` times, in a face of one axis from 0 to 1, at the default
/// and at 1. O(regions).
fn varied(table: Vec<u8>, regions: u16) -> (FaceInstance, FaceInstance) {
    use crate::tables::Tag;
    let mut store = Bytes::default();
    store.u16(1).u32(12).u16(1).u32(22);
    store.u16(1).u16(1).i16(0).i16(0x4000).i16(0x4000);
    store.u16(1).u16(0).u16(regions);
    for _ in 0..regions {
        store.u16(0);
    }
    for _ in 0..regions {
        store.u8(0);
    }
    let mut fvar = Bytes::default();
    fvar.u32(0x0001_0000)
        .u16(16)
        .u16(2)
        .u16(1)
        .u16(20)
        .u16(0)
        .u16(8);
    fvar.tag(b"wght").i32(0).i32(0).i32(0x10000).u16(0).u16(256);
    let mut table = table;
    let store_at = table.len() as u32;
    table.extend(store.0);
    table[30..34].copy_from_slice(&store_at.to_be_bytes());
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal()), (b"fvar", fvar.0)]);
    let varied = FaceInstance::new(instance.face().clone(), &[(Tag::new(b"wght"), 1.0)]);
    (instance, varied)
}

#[test]
fn variation_deltas_count_as_decoding_work() {
    use crate::color::colr::MAX_DECODE_WORK;
    // Each visit to the varied solid reads one delta of 64.000 regions,
    // besides the four the root's clip-box lookup may read.
    let regions = 64_000u16;
    let visits = MAX_DECODE_WORK / u64::from(regions) - 4;
    assert!((255..510).contains(&visits));
    let layers = [
        (P::Glyph(2, Box::new(P::VarSolid(0, 0x4000))), 255),
        (P::Layers(0, 255), 2),
    ];
    let bases = [(1, P::Layers(0, 255)), (2, P::Layers(255, 2))];
    let (instance, varied) = varied(colr(&bases, &layers, &[], &[], &[]), regions);
    // At the default nothing varies, and deltas cost nothing.
    assert!(matches!(draw(&instance, 2), Ok(Rendered::Picture(_))));
    assert!(draw_capped(&varied, 1).is_ok());
    assert_eq!(draw_capped(&varied, 2), Err(Error::Graph("decoding work")));
    // At 10 px the picture's own limit, 5.530.624, binds first.
    assert!(crate::paint::max_work(STYLE.size) < MAX_DECODE_WORK / 2);
    assert_eq!(draw(&varied, 1), Err(Error::Graph("decoding work")));
}

#[test]
fn each_clip_box_lookup_counts_four_deltas() {
    use crate::color::colr::MAX_DECODE_WORK;
    // Glyphs 1 and 2 draw glyph 3, a solid clipped to its clip box, 64
    // and 65 times; at 64.000 regions per delta, each clip-box lookup,
    // the root's too, may read four deltas, and nothing else varies.
    let regions = 64_000u16;
    let lookup = 4 * u64::from(regions);
    assert_eq!(MAX_DECODE_WORK / lookup, 65);
    let layers = [(P::ColrGlyph(3), 65)];
    let bases = [
        (1, P::Layers(0, 64)),
        (2, P::Layers(0, 65)),
        (3, P::Solid(0, 0x4000)),
    ];
    let table = colr(&bases, &layers, &[(3, 3, [0, 0, 500, 500])], &[], &[]);
    let (instance, varied) = varied(table, regions);
    let work = |instance: &FaceInstance, glyph| {
        colr::decode_work(instance, glyph, &CAPPED, &mut Scratch::default())
    };
    assert_eq!(work(&varied, 1), Ok(Some(65 * lookup)));
    assert_eq!(work(&varied, 2), Err(Error::Graph("decoding work")));
    assert!(matches!(draw_capped(&varied, 1), Ok(Rendered::Picture(_))));
    // At the default no delta is read.
    assert_eq!(work(&instance, 2), Ok(Some(0)));
}

/// An `SVG ` table whose records map each glyph range to its document,
/// records naming one slice sharing its bytes.
pub(crate) fn svg_table(records: &[(u16, u16, &[u8])]) -> Vec<u8> {
    let mut t = Bytes::default();
    t.u16(0).u32(10).u32(0);
    t.u16(records.len() as u16);
    let mut at = 2 + 12 * records.len();
    let mut placed: Vec<(*const u8, usize)> = Vec::new();
    let mut documents = Vec::new();
    for &(first, last, document) in records {
        let offset = match placed.iter().position(|&(p, _)| p == document.as_ptr()) {
            Some(i) => placed[i].1,
            None => {
                placed.push((document.as_ptr(), at));
                documents.extend_from_slice(document);
                at += document.len();
                at - document.len()
            }
        };
        t.u16(first)
            .u16(last)
            .u32(offset as u32)
            .u32(document.len() as u32);
    }
    let mut data = t.0;
    data.extend(documents);
    data
}

/// `data` as one gzip member of stored DEFLATE blocks.
fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 0xff];
    let mut chunks = data.chunks(0xffff).peekable();
    if data.is_empty() {
        out.extend([1, 0, 0, 0xff, 0xff]);
    }
    while let Some(chunk) = chunks.next() {
        let last = chunks.peek().is_none();
        let length = chunk.len() as u16;
        out.push(u8::from(last));
        out.extend(length.to_le_bytes());
        out.extend((!length).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend(crate::compress::crc32(0, data).to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    out
}

/// `prefix`, then `count` times `fill`, then `suffix`, as one gzip member
/// of a fixed-Huffman DEFLATE block that repeats `fill` by copies of 258
/// bytes at distance 2: a document of megabytes in kilobytes.
fn gzip_run(prefix: &[u8], fill: [u8; 2], count: usize, suffix: &[u8]) -> Vec<u8> {
    struct Bits {
        out: Vec<u8>,
        acc: u64,
        used: u32,
    }
    impl Bits {
        fn put(&mut self, value: u32, bits: u32) {
            self.acc |= u64::from(value) << self.used;
            self.used += bits;
            while self.used >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.used -= 8;
            }
        }
        /// A Huffman code, its first bit the most significant.
        fn code(&mut self, value: u32, bits: u32) {
            for i in (0..bits).rev() {
                self.put((value >> i) & 1, 1);
            }
        }
        fn literal(&mut self, byte: u8) {
            match byte {
                0..=143 => self.code(0x30 + u32::from(byte), 8),
                _ => self.code(0x190 + u32::from(byte) - 144, 9),
            }
        }
    }
    let mut bits = Bits {
        out: vec![0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 0xff],
        acc: 0,
        used: 0,
    };
    // BFINAL, then BTYPE 01: fixed Huffman codes.
    bits.put(1, 1);
    bits.put(1, 2);
    prefix.iter().for_each(|&b| bits.literal(b));
    let mut left = count;
    if left > 0 {
        fill.iter().for_each(|&b| bits.literal(b));
        left -= 1;
    }
    while left >= 129 {
        // Length 258 is code 285, distance 2 code 1, neither with extra
        // bits.
        bits.code(0xc5, 8);
        bits.code(1, 5);
        left -= 129;
    }
    let rest = fill.repeat(left);
    rest.iter().for_each(|&b| bits.literal(b));
    suffix.iter().for_each(|&b| bits.literal(b));
    bits.code(0, 7);
    bits.put(0, 7);
    let mut crc = crate::compress::crc32(0, prefix);
    let run = fill.repeat(1 << 15);
    let mut left = 2 * count;
    while left > 0 {
        let n = left.min(run.len());
        crc = crate::compress::crc32(crc, &run[..n]);
        left -= n;
    }
    crc = crate::compress::crc32(crc, suffix);
    let mut out = bits.out;
    out.extend(crc.to_le_bytes());
    out.extend(((prefix.len() + 2 * count + suffix.len()) as u32).to_le_bytes());
    out
}

const GLYPHS: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <rect id="glyph1" x="0" y="-1000" width="1000" height="1000"
        fill="var(--color0, yellow)"/>
  <g id="glyph2">
    <rect x="0" y="-1000" width="500" height="1000" fill="currentColor"/>
    <rect x="500" y="-1000" width="500" height="1000" fill="var(--color1)"/>
  </g>
  <rect id="glyph3" x="0" y="-1000" width="1000" height="1000"
        fill="var(--color7, #0000ff)" opacity="0"/>
</svg>"##;

#[test]
fn svg_glyphs_draw_their_element_with_the_palette_and_the_text_colour() {
    let instance = face(&[(b"SVG ", svg_table(&[(1, 3, GLYPHS)])), (b"CPAL", cpal())]);
    let p = picture(draw(&instance, 1).unwrap());
    // 10 px per em; y = 0 is the baseline, and the glyph lies above it.
    assert_eq!(
        (p.x, p.y, p.picture.width, p.picture.height),
        (0, -10, 10, 10)
    );
    assert_eq!(pixel(&p, 5, -5), [255, 0, 0, 255]);
    assert!(!p.reads_foreground);
    // currentColor is the text's colour; palette entry 1 is half
    // transparent green, its alpha multiplying the fill's opacity.
    let p = picture(draw(&instance, 2).unwrap());
    assert_eq!(pixel(&p, 2, -5), [255, 255, 255, 255]);
    assert!(p.reads_foreground);
    let green = pixel(&p, 7, -5);
    assert_eq!((green[0], green[2], green[3]), (0, 0, 128));
    assert_eq!(draw(&instance, 3), Ok(Rendered::Nothing));
    // No element for the glyph, and no record for it, fall through.
    assert_eq!(draw(&instance, 0), Ok(Rendered::Absent));
    let instance = face(&[(b"SVG ", svg_table(&[(1, 2, GLYPHS)]))]);
    // Without CPAL the variable takes its fallback.
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(pixel(&p, 5, -5), [255, 255, 0, 255]);
    assert_eq!(draw(&instance, 3), Ok(Rendered::Absent));
}

/// A glyph whose element is a `use` draws what the `use` references, and
/// one that references itself draws nothing.
#[test]
fn svg_glyphs_whose_element_is_a_use_draw_its_target() {
    let document = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <defs><rect id="square" x="0" y="-1000" width="1000" height="1000" fill="#00f"/></defs>
  <use id="glyph1" href="#square"/>
  <use id="glyph2" href="#square" x="500"/>
  <use id="glyph3" href="#glyph3"/>
</svg>"##;
    let instance = face(&[(b"SVG ", svg_table(&[(1, 3, document)]))]);
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(
        (p.x, p.y, p.picture.width, p.picture.height),
        (0, -10, 10, 10)
    );
    assert_eq!(pixel(&p, 5, -5), [0, 0, 255, 255]);
    // The `use`'s own x moves what it draws.
    let p = picture(draw(&instance, 2).unwrap());
    assert_eq!((p.x, p.picture.width), (5, 10));
    assert_eq!(pixel(&p, 12, -5), [0, 0, 255, 255]);
    assert_eq!(draw(&instance, 3), Ok(Rendered::Nothing));
}

/// A `currentColor` reads the text colour only where `color` keeps its
/// initial value, the text colour, or takes one of the same bits.
#[test]
fn svg_glyphs_read_the_text_colour_only_through_current_color() {
    let document = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <g id="glyph1" color="red">
    <rect x="0" y="-1000" width="1000" height="1000" fill="currentColor"/>
  </g>
  <rect id="glyph2" x="0" y="-1000" width="1000" height="1000" fill="#00f"/>
  <rect id="glyph3" x="0" y="-1000" width="1000" height="1000"
        fill="var(--color9, currentColor)"/>
</svg>"##;
    let instance = face(&[(b"SVG ", svg_table(&[(1, 3, document)])), (b"CPAL", cpal())]);
    let reads = |glyph, foreground| {
        let style = Style {
            foreground,
            ..STYLE
        };
        picture(render(&instance, glyph, &style, &mut Scratch::default()).unwrap()).reads_foreground
    };
    let white = [1.0, 1.0, 1.0, 1.0];
    assert!(!reads(1, white));
    assert!(reads(1, [1.0, 0.0, 0.0, 1.0]));
    assert!(!reads(2, white));
    // A palette variable past the palette takes its fallback.
    assert!(reads(3, white));
}

#[test]
fn svg_documents_are_gunzipped_and_parsed_once_per_face() {
    let compressed = gzip(GLYPHS);
    let table = svg_table(&[(1, 1, &compressed), (2, 2, &compressed)]);
    let instance = face(&[(b"SVG ", table.clone()), (b"CPAL", cpal())]);
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(pixel(&p, 5, -5), [255, 0, 0, 255]);
    let svg = crate::tables::svg::Svg::new(&table).unwrap();
    let documents = instance.face().svg_documents();
    let (one, two) = (svg.document(1).unwrap(), svg.document(2).unwrap());
    let parsed = documents.get(one).unwrap();
    assert!(Arc::ptr_eq(&parsed, &documents.get(two).unwrap()));
    // A document that does not parse is ignored.
    let instance = face(&[(b"SVG ", svg_table(&[(1, 1, b"<svg")]))]);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Absent));
}

#[test]
fn a_faces_svg_documents_keep_at_most_128_mib() {
    // Nine documents of 15 MiB of outline commands each, 28 bytes a command,
    // for glyphs 1 to 9, and a small one for glyph 10: eight fit within the
    // 128 MiB a face keeps.
    const COMMANDS: usize = (15 << 20) / 28;
    let document = |glyph: u16| {
        let prefix = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph{glyph}" x="0" y="-1000"
                 width="1000" height="1000"/><defs><path d="M0 0"#
        );
        gzip_run(prefix.as_bytes(), *b"h1", COMMANDS, br#""/></defs></svg>"#)
    };
    let documents: Vec<Vec<u8>> = (1..=9).map(document).collect();
    let small = br#"<svg xmlns="http://www.w3.org/2000/svg">
        <rect id="glyph10" x="0" y="-1000" width="1000" height="1000"/></svg>"#;
    let mut records: Vec<(u16, u16, &[u8])> = (1..=9)
        .map(|glyph| (glyph, glyph, documents[glyph as usize - 1].as_slice()))
        .collect();
    records.push((10, 10, small));
    let table = svg_table(&records);
    assert!(table.len() < 4 << 20, "{}", table.len());
    let glyphs = vec![vec![]; 11];
    let instance = face_of(&glyphs, &[(b"SVG ", table.clone())]);
    for glyph in 1..=8 {
        assert!(matches!(draw(&instance, glyph), Ok(Rendered::Picture(_))));
    }
    // The ninth would pass the cap: it is dropped, and the glyph falls to
    // the next format, here none; the small one still fits.
    assert_eq!(draw(&instance, 9), Ok(Rendered::Absent));
    assert!(matches!(draw(&instance, 10), Ok(Rendered::Picture(_))));
    // The cap is the face's: another face of the same table draws it.
    let other = face_of(&glyphs, &[(b"SVG ", table)]);
    assert!(matches!(draw(&other, 9), Ok(Rendered::Picture(_))));
}

/// A font's document may be as long as a gzip-compressed one inflates to,
/// though a document of its own may be longer.
#[test]
fn an_svg_glyphs_document_has_its_own_input_limit() {
    let most = crate::compress::Limits::SVG.output as usize;
    assert!(most < crate::svg::Limits::DEFAULT.input);
    let mut document = br#"<svg xmlns="http://www.w3.org/2000/svg">
        <rect id="glyph1" x="0" y="-1000" width="1000" height="1000"/></svg>"#
        .to_vec();
    for (length, draws) in [(most, true), (most + 1, false)] {
        document.resize(length, b' ');
        let instance = face(&[(b"SVG ", svg_table(&[(1, 1, &document)]))]);
        let drawn = matches!(draw(&instance, 1), Ok(Rendered::Picture(_)));
        assert_eq!(drawn, draws, "{length}");
    }
}

#[test]
fn a_face_reads_at_most_128_mib_of_svg_documents() {
    // Nine documents of 15 MiB of blanks each, of which only the last ends
    // its root element.
    let document = |glyph: u16| {
        let prefix = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph{glyph}" x="0" y="-1000"
                 width="1000" height="1000"/><!--"#
        );
        let end: &[u8] = if glyph == 9 { b"--></svg>" } else { b"-->" };
        gzip_run(prefix.as_bytes(), *b"  ", (15 << 20) / 2, end)
    };
    let documents: Vec<Vec<u8>> = (1..=9).map(document).collect();
    // Glyphs 10 and 11 share a document of 4.000 blocks that hold nothing,
    // each its 3-bit header and the fixed code's 7-bit end of the block, four
    // in 5 bytes; 10's lacks its last byte.
    let mut blocks = gzip_run(
        br#"<svg xmlns="http://www.w3.org/2000/svg"><rect id="glyph11" x="0" y="-1000"
             width="1000" height="1000"/></svg>"#,
        *b"  ",
        0,
        b"",
    );
    blocks.splice(10..10, [0x02, 0x08, 0x20, 0x80, 0].repeat(1000));
    let cut = blocks[..blocks.len() - 1].to_vec();
    let mut records: Vec<(u16, u16, &[u8])> = (1..=9)
        .map(|glyph| (glyph, glyph, documents[glyph as usize - 1].as_slice()))
        .collect();
    records.extend([(10, 10, cut.as_slice()), (11, 11, blocks.as_slice())]);
    let table = svg_table(&records);
    let glyphs = vec![vec![]; 12];
    // Those that do not parse, and so keep nothing, count as those that do.
    // The first eight leave room for one of the last two, whose blocks count
    // 1 KiB each, and not for both.
    let instance = face_of(&glyphs, &[(b"SVG ", table.clone())]);
    for glyph in [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 9] {
        assert_eq!(draw(&instance, glyph), Ok(Rendered::Absent));
    }
    let other = face_of(&glyphs, &[(b"SVG ", table)]);
    for glyph in [9, 10, 11] {
        let absent = draw(&other, glyph) == Ok(Rendered::Absent);
        assert_eq!(absent, glyph == 10);
    }
}

#[test]
fn colr_is_preferred_to_svg_and_svg_to_colour_bitmaps() {
    let png = crate::bitmap::tests::solid(2, 2, [0, 255, 0]);
    let record = Some(([0, 0], *b"png ", png));
    let strikes = sbix(0, 4, &[(10, vec![None, record.clone(), record, None])]);
    let table = colr(&[(1, glyph_fill(1, 2))], &[], &[], &[], &[]);
    let instance = face(&[
        (b"COLR", table),
        (b"CPAL", cpal()),
        (b"SVG ", svg_table(&[(1, 2, GLYPHS)])),
        (b"sbix", strikes),
    ]);
    // COLR's blue, not SVG's red.
    let p = picture(draw(&instance, 1).unwrap());
    assert_eq!(pixel(&p, 5, -5), [0, 0, 255, 255]);
    // SVG's glyph 2, not the bitmap.
    let p = picture(draw(&instance, 2).unwrap());
    assert_eq!(pixel(&p, 2, -5), [255, 255, 255, 255]);
}

#[test]
fn svg_glyphs_over_a_limit_are_abandoned() {
    let wide = br#"<svg xmlns="http://www.w3.org/2000/svg">
        <rect id="glyph1" x="0" y="-1000" width="1000000" height="1000"/></svg>"#;
    let instance = face(&[(b"SVG ", svg_table(&[(1, 1, wide)]))]);
    assert!(matches!(draw(&instance, 1), Err(Error::Paint(_))));
}

/// A picture lets out three quarters of its limit, and past the size the
/// limit stops growing at more, until it is all of it; one past that strains
/// its face.
#[test]
fn a_picture_s_drain_grows_until_it_is_its_limit() {
    let limit = crate::paint::max_work;
    for size in [0.0, 16.0, 2648.0] {
        assert_eq!(super::drain(size), limit(size) / 4 * 3, "{size}");
    }
    assert!(super::drain(3095.0) < limit(3095.0));
    for size in [3096.0, 4096.0, 1e9] {
        assert_eq!(super::drain(size), limit(size), "{size}");
    }
    let instance = face(&[]);
    let level = || instance.face().strain(Meter::Picture);
    for (n, size) in [(1, 512.0), (2, 3000.0)] {
        super::strain(instance.face(), size, super::drain(size) + 1, true);
        assert_eq!(level(), n * 32);
    }
    super::strain(instance.face(), 4096.0, u64::MAX, true);
    assert_eq!(level(), 2 * 32);
    super::strain(instance.face(), 512.0, 1, true);
    assert_eq!(level(), 0);
    super::strain(instance.face(), 512.0, limit(512.0), true);
    assert_eq!(level(), 32 * (limit(512.0) - super::drain(512.0)));
    assert!(instance.face().hostile());
}

/// A picture fills its face's strain by 32 for each pixel operation, at
/// most its limit, and lets out 32 for each of its drain, one refused for
/// another reason by the work it took, and a hostile face's glyphs draw as
/// `.notdef`.
#[test]
fn heavy_pictures_strain_their_face() {
    // At 10 px per em each rect, 409 em wide, covers 4.090 × 10 px: glyph
    // 1's 140 pass the picture's limit there, glyph 2's 112 its drain, and
    // glyph 3 is an em square.
    // Glyph 4 draws glyph 2's rects, then groups nested one deeper than
    // the paint pipeline allows.
    let rects = |n: usize| r#"<rect x="0" y="-1000" width="409000" height="1000"/>"#.repeat(n);
    let deep = r#"<g opacity="0.5">"#.repeat(crate::paint::MAX_DEPTH + 1);
    let document = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg"><g id="glyph1">{}</g>
        <g id="glyph2">{}</g><rect id="glyph3" x="0" y="-1000" width="1000"
        height="1000"/><g id="glyph4">{}{deep}<rect x="0" y="-1000"
        width="1000" height="1000"/>{}</g></svg>"#,
        rects(140),
        rects(112),
        rects(112),
        "</g>".repeat(crate::paint::MAX_DEPTH + 1)
    );
    let instance = face(&[(b"SVG ", svg_table(&[(1, 4, document.as_bytes())]))]);
    let strain = || instance.face().strain(Meter::Picture);
    let drain = 32 * super::drain(STYLE.size);
    let refused = 32 * crate::paint::max_work(STYLE.size) - drain;
    picture(draw(&instance, 3).unwrap());
    assert_eq!(strain(), 0);
    // A picture past its drain fills its face's strain by 32 a pixel
    // operation past it, as counting without drawing counts.
    picture(draw(&instance, 2).unwrap());
    let heavy = strain();
    let work = svg::picture_work(&instance, 2, &STYLE).unwrap().unwrap();
    assert_eq!(heavy, 32 * work - drain);
    assert!(heavy < refused, "{heavy}");
    // One its work abandons, by what it took up to the fill that passes its
    // limit.
    assert_eq!(
        draw(&instance, 1),
        Err(Error::Paint(crate::paint::Error::Work))
    );
    let abandoned = strain();
    assert!((refused - heavy / 8..=refused).contains(&(abandoned - heavy)));
    // One refused for another reason, by the work it took until then.
    assert_eq!(
        draw(&instance, 4),
        Err(Error::Paint(crate::paint::Error::Depth))
    );
    assert!(strain() - abandoned >= heavy);
    instance
        .face()
        .strain_by(Meter::Picture, crate::face::MAX_STRAIN / 32, 0, true);
    assert_eq!(draw(&instance, 3), Ok(Rendered::Notdef));
    // A refusal for its size, before any work, strains nothing.
    let wide = br#"<svg xmlns="http://www.w3.org/2000/svg">
        <rect id="glyph1" x="0" y="-1000" width="1000000" height="1000"/></svg>"#;
    let instance = face(&[(b"SVG ", svg_table(&[(1, 1, wide)]))]);
    assert!(draw(&instance, 1).is_err());
    assert_eq!(instance.face().strain(Meter::Picture), 0);
}

#[test]
fn svg_glyphs_images_draw_at_any_size_and_strain_their_face_past_max_decoded() {
    use crate::bitmap::tests::{broken_png, jpeg_gray_of};
    use crate::face::MAX_DECODED;
    use crate::image::read_work;
    use crate::svg::tests::data_uri;
    // Glyph 1 embeds a 2.304 × 2.048 photo, more pixels than a picture at
    // 16 px may take pixel operations; glyph 2 a broken PNG of
    // 3.000 × 3.000.
    let image = |id: u16, uri: &str| {
        format!(r#"<image id="glyph{id}" y="-1000" width="1000" height="1000" href="{uri}"/>"#)
    };
    let broken = broken_png(3000, 3000);
    let uri = data_uri("png", &broken);
    let document = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg">{}{}</svg>"#,
        image(1, &data_uri("jpeg", &jpeg_gray_of(2304, 2048))),
        image(2, &uri)
    );
    let instance = face(&[(b"SVG ", svg_table(&[(1, 2, document.as_bytes())]))]);
    let style = Style {
        size: 16.0,
        ..STYLE
    };
    let draw = |glyph| render(&instance, glyph, &style, &mut Scratch::default()).unwrap();
    let level = || instance.face().strain(Meter::Decode);
    // An image within MAX_DECODED units leaves its face's strain at 0.
    let p = picture(draw(1));
    assert!(
        pixel(&p, 8, -8)
            .iter()
            .zip([128, 128, 128, 255])
            .all(|(a, e)| a.abs_diff(e) <= 1)
    );
    assert_eq!(level(), 0);
    // One past it fills the strain by 16 a unit beyond, also when it fails:
    // its reading, and two for each of its filtered bytes and pixels.
    assert_eq!(draw(2), Rendered::Nothing);
    let units = read_work(broken.len(), false) + 2 * 3000 * (1 + 4 * 3000) + 2 * 3000 * 3000;
    assert_eq!(level(), 16 * (units - MAX_DECODED));
}

/// An SVG glyph of a photograph of 1.500 × 1.500 pixels, more than twice
/// the 1.000 × 1.000 Fontself asks for at most in making bitmap SVG fonts,
/// draws without moving its face's strain as an 8-bit PNG with alpha, even
/// stored uncompressed, as noise deflates to.
#[test]
fn a_photograph_of_1_500_px_a_side_never_strains_its_face() {
    use crate::bitmap::tests::solid;
    use crate::svg::tests::data_uri;
    let document = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg"><image id="glyph1" y="-1000" width="1000" height="1000" href="{}"/></svg>"#,
        data_uri("png", &solid(1500, 1500, [200, 40, 90]))
    );
    let instance = face(&[(b"SVG ", svg_table(&[(1, 1, document.as_bytes())]))]);
    let style = Style {
        size: 16.0,
        ..STYLE
    };
    let p = picture(render(&instance, 1, &style, &mut Scratch::default()).unwrap());
    assert!(
        pixel(&p, 8, -8)
            .iter()
            .zip([200, 40, 90, 255])
            .all(|(a, e)| a.abs_diff(e) <= 1)
    );
    assert_eq!(instance.face().strain(Meter::Decode), 0);
}

#[test]
fn colour_presence_follows_each_format_s_records() {
    let glyphs = |instance: &FaceInstance| -> Vec<bool> {
        (0..4)
            .map(|glyph| has_color_glyph(instance.face(), glyph))
            .collect()
    };
    let plain = face(&[]);
    assert!(!has_color(plain.face()));
    assert_eq!(glyphs(&plain), [false; 4]);
    // Glyph 1 has a version 1 paint and glyph 3 version 0 layers.
    let table = colr(&[(1, glyph_fill(1, 0))], &[], &[], &[(3, 0, 1)], &[(1, 0)]);
    let colr_face = face(&[(b"COLR", table.clone()), (b"CPAL", cpal())]);
    assert!(has_color(colr_face.face()));
    assert_eq!(glyphs(&colr_face), [false, true, false, true]);
    // Without `CPAL`, `COLR` is ignored.
    let no_palette = face(&[(b"COLR", table)]);
    assert!(!has_color(no_palette.face()));
    assert_eq!(glyphs(&no_palette), [false; 4]);
    // An SVG document for glyphs 2 and 3.
    let document: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg"/>"#;
    let svg = face(&[(b"SVG ", svg_table(&[(2, 3, document)]))]);
    assert!(has_color(svg.face()));
    assert_eq!(glyphs(&svg), [false, false, true, true]);
    // A table that does not parse counts for nothing.
    let broken = face(&[(b"SVG ", vec![0; 10])]);
    assert!(!has_color(broken.face()));
    // Strike records count whether or not their images decode.
    let records = vec![None, None, Some(([0, 0], *b"png ", vec![1, 2, 3])), None];
    let sbix_face = face(&[(b"sbix", sbix(0, 4, &[(10, records)]))]);
    assert!(has_color(sbix_face.face()));
    assert_eq!(glyphs(&sbix_face), [false, false, true, false]);
    use crate::bitmap::tests::{format17, solid, strikes, variable};
    let record = format17(2, 2, 0, 2, 2, &solid(2, 2, [0, 255, 0]));
    let (cblc, cbdt) = strikes(3, vec![(20, 32, vec![variable(1, 17, vec![(1, record)])])]);
    let cbdt_face = face(&[(b"CBDT", cbdt), (b"CBLC", cblc)]);
    assert!(has_color(cbdt_face.face()));
    assert_eq!(glyphs(&cbdt_face), [false, true, false, false]);
}
