//! COLR glyphs of hand-built faces: version 0 layers, palettes and the
//! foreground colour, and ignored tables.

use std::borrow::Cow;
use std::sync::Arc;

use super::*;
use crate::face::{Face, FaceInstance, Scratch};
use crate::outline::glyf::tests::{simple_glyph, tables};
use crate::tables::tests::{Bytes, sfnt};

/// A version 0 COLR table of base glyphs and layer records.
fn colr(bases: &[(u16, u16, u16)], layers: &[(u16, u16)]) -> Vec<u8> {
    let mut t = Bytes::default();
    t.u16(0)
        .u16(bases.len() as u16)
        .u32(14)
        .u32(14 + 6 * bases.len() as u32)
        .u16(layers.len() as u16);
    for &(glyph, first, count) in bases {
        t.u16(glyph).u16(first).u16(count);
    }
    for &(glyph, palette) in layers {
        t.u16(glyph).u16(palette);
    }
    t.0
}

/// A CPAL table of one palette: opaque red, half-transparent green, and
/// opaque blue.
pub(crate) fn cpal() -> Vec<u8> {
    let mut t = Bytes::default();
    t.u16(0).u16(3).u16(1).u16(3).u32(14).u16(0);
    t.bytes(&[0, 0, 255, 255, 0, 255, 0, 128, 255, 0, 0, 255]);
    t.0
}

/// A face of upem 1000 whose glyph 1 is a square from (0, 0) to (1000,
/// 1000) and glyph 2 one of 500 units drawn from (0, 250), at its `hmtx`
/// bearing of 0, with `extra` tables.
pub(crate) fn face(extra: &[(&[u8; 4], Vec<u8>)]) -> FaceInstance {
    let square = |a: i16, b: i16| {
        simple_glyph(
            &[vec![(a, a, true), (a, b, true), (b, b, true), (b, a, true)]],
            false,
        )
    };
    let glyphs = [vec![], square(0, 1000), square(250, 750), vec![]];
    let (glyf, loca, hmtx) = tables(&glyphs);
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
        .u16(4);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(4);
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

#[test]
fn version_0_layers_stack_in_linear_light() {
    let table = colr(
        &[(1, 0, 2), (3, 2, 2)],
        &[(1, 0), (2, 1), (2, 0xFFFF), (9, 0)],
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
    // The foreground colour, and a layer glyph past maxp's count.
    let p = picture(draw(&instance, 3).unwrap());
    assert_eq!((p.x, p.y, p.picture.width, p.picture.height), (0, -8, 5, 6));
    assert_eq!(pixel(&p, 4, -4), [255, 255, 255, 255]);
    assert_eq!(draw(&instance, 2), Ok(Rendered::Absent));
}

#[test]
fn colour_references_take_the_palette_and_the_foreground() {
    let table = colr(&[(1, 0, 1), (2, 1, 1)], &[(1, 0xFFFF), (1, 7)]);
    let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let style = Style {
        foreground: [1.0, 1.0, 1.0, 0.5],
        palette: 9,
        ..STYLE
    };
    let rendered = render(&instance, 1, &style, &mut Scratch::default()).unwrap();
    let p = picture(rendered);
    // White at alpha 0.5, premultiplied in linear light.
    let c = (crate::image::color::srgb_encode(0.5) * 255.0).round() as u8;
    assert_eq!(pixel(&p, 5, -5), [c, c, c, 128]);
    // An entry past the palette is transparent.
    let p = picture(draw(&instance, 2).unwrap());
    assert!(p.picture.pixels.iter().all(|&v| v == 0));
}

#[test]
fn malformed_tables_are_ignored() {
    // Layers past the records, a COLR table without CPAL, and a truncated
    // one.
    let table = colr(&[(1, 0, 3)], &[(1, 0)]);
    let instance = face(&[(b"COLR", table.clone()), (b"CPAL", cpal())]);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Absent));
    let instance = face(&[(b"COLR", table.clone())]);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Absent));
    let instance = face(&[(b"COLR", table[..12].to_vec()), (b"CPAL", cpal())]);
    assert_eq!(draw(&instance, 1), Ok(Rendered::Absent));
}
