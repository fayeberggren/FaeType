use std::borrow::Cow;

use super::*;
use crate::compress::{adler32, crc32};
use crate::image::{MAX_WORK, read_work};
use crate::tables::MAX_STRIKES;
use crate::tables::eblc::tests::{big, eblc, header};
use crate::tables::sbix::tests::{TestRecord, sbix};
use crate::tables::tests::{Bytes, sfnt};

/// The bitmap `glyph` draws as at `ppem`, if any.
fn drawn(face: &Face, glyph: u16, ppem: f32) -> Option<ColorGlyph> {
    match color_glyph(face, glyph, ppem) {
        Color::Bitmap(glyph) => Some(glyph),
        Color::Outline | Color::Notdef => None,
    }
}

/// Units per em of the test faces.
const UPEM: u16 = 1000;

/// A face of `glyphs` glyphs, each advancing 500 units, with `tables`
/// and, when `outlines`, a `glyf` whose glyph 1 has one contour in the
/// bounds (100, −200) to (600, 700). O(bytes).
fn face(glyphs: u16, outlines: bool, mut tables: Vec<(&'static [u8; 4], Vec<u8>)>) -> Face {
    let mut head = Bytes::default();
    head.u32(0x0001_0000)
        .u32(0)
        .u32(0)
        .u32(0x5f0f_3cf5)
        .u16(0)
        .u16(UPEM)
        .bytes(&[0; 16])
        .bytes(&[0; 8])
        .u16(0)
        .u16(8)
        .i16(2)
        .i16(0)
        .i16(0);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000)
        .i16(800)
        .i16(-200)
        .bytes(&[0; 26])
        .u16(glyphs);
    let mut hmtx = Bytes::default();
    for _ in 0..glyphs {
        hmtx.u16(500).i16(0);
    }
    let mut maxp = Bytes::default();
    maxp.u32(0x5000).u16(glyphs);
    tables.extend([
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"maxp", maxp.0),
    ]);
    if outlines {
        let mut glyph = Bytes::default();
        glyph
            .i16(1)
            .i16(100)
            .i16(-200)
            .i16(600)
            .i16(700)
            .u16(0)
            .u16(0)
            .u8(0x37)
            .u8(0)
            .u8(0)
            .u8(0);
        let mut loca = Bytes::default();
        loca.u16(0).u16(0);
        for _ in 1..glyphs {
            loca.u16(glyph.len() as u16 / 2);
        }
        tables.extend([(b"glyf", glyph.0), (b"loca", loca.0)]);
    }
    tables.sort_by_key(|(tag, _)| **tag);
    let data = sfnt(0x0001_0000, &tables);
    Face::parse(Cow::Owned(data), 0).unwrap()
}

/// Appends a PNG chunk with its length and CRC. O(n).
fn push_chunk(png: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    png.extend_from_slice(&(body.len() as u32).to_be_bytes());
    png.extend_from_slice(kind);
    png.extend_from_slice(body);
    png.extend_from_slice(&crc32(crc32(0, kind), body).to_be_bytes());
}

/// An 8-bit RGBA PNG of straight `pixels`, its rows unfiltered in stored
/// zlib blocks of at most 65.535 bytes. O(n).
pub(crate) fn png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let mut rows = Vec::new();
    for row in pixels.chunks(4 * width as usize) {
        rows.push(0);
        rows.extend_from_slice(row);
    }
    let mut blocks: Vec<&[u8]> = rows.chunks(usize::from(u16::MAX)).collect();
    if blocks.is_empty() {
        blocks.push(&[]);
    }
    let mut zlib = vec![0x78, 0x01];
    for (i, block) in blocks.iter().enumerate() {
        zlib.push(u8::from(i + 1 == blocks.len()));
        let length = block.len() as u16;
        zlib.extend_from_slice(&length.to_le_bytes());
        zlib.extend_from_slice(&(!length).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(1, &rows).to_be_bytes());
    let mut png = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

/// A PNG of one opaque colour. O(pixels).
pub(crate) fn solid(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    png(
        width,
        height,
        &[color[0], color[1], color[2], 255].repeat((width * height) as usize),
    )
}

/// An RGBA PNG whose header is sound and whose image data is no zlib
/// stream, so it takes its decoding work and fails. O(1).
pub(crate) fn broken_png(width: u32, height: u32) -> Vec<u8> {
    let mut png = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &[0, 0]);
    png
}

/// An 8 × 8 baseline grey JPEG of sample 128: one block of DC 0. O(1).
pub(crate) fn jpeg_gray() -> Vec<u8> {
    jpeg_gray_of(8, 8)
}

/// A `width` × `height` baseline grey JPEG of sample 128: every block of
/// DC 0. O(width × height / 64).
pub(crate) fn jpeg_gray_of(width: u16, height: u16) -> Vec<u8> {
    let mut file = vec![0xff, 0xd8];
    let mut segment = |marker: u8, body: &[u8]| {
        file.extend_from_slice(&[0xff, marker]);
        file.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
        file.extend_from_slice(body);
    };
    let mut quant = vec![0];
    quant.extend_from_slice(&[1; 64]);
    segment(0xdb, &quant);
    let [h1, h0] = height.to_be_bytes();
    let [w1, w0] = width.to_be_bytes();
    segment(0xc0, &[8, h1, h0, w1, w0, 1, 1, 0x11, 0]);
    // One 1-bit code each: DC size 0, AC end of block.
    let mut dc = vec![0x00, 1];
    dc.extend_from_slice(&[0; 15]);
    dc.push(0);
    segment(0xc4, &dc);
    dc[0] = 0x10;
    segment(0xc4, &dc);
    segment(0xda, &[1, 1, 0x00, 0, 63, 0]);
    // Two 0 bits a block, the last byte padded with 1 bits.
    let blocks = usize::from(width.div_ceil(8)) * usize::from(height.div_ceil(8));
    let bits = 2 * blocks;
    file.resize(file.len() + bits / 8, 0);
    if bits % 8 != 0 {
        file.push(0xff >> (bits % 8));
    }
    file.extend_from_slice(&[0xff, 0xd9]);
    file
}

/// A SmallGlyphMetrics record.
pub(crate) fn small(out: &mut Bytes, width: u8, height: u8, x: i8, y: i8, advance: u8) {
    out.u8(height).u8(width).u8(x as u8).u8(y as u8).u8(advance);
}

/// A glyph record of image format 17: small metrics and PNG data.
pub(crate) fn format17(width: u8, height: u8, x: i8, y: i8, advance: u8, data: &[u8]) -> Vec<u8> {
    let mut out = Bytes::default();
    small(&mut out, width, height, x, y, advance);
    out.u32(data.len() as u32).bytes(data);
    out.0
}

/// A strike's IndexSubtable to build: its index format, image format,
/// the metrics formats 2 and 5 hold, and each glyph's record.
pub(crate) struct Subtable {
    index_format: u16,
    image_format: u16,
    metrics: [u8; 5],
    glyphs: Vec<(u16, Vec<u8>)>,
}

pub(crate) fn variable(
    index_format: u16,
    image_format: u16,
    glyphs: Vec<(u16, Vec<u8>)>,
) -> Subtable {
    Subtable {
        index_format,
        image_format,
        metrics: [0; 5],
        glyphs,
    }
}

/// `CBLC`/`EBLC` and `CBDT`/`EBDT` of `major` version with one strike per
/// entry of `strikes`: its ppem, bit depth, and subtables, whose glyphs
/// are sorted. O(bytes).
pub(crate) fn strikes(major: u16, strikes: Vec<(u8, u8, Vec<Subtable>)>) -> (Vec<u8>, Vec<u8>) {
    let mut data = Bytes::default();
    data.u16(major).u16(0);
    let mut location = Vec::new();
    for (ppem, depth, subtables) in strikes {
        let mut built = Vec::new();
        for subtable in subtables {
            let base = data.len() as u32;
            let first = subtable.glyphs[0].0;
            let last = subtable.glyphs.last().unwrap().0;
            let mut index = header(subtable.index_format, subtable.image_format, base);
            let [width, height, x, y, advance] = subtable.metrics;
            match subtable.index_format {
                1 | 3 => {
                    let mut offset = 0;
                    for id in first..=last {
                        if subtable.index_format == 1 {
                            index.u32(offset);
                        } else {
                            index.u16(offset as u16);
                        }
                        if let Some((_, record)) = subtable.glyphs.iter().find(|g| g.0 == id) {
                            data.bytes(record);
                            offset += record.len() as u32;
                        }
                    }
                    if subtable.index_format == 1 {
                        index.u32(offset);
                    } else {
                        index.u16(offset as u16).u16(0);
                    }
                }
                4 => {
                    let mut offset = 0;
                    index.u32(subtable.glyphs.len() as u32);
                    for (id, record) in &subtable.glyphs {
                        index.u16(*id).u16(offset);
                        data.bytes(record);
                        offset += record.len() as u16;
                    }
                    index.u16(0).u16(offset);
                }
                _ => {
                    index.u32(subtable.glyphs[0].1.len() as u32);
                    big(&mut index, width, height, x as i8, y as i8, advance);
                    if subtable.index_format == 5 {
                        index.u32(subtable.glyphs.len() as u32);
                        for (id, _) in &subtable.glyphs {
                            index.u16(*id);
                        }
                    }
                    for (_, record) in &subtable.glyphs {
                        data.bytes(record);
                    }
                }
            }
            built.push((first, last, index.0));
        }
        location.push((ppem, depth, 1, built));
    }
    (eblc(major, &location), data.0)
}

/// A face of 8 glyphs, without outlines, holding `strikes` in `CBLC` and
/// `CBDT`.
pub(crate) fn cbdt_face(list: Vec<(u8, u8, Vec<Subtable>)>) -> Face {
    let (cblc, cbdt) = strikes(3, list);
    face(8, false, vec![(b"CBLC", cblc), (b"CBDT", cbdt)])
}

/// The decoded pixels of a PNG in the texture form.
fn texture(data: &[u8]) -> Vec<u8> {
    let size = png::size(data).unwrap();
    let (part, mut work) = (Part::whole(size), Work::new(MAX_WORK));
    let mut out = vec![0; size.bytes()];
    png::decode(data, &part, Form::Texture, &mut work, &mut out).unwrap();
    out
}

const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const BLUE: [u8; 3] = [0, 0, 255];

#[test]
fn chooses_the_nearest_strike_at_or_above_the_size_else_the_largest() {
    let small_red = solid(2, 2, RED);
    let large_green = solid(4, 4, GREEN);
    let face = cbdt_face(vec![
        (
            20,
            32,
            vec![variable(
                1,
                17,
                vec![(1, format17(2, 2, 1, 2, 3, &small_red))],
            )],
        ),
        (
            40,
            32,
            vec![variable(
                1,
                17,
                vec![(1, format17(4, 4, 2, 4, 6, &large_green))],
            )],
        ),
    ]);
    // Exactly a strike's size: its pixels and metrics unchanged.
    let exact = drawn(&face, 1, 40.0).unwrap();
    assert_eq!((exact.width, exact.height), (4, 4));
    assert_eq!(exact.pixels, texture(&large_green));
    assert_eq!((exact.left, exact.top, exact.advance), (2.0, 4.0, 6.0));
    assert!(!exact.outline_over);
    // Between the strikes: the larger, scaled down.
    let between = drawn(&face, 1, 30.0).unwrap();
    assert_eq!((between.width, between.height), (3, 3));
    assert!(between.pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
    assert_eq!(
        (between.left, between.top, between.advance),
        (1.5, 3.0, 4.5)
    );
    // Below both: the nearer above, halved.
    let below = drawn(&face, 1, 10.0).unwrap();
    assert_eq!((below.width, below.height), (1, 1));
    assert_eq!(below.pixels, [255, 0, 0, 255]);
    assert_eq!(below.advance, 1.5);
    // Above both: the largest, scaled up.
    let above = drawn(&face, 1, 50.0).unwrap();
    assert_eq!((above.width, above.height), (5, 5));
    assert!(above.pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
    assert_eq!(above.top, 5.0);
    // No record: the outline.
    assert_eq!(color_glyph(&face, 2, 20.0), Color::Outline);
    assert_eq!(color_glyph(&face, 8, 20.0), Color::Outline);
    assert_eq!(drawn(&face, 1, 0.0), None);
    assert_eq!(drawn(&face, 1, f32::NAN), None);
}

#[test]
fn orders_strikes_once_as_the_nearest_at_or_above_then_the_largest() {
    // The rule as a stable sort: those at or above ppem, nearest first,
    // then the rest, largest first, each size's in table order, and those
    // of size 0 left out.
    let rule = |strikes: &[(u32, u16)], ppem: f32| {
        let mut sorted: Vec<(u32, u16)> = strikes
            .iter()
            .copied()
            .filter(|&(_, size)| size > 0)
            .collect();
        sorted.sort_by_key(|&(_, size)| {
            if f32::from(size) >= ppem {
                (0, i32::from(size))
            } else {
                (1, -i32::from(size))
            }
        });
        sorted
    };
    const SIZES: [u16; 8] = [0, 8, 16, 16, 20, 32, 64, 160];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    for _ in 0..500 {
        let count = next(24) as u32;
        let strikes: Vec<(u32, u16)> = (0..count)
            .map(|index| (index, SIZES[next(8) as usize]))
            .collect();
        let sizes = Sizes::new(strikes.iter().copied());
        for ppem in [
            0.5, 7.9, 8.0, 8.1, 16.0, 18.0, 20.0, 31.5, 64.0, 100.0, 160.0, 200.0,
        ] {
            let order: Vec<(u32, u16)> = sizes.order(ppem).collect();
            assert_eq!(order, rule(&strikes, ppem), "{strikes:?} at {ppem}");
        }
    }
}

#[test]
fn skips_records_that_fail_while_other_strikes_still_draw() {
    let mut corrupt = solid(4, 4, GREEN);
    let last = corrupt.len() - 20;
    corrupt[last] ^= 0xff;
    let mut oversized = solid(1, 1, GREEN);
    // IHDR's width, 4.097, past the image limit.
    oversized[16..20].copy_from_slice(&4097u32.to_be_bytes());
    let fixed_crc = crc32(crc32(0, b"IHDR"), &oversized[16..29]);
    oversized[29..33].copy_from_slice(&fixed_crc.to_be_bytes());
    let red = solid(2, 2, RED);
    let face = cbdt_face(vec![
        (
            20,
            32,
            vec![variable(
                1,
                17,
                vec![
                    (1, format17(2, 2, 0, 2, 2, &red)),
                    (2, format17(2, 2, 0, 2, 2, &red)),
                    (3, format17(2, 2, 0, 2, 2, &red)),
                    (4, format17(2, 2, 0, 2, 2, &red)),
                ],
            )],
        ),
        (
            40,
            32,
            vec![variable(
                1,
                17,
                vec![
                    (1, format17(4, 4, 0, 4, 4, &corrupt)),
                    (2, format17(1, 1, 0, 4, 4, &oversized)),
                    // The image's size differs from its metrics.
                    (3, format17(3, 4, 0, 4, 4, &solid(4, 4, BLUE))),
                    // A record cut short.
                    (4, {
                        let mut out = Bytes::default();
                        small(&mut out, 1, 1, 0, 1, 1);
                        out.u8(0x80);
                        out.0
                    }),
                ],
            )],
        ),
    ]);
    for glyph in 1..=4 {
        let drawn = drawn(&face, glyph, 40.0).unwrap();
        assert_eq!((drawn.width, drawn.height), (4, 4), "glyph {glyph}");
        assert!(drawn.pixels.chunks(4).all(|p| p == [255, 0, 0, 255]));
    }
}

#[test]
fn reads_png_formats_18_and_19_and_draws_notdef_for_undecodable_glyphs() {
    let blue = solid(3, 2, BLUE);
    let mut format18 = Bytes::default();
    big(&mut format18, 3, 2, -1, 5, 4);
    format18.u32(blue.len() as u32).bytes(&blue);
    let mut format19 = Bytes::default();
    format19.u32(blue.len() as u32).bytes(&blue);
    let mut monochrome = Bytes::default();
    small(&mut monochrome, 1, 1, 0, 1, 1);
    monochrome.u8(0x80);
    let face = cbdt_face(vec![(
        10,
        32,
        vec![
            variable(1, 17, vec![(0, format17(2, 2, 0, 2, 2, &solid(2, 2, RED)))]),
            variable(4, 18, vec![(2, format18.0)]),
            Subtable {
                index_format: 5,
                image_format: 19,
                metrics: [3, 2, 2, 7, 5],
                glyphs: vec![(4, format19.0.clone())],
            },
            Subtable {
                index_format: 2,
                image_format: 19,
                metrics: [3, 2, 0, 2, 3],
                glyphs: vec![(5, format19.0)],
            },
            variable(3, 1, vec![(6, monochrome.0)]),
        ],
    )]);
    let eighteen = drawn(&face, 2, 10.0).unwrap();
    assert_eq!((eighteen.width, eighteen.height), (3, 2));
    assert_eq!(
        (eighteen.left, eighteen.top, eighteen.advance),
        (-1.0, 5.0, 4.0)
    );
    let nineteen = drawn(&face, 4, 20.0).unwrap();
    assert_eq!((nineteen.width, nineteen.height), (6, 4));
    assert_eq!(
        (nineteen.left, nineteen.top, nineteen.advance),
        (4.0, 14.0, 10.0)
    );
    assert_eq!(drawn(&face, 5, 10.0).unwrap().advance, 3.0);
    // A monochrome record in a face without outlines: `.notdef`'s bitmap.
    let notdef = drawn(&face, 6, 10.0).unwrap();
    assert_eq!((notdef.width, notdef.height), (2, 2));
    assert_eq!(notdef.pixels[..4], [255, 0, 0, 255]);
    // No record at all: the (empty) outline.
    assert_eq!(color_glyph(&face, 7, 10.0), Color::Outline);
    // Without a `.notdef` bitmap either: `.notdef`'s outline.
    let mut record = Bytes::default();
    small(&mut record, 1, 1, 0, 1, 1);
    record.u8(0x80);
    let alone = cbdt_face(vec![(10, 32, vec![variable(3, 1, vec![(6, record.0)])])]);
    assert_eq!(color_glyph(&alone, 6, 10.0), Color::Notdef);
}

#[test]
fn caps_the_work_of_the_images_a_glyph_tries() {
    let data = solid(2, 2, RED);
    let read = read_work(data.len(), false);
    // Two units for each of 2 rows of 9 filtered bytes and of 4 pixels, and
    // none for its stored block.
    let decoding = 2 * 18 + 2 * 4;
    let mut work = Work::new(2 * read + decoding);
    assert!(decode(&data, false, None, &mut work).is_some());
    assert_eq!(work.spent(), read + decoding);
    // One refused for its decoding still takes the work of reading it, and
    // one refused for its reading none.
    assert!(decode(&data, false, None, &mut work).is_none());
    assert_eq!(work.left(), 0);
    assert!(decode(&data, false, None, &mut work).is_none());
    assert_eq!(work.left(), 0);
    // Four units for each byte of a JPEG, two for each of its 64 pixels, and
    // 24 for its one block.
    let jpeg = jpeg_gray();
    let mut work = Work::new(MAX_WORK);
    assert!(decode(&jpeg, true, None, &mut work).is_some());
    assert_eq!(work.spent(), 256 + 4 * jpeg.len() as u64 + 2 * 64 + 24);
    // A failing decode takes its work too, and an image of another size
    // than its record states its reading.
    let broken = broken_png(2, 2);
    let mut work = Work::new(MAX_WORK);
    assert!(decode(&broken, false, None, &mut work).is_none());
    let failed = read_work(broken.len(), false) + decoding;
    assert_eq!(work.spent(), failed);
    assert!(decode(&data, false, Some((2, 3)), &mut work).is_none());
    assert_eq!(work.spent(), failed + read);
    // Across strikes: a broken 4 × 4 image leaves too little for the 2 × 2
    // one of the next strike.
    let large = broken_png(4, 4);
    let face = cbdt_face(vec![
        (
            20,
            32,
            vec![variable(1, 17, vec![(1, format17(2, 2, 0, 2, 2, &data))])],
        ),
        (
            40,
            32,
            vec![variable(1, 17, vec![(1, format17(4, 4, 0, 4, 4, &large))])],
        ),
    ]);
    let both = read_work(large.len(), false) + 2 * 68 + 2 * 16 + read + decoding;
    let mut work = Work::new(both - 1);
    let color = color_glyph_within(&face, 1, 40.0, &mut work);
    assert_eq!(color, Color::Notdef);
    // Scaling it to 4 × 4 adds a unit for each of its pixels and two for
    // each it becomes, and no limit refuses that.
    let mut work = Work::new(both);
    let color = color_glyph_within(&face, 1, 40.0, &mut work);
    assert!(matches!(color, Color::Bitmap(_)));
    assert_eq!((work.spent(), work.left()), (both + 4 + 2 * 16, 0));
}

/// Strikes of images that each fail after most of their work share one
/// draw's limit, which refuses the third of 2.048 × 2.048 pixels before it
/// decodes, while a later strike's image that fits still draws.
#[test]
fn a_draw_s_failing_strikes_share_its_decoding_work() {
    let broken = broken_png(2048, 2048);
    let small = solid(2, 2, RED);
    let mut strikes: Vec<_> = (0..8)
        .map(|_| (40, [None, record([0, 0], b"png ", broken.clone())].to_vec()))
        .collect();
    strikes.push((20, [None, record([0, 0], b"png ", small.clone())].to_vec()));
    for (_, records) in &mut strikes {
        records.resize(8, None);
    }
    let face = sbix_face(1, &strikes);
    let mut work = Work::new(MAX_WORK);
    let color = color_glyph_within(&face, 1, 40.0, &mut work);
    assert!(matches!(color, Color::Bitmap(_)));
    let decoding = 2 * 2048 * (1 + 4 * 2048) + 2 * 2048 * 2048;
    assert_eq!(MAX_WORK / decoding, 2);
    let read = 8 * read_work(broken.len(), false) + read_work(small.len(), false);
    let scaling = 4 + 2 * 16;
    assert_eq!(work.spent(), read + 2 * decoding + 2 * 18 + 2 * 4 + scaling);
}

/// A face of 8 glyphs with outlines and an `sbix` table of `flags` with
/// `strikes`.
pub(crate) fn sbix_face(flags: u16, strikes: &[(u16, Vec<TestRecord>)]) -> Face {
    face(8, true, vec![(b"sbix", sbix(flags, 8, strikes))])
}

/// Checks a glyph's left, top, and advance, within rounding.
fn assert_placed(glyph: &ColorGlyph, expected: [f32; 3]) {
    let placed = [glyph.left, glyph.top, glyph.advance];
    assert!(
        placed
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-4),
        "{placed:?} for {expected:?}"
    );
}

fn record(origin: [i16; 2], kind: &[u8; 4], data: Vec<u8>) -> TestRecord {
    Some((origin, *kind, data))
}

#[test]
fn draws_sbix_png_jpeg_and_dupe_records_at_their_origins() {
    let red = solid(4, 4, RED);
    let glyphs = |large: bool| -> Vec<TestRecord> {
        let image = if large {
            solid(8, 8, GREEN)
        } else {
            red.clone()
        };
        vec![
            None,
            record([2, -3], b"png ", image.clone()),
            record([0, 0], b"dupe", vec![0, 1]),
            record([0, 0], b"dupe", vec![0, 2]),
            if large {
                record([0, 0], b"emjc", vec![1, 2, 3])
            } else {
                record([1, 1], b"png ", image.clone())
            },
            record([0, 0], b"tiff", vec![1, 2, 3]),
            record([0, 0], b"jpg ", jpeg_gray()),
            record([0, 0], b"png ", vec![0x89, b'P']),
        ]
    };
    let face = sbix_face(3, &[(20, glyphs(false)), (40, glyphs(true))]);
    // Glyph 1 has a contour: the origin at its bounds' lower left, 4 and
    // −8 px at 40 ppem, plus the offsets in strike pixels.
    let one = drawn(&face, 1, 40.0).unwrap();
    assert_eq!((one.width, one.height), (8, 8));
    assert_eq!(one.pixels, texture(&solid(8, 8, GREEN)));
    assert_placed(&one, [6.0, -3.0, 20.0]);
    assert!(one.outline_over);
    // Scaled by 3/4: the offsets scale with the image, the bounds with
    // the size.
    let scaled = drawn(&face, 1, 30.0).unwrap();
    assert_eq!((scaled.width, scaled.height), (6, 6));
    assert_placed(&scaled, [4.5, -2.25, 15.0]);
    // The bottom edge stays where the offsets put it when the height
    // rounds: 8 × 0,825 px makes 7, from −6,6 − 2,475 px.
    let rounded = drawn(&face, 1, 33.0).unwrap();
    assert_eq!((rounded.width, rounded.height), (7, 7));
    assert_placed(&rounded, [4.95, -9.075 + 7.0, 16.5]);
    // A dupe draws its glyph's record, at its own (empty) outline's origin.
    let dupe = drawn(&face, 2, 40.0).unwrap();
    assert_eq!(dupe.pixels, one.pixels);
    assert_placed(&dupe, [2.0, 5.0, 20.0]);
    // A dupe of a dupe, `tiff`, and a corrupt PNG in every strike, for
    // glyphs without contours and a `.notdef` without a bitmap: `.notdef`.
    assert_eq!(color_glyph(&face, 3, 40.0), Color::Notdef);
    assert_eq!(color_glyph(&face, 5, 40.0), Color::Notdef);
    assert_eq!(color_glyph(&face, 7, 40.0), Color::Notdef);
    // A glyph with contours keeps its outline.
    let mut records = vec![None; 8];
    records[1] = record([0, 0], b"tiff", vec![1]);
    let tiff = sbix_face(1, &[(20, records)]);
    assert_eq!(color_glyph(&tiff, 1, 20.0), Color::Outline);
    // `emjc` is skipped for the next strike that decodes.
    let skipped = drawn(&face, 4, 40.0).unwrap();
    assert_eq!((skipped.width, skipped.height), (8, 8));
    assert!(skipped.pixels.chunks(4).all(|p| p == [255, 0, 0, 255]));
    assert_placed(&skipped, [2.0, 10.0, 20.0]);
    // JPEG.
    let jpeg = drawn(&face, 6, 20.0).unwrap();
    assert_eq!((jpeg.width, jpeg.height), (8, 8));
    assert!(jpeg.pixels.chunks(4).all(|p| p == [128, 128, 128, 255]));
    assert_eq!(drawn(&face, 0, 20.0), None);
    // Without the flag, no outline over the bitmap.
    let plain = sbix_face(1, &[(20, glyphs(false))]);
    assert!(!drawn(&plain, 1, 20.0).unwrap().outline_over);
}

#[test]
fn looks_for_a_glyph_in_a_table_s_first_1_024_strikes() {
    let red = solid(2, 2, RED);
    // Glyph 1 only in the last of `strikes` strikes.
    let faces = |strikes: usize| {
        let mut sbix = vec![(20, vec![None; 8]); strikes];
        sbix[strikes - 1].1[1] = record([0, 0], b"png ", red.clone());
        let mut cbdt: Vec<_> = (0..strikes).map(|_| (20, 32, Vec::new())).collect();
        let last = variable(1, 17, vec![(1, format17(2, 2, 0, 2, 2, &red))]);
        cbdt[strikes - 1].2.push(last);
        [sbix_face(1, &sbix), cbdt_face(cbdt)]
    };
    for face in faces(MAX_STRIKES) {
        assert!(has_color_record(&face, 1));
        assert!(drawn(&face, 1, 20.0).is_some());
    }
    for face in faces(MAX_STRIKES + 1) {
        assert!(!has_color_record(&face, 1));
        assert_eq!(color_glyph(&face, 1, 20.0), Color::Outline);
    }
}

#[test]
fn strains_the_face_by_the_decoding_past_max_decoded() {
    use crate::face::{MAX_DECODED, Meter};
    // Glyph 1 is an 8-bit PNG with alpha of 1.500 × 1.500 pixels, stored
    // uncompressed, glyph 2 a broken one of 3.000 × 3.000.
    let mut records = vec![None; 8];
    records[1] = record([0, 0], b"png ", solid(1500, 1500, RED));
    let broken = broken_png(3000, 3000);
    records[2] = record([0, 0], b"png ", broken.clone());
    let face = sbix_face(1, &[(1000, records)]);
    let level = || face.strain(Meter::Decode);
    assert!(drawn(&face, 1, 20.0).is_some());
    assert_eq!(level(), 0);
    assert!(drawn(&face, 2, 20.0).is_none());
    let units = read_work(broken.len(), false) + 2 * 3000 * (1 + 4 * 3000) + 2 * 3000 * 3000;
    assert_eq!(level(), 16 * (units - MAX_DECODED));
}

#[test]
fn prefers_cbdt_to_sbix() {
    let (cblc, cbdt) = strikes(
        3,
        vec![(
            20,
            32,
            vec![variable(
                1,
                17,
                vec![(1, format17(2, 2, 0, 2, 2, &solid(2, 2, RED)))],
            )],
        )],
    );
    let mut records = vec![None; 8];
    records[1] = record([0, 0], b"png ", solid(2, 2, BLUE));
    records[2] = record([0, 0], b"png ", solid(2, 2, BLUE));
    let face = face(
        8,
        false,
        vec![
            (b"CBLC", cblc),
            (b"CBDT", cbdt),
            (b"sbix", sbix(1, 8, &[(20, records)])),
        ],
    );
    assert_eq!(drawn(&face, 1, 20.0).unwrap().pixels[..3], [255, 0, 0]);
    assert_eq!(drawn(&face, 2, 20.0).unwrap().pixels[..3], [0, 0, 255]);
}

/// A face of 8 glyphs with outlines and `EBLC` and `EBDT` of `strikes`.
fn ebdt_face(list: Vec<(u8, u8, Vec<Subtable>)>) -> Face {
    let (eblc, ebdt) = strikes(2, list);
    face(8, true, vec![(b"EBLC", eblc), (b"EBDT", ebdt)])
}

#[test]
fn draws_ebdt_glyphs_only_at_their_strike_size_while_enabled() {
    // Glyph 1: a 3 × 2 monochrome bitmap; 2: a composite of it twice; 3: a
    // composite of itself; 4: a composite of a glyph without a bitmap.
    let mut one = Bytes::default();
    small(&mut one, 3, 2, 1, 2, 4);
    one.u8(0b1010_0000).u8(0b0100_0000);
    let composite = |components: &[(u16, i8, i8)]| {
        let mut out = Bytes::default();
        small(&mut out, 5, 3, 0, 3, 6);
        out.u8(0).u16(components.len() as u16);
        for &(glyph, x, y) in components {
            out.u16(glyph).u8(x as u8).u8(y as u8);
        }
        out.0
    };
    // Glyph 5: format 9, big metrics, 2 × 2, glyph 1 one pixel up and left,
    // clipped.
    let mut clipped = Bytes::default();
    big(&mut clipped, 2, 2, 0, 2, 2);
    clipped.u16(1).u16(1).u8(0xff).u8(0xff);
    let clipped = clipped.0;
    let face = ebdt_face(vec![
        (
            12,
            1,
            vec![
                variable(1, 1, vec![(1, one.0)]),
                variable(
                    4,
                    8,
                    vec![
                        (2, composite(&[(1, 0, 0), (1, 2, 1)])),
                        (3, composite(&[(3, 0, 0)])),
                        (4, composite(&[(7, 0, 0)])),
                    ],
                ),
                variable(1, 9, vec![(5, clipped)]),
            ],
        ),
        (
            16,
            8,
            vec![Subtable {
                index_format: 2,
                image_format: 5,
                metrics: [2, 1, -1i8 as u8, 1, 3],
                glyphs: vec![(1, vec![0x40, 0xff])],
            }],
        ),
    ]);
    let sizes = coverage_sizes(&face);
    assert!((0..256).all(|ppem| sizes[ppem] == [12, 16].contains(&ppem)));
    let on = EmbeddedBitmap::default();
    let glyph = coverage_glyph(&face, 1, 12.0, on).unwrap();
    assert_eq!(
        glyph,
        CoverageGlyph {
            width: 3,
            height: 2,
            coverage: vec![255, 0, 255, 0, 255, 0],
            left: 1,
            top: 2,
            advance: 4,
        }
    );
    let composite = coverage_glyph(&face, 2, 12.0, on).unwrap();
    assert_eq!(
        (composite.width, composite.height, composite.advance),
        (5, 3, 6)
    );
    #[rustfmt::skip]
    let expected = [
        255, 0, 255, 0, 0,
        0, 255, 255, 0, 255,
        0, 0, 0, 255, 0,
    ];
    assert_eq!(composite.coverage, expected);
    assert_eq!(coverage_glyph(&face, 3, 12.0, on), None);
    assert_eq!(coverage_glyph(&face, 4, 12.0, on), None);
    // 8 bits deep, metrics from the index.
    let gray = coverage_glyph(&face, 1, 16.0, on).unwrap();
    assert_eq!(gray.coverage, [0x40, 0xff]);
    assert_eq!((gray.left, gray.top, gray.advance), (-1, 1, 3));
    // Other sizes, and the setting off: the outline.
    assert_eq!(coverage_glyph(&face, 1, 13.0, on), None);
    assert_eq!(coverage_glyph(&face, 1, 12.5, on), None);
    assert_eq!(coverage_glyph(&face, 1, 12.0, EmbeddedBitmap(false)), None);
    let clipped = coverage_glyph(&face, 5, 12.0, on).unwrap();
    assert_eq!(clipped.coverage, [255, 0, 0, 0]);
    assert_eq!(coverage_glyph(&face, 6, 12.0, on), None);
    // EBDT glyphs are not colour glyphs.
    assert_eq!(color_glyph(&face, 1, 12.0), Color::Outline);
}

#[test]
fn bounds_the_work_of_ebdt_composites() {
    // Glyph 1: 255 × 255 pixels of ink; 2 and 3: composites as large, of
    // glyph 1 15 times, the most that fit, and 16 times.
    let mut ink = Bytes::default();
    small(&mut ink, 255, 255, 0, 0, 0);
    ink.bytes(&[0xff; 32 * 255]);
    let composite = |count: u16| {
        let mut out = Bytes::default();
        small(&mut out, 255, 255, 0, 0, 0);
        out.u8(0).u16(count);
        for _ in 0..count {
            out.u16(1).u16(0);
        }
        out.0
    };
    let face = ebdt_face(vec![(
        12,
        1,
        vec![
            variable(1, 1, vec![(1, ink.0)]),
            variable(1, 8, vec![(2, composite(15)), (3, composite(16))]),
        ],
    )]);
    let draw = |glyph| coverage_glyph(&face, glyph, 12.0, EmbeddedBitmap(true));
    assert!(draw(2).unwrap().coverage.iter().all(|&c| c == 255));
    assert_eq!(draw(3), None);
}

#[test]
fn ignores_malformed_tables() {
    let (cblc, cbdt) = strikes(
        3,
        vec![(
            20,
            32,
            vec![variable(
                1,
                17,
                vec![(1, format17(2, 2, 0, 2, 2, &solid(2, 2, RED)))],
            )],
        )],
    );
    // Each truncation of CBDT, and of CBLC, draws or skips, never panics.
    for cut in 0..cbdt.len() {
        let face = face(
            8,
            false,
            vec![(b"CBLC", cblc.clone()), (b"CBDT", cbdt[..cut].to_vec())],
        );
        assert_eq!(drawn(&face, 1, 20.0), None, "CBDT cut at {cut}");
    }
    for cut in 0..cblc.len() {
        let face = face(
            8,
            false,
            vec![(b"CBLC", cblc[..cut].to_vec()), (b"CBDT", cbdt.clone())],
        );
        assert_eq!(drawn(&face, 1, 20.0), None, "CBLC cut at {cut}");
    }
    let table = sbix(
        1,
        8,
        &[(20, vec![record([0, 0], b"png ", solid(2, 2, RED)); 8])],
    );
    for cut in 0..table.len() {
        let face = face(8, true, vec![(b"sbix", table[..cut].to_vec())]);
        let _ = drawn(&face, 1, 20.0);
    }
}
