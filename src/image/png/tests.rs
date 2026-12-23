use super::super::color::{srgb_decode, srgb_encode};
use super::*;
use crate::compress::adler32;
use crate::image::MAX_WORK;

/// A zlib stream holding `data` in stored blocks. O(n).
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut stream = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65535).collect()
    };
    for (index, block) in blocks.iter().enumerate() {
        stream.push(u8::from(index + 1 == blocks.len()));
        let length = block.len() as u16;
        stream.extend_from_slice(&length.to_le_bytes());
        stream.extend_from_slice(&(!length).to_le_bytes());
        stream.extend_from_slice(block);
    }
    stream.extend_from_slice(&adler32(1, data).to_be_bytes());
    stream
}

/// Appends a chunk with its length and CRC. O(n).
fn push_chunk(png: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    png.extend_from_slice(&(body.len() as u32).to_be_bytes());
    png.extend_from_slice(kind);
    png.extend_from_slice(body);
    png.extend_from_slice(&crc32(crc32(0, kind), body).to_be_bytes());
}

/// A PNG of the given header fields, `chunks` before the image data, and
/// the filtered rows `rows` in one IDAT. O(n).
fn png(
    width: u32,
    height: u32,
    depth: u8,
    color_type: u8,
    interlace: u8,
    chunks: &[(&[u8; 4], &[u8])],
    rows: &[u8],
) -> Vec<u8> {
    let mut png = SIGNATURE.to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[depth, color_type, 0, 0, interlace]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    for (kind, body) in chunks {
        push_chunk(&mut png, kind, body);
    }
    push_chunk(&mut png, b"IDAT", &zlib_stored(rows));
    push_chunk(&mut png, b"IEND", &[]);
    png
}

/// Decodes into a fresh buffer. O(pixels).
fn decoded(data: &[u8], form: Form) -> Result<Vec<u8>, Error> {
    let part = Part::whole(size(data)?);
    let mut output = vec![0; part.size.bytes()];
    decode(data, &part, form, &mut Work::new(MAX_WORK), &mut output)?;
    Ok(output)
}

/// A 1 × 1 black PNG whose image data opens with `blocks` empty blocks of
/// the fixed code, each after an empty dynamic one, so each builds its
/// code tables. O(blocks).
fn empty_blocks(blocks: usize) -> Vec<u8> {
    let mut bits = Vec::new();
    let mut put = |value: u32, n: u32| bits.extend((0..n).map(|i| value >> i & 1 != 0));
    for _ in 0..blocks {
        // Dynamic, of 257 and 1 codes, their lengths coded by 18 codes: a
        // bit each for 1 (0) and for a run of zeros (1).
        put(0b100, 3);
        put(14 << 10, 14);
        for symbol in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1] {
            put(u32::from(symbol == 18 || symbol == 1), 3);
        }
        // Runs of 138 and 118 zeros, then a length of 1 for the end of the
        // block and for distance 0, and that end.
        put(1 | 127 << 1, 8);
        put(1 | 107 << 1, 8);
        put(0, 3);
        // Fixed, and its end.
        put(0b010, 3);
        put(0, 7);
    }
    // An empty stored block pads the stream to a byte.
    put(0, 3);
    let mut stream = vec![0x78, 0x01];
    for byte in bits.chunks(8) {
        let bit = |(i, &set): (usize, &bool)| u8::from(set) << i;
        stream.push(byte.iter().enumerate().map(bit).sum());
    }
    stream.extend_from_slice(&[0, 0, 0xff, 0xff]);
    stream.extend_from_slice(&zlib_stored(&[0, 0, 0, 0, 255])[2..]);
    let mut png = SIGNATURE.to_vec();
    push_chunk(&mut png, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]);
    push_chunk(&mut png, b"IDAT", &stream);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

#[test]
fn charges_rows_pixels_huffman_coded_blocks_and_conversions() {
    let spent = |file: &[u8], limit| {
        let mut work = Work::new(limit);
        let part = Part::whole(size(file).unwrap());
        let result = decode(file, &part, Form::Straight, &mut work, &mut [0; 256]);
        (result.map(|_| ()), work.spent())
    };
    // 5 × 5 pixels of 16-bit grey: 5 rows of 11 bytes, and interlaced, by
    // Adam7's passes of 1, 1, 2, 2 × 1, 3, 3 × 2, and 2 × 5 pixels, 61, of
    // which reading them passes over 3, 6, 11, 17, 24, and 39 again.
    let rows = [0; 256];
    let plain = png(5, 5, 16, 0, 0, &[], &rows[..55]);
    assert_eq!(spent(&plain, MAX_WORK), (Ok(()), 2 * 55 + 2 * 25));
    let laced = png(5, 5, 16, 0, 1, &[], &rows[..61]);
    assert_eq!(spent(&laced, MAX_WORK), (Ok(()), 2 * (61 + 100) + 2 * 25));
    // Refused for them, it inflates nothing.
    assert_eq!(spent(&plain, 159), (Err(Error::LimitExceeded), 0));
    // Each of 2 × 100 empty blocks counts, and the block that would pass
    // the limit fails the image.
    let own = 2 * 5 + 2;
    let empty = empty_blocks(100);
    assert_eq!(
        spent(&empty, MAX_WORK),
        (Ok(()), own + 200 * DEFLATE_BLOCK_WORK)
    );
    assert_eq!(
        spent(&empty, own + 200 * DEFLATE_BLOCK_WORK - 1),
        (Err(Error::LimitExceeded), own + 199 * DEFLATE_BLOCK_WORK)
    );
    // A colour conversion's tables count, and an sRGB image has none.
    let gamma: (&[u8; 4], &[u8]) = (b"gAMA", &[0, 0, 0, 1]);
    let own = 2 * 2 + 2;
    let linear = png(1, 1, 8, 0, 0, &[gamma], &rows[..2]);
    assert_eq!(spent(&linear, MAX_WORK), (Ok(()), own + CONVERSION_WORK));
    let refused = (Err(Error::LimitExceeded), own);
    assert_eq!(spent(&linear, own + CONVERSION_WORK - 1), refused);
    let srgb = png(1, 1, 8, 0, 0, &[gamma, (b"sRGB", &[0])], &rows[..2]);
    assert_eq!(spent(&srgb, MAX_WORK), (Ok(()), own));
}

#[test]
fn predicts_by_paeth() {
    // The estimate a + b − c is nearest c, then b, then a.
    assert_eq!(paeth(10, 20, 15), 15);
    assert_eq!(paeth(10, 20, 5), 20);
    assert_eq!(paeth(10, 20, 30), 10);
    // A tie between left and above, and one with upper left, prefers left.
    assert_eq!(paeth(10, 10, 0), 10);
    assert_eq!(paeth(10, 10, 10), 10);
}

#[test]
fn undoes_each_filter() {
    let previous = [10, 20, 30, 40, 50, 60];
    let row = [1, 2, 3, 4, 5, 6];
    let unfiltered = |filter: u8, previous: &[u8]| {
        let mut row = row;
        unfilter(filter, &mut row, previous, 3).unwrap();
        row
    };
    let first = [0; 6];
    assert_eq!(unfiltered(0, &previous), [1, 2, 3, 4, 5, 6]);
    assert_eq!(unfiltered(1, &previous), [1, 2, 3, 5, 7, 9]);
    assert_eq!(unfiltered(2, &previous), [11, 22, 33, 44, 55, 66]);
    assert_eq!(unfiltered(2, &first), [1, 2, 3, 4, 5, 6]);
    // Average: (left + above) / 2, with left of the first pixel 0.
    assert_eq!(
        unfiltered(3, &previous),
        [
            6,
            12,
            18,
            4 + (6 + 40) / 2,
            5 + (12 + 50) / 2,
            6 + (18 + 60) / 2
        ]
    );
    // Paeth on the first row predicts from the left only.
    assert_eq!(unfiltered(4, &first), [1, 2, 3, 5, 7, 9]);
    let mut row = [1, 2, 3, 4, 5, 6];
    unfilter(4, &mut row, &previous, 3).unwrap();
    assert_eq!(row[..3], [11, 22, 33]);
    assert_eq!(row[3], 4u8.wrapping_add(paeth(11, 40, 10)));
    assert_eq!(
        unfilter(5, &mut [0], &[0], 1),
        Err(Error::Corrupt("invalid filter type"))
    );
}

#[test]
fn rounds_16_bit_samples_to_the_nearest_of_8_bits() {
    // Sample depth rescaling (PNG, 13.12): sample × 255 / 65535, plus 1/2.
    for sample in 0..=u16::MAX {
        let nearest = (2 * u32::from(sample) * 255 + 65535) / (2 * 65535);
        assert_eq!(u32::from(scale_16(sample)), nearest, "{sample}");
    }
}

#[test]
fn decodes_each_color_type() {
    // RGBA8: straight, and premultiplied in linear light for textures.
    let rgba = png(2, 1, 8, 6, 0, &[], &[0, 255, 0, 0, 255, 255, 255, 255, 128]);
    assert_eq!(
        decoded(&rgba, Form::Straight).unwrap(),
        [255, 0, 0, 255, 255, 255, 255, 128]
    );
    assert_eq!(
        decoded(&rgba, Form::Texture).unwrap(),
        [255, 0, 0, 255, 188, 188, 188, 128]
    );
    // 2-bit gray scales by 85.
    let gray = png(4, 1, 2, 0, 0, &[], &[0, 0b00_01_10_11]);
    assert_eq!(
        decoded(&gray, Form::Straight).unwrap(),
        [
            0, 0, 0, 255, 85, 85, 85, 255, 170, 170, 170, 255, 255, 255, 255, 255
        ]
    );
    // 1-bit palette, entry 1 half transparent by tRNS.
    let palette = png(
        2,
        1,
        1,
        3,
        0,
        &[(b"PLTE", &[1, 2, 3, 4, 5, 6]), (b"tRNS", &[255, 128])],
        &[0, 0b0100_0000],
    );
    assert_eq!(
        decoded(&palette, Form::Straight).unwrap(),
        [1, 2, 3, 255, 4, 5, 6, 128]
    );
    // An index past the palette is opaque black.
    let past = png(1, 1, 8, 3, 0, &[(b"PLTE", &[1, 2, 3])], &[0, 7]);
    assert_eq!(decoded(&past, Form::Straight).unwrap(), [0, 0, 0, 255]);
    // 16-bit gray with a transparent sample, and 16-bit gray and alpha.
    let gray16 = png(
        2,
        1,
        16,
        0,
        0,
        &[(b"tRNS", &[0x12, 0x34])],
        &[0, 0x12, 0x34, 0x80, 0x80],
    );
    assert_eq!(
        decoded(&gray16, Form::Straight).unwrap(),
        [0x12, 0x12, 0x12, 0, 0x80, 0x80, 0x80, 255]
    );
    let gray_alpha = png(1, 1, 16, 4, 0, &[], &[0, 0xff, 0xff, 0x00, 0x80]);
    assert_eq!(
        decoded(&gray_alpha, Form::Straight).unwrap(),
        [255, 255, 255, 0]
    );
    // RGB8 with a transparent color.
    let rgb = png(
        2,
        1,
        8,
        2,
        0,
        &[(b"tRNS", &[0, 1, 0, 2, 0, 3])],
        &[0, 1, 2, 3, 1, 2, 4],
    );
    assert_eq!(
        decoded(&rgb, Form::Straight).unwrap(),
        [1, 2, 3, 0, 1, 2, 4, 255]
    );
}

#[test]
fn masks_transparent_samples_to_the_bit_depth() {
    // tRNS 0x0101 in a 1-bit image names sample 1, white.
    let image = png(
        2,
        1,
        1,
        0,
        0,
        &[(b"tRNS", &[0x01, 0x01])],
        &[0, 0b0100_0000],
    );
    assert_eq!(
        decoded(&image, Form::Straight).unwrap(),
        [0, 0, 0, 255, 255, 255, 255, 0]
    );
}

#[test]
fn decodes_complete_image_data_before_a_cut_off_chunk() {
    let mut image = png(1, 1, 8, 0, 0, &[], &[0, 9]);
    // Half of IEND.
    image.truncate(image.len() - 6);
    assert_eq!(decoded(&image, Form::Straight).unwrap(), [9, 9, 9, 255]);
}

#[test]
fn places_adam7_passes() {
    // 3 × 3 gray, value 10y + x + 1: passes 1, 4, 5, 6, and 7 hold pixels.
    let v = |x: u8, y: u8| 10 * y + x + 1;
    let rows = [
        vec![0, v(0, 0)],
        vec![0, v(2, 0)],
        vec![0, v(0, 2), v(2, 2)],
        vec![0, v(1, 0)],
        vec![0, v(1, 2)],
        vec![0, v(0, 1), v(1, 1), v(2, 1)],
    ]
    .concat();
    let image = png(3, 3, 8, 0, 1, &[], &rows);
    let pixels = decoded(&image, Form::Straight).unwrap();
    for y in 0..3 {
        for x in 0..3 {
            assert_eq!(pixels[4 * (3 * y + x) as usize], v(x, y), "({x}, {y})");
        }
    }
}

#[test]
fn selects_color_by_cicp_then_srgb_then_gamma() {
    let rows = [0, 128, 128, 128];
    let linear = (srgb_encode(128.0 / 255.0) * 255.0).round() as u8;
    let gamma: &[u8] = &100_000u32.to_be_bytes();
    let red = |chunks: &[(&[u8; 4], &[u8])]| {
        decoded(&png(1, 1, 8, 2, 0, chunks, &rows), Form::Straight).unwrap()[0]
    };
    // gAMA 1,0 marks the samples linear.
    assert_eq!(red(&[(b"gAMA", gamma)]), linear);
    assert_eq!(red(&[(b"gAMA", gamma), (b"sRGB", &[0])]), 128);
    // cICP naming sRGB exactly wins; any other cICP is ignored.
    assert_eq!(red(&[(b"gAMA", gamma), (b"cICP", &[1, 13, 0, 1])]), 128);
    assert_eq!(red(&[(b"gAMA", gamma), (b"cICP", &[9, 16, 0, 1])]), linear);
    assert_eq!(red(&[(b"gAMA", gamma), (b"cICP", &[1, 13, 0, 0])]), linear);
    // cHRM alone decodes by the sRGB curve, so sRGB's own primaries change
    // nothing.
    let srgb_chrm: Vec<u8> = [31270u32, 32900, 64000, 33000, 30000, 60000, 15000, 6000]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    assert_eq!(red(&[(b"cHRM", &srgb_chrm)]), 128);
    // Adobe RGB primaries take red and green through the known matrix to
    // sRGB: R' = 1,398356 R − 0,398356 G, G' = G, B' = 1,042929 B − 0,042929 G.
    let adobe: Vec<u8> = [31270u32, 32900, 64000, 33000, 21000, 71000, 15000, 6000]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let converted = decoded(
        &png(1, 1, 8, 2, 0, &[(b"cHRM", &adobe)], &[0, 128, 64, 200]),
        Form::Straight,
    )
    .unwrap();
    let [r, g, b] = [128.0, 64.0, 200.0].map(|v: f64| srgb_decode(v / 255.0));
    let expected = [
        1.398_283 * r - 0.398_283 * g,
        g,
        b * 1.042_938 - 0.042_938 * g,
    ]
    .map(|v| (srgb_encode(v.clamp(0.0, 1.0)) * 255.0).round() as i32);
    for (channel, expected) in converted[..3].iter().zip(expected) {
        assert!(
            (i32::from(*channel) - expected).abs() <= 1,
            "{converted:?} {expected}"
        );
    }
}

#[test]
fn ignores_ancillary_chunks_with_bad_crcs() {
    let mut image = png(
        1,
        1,
        8,
        0,
        0,
        &[(b"gAMA", &100_000u32.to_be_bytes())],
        &[0, 128],
    );
    // The gAMA chunk's CRC is its last 4 bytes, before the IDAT chunk.
    let gama_crc = 8 + 25 + 12 + 4 - 1;
    image[gama_crc] ^= 1;
    assert_eq!(decoded(&image, Form::Straight).unwrap()[0], 128);
    // A critical chunk with a bad CRC fails the image.
    let mut image = png(1, 1, 8, 0, 0, &[], &[0, 128]);
    let idat_crc = image.len() - 12 - 1;
    image[idat_crc] ^= 1;
    assert_eq!(
        decoded(&image, Form::Straight),
        Err(Error::Corrupt("chunk CRC mismatch"))
    );
}

#[test]
fn ignores_image_data_past_the_header_s_rows() {
    let row = [0, 10, 20, 30];
    let exact = decoded(&png(3, 1, 8, 0, 0, &[], &row), Form::Straight).unwrap();
    for surplus in [&[7][..], &row, &[0; 700]] {
        let data = [&row, surplus].concat();
        let image = decoded(&png(3, 1, 8, 0, 0, &[], &data), Form::Straight);
        assert_eq!(image.as_ref(), Ok(&exact), "{} bytes more", surplus.len());
    }
    // 60 rows of 9, 9, 9, whose first match runs past the first row.
    let rows = [
        0x78, 0xda, 0x63, 0xe0, 0xe4, 0xe4, 0x64, 0x18, 0x41, 0x18, 0x00, 0xf8, 0x6e, 0x06, 0x55,
    ];
    assert_eq!(
        decoded(
            &png(3, 1, 8, 0, 0, &[(b"IDAT", &rows)], &[]),
            Form::Straight
        ),
        Ok([9, 9, 9, 255].repeat(3))
    );
}

#[test]
fn rejects_corrupt_and_oversized_images() {
    let good = png(2, 2, 8, 0, 0, &[], &[0, 1, 2, 0, 3, 4]);
    assert_eq!(
        size(&good),
        Ok(Size {
            width: 2,
            height: 2
        })
    );
    assert_eq!(
        decoded(&good[1..], Form::Straight),
        Err(Error::Corrupt("not a PNG file"))
    );
    let mut bad_header = good.clone();
    bad_header[8 + 8 + 12] ^= 1;
    assert_eq!(
        decoded(&bad_header, Form::Straight),
        Err(Error::Corrupt("IHDR CRC mismatch"))
    );
    assert_eq!(
        decoded(&good[..good.len() - 20], Form::Straight),
        Err(Error::Corrupt("truncated chunk"))
    );
    assert_eq!(
        decoded(&png(1, 1, 3, 2, 0, &[], &[0, 0]), Form::Straight),
        Err(Error::Corrupt("invalid IHDR"))
    );
    assert_eq!(
        decoded(&png(1, 1, 8, 0, 0, &[], &[9, 0]), Form::Straight),
        Err(Error::Corrupt("invalid filter type"))
    );
    assert_eq!(
        decoded(&png(2, 2, 8, 0, 0, &[], &[0, 1, 2]), Form::Straight),
        Err(Error::Corrupt("image data ends early"))
    );
    assert_eq!(
        size(&png(65_536, 1, 8, 0, 0, &[], &[])),
        Err(Error::LimitExceeded)
    );
    assert_eq!(
        size(&png(1, 0, 8, 0, 0, &[], &[])),
        Err(Error::Corrupt("empty image"))
    );
    assert_eq!(
        decoded(&png(1, 1, 8, 3, 0, &[], &[0, 0]), Form::Straight),
        Err(Error::Corrupt("no palette"))
    );
    assert_eq!(
        decoded(
            &png(1, 1, 8, 0, 0, &[(b"QUUX", &[])], &[0, 0]),
            Form::Straight
        ),
        Err(Error::Unsupported("unknown critical chunk"))
    );
    let mut no_data = SIGNATURE.to_vec();
    push_chunk(&mut no_data, b"IHDR", &good[16..29]);
    push_chunk(&mut no_data, b"IEND", &[]);
    assert_eq!(
        decoded(&no_data, Form::Straight),
        Err(Error::Corrupt("no image data"))
    );
}

#[test]
fn reads_image_data_split_across_chunks_and_skips_animation_chunks() {
    let stream = zlib_stored(&[0, 7, 0, 9]);
    let mut image = SIGNATURE.to_vec();
    push_chunk(
        &mut image,
        b"IHDR",
        &[0, 0, 0, 1, 0, 0, 0, 2, 8, 0, 0, 0, 0],
    );
    push_chunk(&mut image, b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
    push_chunk(&mut image, b"IDAT", &stream[..5]);
    push_chunk(&mut image, b"IDAT", &stream[5..]);
    push_chunk(&mut image, b"fdAT", &[0; 8]);
    push_chunk(&mut image, b"IEND", &[]);
    assert_eq!(
        decoded(&image, Form::Straight).unwrap(),
        [7, 7, 7, 255, 9, 9, 9, 255]
    );
}

/// The passes of an interlaced image decode at once into rows in order, its
/// image data split anywhere.
#[test]
fn gives_an_interlaced_image_the_pixels_of_a_plain_one() {
    for (width, height) in [(1, 1), (3, 2), (5, 5), (9, 17), (300, 70)] {
        let pixel = |x: usize, y: usize| [(x * 7) as u8, (y * 5) as u8, (x * y) as u8];
        let row = |xs: &mut dyn Iterator<Item = usize>, y| {
            let mut row = vec![0];
            row.extend(xs.flat_map(|x| pixel(x, y)));
            row
        };
        let plain: Vec<u8> = (0..height).flat_map(|y| row(&mut (0..width), y)).collect();
        let mut laced = Vec::new();
        for (x0, y0, dx, dy) in ADAM7 {
            for y in (y0..height).step_by(dy).filter(|_| x0 < width) {
                laced.extend(row(&mut (x0..width).step_by(dx), y));
            }
        }
        let (w, h) = (width as u32, height as u32);
        let plain = decoded(&png(w, h, 8, 2, 0, &[], &plain), Form::Straight).unwrap();
        let stream = zlib_stored(&laced);
        for split in [1, 7, stream.len() / 2, stream.len()] {
            let mut file = SIGNATURE.to_vec();
            let header = [w.to_be_bytes(), h.to_be_bytes(), [8, 2, 0, 0]].concat();
            push_chunk(&mut file, b"IHDR", &[&header[..], &[1]].concat());
            for part in stream.chunks(split) {
                push_chunk(&mut file, b"IDAT", part);
            }
            push_chunk(&mut file, b"IEND", &[]);
            assert!(
                decoded(&file, Form::Straight).as_ref() == Ok(&plain),
                "{split}"
            );
        }
    }
}
