use super::super::color::{srgb_decode, srgb_encode};
use super::*;
use crate::compress::adler32;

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
    let size = size(data)?;
    let mut output = vec![0; size.bytes()];
    decode(data, form, &mut output)?;
    Ok(output)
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
    let unfiltered = |filter: u8, previous: Option<&[u8]>| {
        let mut row = row;
        unfilter(filter, &mut row, previous, 3).unwrap();
        row
    };
    assert_eq!(unfiltered(0, Some(&previous)), [1, 2, 3, 4, 5, 6]);
    assert_eq!(unfiltered(1, Some(&previous)), [1, 2, 3, 5, 7, 9]);
    assert_eq!(unfiltered(2, Some(&previous)), [11, 22, 33, 44, 55, 66]);
    assert_eq!(unfiltered(2, None), [1, 2, 3, 4, 5, 6]);
    // Average: (left + above) / 2, with left of the first pixel 0.
    assert_eq!(
        unfiltered(3, Some(&previous)),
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
    assert_eq!(unfiltered(4, None), [1, 2, 3, 5, 7, 9]);
    let mut row = [1, 2, 3, 4, 5, 6];
    unfilter(4, &mut row, Some(&previous), 3).unwrap();
    assert_eq!(row[..3], [11, 22, 33]);
    assert_eq!(row[3], 4u8.wrapping_add(paeth(11, 40, 10)));
    assert_eq!(
        unfilter(5, &mut [0], None, 1),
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
        size(&png(4097, 1, 8, 0, 0, &[], &[])),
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
