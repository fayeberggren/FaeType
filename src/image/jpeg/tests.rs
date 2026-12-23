use super::entropy::{BitReader, Table, decode_ac_refine, decode_block};
use super::*;
use crate::image::MAX_WORK;

/// Appends a marker segment. O(n).
fn push_segment(file: &mut Vec<u8>, marker: u8, body: &[u8]) {
    file.extend_from_slice(&[0xff, marker]);
    file.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    file.extend_from_slice(body);
}

/// A frame header's body: 8-bit, `width` × `height`, with components of
/// the given IDs and sampling factors on quantization table 0. O(c) for c
/// components.
fn frame_body(width: u16, height: u16, components: &[(u8, u8)]) -> Vec<u8> {
    let mut body = vec![8];
    body.extend_from_slice(&height.to_be_bytes());
    body.extend_from_slice(&width.to_be_bytes());
    body.push(components.len() as u8);
    for &(id, sampling) in components {
        body.extend_from_slice(&[id, sampling, 0]);
    }
    body
}

/// Decodes into a fresh buffer. O(pixels).
fn decoded(file: &[u8]) -> Result<Vec<u8>, Error> {
    decoded_part(file, &Part::whole(size(file)?), &mut Work::new(MAX_WORK))
}

/// `part` of `file`'s image, decoded into a fresh buffer. O(pixels).
fn decoded_part(file: &[u8], part: &Part, work: &mut Work) -> Result<Vec<u8>, Error> {
    let mut output = vec![0; part.size.bytes()];
    decode(file, part, Form::Straight, work, &mut output)?;
    Ok(output)
}

/// The padded pixels of `file`'s image and the blocks its scans code, as
/// [`read`] finds them. O(bytes).
fn extent(file: &[u8]) -> Result<(u64, u64), Error> {
    let (frame, _, scans) = read(file)?;
    let blocks = scans.iter().map(|scan| scan.blocks(&frame)).sum();
    Ok((frame.padded(), blocks))
}

/// An 8 × 8 gray progressive file with `scans` DC refinement scans, each
/// one bit for its one block, its component sampled `sampling`: 0x11 pads
/// it to 8 × 8 pixels, and 0x44 to an MCU of 32 × 32. O(scans).
fn refinement_scans(scans: usize, sampling: u8) -> Vec<u8> {
    let mut file = vec![0xff, 0xd8];
    let mut quant = vec![0];
    quant.extend_from_slice(&[1; 64]);
    push_segment(&mut file, 0xdb, &quant);
    push_segment(&mut file, 0xc2, &frame_body(8, 8, &[(1, sampling)]));
    for _ in 0..scans {
        push_segment(&mut file, 0xda, &[1, 1, 0x00, 0, 0, 0x10]);
        // A 1 bit raises DC by 1, at 1/8 per sample.
        file.push(0xff);
        file.push(0x00);
    }
    file.extend_from_slice(&[0xff, 0xd9]);
    file
}

/// An 8 × 8 baseline file with components of the given IDs, each one
/// block, `markers` before the frame, and one scan of `bits`
/// ([`push_scan`]), without its end-of-image marker. O(n).
fn synthetic(ids: &[u8], markers: &[(u8, &[u8])], bits: &str) -> Vec<u8> {
    let mut file = before_scans(ids, markers);
    push_scan(&mut file, ids, bits);
    file
}

/// [`synthetic`]'s file before its scan: quantization 8 throughout, a DC
/// code with 0 for size 0 and 10 for size 4, and an AC code with 0 for end
/// of block. O(n).
fn before_scans(ids: &[u8], markers: &[(u8, &[u8])]) -> Vec<u8> {
    let mut file = vec![0xff, 0xd8];
    for &(marker, body) in markers {
        push_segment(&mut file, marker, body);
    }
    let mut quant = vec![0];
    quant.extend_from_slice(&[8; 64]);
    push_segment(&mut file, 0xdb, &quant);
    let components: Vec<(u8, u8)> = ids.iter().map(|&id| (id, 0x11)).collect();
    push_segment(&mut file, 0xc0, &frame_body(8, 8, &components));
    let mut dc = vec![0x00, 1, 1];
    dc.extend_from_slice(&[0; 14]);
    dc.extend_from_slice(&[0, 4]);
    push_segment(&mut file, 0xc4, &dc);
    let mut ac = vec![0x10, 1];
    ac.extend_from_slice(&[0; 15]);
    ac.push(0x00);
    push_segment(&mut file, 0xc4, &ac);
    file
}

/// Appends a scan of the components of the given IDs, over all 64
/// coefficients, with the entropy-coded `bits` ([`push_bits`]). O(n).
fn push_scan(file: &mut Vec<u8>, ids: &[u8], bits: &str) {
    let mut scan = vec![ids.len() as u8];
    for &id in ids {
        scan.extend_from_slice(&[id, 0x00]);
    }
    scan.extend_from_slice(&[0, 63, 0]);
    push_segment(file, 0xda, &scan);
    push_bits(file, bits);
}

/// Appends entropy-coded `bits`, as text, padded with ones. O(n).
fn push_bits(file: &mut Vec<u8>, bits: &str) {
    let mut bits = bits.to_owned();
    while !bits.len().is_multiple_of(8) {
        bits.push('1');
    }
    for byte in bits.as_bytes().chunks(8) {
        let byte = u8::from_str_radix(std::str::from_utf8(byte).unwrap(), 2).unwrap();
        file.push(byte);
        if byte == 0xff {
            file.push(0);
        }
    }
}

/// A block of DC 0, sample 128, and one of DC +15, sample 143.
const GRAY: &str = "00";
const LIGHT: &str = "1011110";

#[test]
fn builds_and_decodes_huffman_codes() {
    // Two 2-bit codes (00 → 5, 01 → 6), one 3-bit (100 → 7), and one
    // 12-bit code past the lookahead: 101 followed by nine zeros → 8.
    let mut counts = [0u8; 16];
    counts[1] = 2;
    counts[2] = 1;
    counts[11] = 1;
    let table = Table::new(&counts, &[5, 6, 7, 8], false).unwrap();
    // 00 01 100 101000000000 then 1s.
    let data = [0b0001_1001, 0b0100_0000, 0b0000_1111, 0xff, 0x00];
    let mut reader = BitReader::new(&data, 0);
    let symbols: Vec<u8> = (0..4).map(|_| table.decode(&mut reader).unwrap()).collect();
    assert_eq!(symbols, [5, 6, 7, 8]);
    reader.check().unwrap();
    // Counts that overflow a length or make an all-ones code, and DC
    // symbols past 15, are rejected.
    let mut overfull = [0u8; 16];
    overfull[0] = 3;
    assert!(Table::new(&overfull, &[1, 2, 3], false).is_err());
    let mut all_ones = [0u8; 16];
    all_ones[0] = 2;
    assert!(Table::new(&all_ones, &[1, 2], false).is_err());
    let mut one = [0u8; 16];
    one[0] = 1;
    assert!(Table::new(&one, &[16], true).is_err());
    assert!(Table::new(&one, &[16], false).is_ok());
}

#[test]
fn unstuffs_bytes_and_stops_at_markers() {
    // 0xff 0x00 is a data byte 0xff; 0xff 0xd9 ends the data, after which
    // reads see zeros and count as an overrun.
    let data = [0xff, 0x00, 0x81, 0xff, 0xd9];
    let mut reader = BitReader::new(&data, 0);
    assert_eq!(reader.bits(8), 0xff);
    assert_eq!(reader.signed(8), 0x81);
    reader.check().unwrap();
    assert_eq!(reader.bits(4), 0);
    assert!(reader.check().is_err());
    assert_eq!(reader.next_marker(), Some(0xd9));
    // Stray bytes before a marker are skipped.
    let mut reader = BitReader::new(&[1, 2, 0xff, 0x00, 3, 0xff, 0xff, 0xd0], 0);
    assert_eq!(reader.next_marker(), Some(0xd0));
}

#[test]
fn extends_signed_values() {
    // T.81 F.2.2.1: size 3 codes −7 to −4 and 4 to 7.
    let data = [0b0001_0011, 0b1000_0000, 0xff, 0xd9];
    let mut reader = BitReader::new(&data, 0);
    assert_eq!(reader.signed(3), -7);
    assert_eq!(reader.signed(3), 4);
    assert_eq!(reader.signed(3), 7);
    assert_eq!(reader.signed(0), 0);
}

#[test]
fn decodes_a_sequential_block() {
    // DC: size 2 as code 0; AC: (0, 1) as 00, end of block as 01.
    let mut dc_counts = [0u8; 16];
    dc_counts[0] = 1;
    let dc = Table::new(&dc_counts, &[2], true).unwrap();
    let mut ac_counts = [0u8; 16];
    ac_counts[1] = 2;
    let ac = Table::new(&ac_counts, &[0x01, 0x00], false).unwrap();
    // DC 0 then bits 10 (2), AC 00 then bit 0 (−1), EOB 01.
    let data = [0b0100_0001, 0b0000_0000, 0xff, 0xd9];
    let mut reader = BitReader::new(&data, 0);
    let mut prediction = 5;
    let mut block = Block::default();
    decode_block(&mut reader, &dc, &ac, &mut prediction, &mut block).unwrap();
    assert_eq!(prediction, 7);
    assert_eq!(block.coefficients[..2], [7, -1]);
    assert_eq!(block.nonzero, 0b11);
}

#[test]
fn converts_color_as_djpeg() {
    // Gray stays gray, then full red.
    assert_eq!(ycc_to_rgb(128, 128, 128), [128, 128, 128]);
    assert_eq!(ycc_to_rgb(76, 85, 255), [254, 0, 0]);
    assert_eq!(ycc_to_rgb(0, 0, 0), [0, 135, 0]);
    // C·K / 255, rounded.
    assert_eq!(scaled(255, 255), 255);
    assert_eq!(scaled(128, 255), 128);
    assert_eq!(scaled(128, 128), 64);
    assert_eq!(scaled(1, 127), 0);
    assert_eq!(scaled(1, 128), 1);
}

#[test]
fn chooses_the_color_space_by_the_markers_and_ids() {
    let frame = |ids: &[u8]| {
        let components: Vec<(u8, u8)> = ids.iter().map(|&id| (id, 0x11)).collect();
        parse_frame(0xc0, &frame_body(8, 8, &components)).unwrap()
    };
    let tables = |jfif: bool, adobe: Option<u8>| Tables {
        quant: [None; 4],
        dc: [None, None, None, None],
        ac: [None, None, None, None],
        restart_interval: 0,
        jfif,
        adobe_transform: adobe,
    };
    assert_eq!(
        color_space(&frame(&[1]), &tables(false, Some(0))),
        ColorSpace::Gray
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3]), &tables(true, Some(0))),
        ColorSpace::YCbCr
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3]), &tables(false, Some(0))),
        ColorSpace::Rgb
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3]), &tables(false, Some(1))),
        ColorSpace::YCbCr
    );
    assert_eq!(
        color_space(&frame(b"RGB"), &tables(false, None)),
        ColorSpace::Rgb
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3]), &tables(false, None)),
        ColorSpace::YCbCr
    );
    assert_eq!(
        color_space(&frame(&[9, 8, 7]), &tables(false, None)),
        ColorSpace::YCbCr
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3, 4]), &tables(false, None)),
        ColorSpace::Cmyk { inverted: false }
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3, 4]), &tables(true, Some(0))),
        ColorSpace::Cmyk { inverted: true }
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3, 4]), &tables(false, Some(2))),
        ColorSpace::Ycck
    );
    assert_eq!(
        color_space(&frame(&[1, 2, 3, 4]), &tables(false, Some(7))),
        ColorSpace::Ycck
    );
}

#[test]
fn pads_the_frame_to_whole_mcus() {
    let padded = |width, height, components: &[(u8, u8)]| {
        let frame = parse_frame(0xc0, &frame_body(width, height, components));
        frame.unwrap().padded()
    };
    assert_eq!(padded(9, 9, &[(1, 0x11)]), 16 * 16);
    // Four components sampled 4 × 4 fill 32 pixels across an image 1
    // pixel wide.
    let four = [(1, 0x44), (2, 0x44), (3, 0x44), (4, 0x44)];
    assert_eq!(padded(1, 4096, &four), 32 * 4096);
}

#[test]
fn counts_the_blocks_each_scan_codes() {
    // 17 × 17 at 4:2:0: 2 × 2 MCUs of 16 × 16 pixels.
    let mut file = vec![0xff, 0xd8];
    push_segment(&mut file, 0xdb, &[&[0][..], &[1; 64]].concat());
    let components = [(1, 0x22), (2, 0x11), (3, 0x11)];
    push_segment(&mut file, 0xc0, &frame_body(17, 17, &components));
    // Alone, a component's own extent: luma 17 × 17 in 3 × 3 blocks,
    // chroma 9 × 9 in 2 × 2.
    push_scan(&mut file, &[1], "");
    push_scan(&mut file, &[2], "");
    // Interleaved: 4 MCUs of 4 + 1 + 1 blocks.
    push_scan(&mut file, &[1, 2, 3], "");
    file.extend_from_slice(&[0xff, 0xd9]);
    assert_eq!(extent(&file), Ok((32 * 32, 9 + 4 + 24)));
}

/// As djpeg does, so a file's scans cannot decode its whole image again and
/// again.
#[test]
fn refuses_a_scan_after_a_complete_sequential_image() {
    let file = |ids: &[u8], scans: &[&[u8]]| {
        let mut file = before_scans(ids, &[]);
        for scan in scans {
            push_scan(&mut file, scan, &LIGHT.repeat(scan.len()));
        }
        file.extend_from_slice(&[0xff, 0xd9]);
        file
    };
    let refused = Err(Error::Corrupt("scan after a complete sequential image"));
    for (ids, scans) in [
        (&[1][..], &[&[1][..], &[1]][..]),
        (&[1, 2, 3], &[&[1, 2, 3], &[1]]),
        (&[1, 2, 3], &[&[1, 2, 3], &[1, 2, 3]]),
        (&[1, 2, 3, 4], &[&[1, 2, 3, 4], &[4]]),
    ] {
        assert!(decoded(&file(ids, &scans[..1])).is_ok(), "{ids:?}");
        let repeated = file(ids, scans);
        assert_eq!(decoded(&repeated), refused, "{scans:?}");
        // Before anything decodes.
        let mut work = Work::new(MAX_WORK);
        let whole = Part::whole(size(&repeated).unwrap());
        let _ = decoded_part(&repeated, &whole, &mut work);
        assert_eq!(work.spent(), 0);
    }
    // After a first scan that names fewer, scans of any components follow.
    let one = decoded(&file(&[1, 2, 3], &[&[1, 2, 3]])).unwrap();
    for scans in [
        &[&[1][..], &[2], &[3]][..],
        &[&[1], &[2, 3]],
        &[&[1], &[1, 2, 3], &[1, 2, 3]],
    ] {
        assert_eq!(decoded(&file(&[1, 2, 3], scans)), Ok(one.clone()));
    }
}

#[test]
fn limits_scans_and_their_blocks() {
    // Each refinement raises the DC coefficient's low bit, so the block is
    // 128 + 1/8 → 128. An MCU of 32 × 32 pixels admits 500 scans of the
    // one block the image covers, and no more.
    let decodes = |file: &[u8]| decoded(file).map(|pixels| pixels[..4].to_vec());
    assert_eq!(
        decodes(&refinement_scans(500, 0x44)),
        Ok(vec![128, 128, 128, 255])
    );
    let over = refinement_scans(MAX_SCANS + 1, 0x44);
    assert_eq!(decodes(&over), Err(Error::LimitExceeded));
    // 8 × 8 pixels admit 48 blocks.
    assert_eq!(
        decodes(&refinement_scans(48, 0x11)),
        Ok(vec![128, 128, 128, 255])
    );
    let dense = refinement_scans(49, 0x11);
    assert_eq!(decodes(&dense), Err(Error::LimitExceeded));
    // Each scan's one block counted without decoding, past stuffed bytes;
    // none past a limit, which takes no decoding work.
    assert_eq!(extent(&refinement_scans(7, 0x11)), Ok((64, 7)));
    assert_eq!(extent(&refinement_scans(500, 0x44)), Ok((32 * 32, 500)));
    let refused = Err(Error::LimitExceeded);
    assert_eq!((extent(&over), extent(&dense)), (refused, refused));
    let spent = |file: &[u8], limit| {
        let mut work = Work::new(limit);
        let result = decoded_part(file, &Part::whole(size(file).unwrap()), &mut work);
        (result.map(|_| ()), work.spent())
    };
    let units = 2 * 64 + 24 * 48;
    let full = refinement_scans(48, 0x11);
    assert_eq!(spent(&full, MAX_WORK), (Ok(()), units));
    assert_eq!(spent(&full, units - 1), (Err(Error::LimitExceeded), 0));
    assert_eq!(spent(&over, MAX_WORK), (Err(Error::LimitExceeded), 0));
    assert_eq!(spent(&dense, MAX_WORK), (Err(Error::LimitExceeded), 0));
    // `cjpeg -progressive` codes each block of four components 6 times,
    // half the limit: twice over it still passes, and one block more does
    // not.
    let mut file = before_scans(&[1, 2, 3, 4], &[]);
    for _ in 0..2 {
        for _ in 0..4 {
            for id in 1..=4 {
                push_scan(&mut file, &[id], "");
            }
        }
        for _ in 0..2 {
            push_scan(&mut file, &[1, 2, 3, 4], "");
        }
    }
    let ended = |file: &[u8]| [file, &[0xff, 0xd9]].concat();
    assert_eq!(extent(&ended(&file)), Ok((64, 2 * 24)));
    push_scan(&mut file, &[1], "");
    assert_eq!(extent(&ended(&file)), refused);
}

/// 4.000 × 3.000 pixels in full colour have 72 MB of coefficients, and as
/// many bytes of samples and pixels together.
#[test]
fn decodes_a_large_progressive_image_in_the_memory_of_its_rows() {
    let mut file = vec![0xff, 0xd8];
    push_segment(&mut file, 0xdb, &[&[0][..], &[8; 64]].concat());
    let components = [(1, 0x11), (2, 0x11), (3, 0x11)];
    push_segment(&mut file, 0xc2, &frame_body(4000, 3000, &components));
    // A DC code with 0 for size 0 and 10 for size 4.
    let counts = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    push_segment(&mut file, 0xc4, &[&[0][..], &counts, &[0, 4]].concat());
    // Every DC coefficient 15 at its low bit but one, then that bit 1.
    push_segment(&mut file, 0xda, &[3, 1, 0, 2, 0, 3, 0, 0, 0, 0x01]);
    let blocks = 500 * 375;
    let mut bits = String::from("101111").repeat(3);
    bits.push_str(&"0".repeat(3 * (blocks - 1)));
    push_bits(&mut file, &bits);
    push_segment(&mut file, 0xda, &[3, 1, 0, 2, 0, 3, 0, 0, 0, 0x10]);
    push_bits(&mut file, &"1".repeat(3 * blocks));
    file.extend_from_slice(&[0xff, 0xd9]);

    let part = Part::reduced(size(&file).unwrap(), [8, 8]);
    let mut work = Work::new(u64::MAX);
    let (pixels, peak) =
        crate::test_memory::peak_while(|| decoded_part(&file, &part, &mut work).unwrap());
    // 31 is 159 of each component.
    let [r, g, b] = ycc_to_rgb(159, 159, 159);
    assert!(pixels.chunks(4).all(|pixel| pixel == [r, g, b, 255]));
    let rows = 4000 * 8 * 3 * (2 * 9 / 8 + 2);
    assert!(peak < part.size.bytes() + 2 * rows, "{peak}");
}

#[test]
fn refines_malformed_bands_as_djpeg() {
    let mut counts = [0u8; 16];
    counts[0] = 1;
    let ac = Table::new(&counts, &[0x51], false).unwrap();
    let band = Band {
        start: 1,
        end: 5,
        high: 1,
        low: 0,
    };
    let mut block = Block::default();
    block.set(1, 3);
    block.set(2, -2);
    // A 1 after 5 zeros, more than the band has left, then a correction bit
    // for each coefficient: the 3 has its low bit already, so stays, and the
    // 1 lands past the band.
    let mut reader = BitReader::new(&[0b0111_1111], 0);
    decode_ac_refine(&mut reader, &ac, band, &mut 0, &mut block).unwrap();
    let first = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| block.coefficients[usize::from(ZIGZAG[k])]);
    assert_eq!(first, [0, 3, -3, 0, 0, 0, 1, 0]);
    assert_eq!(block.nonzero, 0b100_0110);
}

#[test]
fn wraps_a_refined_coefficient_past_16_bits_as_djpeg() {
    // Found in review: an AC first scan stores −16.384 << 1 = −32.768, and
    // a refinement bit then adds −1, which wraps to 32.767.
    let mut file = vec![0xff, 0xd8];
    let mut quant = vec![0];
    quant.extend_from_slice(&[1; 64]);
    push_segment(&mut file, 0xdb, &quant);
    push_segment(&mut file, 0xc2, &frame_body(8, 8, &[(1, 0x11)]));
    // AC table 0: (run 0, size 15) as 0, end of band as 10.
    let mut table = vec![0x10, 1, 1];
    table.extend_from_slice(&[0; 14]);
    table.extend_from_slice(&[0x0f, 0x00]);
    push_segment(&mut file, 0xc4, &table);
    // Coefficient 1 at Al 1: code 0, then 16.383, size 15's −16.384.
    push_segment(&mut file, 0xda, &[1, 1, 0x00, 1, 1, 0x01]);
    file.extend_from_slice(&[0x3f, 0xff, 0x00]);
    // Its refinement: end of band, then correction bit 1.
    push_segment(&mut file, 0xda, &[1, 1, 0x00, 1, 1, 0x10]);
    file.push(0b1011_1111);
    file.extend_from_slice(&[0xff, 0xd9]);
    assert!(decoded(&file).is_ok());
}

#[test]
fn converts_cmyk_and_ycck_by_the_adobe_marker() {
    // C, M, Y 128 and K 143.
    let bits = [GRAY, GRAY, GRAY, LIGHT].concat();
    let adobe = |transform: u8| [b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, transform];
    let red = |markers: &[(u8, &[u8])]| {
        let mut file = synthetic(&[1, 2, 3, 4], markers, &bits);
        file.extend_from_slice(&[0xff, 0xd9]);
        decoded(&file).unwrap()[0]
    };
    // Without an Adobe marker, not inverted: (255 − C)(255 − K) / 255.
    assert_eq!(red(&[]), 56);
    // Adobe's inverted CMYK: C·K / 255.
    assert_eq!(red(&[(0xee, &adobe(0))]), 72);
    // YCCK: C = 255 − R for R from YCC 128, 128, 128.
    assert_eq!(red(&[(0xee, &adobe(2))]), 71);
}

#[test]
fn reads_jfif_and_adobe_markers_as_djpeg() {
    // Y 128, Cb 128, Cr 143.
    let bits = [GRAY, GRAY, LIGHT].concat();
    let adobe: &[u8] = &[b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, 0];
    let mut jfif = b"JFIF\0".to_vec();
    jfif.extend_from_slice(&[1, 2, 0, 0, 1, 0, 1, 0, 0]);
    let pixel = |markers: &[(u8, &[u8])]| {
        let mut file = synthetic(&[1, 2, 3], markers, &bits);
        file.extend_from_slice(&[0xff, 0xd9]);
        decoded(&file).unwrap()[..3].to_vec()
    };
    // JFIF wins over Adobe's RGB transform; a JFIF marker under 14 bytes
    // is no JFIF marker.
    assert_eq!(pixel(&[(0xe0, &jfif), (0xee, adobe)]), [149, 117, 128]);
    assert_eq!(pixel(&[(0xe0, b"JFIF\0"), (0xee, adobe)]), [128, 128, 143]);
    // A DNL marker after the scan is skipped.
    let mut file = synthetic(&[1, 2, 3], &[], &bits);
    push_segment(&mut file, 0xdc, &[0, 8]);
    file.extend_from_slice(&[0xff, 0xd9]);
    assert_eq!(decoded(&file).unwrap()[..3], [149, 117, 128]);
}

#[test]
fn rejects_unsupported_and_malformed_files() {
    let with_frame = |marker: u8, body: &[u8]| {
        let mut file = vec![0xff, 0xd8];
        push_segment(&mut file, marker, body);
        file
    };
    let gray = frame_body(8, 8, &[(1, 0x11)]);
    assert_eq!(
        size(&with_frame(0xc0, &gray)),
        Ok(Size {
            width: 8,
            height: 8
        })
    );
    assert_eq!(
        size(&with_frame(0xc9, &gray)),
        Err(Error::Unsupported("arithmetic coding"))
    );
    assert_eq!(
        size(&with_frame(0xc3, &gray)),
        Err(Error::Unsupported("lossless JPEG"))
    );
    let mut twelve = gray.clone();
    twelve[0] = 12;
    assert_eq!(
        size(&with_frame(0xc1, &twelve)),
        Err(Error::Unsupported("precision other than 8 bits"))
    );
    assert_eq!(
        size(&with_frame(0xc0, &frame_body(0, 8, &[(1, 0x11)]))),
        Err(Error::Corrupt("empty image"))
    );
    assert_eq!(
        size(&with_frame(
            0xc0,
            &frame_body(8, 8, &[(1, 0x11), (2, 0x11)])
        )),
        Err(Error::Unsupported("component count other than 1, 3, or 4"))
    );
    assert_eq!(
        size(&with_frame(
            0xc0,
            &frame_body(8, 8, &[(1, 0x31), (2, 0x21), (3, 0x11)])
        )),
        Err(Error::Unsupported("fractional sampling ratio"))
    );
    assert_eq!(
        size(&[0x89, b'P', b'N', b'G']),
        Err(Error::Corrupt("not a JPEG file"))
    );
    // A scan cut short of its last block, and a file cut off after it.
    let mut cut = refinement_scans(1, 0x11);
    cut.drain(cut.len() - 4..cut.len() - 2);
    assert_eq!(
        decoded(&cut),
        Err(Error::Corrupt("entropy-coded data ends early"))
    );
    let mut cut = refinement_scans(1, 0x11);
    cut.truncate(cut.len() - 2);
    assert_eq!(decoded(&cut), Err(Error::Corrupt("no end-of-image marker")));
}
