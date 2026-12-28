use super::super::checksum::crc32;
use super::*;

/// Parses hex. O(n).
fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

/// Decodes `input` in one call into room for `capacity` bytes. O(n).
fn inflate(format: Format, input: &[u8], capacity: usize) -> Result<Vec<u8>, Error> {
    let mut output = vec![0; capacity];
    let mut decoder = Inflate::new(format, input, u64::MAX);
    let end = decoder.decompress(&mut output, 0)?;
    assert!(decoder.done(), "the stream is complete");
    output.truncate(end);
    Ok(output)
}

/// What [`split`] takes `pieces` off. O(n) for their n bytes.
fn held(pieces: &[&[u8]]) -> Vec<u8> {
    let held = pieces.iter().flat_map(|piece| {
        let length = (piece.len() as u32).to_le_bytes();
        length.into_iter().chain(piece.iter().copied())
    });
    held.collect()
}

/// Takes a piece off the start of `held`: its length in four bytes, then it.
fn split(held: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, rest) = held.split_first_chunk()?;
    Some(rest.split_at(u32::from_le_bytes(*length) as usize))
}

/// Decodes `input` cut into pieces of `step` bytes, with `room` bytes more
/// for its output each call. O(n + output × calls).
fn inflate_in_pieces(
    format: Format,
    input: &[u8],
    step: usize,
    room: usize,
) -> Result<Vec<u8>, Error> {
    let held = held(&input.chunks(step).collect::<Vec<_>>());
    let mut decoder = Inflate::new(format, &[], u64::MAX).in_pieces(&held, split);
    let mut output = Vec::new();
    let mut end = 0;
    while !decoder.done() {
        assert_eq!(
            end,
            output.len(),
            "a call fills its output or ends the stream"
        );
        output.resize(end + room, 0);
        end = decoder.decompress(&mut output, end)?;
    }
    output.truncate(end);
    Ok(output)
}

/// Writes DEFLATE bits, least significant first.
#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    count: usize,
}

impl Writer {
    /// Appends the low `n` bits of `value`. O(n).
    fn bits(&mut self, value: u32, n: u32) -> &mut Self {
        for i in 0..n {
            if self.count.is_multiple_of(8) {
                self.bytes.push(0);
            }
            self.bytes[self.count / 8] |= ((value >> i & 1) as u8) << (self.count % 8);
            self.count += 1;
        }
        self
    }

    /// Pads to a byte boundary, then appends whole bytes. O(n).
    fn whole_bytes(&mut self, data: &[u8]) -> &mut Self {
        self.count = self.bytes.len() * 8;
        self.bytes.extend_from_slice(data);
        self.count = self.bytes.len() * 8;
        self
    }

    /// Appends a Huffman code, its most significant bit first. O(n).
    fn code(&mut self, code: u32, n: u32) -> &mut Self {
        for i in (0..n).rev() {
            self.bits(code >> i & 1, 1);
        }
        self
    }

    /// A symbol of the fixed literal/length code. O(1).
    fn fixed(&mut self, symbol: u32) -> &mut Self {
        match symbol {
            0..=143 => self.code(0x30 + symbol, 8),
            144..=255 => self.code(0x190 + symbol - 144, 9),
            256..=279 => self.code(symbol - 256, 7),
            _ => self.code(0xc0 + symbol - 280, 8),
        }
    }

    /// A match of the fixed code, with its extra bits. O(1).
    fn fixed_match(&mut self, length: u32, distance: u32) -> &mut Self {
        let code = LENGTH_BASE
            .iter()
            .rposition(|&base| u32::from(base) <= length)
            .unwrap();
        self.fixed(257 + code as u32);
        self.bits(
            length - u32::from(LENGTH_BASE[code]),
            u32::from(LENGTH_EXTRA[code]),
        );
        let code = DISTANCE_BASE
            .iter()
            .rposition(|&base| u32::from(base) <= distance)
            .unwrap();
        self.code(code as u32, 5);
        self.bits(
            distance - u32::from(DISTANCE_BASE[code]),
            u32::from(DISTANCE_EXTRA[code]),
        )
    }
}

#[test]
fn decodes_stored_fixed_and_dynamic_zlib_streams() {
    let stored = hex("7801011600e9ff73746f7265642c206e6f7420636f6d7072657373656460a80884");
    assert_eq!(
        inflate(Format::Zlib, &stored, 64).unwrap(),
        b"stored, not compressed"
    );
    let fixed = hex("4b4c4a4e44450a159555300c00");
    assert_eq!(
        inflate(Format::Raw, &fixed, 64).unwrap(),
        b"abcabcabcabcabcabc xyz xyz xyz"
    );
    // Python's zlib at level 9: one dynamic block.
    let dynamic = hex(concat!(
        "78dacbc9cc4b5530b05228c94855282ccd4cce56482aca2fcf5348cbaf50c82acd2d2856c82f4b2d024be72456552aa4e4",
        "a72b18289464e6a61673e580f41a92a6d71059af11697a4d90f51a93a6d70859af09057a4d2970b3190561654e411c5950",
        "60af2505fe3534a020a00d0dc9d30c00b7e7fb7c",
    ));
    let text: Vec<u8> = (0..12)
        .flat_map(|i| {
            format!(
                "line {i}: the quick brown fox jumps over the lazy dog {} times\n",
                i * i % 7
            )
            .into_bytes()
        })
        .collect();
    assert_eq!(inflate(Format::Zlib, &dynamic, 1024).unwrap(), text);
}

#[test]
fn splits_input_and_output_at_every_byte() {
    let dynamic = hex(concat!(
        "78dacbc9cc4b5530b05228c94855282ccd4cce56482aca2fcf5348cbaf50c82acd2d2856c82f4b2d024be72456552aa4e4",
        "a72b18289464e6a61673e580f41a92a6d71059af11697a4d90f51a93a6d70859af09057a4d2970b3190561654e411c5950",
        "60af2505fe3534a020a00d0dc9d30c00b7e7fb7c",
    ));
    let whole = inflate(Format::Zlib, &dynamic, 1024).unwrap();
    // Cut once at every byte, in the input and in the output, an empty piece
    // between.
    for cut in 0..=dynamic.len() {
        let held = held(&[&dynamic[..cut], &[], &dynamic[cut..]]);
        let mut decoder = Inflate::zlib(&[], u64::MAX).in_pieces(&held, split);
        let mut output = vec![0; 1024];
        let end = decoder.decompress(&mut output, 0).unwrap();
        assert!(decoder.done());
        assert_eq!(output[..end], whole[..], "input cut at {cut}");
    }
    for cut in 0..=whole.len() {
        let mut decoder = Inflate::zlib(&dynamic, u64::MAX);
        let mut output = vec![0; whole.len()];
        assert_eq!(decoder.decompress(&mut output[..cut], 0), Ok(cut));
        assert_eq!(decoder.decompress(&mut output, cut), Ok(whole.len()));
        assert!(decoder.done());
        assert_eq!(output, whole, "output cut at {cut}");
    }
    // Cut off anywhere after its header, the stream ends early.
    for cut in 2..dynamic.len() {
        for room in [whole.len(), 1024] {
            assert_eq!(
                inflate(Format::Zlib, &dynamic[..cut], room),
                Err(Error::Corrupt("the stream ends early")),
                "cut off at {cut}"
            );
        }
    }
    // One byte of input, then one byte of output, per call.
    assert_eq!(
        inflate_in_pieces(Format::Zlib, &dynamic, 1, 1024).unwrap(),
        whole
    );
    assert_eq!(
        inflate_in_pieces(Format::Zlib, &dynamic, 1024, 1).unwrap(),
        whole
    );
    assert_eq!(
        inflate_in_pieces(Format::Zlib, &dynamic, 3, 7).unwrap(),
        whole
    );
}

#[test]
fn copies_matches_from_earlier_calls_up_to_32_kib_back() {
    // 32.768 distinct-ish bytes stored, then a fixed block copying 300
    // bytes from 32.768 back and 5 from 1 back.
    let data: Vec<u8> = (0..32768u32).map(|i| (i * 31 + i / 256) as u8).collect();
    let mut writer = Writer::default();
    for chunk in data.chunks(16384) {
        let length = chunk.len() as u16;
        writer
            .bits(0, 1)
            .bits(0, 2)
            .whole_bytes(&length.to_le_bytes())
            .whole_bytes(&(!length).to_le_bytes());
        writer.whole_bytes(chunk);
    }
    writer
        .bits(1, 1)
        .bits(1, 2)
        .fixed_match(258, 32768)
        .fixed_match(42, 32768)
        .fixed_match(5, 1)
        .fixed(256);
    let mut expected = data.clone();
    for _ in 0..300 {
        expected.push(expected[expected.len() - 32768]);
    }
    for _ in 0..5 {
        expected.push(expected[expected.len() - 1]);
    }
    let input = writer.bytes.clone();
    assert_eq!(inflate(Format::Raw, &input, 40000).unwrap(), expected);
    for room in [1, 1000, 32768, 32769] {
        assert_eq!(
            inflate_in_pieces(Format::Raw, &input, 5000, room).unwrap(),
            expected,
            "{room}"
        );
    }
}

#[test]
fn reads_every_optional_gzip_header_field() {
    let deflate = hex("4b4c4a4e44450a159555300c00");
    let content = b"abcabcabcabcabcabc xyz xyz xyz";
    let mut stream = vec![
        0x1f,
        0x8b,
        8,
        (FEXTRA | FNAME | FCOMMENT | FHCRC) as u8,
        1,
        2,
        3,
        4,
        0,
        3,
    ];
    stream.extend_from_slice(&[3, 0, b'x', b'y', b'z']);
    stream.extend_from_slice(b"name.svg\0");
    stream.extend_from_slice(b"a comment\0");
    let header_crc = crc32(0, &stream) as u16;
    stream.extend_from_slice(&header_crc.to_le_bytes());
    stream.extend_from_slice(&deflate);
    stream.extend_from_slice(&crc32(0, content).to_le_bytes());
    stream.extend_from_slice(&(content.len() as u32).to_le_bytes());
    assert_eq!(inflate(Format::Gzip, &stream, 64).unwrap(), content);
    assert_eq!(
        inflate_in_pieces(Format::Gzip, &stream, 1, 64).unwrap(),
        content
    );
    // Python's gzip module writes no optional field.
    let plain = hex("1f8b08000000000002ffcb48cdc9c95748afca2ce00200397c63560b000000");
    assert_eq!(inflate(Format::Gzip, &plain, 64).unwrap(), b"hello gzip\n");

    let mut wrong_header = stream.clone();
    wrong_header[25] ^= 1;
    assert_eq!(
        inflate(Format::Gzip, &wrong_header, 64),
        Err(Error::Corrupt("gzip header CRC mismatch"))
    );
    let mut wrong_size = plain.clone();
    *wrong_size.last_mut().unwrap() = 1;
    assert_eq!(
        inflate(Format::Gzip, &wrong_size, 64),
        Err(Error::Corrupt("gzip size mismatch"))
    );
    let mut wrong_crc = plain.clone();
    let at = wrong_crc.len() - 8;
    wrong_crc[at] ^= 1;
    assert_eq!(
        inflate(Format::Gzip, &wrong_crc, 64),
        Err(Error::Corrupt("checksum mismatch"))
    );
}

/// A dynamic block whose literal/length code gives `a` 1 bit and the end
/// of block and length 3 two bits each, and whose distance code has the
/// single 1-bit code for distance 1, so it is incomplete, with `lengths`
/// overriding those three literal/length code lengths. The code length
/// code gives 0, 1, 2, and 18 two bits each.
fn dynamic_block(lengths: [u32; 3]) -> Writer {
    let mut writer = Writer::default();
    writer.bits(1, 1).bits(2, 2);
    // 258 literal/length codes, 1 distance code, 18 code length codes.
    writer.bits(1, 5).bits(0, 5).bits(14, 4);
    for symbol in &CODE_LENGTH_ORDER[..18] {
        writer.bits(
            if matches!(symbol, 0 | 1 | 2 | 18) {
                2
            } else {
                0
            },
            3,
        );
    }
    let length = |writer: &mut Writer, value: u32| {
        writer.code(value, 2);
    };
    // Code lengths: 0 is 00, 1 is 01, 2 is 10, 18 is 11.
    let zeros = |writer: &mut Writer, count: u32| {
        writer.code(3, 2).bits(count - 11, 7);
    };
    zeros(&mut writer, 97);
    length(&mut writer, lengths[0]);
    zeros(&mut writer, 138);
    zeros(&mut writer, 20);
    length(&mut writer, lengths[1]);
    length(&mut writer, lengths[2]);
    length(&mut writer, 1);
    writer
}

#[test]
fn accepts_a_distance_code_of_one_1_bit_length_as_zlib_does() {
    let mut writer = dynamic_block([1, 2, 2]);
    // a, then length 3 at distance 1, then the end of the block.
    writer.code(0, 1).code(3, 2).code(0, 1).code(2, 2);
    assert_eq!(inflate(Format::Raw, &writer.bytes, 16).unwrap(), b"aaaa");
    // The unused distance code is invalid.
    let mut writer = dynamic_block([1, 2, 2]);
    writer.code(0, 1).code(3, 2).code(1, 1).code(2, 2);
    assert_eq!(
        inflate(Format::Raw, &writer.bytes, 16),
        Err(Error::Corrupt("invalid distance code"))
    );
}

#[test]
fn rejects_malformed_streams() {
    let corrupt = |input: &[u8]| match inflate(Format::Raw, input, 1024) {
        Err(Error::Corrupt(reason)) => reason,
        other => panic!("{other:?}"),
    };
    assert_eq!(corrupt(&[0b111]), "invalid block type");
    assert_eq!(
        corrupt(&[1, 5, 0, 0xfb, 0xff]),
        "stored block length mismatch"
    );
    let mut writer = Writer::default();
    writer
        .bits(1, 1)
        .bits(1, 2)
        .fixed(b'a'.into())
        .fixed_match(3, 2);
    assert_eq!(corrupt(&writer.bytes), "distance too far back");
    let mut writer = Writer::default();
    writer.bits(1, 1).bits(1, 2).fixed(286);
    assert_eq!(corrupt(&writer.bytes), "invalid literal/length code");
    let mut writer = Writer::default();
    writer
        .bits(1, 1)
        .bits(1, 2)
        .fixed(b'a'.into())
        .fixed(257)
        .code(30, 5);
    assert_eq!(corrupt(&writer.bytes), "invalid distance code");
    assert_eq!(
        corrupt(&dynamic_block([1, 1, 1]).bytes),
        "invalid literal/length or distance code"
    );
    assert_eq!(
        corrupt(&dynamic_block([1, 0, 2]).bytes),
        "no end-of-block code"
    );
    // A first code length that repeats the previous one.
    let mut writer = Writer::default();
    writer
        .bits(1, 1)
        .bits(2, 2)
        .bits(0, 5)
        .bits(0, 5)
        .bits(0, 4);
    for _ in 0..4 {
        writer.bits(2, 3);
    }
    // 0, 16, 17, and 18 have codes 00, 01, 10, and 11.
    writer.code(1, 2).bits(0, 2);
    assert_eq!(corrupt(&writer.bytes), "repeat with no previous length");
    // A code length code with one length is incomplete.
    let mut writer = Writer::default();
    writer
        .bits(1, 1)
        .bits(2, 2)
        .bits(0, 5)
        .bits(0, 5)
        .bits(0, 4)
        .bits(1, 3)
        .bits(0, 9);
    assert_eq!(corrupt(&writer.bytes), "invalid code length code");

    let zlib = |input: &[u8]| inflate(Format::Zlib, input, 64);
    assert_eq!(
        zlib(&[0x78, 0x9d]),
        Err(Error::Corrupt("invalid zlib header"))
    );
    assert_eq!(
        zlib(&[0x78, 0xbb]),
        Err(Error::Corrupt("zlib preset dictionary"))
    );
    let mut stored = hex("7801011600e9ff73746f7265642c206e6f7420636f6d7072657373656460a80884");
    *stored.last_mut().unwrap() ^= 1;
    assert_eq!(zlib(&stored), Err(Error::Corrupt("checksum mismatch")));
}

#[test]
fn a_buffer_stops_a_bomb() {
    // 0 then matches of 258 at distance 1: 13 bits for every 258 bytes.
    let mut writer = Writer::default();
    writer.bits(1, 1).bits(1, 2).fixed(0);
    for _ in 0..4096 {
        writer.fixed_match(258, 1);
    }
    writer.fixed(256);
    let mut decoder = Inflate::raw(&writer.bytes, u64::MAX);
    let mut output = vec![1; 1 << 21];
    assert_eq!(decoder.decompress(&mut output[..1 << 16], 0), Ok(1 << 16));
    assert!(!decoder.done());
    assert_eq!(output[(1 << 16) - 1..][..2], [0, 1]);
    // The rest of the match it stopped in, and all others.
    let whole = 4096 * 258 + 1;
    assert_eq!(decoder.decompress(&mut output, 1 << 16), Ok(whole));
    assert!(decoder.done());
    assert!(output[..whole].iter().all(|&byte| byte == 0));
}

#[test]
fn copies_every_length_from_every_near_distance() {
    // 80 literals, then a match of each length at each distance, up to the
    // buffer's end and with room after it.
    let start: Vec<u8> = (0..80).collect();
    for distance in 1..=80 {
        for length in (3..=100).chain([257, 258]) {
            let mut writer = Writer::default();
            writer.bits(1, 1).bits(1, 2);
            for &byte in &start {
                writer.fixed(byte.into());
            }
            writer.fixed_match(length, distance).fixed(256);
            let mut expected = start.clone();
            for _ in 0..length {
                expected.push(expected[expected.len() - distance as usize]);
            }
            for room in [0, 40, 400] {
                let decoded = inflate(Format::Raw, &writer.bytes, expected.len() + room);
                assert_eq!(decoded.unwrap(), expected, "{length} from {distance}");
            }
        }
    }
}

#[test]
fn an_error_stays() {
    let mut decoder = Inflate::raw(&[0b111], u64::MAX);
    for _ in 0..2 {
        assert_eq!(
            decoder.decompress(&mut [0; 4], 0),
            Err(Error::Corrupt("invalid block type"))
        );
    }
}

#[test]
fn ends_the_stream_when_output_fills_exactly_at_the_end() {
    let stored = hex("7801011600e9ff73746f7265642c206e6f7420636f6d7072657373656460a80884");
    let mut decoder = Inflate::zlib(&stored, u64::MAX);
    let mut output = [0; 22];
    assert_eq!(decoder.decompress(&mut output, 0), Ok(22));
    assert!(decoder.done());
    assert_eq!(decoder.decompress(&mut output, 22), Ok(22));
}

#[test]
fn limits_the_work_of_huffman_coded_blocks() {
    // An empty stored block, two of the fixed code of a byte each, and an
    // empty stored one that ends the stream.
    let mut writer = Writer::default();
    writer.bits(0, 3).whole_bytes(&[0, 0, 0xff, 0xff]);
    for byte in [7, 8] {
        writer.bits(0, 1).bits(1, 2).fixed(byte).fixed(256);
    }
    writer.bits(1, 3).whole_bytes(&[0, 0, 0xff, 0xff]);
    let run = |work| {
        let mut decoder = Inflate::raw(&writer.bytes, work);
        let result = decoder.decompress(&mut [0; 4], 0);
        (result, decoder.work_left())
    };
    assert_eq!(run(2 * BLOCK_WORK + 1), (Ok(2), 1));
    let short = 2 * BLOCK_WORK - 1;
    assert_eq!(run(short), (Err(Error::LimitExceeded), short - BLOCK_WORK));
}
