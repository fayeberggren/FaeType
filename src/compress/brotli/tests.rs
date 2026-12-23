use super::*;

/// Parses hex. O(n).
fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

const UNLIMITED: Limits = Limits {
    output: u64::MAX,
    window: usize::MAX,
    work: u64::MAX,
};

/// Decodes `input` in one call into room for `capacity` bytes. O(n).
fn brotli(limits: Limits, input: &[u8], capacity: usize) -> Result<Vec<u8>, Error> {
    let mut output = vec![0; capacity];
    let progress = Brotli::new(limits).decompress(input, &mut output)?;
    assert!(progress.done, "the stream is complete: {progress:?}");
    assert_eq!(progress.consumed, input.len());
    output.truncate(progress.produced);
    Ok(output)
}

/// Decodes `input` fed `step` bytes per call, into output offered `room`
/// bytes per call. O(n × calls).
fn brotli_in_pieces(
    limits: Limits,
    input: &[u8],
    step: usize,
    room: usize,
) -> Result<Vec<u8>, Error> {
    let mut decoder = Brotli::new(limits);
    let mut output = Vec::new();
    let mut at = 0;
    loop {
        let end = input.len().min(at + step);
        let mut buffer = vec![0; room];
        let progress = decoder.decompress(&input[at..end], &mut buffer)?;
        output.extend_from_slice(&buffer[..progress.produced]);
        at += progress.consumed;
        if progress.done {
            assert_eq!(at, input.len(), "the whole stream is consumed");
            return Ok(output);
        }
        if progress.produced < room {
            assert_eq!(at, end, "a call short of output consumed all its input");
            assert!(at < input.len(), "the stream ended unfinished");
        }
    }
}

/// The brotli 1.2.1 tool's output at quality 11 for `TEXT`: dictionary
/// words under several transforms.
const DICTIONARY_WORDS: &str = concat!(
    "a1e80200e548b06347d63964f4c808955e546850274bf54252131453be20dfc2ea9c72a28161ab7978ef047f6e3aa0f68c",
    "4ea96bc07911352d0b2380dbfde1cafaf8a7acaa41861ec24ec800",
);
const TEXT: &[u8] = b"The quick brown fox jumps over the lazy dog. This is the time of the year when the sun shines.";

#[test]
fn decodes_streams_of_the_reference_encoder() {
    assert_eq!(brotli(UNLIMITED, &hex("3f"), 16).unwrap(), b"");
    assert_eq!(
        brotli(UNLIMITED, &hex(DICTIONARY_WORDS), 256).unwrap(),
        TEXT
    );
    // Quality 2 with a 1 KiB window.
    let small_window = hex(concat!(
        "a1e802000054555555ffa72b1f4e763bd9e1a266c66aa266a622662aaaa6a6360007634124268901eeb469b067219e96",
        "d6134bb1ae88f6e168f976d8cb822ac415fe81cdf6099e8c6ea829131669dd074341172a1e286f0a97a4f409",
    ));
    assert_eq!(brotli(UNLIMITED, &small_window, 256).unwrap(), TEXT);
    // Quality 5 with a 16 MiB window over 200 patterned bytes.
    let pattern: Vec<u8> = (0..200u32).map(|i| (i * 37 + i / 7) as u8).collect();
    let large_window = hex(concat!(
        "8f638000254a6f94b9de04294e7398bde2082d52779cc1e60c31567ba0c5ea10355a7fa4c9ee14395e83a8cdf2183d628",
        "7acd1f61c41668bb0d5fa20456a8fb4d9fe24496e93b8dd02284d7297bce1062c51769bc0e50a30557a9fc4e90e34597",
        "ea3c8ed12385d82a7ccf1163c6186abd0f51a40658aafd4f91e44698eb3d8fd22486d92b7dc01264c7196bbe0052a507",
        "59abfe4092e54799ec3e80d32587da2c7ec11365c81a6cbf0153a6085aacff4193e6489aed3f81d42688db2d7fc21466",
        "c91b6db00254a7095badf03",
    ));
    assert_eq!(brotli(UNLIMITED, &large_window, 256).unwrap(), pattern);
    // Incompressible bytes go in an uncompressed meta-block.
    let random = hex(concat!(
        "cbfd03f04045cd8d5aaabff3394f3a7fdb29fb715089849af23c100d9cb7e3c2a914b2e460f892c29b61a3166140",
        "58a76dc34b7281867858f27c5ee8f5fe657a",
    ));
    let mut uncompressed = hex("21fc0004");
    uncompressed.extend_from_slice(&random);
    uncompressed.push(0x03);
    assert_eq!(brotli(UNLIMITED, &uncompressed, 256).unwrap(), random);
}

#[test]
fn splits_input_and_output_at_every_byte() {
    let stream = hex(DICTIONARY_WORDS);
    for cut in 0..=stream.len() {
        let mut decoder = Brotli::new(UNLIMITED);
        let mut output = vec![0; 256];
        let first = decoder.decompress(&stream[..cut], &mut output).unwrap();
        assert_eq!(first.consumed, cut, "the first piece is consumed whole");
        let second = decoder
            .decompress(&stream[cut..], &mut output[first.produced..])
            .unwrap();
        assert!(second.done && second.consumed == stream.len() - cut);
        assert_eq!(
            output[..first.produced + second.produced],
            *TEXT,
            "cut at {cut}"
        );
    }
    assert_eq!(brotli_in_pieces(UNLIMITED, &stream, 1, 256).unwrap(), TEXT);
    assert_eq!(brotli_in_pieces(UNLIMITED, &stream, 256, 1).unwrap(), TEXT);
    assert_eq!(brotli_in_pieces(UNLIMITED, &stream, 2, 3).unwrap(), TEXT);
}

/// Writes Brotli bits, least significant first.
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

    /// Appends bits given in their order in the stream, spaces aside. O(n).
    fn text(&mut self, bits: &str) -> &mut Self {
        for bit in bits.bytes().filter(|&bit| bit != b' ') {
            self.bits(u32::from(bit - b'0'), 1);
        }
        self
    }

    /// Pads to a byte boundary, then appends whole bytes. O(n).
    fn whole_bytes(&mut self, data: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(data);
        self.count = self.bytes.len() * 8;
        self
    }
}

/// A 16-bit-window stream's last meta-block header for `length` bytes, with
/// one block type and one tree per category, no postfix or direct distance
/// codes, and the LSB6 context mode, up to its prefix codes.
fn block_header(length: u32) -> Writer {
    let mut writer = Writer::default();
    // Window bits 16; ISLAST, not empty, four nibbles of MLEN − 1.
    writer
        .bits(0, 1)
        .bits(1, 1)
        .bits(0, 1)
        .bits(0, 2)
        .bits(length - 1, 16);
    // NBLTYPESL, NBLTYPESI, NBLTYPESD = 1; NPOSTFIX, NDIRECT = 0; mode 0;
    // NTREESL, NTREESD = 1.
    writer.bits(0, 3).bits(0, 6).bits(0, 2).bits(0, 2);
    writer
}

#[test]
fn decodes_single_symbol_codes_from_no_bits() {
    let mut writer = block_header(1);
    // Simple codes of one symbol each: the literal x, insert-and-copy code
    // 8 (one literal, then the implicit last distance), distance code 0.
    writer.bits(1, 2).bits(0, 2).bits(u32::from(b'x'), 8);
    writer.bits(1, 2).bits(0, 2).bits(8, 10);
    writer.bits(1, 2).bits(0, 2).bits(0, 6);
    assert_eq!(brotli(UNLIMITED, &writer.bytes, 16).unwrap(), b"x");
}

/// Whether `stream` decodes to `expected` for `work` units and no less,
/// whole and byte by byte.
fn assert_work(stream: &[u8], expected: &[u8], work: u64) {
    for step in [1, stream.len()] {
        let run = |work| {
            let limits = Limits { work, ..UNLIMITED };
            brotli_in_pieces(limits, stream, step, 16)
        };
        assert_eq!(run(work).unwrap(), expected);
        assert_eq!(run(work - 1), Err(Error::LimitExceeded));
    }
}

/// The work of the codes of literals, of commands, and of distances.
const CODES: u64 = (64 + 256) + (64 + 704) + (64 + 64);

#[test]
fn limits_the_work_of_code_tables() {
    let mut writer = Writer::default();
    // As in `block_header`, but with two literal trees: no runs, a map code
    // of symbol 1 alone, and no move-to-front transform.
    writer.bits(0, 1).bits(1, 2).bits(0, 2).bits(0, 16);
    writer.bits(0, 3).bits(0, 6).bits(0, 2).bits(0b0001, 4);
    writer
        .bits(0, 1)
        .bits(1, 2)
        .bits(0, 2)
        .bits(1, 1)
        .bits(0, 1);
    writer.bits(0, 1);
    // Literals by a complex code of 256 lengths of 8, and y alone; a
    // command of one literal; distance code 0.
    writer.text("11 00 00 00 00 00 1110").bits(0, 18);
    writer.text("01 01 01 10");
    writer.bits(1, 2).bits(0, 2).bits(u32::from(b'y'), 8);
    writer.bits(1, 2).bits(0, 2).bits(8, 10);
    writer.bits(1, 2).bits(0, 2).bits(0, 6);
    let map = 2 * 64 + (64 + 2);
    // The command and its literal take no bits.
    assert_work(&writer.bytes, b"y", CODES + (64 + 256) + map + 4 + 1);
}

#[test]
fn limits_the_work_of_commands_of_no_bits() {
    // Of five literals and a copy of two from four back, two commands fill
    // twelve bytes, the second without its copy.
    let stream = |commands: &[u32]| {
        let mut writer = block_header(12);
        writer.bits(1, 2).bits(0, 2).bits(u32::from(b'x'), 8);
        writer.bits(1, 2).bits(commands.len() as u32 - 1, 2);
        for &command in commands {
            writer.bits(command, 10);
        }
        writer.bits(1, 2).bits(0, 2).bits(0, 6);
        writer
    };
    let writer = stream(&[40]);
    assert_work(&writer.bytes, &[b'x'; 12], CODES + 2 * 4);
    // Read from a bit each, the commands count nothing.
    let mut writer = stream(&[40, 41]);
    writer.bits(0, 2);
    assert_work(&writer.bytes, &[b'x'; 12], CODES);
}

#[test]
fn a_fonts_limits_allow_a_repeated_literal_of_no_bits() {
    // A meta-block of 1 MiB of x, all of them literals of one command.
    let length = 1 << 20;
    let mut writer = Writer::default();
    writer.bits(0, 1).bits(1, 1).bits(0, 1);
    writer.bits(1, 2).bits(length - 1, 20);
    writer.bits(0, 3).bits(0, 6).bits(0, 2).bits(0, 2);
    writer.bits(1, 2).bits(0, 2).bits(u32::from(b'x'), 8);
    writer.bits(1, 2).bits(0, 2).bits(7 << 6 | 7 << 3, 10);
    writer.bits(1, 2).bits(0, 2).bits(0, 6);
    writer.bits(length - INSERT_BASE[23], 24);
    let limits = Limits::font(writer.bytes.len());
    let output = brotli(limits, &writer.bytes, length as usize).unwrap();
    assert!(output == vec![b'x'; length as usize]);
}

/// The code lengths of the prefix code over `alphabet` that `write` writes,
/// read whole and byte by byte after 0 to 7 other bits, so that a pause
/// falls on every bit; each must give the same and take the code's own bits,
/// the stream's last. O(n) for n bits.
fn prefix_code(alphabet: usize, write: impl Fn(&mut Writer)) -> Result<Vec<u8>, Error> {
    let read = |skip: u32, step: usize| {
        let mut writer = Writer::default();
        write(writer.bits(0, skip));
        let stream = &writer.bytes;
        let (mut code, mut table) = (CodeReader::new(u64::MAX), Table::new());
        let mut r = Reader::new(Bits::default(), &stream[..1]);
        r.take(skip);
        let (mut at, mut bits) = r.finish(false);
        loop {
            let end = stream.len().min(at + step);
            let mut input = Input {
                reader: Reader::new(bits, &stream[at..end]),
                group: 0,
            };
            let done = match code.read(&mut input, alphabet, &mut table) {
                Err(Stop::Failed(error)) => return Err(error),
                read => read.is_ok(),
            };
            if done {
                input.consume();
            }
            let consumed;
            (consumed, bits) = input.reader.finish(done);
            at += consumed;
            if done {
                let left = Reader::new(bits, &[]).count() as usize;
                assert_eq!(8 * at - left, writer.count, "bits taken");
                return Ok(code.lengths);
            }
            assert!(at == end && end < stream.len(), "the code ends in time");
        }
    };
    let whole = read(0, 1 << 10);
    for skip in 0..8 {
        assert_eq!(read(skip, 1 << 10), whole, "after {skip} bits");
        assert_eq!(read(skip, 1), whole, "after {skip} bits, byte by byte");
    }
    whole
}

/// Section 3.5's code length code with the lengths 2 for symbol 1 and 3 for
/// 3, 4, 6, 7, 16, and 17: 1 is 00, 3 010, 4 011, 6 100, 7 101, 16 110, and
/// 17 111.
const LENGTH_CODE: &str = "00 110 00 01 01 00 00 01 01 01 01";

#[test]
fn reads_prefix_codes_across_a_pause_at_any_bit() {
    // Section 3.5's example, 7, 16 (+3), 16 (+2), is 22 lengths of 7, which
    // here end the code; before them, 17 (+0), 17 (+1) is 12 lengths of 0.
    let lengths = prefix_code(704, |writer| {
        let lengths = "111 000 111 100 00 010 010 011 100 101 110 11 110 01";
        writer.text(LENGTH_CODE).text(lengths);
    });
    let expected = [&[0; 12][..], &[1, 3, 3, 4, 6], &[7; 22]].concat();
    assert_eq!(lengths, Ok(expected));
    // A 17 parts the runs of the codes 16 around it, which both repeat 4.
    let lengths = prefix_code(26, |writer| {
        let lengths = "011 110 00 111 000 110 00 00 100 110 00";
        writer.text(LENGTH_CODE).text(lengths);
    });
    let expected = vec![4, 4, 4, 4, 0, 0, 0, 4, 4, 4, 1, 6, 6, 6, 6];
    assert_eq!(lengths, Ok(expected));
    // A code length code of 16 alone, its first three lengths left out: the
    // codes take no bits, and four of them repeat the initial 8 for 256.
    let lengths = prefix_code(256, |writer| {
        writer.text("11 00 00 00 00 00 1110").bits(0, 18);
        writer.text("01 01 01 10");
    });
    assert_eq!(lengths, Ok(vec![8; 256]));
    // The largest simple code.
    let lengths = prefix_code(704, |writer| {
        writer.bits(1, 2).bits(3, 2).bits(703, 10).bits(5, 10);
        writer.bits(600, 10).bits(0, 10).bits(1, 1);
    });
    let mut expected = vec![0; 704];
    (expected[703], expected[5], expected[600], expected[0]) = (1, 2, 3, 3);
    assert_eq!(lengths, Ok(expected));
}

#[test]
fn rejects_malformed_prefix_codes() {
    let corrupt = |alphabet: usize, parts: &[&str]| match prefix_code(alphabet, |writer| {
        writer.text(&parts.concat());
    }) {
        Err(Error::Corrupt(reason)) => reason,
        other => panic!("{other:?}"),
    };
    // Symbol 26 of 26, and 3 twice among three.
    assert_eq!(
        corrupt(26, &["10 00 01011"]),
        "simple code symbol past the alphabet"
    );
    assert_eq!(
        corrupt(26, &["10 01 11000 10000 11000"]),
        "simple code repeats a symbol"
    );
    // Code length codes of no length but 0, of 1 and 2, and of 2, 1, and 1.
    let unfilled = "code length code does not fill its space";
    assert_eq!(corrupt(26, &["00", &"00".repeat(18)]), unfilled);
    assert_eq!(corrupt(26, &["00 1110 110", &"00".repeat(16)]), unfilled);
    assert_eq!(corrupt(26, &["00 110 1110 1110"]), unfilled);
    // The lengths 3 four times and 17 (+1) over four symbols; 3, 1, and 1; 1
    // and 16 (+0); and, by a code length code of 0 alone, no length but 0.
    let unfilled = "code does not fill its space";
    assert_eq!(corrupt(4, &[LENGTH_CODE, "010 010 010 010"]), unfilled);
    assert_eq!(corrupt(4, &[LENGTH_CODE, "111 100"]), unfilled);
    assert_eq!(corrupt(26, &[LENGTH_CODE, "010 00 00"]), unfilled);
    assert_eq!(corrupt(26, &[LENGTH_CODE, "00 110 00"]), unfilled);
    assert_eq!(corrupt(26, &["11 00 1110", &"00".repeat(13)]), unfilled);
    // Over four symbols 3 and 16 (+1), and 17 (+2); over 26 two of 17 (+7).
    let past = "code length repeated past the alphabet";
    assert_eq!(corrupt(4, &[LENGTH_CODE, "010 110 10"]), past);
    assert_eq!(corrupt(4, &[LENGTH_CODE, "111 010"]), past);
    assert_eq!(corrupt(26, &[LENGTH_CODE, "111 111 111 111"]), past);
}

#[test]
fn skips_metadata() {
    let mut writer = Writer::default();
    // Window bits 16; not last; metadata of one length byte, 3 bytes.
    writer
        .bits(0, 1)
        .bits(0, 1)
        .bits(3, 2)
        .bits(0, 1)
        .bits(1, 2)
        .bits(2, 8);
    writer.whole_bytes(b"abc");
    // The last meta-block, empty.
    writer.bits(1, 1).bits(1, 1);
    assert_eq!(brotli(UNLIMITED, &writer.bytes, 16).unwrap(), b"");
    assert_eq!(
        brotli_in_pieces(UNLIMITED, &writer.bytes, 1, 16).unwrap(),
        b""
    );
}

#[test]
fn rejects_malformed_streams() {
    let corrupt = |input: &[u8]| match brotli(UNLIMITED, input, 1024) {
        Err(Error::Corrupt(reason)) => reason,
        other => panic!("{other:?}"),
    };
    // Window bits pattern 0010001.
    assert_eq!(corrupt(&[0x11]), "invalid window bits");
    // An empty last meta-block with a set padding bit.
    assert_eq!(brotli(UNLIMITED, &[0x06], 16).unwrap(), b"");
    assert_eq!(
        corrupt(&[0x0e]),
        "nonzero padding after the last meta-block"
    );
    let mut writer = Writer::default();
    writer.bits(0, 1).bits(0, 1).bits(1, 2).bits(5, 20);
    assert_eq!(
        corrupt(&writer.bytes),
        "meta-block length with a zero last nibble"
    );
    let mut writer = Writer::default();
    writer.bits(0, 1).bits(0, 1).bits(3, 2).bits(1, 1);
    assert_eq!(corrupt(&writer.bytes), "reserved meta-block bit set");
    let mut writer = block_header(1);
    writer
        .bits(1, 2)
        .bits(1, 2)
        .bits(u32::from(b'a'), 8)
        .bits(u32::from(b'a'), 8);
    assert_eq!(corrupt(&writer.bytes), "simple code repeats a symbol");
    // Insert-and-copy code 16, two literals, in a one-byte meta-block.
    let mut writer = block_header(1);
    writer.bits(1, 2).bits(0, 2).bits(u32::from(b'x'), 8);
    writer.bits(1, 2).bits(0, 2).bits(16, 10);
    writer.bits(1, 2).bits(0, 2).bits(0, 6);
    assert_eq!(
        corrupt(&writer.bytes),
        "more literals than the meta-block holds"
    );
    // A complex code whose code length code has lengths 1 and 2 only.
    let mut writer = block_header(1);
    writer.bits(0, 2).bits(0b0111, 4).bits(0b011, 3);
    for _ in 0..16 {
        writer.bits(0, 2);
    }
    assert_eq!(
        corrupt(&writer.bytes),
        "code length code does not fill its space"
    );
}

#[test]
fn stops_a_bomb_at_the_output_limit() {
    // The tool's output for 1 MiB of zeros.
    let zeros = hex("5fffff8f7f02201e0b0472ef1f00");
    assert_eq!(
        brotli(UNLIMITED, &zeros, 1 << 20).unwrap(),
        vec![0; 1 << 20]
    );
    let limits = Limits {
        output: 1 << 16,
        ..UNLIMITED
    };
    assert_eq!(brotli(limits, &zeros, 1 << 20), Err(Error::LimitExceeded));
    // Streaming keeps a window, which this limit forbids past 1 KiB.
    let limits = Limits {
        window: 1024,
        ..UNLIMITED
    };
    assert_eq!(
        brotli_in_pieces(limits, &zeros, 64, 4096),
        Err(Error::LimitExceeded)
    );
    assert_eq!(
        brotli_in_pieces(UNLIMITED, &zeros, 3, 4096).unwrap(),
        vec![0; 1 << 20]
    );
}

#[test]
fn reverses_the_move_to_front_transform() {
    // RFC 7932 section 7.3's function.
    let mut values = [0, 1, 1, 2, 0, 3];
    inverse_move_to_front(&mut values);
    assert_eq!(values, [0, 1, 0, 2, 2, 3]);
}

#[test]
fn computes_literal_contexts() {
    assert_eq!(literal_context(0, 0xff, 0), 0x3f);
    assert_eq!(literal_context(1, 0xff, 0), 0x3f);
    // UTF8: Lut0['e'] | Lut1[' '] and Signed: Lut2 of each byte.
    assert_eq!(literal_context(2, b'e', b' '), 56);
    assert_eq!(literal_context(2, b'e', b'T'), 58);
    assert_eq!(literal_context(3, 0x80, 0x7f), 4 << 3 | 3);
}
