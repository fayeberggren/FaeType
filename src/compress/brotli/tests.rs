use super::super::Limits;
use super::super::input::ENDS_EARLY;
use super::*;

/// Parses hex. O(n).
fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

/// Decodes `input`, a whole stream, into room for `capacity` bytes. O(n).
fn brotli(work: u64, input: &[u8], capacity: usize) -> Result<Vec<u8>, Error> {
    let mut output = vec![0; capacity];
    let length = from_brotli(input, &mut output, work)?;
    output.truncate(length.expect("the stream ends"));
    Ok(output)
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
    assert_eq!(brotli(u64::MAX, &hex("3f"), 16).unwrap(), b"");
    assert_eq!(brotli(u64::MAX, &hex(DICTIONARY_WORDS), 256).unwrap(), TEXT);
    // Quality 2 with a 1 KiB window.
    let small_window = hex(concat!(
        "a1e802000054555555ffa72b1f4e763bd9e1a266c66aa266a622662aaaa6a6360007634124268901eeb469b067219e96",
        "d6134bb1ae88f6e168f976d8cb822ac415fe81cdf6099e8c6ea829131669dd074341172a1e286f0a97a4f409",
    ));
    assert_eq!(brotli(u64::MAX, &small_window, 256).unwrap(), TEXT);
    // Quality 5 with a 16 MiB window over 200 patterned bytes.
    let pattern: Vec<u8> = (0..200u32).map(|i| (i * 37 + i / 7) as u8).collect();
    let large_window = hex(concat!(
        "8f638000254a6f94b9de04294e7398bde2082d52779cc1e60c31567ba0c5ea10355a7fa4c9ee14395e83a8cdf2183d628",
        "7acd1f61c41668bb0d5fa20456a8fb4d9fe24496e93b8dd02284d7297bce1062c51769bc0e50a30557a9fc4e90e34597",
        "ea3c8ed12385d82a7ccf1163c6186abd0f51a40658aafd4f91e44698eb3d8fd22486d92b7dc01264c7196bbe0052a507",
        "59abfe4092e54799ec3e80d32587da2c7ec11365c81a6cbf0153a6085aacff4193e6489aed3f81d42688db2d7fc21466",
        "c91b6db00254a7095badf03",
    ));
    assert_eq!(brotli(u64::MAX, &large_window, 256).unwrap(), pattern);
    // Incompressible bytes go in an uncompressed meta-block.
    let random = hex(concat!(
        "cbfd03f04045cd8d5aaabff3394f3a7fdb29fb715089849af23c100d9cb7e3c2a914b2e460f892c29b61a3166140",
        "58a76dc34b7281867858f27c5ee8f5fe657a",
    ));
    let mut uncompressed = hex("21fc0004");
    uncompressed.extend_from_slice(&random);
    uncompressed.push(0x03);
    assert_eq!(brotli(u64::MAX, &uncompressed, 256).unwrap(), random);
}

#[test]
fn fills_an_output_of_any_length() {
    for (stream, text) in [
        (hex(DICTIONARY_WORDS), TEXT.to_vec()),
        // The tool's output for 1 MiB of zeros.
        (hex("5fffff8f7f02201e0b0472ef1f00"), vec![0; 1 << 20]),
    ] {
        for room in (0..100).chain([text.len(), text.len() + 1]) {
            let mut output = vec![1; room];
            let length = from_brotli(&stream, &mut output, u64::MAX).unwrap();
            assert_eq!(length, (room >= text.len()).then_some(text.len()));
            let expected = &text[..room.min(text.len())];
            assert!(output[..expected.len()] == *expected, "{room}");
        }
    }
}

#[test]
fn rejects_a_stream_cut_off_anywhere() {
    let stream = hex(DICTIONARY_WORDS);
    for cut in 0..stream.len() {
        let result = from_brotli(&stream[..cut], &mut [0; 256], u64::MAX);
        assert!(result.is_err(), "cut off at {cut}: {result:?}");
    }
    let result = from_brotli(&[], &mut [0; 256], u64::MAX);
    assert_eq!(result, Err(ENDS_EARLY));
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
    assert_eq!(brotli(u64::MAX, &writer.bytes, 16).unwrap(), b"x");
}

/// Whether `stream` decodes to `expected` for `work` units and no less. O(n).
fn assert_work(stream: &[u8], expected: &[u8], work: u64) {
    assert_eq!(brotli(work, stream, 16).unwrap(), expected);
    assert_eq!(brotli(work - 1, stream, 16), Err(Error::LimitExceeded));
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
    assert_work(&writer.bytes, b"y", CODES + (64 + 256) + map + 4);
}

#[test]
fn limits_the_work_of_symbols_of_no_bits() {
    // Of five literals and a copy of two from four back, two commands fill
    // twelve bytes, the second without its copy.
    let stream = |literals: &[u8], commands: &[u32]| {
        let mut writer = block_header(12);
        writer.bits(1, 2).bits(literals.len() as u32 - 1, 2);
        for &literal in literals {
            writer.bits(literal.into(), 8);
        }
        writer.bits(1, 2).bits(commands.len() as u32 - 1, 2);
        for &command in commands {
            writer.bits(command, 10);
        }
        writer.bits(1, 2).bits(0, 2).bits(0, 6);
        writer
    };
    // Four literals count as one unit, a command as four.
    let writer = stream(b"x", &[40]);
    assert_work(&writer.bytes, &[b'x'; 12], CODES + 2 * 4 + 10 / 4);
    // The bits that literals are read from pay for as many symbols, and those
    // of commands too for the rest.
    let mut writer = stream(b"xy", &[40]);
    writer.bits(0, 10);
    assert_work(&writer.bytes, &[b'x'; 12], CODES + 2 * 4);
    let mut writer = stream(b"xy", &[40, 41]);
    writer.bits(0, 12);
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
    let work = Limits::font(writer.bytes.len()).work;
    let output = brotli(work, &writer.bytes, length as usize).unwrap();
    assert!(output == vec![b'x'; length as usize]);
}

/// The code lengths of the prefix code over `alphabet` that `write` writes,
/// read after 0 to 7 other bits, each of which must give the same and take
/// the code's own bits. O(n) for n bits.
fn prefix_code(alphabet: usize, write: impl Fn(&mut Writer)) -> Result<Vec<u8>, Error> {
    let read = |before: u32| {
        const AFTER: u32 = 0b1010_0110;
        let mut writer = Writer::default();
        write(writer.bits(0, before));
        writer.bits(AFTER, 8);
        let stream = Stream::new(&writer.bytes);
        let mut decoder = Decoder {
            input: Reader::new(&stream)?,
            work: u64::MAX,
            window: 0,
            recent: Recent::FIRST,
            symbols: Symbols::new(),
        };
        decoder.input.take(before as usize)?;
        let mut tables = Tables::new(3);
        tables.used = 3;
        let start = decoder.code(&mut tables, alphabet)?;
        assert_eq!(start, 3, "it follows the tables there are");
        assert_eq!(decoder.input.take(8), Ok(AFTER as usize), "bits taken");
        let mut lengths = vec![0; alphabet];
        for entry in &tables.entries[start..tables.used] {
            if entry & LINK == 0 {
                lengths[usize::from(entry >> 6)] = *entry as u8 & 15;
            }
        }
        Ok(lengths)
    };
    let first = read(0);
    for before in 1..8 {
        assert_eq!(read(before), first, "after {before} bits");
    }
    first
}

/// Section 3.5's code length code with the lengths 2 for symbol 1 and 3 for
/// 3, 4, 6, 7, 16, and 17: 1 is 00, 3 010, 4 011, 6 100, 7 101, 16 110, and
/// 17 111.
const LENGTH_CODE: &str = "00 110 00 01 01 00 00 01 01 01 01";

#[test]
fn reads_prefix_codes() {
    // Section 3.5's example, 7, 16 (+3), 16 (+2), is 22 lengths of 7, which
    // here end the code; before them, 17 (+0), 17 (+1) is 12 lengths of 0.
    let lengths = prefix_code(704, |writer| {
        let lengths = "111 000 111 100 00 010 010 011 100 101 110 11 110 01";
        writer.text(LENGTH_CODE).text(lengths);
    });
    let mut expected = [&[0; 12][..], &[1, 3, 3, 4, 6], &[7; 22]].concat();
    expected.resize(704, 0);
    assert_eq!(lengths, Ok(expected));
    // A 17 parts the runs of the codes 16 around it, which both repeat 4.
    let lengths = prefix_code(26, |writer| {
        let lengths = "011 110 00 111 000 110 00 00 100 110 00";
        writer.text(LENGTH_CODE).text(lengths);
    });
    let mut expected = vec![4, 4, 4, 4, 0, 0, 0, 4, 4, 4, 1, 6, 6, 6, 6];
    expected.resize(26, 0);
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
    assert_eq!(brotli(u64::MAX, &writer.bytes, 16).unwrap(), b"");
}

#[test]
fn rejects_malformed_streams() {
    let corrupt = |input: &[u8]| match brotli(u64::MAX, input, 1024) {
        Err(Error::Corrupt(reason)) => reason,
        other => panic!("{other:?}"),
    };
    // Window bits pattern 0010001.
    assert_eq!(corrupt(&[0x11]), "invalid window bits");
    // An empty last meta-block with a set padding bit.
    assert_eq!(brotli(u64::MAX, &[0x06], 16).unwrap(), b"");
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
fn reverses_the_move_to_front_transform() {
    // RFC 7932 section 7.3's function.
    let mut values = [0, 1, 1, 2, 0, 3];
    inverse_move_to_front(&mut values);
    assert_eq!(values, [0, 1, 0, 2, 2, 3]);
}

#[test]
fn computes_literal_contexts() {
    let context = |mode: usize, p1, p2| literal_context(&CONTEXTS[mode], p1, p2);
    assert_eq!(context(0, 0xff, 0), 0x3f);
    assert_eq!(context(1, 0xff, 0), 0x3f);
    // UTF8: Lut0['e'] | Lut1[' '] and Signed: Lut2 of each byte.
    assert_eq!(context(2, b'e', b' '), 56);
    assert_eq!(context(2, b'e', b'T'), 58);
    assert_eq!(context(3, 0x80, 0x7f), 4 << 3 | 3);
}

#[test]
fn decodes_a_51_bit_command_in_the_fast_loop() {
    // Command 160 (4 literals, copy 2, explicit distance) has a 1-bit code (0),
    // and command 687 (insert 2.114 + 12 bits, copy 2.118 + 24 bits, explicit
    // distance) has a 15-bit code (all ones): 51 bits in all.
    let cl_code = |symbol: usize| {
        let rank = if symbol == 17 { 15u8 } else { symbol as u8 - 1 };
        u32::from(rank.reverse_bits() >> 4)
    };
    for pad in 1..=64u32 {
        let total = 6 * pad + 2114 + 2118 + 6 * 3000;
        let mut writer = Writer::default();
        // Window bits 16; not last, four nibbles of MLEN − 1, compressed.
        writer
            .bits(0, 1)
            .bits(0, 1)
            .bits(0, 2)
            .bits(total - 1, 16)
            .bits(0, 1);
        writer.bits(0, 3).bits(0, 6).bits(0, 2).bits(0, 2);
        // Literal code: single symbol 'a' (0 bits).
        writer.bits(1, 2).bits(0, 2).bits(u32::from(b'a'), 8);
        // Complex command code: code-length symbols 1..=15 and 17 each have
        // length 4 (code 0b01 in the fixed table), 0 and 16 have length 0.
        writer.bits(0, 2);
        for &symbol in &CODE_LENGTH_ORDER {
            writer.bits(if symbol == 0 || symbol == 16 { 0 } else { 1 }, 2);
        }
        // 160 zeros (17+1 -> 4, 17+2 -> 21, 17+5 -> 160), then lengths 1..=15
        // for 160..=174 (command 160 is 4 literals, copy 2, explicit distance),
        // then 512 zeros (17+6 -> 9, 17+6 -> 65, 17+5 -> 512), then length 15
        // for command 687.
        for extra in [1, 2, 5] {
            writer.bits(cl_code(17), 4).bits(extra, 3);
        }
        for length in 1..=15 {
            writer.bits(cl_code(length), 4);
        }
        for extra in [6, 6, 5] {
            writer.bits(cl_code(17), 4).bits(extra, 3);
        }
        writer.bits(cl_code(15), 4);
        // Distance code: single symbol 0 (last distance 4, 0 bits).
        writer.bits(1, 2).bits(0, 2).bits(0, 6);
        // `pad` 1-bit commands shift the bit buffer to every remaining count.
        for _ in 0..pad {
            writer.bits(0, 1);
        }
        // Command 687: 15-bit code, 12-bit insert extra (0), 24-bit copy extra (0).
        writer.bits(0x7fff, 15).bits(0, 12).bits(0, 24);
        // 3.000 more 1-bit commands to finish the meta-block.
        for _ in 0..3000 {
            writer.bits(0, 1);
        }
        // Trailing metadata of 32 bytes, then an empty last meta-block.
        writer
            .bits(0, 1)
            .bits(3, 2)
            .bits(0, 1)
            .bits(1, 2)
            .bits(31, 8);
        writer.whole_bytes(&[0; 32]);
        writer.bits(1, 1).bits(1, 1);
        let decoded = brotli(u64::MAX, &writer.bytes, total as usize + 64).unwrap();
        assert_eq!(decoded.len(), total as usize, "pad {pad}");
        assert!(decoded.iter().all(|&b| b == b'a'), "pad {pad}");
    }
}
