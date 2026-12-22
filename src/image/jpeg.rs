//! JPEG (ITU-T T.81): baseline, extended sequential, and progressive
//! 8-bit Huffman-coded images with restart markers and one, three, or four
//! components, decoded to the bit as the program `djpeg -dct int` decodes
//! them, within the bound `idct` states, except as stated below.
//!
//! Sampling factors run from 1 to 4, and each component's ratio to the
//! largest must be whole; `upsample` brings them to full resolution. Three
//! components are YCbCr with a JFIF marker, else as an Adobe marker's
//! transform says, else RGB when the component IDs are `R`, `G`, `B`, else
//! YCbCr; four are CMYK, or YCCK by an Adobe marker's transform 2, with
//! stored CMYK inverted under an Adobe marker, so R = C·K / 255, and not
//! otherwise, where djpeg inverts every CMYK image. A progressive image
//! whose scans leave coefficients unrefined decodes without the smoothing
//! across blocks djpeg then applies. Arithmetic coding, lossless and
//! hierarchical processes, and 12-bit precision are unsupported. A
//! progressive image's coefficients may take at most 64 MiB, and an image
//! at most 500 scans, coding at most 48 blocks in all for each 64 of its
//! pixels padded to whole MCUs; an image past either fails before it
//! decodes, as does a sequential one with a scan after a first that names
//! every component. A segment's entropy-coded data that ends before its
//! last block fails the image, as do a missing restart marker and a file
//! cut off before its end-of-image marker.

mod entropy;
mod idct;
mod upsample;

#[cfg(test)]
mod tests;

use entropy::{Band, BitReader, Block, DEFAULT_AC, DEFAULT_DC, Table, ZIGZAG};
use upsample::{Plane, upsample_row};

use super::{Error, Form, Size, Work, check_size};

/// The most progressive coefficient memory, at two bytes per sample. Each
/// block's mask adds a 16th.
const MAX_COEFFICIENT_BYTES: usize = 64 << 20;

/// The most scans an image may have.
const MAX_SCANS: usize = 500;

/// The most blocks an image's scans may code together for each 64 of its
/// pixels padded to whole MCUs, so its decoding work stays within a few
/// times its pixels: 48, each block of four full-resolution components
/// coded 12 times, twice the 6 of `cjpeg -progressive` for four components,
/// the most of any encoder measured.
const MAX_BLOCKS_PER_64_PIXELS: u64 = 48;

/// The [`Work`] of each pixel, padded to whole MCUs, and of each block a
/// scan codes. Of the blocks measured, a sequential scan's, decoded and
/// transformed, retires 278 instructions with the 2 bits of a lone DC
/// coefficient to 5.285 with the 127 of all 64, and a progressive
/// refinement scan's 168 to 1.311. With the bits that code it, which
/// [`read_work`](super::read_work) counts at 4 units a byte, none takes
/// more than about 60 instructions a unit: 5.285 over 24 + 4 × 127/8.
const PIXEL_WORK: u64 = 2;
const BLOCK_WORK: u64 = 24;

/// The most blocks one MCU of an interleaved scan may hold (T.81, B.2.3).
const MAX_MCU_BLOCKS: usize = 10;

struct Component {
    id: u8,
    horizontal: usize,
    vertical: usize,
    quant: usize,
    /// Blocks across and down, padded to whole MCUs.
    blocks_wide: usize,
    blocks_high: usize,
    /// Blocks a non-interleaved scan covers.
    coded_wide: usize,
    coded_high: usize,
    /// Real samples across and down.
    width: usize,
    height: usize,
    /// Decoded samples, `8 × blocks_wide` per row.
    samples: Vec<u8>,
    /// A progressive image's blocks.
    blocks: Vec<Block>,
    /// The quantization table, in rows, as it was at the component's first
    /// scan.
    quant_table: Option<[u16; 64]>,
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    components: Vec<Component>,
    max_horizontal: usize,
    max_vertical: usize,
    mcus_wide: usize,
    mcus_high: usize,
}

/// The color the components hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorSpace {
    Gray,
    YCbCr,
    Rgb,
    /// CMYK stored inverted, as Adobe writes it, or not.
    Cmyk {
        inverted: bool,
    },
    Ycck,
}

/// A segment's body: its length field counts itself.
fn segment(data: &[u8], at: usize) -> Result<&[u8], Error> {
    let length = data
        .get(at..at + 2)
        .ok_or(Error::Corrupt("truncated segment"))?;
    let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
    if length < 2 {
        return Err(Error::Corrupt("invalid segment length"));
    }
    data.get(at + 2..at + length)
        .ok_or(Error::Corrupt("truncated segment"))
}

/// The image's size, from its frame header. O(bytes before the frame).
pub fn size(data: &[u8]) -> Result<Size, Error> {
    if !data.starts_with(&[0xff, 0xd8]) {
        return Err(Error::Corrupt("not a JPEG file"));
    }
    let mut reader = BitReader::new(data, 2);
    loop {
        let Some(marker) = reader.next_marker() else {
            return Err(Error::Corrupt("no frame header"));
        };
        let at = reader.position();
        match marker {
            0xd8 | 0x01 | 0xd0..=0xd7 => {}
            0xd9 | 0xda => return Err(Error::Corrupt("no frame header")),
            _ => {
                let body = segment(data, at)?;
                if starts_frame(marker) {
                    return Ok(parse_frame(marker, body)?.size());
                }
                reader = BitReader::new(data, at + 2 + body.len());
            }
        }
    }
}

/// What decoding `data` fills and passes over, counted from its markers
/// without decoding it, in the first frame header that parses, 0 and 0
/// when none does: its pixels padded to whole MCUs, which every
/// component's blocks cover; and the blocks its scans code, each scan's as
/// [`decode`] walks them, a superset of those it accepts. Fails when
/// [`Scans::add`] refuses a scan. O(bytes).
fn extent(data: &[u8]) -> Result<(u64, u64), Error> {
    let mut reader = BitReader::new(data, 2);
    let mut frame: Option<Frame> = None;
    let mut scans = Scans::default();
    while let Some(marker) = reader.next_marker() {
        let at = reader.position();
        match marker {
            0xd9 => break,
            0xd8 | 0x01 | 0xd0..=0xd7 => continue,
            _ => {}
        }
        let Ok(body) = segment(data, at) else {
            break;
        };
        if marker == 0xda {
            if let Some(frame) = &frame {
                scans.add(frame, body)?;
            }
        } else if frame.is_none() && starts_frame(marker) {
            frame = parse_frame(marker, body).ok();
        }
        reader = BitReader::new(data, at + 2 + body.len());
    }
    Ok((frame.map_or(0, |frame| frame.padded()), scans.blocks))
}

/// The scans of a frame passed so far.
#[derive(Default)]
struct Scans {
    count: usize,
    /// The blocks they code.
    blocks: u64,
    /// Whether the frame is sequential and its first scan names as many
    /// components as it has, which ends the image.
    complete: bool,
}

impl Scans {
    /// Counts the next scan of `frame`, whose header is `body`. Fails when
    /// the scans before it complete the image, as djpeg does: a sequential
    /// image has further scans only after a first that names fewer
    /// components than the frame, while a progressive one always may. Fails
    /// too when it passes [`MAX_SCANS`], or codes blocks past
    /// [`MAX_BLOCKS_PER_64_PIXELS`]. O(c × d) for the c components the scan
    /// names and d of the frame's.
    fn add(&mut self, frame: &Frame, body: &[u8]) -> Result<(), Error> {
        if self.complete {
            return Err(Error::Corrupt("scan after a complete sequential image"));
        }
        self.count += 1;
        self.blocks = self.blocks.saturating_add(scan_blocks(frame, body));
        let most = frame.padded().saturating_mul(MAX_BLOCKS_PER_64_PIXELS);
        if self.count > MAX_SCANS || self.blocks.saturating_mul(64) > most {
            return Err(Error::LimitExceeded);
        }
        let named = usize::from(body.first().copied().unwrap_or(0));
        self.complete = self.count == 1 && !frame.progressive && named >= frame.components.len();
        Ok(())
    }
}

/// The blocks a scan whose header is `body` codes in `frame`, as
/// [`decode_scan`] walks them, at least as many as it decodes: those of
/// every whole MCU of an interleaved scan, else those of its component's
/// own extent. A header with an invalid component count or length, or
/// naming no component of the frame, counts 0; one that `decode_scan`
/// refuses for another reason (a duplicate or unknown component beside
/// known ones, more than 10 blocks an MCU, an invalid progression or table
/// slot) still counts the blocks of each known component it names.
/// O(c × d) for the c components the scan names and d of the frame's.
fn scan_blocks(frame: &Frame, body: &[u8]) -> u64 {
    let count = usize::from(body.first().copied().unwrap_or(0));
    if !(1..=4).contains(&count) || body.len() != 4 + 2 * count {
        return 0;
    }
    let members = body[1..1 + 2 * count]
        .chunks_exact(2)
        .filter_map(|fields| frame.components.iter().find(|c| c.id == fields[0]));
    let blocks: usize = if count > 1 {
        let per_mcu: usize = members.map(|c| c.horizontal * c.vertical).sum();
        per_mcu * frame.mcus_wide * frame.mcus_high
    } else {
        members.map(|c| c.coded_wide * c.coded_high).sum()
    };
    blocks as u64
}

/// Whether `marker` starts a frame: SOF0 to SOF15, which leave out DHT,
/// JPG, and DAC. O(1).
fn starts_frame(marker: u8) -> bool {
    matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc)
}

impl Frame {
    fn size(&self) -> Size {
        Size {
            width: self.width as u32,
            height: self.height as u32,
        }
    }

    /// Its pixels padded to whole MCUs. O(1).
    fn padded(&self) -> u64 {
        let wide = self.mcus_wide * 8 * self.max_horizontal;
        let high = self.mcus_high * 8 * self.max_vertical;
        wide as u64 * high as u64
    }
}

/// Parses a start-of-frame segment. O(components).
fn parse_frame(marker: u8, body: &[u8]) -> Result<Frame, Error> {
    let progressive = match marker {
        0xc0 | 0xc1 => false,
        0xc2 => true,
        0xc3 | 0xc7 | 0xcb | 0xcf => return Err(Error::Unsupported("lossless JPEG")),
        0xc5 | 0xc6 | 0xcd | 0xce => return Err(Error::Unsupported("hierarchical JPEG")),
        _ => return Err(Error::Unsupported("arithmetic coding")),
    };
    if body.len() < 6 {
        return Err(Error::Corrupt("truncated frame header"));
    }
    if body[0] != 8 {
        return Err(Error::Unsupported("precision other than 8 bits"));
    }
    let height = usize::from(u16::from_be_bytes([body[1], body[2]]));
    let width = usize::from(u16::from_be_bytes([body[3], body[4]]));
    if height == 0 {
        return Err(Error::Unsupported("height defined by a DNL marker"));
    }
    check_size(width as u32, height as u32)?;
    let count = usize::from(body[5]);
    if !matches!(count, 1 | 3 | 4) {
        return Err(Error::Unsupported("component count other than 1, 3, or 4"));
    }
    if body.len() < 6 + 3 * count {
        return Err(Error::Corrupt("truncated frame header"));
    }
    let mut components = Vec::with_capacity(count);
    for fields in body[6..6 + 3 * count].chunks_exact(3) {
        let (horizontal, vertical) = (usize::from(fields[1] >> 4), usize::from(fields[1] & 15));
        if !(1..=4).contains(&horizontal) || !(1..=4).contains(&vertical) || fields[2] > 3 {
            return Err(Error::Corrupt("invalid component"));
        }
        components.push(Component {
            id: fields[0],
            horizontal,
            vertical,
            quant: usize::from(fields[2]),
            blocks_wide: 0,
            blocks_high: 0,
            coded_wide: 0,
            coded_high: 0,
            width: 0,
            height: 0,
            samples: Vec::new(),
            blocks: Vec::new(),
            quant_table: None,
        });
    }
    let max_horizontal = components.iter().map(|c| c.horizontal).max().unwrap();
    let max_vertical = components.iter().map(|c| c.vertical).max().unwrap();
    if components
        .iter()
        .any(|c| max_horizontal % c.horizontal != 0 || max_vertical % c.vertical != 0)
    {
        return Err(Error::Unsupported("fractional sampling ratio"));
    }
    let mcus_wide = width.div_ceil(8 * max_horizontal);
    let mcus_high = height.div_ceil(8 * max_vertical);
    for component in &mut components {
        component.blocks_wide = mcus_wide * component.horizontal;
        component.blocks_high = mcus_high * component.vertical;
        component.width = (width * component.horizontal).div_ceil(max_horizontal);
        component.height = (height * component.vertical).div_ceil(max_vertical);
        component.coded_wide = component.width.div_ceil(8);
        component.coded_high = component.height.div_ceil(8);
    }
    Ok(Frame {
        width,
        height,
        progressive,
        components,
        max_horizontal,
        max_vertical,
        mcus_wide,
        mcus_high,
    })
}

/// What the markers before and between scans define.
struct Tables {
    quant: [Option<[u16; 64]>; 4],
    dc: [Option<Table>; 4],
    ac: [Option<Table>; 4],
    restart_interval: usize,
    jfif: bool,
    adobe_transform: Option<u8>,
}

/// Decodes the image into `output`, at least [`Size::bytes`] long, and
/// returns its size. JPEG has no alpha, so both forms are the same. An
/// image whose scans number over 500 or code over 48 blocks for every 64
/// padded pixels fails with [`Error::LimitExceeded`] before it decodes, and
/// a sequential one with a scan after a first that names every component
/// with [`Error::Corrupt`], as `extent` finds, and each scan is checked
/// again before it decodes. So does one fail whose padded pixels and coded
/// blocks take more than `work` has left, which it charges for them, beyond
/// [`read_work`](super::read_work). O(compressed bytes + padded pixels),
/// its scans coding at most 3 blocks for every 4 padded pixels.
pub fn decode(data: &[u8], _form: Form, work: &mut Work, output: &mut [u8]) -> Result<Size, Error> {
    if !data.starts_with(&[0xff, 0xd8]) {
        return Err(Error::Corrupt("not a JPEG file"));
    }
    let (padded, coded) = extent(data)?;
    work.charge(PIXEL_WORK * padded + BLOCK_WORK * coded)?;
    let mut tables = Tables {
        quant: [None; 4],
        dc: [None, None, None, None],
        ac: [None, None, None, None],
        restart_interval: 0,
        jfif: false,
        adobe_transform: None,
    };
    let mut frame: Option<Frame> = None;
    let mut scans = Scans::default();
    let mut reader = BitReader::new(data, 2);
    let mut ended = false;
    while let Some(marker) = reader.next_marker() {
        let at = reader.position();
        match marker {
            0xd9 => {
                ended = true;
                break;
            }
            0xd8 | 0x01 | 0xd0..=0xd7 => continue,
            _ => {}
        }
        let body = segment(data, at)?;
        let next = at + 2 + body.len();
        match marker {
            0xc4 => define_huffman_tables(&mut tables, body)?,
            0xdb => define_quantization_tables(&mut tables, body)?,
            0xdd => {
                if body.len() != 2 {
                    return Err(Error::Corrupt("invalid DRI"));
                }
                tables.restart_interval = usize::from(u16::from_be_bytes([body[0], body[1]]));
            }
            // A JFIF marker holds at least 14 bytes (JFIF 1.02).
            0xe0 => tables.jfif |= body.len() >= 14 && body.starts_with(b"JFIF\0"),
            0xee if body.len() >= 12 && body.starts_with(b"Adobe") => {
                tables.adobe_transform = Some(body[11])
            }
            0xc0..=0xcf if marker != 0xc8 && marker != 0xcc => {
                if frame.is_some() {
                    return Err(Error::Corrupt("second frame header"));
                }
                let mut parsed = parse_frame(marker, body)?;
                allocate(&mut parsed)?;
                frame = Some(parsed);
            }
            0xcc => return Err(Error::Unsupported("arithmetic coding")),
            0xda => {
                let Some(frame) = frame.as_mut() else {
                    return Err(Error::Corrupt("scan before the frame"));
                };
                scans.add(frame, body)?;
                reader = BitReader::new(data, next);
                decode_scan(frame, &mut tables, body, &mut reader)?;
                continue;
            }
            // A DNL marker after a frame with a height is skipped, as
            // djpeg skips it.
            0xdc | 0xe0..=0xef | 0xfe => {}
            _ => return Err(Error::Corrupt("unknown marker")),
        }
        reader = BitReader::new(data, next);
    }
    let Some(mut frame) = frame else {
        return Err(Error::Corrupt("no frame header"));
    };
    if scans.count == 0 {
        return Err(Error::Corrupt("no scan"));
    }
    if !ended {
        return Err(Error::Corrupt("no end-of-image marker"));
    }
    let size = frame.size();
    assert!(output.len() >= size.bytes(), "the output holds the image");
    if frame.progressive {
        for component in &mut frame.components {
            transform_blocks(component);
        }
    }
    let color = color_space(&frame, &tables);
    write_pixels(&frame, color, &mut output[..size.bytes()]);
    Ok(size)
}

/// Allocates each component's samples, at 128, the value of an all-zero
/// block, and a progressive image's coefficients, within their limit.
/// O(samples).
fn allocate(frame: &mut Frame) -> Result<(), Error> {
    if frame.progressive {
        let coefficients: usize = frame
            .components
            .iter()
            .map(|c| 64 * c.blocks_wide * c.blocks_high)
            .sum();
        if 2 * coefficients > MAX_COEFFICIENT_BYTES {
            return Err(Error::LimitExceeded);
        }
    }
    for component in &mut frame.components {
        component.samples = vec![128; 64 * component.blocks_wide * component.blocks_high];
        if frame.progressive {
            component.blocks =
                vec![Block::default(); component.blocks_wide * component.blocks_high];
        }
    }
    Ok(())
}

/// Reads a DHT segment's tables. O(segment).
fn define_huffman_tables(tables: &mut Tables, mut body: &[u8]) -> Result<(), Error> {
    while !body.is_empty() {
        if body.len() < 17 {
            return Err(Error::Corrupt("truncated DHT"));
        }
        let (class, slot) = (body[0] >> 4, usize::from(body[0] & 15));
        if class > 1 || slot > 3 {
            return Err(Error::Corrupt("invalid DHT"));
        }
        let counts: [u8; 16] = body[1..17].try_into().unwrap();
        let total = counts.iter().map(|&n| usize::from(n)).sum::<usize>();
        let symbols = body
            .get(17..17 + total)
            .ok_or(Error::Corrupt("truncated DHT"))?;
        let table = Table::new(&counts, symbols, class == 0)?;
        if class == 0 {
            tables.dc[slot] = Some(table);
        } else {
            tables.ac[slot] = Some(table);
        }
        body = &body[17 + total..];
    }
    Ok(())
}

/// Reads a DQT segment's tables, 8- or 16-bit.
/// O(segment).
fn define_quantization_tables(tables: &mut Tables, mut body: &[u8]) -> Result<(), Error> {
    while !body.is_empty() {
        let (precision, slot) = (body[0] >> 4, usize::from(body[0] & 15));
        let width = if precision == 0 { 1 } else { 2 };
        if precision > 1 || slot > 3 || body.len() < 1 + 64 * width {
            return Err(Error::Corrupt("invalid DQT"));
        }
        let mut table = [0; 64];
        for (k, &at) in ZIGZAG.iter().enumerate() {
            table[usize::from(at)] = if width == 1 {
                u16::from(body[1 + k])
            } else {
                u16::from_be_bytes([body[1 + 2 * k], body[2 + 2 * k]])
            };
        }
        tables.quant[slot] = Some(table);
        body = &body[1 + 64 * width..];
    }
    Ok(())
}

/// A scan's component, by index into the frame, and its table slots.
struct ScanComponent {
    index: usize,
    dc: usize,
    ac: usize,
}

/// Reads a scan header and decodes its entropy-coded data, leaving the
/// reader past it. O(segment + blocks in the scan × band).
fn decode_scan(
    frame: &mut Frame,
    tables: &mut Tables,
    body: &[u8],
    reader: &mut BitReader,
) -> Result<(), Error> {
    let count = usize::from(
        *body
            .first()
            .ok_or(Error::Corrupt("truncated scan header"))?,
    );
    if !(1..=4).contains(&count) || body.len() != 4 + 2 * count {
        return Err(Error::Corrupt("invalid scan header"));
    }
    let mut members: Vec<ScanComponent> = Vec::with_capacity(count);
    for fields in body[1..1 + 2 * count].chunks_exact(2) {
        let index = frame
            .components
            .iter()
            .position(|component| component.id == fields[0])
            .ok_or(Error::Corrupt("scan names no frame component"))?;
        if members.iter().any(|member| member.index == index) {
            return Err(Error::Corrupt("scan names a component twice"));
        }
        let (dc, ac) = (usize::from(fields[1] >> 4), usize::from(fields[1] & 15));
        if dc > 3 || ac > 3 {
            return Err(Error::Corrupt("invalid scan header"));
        }
        members.push(ScanComponent { index, dc, ac });
    }
    let parameters = &body[1 + 2 * count..];
    let band = Band {
        start: usize::from(parameters[0]),
        end: usize::from(parameters[1]),
        high: u32::from(parameters[2] >> 4),
        low: u32::from(parameters[2] & 15),
    };
    let sequential = !frame.progressive;
    if !sequential {
        // T.81, G.1.1.1: DC has scans of its own, AC one component a scan,
        // and a refinement adds one bit.
        let dc_band = band.start == 0;
        let bad_band = if dc_band {
            band.end != 0
        } else {
            band.start > band.end || band.end > 63 || count != 1
        };
        if bad_band || (band.high != 0 && band.low + 1 != band.high) || band.low > 13 {
            return Err(Error::Corrupt("invalid progression"));
        }
    }
    let interleaved = count > 1;
    if interleaved {
        let blocks: usize = members
            .iter()
            .map(|m| frame.components[m.index].horizontal * frame.components[m.index].vertical)
            .sum();
        if blocks > MAX_MCU_BLOCKS {
            return Err(Error::Corrupt("too many blocks in an MCU"));
        }
    }
    if sequential {
        // Slots 0 and 1 left empty hold T.81's tables, which Motion JPEG
        // frames leave out.
        for slot in 0..2 {
            if tables.dc[slot].is_none() {
                let (counts, symbols) = DEFAULT_DC[slot];
                tables.dc[slot] = Some(Table::new(&counts, symbols, true)?);
            }
            if tables.ac[slot].is_none() {
                let (counts, symbols) = DEFAULT_AC[slot];
                tables.ac[slot] = Some(Table::new(&counts, symbols, false)?);
            }
        }
    }
    let missing = Error::Corrupt("missing Huffman table");
    let needs_dc = sequential || (band.start == 0 && band.high == 0);
    let needs_ac = sequential || band.start > 0;
    let mut codes = Vec::with_capacity(count);
    for member in &members {
        let dc = if needs_dc {
            Some(tables.dc[member.dc].as_ref().ok_or(missing)?)
        } else {
            None
        };
        let ac = if needs_ac {
            Some(tables.ac[member.ac].as_ref().ok_or(missing)?)
        } else {
            None
        };
        // A component keeps the quantization table of its first scan.
        let component = &mut frame.components[member.index];
        if component.quant_table.is_none() {
            component.quant_table = Some(
                tables.quant[component.quant]
                    .ok_or(Error::Corrupt("missing quantization table"))?,
            );
        }
        codes.push((dc, ac));
    }

    let (mcus_wide, mcus_high) = if interleaved {
        (frame.mcus_wide, frame.mcus_high)
    } else {
        let component = &frame.components[members[0].index];
        (component.coded_wide, component.coded_high)
    };
    let mut predictions = [0i32; 4];
    let mut end_run = 0;
    let mut next_restart = 0;
    for mcu in 0..mcus_wide * mcus_high {
        if tables.restart_interval > 0 && mcu > 0 && mcu % tables.restart_interval == 0 {
            if reader.next_marker() != Some(0xd0 + next_restart) {
                return Err(Error::Corrupt("missing restart marker"));
            }
            next_restart = (next_restart + 1) % 8;
            predictions = [0; 4];
            end_run = 0;
        }
        let (mcu_x, mcu_y) = (mcu % mcus_wide, mcu / mcus_wide);
        for (i, member) in members.iter().enumerate() {
            let component = &mut frame.components[member.index];
            let (wide, high) = if interleaved {
                (component.horizontal, component.vertical)
            } else {
                (1, 1)
            };
            for v in 0..high {
                for h in 0..wide {
                    let (x, y) = (mcu_x * wide + h, mcu_y * high + v);
                    let (dc, ac) = codes[i];
                    if sequential {
                        let mut block = Block::default();
                        entropy::decode_block(
                            reader,
                            dc.unwrap(),
                            ac.unwrap(),
                            &mut predictions[i],
                            &mut block,
                        )?;
                        let stride = 8 * component.blocks_wide;
                        let quant = component.quant_table.as_ref().unwrap();
                        idct::idct(
                            &block,
                            quant,
                            &mut component.samples[8 * (y * stride + x)..],
                            stride,
                        );
                        continue;
                    }
                    let block = &mut component.blocks[y * component.blocks_wide + x];
                    if band.start == 0 {
                        entropy::decode_dc(reader, dc, band, &mut predictions[i], block)?;
                    } else if band.high == 0 {
                        entropy::decode_ac_first(reader, ac.unwrap(), band, &mut end_run, block)?;
                    } else {
                        entropy::decode_ac_refine(reader, ac.unwrap(), band, &mut end_run, block)?;
                    }
                }
            }
        }
        reader.check()?;
    }
    Ok(())
}

/// Transforms a progressive component's coefficients into samples.
/// O(blocks).
fn transform_blocks(component: &mut Component) {
    let quant = component.quant_table.unwrap_or([0; 64]);
    let stride = 8 * component.blocks_wide;
    for y in 0..component.blocks_high {
        for x in 0..component.blocks_wide {
            idct::idct(
                &component.blocks[y * component.blocks_wide + x],
                &quant,
                &mut component.samples[8 * (y * stride + x)..],
                stride,
            );
        }
    }
}

/// The components' color (`docs/codecs.md`): JFIF's YCbCr, else what the
/// Adobe marker's transform (ITU-T T.872, 6.5.3) says, 0 for none. O(1).
fn color_space(frame: &Frame, tables: &Tables) -> ColorSpace {
    let ids = frame.components.iter().map(|component| component.id);
    match (frame.components.len(), tables.adobe_transform) {
        (1, _) => ColorSpace::Gray,
        (3, _) if tables.jfif => ColorSpace::YCbCr,
        (3, Some(0)) => ColorSpace::Rgb,
        (3, None) if ids.eq(*b"RGB") => ColorSpace::Rgb,
        (3, _) => ColorSpace::YCbCr,
        (_, None) => ColorSpace::Cmyk { inverted: false },
        (_, Some(0)) => ColorSpace::Cmyk { inverted: true },
        (_, Some(_)) => ColorSpace::Ycck,
    }
}

/// YCbCr to RGB (JFIF 1.02), its factors rounded to 16 fractional bits,
/// each sum rounding halves up.
#[inline]
fn ycc_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (cb, cr) = (i32::from(cb) - 128, i32::from(cr) - 128);
    [91_881 * cr, -22_554 * cb - 46_802 * cr, 116_130 * cb]
        .map(|offset| (i32::from(y) + ((offset + (1 << 15)) >> 16)).clamp(0, 255) as u8)
}

/// A product of two samples over 255, rounded.
#[inline]
fn scaled(a: u8, b: u8) -> u8 {
    ((u32::from(a) * u32::from(b) + 127) / 255) as u8
}

/// Writes a row of opaque pixels, each what `rgb` makes of its samples in
/// the `N` rows of `samples`. O(pixels × N).
fn write_row<const N: usize>(
    samples: &[Vec<u8>],
    pixels: &mut [u8],
    rgb: impl Fn([u8; N]) -> [u8; 3],
) {
    let samples: [&[u8]; N] = std::array::from_fn(|c| &samples[c][..pixels.len() / 4]);
    for (x, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        let [r, g, b] = rgb(samples.map(|row| row[x]));
        pixel.copy_from_slice(&[r, g, b, 255]);
    }
}

/// Upsamples the components and converts their color into RGBA8 rows.
/// O(pixels × components).
fn write_pixels(frame: &Frame, color: ColorSpace, output: &mut [u8]) {
    let width = frame.width;
    let ratio = |component: &Component| {
        (
            frame.max_horizontal / component.horizontal,
            frame.max_vertical / component.vertical,
        )
    };
    // Each component's row, as wide as its samples make it.
    let mut rows: Vec<Vec<u8>> = frame
        .components
        .iter()
        .map(|component| vec![0; component.width * ratio(component).0])
        .collect();
    let planes: Vec<Plane> = frame
        .components
        .iter()
        .map(|component| Plane {
            samples: &component.samples,
            stride: 8 * component.blocks_wide,
            width: component.width,
            height: component.height,
        })
        .collect();
    let mut sums = Vec::new();
    for (y, pixels) in output.chunks_exact_mut(4 * width).enumerate() {
        for ((row, plane), component) in rows.iter_mut().zip(&planes).zip(&frame.components) {
            let (horizontal, vertical) = ratio(component);
            upsample_row(plane, horizontal, vertical, y, &mut sums, row);
        }
        match color {
            ColorSpace::Gray => write_row(&rows, pixels, |[y]| [y; 3]),
            ColorSpace::Rgb => write_row(&rows, pixels, |rgb| rgb),
            ColorSpace::YCbCr => {
                write_row(&rows, pixels, |[y, cb, cr]| ycc_to_rgb(y, cb, cr));
            }
            ColorSpace::Cmyk { inverted: true } => {
                write_row(&rows, pixels, |[c, m, y, k]| {
                    [c, m, y].map(|ink| scaled(ink, k))
                });
            }
            ColorSpace::Cmyk { inverted: false } => {
                write_row(&rows, pixels, |[c, m, y, k]| {
                    [c, m, y].map(|ink| scaled(255 - ink, 255 - k))
                });
            }
            // YCC holds the inks inverted, and K is stored so.
            ColorSpace::Ycck => write_row(&rows, pixels, |[y, cb, cr, k]| {
                ycc_to_rgb(y, cb, cr).map(|light| scaled(255 - light, k))
            }),
        }
    }
}
