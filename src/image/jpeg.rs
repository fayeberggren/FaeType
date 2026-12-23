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
//! hierarchical processes, and 12-bit precision are unsupported. An image
//! may have at most 500 scans, coding at most 48 blocks in all for each 64
//! of its pixels padded to whole MCUs; an image past either fails before it
//! decodes, as does a sequential one with a scan after a first that names
//! every component. A segment's entropy-coded data that ends before its
//! last block fails the image, as do a missing restart marker and a file
//! cut off before its end-of-image marker.
//!
//! An image decodes a row of MCUs at a time, from the top down, each of its
//! scans read as far as that row by a reader of its own. So it holds the
//! coefficients of one row of MCUs and the samples of two, however many
//! rows and scans it has.

mod entropy;
mod idct;
mod upsample;

#[cfg(test)]
mod tests;

use std::rc::Rc;

use entropy::{Band, BitReader, Block, DEFAULT_AC, DEFAULT_DC, Table, ZIGZAG};
use upsample::{Plane, upsample_row};

use super::part::{Part, Rows};
use super::{Error, Form, Size, Work, check_size};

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
    /// Blocks across, padded to whole MCUs.
    blocks_wide: usize,
    /// Blocks a non-interleaved scan covers.
    coded_wide: usize,
    coded_high: usize,
    /// Real samples across and down.
    width: usize,
    height: usize,
    /// The blocks of the row of MCUs that decodes, `blocks_wide` per row.
    blocks: Vec<Block>,
    /// The samples of two rows of MCUs, that one and the one above it, the
    /// even one first, `8 × blocks_wide` per row.
    samples: Vec<u8>,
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
            coded_wide: 0,
            coded_high: 0,
            width: 0,
            height: 0,
            blocks: Vec::new(),
            samples: Vec::new(),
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
    dc: [Option<Rc<Table>>; 4],
    ac: [Option<Rc<Table>>; 4],
    restart_interval: usize,
    jfif: bool,
    adobe_transform: Option<u8>,
}

/// Decodes `part` of the image into `output`, at least its [`Size::bytes`]
/// long, and returns the image's size. JPEG has no alpha, so both forms are
/// the same. Fails before it decodes when the file is not whole or its scans
/// pass a limit of the module, or when the image's padded pixels and coded
/// blocks take more than `work` has left, which it charges for them, beyond
/// [`read_work`](super::read_work). O(compressed bytes + padded pixels), its
/// scans coding at most 3 blocks for every 4 padded pixels.
pub fn decode(
    data: &[u8],
    part: &Part,
    _form: Form,
    work: &mut Work,
    output: &mut [u8],
) -> Result<Size, Error> {
    let (mut frame, color, mut scans) = read(data)?;
    let coded: u64 = scans.iter().map(|scan| scan.blocks(&frame)).sum();
    work.charge(PIXEL_WORK * frame.padded() + BLOCK_WORK * coded)?;
    for component in &mut frame.components {
        let blocks = component.blocks_wide * component.vertical;
        component.blocks = vec![Block::default(); blocks];
        component.samples = vec![0; 2 * 64 * blocks];
    }
    let mut rows = Rows::new(*part, frame.height, output);
    let mut converter = Converter::new(&frame, color);
    let mut y = 0;
    for row in 0..frame.mcus_high {
        for component in &mut frame.components {
            component.blocks.fill(Block::default());
        }
        for scan in &mut scans {
            scan.decode_row(&mut frame, row)?;
        }
        for component in &mut frame.components {
            component.transform(row);
        }
        // The last row of pixels may take samples from the next MCUs.
        let end = if row + 1 == frame.mcus_high {
            frame.height
        } else {
            (row + 1) * 8 * frame.max_vertical - 1
        };
        for y in y..end {
            rows.push(converter.row(&frame, y));
        }
        y = end;
    }
    Ok(frame.size())
}

/// Reads all the markers of an image: its frame, the color it holds, and its
/// scans, none of them decoded yet. Fails when the image is not whole, its
/// scans number over 500 or code over 48 blocks for every 64 padded pixels,
/// or a sequential one has a scan after a first that names every component,
/// as djpeg does. O(bytes).
fn read(data: &[u8]) -> Result<(Frame, ColorSpace, Vec<Scan<'_>>), Error> {
    if !data.starts_with(&[0xff, 0xd8]) {
        return Err(Error::Corrupt("not a JPEG file"));
    }
    let mut tables = Tables {
        quant: [None; 4],
        dc: [None, None, None, None],
        ac: [None, None, None, None],
        restart_interval: 0,
        jfif: false,
        adobe_transform: None,
    };
    let mut frame: Option<Frame> = None;
    let mut scans: Vec<Scan> = Vec::new();
    let mut coded = 0;
    let mut reader = BitReader::new(data, 2);
    loop {
        let Some(marker) = reader.next_marker() else {
            return Err(Error::Corrupt("no end-of-image marker"));
        };
        let at = reader.position();
        match marker {
            0xd9 => break,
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
            0xcc => return Err(Error::Unsupported("arithmetic coding")),
            _ if starts_frame(marker) => {
                if frame.is_some() {
                    return Err(Error::Corrupt("second frame header"));
                }
                frame = Some(parse_frame(marker, body)?);
            }
            0xda => {
                let Some(frame) = frame.as_mut() else {
                    return Err(Error::Corrupt("scan before the frame"));
                };
                if let ([only], false) = (&scans[..], frame.progressive) {
                    if only.members.len() == frame.components.len() {
                        return Err(Error::Corrupt("scan after a complete sequential image"));
                    }
                }
                let coded_data = BitReader::new(data, next);
                let scan = parse_scan(frame, &mut tables, body, coded_data)?;
                coded += scan.blocks(frame);
                scans.push(scan);
                let most = frame.padded() * MAX_BLOCKS_PER_64_PIXELS;
                if scans.len() > MAX_SCANS || coded * 64 > most {
                    return Err(Error::LimitExceeded);
                }
            }
            // A DNL marker after a frame with a height is skipped, as
            // djpeg skips it.
            0xdc | 0xe0..=0xef | 0xfe => {}
            _ => return Err(Error::Corrupt("unknown marker")),
        }
        // A scan's entropy-coded data holds no markers but restarts.
        reader = BitReader::new(data, next);
    }
    let Some(frame) = frame else {
        return Err(Error::Corrupt("no frame header"));
    };
    if scans.is_empty() {
        return Err(Error::Corrupt("no scan"));
    }
    let color = color_space(&frame, &tables);
    Ok((frame, color, scans))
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
            tables.dc[slot] = Some(Rc::new(table));
        } else {
            tables.ac[slot] = Some(Rc::new(table));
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

/// A scan, decoded as far as its reader stands.
struct Scan<'a> {
    members: Vec<Member>,
    band: Band,
    restart_interval: usize,
    reader: BitReader<'a>,
    /// The MCUs decoded.
    mcus: usize,
    /// The blocks left of a run that codes nothing for its band.
    end_run: u32,
    next_restart: u8,
}

/// A scan's component, by index into the frame, with the tables that the
/// scan's coding needs.
struct Member {
    index: usize,
    dc: Option<Rc<Table>>,
    ac: Option<Rc<Table>>,
    prediction: i32,
}

/// Reads the header of a scan, whose entropy-coded data `reader` reads.
/// O(segment).
fn parse_scan<'a>(
    frame: &mut Frame,
    tables: &mut Tables,
    body: &[u8],
    reader: BitReader<'a>,
) -> Result<Scan<'a>, Error> {
    let count = usize::from(
        *body
            .first()
            .ok_or(Error::Corrupt("truncated scan header"))?,
    );
    if !(1..=4).contains(&count) || body.len() != 4 + 2 * count {
        return Err(Error::Corrupt("invalid scan header"));
    }
    let mut named: Vec<(usize, usize, usize)> = Vec::with_capacity(count);
    for fields in body[1..1 + 2 * count].chunks_exact(2) {
        let index = frame
            .components
            .iter()
            .position(|component| component.id == fields[0])
            .ok_or(Error::Corrupt("scan names no frame component"))?;
        if named.iter().any(|named| named.0 == index) {
            return Err(Error::Corrupt("scan names a component twice"));
        }
        let (dc, ac) = (usize::from(fields[1] >> 4), usize::from(fields[1] & 15));
        if dc > 3 || ac > 3 {
            return Err(Error::Corrupt("invalid scan header"));
        }
        named.push((index, dc, ac));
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
    let blocks = |&(index, ..): &(usize, usize, usize)| {
        frame.components[index].horizontal * frame.components[index].vertical
    };
    if count > 1 && named.iter().map(blocks).sum::<usize>() > MAX_MCU_BLOCKS {
        return Err(Error::Corrupt("too many blocks in an MCU"));
    }
    if sequential {
        // Slots 0 and 1 left empty hold T.81's tables, which Motion JPEG
        // frames leave out.
        for slot in 0..2 {
            if tables.dc[slot].is_none() {
                let (counts, symbols) = DEFAULT_DC[slot];
                tables.dc[slot] = Some(Rc::new(Table::new(&counts, symbols, true)?));
            }
            if tables.ac[slot].is_none() {
                let (counts, symbols) = DEFAULT_AC[slot];
                tables.ac[slot] = Some(Rc::new(Table::new(&counts, symbols, false)?));
            }
        }
    }
    let needs_dc = sequential || (band.start == 0 && band.high == 0);
    let needs_ac = sequential || band.start > 0;
    let mut members = Vec::with_capacity(count);
    for (index, dc, ac) in named {
        let table = |needed: bool, slot: &Option<Rc<Table>>| match slot {
            _ if !needed => Ok(None),
            Some(table) => Ok(Some(Rc::clone(table))),
            None => Err(Error::Corrupt("missing Huffman table")),
        };
        members.push(Member {
            index,
            dc: table(needs_dc, &tables.dc[dc])?,
            ac: table(needs_ac, &tables.ac[ac])?,
            prediction: 0,
        });
        // A component keeps the quantization table of its first scan.
        let component = &mut frame.components[index];
        if component.quant_table.is_none() {
            component.quant_table = Some(
                tables.quant[component.quant]
                    .ok_or(Error::Corrupt("missing quantization table"))?,
            );
        }
    }
    Ok(Scan {
        members,
        band,
        restart_interval: tables.restart_interval,
        reader,
        mcus: 0,
        end_run: 0,
        next_restart: 0,
    })
}

impl Scan<'_> {
    /// The blocks it codes: those of every whole MCU when it interleaves
    /// components, else those of its component's own extent. O(components).
    fn blocks(&self, frame: &Frame) -> u64 {
        let component = |member: &Member| &frame.components[member.index];
        let blocks = if let [only] = &self.members[..] {
            component(only).coded_wide * component(only).coded_high
        } else {
            let members = self.members.iter().map(component);
            let per_mcu: usize = members.map(|c| c.horizontal * c.vertical).sum();
            per_mcu * frame.mcus_wide * frame.mcus_high
        };
        blocks as u64
    }

    /// Decodes what it codes of the frame's row `row` of MCUs into the
    /// components' blocks, having decoded the rows above. O(blocks × band).
    fn decode_row(&mut self, frame: &mut Frame, row: usize) -> Result<(), Error> {
        // An MCU of a component alone is one block.
        let alone = self.members.len() == 1;
        let (wide, high) = if alone {
            let component = &frame.components[self.members[0].index];
            let left = component.coded_high - row * component.vertical;
            (component.coded_wide, component.vertical.min(left))
        } else {
            (frame.mcus_wide, 1)
        };
        let reader = &mut self.reader;
        for (mcu_y, mcu_x) in (0..high).flat_map(|y| (0..wide).map(move |x| (y, x))) {
            let interval = self.restart_interval;
            if interval > 0 && self.mcus > 0 && self.mcus.is_multiple_of(interval) {
                if reader.next_marker() != Some(0xd0 + self.next_restart) {
                    return Err(Error::Corrupt("missing restart marker"));
                }
                self.next_restart = (self.next_restart + 1) % 8;
                self.end_run = 0;
                for member in &mut self.members {
                    member.prediction = 0;
                }
            }
            self.mcus += 1;
            for member in &mut self.members {
                let component = &mut frame.components[member.index];
                let (dc, ac) = (member.dc.as_deref(), member.ac.as_deref());
                let (across, down) = if alone {
                    (1, 1)
                } else {
                    (component.horizontal, component.vertical)
                };
                for (v, h) in (0..down).flat_map(|v| (0..across).map(move |h| (v, h))) {
                    let (x, y) = (mcu_x * across + h, mcu_y * down + v);
                    let block = &mut component.blocks[y * component.blocks_wide + x];
                    let (band, prediction) = (self.band, &mut member.prediction);
                    if !frame.progressive {
                        // A further scan of the component replaces it.
                        *block = Block::default();
                        entropy::decode_block(reader, dc.unwrap(), ac.unwrap(), prediction, block)?;
                    } else if band.start == 0 {
                        entropy::decode_dc(reader, dc, band, prediction, block)?;
                    } else if band.high == 0 {
                        let end_run = &mut self.end_run;
                        entropy::decode_ac_first(reader, ac.unwrap(), band, end_run, block)?;
                    } else {
                        let end_run = &mut self.end_run;
                        entropy::decode_ac_refine(reader, ac.unwrap(), band, end_run, block)?;
                    }
                }
            }
            reader.check()?;
        }
        Ok(())
    }
}

impl Component {
    /// Transforms the blocks of the row `row` of MCUs into samples, those of
    /// a component no scan names into 128. O(blocks).
    fn transform(&mut self, row: usize) {
        let quant = self.quant_table.unwrap_or([0; 64]);
        let stride = 8 * self.blocks_wide;
        let first = row % 2 * self.vertical;
        for (y, blocks) in self.blocks.chunks_exact(self.blocks_wide).enumerate() {
            for (x, block) in blocks.iter().enumerate() {
                let samples = &mut self.samples[8 * ((first + y) * stride + x)..];
                idct::idct(block, &quant, samples, stride);
            }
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

/// Makes rows of pixels from the components' samples.
struct Converter {
    color: ColorSpace,
    /// Each component's row at the image's resolution, as wide as its
    /// samples make it.
    upsampled: Vec<Vec<u8>>,
    sums: Vec<u16>,
    pixels: Vec<u8>,
}

impl Converter {
    fn new(frame: &Frame, color: ColorSpace) -> Converter {
        let upsampled = |component: &Component| {
            let ratio = frame.max_horizontal / component.horizontal;
            vec![0; component.width * ratio]
        };
        Converter {
            color,
            upsampled: frame.components.iter().map(upsampled).collect(),
            sums: Vec::new(),
            pixels: vec![0; 4 * frame.width],
        }
    }

    /// Row `y` of the image, RGBA8: its components upsampled and their
    /// color converted. O(pixels × components).
    fn row(&mut self, frame: &Frame, y: usize) -> &[u8] {
        for (out, component) in self.upsampled.iter_mut().zip(&frame.components) {
            let plane = Plane {
                samples: &component.samples,
                stride: 8 * component.blocks_wide,
                width: component.width,
                height: component.height,
            };
            let horizontal = frame.max_horizontal / component.horizontal;
            let vertical = frame.max_vertical / component.vertical;
            upsample_row(&plane, horizontal, vertical, y, &mut self.sums, out);
        }
        let (rows, pixels) = (&self.upsampled, &mut self.pixels);
        match self.color {
            ColorSpace::Gray => write_row(rows, pixels, |[y]| [y; 3]),
            ColorSpace::Rgb => write_row(rows, pixels, |rgb| rgb),
            ColorSpace::YCbCr => {
                write_row(rows, pixels, |[y, cb, cr]| ycc_to_rgb(y, cb, cr));
            }
            ColorSpace::Cmyk { inverted: true } => {
                write_row(rows, pixels, |[c, m, y, k]| {
                    [c, m, y].map(|ink| scaled(ink, k))
                });
            }
            ColorSpace::Cmyk { inverted: false } => {
                write_row(rows, pixels, |[c, m, y, k]| {
                    [c, m, y].map(|ink| scaled(255 - ink, 255 - k))
                });
            }
            // YCC holds the inks inverted, and K is stored so.
            ColorSpace::Ycck => write_row(rows, pixels, |[y, cb, cr, k]| {
                ycc_to_rgb(y, cb, cr).map(|light| scaled(255 - light, k))
            }),
        }
        pixels
    }
}
