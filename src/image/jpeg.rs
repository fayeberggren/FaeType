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
//! samples of one row of MCUs, and the coefficients of one when it is
//! progressive, however many rows and scans it has.
//!
//! Averages of 2, 4, or 8 pixels along both axes come from the transform,
//! which gives the averages of each component's blocks on their own, and for
//! blocks cut by the image's right or bottom edge averages only their samples
//! within the image.

mod color;
mod entropy;
mod idct;
mod upsample;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::rc::Rc;

use color::ColorSpace;
use entropy::{Band, BitReader, Block, DEFAULT_AC, DEFAULT_DC, EMPTY, Table, ZIGZAG};
use idct::{Grid, average_edges, idct};
use upsample::{AFTER, Line, Plane, STEP};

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
/// scan codes. Of the blocks measured (at x86-64-v2), a sequential scan's,
/// decoded and transformed, retires 251 instructions with the 2 bits of a
/// lone DC coefficient to 2.026 with the 127 of all 64, and a progressive
/// refinement scan's 90 to 2.083. With the bits that code it, which
/// [`read_work`](super::read_work) counts at 4 units a byte, none takes
/// more than about 23 instructions a unit: 2.026 over 24 + 4 × 127/8, or
/// 2.083 over 24 + 4 × 65/8.
const PIXEL_WORK: u64 = 2;
const BLOCK_WORK: u64 = 24;

/// The most blocks one MCU of an interleaved scan may hold (T.81, B.2.3).
const MAX_MCU_BLOCKS: usize = 10;

/// How many blocks of a sequential scan decode before they become samples: as
/// many whole MCUs as fit.
const HELD: usize = 64;

struct Component {
    id: u8,
    horizontal: usize,
    vertical: usize,
    quant: usize,
    /// Blocks across, padded to whole MCUs.
    blocks_wide: usize,
    /// Real samples across and down, before any averaging.
    extent: [usize; 2],
    /// The samples across and down that each block gives: 8, or fewer averages
    /// of them.
    size: [usize; 2],
    /// Real samples across and down, or averages of them.
    width: usize,
    height: usize,
    /// The blocks of a progressive image's row of MCUs that decodes,
    /// `blocks_wide` per row.
    blocks: Vec<Block>,
    /// The samples of the row of MCUs that decodes, `size[0] × blocks_wide` per
    /// row and a byte before and after them, with the last `above` rows of the MCUs
    /// above before them, and [`AFTER`] more.
    samples: Vec<u8>,
    above: usize,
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
    /// How many pixels along each axis the transform averages.
    averaged: usize,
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

    /// Its pixels padded to whole MCUs, before [`Frame::reduce`]. O(1).
    fn padded(&self) -> u64 {
        let wide = self.mcus_wide * 8 * self.max_horizontal;
        let high = self.mcus_high * 8 * self.max_vertical;
        wide as u64 * high as u64
    }

    /// How many of its pixels each of a component's samples covers, across and
    /// down. O(1).
    fn ratio(&self, component: &Component) -> [usize; 2] {
        let [across, down] = component.size;
        [
            8 * self.max_horizontal / (self.averaged * across * component.horizontal),
            8 * self.max_vertical / (self.averaged * down * component.vertical),
        ]
    }

    /// Lets the transform average as many of the `factor` pixels along each
    /// axis as it can: its size becomes that of the averages. O(components).
    fn reduce(&mut self, factor: [u32; 2]) {
        let ratios: Vec<_> = self.components.iter().map(|c| self.ratio(c)).collect();
        let by = [8usize, 4, 2].into_iter().find(|&by| {
            let whole = |&ratio: &usize| by.is_multiple_of(ratio) || ratio.is_multiple_of(by);
            factor
                .iter()
                .all(|&factor| (factor as usize).is_multiple_of(by))
                && ratios.as_flattened().iter().all(whole)
        });
        let Some(by) = by else {
            return;
        };
        for (component, ratios) in self.components.iter_mut().zip(ratios) {
            component.size = ratios.map(|ratio| 8 * ratio.min(by) / by);
            component.width = (component.width * component.size[0]).div_ceil(8);
            component.height = (component.height * component.size[1]).div_ceil(8);
        }
        (self.width, self.height) = (self.width.div_ceil(by), self.height.div_ceil(by));
        self.averaged = by;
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
            extent: [0; 2],
            size: [8; 2],
            width: 0,
            height: 0,
            blocks: Vec::new(),
            samples: Vec::new(),
            above: 0,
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
        component.extent = [component.width, component.height];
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
        averaged: 1,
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
    let size = frame.size();
    let coded: u64 = scans.iter().map(|scan| scan.blocks(&frame)).sum();
    work.charge(PIXEL_WORK * frame.padded() + BLOCK_WORK * coded)?;
    frame.reduce(part.factor);
    // A filter between rows takes the last row of an MCU's pixels from the next
    // MCU's samples too.
    let filtered = frame
        .components
        .iter()
        .any(|component| frame.ratio(component)[1] == 2);
    let above = usize::from(filtered);
    for component in &mut frame.components {
        let blocks = component.blocks_wide * component.vertical;
        if frame.progressive {
            component.blocks = vec![EMPTY; blocks];
        }
        // What no scan gives is as if all coefficients were 0.
        component.above = above;
        let samples = component.stride() * (above + component.rows());
        component.samples = vec![128; samples + AFTER];
    }
    let part = Part {
        factor: part.factor.map(|factor| factor / frame.averaged as u32),
        ..*part
    };
    let ratios: [_; 4] = std::array::from_fn(|c| frame.components.get(c).map(|c| frame.ratio(c)));
    let mut held = [EMPTY; HELD];
    let mut rooms = [[0; STEP]; 4];
    let mut rows = Rows::new(part, frame.size(), output);
    let mut y = 0;
    for row in 0..frame.mcus_high {
        for component in &mut frame.components {
            let (stride, rows) = (component.stride(), component.rows());
            component
                .samples
                .copy_within(stride * rows..stride * (rows + above), 0);
            component.blocks.fill(EMPTY);
        }
        for scan in &mut scans {
            scan.decode_row(&mut frame, row, &mut held)?;
        }
        for component in &mut frame.components {
            component.transform(row);
            component.repeat_edges();
        }
        let end = if row + 1 == frame.mcus_high {
            frame.height
        } else {
            (row + 1) * 8 * frame.max_vertical / frame.averaged - above
        };
        let planes: [_; 4] = std::array::from_fn(|c| {
            let component = frame.components.get(c)?;
            Some(Plane {
                samples: &component.samples,
                stride: component.stride(),
                above,
                first: row * component.rows(),
                width: component.width,
                height: component.height,
            })
        });
        for y in y..end {
            let lines =
                std::array::from_fn(|c| Some(Line::new(planes[c].as_ref()?, ratios[c]?, y)));
            rows.add(|pixels| convert(&lines, color, &mut rooms, pixels));
        }
        y = end;
    }
    Ok(size)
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
        for (k, &at) in ZIGZAG[..64].iter().enumerate() {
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
    /// The MCUs before the next restart marker.
    until_restart: usize,
    /// The blocks left of a run that codes nothing for its band.
    end_run: u32,
    next_restart: u8,
}

/// A scan's component, by index into the frame, with the tables that the
/// scan's coding needs.
struct Member {
    index: usize,
    /// Its blocks in an MCU, across and down.
    blocks: [usize; 2],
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
        let component = &mut frame.components[index];
        members.push(Member {
            index,
            // An MCU of a component alone is one block.
            blocks: match count {
                1 => [1, 1],
                _ => [component.horizontal, component.vertical],
            },
            dc: table(needs_dc, &tables.dc[dc])?,
            ac: table(needs_ac, &tables.ac[ac])?,
            prediction: 0,
        });
        // A component keeps the quantization table of its first scan.
        if component.quant_table.is_none() {
            component.quant_table = Some(
                tables.quant[component.quant]
                    .ok_or(Error::Corrupt("missing quantization table"))?,
            );
        }
    }
    // Without an interval, more MCUs than any image has.
    let restart_interval = match tables.restart_interval {
        0 => usize::MAX,
        interval => interval,
    };
    Ok(Scan {
        members,
        band,
        restart_interval,
        reader,
        until_restart: restart_interval,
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
            component(only).coded().iter().product()
        } else {
            let members = self.members.iter().map(component);
            let per_mcu: usize = members.map(|c| c.horizontal * c.vertical).sum();
            per_mcu * frame.mcus_wide * frame.mcus_high
        };
        blocks as u64
    }

    /// Decodes what it codes of the frame's row `row` of MCUs, having decoded
    /// the rows above: into the components' samples, or their blocks when the
    /// frame is progressive. Expects `held` to have `coefficients[1..64]` zero
    /// before and preserves that invariant via sparse zeroing afterwards (blocks
    /// with `last() == 0` never wrote AC coefficients).
    /// O(blocks × band).
    fn decode_row(
        &mut self,
        frame: &mut Frame,
        row: usize,
        held: &mut [Block; HELD],
    ) -> Result<(), Error> {
        let (wide, high) = if let [only] = &self.members[..] {
            let component = &frame.components[only.index];
            let [wide, high] = component.coded();
            (
                wide,
                component.vertical.min(high - row * component.vertical),
            )
        } else {
            (frame.mcus_wide, 1)
        };
        if frame.progressive {
            for y in 0..high {
                let mut x = 0;
                while x < wide {
                    x += self.refine(frame, x..wide, y)?;
                }
            }
            return Ok(());
        }
        let per_mcu: usize = self.members.iter().map(Member::blocks_per_mcu).sum();
        let mcus = HELD / per_mcu;
        for (y, x) in (0..high).flat_map(|y| (0..wide).step_by(mcus).map(move |x| (y, x))) {
            let mcus = mcus.min(wide - x);
            let blocks = &mut held[..mcus * per_mcu];
            let mut dc_only = [false; 4];
            for (i, member) in self.members.iter().enumerate() {
                let [across, down] = member.blocks;
                let component = &frame.components[member.index];
                if component.size == [1, 1] {
                    let from_x = x * across;
                    let from_y = row * component.vertical + y * down;
                    let w = component.extent[0].saturating_sub(8 * from_x);
                    let h = component.extent[1].saturating_sub(8 * from_y);
                    dc_only[i] = w >= 8 * mcus * across && h >= 8 * down;
                }
            }
            self.read(blocks, per_mcu, &dc_only)?;
            let mut first = 0;
            for member in &self.members {
                let [across, down] = member.blocks;
                let component = &mut frame.components[member.index];
                let grid = Grid {
                    every: per_mcu,
                    first,
                    across,
                    down,
                    from: [x * across, row * component.vertical + y * down],
                };
                // Samples of a scan before make way.
                component.write(blocks, grid);
                first += across * down;
            }
            // Dense scans clear in one vectorized fill; reduced DC-only scans
            // keep sparse zeroing so untouched luma blocks are skipped.
            if dc_only == [false; 4] {
                blocks.fill(EMPTY);
            } else {
                for block in blocks.iter_mut() {
                    if block.last() > 0 {
                        *block = EMPTY;
                    }
                }
            }
        }
        Ok(())
    }

    /// Decodes whole MCUs of a sequential scan, each of `per_mcu` blocks, into
    /// `blocks` whose `coefficients[1..64]` are zero before. Members with
    /// `dc_only[i]` set decode DC only and discard AC symbols. O(blocks).
    #[inline(never)]
    fn read(
        &mut self,
        mut blocks: &mut [Block],
        per_mcu: usize,
        dc_only: &[bool; 4],
    ) -> Result<(), Error> {
        while !blocks.is_empty() {
            let mcus = self.start(blocks.len() / per_mcu)?;
            let (now, rest) = blocks.split_at_mut(mcus * per_mcu);
            blocks = rest;
            let mut reader = self.reader;
            for blocks in now.chunks_exact_mut(per_mcu) {
                let mut blocks = blocks.iter_mut();
                for (member, &skip_ac) in self.members.iter_mut().zip(dc_only) {
                    let (Some(dc), Some(ac)) = (&member.dc, &member.ac) else {
                        continue;
                    };
                    if skip_ac {
                        for block in blocks.by_ref().take(member.blocks_per_mcu()) {
                            entropy::decode_block_dc_only(
                                &mut reader,
                                dc,
                                ac,
                                &mut member.prediction,
                                block,
                            )?;
                        }
                    } else {
                        for block in blocks.by_ref().take(member.blocks_per_mcu()) {
                            entropy::decode_block(
                                &mut reader,
                                dc,
                                ac,
                                &mut member.prediction,
                                block,
                            )?;
                        }
                    }
                }
            }
            reader.check()?;
            self.reader = reader;
        }
        Ok(())
    }

    /// Decodes what a progressive scan codes of the first MCUs of `mcus`, those of
    /// the row `y` of them in the row of MCUs that decodes, and returns how many.
    /// O(blocks × band).
    fn refine(&mut self, frame: &mut Frame, mcus: Range<usize>, y: usize) -> Result<usize, Error> {
        let count = self.start(mcus.len())?;
        let mut reader = self.reader;
        for x in mcus.start..mcus.start + count {
            for member in &mut self.members {
                let component = &mut frame.components[member.index];
                if let Some(ac) = &member.ac {
                    // The scan codes one block of each MCU.
                    let blocks = &mut component.blocks[y * component.blocks_wide + x..][..count];
                    let decode = match self.band.high {
                        0 => entropy::decode_ac_first,
                        _ => entropy::decode_ac_refine,
                    };
                    decode(&mut self.reader, ac, self.band, &mut self.end_run, blocks)?;
                    self.reader.check()?;
                    return Ok(count);
                }
                let (dc, [across, down]) = (member.dc.as_deref(), member.blocks);
                for y in y * down..(y + 1) * down {
                    let blocks = &mut component.blocks[y * component.blocks_wide + x * across..];
                    for block in &mut blocks[..across] {
                        let (prediction, dc_value) =
                            (&mut member.prediction, &mut block.coefficients[0]);
                        entropy::decode_dc(&mut reader, dc, self.band.low, prediction, dc_value)?;
                    }
                }
            }
        }
        reader.check()?;
        self.reader = reader;
        Ok(count)
    }

    /// Reads the restart marker that is due, if one is, and returns how many MCUs
    /// follow before the next, at most `most`, counting them. O(1), or
    /// O(skipped bytes) at a marker.
    fn start(&mut self, most: usize) -> Result<usize, Error> {
        if self.until_restart == 0 {
            if self.reader.next_marker() != Some(0xd0 + self.next_restart) {
                return Err(Error::Corrupt("missing restart marker"));
            }
            self.next_restart = (self.next_restart + 1) % 8;
            self.until_restart = self.restart_interval;
            self.end_run = 0;
            for member in &mut self.members {
                member.prediction = 0;
            }
        }
        let count = most.min(self.until_restart);
        self.until_restart -= count;
        Ok(count)
    }
}

impl Member {
    /// Its blocks in an MCU. O(1).
    fn blocks_per_mcu(&self) -> usize {
        self.blocks[0] * self.blocks[1]
    }
}

impl Component {
    /// How far its rows of samples start from each other. O(1).
    fn stride(&self) -> usize {
        self.size[0] * self.blocks_wide + 2
    }

    /// The rows of samples that a row of MCUs has. O(1).
    fn rows(&self) -> usize {
        self.size[1] * self.vertical
    }

    /// Its blocks across and down that hold real samples, all that a scan of it
    /// alone codes. O(1).
    fn coded(&self) -> [usize; 2] {
        self.extent.map(|samples| samples.div_ceil(8))
    }

    /// Transforms the blocks that `grid` names into samples. O(blocks).
    fn write(&mut self, blocks: &[Block], grid: Grid) {
        let (stride, [across, down], [x, y]) = (self.stride(), self.size, grid.from);
        let Some(quant) = &self.quant_table else {
            return;
        };
        let first = (self.above + y % self.vertical * down) * stride + 1 + x * across;
        let samples = &mut self.samples[first..];
        idct(blocks, grid, quant, self.size, samples, stride);
        if self.size != [8, 8] {
            average_edges(blocks, grid, quant, self.size, self.extent, samples, stride);
        }
    }

    /// [`Component::write`] of its own blocks, those of the row `row` of MCUs.
    /// O(blocks).
    fn transform(&mut self, row: usize) {
        let blocks = std::mem::take(&mut self.blocks);
        let grid = Grid {
            every: self.blocks_wide * self.vertical,
            first: 0,
            across: self.blocks_wide,
            down: self.vertical,
            from: [0, row * self.vertical],
        };
        self.write(&blocks, grid);
        self.blocks = blocks;
    }

    /// Repeats the first and the last sample of each row beside them. O(rows).
    fn repeat_edges(&mut self) {
        let (stride, rows, width) = (self.stride(), self.above + self.rows(), self.width);
        for row in self.samples.chunks_exact_mut(stride).take(rows) {
            (row[0], row[width + 1]) = (row[1], row[width]);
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

/// Writes a row of the image to `pixels`, RGBA8: each of its components
/// upsampled into `rooms` and their color converted, [`STEP`] pixels at a
/// time. O(pixels × components).
fn convert(
    components: &[Option<Line>; 4],
    space: ColorSpace,
    rooms: &mut [[u8; STEP]; 4],
    pixels: &mut [u8],
) {
    if space == ColorSpace::YCbCr
        && let [Some(yl), Some(cbl), Some(crl), None] = components
        && let Some(y_row) = yl.plain_row()
        && let Some((cb_near, cb_far, cb_add)) = cbl.across_rows()
        && let Some((cr_near, cr_far, cr_add)) = crl.across_rows()
        && cb_add == cr_add
    {
        color::convert_420_row(y_row, cb_near, cb_far, cr_near, cr_far, cb_add, pixels);
        return;
    }
    for (step, pixels) in pixels.chunks_mut(4 * STEP).enumerate() {
        let mut samples = [&[0; STEP][..]; 4];
        for ((samples, room), line) in samples
            .iter_mut()
            .zip(rooms.iter_mut())
            .zip(components.iter().flatten())
        {
            *samples = line.pixels(step * STEP, pixels.len() / 4, room);
        }
        color::convert(space, samples, pixels);
    }
}
