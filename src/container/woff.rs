//! Writing WOFF 1.0 files, and font files of them (W3C WOFF).

use super::super::tables::{Directory, Error, Result, Tag, slice, u32_at};
use super::write::{checksum, directory};
use super::{WoffHeader, failed, open as open_font, parse_woff};
use crate::compress::{BLOCK_WORK, Deflate, Inflate, Limits};

const HEAD: Tag = Tag::new(b"head");

/// The lengths of a WOFF file's header and of a record of its directory.
const HEADER: usize = 44;
const RECORD: usize = 20;

/// Face `index` of the font file `data` as a WOFF file, a format that holds
/// one face only. [`unpack`](super::unpack) gives back the same bytes for a
/// font whose tables lie one after another with right checksums and zeros
/// between, and one like it for any other. The metadata and private data of
/// a WOFF or WOFF2 file are left out. A font that shrinks so far that
/// [`Limits::font`](crate::compress::Limits::font) refuses the file is
/// rejected. O(n) for n bytes of the face.
pub fn to_woff(data: &[u8], index: u32) -> Result<Vec<u8>> {
    let opened = open_font(data, index)?;
    let font_data = &*opened.data;
    let dir = Directory::parse(font_data, opened.offset)?;
    let raw_records = dir.records(font_data);

    // Deduplicate by tag keeping the last entry (matching `Sfnt::read`'s
    // `BTreeMap` collection), then sort by tag for the WOFF/sfnt directory.
    let mut tagged: Vec<(Tag, usize, usize, usize)> = Vec::with_capacity(raw_records.len());
    for (seq, record) in raw_records.into_iter().enumerate() {
        let offset = record.offset as usize;
        let len = record.length as usize;
        slice(font_data, offset, len)?;
        tagged.push((record.tag, seq, offset, len));
    }
    tagged.sort_unstable_by_key(|&(tag, seq, _, _)| (tag, seq));
    let mut tables: Vec<(Tag, usize, usize)> = Vec::with_capacity(tagged.len());
    for (tag, _, offset, len) in tagged {
        if let Some(last) = tables.last_mut()
            && last.0 == tag
        {
            *last = (tag, offset, len);
        } else {
            tables.push((tag, offset, len));
        }
    }

    let count = tables.len();
    let dir_end = 12 + 16 * count;
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&idx| tables[idx].1);

    // Compute per-table checksums and sfnt offsets directly on borrowed slices.
    let mut sfnt_end = dir_end;
    let mut read_total = dir_end;
    let mut total_sum = 0u32;
    let mut checksums = vec![0u32; count];
    let mut sfnt_offsets = vec![0u32; count];
    let mut max_table_len = 0usize;
    let mut head_idx: Option<usize> = None;
    for &idx in &order {
        let (tag, offset, len) = tables[idx];
        let bytes = &font_data[offset..offset + len];
        read_total += len;
        let mut own = checksum(bytes);
        if tag == HEAD {
            own = own.wrapping_sub(u32_at(bytes, 8).unwrap_or(0));
            head_idx = Some(idx);
        }
        total_sum = total_sum.wrapping_add(own);
        checksums[idx] = own;
        sfnt_offsets[idx] = sfnt_end as u32;
        sfnt_end += len.next_multiple_of(4);
        max_table_len = max_table_len.max(len);
        if read_total.max(sfnt_end) as u64 > Limits::MAX_FONT {
            return Err(Error::Limit("font file size"));
        }
    }

    // Compute `head`'s `checkSumAdjustment` so the compressed `head` table
    // matches a canonical sfnt bit for bit.
    let mut head_patched = [0u8; 54];
    let head_owned: Vec<u8>;
    let head_slice: Option<&[u8]> = if let Some(hidx) = head_idx {
        let (_, offset, len) = tables[hidx];
        let raw_head = &font_data[offset..offset + len];
        if len >= 12 {
            let mut sfnt_dir = Vec::with_capacity(dir_end);
            let records = tables
                .iter()
                .enumerate()
                .map(|(i, &(tag, _, l))| (tag, [checksums[i], sfnt_offsets[i], l as u32]));
            directory(&mut sfnt_dir, dir.version, records);
            let adjustment =
                0xb1b0_afba_u32.wrapping_sub(total_sum.wrapping_add(checksum(&sfnt_dir)));
            let adj_bytes = adjustment.to_be_bytes();
            if raw_head[8..12] == adj_bytes {
                Some(raw_head)
            } else if len <= head_patched.len() {
                head_patched[..len].copy_from_slice(raw_head);
                head_patched[8..12].copy_from_slice(&adj_bytes);
                Some(&head_patched[..len])
            } else {
                let mut v = raw_head.to_vec();
                v[8..12].copy_from_slice(&adj_bytes);
                head_owned = v;
                Some(&head_owned)
            }
        } else {
            Some(raw_head)
        }
    } else {
        None
    };

    let woff_dir_end = HEADER + RECORD * count;
    // Reserve ~63% of sfnt size so `out` avoids doubling reallocations on
    // typical and large fonts while keeping peak heap tight.
    let mut out = Vec::with_capacity(woff_dir_end + sfnt_end * 5 / 8 + 1024);
    out.resize(woff_dir_end, 0);

    let mut deflate = Deflate::new(max_table_len);
    let mut total_blocks = 0u64;
    for &idx in &order {
        let (tag, offset, len) = tables[idx];
        let table = if head_idx == Some(idx) {
            head_slice.unwrap()
        } else {
            &font_data[offset..offset + len]
        };
        let table_offset = out.len();
        if len > 8 {
            let blocks = deflate.compress_zlib_into(table, &mut out);
            if out.len() - table_offset < len {
                total_blocks += blocks;
            } else {
                out.truncate(table_offset);
                out.extend_from_slice(table);
            }
        } else {
            out.extend_from_slice(table);
        }
        let comp_len = out.len() - table_offset;
        out.resize(out.len().next_multiple_of(4), 0);

        let rec_at = HEADER + RECORD * idx;
        let fields = [
            u32::from_be_bytes(tag.0),
            table_offset as u32,
            comp_len as u32,
            len as u32,
            checksums[idx],
        ];
        out[rec_at..rec_at + RECORD].copy_from_slice(fields.map(u32::to_be_bytes).as_flattened());
    }

    let length = out.len();
    out[0..4].copy_from_slice(b"wOFF");
    out[4..8].copy_from_slice(&dir.version.to_be_bytes());
    out[8..12].copy_from_slice(&(length as u32).to_be_bytes());
    out[12..14].copy_from_slice(&(count as u16).to_be_bytes());
    out[16..20].copy_from_slice(&(sfnt_end as u32).to_be_bytes());

    let limits = Limits::font(length);
    if sfnt_end as u64 > limits.output || total_blocks.saturating_mul(BLOCK_WORK) > limits.work {
        return Err(Error::Limit("what readers decode of so small a file"));
    }
    Ok(out)
}

/// Decodes a WOFF file directly into one sfnt buffer without per-table
/// allocations, with zero checksums and tables in tag order. O(t log t + n)
/// for t tables and n output bytes.
pub(super) fn open(data: &[u8]) -> Result<Vec<u8>> {
    let WoffHeader {
        flavor,
        entries,
        mut limits,
    } = parse_woff(data)?;
    let count = entries.len();
    let dir_end = 12 + 16 * count;
    let total = dir_end
        + entries
            .iter()
            .map(|e| (e.original as usize).next_multiple_of(4))
            .sum::<usize>();
    let mut out = vec![0u8; total];
    let mut header = Vec::with_capacity(dir_end);
    let mut offset = dir_end as u32;
    let records = entries.iter().map(|entry| {
        let fields = [0, offset, entry.original];
        offset += entry.original.next_multiple_of(4);
        (entry.tag, fields)
    });
    directory(&mut header, flavor, records);
    out[..dir_end].copy_from_slice(&header);
    let mut inflate = Inflate::zlib(&[], 0);
    let mut dest = dir_end;
    for entry in &entries {
        let orig = entry.original as usize;
        let stored = &data[entry.offset..entry.offset + entry.compressed];
        if stored.len() == orig {
            out[dest..dest + orig].copy_from_slice(stored);
        } else {
            inflate.reset_zlib(stored, limits.work);
            let end = inflate
                .decompress(&mut out[dest..dest + orig], 0)
                .map_err(|error| failed(error, "WOFF table stream"))?;
            limits.work = inflate.work_left();
            if !inflate.done() || end != orig {
                return Err(super::super::tables::Error::Malformed("WOFF table length"));
            }
        }
        dest += orig.next_multiple_of(4);
    }
    Ok(out)
}

/// The WOFF file `data` as an sfnt, its tables inflated directly into the
/// output buffer in the order that they have in the file, with checksums and
/// `head`'s `checkSumAdjustment` set. O(t log t + n) for t tables and n bytes
/// of the sfnt.
pub fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    let WoffHeader {
        flavor,
        entries,
        mut limits,
    } = parse_woff(data)?;
    let count = entries.len();
    let dir_end = 12 + 16 * count;
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&idx| entries[idx].offset);
    let mut offsets = vec![0u32; count];
    let mut cursor = dir_end;
    for &idx in &order {
        offsets[idx] = cursor as u32;
        cursor += (entries[idx].original as usize).next_multiple_of(4);
    }
    let mut out = vec![0u8; cursor];
    // Write SFNT directory header (tags in sorted order, checksums patched below).
    let mut dir = Vec::with_capacity(dir_end);
    let records = entries
        .iter()
        .enumerate()
        .map(|(idx, entry)| (entry.tag, [0, offsets[idx], entry.original]));
    directory(&mut dir, flavor, records);
    out[..dir_end].copy_from_slice(&dir);

    let mut inflate = Inflate::zlib(&[], 0);
    let mut sum = 0u32;
    let mut head_at: Option<(usize, usize)> = None;
    for &idx in &order {
        let entry = &entries[idx];
        let dest = offsets[idx] as usize;
        let orig = entry.original as usize;
        let stored = &data[entry.offset..entry.offset + entry.compressed];
        let mut own = if stored.len() == orig {
            out[dest..dest + orig].copy_from_slice(stored);
            checksum(&out[dest..dest + orig])
        } else {
            inflate.reset_zlib(stored, limits.work);
            let (end, be_sum) = inflate
                .decompress_zlib_with_be32_sum(&mut out[dest..dest + orig])
                .map_err(|error| failed(error, "WOFF table stream"))?;
            limits.work = inflate.work_left();
            if !inflate.done() || end != orig {
                return Err(super::super::tables::Error::Malformed("WOFF table length"));
            }
            be_sum
        };
        let table = &out[dest..dest + orig];
        if entry.tag == HEAD {
            own = own.wrapping_sub(u32_at(table, 8).unwrap_or(0));
            head_at = Some((dest, orig));
        }
        sum = sum.wrapping_add(own);
        let record_checksum = 12 + 16 * idx + 4;
        out[record_checksum..record_checksum + 4].copy_from_slice(&own.to_be_bytes());
    }
    if let Some((dest, orig)) = head_at
        && orig >= 12
    {
        let adjustment = 0xb1b0_afba_u32.wrapping_sub(sum.wrapping_add(checksum(&out[..dir_end])));
        out[dest + 8..dest + 12].copy_from_slice(&adjustment.to_be_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::super::write::write_in_order;
    use super::super::{Sfnt, unpack, write};
    use super::*;

    #[test]
    fn gives_back_a_well_formed_font_bit_for_bit() {
        let tables = [
            (b"head", vec![0; 54]),
            (
                b"loca",
                (0..200).flat_map(|i: u16| (i * 7).to_be_bytes()).collect(),
            ),
            (b"post", vec![1, 2, 3]),
        ];
        let tables = tables.map(|(tag, table)| (Tag::new(tag), table.into()));
        let face = Sfnt {
            version: 0x0001_0000,
            tables: tables.into(),
        };
        // Stored in another order than the directory's.
        let order = face
            .tables
            .iter()
            .rev()
            .map(|(&tag, table)| (tag, &**table));
        let font = write_in_order(std::slice::from_ref(&face), order).unwrap();
        let file = to_woff(&font, 0).unwrap();
        assert_eq!(unpack(&file).unwrap(), font);
        assert_eq!(u32_at(&file, 8), Ok(file.len() as u32));
        assert_eq!(u32_at(&file, 16), Ok(font.len() as u32));
        // The last table of the directory is stored first, and as it is.
        let post = HEADER + 2 * RECORD;
        let field = |at| u32_at(&file, post + at).unwrap() as usize;
        assert_eq!([4, 8, 12].map(field), [HEADER + 3 * RECORD, 3, 3]);
        assert_eq!(file[HEADER + 3 * RECORD..][..4], [1, 2, 3, 0]);
        // A face of a collection alone.
        let mut other = face.clone();
        other.tables.remove(&Tag::new(b"post"));
        let collection = write(&[face, other.clone()]).unwrap();
        let file = to_woff(&collection, 1).unwrap();
        assert_eq!(unpack(&file).unwrap(), write(&[other]).unwrap());
        assert!(to_woff(&collection, 2).is_err());
        // A font file that is not compressed is as it is.
        assert!(matches!(unpack(&font), Ok(Cow::Borrowed(same)) if same == font));
    }
}
