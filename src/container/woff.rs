//! Font files of WOFF 1.0 files (W3C WOFF).

use super::super::tables::{Reader, Result, Tag, u16_at};
use super::write::write_in_order;
use super::{Face, woff};

/// The lengths of a WOFF file's header and of a record of its directory.
const HEADER: usize = 44;
const RECORD: usize = 20;

/// The WOFF file `data` as an sfnt, its tables in the order that they have
/// in the file. O(t log t + n) for t tables and n bytes of the sfnt.
pub fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    let decoded = woff(data, &|_| true)?;
    let tables = decoded.tables.into_iter();
    let face = Face {
        version: decoded.flavor,
        tables: tables
            .map(|table| (table.tag, table.data.expect("every table decoded")))
            .collect(),
    };
    let mut reader = Reader::at(data, HEADER)?;
    let mut order = Vec::with_capacity(face.tables.len());
    for _ in 0..u16_at(data, 12)? {
        let tag = reader.tag()?;
        order.push((reader.u32()?, tag));
        reader.skip(RECORD - 8)?;
    }
    order.sort_by_key(|&(offset, _)| offset);
    let tables = order
        .iter()
        .map(|(_, tag): &(u32, Tag)| (*tag, &*face.tables[tag]));
    write_in_order(std::slice::from_ref(&face), tables)
}
