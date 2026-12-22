//! What the vector forms of [`glyf_points`](super::glyf_points) share: how a
//! point's flag says where its deltas lie, as tables they look up 8 points
//! at once.

/// The bits of a point's kind on an axis: those of its flag shifted right by
/// 1 for x and by 2 for y. Bit 0 is set for a delta of one byte, its
/// magnitude; bit 3 then marks it positive, and else marks a delta of 0,
/// which takes no byte where any other takes a word.
pub(super) const KIND: u8 = 9;

/// The bytes a delta takes, by its kind.
pub(super) const SIZES: [u8; 16] = by_kind(2, 1, 0, 1);
/// What to add to where a delta ends in a window of 16 bytes to find its low
/// byte, and its high one, by its kind: past the window for one it has not.
pub(super) const LOW: [u8; 16] = by_kind(0xff, 0xff, 0x80, 0xff);
pub(super) const HIGH: [u8; 16] = by_kind(0xfe, 0x80, 0x80, 0x80);
/// The sign that the stored delta takes, by its kind, as a signed byte.
pub(super) const SIGNS: [u8; 16] = by_kind(1, 0xff, 1, 1);

/// A table by kind: of a delta stored as a word, of a byte subtracted, of a
/// delta of 0, and of a byte added.
const fn by_kind(word: u8, less: u8, none: u8, more: u8) -> [u8; 16] {
    let mut table = [0; 16];
    table[0] = word;
    table[1] = less;
    table[8] = none;
    table[9] = more;
    table
}
