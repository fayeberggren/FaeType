//! Hit-testing types: cursors and carets.

/// Which line a cursor at a soft line break belongs to: the line after
/// it (downstream) or the line before it (upstream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Affinity {
    #[default]
    Downstream,
    Upstream,
}

/// A position between grapheme clusters: a byte offset in the text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub offset: usize,
    pub affinity: Affinity,
}

/// A caret: a zero-width rectangle from the line's ascent to its descent,
/// at `x`, with the direction of the characters it stands beside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaretRect {
    pub x: f32,
    pub top: f32,
    pub height: f32,
    pub rtl: bool,
}

/// The carets of a cursor: `primary` where a character of the paragraph's
/// direction typed at the cursor would appear, and `secondary` at the
/// other position the cursor stands for, where the characters before and
/// after it lie apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Caret {
    pub primary: CaretRect,
    pub secondary: Option<CaretRect>,
}
