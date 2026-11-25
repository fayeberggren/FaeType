//! Text segmentation: extended grapheme clusters, words, and sentences
//! (UAX #29), and line break opportunities (UAX #14). The UAX #29 iterators
//! yield every boundary as a byte offset in increasing order, from 0 to the
//! text's length, or nothing for empty text, so the boundaries partition
//! the text; the line breaker yields each opportunity after the start.

mod grapheme;
mod line;
mod sentence;
mod word;

pub use grapheme::{Graphemes, graphemes, next_grapheme_boundary};
pub use line::{Break, LineBreaks, line_breaks};
pub use sentence::{Sentences, sentences};
pub use word::{Words, words};
