//! Tab stops (`docs/design.md`, Paragraph layout, step 3): a tab draws nothing
//! and advances to the next stop of its line, as CSS Text 3's preserved tabs do
//! (4.1.2). The stops lie at the multiples of eight advances of U+0020 from the
//! line's start, `tab-size`'s initial value (4.2), in the first face, size, and
//! letter spacing of the text's first span, which stands for the paragraph's
//! own style. CSS measures them from the edge of the block that holds the line,
//! which is the line's start where it is aligned to it; elsewhere the line's
//! place follows from its width, tabs included, so the stops move with the
//! line.

use crate::face::FaceInstance;
use crate::shape::{Direction, ShapeCache};

use super::shaped::{pixels, shape_alone};
use super::{Style, spacing};

/// The spaces a tab stop is wide.
const SPACES: f64 = 8.0;

/// The tab stops of a layout's lines: none where text has no advance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct TabStops {
    /// The distance in pixels between two stops.
    every: f64,
    /// The least advance of a tab: one closer to the next stop takes the
    /// stop after it.
    least: f64,
}

impl TabStops {
    /// The stops of a layout whose first span has `style` and the first
    /// face `face`, the characters they are measured by shaped through
    /// `cache`: half the advance of U+0030, `0.5ch`, is the least, or a
    /// quarter of the size where the face lacks it. O(1).
    pub fn new(cache: &mut ShapeCache, style: &Style, face: Option<&FaceInstance>) -> TabStops {
        let Some(face) = face else {
            return TabStops::default();
        };
        let mut advance = |text| {
            let alone = shape_alone(cache, face, style, text, Direction::LeftToRight);
            f64::from(alone.advance)
        };
        let (space, zero) = (advance(" "), advance("0"));
        TabStops {
            every: SPACES * (space + 2.0 * f64::from(spacing::half(style))),
            least: match face.glyph('0') {
                Some(_) => zero / 2.0,
                None => f64::from(pixels(style)) / 4.0,
            },
        }
    }

    /// The advance of a tab that starts `x` pixels past its line's start,
    /// in logical order. O(1).
    pub fn advance(&self, x: f64) -> f32 {
        if self.every <= 0.0 {
            return 0.0;
        }
        let next = ((x / self.every).floor() + 1.0) * self.every;
        let distance = next - x;
        if distance < self.least {
            (distance + self.every) as f32
        } else {
            distance as f32
        }
    }
}
