//! The Arabic shaper (`docs/design.md`, Shaping), for Arabic and Syriac:
//! each character's joining form ([`joining`](super::joining)) enables
//! its `isol`, `init`, `medi`, `fina`, `med2`, `fin2`, or `fin3` feature,
//! which the plan applies in the stages Microsoft's Arabic and Syriac
//! specifications order, as HarfBuzz's `hb-ot-shaper-arabic.cc` does.

use super::buffer::Buffer;
use super::joining::{self, Class};
use super::plan::Plan;

/// Sets each glyph's joining form, with `before` and `after` the joining
/// neighbours beyond the run, and enables the form's feature. O(n).
pub fn setup_masks(plan: &Plan, buffer: &mut Buffer, before: Option<Class>, after: Option<Class>) {
    joining::assign(buffer, before, after);
    for info in &mut buffer.info {
        info.mask |= plan.form_masks[usize::from(info.shaper)];
    }
}
