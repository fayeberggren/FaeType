//! Places in a variable face's design space, for the suites that check its
//! glyphs there.

use faetype::face::Face;
use faetype::tables::Tag;
use faetype::tables::var::Axis;

/// How many places inside each variable face's design space are checked.
pub const INSIDE: usize = 16;

/// [`INSIDE`] places spread evenly over the design space of `axes`, none
/// for a face without axes. Along axis i of a, the places step by g⁻ⁱ of
/// its range, i from 1, for the g with gᵃ⁺¹ = g + 1: the additive
/// recurrence that generalises the golden ratio's. O(a) a place.
pub fn inside(axes: &[Axis]) -> Vec<Vec<(Tag, f32)>> {
    if axes.is_empty() {
        return Vec::new();
    }
    let power = 1.0 / (axes.len() as f32 + 1.0);
    let g = (0..32).fold(1.0f32, |g, _| (g + 1.0).powf(power));
    let at = |place: usize| {
        let along = |(i, axis): (usize, &Axis)| {
            let part = (0.5 + place as f32 / g.powi(i as i32 + 1)).fract();
            (axis.tag, axis.min + (axis.max - axis.min) * part)
        };
        axes.iter().enumerate().map(along).collect()
    };
    (1..=INSIDE).map(at).collect()
}

/// Each axis's extremes and each named instance of `face`, none for a face
/// without axes. O(a × n) for a axes and n named instances.
pub fn extremes(face: &Face) -> Vec<Vec<(Tag, f32)>> {
    let axes = face.axes();
    let ends = |axis: &Axis| [vec![(axis.tag, axis.min)], vec![(axis.tag, axis.max)]];
    let named = face.named_instances().iter().map(|instance| {
        let tags = axes.iter().map(|axis| axis.tag);
        tags.zip(instance.coordinates.iter().copied()).collect()
    });
    axes.iter().flat_map(ends).chain(named).collect()
}
