//! Transforms of the plane in `f64`: what places outlines, strokes, and paints.

/// A 2 × 3 transform, (x, y) ↦ (a x + c y + e, b x + d y + f), as
/// `[a, b, c, d, e, f]`.
pub type Affine = [f64; 6];

pub const IDENTITY: Affine = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The point `p` under `m`. O(1).
pub fn apply(m: &Affine, [x, y]: [f64; 2]) -> [f64; 2] {
    [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
}

/// `m` after `n`: the transform that applies `n`, then `m`. O(1).
pub fn multiply(m: &Affine, n: &Affine) -> Affine {
    [
        m[0] * n[0] + m[2] * n[1],
        m[1] * n[0] + m[3] * n[1],
        m[0] * n[2] + m[2] * n[3],
        m[1] * n[2] + m[3] * n[3],
        m[0] * n[4] + m[2] * n[5] + m[4],
        m[1] * n[4] + m[3] * n[5] + m[5],
    ]
}

/// The inverse of `m`, `None` when it collapses the plane or is not
/// finite: a determinant within 10⁻¹² of its scale. O(1).
pub fn invert(m: &Affine) -> Option<Affine> {
    let det = m[0] * m[3] - m[1] * m[2];
    let scale = m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
    if !det.is_finite() || !scale.is_finite() || det.abs() <= 1e-12 * scale {
        return None;
    }
    let (a, b, c, d) = (m[3] / det, -m[1] / det, -m[2] / det, m[0] / det);
    let inverse = [a, b, c, d, -(a * m[4] + c * m[5]), -(b * m[4] + d * m[5])];
    inverse.iter().all(|v| v.is_finite()).then_some(inverse)
}

/// The transform's largest singular value: how far it stretches a unit
/// vector at most. O(1).
pub(crate) fn largest_stretch(t: &Affine) -> f64 {
    let [a, b, c, d, _, _] = *t;
    let sum = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    ((sum + (sum * sum - 4.0 * det * det).max(0.0).sqrt()) * 0.5).sqrt()
}
