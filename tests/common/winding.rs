//! Lines that ought to enclose what others fill, checked against the exact
//! windings of both, by the union's unit tests and the outline suite.

type P = [i32; 2];

/// 1 in the fixed point of [`crossings`].
const ONE: i128 = 1 << 40;

/// The lines that cross the middle of the strip below the height `y`, from
/// left to right: where, to 2⁻⁴⁰ of a unit, and what each adds to the
/// winding. O(n log n) for n lines.
fn crossings(lines: &[[P; 2]], y: i32) -> Vec<(i128, i32)> {
    let mut out = Vec::new();
    for &[a, b] in lines {
        let (step, a, b) = if a[1] < b[1] { (1, a, b) } else { (-1, b, a) };
        if (a[1]..b[1]).contains(&y) {
            let d = |p: i32, q: i32| i128::from(p) - i128::from(q);
            let across = (2 * d(y, a[1]) + 1) * d(b[0], a[0]) * ONE;
            let x = i128::from(a[0]) * ONE + across.div_euclid(2 * d(b[1], a[1]));
            out.push((x, step));
        }
    }
    out.sort_unstable();
    out
}

/// Checks that `lines` enclose once what `own`, closed polygons' edges,
/// fill, the windings that `filled` picks: that their winding is 1 there and
/// 0 elsewhere, but for half a unit beside each edge. It is looked at just
/// above and below every height where an end of a line of either lies, and
/// halfway between two. O(h × n log n) for h heights and n lines of both.
pub fn check(own: &[[P; 2]], lines: &[[P; 2]], filled: impl Fn(i32) -> bool) -> Result<(), String> {
    let mut heights: Vec<i32> = own.iter().chain(lines).flatten().map(|p| p[1]).collect();
    heights.sort_unstable();
    heights.dedup();
    for pair in heights.windows(2) {
        for y in [pair[0], pair[0].midpoint(pair[1]), pair[1] - 1] {
            let (own, lines) = (crossings(own, y), crossings(lines, y));
            let (mut wrong, mut truth, mut winding, mut last) = (0, 0, 0, 0);
            let (mut from, mut to) = (own.iter().peekable(), lines.iter().peekable());
            while let Some(x) = [from.peek(), to.peek()]
                .into_iter()
                .flatten()
                .map(|c| c.0)
                .min()
            {
                let off = i32::from(filled(truth)) - winding;
                wrong += (x - last) * i128::from(off.abs());
                last = x;
                while let Some((_, step)) = from.next_if(|crossing| crossing.0 == x) {
                    truth += step;
                }
                while let Some((_, step)) = to.next_if(|crossing| crossing.0 == x) {
                    winding += step;
                }
            }
            if winding != 0 {
                return Err(format!("open at height {y}"));
            }
            if wrong > ONE * (own.len() as i128 + 2) / 2 {
                let wrong = wrong as f64 / ONE as f64;
                return Err(format!("wrong on {wrong} units at height {y}"));
            }
        }
    }
    Ok(())
}
