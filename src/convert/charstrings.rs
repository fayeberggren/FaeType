//! Type 2 charstrings of outlines (Adobe TN 5177, and OpenType 1.9.1's
//! CFF2 chapter): each contour in the operators that take the fewest bytes, or,
//! where it comes again at another place, as it was.

use std::array::from_fn;
use std::collections::HashMap;
use std::ops::Range;

use super::cubics::Contour;
use super::shape::{Key, Shape, Verb};
use super::subroutines::{self, ALONE, NOTHING, NUMBER, OPERATOR, Objects, SHARED};
use crate::outline::cff::{CFF_STACK, CFF2_STACK};

/// The bytes of a charstring's number `value`, in units of 2^−`grid`. O(1).
pub fn size(value: i32, grid: u32) -> u32 {
    if value & ((1 << grid) - 1) != 0 {
        return 5;
    }
    match (value >> grid).unsigned_abs() {
        0..=107 => 1,
        108..=1131 => 2,
        _ => 3,
    }
}

/// Appends the number `value`, in units of 2^−`grid` and of 16 bits before
/// its fraction. O(1).
pub fn number(out: &mut Vec<u8>, value: i32, grid: u32) {
    if value & ((1 << grid) - 1) != 0 {
        out.push(255);
        out.extend((value << (16 - grid)).to_be_bytes());
        return;
    }
    let value = value >> grid;
    match value {
        -107..=107 => out.push((value + 139) as u8),
        108..=1131 => out.extend(((value - 108) as u16 + (247 << 8)).to_be_bytes()),
        -1131..=-108 => out.extend(((-value - 108) as u16 + (251 << 8)).to_be_bytes()),
        _ => {
            out.push(28);
            out.extend((value as i16).to_be_bytes());
        }
    }
}

/// The bytes a charstring or a subroutine may have (OpenType 1.9.1, the CFF2
/// chapter).
pub const MAX_BYTES: usize = 0xffff;

/// The bytes a charstring may have with those of the subroutines it calls.
/// Each number and each operator takes one or more, and HarfBuzz 15.2 draws a
/// glyph up to about the 200.000th of them.
const MAX_DRAWN: usize = 3 * MAX_BYTES;

/// The most operands of an operator, with room beside them for the number of a
/// subroutine that has the operator.
const OPERANDS: usize = CFF_STACK - 1;

const VSINDEX: u8 = 15;
const BLEND: u8 = 16;
const RMOVETO: u8 = 21;
const HMOVETO: u8 = 22;
const VMOVETO: u8 = 4;

/// An operator that draws a run of segments, and of those that alternate,
/// or that start and end alike, whether the first starts upright.
#[derive(Clone, Copy)]
enum Draw {
    Lines,
    Curves,
    CurvesLine,
    LinesCurve,
    LinesInTurn(bool),
    CurvesInTurn(bool),
    CurvesAlong(bool),
}

/// Each with its number.
const DRAWS: [(Draw, u8); 10] = [
    (Draw::Lines, 5),
    (Draw::LinesInTurn(false), 6),
    (Draw::LinesInTurn(true), 7),
    (Draw::Curves, 8),
    (Draw::CurvesLine, 24),
    (Draw::LinesCurve, 25),
    (Draw::CurvesAlong(true), 26),
    (Draw::CurvesAlong(false), 27),
    (Draw::CurvesInTurn(true), 30),
    (Draw::CurvesInTurn(false), 31),
];

/// Whether a run may end with a segment and go on after it.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    Either,
    More,
    End,
}

impl Draw {
    /// Which of its own steps the segment at `place` of a run gives the
    /// operator, in order, `still` telling which are 0; `None` where the run
    /// cannot take it. A line has two steps and a curve six. O(1).
    #[inline]
    fn operands(self, place: usize, still: &[bool]) -> Option<(&'static [usize], Next)> {
        use Next::{Either, End, More};
        const LINE: &[usize] = &[0, 1];
        const CURVE: &[usize] = &[0, 1, 2, 3, 4, 5];
        let (first, curve) = (place == 0, still.len() == 6);
        Some(match self {
            Draw::Lines if !curve => (LINE, Either),
            Draw::LinesCurve if !curve => (LINE, More),
            Draw::LinesCurve if !first => (CURVE, End),
            Draw::Curves if curve => (CURVE, Either),
            Draw::CurvesLine if curve => (CURVE, More),
            Draw::CurvesLine if !first => (LINE, End),
            Draw::LinesInTurn(upright) if !curve => match upright ^ (place % 2 == 1) {
                false if still[1] => (&[0], Either),
                true if still[0] => (&[1], Either),
                _ => return None,
            },
            Draw::CurvesInTurn(upright) if curve => match upright ^ (place % 2 == 1) {
                false if still[1] && still[4] => (&[0, 2, 3, 5], Either),
                false if still[1] => (&[0, 2, 3, 5, 4], End),
                true if still[0] && still[5] => (&[1, 2, 3, 4], Either),
                true if still[0] => (&[1, 2, 3, 4, 5], End),
                _ => return None,
            },
            Draw::CurvesAlong(false) if curve && still[5] => match (still[1], first) {
                (true, _) => (&[0, 2, 3, 4], Either),
                (false, true) => (&[1, 0, 2, 3, 4], Either),
                _ => return None,
            },
            Draw::CurvesAlong(true) if curve && still[4] => match (still[0], first) {
                (true, _) => (&[1, 2, 3, 5], Either),
                (false, true) => (&[0, 1, 2, 3, 5], Either),
                _ => return None,
            },
            _ => return None,
        })
    }
}

/// The most contours, times their layers, that are [`Known`] at once.
const KNOWN: usize = 1 << 16;

/// A contour of a charstring.
#[derive(Debug)]
struct Known {
    symbols: Symbols,
    bytes: u32,
    /// Where [`Charstrings::ends`] has its own.
    ends: u32,
    /// Whether any curve took the place of several.
    redrawn: bool,
}

/// Where the symbols of a contour are, without those of the way to its start: at
/// a place of a glyph, and so many, or, where it came again, among
/// [`Charstrings::shared`].
#[derive(Clone, Copy, Debug)]
enum Symbols {
    Own { glyph: u32, start: u32, count: u32 },
    Shared(u32),
}

/// The charstrings of a font's glyphs, one after another: on a grid, in the
/// direction CFF fills, with lines and cubic curves alone.
#[derive(Debug, Default)]
pub struct Charstrings {
    /// The symbols of each, as [`subroutines`] has them, and those of contours that
    /// came again.
    glyphs: Vec<Vec<u32>>,
    shared: Vec<Vec<u32>>,
    /// How many these are.
    count: usize,
    /// The symbols of the one in the making, and the bytes that it draws.
    symbols: Vec<u32>,
    bytes: usize,
    /// The one drawn last, for its room.
    contour: Contour,
    /// The contours so far, by their [`Shape::key`].
    known: HashMap<Key, Known>,
    /// Where each layer of these starts and ends, from the grid's place at or
    /// before the first of its points.
    ends: Vec<[[i32; 2]; 2]>,
    /// The bits of a number below the font unit, and how far a curve may lie from
    /// those that it takes the place of.
    grid: u32,
    tolerance: f64,
}

/// The work of a segment, in units of [`crate::outline::Work`]: that of
/// [`plan`], and that of each layer of its steps, with all that is done to their
/// symbols. The way to the start of a contour takes as much. Measured.
const PLANNED: u64 = 13;
const WRITTEN: u64 = 40;

impl Charstrings {
    /// None yet, on a grid of 2^`grid` points to the font unit, with curves within
    /// `tolerance` of those that they take the place of.
    pub fn new(grid: u32, tolerance: f64) -> Charstrings {
        Charstrings {
            grid,
            tolerance,
            ..Charstrings::default()
        }
    }

    /// Appends the number `value`, in units of the grid. O(1).
    fn number(&mut self, value: i32) {
        self.symbols.push(NUMBER.wrapping_add_signed(value));
        self.bytes += size(value, self.grid) as usize;
    }

    /// Appends the operator `code`. O(1).
    fn operator(&mut self, code: u8) {
        self.symbols.push(OPERATOR + u32::from(code));
        self.bytes += 1;
    }

    /// Appends the charstring of `shape`, or of nothing: for CFF where
    /// `width` is one, its difference from `nominalWidthX`, unless it is the
    /// default; for CFF2, which has no widths, where `width` is `None`, its
    /// regions being those of the item variation data `vsindex`. The answer is
    /// whether a curve took the place of several, and `None`, with nothing
    /// appended, where a step passes the 16 bits that a number has before its
    /// fraction, or the variations have it pass [`MAX_DRAWN`]. The work joins
    /// `work`. O(p × (l + s + o)) for p points in l layers with s shares, and the o
    /// operands an operator takes at most.
    pub fn push(
        &mut self,
        shape: Option<&Shape>,
        width: Option<Option<i32>>,
        vsindex: u16,
        work: &mut u64,
    ) -> Option<bool> {
        self.symbols.clear();
        self.bytes = 0;
        if let Some(Some(width)) = width {
            self.number(width << self.grid);
        }
        if vsindex != 0 {
            self.number(i32::from(vsindex) << self.grid);
            self.operator(VSINDEX);
        }
        let redrawn = shape.map_or(Some(false), |shape| self.draw(shape, work));
        if redrawn.is_some() {
            self.count += self.symbols.len();
            self.glyphs.push(self.symbols.as_slice().into());
        } else {
            let glyph = self.glyphs.len() as u32;
            let own = |known: &Known| matches!(known.symbols, Symbols::Own { glyph: at, .. } if at == glyph);
            *work += self.known.len() as u64;
            self.known.retain(|_, known| !own(known));
        }
        redrawn
    }

    /// The bytes that the charstrings so far take here, with as many to find what
    /// repeats in them. O(1).
    pub fn bytes(&self) -> usize {
        2 * size_of::<u32>() * self.count
    }

    /// Appends the contours of `shape`. O(as for [`Charstrings::push`]).
    fn draw(&mut self, shape: &Shape, work: &mut u64) -> Option<bool> {
        let scale = f64::from(1u32 << self.grid);
        let mut contour = std::mem::take(&mut self.contour);
        let mut redrawn = false;
        // Where each layer is.
        let mut last = vec![[0; 2]; shape.layers.len()];
        let mut first = Vec::new();
        for (verbs, range) in shape.contours() {
            shape.read(range, &mut contour.points, work)?;
            *work += PLANNED + WRITTEN * contour.points.len() as u64;
            let key = shape.key(verbs, &contour.points, scale);
            first.clear();
            first.extend(contour.points.iter().map(|points| {
                let place = |value: f64| (value * scale).floor() as i32;
                points[0].map(place)
            }));
            if let Some(&Known {
                ends,
                redrawn: anew,
                ..
            }) = self.known.get(&key)
            {
                let ends = self.ends[ends as usize..].iter().zip(&first);
                let place = |(ends, first): (&[[i32; 2]; 2], &[i32; 2])| {
                    (ends.map(|end| from_fn(|axis| first[axis] + end[axis]))).to_vec()
                };
                let ends: Vec<Vec<[i32; 2]>> = ends.map(place).collect();
                self.start(&self.steps(&ends, 1, &last)?);
                (last.iter_mut().zip(&ends)).for_each(|(last, ends)| *last = ends[1]);
                self.repeat(key);
                redrawn |= anew;
            } else {
                shape.rise(&mut contour.points, work);
                let anew = contour.draw(shape, verbs, self.grid, self.tolerance, work);
                redrawn |= anew;
                let layers = shape.wholes(&contour.drawn, scale);
                // A line that ends the contour goes, as this ends where it starts.
                let line = usize::from(contour.verbs.ends_with(&[Verb::Line]));
                let count = layers[0].len() - line;
                let steps = self.steps(&layers, count, &last)?;
                let verbs = &contour.verbs[..contour.verbs.len() - line];
                let Some((start, bytes)) = self.contour(verbs, &steps, work) else {
                    continue;
                };
                (last.iter_mut().zip(&layers)).for_each(|(last, layer)| *last = layer[count - 1]);
                if self.ends.len() + layers.len() > KNOWN {
                    self.known.clear();
                    self.ends.clear();
                }
                let ends = self.ends.len() as u32;
                self.ends
                    .extend(layers.iter().zip(&first).map(|(layer, first)| {
                        [0, count - 1].map(|at| from_fn(|axis| layer[at][axis] - first[axis]))
                    }));
                let known = Known {
                    symbols: Symbols::Own {
                        glyph: self.glyphs.len() as u32,
                        start: start as u32,
                        count: (self.symbols.len() - start) as u32,
                    },
                    bytes: (self.bytes - bytes) as u32,
                    ends,
                    redrawn: anew,
                };
                self.known.insert(key, known);
            }
            if !shape.regions.is_empty() && self.bytes > MAX_DRAWN {
                return None;
            }
        }
        self.contour = contour;
        Some(redrawn)
    }

    /// How far each of the first `count` points of `layers` lies from the one
    /// before, x and y in turn, and the first of each from its `last`. `None` where
    /// that passes the 16 bits a number has before its fraction. O(p × l) for p
    /// points in l layers.
    fn steps(
        &self,
        layers: &[Vec<[i32; 2]>],
        count: usize,
        last: &[[i32; 2]],
    ) -> Option<Vec<Vec<i32>>> {
        let limit = 1u32 << (15 + self.grid);
        let mut all = 0;
        let steps = layers.iter().zip(last).map(|(layer, &last)| {
            let mut last = last;
            let steps = layer[..count].iter().map(|&point| {
                let step = [point[0] - last[0], point[1] - last[1]];
                last = point;
                all |= step[0].wrapping_add_unsigned(limit) as u32;
                all |= step[1].wrapping_add_unsigned(limit) as u32;
                step
            });
            steps.collect::<Vec<[i32; 2]>>().into_flattened()
        });
        let steps = steps.collect();
        (all < 2 * limit).then_some(steps)
    }

    /// Appends the first of `steps`, to the start of a contour. O(l) for l layers.
    fn start(&mut self, steps: &[Vec<i32>]) {
        let varied = [0, 1].map(|axis| steps[1..].iter().any(|steps| steps[axis] != 0));
        let still = [0, 1].map(|axis| steps[0][axis] == 0 && !varied[axis]);
        let (operands, code) = match still {
            [_, true] => (&[0][..], HMOVETO),
            [true, false] => (&[1][..], VMOVETO),
            [false, false] => (&[0, 1][..], RMOVETO),
        };
        self.blend(operands, steps, &varied);
        self.operator(code);
    }

    /// Appends the contour that `key` tells, after the way to its start. O(s) for
    /// its s symbols the first time that it comes again, and then O(1).
    fn repeat(&mut self, key: Key) {
        let known = self.known.get_mut(&key).expect("a contour that is known");
        let place = match known.symbols {
            Symbols::Shared(place) => place,
            Symbols::Own {
                glyph,
                start,
                count,
            } => {
                let place = self.shared.len() as u32;
                let glyph = self.glyphs.get_mut(glyph as usize);
                let glyph = glyph.unwrap_or(&mut self.symbols);
                let own = &mut glyph[start as usize - 1..][..count as usize + 1];
                self.shared.push(own[1..].to_vec());
                self.count += own.len();
                own[0] |= ALONE;
                own[1..].fill(NOTHING);
                own[1] = (SHARED + place) | ALONE;
                known.symbols = Symbols::Shared(place);
                place
            }
        };
        self.bytes += known.bytes as usize;
        *self.symbols.last_mut().expect("the way to its start") |= ALONE;
        self.symbols.push((SHARED + place) | ALONE);
    }

    /// Appends the contour of `verbs` whose points lie `steps` from each other,
    /// unless all its segments have no length, which are left out. The answer is
    /// where the symbols after the way to its start begin, and the bytes there.
    /// O(as for [`Charstrings::push`]).
    fn contour(
        &mut self,
        verbs: &[Verb],
        steps: &[Vec<i32>],
        work: &mut u64,
    ) -> Option<(usize, usize)> {
        // Whether each step varies, whether it is 0 whatever the location, and
        // its bytes with those of its deltas.
        let grid = self.grid;
        let mut varied = vec![false; steps[0].len()];
        for steps in &steps[1..] {
            varied
                .iter_mut()
                .zip(steps)
                .for_each(|(varied, step)| *varied |= *step != 0);
        }
        let all = steps[0].iter().zip(&varied);
        let still: Vec<bool> = all.map(|(step, varied)| *step == 0 && !varied).collect();
        let mut segments: Vec<Range<usize>> = Vec::with_capacity(verbs.len());
        let mut at = 2;
        for verb in verbs.iter().skip(1) {
            let steps = at..at + 2 * verb.points();
            at = steps.end;
            if still[steps.clone()].contains(&false) {
                segments.push(steps);
            }
        }
        if segments.is_empty() {
            return None;
        }
        let mut costs: Vec<u32> = steps[0].iter().map(|step| size(*step, grid)).collect();
        for steps in &steps[1..] {
            for ((cost, step), varied) in costs.iter_mut().zip(steps).zip(&varied) {
                *cost += if *varied { size(*step, grid) } else { 0 };
            }
        }
        *work += segments.len() as u64 * (PLANNED + WRITTEN * steps.len() as u64);
        self.start(steps);
        let start = (self.symbols.len(), self.bytes);
        for (draw, run) in plan(&segments, &still, &varied, &costs) {
            let (draw, code) = DRAWS[draw];
            let mut list = Vec::with_capacity(OPERANDS);
            for (place, steps) in segments[run].iter().enumerate() {
                let (own, _) = (draw.operands(place, &still[steps.clone()]))
                    .expect("a segment of the plan's run");
                list.extend(own.iter().map(|step| steps.start + step));
            }
            self.blend(&list, steps, &varied);
            self.operator(code);
        }
        Some(start)
    }

    /// Appends the `operands` of one operator, places in the layers of `steps`,
    /// those that are `varied` through `blend`, as many at once as the stack
    /// takes. O(o × l) for o operands and l layers.
    fn blend(&mut self, operands: &[usize], steps: &[Vec<i32>], varied: &[bool]) {
        let deltas = steps.len() - 1;
        let mut at = 0;
        while at < operands.len() {
            // Those from here to blend: one that does not vary between two that
            // do goes with them where its deltas take no more bytes than a
            // second `blend` with its count. There is room beside them for the
            // count, and for a subroutine's number as at [`OPERANDS`].
            let room = (CFF2_STACK - 2 - at) / (deltas + 1);
            let (mut count, mut end) = (0, at);
            while end < operands.len() && end - at < room {
                end += 1;
                if varied[operands[end - 1]] {
                    count = end - at;
                } else if count == 0 || (end - at - count) * deltas > 2 {
                    break;
                }
            }
            let run = &operands[at..at + count.max(1)];
            for &step in run {
                self.number(steps[0][step]);
            }
            if count > 0 {
                for &step in run {
                    for steps in &steps[1..] {
                        self.number(steps[step]);
                    }
                }
                self.number((count as i32) << self.grid);
                self.operator(BLEND);
            }
            at += run.len();
        }
    }

    /// The charstrings, and the global subroutines they call. O(as for
    /// [`subroutines::write`]).
    pub fn finish(self, cff2: bool) -> [Objects; 2] {
        drop((self.known, self.ends));
        subroutines::write(self.glyphs, self.shared, self.grid, cff2)
    }
}

/// A run of segments that one operator draws.
#[derive(Clone, Copy)]
struct Run {
    /// Its place in [`DRAWS`].
    draw: usize,
    start: usize,
    /// The bytes up to where it is.
    cost: u32,
    operands: usize,
    varied: bool,
}

/// The operators that draw a contour's `segments`, by their place in
/// [`DRAWS`], each with its run, in the fewest bytes but where one takes all
/// the operands it can. A segment's steps are 0 where `still`, and take
/// `costs` bytes, and two more go to the first of a run that is `varied`, for
/// `blend` and its count. O(s) for s segments.
fn plan(
    segments: &[Range<usize>],
    still: &[bool],
    varied: &[bool],
    costs: &[u32],
) -> Vec<(usize, Range<usize>)> {
    // The best run up to each segment's end, and of each operator the one that
    // may go on.
    let mut best: Vec<Run> = Vec::with_capacity(segments.len());
    let mut open = [None; DRAWS.len()];
    for (at, steps) in segments.iter().enumerate() {
        let before = best.last().map_or(0, |run| run.cost);
        let mut end = None::<Run>;
        let cost: u32 = costs[steps.clone()].iter().sum();
        let varies = varied[steps.clone()].contains(&true);
        for (draw, open) in open.iter_mut().enumerate() {
            let with = |mut run: Run| {
                let (own, next) = DRAWS[draw]
                    .0
                    .operands(at - run.start, &still[steps.clone()])?;
                // Those left out are 0, of one byte each.
                run.cost += cost - (steps.len() - own.len()) as u32;
                run.cost += if varies && !run.varied { 2 } else { 0 };
                run.varied |= varies;
                run.operands += own.len();
                (run.operands <= OPERANDS).then_some((run, next))
            };
            let new = Run {
                draw,
                start: at,
                cost: before + 1,
                operands: 0,
                varied: false,
            };
            let ahead = |run: &Run| run.cost <= new.cost + if run.varied { 2 } else { 0 };
            let run = match *open {
                Some(run) if ahead(&run) => with(run).or_else(|| with(new)),
                Some(run) => with(new).or_else(|| with(run)),
                None => with(new),
            };
            *open = run
                .filter(|(_, next)| *next != Next::End)
                .map(|(run, _)| run);
            if let Some((run, next)) = run
                && next != Next::More
                && end.is_none_or(|end| run.cost < end.cost)
            {
                end = Some(run);
            }
        }
        best.push(end.expect("an operator that takes any segment"));
    }
    let mut runs = Vec::new();
    let mut end = segments.len();
    while let Some(last) = end.checked_sub(1) {
        let run = best[last];
        runs.push((run.draw, run.start..end));
        end = run.start;
    }
    runs.reverse();
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::{Command, Hints, IDENTITY, MAX_WORK, Pen, Point, Work, cff as outline};
    use crate::tables::cff::Cff;

    /// The charstring of `shape` alone.
    fn alone(shape: &Shape) -> Vec<u8> {
        let mut charstrings = Charstrings::new(0, 0.5);
        charstrings.push(Some(shape), None, 0, &mut 0).unwrap();
        let [charstrings, _] = charstrings.finish(true);
        charstrings.bytes
    }

    /// A shape of one contour through `points`, by lines.
    fn lines(points: &[Point]) -> Shape {
        let mut verbs = vec![Verb::Line; points.len()];
        verbs[0] = Verb::Move;
        Shape {
            verbs,
            layers: vec![points.to_vec()],
            ..Shape::default()
        }
    }

    /// `shape` with a layer that moves its points `by`, in region `region`.
    fn varied(mut shape: Shape, by: Vec<Point>, region: u16) -> Shape {
        shape.layers.push(by);
        shape.regions.push(region);
        shape.shares.push(Vec::new());
        shape
    }

    #[test]
    fn numbers_take_the_fewest_bytes() {
        let bytes = |value, grid| {
            let mut out = Vec::new();
            number(&mut out, value, grid);
            assert_eq!(out.len(), size(value, grid) as usize, "{value} / 2^{grid}");
            out
        };
        assert_eq!(bytes(0, 0), [139]);
        assert_eq!(bytes(107, 0), [246]);
        assert_eq!(bytes(-107, 0), [32]);
        assert_eq!(bytes(108, 0), [247, 0]);
        assert_eq!(bytes(1131, 0), [250, 255]);
        assert_eq!(bytes(-108, 0), [251, 0]);
        assert_eq!(bytes(-1131, 0), [254, 255]);
        assert_eq!(bytes(1132, 0), [28, 4, 108]);
        assert_eq!(bytes(-32_768, 0), [28, 128, 0]);
        assert_eq!(bytes(6, 2), [255, 0, 1, 128, 0]);
        assert_eq!(bytes(-2, 2), [255, 255, 255, 128, 0]);
        assert_eq!(bytes(-8, 2), [137]);
    }

    #[test]
    fn a_rectangle_takes_three_lines_in_turn() {
        let rectangle = lines(&[[0.0, 0.0], [0.0, 50.0], [100.0, 50.0], [100.0, 0.0]]);
        // 0 hmoveto, and 100 50 −100 hlineto, turned round.
        assert_eq!(alone(&rectangle), [139, 22, 239, 189, 39, 6]);
        // The line that closes it adds nothing, nor does a point twice.
        let twice = [
            [0.0, 0.0],
            [0.0, 50.0],
            [100.0, 50.0],
            [100.0, 50.0],
            [100.0, 0.0],
            [0.0, 0.0],
        ];
        assert_eq!(alone(&lines(&twice)), alone(&rectangle));
    }

    #[test]
    fn a_circle_takes_one_operator() {
        let (r, k) = (100.0, 55.0);
        let shape = Shape {
            verbs: [&[Verb::Move][..], &[Verb::Cubic; 4]].concat(),
            layers: vec![vec![
                [r, 0.0],
                [r, -k],
                [k, -r],
                [0.0, -r],
                [-k, -r],
                [-r, -k],
                [-r, 0.0],
                [-r, k],
                [-k, r],
                [0.0, r],
                [k, r],
                [r, k],
                [r, 0.0],
            ]],
            ..Shape::default()
        };
        let code = alone(&shape);
        // 100 hmoveto, then vhcurveto with four operands a curve.
        assert_eq!(code.len(), 2 + 16 + 1);
        assert_eq!(code[18], 30);
    }

    #[test]
    fn a_blend_takes_what_varies_with_what_lies_between() {
        let shape = lines(&[[0.0, 0.0], [0.0, 50.0], [100.0, 50.0], [100.0, 0.0]]);
        let shape = varied(shape, vec![[0.0; 2], [0.0; 2], [9.0, 0.0], [9.0, 0.0]], 3);
        // 0 hmoveto; 100 50 −100, their deltas 9 0 −9, 3 blend hlineto.
        let blend = [239, 189, 39, 148, 139, 130, 142, 16, 6];
        assert_eq!(alone(&shape), [&[139, 22][..], &blend].concat());
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let far = lines(&[[-20_000.0, 0.0], [0.0, 9.0], [20_000.0, 0.0]]);
        let mut charstrings = Charstrings::new(0, 0.5);
        assert_eq!(charstrings.push(Some(&far), None, 0, &mut 0), None);
        assert_eq!(charstrings.push(None, None, 0, &mut 0), Some(false));
    }

    #[test]
    fn variations_past_what_is_drawn_stop_the_drawing() {
        // 3.000 points in contours of 10, none like another, of which each varies on
        // both axes with each of 100 regions.
        let points: Vec<Point> = (1..=3000)
            .map(|at| [(at * at % 997) as f32, (at % 7) as f32])
            .collect();
        let mut still = lines(&points);
        still
            .verbs
            .iter_mut()
            .step_by(10)
            .for_each(|verb| *verb = Verb::Move);
        let mut shape = still.clone();
        for region in 0..100 {
            let by = points.iter().map(|&[x, y]| [x * 9.0, y * 9.0]);
            shape = varied(shape, by.collect(), region);
        }
        let mut charstrings = Charstrings::new(0, 0.5);
        let mut works = [0; 2];
        assert_eq!(charstrings.push(Some(&shape), None, 0, &mut works[0]), None);
        assert_eq!((charstrings.bytes(), charstrings.known.len()), (0, 0));
        shape.verbs.truncate(500);
        assert!(
            charstrings
                .push(Some(&shape), None, 0, &mut works[1])
                .is_some()
        );
        // The first contour that passes the limit is the last.
        assert!(works[0] < works[1] * 2, "{works:?}");
        assert!(charstrings.push(Some(&still), None, 0, &mut 0).is_some());
    }

    #[test]
    fn a_charstring_past_its_bytes_is_cut_into_subroutines() {
        // One contour whose steps hardly repeat, in more bytes than two hold.
        let points = (0..70_000u32).map(|at| {
            let part = |by: u32| (at.wrapping_mul(by) >> 16) as f32 / 8.0;
            [part(0x9e37_79b9).round(), part(0xd6e8_feb9).round()]
        });
        let shape = lines(&points.collect::<Vec<Point>>());
        for cff2 in [false, true] {
            let mut charstrings = Charstrings::new(0, 0.5);
            assert!(charstrings.push(Some(&shape), None, 0, &mut 0).is_some());
            // Beside one that is the same twice.
            assert!(charstrings.push(Some(&shape), None, 0, &mut 0).is_some());
            assert!(charstrings.bytes > 3 * MAX_BYTES, "{}", charstrings.bytes);
            for objects in charstrings.finish(cff2) {
                let starts = [0].into_iter().chain(objects.ends.iter().copied());
                let sizes = starts.zip(&objects.ends).map(|(start, end)| end - start);
                let most = sizes.max();
                assert!(most.unwrap() <= MAX_BYTES, "{most:?}");
            }
        }
    }

    /// The commands that glyph `glyph` of the `CFF ` table `data` draws.
    fn drawn(data: &[u8], glyph: u16) -> Vec<Command> {
        let cff = Cff::parse(data, false).unwrap();
        let source = outline::Source {
            data,
            cff: &cff,
            store: None,
            scalars: &[],
        };
        let mut commands = Vec::new();
        let mut pen = Pen::new(&mut commands, IDENTITY, 1000);
        let (mut hints, mut work) = (Hints::default(), Work::new(MAX_WORK));
        let mut scratch = Box::default();
        outline::outline_into(
            &source,
            glyph,
            &mut hints,
            &mut scratch,
            &mut pen,
            &mut work,
        )
        .unwrap();
        commands
    }

    #[test]
    fn contours_that_repeat_become_subroutines() {
        // Stars of many lines, 1.500 of them, each in three glyphs at three
        // places, so that the calls take numbers of one byte and of two.
        let star = |star: u16, x: f32| {
            let points: Vec<Point> = (0..14)
                .map(|at| {
                    let arm = f32::from(star % 40) + 300.0 * (at % 2) as f32;
                    [
                        x + arm * (at / 2) as f32,
                        f32::from(star / 40) * (at % 5) as f32,
                    ]
                })
                .collect();
            lines(&points)
        };
        let mut charstrings = Charstrings::new(0, 0.5);
        let mut plain = 0;
        for place in [0.0, 5.0, 200.0] {
            for number in 1..=1500 {
                charstrings.push(Some(&star(number, place)), Some(None), 0, &mut 0);
                plain += charstrings.bytes;
            }
        }
        let fields = super::super::cff::Fields {
            units_per_em: 1000,
            bounds: [0; 4],
            name: b"Stars".to_vec(),
            names: None,
            widths: [500, 500],
        };
        let (table, _) = super::super::cff::cff(charstrings, &fields);
        assert!(5 * table.len() < 3 * plain, "{} of {plain}", table.len());
        for glyph in [0, 1, 700, 1499, 1500, 2999, 3000, 4499] {
            let number = glyph % 1500 + 1;
            let place = [0.0, 5.0, 200.0][usize::from(glyph / 1500)];
            let mut alone = Charstrings::new(0, 0.5);
            alone.push(Some(&star(number, place)), Some(None), 0, &mut 0);
            let (alone, _) = super::super::cff::cff(alone, &fields);
            assert_eq!(drawn(&table, glyph), drawn(&alone, 0), "glyph {glyph}");
        }
    }

    #[test]
    fn a_known_contour_from_a_failed_glyph_still_counts_as_redrawn() {
        // Two smooth quadratics that join into one cubic, repeated in a glyph
        // that then fails on a far point, and reused alone in the next glyph.
        let curve = [
            [0.0, 0.0],
            [0.0, 100.0],
            [50.0, 175.0],
            [100.0, 250.0],
            [200.0, 300.0],
        ];
        let verbs = [Verb::Move, Verb::Quad, Verb::Quad];
        let one = Shape {
            verbs: verbs.to_vec(),
            layers: vec![curve.to_vec()],
            ..Shape::default()
        };
        let mut failing = Shape {
            verbs: [&verbs[..], &verbs, &[Verb::Move, Verb::Line]].concat(),
            layers: vec![[&curve[..], &curve, &[[-20_000.0, 0.0], [20_000.0, 0.0]]].concat()],
            ..Shape::default()
        };
        failing.layers[0][5..10]
            .iter_mut()
            .for_each(|point| point[0] += 10.0);
        let mut charstrings = Charstrings::new(0, 0.5);
        assert_eq!(charstrings.push(Some(&failing), None, 0, &mut 0), None);
        assert_eq!(charstrings.push(Some(&one), None, 0, &mut 0), Some(true));
    }
}
