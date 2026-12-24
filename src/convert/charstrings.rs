//! Type 2 charstrings of outlines (Adobe TN 5177, and OpenType 1.9.1's
//! CFF2 chapter): each contour in the operators that take the fewest bytes,
//! and as subroutines those whose bytes repeat, or that make a charstring
//! longer than it may be.

use std::collections::HashSet;
use std::collections::hash_map::{Entry, HashMap};
use std::ops::Range;

use super::shape::{Grid, Shape, Verb};
use crate::outline::Point;
use crate::outline::cff::{CFF_STACK, CFF2_STACK};

/// An outline as charstrings draw it: on a grid, in the direction CFF
/// fills, with lines and cubic curves alone, no segment of no length, and
/// no line that only closes a contour.
#[derive(Debug, PartialEq)]
pub struct Drawing {
    /// Of these, [`Verb::Quad`] is none.
    verbs: Vec<Verb>,
    /// How far each layer's points lie from the one before, x and y in
    /// turn: at the default location, then for each of `regions` what it
    /// adds.
    steps: Vec<Vec<i32>>,
    pub regions: Vec<u16>,
    /// The bits of a step below the font unit.
    grid: u32,
}

/// The verbs of [`raised`] points.
fn turned(verbs: &[Verb]) -> Vec<Verb> {
    let mut out = Vec::with_capacity(verbs.len() + 1);
    for contour in verbs.chunk_by(|_, next| *next != Verb::Move) {
        out.extend([Verb::Move, Verb::Line]);
        out.extend(contour[1..].iter().rev().map(|verb| match verb {
            Verb::Quad => Verb::Cubic,
            verb => *verb,
        }));
    }
    out
}

/// The `points` of `verbs` in a layer, `scale` times as large, with curves of
/// the third degree alone, each contour closed by a line and turned round.
/// O(p) for p points.
fn raised(verbs: &[Verb], points: &[Point], scale: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(3 * points.len());
    let mut points = (points.iter()).map(|point| point.map(|value| f64::from(value) * scale));
    let mut next = || points.next().expect("a point for each verb");
    let mut contour = 0;
    let mut close = |out: &mut Vec<[f64; 2]>| {
        if let Some(&start) = out.get(contour) {
            out.push(start);
            out[contour..].reverse();
        }
        contour = out.len();
    };
    for verb in verbs {
        match verb {
            Verb::Move => {
                close(&mut out);
                out.push(next());
            }
            Verb::Line => out.push(next()),
            Verb::Quad => {
                let start = out[out.len() - 1];
                let (control, end) = (next(), next());
                let toward = |from: [f64; 2]| {
                    [0, 1].map(|axis| from[axis] + (control[axis] - from[axis]) * 2.0 / 3.0)
                };
                out.extend([toward(start), toward(end), end]);
            }
            Verb::Cubic => out.extend([next(), next(), next()]),
        }
    }
    close(&mut out);
    out
}

impl Drawing {
    /// The drawing of `shape` on a grid of 2^`grid` points to the font unit,
    /// `None` where a step passes the 16 bits a charstring's number has
    /// before its fraction, or its variations pass [`MAX_DRAWN`]. The work on
    /// its layers joins `work`. O(p × (l + s)) for p points in the l layers that
    /// [`MAX_DRAWN`] has room for, and their s shares.
    pub fn new(shape: &Shape, grid: u32, work: &mut u64) -> Option<Drawing> {
        let scale = f64::from(1u32 << grid);
        let verbs = turned(&shape.verbs);
        // Whether the step to a point is sure to be drawn where it varies: not
        // one to a contour's start, or that a line may close it by.
        let drawn: Vec<bool> = (verbs.iter().zip(verbs.iter().skip(1).chain([&Verb::Move])))
            .flat_map(|(verb, next)| {
                let ends = *verb == Verb::Line && *next == Verb::Move;
                std::iter::repeat_n(*verb != Verb::Move && !ends, verb.points())
            })
            .collect();
        let mut varied = vec![[false; 2]; drawn.len()];
        // How many layers move the first point alone, and so take part.
        let mut on_grid = Grid::new(shape);
        let first = |layer: &usize| {
            let point = shape.points(*layer, 0..shape.count().min(1));
            let place = point.map(|point| point.map(|value| f64::from(value) * scale));
            on_grid.next(place.collect(), work).is_some()
        };
        let least = (0..shape.layers.len()).filter(first).count();
        let mut on_grid = Grid::new(shape);
        let mut layers: Vec<Vec<[i32; 2]>> = Vec::new();
        let mut regions = Vec::new();
        for layer in 0..shape.layers.len() {
            let points: Vec<Point> = shape.points(layer, 0..shape.count()).collect();
            let points = raised(&shape.verbs, &points, scale);
            let Some(mut steps) = on_grid.next(points, work) else {
                continue;
            };
            let mut last = [0; 2];
            for step in &mut steps {
                let point = *step;
                *step = [point[0] - last[0], point[1] - last[1]];
                last = point;
            }
            layers.push(steps);
            if layer == 0 {
                continue;
            }
            regions.push(shape.regions[layer - 1]);
            let mut count = 0;
            let steps = layers[layers.len() - 1].iter();
            for ((varied, drawn), step) in varied.iter_mut().zip(&drawn).zip(steps) {
                for axis in 0..2 {
                    varied[axis] |= *drawn && step[axis] != 0;
                    count += usize::from(varied[axis]);
                }
            }
            // Each of these takes a byte or more in every layer.
            if count * layers.len().max(least) > MAX_DRAWN {
                return None;
            }
        }
        let mut drawing = Drawing {
            verbs: Vec::new(),
            steps: vec![Vec::new(); layers.len()],
            regions,
            grid,
        };
        drawing.keep(&verbs, &layers);
        let limit = 1i64 << (15 + grid);
        let fits = |&step: &i32| (-limit..limit).contains(&step.into());
        (drawing.steps.iter().flatten().all(fits)).then_some(drawing)
    }

    /// Appends the segments of `verbs`, whose steps in each layer `layers` has,
    /// without those that change nothing: one of no length, a line that ends
    /// its contour, as the contour ends where it starts, and a contour that has
    /// no other. The next contour starts from the last point kept. O(p × l) for p
    /// points in l layers.
    fn keep(&mut self, verbs: &[Verb], layers: &[Vec<[i32; 2]>]) {
        let mut skipped = vec![[0; 2]; layers.len()];
        let mut at = 0;
        for contour in verbs.chunk_by(|_, next| *next != Verb::Move) {
            let start = self.verbs.len();
            for (place, &verb) in contour.iter().enumerate() {
                let range = at..at + verb.points();
                at = range.end;
                let ends = place + 1 == contour.len() && verb == Verb::Line;
                let moves =
                    |layer: &Vec<[i32; 2]>| layer[range.clone()] != [[0; 2]; 3][..range.len()];
                let kept = verb == Verb::Move || !ends && layers.iter().any(moves);
                if kept {
                    self.verbs.push(verb);
                }
                for ((steps, layer), skipped) in self.steps.iter_mut().zip(layers).zip(&mut skipped)
                {
                    if !kept {
                        *skipped = add(*skipped, layer[at - 1]);
                    } else if verb == Verb::Move {
                        steps.extend(add(std::mem::take(skipped), layer[at - 1]));
                    } else {
                        steps.extend(layer[range.clone()].as_flattened());
                    }
                }
            }
            if self.verbs.len() == start + 1 {
                self.verbs.pop();
                for (steps, skipped) in self.steps.iter_mut().zip(&mut skipped) {
                    let from = steps.len() - 2;
                    *skipped = add(*skipped, [steps[from], steps[from + 1]]);
                    steps.truncate(from);
                }
            }
        }
    }
}

fn add(a: [i32; 2], b: [i32; 2]) -> [i32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// The bytes of a charstring's number `value`, in units of 2^−`grid`. O(1).
fn size(value: i32, grid: u32) -> u32 {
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
const MAX_BYTES: usize = 0xffff;

/// The bytes a charstring may have with those of the subroutines it calls.
/// Each number and each operator takes one or more, and HarfBuzz 15.2 draws a
/// glyph up to about the 200.000th of them.
const MAX_DRAWN: usize = 3 * MAX_BYTES;

/// The most bytes of a call to a subroutine: its number's and the operator's.
const MAX_CALL: usize = 4;

const VSINDEX: u8 = 15;
const BLEND: u8 = 16;
const RETURN: u8 = 11;
const ENDCHAR: u8 = 14;
const RMOVETO: u8 = 21;
const HMOVETO: u8 = 22;
const VMOVETO: u8 = 4;
const CALLGSUBR: u8 = 29;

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

/// The charstrings of a font's glyphs, one after another.
#[derive(Debug, Default)]
pub struct Charstrings {
    code: Vec<u8>,
    /// Where each ends.
    ends: Vec<usize>,
    /// Where the segments of their contours lie, all but the move to the
    /// start of each, in order.
    contours: Vec<Range<usize>>,
    /// Those of them in charstrings that pass [`MAX_BYTES`].
    long: Vec<Range<usize>>,
}

/// Objects of an INDEX, one after another, and where each ends.
#[derive(Debug, Default)]
pub struct Objects {
    pub bytes: Vec<u8>,
    pub ends: Vec<usize>,
}

/// The work of a segment, in units of [`crate::outline::Work`]: that of
/// [`plan`], and that of each layer of its steps. Measured.
const PLANNED: u64 = 50;
const WRITTEN: u64 = 10;

impl Charstrings {
    /// Appends the charstring of `drawing`, or of nothing: for CFF where
    /// `width` is one, its difference from `nominalWidthX`, unless it is the
    /// default; for CFF2, which has no widths, where `width` is `None`, its
    /// regions being those of the item variation data `vsindex`. Appends
    /// nothing, and the answer is false, where its variations have it pass
    /// [`MAX_BYTES`], its contours as subroutines, or [`MAX_DRAWN`] with these.
    /// The work joins `work`. O(p × (o + r)) for p points, r regions, and the o
    /// operands an operator takes at most.
    pub fn push(
        &mut self,
        drawing: Option<&Drawing>,
        width: Option<Option<i32>>,
        vsindex: u16,
        work: &mut u64,
    ) -> bool {
        let (start, contours) = (self.code.len(), self.contours.len());
        if let Some(Some(width)) = width {
            number(&mut self.code, width, 0);
        }
        if let Some(drawing) = drawing {
            if vsindex != 0 {
                number(&mut self.code, vsindex.into(), 0);
                self.code.push(VSINDEX);
            }
            self.draw(drawing, work);
            let own = &self.contours[contours..];
            let called = own.iter().map(|own| own.len().saturating_sub(MAX_CALL));
            let drawn = self.code.len() - start;
            let fits = drawn <= MAX_DRAWN
                && drawn - called.sum::<usize>() <= MAX_BYTES
                && own.iter().all(|own| own.len() < MAX_BYTES);
            if !fits && !drawing.regions.is_empty() {
                self.code.truncate(start);
                self.contours.truncate(contours);
                return false;
            }
            // CFF's has another byte, the operator that ends it.
            if drawn >= MAX_BYTES {
                self.long.extend_from_slice(&self.contours[contours..]);
            }
        }
        if width.is_some() {
            self.code.push(ENDCHAR);
        }
        self.ends.push(self.code.len());
        true
    }

    /// The bytes of the charstrings so far. O(1).
    pub fn bytes(&self) -> usize {
        self.code.len()
    }

    /// Appends the contours of `drawing`. O(as for [`Charstrings::push`]).
    fn draw(&mut self, drawing: &Drawing, work: &mut u64) {
        let (verbs, steps, grid) = (&drawing.verbs, &drawing.steps, &drawing.grid);
        let out = &mut self.code;
        // Whether each step varies, whether it is 0 whatever the location, and
        // its bytes with those of its deltas.
        let count = steps[0].len();
        let varied: Vec<bool> = (0..count)
            .map(|step| steps[1..].iter().any(|steps| steps[step] != 0))
            .collect();
        let still: Vec<bool> = (0..count)
            .map(|step| steps.iter().all(|steps| steps[step] == 0))
            .collect();
        let costs: Vec<u32> = (0..count)
            .map(|step| {
                let layers = if varied[step] { steps } else { &steps[..1] };
                layers.iter().map(|steps| size(steps[step], *grid)).sum()
            })
            .collect();
        let operands = |out: &mut Vec<u8>, operands: &[usize]| {
            blend(out, operands, steps, *grid, &varied);
        };
        // The contours drawn, by their segments' verbs and steps.
        let mut drawn = HashMap::<_, Range<usize>>::new();
        let mut at = 0;
        for contour in verbs.chunk_by(|_, next| *next != Verb::Move) {
            let start = match (still[at], still[at + 1]) {
                (_, true) => (&[at][..], HMOVETO),
                (true, false) => (&[at + 1][..], VMOVETO),
                (false, false) => (&[at, at + 1][..], RMOVETO),
            };
            operands(out, start.0);
            out.push(start.1);
            at += 2;
            let first = out.len();
            // The steps of each segment.
            let from = at;
            let segments: Vec<Range<usize>> = (contour[1..].iter())
                .map(|verb| {
                    let steps = at..at + 2 * verb.points();
                    at = steps.end;
                    steps
                })
                .collect();
            let own: Vec<&[i32]> = steps.iter().map(|steps| &steps[from..at]).collect();
            let known = match drawn.entry((&contour[1..], own)) {
                Entry::Occupied(known) => {
                    out.extend_from_within(known.get().clone());
                    self.contours.push(first..out.len());
                    continue;
                }
                Entry::Vacant(new) => new,
            };
            *work += segments.len() as u64 * (PLANNED + WRITTEN * steps.len() as u64);
            for (draw, run) in plan(&segments, &still, &varied, &costs) {
                let (draw, code) = DRAWS[draw];
                let mut list = Vec::with_capacity(CFF_STACK);
                for (place, steps) in segments[run].iter().enumerate() {
                    let (own, _) = (draw.operands(place, &still[steps.clone()]))
                        .expect("a segment of the plan's run");
                    list.extend(own.iter().map(|step| steps.start + step));
                }
                operands(out, &list);
                out.push(code);
            }
            known.insert(first..out.len());
            self.contours.push(first..out.len());
        }
    }

    /// The charstrings, and the global subroutines they call: the contours
    /// that repeat, where that takes fewer bytes, and those of a charstring
    /// that passes [`MAX_BYTES`], for CFF2 without the operator that ends
    /// each. O(b + c log c) for b bytes and c contours.
    pub fn finish(self, cff2: bool) -> [Objects; 2] {
        let mut repeats: HashMap<&[u8], (usize, usize)> = HashMap::new();
        for (place, range) in self.contours.iter().enumerate() {
            let entry = repeats.entry(&self.code[range.clone()]);
            entry.or_insert((0, place)).0 += 1;
        }
        let long = self.long.iter().map(|range| &self.code[range.clone()]);
        let long: HashSet<&[u8]> = long.filter(|code| code.len() > MAX_CALL).collect();
        // A subroutine takes its offset of four bytes at most and its last
        // operator.
        let mut chosen: Vec<(usize, usize, &[u8])> = (repeats.into_iter())
            .filter(|(code, (uses, _))| {
                long.contains(code) || (uses - 1) * code.len() > MAX_CALL * uses + 5
            })
            .map(|(code, (uses, first))| (uses, first, code))
            .collect();
        // Those called most have the shortest numbers.
        chosen.sort_by_key(|&(uses, first, _)| (std::cmp::Reverse(uses), first));
        chosen.truncate(usize::from(u16::MAX));
        let bias = match chosen.len() {
            ..1240 => 107,
            1240..33_900 => 1131,
            _ => 32_768,
        };
        // The numbers near 0 take one byte, and those up to 1.131 two.
        let mut numbers: Vec<i32> = (0..chosen.len() as i32).map(|at| at - bias).collect();
        numbers.sort_by_key(|number| number.unsigned_abs());
        let calls: HashMap<&[u8], i32> = (chosen.iter().zip(&numbers))
            .map(|(&(_, _, code), &number)| (code, number))
            .collect();
        let mut by_number: Vec<(i32, &[u8])> = (calls.iter())
            .map(|(&code, &number)| (number, code))
            .collect();
        by_number.sort_by_key(|&(number, _)| number);
        let mut subroutines = Objects::default();
        for (_, code) in by_number {
            subroutines.bytes.extend(code);
            if !cff2 {
                subroutines.bytes.push(RETURN);
            }
            subroutines.ends.push(subroutines.bytes.len());
        }
        let mut charstrings = Objects::default();
        let mut contours = self.contours.iter().peekable();
        let mut at = 0;
        for &end in &self.ends {
            while let Some(range) = contours.next_if(|range| range.end <= end) {
                charstrings.bytes.extend(&self.code[at..range.start]);
                let code = &self.code[range.clone()];
                match calls.get(code) {
                    Some(&call) => {
                        number(&mut charstrings.bytes, call, 0);
                        charstrings.bytes.push(CALLGSUBR);
                    }
                    None => charstrings.bytes.extend(code),
                }
                at = range.end;
            }
            charstrings.bytes.extend(&self.code[at..end]);
            at = end;
            charstrings.ends.push(charstrings.bytes.len());
        }
        [charstrings, subroutines]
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
                (run.operands <= CFF_STACK).then_some((run, next))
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

/// Appends the `operands` of one operator, places in the layers of `steps`,
/// those that are `varied` through `blend`, as many at once as the stack
/// takes. O(o × l) for o operands and l layers.
fn blend(out: &mut Vec<u8>, operands: &[usize], steps: &[Vec<i32>], grid: u32, varied: &[bool]) {
    let deltas = steps.len() - 1;
    let mut at = 0;
    while at < operands.len() {
        // Those from here to blend: one that does not vary between two that
        // do goes with them where its deltas take no more bytes than a
        // second `blend` with its count.
        let room = (CFF2_STACK - 1 - at) / (deltas + 1);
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
            number(out, steps[0][step], grid);
        }
        if count > 0 {
            for &step in run {
                for steps in &steps[1..] {
                    number(out, steps[step], grid);
                }
            }
            number(out, count as i32, 0);
            out.push(BLEND);
        }
        at += run.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::{Command, Hints, IDENTITY, MAX_WORK, Pen, Work, cff as outline};
    use crate::tables::cff::Cff;

    /// The charstring of `shape` alone.
    fn alone(shape: &Shape) -> Vec<u8> {
        let mut charstrings = Charstrings::default();
        let drawing = on_grid(shape, 0).unwrap();
        charstrings.push(Some(&drawing), None, 0, &mut 0);
        charstrings.code
    }

    fn on_grid(shape: &Shape, grid: u32) -> Option<Drawing> {
        Drawing::new(shape, grid, &mut 0)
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
    fn a_layer_that_rounds_to_nothing_goes() {
        let shape = lines(&[[0.0, 0.0], [0.0, 50.0], [100.0, 50.0]]);
        let shape = varied(shape, vec![[0.3, 0.0]; 3], 3);
        assert_eq!(on_grid(&shape, 0).unwrap().regions, []);
        assert_eq!(on_grid(&shape, 1).unwrap().regions, [3]);
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let far = lines(&[[-20_000.0, 0.0], [0.0, 9.0], [20_000.0, 0.0]]);
        assert_eq!(on_grid(&far, 0), None);
    }

    #[test]
    fn a_charstring_past_its_bytes_is_not_appended() {
        let points: Vec<Point> = (0..12_000)
            .map(|at| [(at % 90) as f32, (at / 90) as f32])
            .collect();
        let by = points
            .iter()
            .map(|&[x, y]| [x * 200.0 + y, x * 200.0])
            .collect();
        let still = on_grid(&lines(&points), 0).unwrap();
        let varied = on_grid(&varied(lines(&points), by, 0), 0).unwrap();
        let mut charstrings = Charstrings::default();
        assert!(!charstrings.push(Some(&varied), None, 0, &mut 0));
        assert_eq!((charstrings.bytes(), charstrings.contours.len()), (0, 0));
        assert!(charstrings.push(Some(&still), None, 0, &mut 0));
        assert!((1..=MAX_BYTES).contains(&charstrings.bytes()));
    }

    #[test]
    fn variations_past_what_is_drawn_stop_the_drawing() {
        // 1.000 points of which each varies on both axes with each of 100
        // regions.
        let points: Vec<Point> = (1..=1000).map(|at| [at as f32, (at % 7) as f32]).collect();
        let mut shape = lines(&points);
        for region in 0..100 {
            let by = points.iter().map(|&[x, y]| [x * 9.0, y * 9.0]);
            shape = varied(shape, by.collect(), region);
        }
        let mut work = 0;
        assert_eq!(Drawing::new(&shape, 0, &mut work), None);
        // Two layers, of which the second passes the limit.
        assert!(work < 3 * 1000 * 5, "{work}");
    }

    #[test]
    fn a_contour_that_repeats_is_planned_once() {
        let square = [[0.0, 0.0], [0.0, 50.0], [50.0, 50.0], [50.0, 0.0]];
        let mut shape = lines(&square);
        for _ in 1..5 {
            shape.verbs.extend_from_within(..4);
            let next = shape.layers[0].len() - 4;
            let next: Vec<Point> = (shape.layers[0][next..].iter())
                .map(|at| at.map(|value| value + 60.0))
                .collect();
            shape.layers[0].extend(next);
        }
        let [one, five] = [lines(&square), shape].map(|shape| {
            let (mut charstrings, mut work) = (Charstrings::default(), 0);
            let drawing = on_grid(&shape, 0).unwrap();
            charstrings.push(Some(&drawing), None, 0, &mut work);
            (charstrings, work)
        });
        assert_eq!(one.1, five.1);
        let contours = &five.0.contours;
        assert_eq!(contours.len(), 5);
        for contour in contours {
            assert_eq!(
                five.0.code[contour.clone()],
                one.0.code[one.0.contours[0].clone()]
            );
        }
    }

    #[test]
    fn a_charstring_past_its_bytes_calls_its_contours() {
        // Three different contours, which take the bytes together.
        let mut shape = Shape {
            layers: vec![Vec::new()],
            ..Shape::default()
        };
        for contour in 1..4 {
            let points = (0..9000).map(|at| [(at % 90 * contour) as f32, (at / 90) as f32]);
            let own = lines(&points.collect::<Vec<Point>>());
            shape.verbs.extend(own.verbs);
            shape.layers[0].extend(&own.layers[0]);
        }
        let by = (shape.layers[0].iter())
            .map(|&[x, y]| [x * 90.0 + y, x])
            .collect();
        let drawing = on_grid(&varied(shape, by, 0), 0).unwrap();
        let mut charstrings = Charstrings::default();
        assert!(charstrings.push(Some(&drawing), None, 0, &mut 0));
        let bytes = charstrings.bytes();
        assert!(bytes > MAX_BYTES);
        let [charstrings, subroutines] = charstrings.finish(true);
        assert_eq!(subroutines.ends.len(), 3);
        assert!(charstrings.bytes.len() < 100);
        assert!(charstrings.bytes.len() + subroutines.bytes.len() >= bytes);
    }

    #[test]
    fn the_width_and_the_end_of_a_charstring_count_among_its_bytes() {
        let mut most = 0;
        for more in 0..10 {
            // Two contours of a byte or so a step, up to the bound and past it.
            let mut shape = Shape {
                layers: vec![Vec::new()],
                ..Shape::default()
            };
            for count in [16_000, 16_583 + more] {
                let points = (0..count).map(|at| [(at % 90) as f32, (at / 90) as f32]);
                let own = lines(&points.collect::<Vec<Point>>());
                shape.verbs.extend(own.verbs);
                shape.layers[0].extend(&own.layers[0]);
            }
            let drawing = on_grid(&shape, 0).unwrap();
            let mut charstrings = Charstrings::default();
            charstrings.push(Some(&drawing), Some(Some(2000)), 0, &mut 0);
            most = most.max(charstrings.bytes());
            let [charstrings, _] = charstrings.finish(false);
            assert!(charstrings.bytes.len() <= MAX_BYTES, "{more}");
        }
        assert!(most > MAX_BYTES);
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
            on_grid(&lines(&points), 0).unwrap()
        };
        let mut charstrings = Charstrings::default();
        for place in [0.0, 5.0, 200.0] {
            for number in 1..=1500 {
                charstrings.push(Some(&star(number, place)), Some(None), 0, &mut 0);
            }
        }
        let plain = charstrings.bytes();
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
            let mut alone = Charstrings::default();
            alone.push(Some(&star(number, place)), Some(None), 0, &mut 0);
            let (alone, _) = super::super::cff::cff(alone, &fields);
            assert_eq!(drawn(&table, glyph), drawn(&alone, 0), "glyph {glyph}");
        }
    }
}
