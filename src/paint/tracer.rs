//! The shapes that a picture fills and clips by, from its paths.

use super::{Affine, IDENTITY, Shape, StrokeStyle, apply};
use crate::outline::Command;
use crate::raster::FillRule;
use crate::raster::edges::form::Form;
use crate::raster::edges::trace::Trace;
use crate::stroke::{Room, TooLarge, stroke};

/// How far from the origin the pixels of a picture lie at most.
const REACH: f64 = 131_072.0;

/// What a path covers, `None` if nothing, or that it takes more bytes than it may.
pub(crate) type Traced = Result<Option<Shape>, TooLarge>;

/// Makes shapes one after another in the same memory.
#[derive(Debug, Default)]
pub(crate) struct Tracer {
    trace: Trace,
    shape: Shape,
}

/// What a shape may take: it needs to be right only in the pixels of an `area`,
/// if there is one, and may have so many `bytes`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Within {
    pub area: Option<[f64; 4]>,
    pub bytes: usize,
}

impl Within {
    /// All of a picture, however large.
    #[cfg(test)]
    pub const ALL: Within = Within {
        area: None,
        bytes: usize::MAX,
    };

    fn area(&self) -> [f64; 4] {
        self.area
            .unwrap_or([-REACH, -REACH, REACH, REACH])
            .map(|v| v.clamp(-REACH, REACH))
    }
}

impl Tracer {
    /// Creates a tracer reusing an existing [`Trace`]'s memory. O(1).
    pub fn with_trace(trace: Trace) -> Tracer {
        Tracer {
            trace,
            shape: Shape::default(),
        }
    }

    /// Returns its [`Trace`] for reuse. O(1).
    pub fn into_trace(self) -> Trace {
        self.trace
    }

    /// Mutable access to its reusable [`Trace`]. O(1).
    pub fn trace_mut(&mut self) -> &mut Trace {
        &mut self.trace
    }

    /// Forms a shape directly from the already-traced and numbered contents of
    /// [`Tracer::trace_mut`] under `to` (which must satisfy
    /// [`crate::raster::edges::cut::fits_direct`]). O(as for [`Shape::set`]).
    pub fn fill_traced(&mut self, to: &Affine, rule: FillRule, within: Within) -> Traced {
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let whole = shape.set(
            trace,
            &to.map(|v| v as f32),
            rule,
            within.bytes / Form::EIGHT,
        );
        self.traced(whole)
    }

    /// The clip area for `within`. O(1).
    pub fn area(within: Within) -> [f64; 4] {
        within.area()
    }

    /// What `commands` fill under `rule`, taken to pixels by `to`, and what
    /// finding overlapping curves took. O(as for [`Shape::fill_within`]).
    pub fn fill(
        &mut self,
        commands: &[Command],
        to: &Affine,
        rule: FillRule,
        within: Within,
    ) -> (u64, Traced) {
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let whole = shape.fill_within(trace, commands, to, rule, within.area(), within.bytes);
        let work = u64::from(self.trace.work());
        (work, self.traced(whole))
    }

    /// What a rectangle `[x0, y0, x1, y1]` covers under `transform`. O(1).
    pub fn rectangle(
        &mut self,
        [x0, y0, x1, y1]: [f64; 4],
        transform: &Affine,
        within: Within,
    ) -> Traced {
        let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
        let [first, rest @ ..] = corners.map(|p| apply(transform, p).map(|v| v as f32));
        let [a, b, c] = rest.map(Command::Line);
        let commands = [Command::Move(first), a, b, c];
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let whole = shape.fill_convex_within(
            trace,
            &commands,
            &IDENTITY,
            FillRule::NonZero,
            within.area(),
            within.bytes,
        );
        self.traced(whole)
    }

    /// What `commands` stroked in `style` cover, as [`stroke`] says, and the work
    /// that the stroke took, more than `most` where it stopped at that. O(as there).
    pub fn stroke(
        &mut self,
        commands: &[Command],
        style: &StrokeStyle,
        transform: &Affine,
        scale: [f64; 2],
        within: Within,
        most: u64,
    ) -> Result<(u64, Option<Shape>), TooLarge> {
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let room = Room {
            area: within.area(),
            bytes: within.bytes,
            work: most,
        };
        let work = stroke(commands, style, transform, scale, &room, trace)?;
        let whole = shape.set_pixels(trace, FillRule::NonZero, room.bytes);
        Ok((work, self.traced(whole)?))
    }

    /// What `commands` fill under `rule`, taken to pixels by `to`, stored
    /// in-place in `self.shape` without cloning. Returns `(work, Ok(non_empty))`
    /// or `(work, Err(TooLarge))`. Caller must call [`Self::recycle`] after
    /// reading [`Self::shape_ref`]. O(as for [`Shape::fill_within`]).
    pub fn fill_in_place(
        &mut self,
        commands: &[Command],
        to: &Affine,
        rule: FillRule,
        within: Within,
    ) -> (u64, Result<bool, TooLarge>) {
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let whole = shape.fill_within(trace, commands, to, rule, within.area(), within.bytes);
        let work = u64::from(self.trace.work());
        let [left, top, right, bottom] = shape.reach();
        let some = right > left && bottom > top;
        if !whole || !some {
            shape.form.give(&mut self.trace);
        }
        (work, if whole { Ok(some) } else { Err(TooLarge) })
    }

    /// Forms a shape in-place from [`Tracer::trace_mut`] under `to` without
    /// cloning. Caller must call [`Self::recycle`] when `Ok(true)` is returned.
    /// O(as for [`Shape::set`]).
    pub fn fill_traced_in_place(
        &mut self,
        to: &Affine,
        rule: FillRule,
        within: Within,
    ) -> Result<bool, TooLarge> {
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let whole = shape.set(
            trace,
            &to.map(|v| v as f32),
            rule,
            within.bytes / Form::EIGHT,
        );
        let [left, top, right, bottom] = shape.reach();
        let some = right > left && bottom > top;
        if !whole || !some {
            shape.form.give(&mut self.trace);
        }
        if whole { Ok(some) } else { Err(TooLarge) }
    }

    /// What `commands` stroked in `style` cover, stored in-place in
    /// `self.shape` without cloning. Caller must call [`Self::recycle`] when
    /// `Ok((_, true))` is returned. O(as for [`stroke`]).
    pub fn stroke_in_place(
        &mut self,
        commands: &[Command],
        style: &StrokeStyle,
        transform: &Affine,
        scale: [f64; 2],
        within: Within,
        most: u64,
    ) -> Result<(u64, bool), TooLarge> {
        let (trace, shape) = (&mut self.trace, &mut self.shape);
        let room = Room {
            area: within.area(),
            bytes: within.bytes,
            work: most,
        };
        let work = stroke(commands, style, transform, scale, &room, trace)?;
        let whole = shape.set_pixels(trace, FillRule::NonZero, room.bytes);
        let [left, top, right, bottom] = shape.reach();
        let some = right > left && bottom > top;
        if !whole || !some {
            shape.form.give(&mut self.trace);
        }
        if whole {
            Ok((work, some))
        } else {
            Err(TooLarge)
        }
    }

    /// Borrows the in-place shape produced by [`Self::fill_in_place`],
    /// [`Self::fill_traced_in_place`], or [`Self::stroke_in_place`]. O(1).
    #[inline(always)]
    pub fn shape_ref(&self) -> &Shape {
        &self.shape
    }

    /// Returns the in-place shape's piece buffer back to the trace for reuse.
    /// O(1).
    #[inline(always)]
    pub fn recycle(&mut self) {
        self.shape.form.give(&mut self.trace);
    }

    /// Its shape, if that is `whole`, and its memory back to the trace. O(p) for p
    /// pieces.
    fn traced(&mut self, whole: bool) -> Traced {
        let shape = &mut self.shape;
        let [left, top, right, bottom] = shape.reach();
        let some = right > left && bottom > top;
        let traced = whole.then(|| some.then(|| shape.clone()));
        shape.form.give(&mut self.trace);
        traced.ok_or(TooLarge)
    }
}
