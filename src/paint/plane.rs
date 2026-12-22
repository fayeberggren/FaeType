//! Values over a window of device pixels, such as a layer's colour or a
//! clip's coverage, zero everywhere else, or only the window, where what
//! they take is counted and nothing draws.

use super::Bounds;

#[derive(Clone, Debug, Default)]
pub(super) struct Plane<T> {
    window: Bounds,
    /// The window's rows, top to bottom, or none where they only count.
    values: Vec<T>,
}

/// One row of a plane.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row<'a, T> {
    /// The device pixel of its first value.
    x0: i32,
    values: &'a [T],
}

impl<T: Copy + Default> Row<'_, T> {
    /// The value at `x`, zero outside the row. O(1).
    pub fn at(&self, x: i32) -> T {
        // Left of it, past any row's length.
        let index = x.wrapping_sub(self.x0) as u32 as usize;
        self.values.get(index).copied().unwrap_or_default()
    }
}

impl<T: Copy + Default> Plane<T> {
    /// Zeros over `window`. O(p) for its p pixels.
    pub fn new(window: Bounds) -> Plane<T> {
        Plane {
            window,
            values: vec![T::default(); window.area() as usize],
        }
    }

    /// One over `window` that holds no values, which only count. O(1).
    pub fn counted(window: Bounds) -> Plane<T> {
        Plane {
            window,
            values: Vec::new(),
        }
    }

    /// Makes it zeros over `window`, in the memory it has. O(p) for its p
    /// pixels.
    pub fn reset(&mut self, window: Bounds) {
        self.window = window;
        self.values.clear();
        self.values.resize(window.area() as usize, T::default());
    }

    pub fn window(&self) -> Bounds {
        self.window
    }

    /// The bytes its values take, or would.
    pub fn bytes(&self) -> u64 {
        self.window.area() * size_of::<T>() as u64
    }

    /// Its rows, top to bottom.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Its rows, top to bottom, each with its `y`; none where they only
    /// count. O(1), and for each row.
    pub fn rows_mut(&mut self) -> impl Iterator<Item = (i32, &mut [T])> {
        let width = self.window.width().max(1);
        (self.window.y0..).zip(self.values.chunks_exact_mut(width))
    }

    /// The row at `y`, empty outside the window. O(1).
    pub fn row(&self, y: i32) -> Row<'_, T> {
        let width = self.window.width();
        let values = if y >= self.window.y0 && y < self.window.y1 {
            let start = (y - self.window.y0) as usize * width;
            &self.values[start..start + width]
        } else {
            &[]
        };
        Row {
            x0: self.window.x0,
            values,
        }
    }

    /// The values from `x0` to `x1` of the row at `y`, all within the
    /// window. O(1).
    pub fn span(&self, y: i32, x0: i32, x1: i32) -> &[T] {
        &self.values[self.range(y, x0, x1)]
    }

    /// [`Self::span`], to write. O(1).
    pub fn span_mut(&mut self, y: i32, x0: i32, x1: i32) -> &mut [T] {
        let range = self.range(y, x0, x1);
        &mut self.values[range]
    }

    /// Where [`Self::span`] lies in the values. O(1).
    fn range(&self, y: i32, x0: i32, x1: i32) -> std::ops::Range<usize> {
        let start = (y - self.window.y0) as usize * self.window.width();
        let from = start + (x0 - self.window.x0) as usize;
        from..from + (x1 - x0) as usize
    }

    /// Keeps the values over `window` only, which lies within its own.
    /// O(p) for the p pixels kept.
    pub fn crop(&mut self, window: Bounds) {
        let own = std::mem::replace(&mut self.window, window);
        if window == own || self.values.is_empty() {
            return;
        }
        let width = window.width();
        for (row, y) in (window.y0..window.y1).enumerate() {
            let from = (y - own.y0) as usize * own.width() + (window.x0 - own.x0) as usize;
            self.values.copy_within(from..from + width, row * width);
        }
        self.values.truncate(window.area() as usize);
        self.values.shrink_to_fit();
    }
}
