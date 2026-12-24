//! A picture's layers while its steps run, whether to draw it or only to
//! count what it takes of its limits.

use super::pixels::{Block, Plane};
use super::{Bounds, Error, MEMORY, Work};

/// The open layers, the picture's own first, and what the picture takes.
#[derive(Debug, Default)]
pub(super) struct Canvas {
    pub layers: Vec<Layer>,
    /// The bytes of the layers, a filter's images, and what the picture's
    /// images take of [`MEMORY`].
    pub live: u64,
    /// The most that was.
    pub peak: u64,
    pub work: Work,
    /// The most bytes that may live at once.
    pub memory: u64,
    /// Whether planes hold values, to draw, or only count.
    pub draws: bool,
}

/// A layer, whose pixels exist once something draws into it.
#[derive(Debug, Default)]
pub(super) struct Layer {
    pub window: Bounds,
    pub plane: Plane<Block>,
}

impl Canvas {
    /// One without layers for a picture that may take `work` and [`MEMORY`].
    /// O(1).
    pub fn new(work: Work) -> Canvas {
        Canvas {
            work,
            memory: MEMORY,
            ..Canvas::default()
        }
    }

    /// One without layers and without limits. O(1).
    pub fn unlimited() -> Canvas {
        let limit = u64::MAX;
        Canvas {
            work: Work { spent: 0, limit },
            memory: u64::MAX,
            ..Canvas::default()
        }
    }

    /// Charges `bytes` against the memory. O(1).
    pub fn charge(&mut self, bytes: u64) -> Result<(), Error> {
        self.live += bytes;
        self.peak = self.peak.max(self.live);
        if self.live > self.memory {
            Err(Error::Memory)
        } else {
            Ok(())
        }
    }

    /// Takes `bytes`, freed, off the charge. O(1).
    pub fn release(&mut self, bytes: u64) {
        self.live -= bytes;
    }

    /// Transparent pixels over `window`, their bytes charged. O(p) for its p
    /// pixels, or O(1) to count.
    pub fn plane(&mut self, window: Bounds) -> Result<Plane<Block>, Error> {
        self.charge(Plane::<Block>::size(&window))?;
        Ok(if self.draws {
            Plane::new(window)
        } else {
            Plane::counted(window)
        })
    }

    /// Opens a layer over `window`. O(1).
    pub fn open(&mut self, window: Bounds) {
        self.layers.push(Layer {
            window,
            plane: Plane::default(),
        });
    }

    /// The pixels of the top layer, made when it has none yet. O(p) for its p
    /// pixels, or O(1) to count.
    pub fn top(&mut self) -> Result<&mut Plane<Block>, Error> {
        let top = self.layers.len() - 1;
        let Layer { window, plane } = &self.layers[top];
        if plane.window().is_empty() && !window.is_empty() {
            self.layers[top].plane = self.plane(*window)?;
        }
        Ok(&mut self.layers[top].plane)
    }

    /// Closes the top layer and gives its pixels. O(1).
    pub fn close(&mut self) -> Plane<Block> {
        self.layers.pop().expect("an open layer").plane
    }
}
