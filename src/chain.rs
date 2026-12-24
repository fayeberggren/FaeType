//! A style's fallback chain: what discovery finds and keeps for a family list,
//! and paragraph layout tries for each cluster.

use std::sync::LazyLock;

use crate::color;
use crate::face::FaceInstance;

/// A face of a chain, opened when it is first asked for.
#[derive(Debug)]
pub(crate) struct Late {
    /// Whether it has colour glyphs ([`color::has_color`]).
    pub colour: bool,
    face: LazyLock<Option<FaceInstance>, Open>,
}

type Open = Box<dyn FnOnce() -> Option<FaceInstance> + Send>;

impl Late {
    /// The face that `open` gives, with `colour` glyphs or not.
    pub fn new(colour: bool, open: impl FnOnce() -> Option<FaceInstance> + Send + 'static) -> Late {
        let face = LazyLock::new(Box::new(open) as Open);
        Late { colour, face }
    }

    /// The face; `None` when it does not load. O(1) after the first time.
    pub fn get(&self) -> Option<&FaceInstance> {
        self.face.as_ref()
    }
}

/// One open already. O(log t) for t tables.
impl From<FaceInstance> for Late {
    fn from(face: FaceInstance) -> Late {
        Late::new(color::has_color(face.face()), || Some(face))
    }
}

/// The faces a run of one script tries for a cluster of one presentation:
/// its chain, and the faces emoji presentation tries after the chain's colour
/// faces.
#[derive(Debug)]
pub(crate) struct Chain {
    /// The style's first face: what matching gives, else the chain's
    /// first, else the first face of the collection that loads.
    first: Option<Late>,
    pub faces: Vec<Late>,
    pub emoji: Vec<Late>,
}

impl Chain {
    pub fn new(first: Option<Late>, faces: Vec<Late>, emoji: Vec<Late>) -> Chain {
        Chain {
            first,
            faces,
            emoji,
        }
    }

    /// The style's first face that loads. O(1) after the first time.
    pub fn first(&self) -> Option<&FaceInstance> {
        self.first.iter().chain(&self.faces).find_map(Late::get)
    }
}
