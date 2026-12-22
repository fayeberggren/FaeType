//! A style's fallback chain as face instances: what discovery finds and
//! keeps for a family list, and paragraph layout tries for each cluster.

use crate::color;
use crate::face::FaceInstance;

/// The faces a run of one script tries for a cluster of one presentation:
/// its chain, which of them have colour glyphs, and the faces emoji
/// presentation tries after the chain's colour faces.
#[derive(Debug)]
pub(crate) struct Chain {
    /// The style's first face: what matching gives, else the chain's
    /// first, else the first face of the collection that loads.
    pub first: Option<FaceInstance>,
    pub faces: Vec<FaceInstance>,
    pub colour: Vec<bool>,
    pub emoji: Vec<FaceInstance>,
}

impl Chain {
    /// `first`, `faces`, and `emoji`, with each face's colour test.
    /// O(faces × log t) for t tables.
    pub fn new(
        first: Option<FaceInstance>,
        faces: Vec<FaceInstance>,
        emoji: Vec<FaceInstance>,
    ) -> Chain {
        let coloured = |face: &FaceInstance| color::has_color(face.face());
        Chain {
            colour: faces.iter().map(coloured).collect(),
            first,
            faces,
            emoji,
        }
    }

    /// Every instance it holds. O(faces).
    #[cfg(target_os = "linux")]
    pub fn instances(&mut self) -> impl Iterator<Item = &mut FaceInstance> {
        let faces = self.faces.iter_mut().chain(&mut self.emoji);
        self.first.iter_mut().chain(faces)
    }
}
