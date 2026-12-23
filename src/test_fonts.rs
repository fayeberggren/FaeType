//! The faces the unit tests open: Comic Mono Regular and Bold, then Comic
//! Neue Regular and Bold, from `tests/fonts/` (`THIRD-PARTY.txt`).

use std::borrow::Cow;
use std::sync::Arc;

use crate::face::Face;

/// The four test faces. O(t log t) for each face's t tables.
pub(crate) fn bundled() -> [Arc<Face>; 4] {
    [
        include_bytes!("../tests/fonts/ComicMono.ttf").as_slice(),
        include_bytes!("../tests/fonts/ComicMono-Bold.ttf"),
        include_bytes!("../tests/fonts/ComicNeue-Regular.ttf"),
        include_bytes!("../tests/fonts/ComicNeue-Bold.ttf"),
    ]
    .map(|data| Arc::new(Face::parse(Cow::Borrowed(data), 0).expect("the test fonts parse")))
}
