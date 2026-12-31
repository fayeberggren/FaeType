//! A style's faces (`docs/design.md`, Paragraph layout, step 1): a
//! fallback chain of face instances as given, or a family list with a
//! weight, width, slope, and variations resolved through discovery.
//!
//! A family list's chain for a run of one script is what its collection
//! finds and keeps ([`FontCollection::chain`]), by the steps of
//! [`FontCollection::fallback_chain`]: for text presentation, the faces of
//! the query's families, of the families the pattern rules add, and of
//! the Linux default, in rank order; for emoji presentation, the first two
//! steps as the chain and the default, the `emoji` alias's faces, apart,
//! which emoji presentation tries after the chain's colour faces. Each face
//! takes the axis values matching chose, then the style's variations. A
//! cluster that no face of its chain covers takes discovery's last
//! fallback step, any face that covers it ([`FontCollection::beyond`]).
//! A family list's first face is the one [`FontCollection::match_face`]
//! gives, else the first of its text chain.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::chain::{Chain, Late};
use crate::color;
#[cfg(target_os = "linux")]
use crate::discovery::{FontCollection, Query};
use crate::face::FaceInstance;
use crate::lookup::Seed;
#[cfg(target_os = "linux")]
use crate::outline::Setting;
use crate::unicode::props::Script;

use super::Style;
use super::itemize::Presentation;

/// Where a style's faces come from.
#[derive(Clone, Debug)]
pub enum Faces {
    /// A fallback chain of face instances, in order; at least one face.
    Chain(Vec<FaceInstance>),
    /// A family list resolved through discovery's matching and fallback.
    #[cfg(target_os = "linux")]
    Families(Families),
}

/// A family list, weight, width, and slope to match in a collection, and
/// variations set over the axis values matching chooses.
#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
pub struct Families {
    pub collection: Arc<FontCollection>,
    /// The families, weight, width, slope, and the size in points
    /// Fontconfig's `size` tests read.
    pub query: Query,
    /// Axis values that replace those matching chooses, and set others.
    pub variations: Vec<Setting>,
}

impl PartialEq for Faces {
    /// Chains of the same instances, or family lists of the same
    /// collection, query, and variations. O(faces + families).
    fn eq(&self, other: &Faces) -> bool {
        match (self, other) {
            (Faces::Chain(a), Faces::Chain(b)) => a == b,
            #[cfg(target_os = "linux")]
            (Faces::Families(a), Faces::Families(b)) => {
                Arc::ptr_eq(&a.collection, &b.collection)
                    && a.query == b.query
                    && a.variations == b.variations
            }
            #[cfg(target_os = "linux")]
            _ => false,
        }
    }
}

/// Whether a face's glyph has a colour presentation, by the face's index in
/// its chain and the glyph, as the text order has asked.
#[derive(Debug, Default)]
pub(super) struct ColourGlyphs(RefCell<HashMap<(usize, u16), bool>>);

impl ColourGlyphs {
    /// Whether `glyph` of `face`, at `index` in the chain, has a colour
    /// presentation ([`color::has_color_glyph`]). O(1) after the first test
    /// of the pair.
    pub fn has(&self, index: usize, face: &FaceInstance, glyph: u16) -> bool {
        let mut glyphs = self.0.borrow_mut();
        *(glyphs.entry((index, glyph)))
            .or_insert_with(|| color::has_color_glyph(face.face(), glyph))
    }
}

/// A style's first face, whose metrics an empty line takes and which draws
/// what no face covers; `None` for a family list whose collection has no face
/// that loads.
#[derive(Clone, Debug)]
pub(super) struct StyleFaces {
    pub first: Option<FaceInstance>,
}

/// A style of a layout's text, with its faces, which it shares with the
/// styles before it that name the same ones in the same language.
#[derive(Clone, Debug)]
pub(super) struct Styled {
    pub style: Style,
    pub faces: Arc<StyleFaces>,
}

impl Styled {
    /// `style`, with the faces of `previous` where its own are the same,
    /// else resolved. O(faces + families + language) to compare them, plus
    /// [`first_face`].
    pub fn new(style: &Style, previous: Option<&Styled>) -> Arc<Styled> {
        let alike = |previous: &&Styled| {
            previous.style.faces == style.faces && previous.style.language == style.language
        };
        let faces = previous
            .filter(alike)
            .map(|previous| previous.faces.clone());
        Arc::new(Styled {
            faces: faces.unwrap_or_else(|| {
                Arc::new(StyleFaces {
                    first: first_face(style),
                })
            }),
            style: style.clone(),
        })
    }

    /// The face that draws `style`'s ellipsis: the first of its text chain with
    /// U+2026, else for a family list the face discovery's last fallback step
    /// gives it, else its first face. O(chain).
    pub fn ellipsis(&self) -> Option<FaceInstance> {
        match &self.style.faces {
            Faces::Chain(chain) => chain
                .iter()
                .find(|face| face.glyph('\u{2026}').is_some())
                .or_else(|| chain.first())
                .cloned(),
            #[cfg(target_os = "linux")]
            Faces::Families(_) => Resolver::default().ellipsis_face(&self.style),
        }
    }
}

/// The first face of `style`. O(1) for a chain; [`FontCollection::chain_first`] for a family list.
fn first_face(style: &Style) -> Option<FaceInstance> {
    match &style.faces {
        Faces::Chain(chain) => chain.first().cloned(),
        #[cfg(target_os = "linux")]
        Faces::Families(Families {
            collection,
            query,
            variations,
        }) => collection.chain_first(query, variations, Script::Common, &style.language, false),
    }
}

/// A part of a paragraph's text in one style: from the end of the span
/// before it, or the paragraph's start, up to byte offset `end`.
#[derive(Clone, Debug)]
pub(super) struct Span {
    pub end: usize,
    pub styled: Arc<Styled>,
}

/// A style's address, which it keeps while the resolver lives, and what of its
/// text a chain is for.
type Key = (*const Style, Script, Presentation);

/// The chains of a layout's styles, with their colour tests, resolved as
/// clusters ask for them; a family list's come from its collection, which
/// keeps them. A chain style's is under its address alone. Keeps up to two
/// entries inline to avoid `RandomState` and `HashMap` allocation on typical
/// single-style labels and paragraphs.
#[derive(Default)]
pub(super) struct Resolver {
    inline: [Option<(Key, (Arc<Chain>, ColourGlyphs))>; 2],
    overflow: Option<HashMap<Key, (Arc<Chain>, ColourGlyphs), Seed>>,
}

impl Resolver {
    /// Resolves the chain entry for `style`, `script`, and `presentation`. O(as for [`FontCollection::chain`]).
    fn make_entry(
        style: &Style,
        script: Script,
        presentation: Presentation,
    ) -> (Arc<Chain>, ColourGlyphs) {
        let chain = match &style.faces {
            Faces::Chain(chain) => {
                let faces = chain.iter().cloned().map(Late::from).collect();
                Arc::new(Chain::new(None, faces, Vec::new()))
            }
            #[cfg(target_os = "linux")]
            Faces::Families(Families {
                collection,
                query,
                variations,
            }) => {
                let emoji = presentation == Presentation::Emoji;
                collection.chain(query, variations, script, &style.language, emoji)
            }
        };
        (chain, ColourGlyphs::default())
    }

    /// The chain `style` gives a cluster of `script` in `presentation`, and
    /// its colour tests. O(1) after its first request, which costs
    /// [`FontCollection::chain`] for a family list.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn chain(
        &mut self,
        style: &Style,
        script: Script,
        presentation: Presentation,
    ) -> &(Arc<Chain>, ColourGlyphs) {
        let address: *const Style = style;
        let key = match style.faces {
            Faces::Chain(_) => (address, Script::Common, Presentation::Text),
            #[cfg(target_os = "linux")]
            Faces::Families(_) => (address, script, presentation),
        };
        if let Some(pos) = self
            .inline
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(k, _)| *k == key))
        {
            return &self.inline[pos].as_ref().expect("present").1;
        }
        if let Some(pos) = self.inline.iter().position(Option::is_none) {
            let entry = Self::make_entry(style, script, presentation);
            self.inline[pos] = Some((key, entry));
            return &self.inline[pos].as_ref().expect("inserted").1;
        }
        let map = self.overflow.get_or_insert_with(HashMap::default);
        map.entry(key)
            .or_insert_with(|| Self::make_entry(style, script, presentation))
    }

    /// The face discovery's last fallback step gives `cluster`, of `script`
    /// in `presentation`, which `style`'s chain does not cover; `None` for a
    /// chain style. O(as for [`FontCollection::beyond`]).
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn beyond(
        style: &Style,
        cluster: &str,
        script: Script,
        presentation: Presentation,
    ) -> Option<FaceInstance> {
        match &style.faces {
            Faces::Chain(_) => None,
            #[cfg(target_os = "linux")]
            Faces::Families(Families {
                collection,
                query,
                variations,
            }) => collection.beyond(
                query,
                variations,
                cluster,
                script,
                &style.language,
                presentation == Presentation::Emoji,
            ),
        }
    }

    /// The face of `style`'s ellipsis for a family list. O(chain) and [`FontCollection::chain`].
    #[cfg(target_os = "linux")]
    fn ellipsis_face(&mut self, style: &Style) -> Option<FaceInstance> {
        let (chain, _) = self.chain(style, Script::Common, Presentation::Text);
        let first = chain.first().cloned();
        let mut faces = chain.faces.iter().filter_map(Late::get);
        let found = faces.find(|face| face.glyph('\u{2026}').is_some()).cloned();
        found
            .or_else(|| Resolver::beyond(style, "\u{2026}", Script::Common, Presentation::Text))
            .or(first)
    }
}
