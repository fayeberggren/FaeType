//! A style's faces (`docs/design.md`, Paragraph layout, step 1): a
//! fallback chain of face instances as given, or a family list with a
//! weight, width, slope, and variations resolved through discovery.
//!
//! A family list's chain for a run of one script comes from
//! [`FontCollection::fallback_chain`]: for text presentation, the faces of
//! the query's families, of the families the pattern rules add, and of
//! the Linux default, in rank order; for emoji presentation, the first two
//! steps as the chain and the default, the `emoji` alias's faces, apart,
//! which emoji presentation tries after the chain's colour faces. Each face
//! takes the axis values matching chose, then the style's variations. A
//! cluster that no face of its chain covers takes discovery's last
//! fallback step, any face that covers it ([`FontCollection::fallback`]).
//! A family list's first face is the one [`FontCollection::match_face`]
//! gives, else the first of its text chain.

use std::cell::RefCell;
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::sync::Arc;

use crate::color;
#[cfg(target_os = "linux")]
use crate::discovery::{FontCollection, Match, Query};
use crate::face::FaceInstance;
#[cfg(target_os = "linux")]
use crate::outline::Setting;
#[cfg(target_os = "linux")]
use crate::unicode::normalize::{self, Form};
use crate::unicode::props::Script;

use super::StyleSpan;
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

/// The faces a run of one script tries for a cluster of one presentation:
/// its chain, which of them have colour glyphs, and the faces emoji
/// presentation tries after the chain's colour faces.
#[derive(Debug, Default)]
pub(super) struct Chain {
    pub faces: Vec<FaceInstance>,
    pub colour: Vec<bool>,
    pub emoji: Vec<FaceInstance>,
    /// Whether a face's glyph has a colour presentation, by the face's
    /// index and the glyph, as the text order has asked.
    glyphs: RefCell<HashMap<(usize, u16), bool>>,
}

impl Chain {
    /// `faces` and `emoji`, with each face's colour test. O(faces × log
    /// t) for t tables.
    fn new(faces: Vec<FaceInstance>, emoji: Vec<FaceInstance>) -> Chain {
        let colour = faces
            .iter()
            .map(|face| color::has_color(face.face()))
            .collect();
        Chain {
            faces,
            colour,
            emoji,
            glyphs: RefCell::new(HashMap::new()),
        }
    }

    /// Whether `glyph` of face `index` has a colour presentation
    /// ([`color::has_color_glyph`]), tested once per chain. O(1) after
    /// the first test of the pair.
    pub fn colour_glyph(&self, index: usize, glyph: u16) -> bool {
        *self
            .glyphs
            .borrow_mut()
            .entry((index, glyph))
            .or_insert_with(|| color::has_color_glyph(self.faces[index].face(), glyph))
    }
}

/// A span's faces that breaking reads: its first face, whose metrics an
/// empty line takes and which draws what no face covers, and the face
/// that draws its ellipsis.
#[derive(Clone, Debug)]
pub(super) struct SpanFaces {
    pub first: FaceInstance,
    pub ellipsis: FaceInstance,
}

/// The chains of a layout's styles, resolved as clusters ask for them.
pub(super) struct Resolver<'a> {
    spans: &'a [StyleSpan],
    /// By span, script, and presentation; a chain style's under its span
    /// alone.
    chains: HashMap<(usize, Script, Presentation), Chain>,
    /// Discovery's last fallback step, by span, script, presentation, and
    /// cluster.
    #[cfg(target_os = "linux")]
    beyond: HashMap<(usize, Script, Presentation, String), Option<FaceInstance>>,
    /// Each span's faces breaking reads, as resolved so far.
    resolved: Vec<Option<SpanFaces>>,
}

/// The instance of match `found` in `families`: the axis values matching
/// chose, then the style's variations; `None` when its face does not
/// load. O(a × s + r × a) for a axes, s settings, and r regions.
#[cfg(target_os = "linux")]
fn instance(families: &Families, found: &Match) -> Option<FaceInstance> {
    let face = families.collection.face(found.face)?;
    let settings: Vec<Setting> = found
        .variations
        .iter()
        .chain(&families.variations)
        .copied()
        .collect();
    Some(FaceInstance::new(face, &settings))
}

impl<'a> Resolver<'a> {
    pub fn new(spans: &'a [StyleSpan]) -> Resolver<'a> {
        Resolver {
            spans,
            chains: HashMap::new(),
            #[cfg(target_os = "linux")]
            beyond: HashMap::new(),
            resolved: Vec::new(),
        }
    }

    /// The spans whose styles it resolves.
    pub fn spans(&self) -> &'a [StyleSpan] {
        self.spans
    }

    /// The chain span `span`'s style gives a cluster of `script` in
    /// `presentation`. O(1) after its first request, which costs
    /// [`FontCollection::fallback_chain`] and an instance per face for a
    /// family list.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn chain(&mut self, span: usize, script: Script, presentation: Presentation) -> &Chain {
        let spans = self.spans;
        let faces = &spans[span].style.faces;
        let key = match faces {
            Faces::Chain(_) => (span, Script::Common, Presentation::Text),
            #[cfg(target_os = "linux")]
            Faces::Families(_) => (span, script, presentation),
        };
        self.chains.entry(key).or_insert_with(|| match faces {
            Faces::Chain(chain) => Chain::new(chain.clone(), Vec::new()),
            #[cfg(target_os = "linux")]
            Faces::Families(families) => {
                let language = &spans[span].style.language;
                let emoji = presentation == Presentation::Emoji;
                let [given, added, defaults] =
                    families
                        .collection
                        .fallback_chain(&families.query, script, language, emoji);
                let instances = |matches: &[Match]| -> Vec<FaceInstance> {
                    matches
                        .iter()
                        .filter_map(|found| instance(families, found))
                        .collect()
                };
                let mut faces = instances(&given);
                faces.extend(instances(&added));
                if emoji {
                    Chain::new(faces, instances(&defaults))
                } else {
                    faces.extend(instances(&defaults));
                    Chain::new(faces, Vec::new())
                }
            }
        })
    }

    /// The face [`FontCollection::fallback`] gives `cluster`, of `script`
    /// in `presentation`, in span `span`'s family list, in its NFC form,
    /// else its NFD form, so the face covers it as the layout tests
    /// coverage; for a cluster its chain does not cover, that is the face
    /// of fallback's last step, any face that covers it; `None` for a
    /// chain. O(cluster) to look up after the first request for the
    /// cluster, which costs [`FontCollection::fallback`] once or twice and
    /// the two normalisations.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn beyond(
        &mut self,
        span: usize,
        cluster: &str,
        script: Script,
        presentation: Presentation,
    ) -> Option<FaceInstance> {
        let spans = self.spans;
        match &spans[span].style.faces {
            Faces::Chain(_) => None,
            #[cfg(target_os = "linux")]
            Faces::Families(families) => {
                let language = &spans[span].style.language;
                let key = (span, script, presentation, cluster.to_owned());
                self.beyond
                    .entry(key)
                    .or_insert_with(|| {
                        // Discovery tests the form it is given; the layout
                        // takes a face that covers either.
                        let emoji = presentation == Presentation::Emoji;
                        let found = [Form::Nfc, Form::Nfd].into_iter().find_map(|form| {
                            families.collection.fallback(
                                &families.query,
                                &normalize::normalize(cluster, form),
                                script,
                                language,
                                emoji,
                            )
                        })?;
                        instance(families, &found)
                    })
                    .clone()
            }
        }
    }

    /// The faces breaking reads for span `span`, resolved once, or taken
    /// from the span before when its faces and language are the same: its
    /// first face, and the face of its ellipsis, the first of its text
    /// chain with U+2026, else for a family list the face discovery's
    /// fallback gives it, else the first face. O(1) after the first
    /// request; then O(chain), plus the resolution of a family list, as
    /// [`Resolver::first_face`].
    ///
    /// # Panics
    ///
    /// If the span's family list resolves to no face.
    pub fn span_faces(&mut self, span: usize) -> &SpanFaces {
        if self.resolved.len() < self.spans.len() {
            self.resolved.resize(self.spans.len(), None);
        }
        if self.resolved[span].is_none() {
            let style = &self.spans[span].style;
            let previous = span.checked_sub(1).and_then(|before| {
                let other = &self.spans[before].style;
                let same = other.faces == style.faces && other.language == style.language;
                same.then(|| self.resolved[before].clone()).flatten()
            });
            let faces = match previous {
                Some(faces) => faces,
                None => {
                    let first = self.first_face(span);
                    let chain = self.chain(span, Script::Common, Presentation::Text);
                    let found = chain
                        .faces
                        .iter()
                        .find(|face| face.glyph('\u{2026}').is_some())
                        .cloned();
                    let ellipsis = found
                        .or_else(|| {
                            self.beyond(span, "\u{2026}", Script::Common, Presentation::Text)
                        })
                        .unwrap_or_else(|| first.clone());
                    SpanFaces { first, ellipsis }
                }
            };
            self.resolved[span] = Some(faces);
        }
        self.resolved[span].as_ref().expect("resolved above")
    }

    /// Span `span`'s first face: its chain's first, or for a family list
    /// the face matching gives, else the first of its text chain, else the
    /// first face of the collection that loads, with the style's
    /// variations. O(as for [`FontCollection::match_face`] and
    /// [`Resolver::chain`]), and O(F) face loads for the collection's F
    /// faces when neither gives one.
    ///
    /// # Panics
    ///
    /// If the span's family list resolves to no face: no face of its
    /// collection loads.
    fn first_face(&mut self, span: usize) -> FaceInstance {
        let spans = self.spans;
        match &spans[span].style.faces {
            Faces::Chain(chain) => chain[0].clone(),
            #[cfg(target_os = "linux")]
            Faces::Families(families) => {
                let collection = &families.collection;
                let matched = collection
                    .match_face(&families.query)
                    .and_then(|found| instance(families, &found));
                matched
                    .or_else(|| {
                        let chain = self.chain(span, Script::Common, Presentation::Text);
                        chain.faces.first().cloned()
                    })
                    .or_else(|| {
                        (0..collection.faces().len() as u32).find_map(|id| {
                            let face = collection.face(crate::discovery::FaceId(id))?;
                            Some(FaceInstance::new(face, &families.variations))
                        })
                    })
                    .expect("a style's family list resolves to a face that loads")
            }
        }
    }
}
