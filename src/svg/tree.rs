//! The typed tree: the SVG-namespace elements of a document that the
//! renderer draws or references, each with its attributes' values
//! ([`Kind`]), the properties it declares, and what it references.
//!
//! Element and attribute names resolve through the document's namespace
//! declarations. An element outside the SVG namespace, an SVG element the
//! renderer does not know (`text`, `marker`, `script`, `foreignObject`,
//! `style`, animation, and the rest), and, in an SVG-in-OpenType
//! document, `switch` and `a`, which the `SVG ` table forbids, are skipped
//! with their subtrees. Event attributes (`on…`), unknown attributes,
//! attributes of other namespaces, and `mix-blend-mode` and `isolation`
//! attributes, which SVG 2 gives no presentation attributes, are dropped;
//! `href` wins over `xlink:href`.
//!
//! Every attribute is read here, once: the renderer reads values, however
//! often a reference draws an element. An `image`'s data alone waits to be
//! decoded, for what is drawn of it.
//! A document's path data and points come to at most [`MAX_COMPILED`] bytes
//! of outlines; one with more is rejected.

use std::collections::HashMap;

use super::element::{Effect, Kind};
use super::path::Outline;
use super::style::{self, Declarations, Property};
use super::{Error, MAX_COMPILED, units};
use crate::lookup::Seed;
use crate::outline::Command;
use crate::paint::{Affine, IDENTITY};
use crate::xml::{self, Attribute, attribute};

const SVG: &str = "http://www.w3.org/2000/svg";
const XLINK: &str = "http://www.w3.org/1999/xlink";

/// [`SVG`] or [`XLINK`], `None` for any other namespace and for none.
type Namespace = Option<&'static str>;

/// An element's id or a filter result's name, equal for equal names of a
/// document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Id(usize);

/// The names of a document being read, numbered as they first appear.
#[derive(Default)]
pub(super) struct Ids {
    names: HashMap<String, Id, Seed>,
    /// The first element with each id in document order, `None` for a name
    /// that is no element's id.
    elements: Vec<Option<usize>>,
}

impl Ids {
    /// The number of `name`. O(l) expected for its l bytes.
    pub fn id(&mut self, name: &str) -> Id {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = Id(self.elements.len());
        self.names.insert(name.to_owned(), id);
        self.elements.push(None);
        id
    }

    /// The glyphs whose ids, `glyph<N>`, elements have, in order, each with
    /// its element. O(l + g log g) for l bytes of names and g glyphs.
    fn glyphs(&self) -> Box<[(u16, usize)]> {
        let glyph = |(name, id): (&String, &Id)| {
            let number = name.strip_prefix("glyph")?;
            let glyph: u16 = number.parse().ok()?;
            // A sign or a leading zero makes another id.
            let element = self.elements[id.0].filter(|_| glyph.to_string() == number);
            Some((glyph, element?))
        };
        let mut glyphs: Vec<_> = self.names.iter().filter_map(glyph).collect();
        glyphs.sort_unstable();
        glyphs.into()
    }
}

/// An element.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Node {
    pub kind: Kind,
    pub parent: Option<usize>,
    /// The first element after it and all inside it.
    end: usize,
    /// The id its `href` names.
    href: Option<Id>,
    /// Its `transform`, the identity for one that takes none.
    pub transform: Affine,
    pub style: Box<[Property]>,
}

/// The elements in document order, the root first.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Tree {
    pub nodes: Box<[Node]>,
    /// The path segments of its shapes ([`Shape::segments`](super::path::Shape::segments)).
    pub segments: u64,
    /// The element each [`Id`] names, if any.
    elements: Box<[Option<usize>]>,
    /// The elements that draw an SVG-in-OpenType document's glyphs, by glyph
    /// in order.
    glyphs: Box<[(u16, usize)]>,
}

impl Tree {
    /// The tree of the document `text` of at most `elements` elements.
    /// O(l + b log a + g log g) expected for l bytes and those its entities
    /// expand to, b of them attribute names, of at most a attributes an
    /// element, and the g glyphs of an SVG-in-OpenType document.
    pub fn read(text: &str, elements: usize, opentype: bool) -> Result<Tree, Error> {
        let mut xml = xml::Reader::new(text, elements).map_err(Error::Xml)?;
        let mut builder = Builder {
            nodes: Vec::new(),
            reader: Reader::new(opentype),
            scope: Scope::default(),
            open: Vec::new(),
            declared: Declarations::default(),
        };
        loop {
            match xml.event().map_err(Error::Xml)? {
                xml::Event::Start(name, attributes) => builder.start(name, attributes)?,
                xml::Event::End => builder.end(),
                xml::Event::Text(_) => continue,
            }
            if builder.open.is_empty() {
                let ids = builder.reader.ids;
                let segments = |node: &Node| match &node.kind {
                    Kind::Shape(shape) => shape.segments(),
                    _ => 0,
                };
                return Ok(Tree {
                    segments: builder.nodes.iter().map(segments).sum(),
                    nodes: builder.nodes.into(),
                    glyphs: if opentype {
                        ids.glyphs()
                    } else {
                        Box::default()
                    },
                    elements: ids.elements.into(),
                });
            }
        }
    }

    /// The bytes it keeps, at most. O(n) for its n elements and properties.
    pub fn bytes(&self) -> usize {
        let node = |node: &Node| {
            let lists: usize = node.style.iter().map(Property::list_bytes).sum();
            size_of::<Node>() + node.kind.bytes() + size_of_val(&*node.style) + lists
        };
        let ids = size_of_val(&*self.elements) + size_of_val(&*self.glyphs);
        self.nodes.iter().map(node).sum::<usize>() + ids
    }

    /// The bytes of the image files it holds. O(n) for its n elements.
    pub fn image_bytes(&self) -> usize {
        let data = |node: &Node| match &node.kind {
            Kind::Image(image) => image.encoded.as_ref().map_or(0, |e| e.bytes()),
            _ => 0,
        };
        self.nodes.iter().map(data).sum()
    }

    /// The element `id` names. O(1).
    pub fn target(&self, id: Id) -> Option<usize> {
        self.elements[id.0]
    }

    /// The element that draws `glyph` in an SVG-in-OpenType document, the
    /// first with the id `glyph<N>`. O(log g) for g glyphs.
    pub fn glyph(&self, glyph: u16) -> Option<usize> {
        let found = self
            .glyphs
            .binary_search_by_key(&glyph, |&(glyph, _)| glyph);
        Some(self.glyphs[found.ok()?].1)
    }

    /// The element the `href` of `node` names. O(1).
    pub fn referenced(&self, node: usize) -> Option<usize> {
        self.target(self.nodes[node].href?)
    }

    /// The children of `node` in order. O(1) for each.
    pub fn children(&self, node: usize) -> impl Iterator<Item = usize> + use<'_> {
        let end = self.nodes[node].end;
        let first = Some(node + 1).filter(|&child| child < end);
        std::iter::successors(first, move |&child| {
            Some(self.nodes[child].end).filter(|&next| next < end)
        })
    }

    /// Whether `node` is `ancestor` or inside it. O(1).
    pub fn contains(&self, ancestor: usize, node: usize) -> bool {
        (ancestor..self.nodes[ancestor].end).contains(&node)
    }
}

/// What reading a document's values takes and collects.
pub(super) struct Reader {
    /// Whether it is an SVG-in-OpenType document, which reads palette
    /// variables and forbids `switch` and `a`.
    pub opentype: bool,
    pub ids: Ids,
    /// The bytes that the outlines of its path data may still come to.
    room: usize,
}

impl Reader {
    pub fn new(opentype: bool) -> Reader {
        Reader {
            opentype,
            ids: Ids::default(),
            room: MAX_COMPILED,
        }
    }

    /// The outline `read` makes, which may stop once it has more commands
    /// than the most it is given. O(as for `read`).
    pub fn outline(&mut self, read: impl FnOnce(usize) -> Outline) -> Result<Box<Outline>, Error> {
        let mut outline = read(self.room / size_of::<Command>());
        let room = self.room.checked_sub(outline.bytes());
        self.room = room.ok_or(Error::Limit("path data"))?;
        outline.shrink();
        Ok(Box::new(outline))
    }
}

/// A tree being built.
struct Builder<'a> {
    nodes: Vec<Node>,
    reader: Reader,
    scope: Scope<'a>,
    /// The open elements, innermost last: each with the declarations in scope
    /// outside it, or `None` for one that is skipped or inside such a one.
    open: Vec<Option<(usize, usize)>>,
    /// The properties of an element as they are read, empty between two.
    declared: Declarations,
}

impl<'a> Builder<'a> {
    /// Starts the element `name`, adding it unless it is outside the SVG
    /// namespace, one the renderer skips, or inside such a one. O(l) expected
    /// for the l bytes of its name and attributes.
    fn start(&mut self, name: &'a str, attributes: &[Attribute<'a>]) -> Result<(), Error> {
        if let Some(None) = self.open.last() {
            self.open.push(None);
            return Ok(());
        }
        let outside = self.scope.declared.len();
        self.scope.enter(attributes);
        let (namespace, name) = self.scope.resolve(name);
        if self.nodes.is_empty() && (namespace, name) != (Some(SVG), "svg") {
            return Err(Error::NotSvg);
        }
        let node = match namespace {
            Some(SVG) => self.element(name, attributes)?,
            _ => None,
        };
        if node.is_none() {
            self.scope.leave(outside);
        }
        self.open.push(node.map(|node| (node, outside)));
        Ok(())
    }

    /// Ends the innermost open element. O(d) for its d declarations.
    fn end(&mut self) {
        if let Some(Some((node, outside))) = self.open.pop() {
            self.nodes[node].end = self.nodes.len();
            self.scope.leave(outside);
        }
    }

    /// Adds the SVG element of local name `name` and gives its node, `None`
    /// for one the renderer skips. O(l) expected for l attribute bytes.
    fn element(&mut self, name: &str, attributes: &[Attribute]) -> Result<Option<usize>, Error> {
        let href = self.href(attributes);
        let Some(kind) = Kind::read(name, attributes, href, &mut self.reader)? else {
            return Ok(None);
        };
        let index = self.nodes.len();
        if let Some(id) = attribute(attributes, "id") {
            let id = self.reader.ids.id(id);
            self.reader.ids.elements[id.0].get_or_insert(index);
        }
        let parent = self
            .open
            .last()
            .and_then(|open| open.map(|(parent, _)| parent));
        if let Some(parent) = parent {
            match (&mut self.nodes[parent].kind, &kind) {
                (Kind::Switch(child @ None), kind)
                    if kind.draws(false) && !conditional(attributes) =>
                {
                    *child = Some(index);
                }
                (Kind::Primitive(primitive), Kind::MergeNode(input)) => {
                    if let Effect::Merge(inputs) = &mut primitive.effect {
                        inputs.push(*input);
                    }
                }
                _ => {}
            }
        }
        let (reader, declared) = (&mut self.reader, &mut self.declared);
        let node = node(attributes, kind, parent, href, reader, declared);
        self.nodes.push(node);
        Ok(Some(index))
    }

    /// The value of the `href` of `attributes`, else of their last
    /// `xlink:href`. O(l) expected for l bytes of names.
    fn href<'r>(&self, attributes: &'r [Attribute]) -> Option<&'r str> {
        attribute(attributes, "href").or_else(|| {
            let mut links = attributes.iter().rev();
            let link = |name: &str| {
                name.ends_with(":href") && self.scope.resolve(name) == (Some(XLINK), "href")
            };
            links.find(|a| link(a.name)).map(|a| &*a.value)
        })
    }
}

/// The node of an element of `attributes` and kind `kind`, under `parent`,
/// without children, its properties read into the empty `declared`, which it
/// leaves so. O(l) expected for l attribute bytes.
fn node(
    attributes: &[Attribute],
    kind: Kind,
    parent: Option<usize>,
    href: Option<&str>,
    reader: &mut Reader,
    declared: &mut Declarations,
) -> Node {
    // A viewport clips its overflow unless it says otherwise, but for the
    // root's (SVG 2, "User Agent Stylesheet").
    if let Kind::Svg(_) | Kind::Symbol(_) | Kind::Image(_) | Kind::Pattern(_) = kind
        && parent.is_some()
    {
        declared.set(Property::overflow_visible(Some(false)));
    }
    for attribute in attributes {
        // Two properties have no presentation attributes (SVG 2,
        // "Presentation attributes").
        if !matches!(attribute.name, "mix-blend-mode" | "isolation") {
            declared.declare(attribute.name, &attribute.value, reader);
        }
    }
    if let Some(style) = attribute(attributes, "style") {
        declared.declare_style(style, reader);
    }
    let transform = match kind {
        Kind::Symbol(_) => None,
        _ => attribute(attributes, "transform").and_then(units::transform),
    };
    Node {
        kind,
        parent,
        end: 0,
        href: href.and_then(style::href).map(|id| reader.ids.id(id)),
        transform: transform.unwrap_or(IDENTITY),
        style: declared.0.drain(..).collect(),
    }
}

/// Whether `attributes` hold one that makes a `switch` test its child, all
/// of which fail here. O(a) for a of them.
fn conditional(attributes: &[Attribute]) -> bool {
    ["requiredFeatures", "requiredExtensions", "systemLanguage"]
        .iter()
        .any(|name| attribute(attributes, name).is_some())
}

/// The namespaces in scope, the innermost of each prefix last.
#[derive(Default)]
struct Scope<'a> {
    /// Those of names without a prefix, apart from the others so that most
    /// names need no look-up.
    default: Vec<Namespace>,
    prefixes: HashMap<&'a str, Vec<Namespace>>,
    /// The prefixes declared, `""` for the default namespace, in order.
    declared: Vec<&'a str>,
}

impl<'a> Scope<'a> {
    /// The namespaces of `prefix`. O(l) expected for its l bytes.
    fn of(&mut self, prefix: &'a str) -> &mut Vec<Namespace> {
        match prefix {
            "" => &mut self.default,
            _ => self.prefixes.entry(prefix).or_default(),
        }
    }

    /// Brings the declarations of `attributes` into scope. O(a + l) expected
    /// for a attributes and l bytes of prefixes.
    fn enter(&mut self, attributes: &[Attribute<'a>]) {
        for attribute in attributes {
            let Some(name) = attribute.name.strip_prefix("xmlns") else {
                continue;
            };
            if let Some(prefix) = name.strip_prefix(':').or(name.is_empty().then_some("")) {
                let known = [SVG, XLINK].into_iter().find(|uri| *uri == attribute.value);
                self.of(prefix).push(known);
                self.declared.push(prefix);
            }
        }
    }

    /// Takes all but the first `outside` declarations out of scope. O(d + l)
    /// expected for d of them and l bytes of prefixes.
    fn leave(&mut self, outside: usize) {
        while self.declared.len() > outside
            && let Some(prefix) = self.declared.pop()
        {
            self.of(prefix).pop();
        }
    }

    /// The namespace and local part of `name`, that of one without a prefix
    /// the default namespace. O(l) expected for l bytes.
    fn resolve<'b>(&self, name: &'b str) -> (Namespace, &'b str) {
        let (prefix, local) = name.split_once(':').unwrap_or(("", name));
        let namespaces = match prefix {
            "" => Some(&self.default),
            _ => self.prefixes.get(prefix),
        };
        let namespace = namespaces.and_then(|n| n.last()).copied();
        (namespace.flatten(), local)
    }
}
