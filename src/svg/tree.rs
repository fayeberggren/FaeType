//! The typed tree: the SVG-namespace elements of an XML document that the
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
//! often a reference draws an element. Only an `image`'s `href` stays text.
//! A document's path data and points come to at most [`MAX_COMPILED`] bytes
//! of outline commands; one with more is rejected.

use std::collections::HashMap;

use super::element::{Effect, Kind};
use super::style::{self, Declarations, Property};
use super::{Error, MAX_COMPILED, units};
use crate::outline::Command;
use crate::paint::{Affine, IDENTITY};
use crate::xml;

pub(super) const SVG: &str = "http://www.w3.org/2000/svg";
const XLINK: &str = "http://www.w3.org/1999/xlink";
const XML: &str = "http://www.w3.org/XML/1998/namespace";

/// An element's id or a filter result's name, equal for equal names of a
/// document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Id(usize);

/// The names of a document, numbered as they first appear.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Ids {
    names: HashMap<String, Id>,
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
    ids: Ids,
}

impl Tree {
    /// The tree of the document whose root element is `root`. O(n + l)
    /// expected for n elements and l bytes of names and attributes.
    pub fn build(root: &xml::Element, opentype: bool) -> Result<Tree, Error> {
        let mut builder = Builder {
            nodes: Vec::new(),
            reader: Reader::new(opentype),
            scope: Scope::default(),
        };
        builder.scope.uris("xml").push(XML);
        builder.scope.enter(root);
        if builder.scope.resolve(&root.name) != (Some(SVG), "svg") {
            return Err(Error::NotSvg);
        }
        builder.element(root, "svg", None)?;
        Ok(Tree {
            nodes: builder.nodes.into(),
            ids: builder.reader.ids,
        })
    }

    /// The bytes it keeps, at most. O(n) for its n elements, properties, and
    /// names.
    pub fn bytes(&self) -> usize {
        let node = |node: &Node| {
            let lists: usize = node.style.iter().map(Property::list_bytes).sum();
            size_of::<Node>() + node.kind.bytes() + size_of_val(&*node.style) + lists
        };
        // The table of a map takes less than twice what its entries do.
        let Ids { names, elements } = &self.ids;
        let texts: usize = names.keys().map(String::capacity).sum();
        let names = 2 * names.capacity() * size_of::<(String, Id)>() + texts;
        let elements = elements.capacity() * size_of::<Option<usize>>();
        self.nodes.iter().map(node).sum::<usize>() + names + elements
    }

    /// The element `id` names. O(1).
    pub fn target(&self, id: Id) -> Option<usize> {
        self.ids.elements[id.0]
    }

    /// The element whose id is `name`. O(l) expected for its l bytes.
    pub fn by_id(&self, name: &str) -> Option<usize> {
        self.target(*self.ids.names.get(name)?)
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
    /// The outline commands its path data may still come to.
    room: usize,
}

impl Reader {
    pub fn new(opentype: bool) -> Reader {
        Reader {
            opentype,
            ids: Ids::default(),
            room: MAX_COMPILED / size_of::<Command>(),
        }
    }

    /// The outline `read` makes, which may stop once it has more commands
    /// than the most it is given. O(as for `read`).
    pub fn outline(
        &mut self,
        read: impl FnOnce(usize) -> Vec<Command>,
    ) -> Result<Box<[Command]>, Error> {
        let commands = read(self.room);
        let room = self.room.checked_sub(commands.len());
        self.room = room.ok_or(Error::Limit("path data"))?;
        Ok(commands.into())
    }
}

/// A tree being built.
struct Builder<'a> {
    nodes: Vec<Node>,
    reader: Reader,
    scope: Scope<'a>,
}

impl<'a> Builder<'a> {
    /// Adds the SVG element `element`, of local name `name`, under `parent`,
    /// then its children, unless it is one the renderer skips. O(n + l)
    /// expected for the n elements and l attribute bytes of its subtree.
    fn element(
        &mut self,
        element: &'a xml::Element,
        name: &str,
        parent: Option<usize>,
    ) -> Result<(), Error> {
        let href = self.href(element);
        let Some(kind) = Kind::read(name, element, href, &mut self.reader)? else {
            return Ok(());
        };
        let index = self.nodes.len();
        if let Some(id) = element.attribute("id") {
            let id = self.reader.ids.id(id);
            self.reader.ids.elements[id.0].get_or_insert(index);
        }
        if let Some(parent) = parent {
            match (&mut self.nodes[parent].kind, &kind) {
                (Kind::Switch(child @ None), kind)
                    if kind.draws(false) && !conditional(element) =>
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
        let node = node(element, kind, parent, href, &mut self.reader);
        self.nodes.push(node);
        for child in element.elements() {
            self.scope.enter(child);
            if let (Some(SVG), name) = self.scope.resolve(&child.name) {
                self.element(child, name, Some(index))?;
            }
            self.scope.leave(child);
        }
        self.nodes[index].end = self.nodes.len();
        Ok(())
    }

    /// The value of the `href` of `element`, else of its last `xlink:href`.
    /// O(l) expected for l bytes of names.
    fn href(&self, element: &'a xml::Element) -> Option<&'a str> {
        element.attribute("href").or_else(|| {
            let mut links = element.attributes.iter().rev();
            let link = |name: &str| {
                name.contains(':') && self.scope.resolve(name) == (Some(XLINK), "href")
            };
            links.find(|a| link(&a.name)).map(|a| a.value.as_str())
        })
    }
}

/// The node of `element`, of kind `kind`, under `parent`, without children.
/// O(l) expected for l attribute bytes.
fn node(
    element: &xml::Element,
    kind: Kind,
    parent: Option<usize>,
    href: Option<&str>,
    reader: &mut Reader,
) -> Node {
    let mut declared = Declarations::default();
    // A viewport clips its overflow unless it says otherwise, but for the
    // root's (SVG 2, "User Agent Stylesheet").
    if let Kind::Svg(_) | Kind::Symbol(_) | Kind::Image(_) | Kind::Pattern(_) = kind
        && parent.is_some()
    {
        declared.set(Property::overflow_visible(Some(false)));
    }
    for attribute in &element.attributes {
        // Two properties have no presentation attributes (SVG 2,
        // "Presentation attributes").
        if !matches!(&*attribute.name, "mix-blend-mode" | "isolation") {
            declared.declare(&attribute.name, &attribute.value, reader);
        }
    }
    if let Some(style) = element.attribute("style") {
        declared.declare_style(style, reader);
    }
    let transform = match kind {
        Kind::Symbol(_) => None,
        _ => element.attribute("transform").and_then(units::transform),
    };
    Node {
        kind,
        parent,
        end: 0,
        href: href.and_then(style::href).map(|id| reader.ids.id(id)),
        transform: transform.unwrap_or(IDENTITY),
        style: declared.0.into(),
    }
}

/// Whether `element` has an attribute that makes a `switch` test it, all of
/// which fail here. O(a) for its a attributes.
fn conditional(element: &xml::Element) -> bool {
    ["requiredFeatures", "requiredExtensions", "systemLanguage"]
        .iter()
        .any(|name| element.attribute(name).is_some())
}

/// The namespace URIs in scope, the innermost of each prefix last.
#[derive(Default)]
struct Scope<'a> {
    /// Those of names without a prefix, apart from the others so that most
    /// names need no look-up.
    default: Vec<&'a str>,
    prefixes: HashMap<&'a str, Vec<&'a str>>,
}

impl<'a> Scope<'a> {
    /// The URIs of `prefix`, `""` for the default namespace. O(l) expected
    /// for its l bytes.
    fn uris(&mut self, prefix: &'a str) -> &mut Vec<&'a str> {
        match prefix {
            "" => &mut self.default,
            _ => self.prefixes.entry(prefix).or_default(),
        }
    }

    /// Enters `element`, bringing its declarations into scope. O(a + l)
    /// expected for a attributes and l bytes of prefixes.
    fn enter(&mut self, element: &'a xml::Element) {
        for (prefix, uri) in declarations(element) {
            self.uris(prefix).push(uri);
        }
    }

    /// Leaves `element`, the last one entered. O(as for [`Scope::enter`]).
    fn leave(&mut self, element: &'a xml::Element) {
        for (prefix, _) in declarations(element) {
            self.uris(prefix).pop();
        }
    }

    /// The namespace and local part of `name`, that of one without a prefix
    /// the default namespace. O(l) expected for l bytes.
    fn resolve<'b>(&self, name: &'b str) -> (Option<&'a str>, &'b str) {
        let (prefix, local) = name.split_once(':').unwrap_or(("", name));
        let uri = match prefix {
            "" => self.default.last(),
            _ => self.prefixes.get(prefix).and_then(|uris| uris.last()),
        };
        (uri.copied().filter(|uri| !uri.is_empty()), local)
    }
}

/// The namespace declarations of `element`: each prefix, `""` for the
/// default, and its URI. O(a) for a attributes.
fn declarations(element: &xml::Element) -> impl Iterator<Item = (&str, &str)> {
    element.attributes.iter().filter_map(|attribute| {
        let prefix = match attribute.name.strip_prefix("xmlns")? {
            "" => "",
            prefix => prefix.strip_prefix(':')?,
        };
        Some((prefix, attribute.value.as_str()))
    })
}
