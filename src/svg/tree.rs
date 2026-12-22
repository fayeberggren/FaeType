//! The typed tree: the SVG-namespace elements of an XML document that the
//! renderer draws or references, with their attributes and declared
//! style.
//!
//! Element and attribute names resolve through the document's namespace
//! declarations. An element outside the SVG namespace, an SVG element the
//! renderer does not know (`text`, `marker`, `script`, `foreignObject`,
//! `style`, animation, and the rest), and, in an SVG-in-OpenType
//! document, `switch` and `a`, which the `SVG ` table forbids, are skipped
//! with their subtrees. Event attributes (`on…`), unknown attributes,
//! attributes of other namespaces, and `mix-blend-mode` and `isolation`
//! attributes, which SVG 2 gives no presentation attributes, are dropped;
//! `href` wins over `xlink:href`. Path data and points are kept as text,
//! their segments counted here.

use std::collections::HashMap;

use super::path;
use super::style::{Declarations, Property};
use crate::outline::Command;
use crate::xml;

pub(super) const SVG: &str = "http://www.w3.org/2000/svg";
const XLINK: &str = "http://www.w3.org/1999/xlink";
const XML: &str = "http://www.w3.org/XML/1998/namespace";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    Svg,
    G,
    Defs,
    Use,
    Symbol,
    Switch,
    A,
    Path,
    Rect,
    Circle,
    Ellipse,
    Line,
    Polyline,
    Polygon,
    Image,
    LinearGradient,
    RadialGradient,
    Stop,
    Pattern,
    ClipPath,
    Mask,
    Filter,
    FeBlend,
    FeColorMatrix,
    FeComposite,
    FeDropShadow,
    FeFlood,
    FeGaussianBlur,
    FeMerge,
    FeMergeNode,
    FeOffset,
    /// A filter primitive the renderer does not implement.
    FeOther,
}

impl Kind {
    /// The kind of an SVG element's local name; `None` for one that is
    /// skipped. O(1).
    fn of(name: &str, opentype: bool) -> Option<Kind> {
        Some(match name {
            "svg" => Kind::Svg,
            "g" => Kind::G,
            "defs" => Kind::Defs,
            "use" => Kind::Use,
            "symbol" => Kind::Symbol,
            "switch" if !opentype => Kind::Switch,
            "a" if !opentype => Kind::A,
            "path" => Kind::Path,
            "rect" => Kind::Rect,
            "circle" => Kind::Circle,
            "ellipse" => Kind::Ellipse,
            "line" => Kind::Line,
            "polyline" => Kind::Polyline,
            "polygon" => Kind::Polygon,
            "image" => Kind::Image,
            "linearGradient" => Kind::LinearGradient,
            "radialGradient" => Kind::RadialGradient,
            "stop" => Kind::Stop,
            "pattern" => Kind::Pattern,
            "clipPath" => Kind::ClipPath,
            "mask" => Kind::Mask,
            "filter" => Kind::Filter,
            "feBlend" => Kind::FeBlend,
            "feColorMatrix" => Kind::FeColorMatrix,
            "feComposite" => Kind::FeComposite,
            "feDropShadow" => Kind::FeDropShadow,
            "feFlood" => Kind::FeFlood,
            "feGaussianBlur" => Kind::FeGaussianBlur,
            "feMerge" => Kind::FeMerge,
            "feMergeNode" => Kind::FeMergeNode,
            "feOffset" => Kind::FeOffset,
            "feComponentTransfer"
            | "feConvolveMatrix"
            | "feDiffuseLighting"
            | "feDisplacementMap"
            | "feImage"
            | "feMorphology"
            | "feSpecularLighting"
            | "feTile"
            | "feTurbulence" => Kind::FeOther,
            _ => return None,
        })
    }

    /// Whether it is a filter primitive.
    pub fn is_primitive(self) -> bool {
        matches!(
            self,
            Kind::FeBlend
                | Kind::FeColorMatrix
                | Kind::FeComposite
                | Kind::FeDropShadow
                | Kind::FeFlood
                | Kind::FeGaussianBlur
                | Kind::FeMerge
                | Kind::FeOffset
                | Kind::FeOther
        )
    }

    /// Whether it is a shape, a graphics element with geometry.
    pub fn is_shape(self) -> bool {
        matches!(
            self,
            Kind::Path
                | Kind::Rect
                | Kind::Circle
                | Kind::Ellipse
                | Kind::Line
                | Kind::Polyline
                | Kind::Polygon
        )
    }
}

/// The attributes the renderer reads, other than presentation
/// attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Attr {
    Id,
    X,
    Y,
    Width,
    Height,
    Rx,
    Ry,
    Cx,
    Cy,
    R,
    Fx,
    Fy,
    Fr,
    X1,
    Y1,
    X2,
    Y2,
    Transform,
    ViewBox,
    PreserveAspectRatio,
    Href,
    GradientUnits,
    GradientTransform,
    SpreadMethod,
    Offset,
    PatternUnits,
    PatternContentUnits,
    PatternTransform,
    ClipPathUnits,
    MaskUnits,
    MaskContentUnits,
    FilterUnits,
    PrimitiveUnits,
    In,
    In2,
    Result,
    StdDeviation,
    Dx,
    Dy,
    Mode,
    Operator,
    K1,
    K2,
    K3,
    K4,
    Type,
    Values,
    RequiredFeatures,
    RequiredExtensions,
    SystemLanguage,
}

impl Attr {
    /// The attribute of an unprefixed name. O(1).
    fn of(name: &str) -> Option<Attr> {
        Some(match name {
            "id" => Attr::Id,
            "x" => Attr::X,
            "y" => Attr::Y,
            "width" => Attr::Width,
            "height" => Attr::Height,
            "rx" => Attr::Rx,
            "ry" => Attr::Ry,
            "cx" => Attr::Cx,
            "cy" => Attr::Cy,
            "r" => Attr::R,
            "fx" => Attr::Fx,
            "fy" => Attr::Fy,
            "fr" => Attr::Fr,
            "x1" => Attr::X1,
            "y1" => Attr::Y1,
            "x2" => Attr::X2,
            "y2" => Attr::Y2,
            "transform" => Attr::Transform,
            "viewBox" => Attr::ViewBox,
            "preserveAspectRatio" => Attr::PreserveAspectRatio,
            "href" => Attr::Href,
            "gradientUnits" => Attr::GradientUnits,
            "gradientTransform" => Attr::GradientTransform,
            "spreadMethod" => Attr::SpreadMethod,
            "offset" => Attr::Offset,
            "patternUnits" => Attr::PatternUnits,
            "patternContentUnits" => Attr::PatternContentUnits,
            "patternTransform" => Attr::PatternTransform,
            "clipPathUnits" => Attr::ClipPathUnits,
            "maskUnits" => Attr::MaskUnits,
            "maskContentUnits" => Attr::MaskContentUnits,
            "filterUnits" => Attr::FilterUnits,
            "primitiveUnits" => Attr::PrimitiveUnits,
            "in" => Attr::In,
            "in2" => Attr::In2,
            "result" => Attr::Result,
            "stdDeviation" => Attr::StdDeviation,
            "dx" => Attr::Dx,
            "dy" => Attr::Dy,
            "mode" => Attr::Mode,
            "operator" => Attr::Operator,
            "k1" => Attr::K1,
            "k2" => Attr::K2,
            "k3" => Attr::K3,
            "k4" => Attr::K4,
            "type" => Attr::Type,
            "values" => Attr::Values,
            "requiredFeatures" => Attr::RequiredFeatures,
            "requiredExtensions" => Attr::RequiredExtensions,
            "systemLanguage" => Attr::SystemLanguage,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Node {
    pub kind: Kind,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub attributes: Vec<(Attr, String)>,
    pub style: Declarations,
    /// A `path`'s data, or a `polyline`'s or `polygon`'s points, kept as
    /// text and parsed where they draw, so the tree's size follows its
    /// input's.
    pub data: String,
    /// The path segments its outline makes, at most for a basic shape.
    pub segments: u32,
}

impl Node {
    /// A `path`'s, `polyline`'s, or `polygon`'s outline in its user space.
    /// O(l) for l bytes of data.
    pub fn geometry(&self) -> Vec<Command> {
        match self.kind {
            Kind::Path => path::parse(&self.data),
            Kind::Polyline | Kind::Polygon => {
                path::polyline(&path::points(&self.data), self.kind == Kind::Polygon)
            }
            _ => Vec::new(),
        }
    }

    /// The value of attribute `attr`. O(a) for a attributes.
    pub fn attribute(&self, attr: Attr) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(a, _)| *a == attr)
            .map(|(_, v)| v.as_str())
    }

    /// Whether attribute `attr` is present. O(a).
    pub fn has(&self, attr: Attr) -> bool {
        self.attribute(attr).is_some()
    }
}

/// The elements in document order, the root first.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Tree {
    pub nodes: Vec<Node>,
    ids: HashMap<String, usize>,
}

/// Why a document's tree could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rejected {
    /// The root is not an SVG `svg` element.
    NotSvg,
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

impl Tree {
    /// The element with id `id`: the first in document order. O(1)
    /// expected.
    pub fn by_id(&self, id: &str) -> Option<usize> {
        self.ids.get(id).copied()
    }

    /// The tree of the document whose root element is `root`. O(n + l)
    /// for n elements and l attribute bytes.
    pub fn build(root: &xml::Element, opentype: bool) -> Result<Tree, Rejected> {
        let mut tree = Tree {
            nodes: Vec::new(),
            ids: HashMap::new(),
        };
        let mut scope = Scope::default();
        scope.uris("xml").push(XML);
        scope.enter(root);
        if scope.resolve(&root.name) != (Some(SVG), "svg") {
            return Err(Rejected::NotSvg);
        }
        tree.element(root, Kind::Svg, None, &mut scope, opentype);
        Ok(tree)
    }

    /// Adds `element` of `kind` under `parent`, then its children. O(n +
    /// l) for its subtree.
    fn element<'a>(
        &mut self,
        element: &'a xml::Element,
        kind: Kind,
        parent: Option<usize>,
        scope: &mut Scope<'a>,
        opentype: bool,
    ) {
        let index = self.nodes.len();
        let mut node = Node {
            kind,
            parent,
            children: Vec::new(),
            attributes: Vec::new(),
            style: Declarations::default(),
            data: String::new(),
            segments: 0,
        };
        // A viewport clips its overflow unless it says otherwise, but for the
        // root's (SVG 2, "User Agent Stylesheet").
        if parent.is_some()
            && matches!(kind, Kind::Svg | Kind::Symbol | Kind::Image | Kind::Pattern)
        {
            node.style.set(Property::overflow_visible(Some(false)));
        }
        let mut style = None;
        let mut xlink_href = None;
        for attribute in &element.attributes {
            let name = attribute.name.as_str();
            if name.contains(':') {
                if scope.resolve(name) == (Some(XLINK), "href") {
                    xlink_href = Some(attribute.value.clone());
                }
            } else if name == "style" {
                style = Some(attribute.value.as_str());
            } else if name.starts_with("on") || name == "xmlns" {
                // Event attributes are never run.
            } else if let Some(attr) = Attr::of(name) {
                node.attributes.push((attr, attribute.value.clone()));
            } else if !matches!(name, "mix-blend-mode" | "isolation") {
                // Those two properties have no presentation attributes
                // (SVG 2, "Presentation attributes").
                node.style.declare(name, &attribute.value, opentype);
            }
        }
        if let Some(href) = xlink_href
            && !node.has(Attr::Href)
        {
            node.attributes.push((Attr::Href, href));
        }
        if let Some(style) = style {
            node.style.declare_style(style, opentype);
        }
        let data = match kind {
            Kind::Path => Some("d"),
            Kind::Polyline | Kind::Polygon => Some("points"),
            _ => None,
        };
        if let Some(data) = data
            && let Some(attribute) = element.attributes.iter().find(|a| a.name == data)
        {
            node.data = attribute.value.clone();
            node.segments = match kind {
                Kind::Path => path::count(&node.data),
                // A move, a line per further point, and a close.
                _ => {
                    let pairs = path::points(&node.data).len() / 2;
                    if pairs < 2 {
                        0
                    } else {
                        pairs + usize::from(kind == Kind::Polygon)
                    }
                }
            }
            .min(u32::MAX as usize) as u32;
        }
        // The most segments a basic shape's outline takes.
        match kind {
            // A move, four lines, four corners of four cubics, a close.
            Kind::Rect => node.segments = 22,
            // A move, four quarters of four cubics, a close.
            Kind::Circle | Kind::Ellipse => node.segments = 18,
            Kind::Line => node.segments = 2,
            _ => {}
        }
        if let Some(id) = node.attribute(Attr::Id) {
            self.ids.entry(id.to_owned()).or_insert(index);
        }
        self.nodes.push(node);
        if let Some(parent) = parent {
            self.nodes[parent].children.push(index);
        }
        for child in element.elements() {
            scope.enter(child);
            let (namespace, local) = scope.resolve(&child.name);
            if namespace == Some(SVG)
                && let Some(kind) = Kind::of(local, opentype)
            {
                self.element(child, kind, Some(index), scope, opentype);
            }
            scope.leave(child);
        }
    }
}
