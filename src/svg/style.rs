//! Style: the presentation properties the design lists, read from
//! presentation attributes and the `style` attribute's declarations, and
//! their computed values (SVG 2, "Styling"; CSS Color 3 and 4).
//!
//! An element's declarations start from its presentation attributes and
//! then take the `style` attribute's `property: value` declarations, the
//! `!important` ones last, so a declaration wins over the attribute of the
//! same property and an important one over any other (CSS Cascade); a value
//! that does not parse, an unknown property, and anything else in `style`
//! is ignored. Property names in `style`, keywords, function names, and
//! units match in either case; ids and `--colorN` do not. A computed style takes each inherited
//! property from the parent unless declared, each other property from its
//! initial value, and `inherit` from the parent either way.
//!
//! Colours are CSS Color 4's sRGB ones: the 148 named colours and
//! `transparent`, hexadecimal forms of three, four, six, and eight digits,
//! `rgb()`, `rgba()`, `hsl()`, and `hsla()` with commas, `rgb()` channels
//! then all numbers or all percentages, or with spaces and a slash, `hwb()`
//! with spaces and a slash, hues in degrees or any angle unit,
//! and `currentColor`, which stays a keyword, as CSS Color 4 computes it,
//! and takes the colour of the element it paints. In SVG-in-OpenType
//! documents, `var(--colorN, fallback)` takes CPAL palette entry N, and
//! any other `var()` its fallback, as the OpenType `SVG ` table defines;
//! elsewhere every `var()` takes its fallback, which may hold another
//! `var()`, to any depth. A reference to another document (a `url()` not
//! starting with `#`) is ignored with its declaration.

use super::units::{self, Cursor, Length};
use crate::paint::{Color, MaskKind, Mode, Space};
use crate::raster::FillRule;
use crate::stroke::{Cap, Join};
use std::cell::Cell;
use std::sync::Arc;

const BLACK: Color = [0.0, 0.0, 0.0, 1.0];

/// The most palette entries one colour names, by `var(--colorN, fallback)`
/// nested in one another's fallbacks; one that names more is invalid.
const MAX_ENTRIES: usize = 32;

/// A colour value as declared: the first of its palette entries the context
/// has, else its literal.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ColorValue {
    /// The entries its `var(--colorN)`s name, the outermost first, `None`
    /// for none.
    pub entries: Option<Arc<[u16]>>,
    /// The value without a `var()`, or the innermost `var()`'s fallback;
    /// without one, an inherited property takes its parent's value, as an
    /// unset declaration does, and another its initial black.
    pub literal: Option<Literal>,
}

/// A colour value that is no `var()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Literal {
    /// Straight sRGB-encoded RGBA.
    Rgba(Color),
    /// `currentColor`.
    Current,
}

impl From<Literal> for ColorValue {
    fn from(literal: Literal) -> ColorValue {
        ColorValue {
            entries: None,
            literal: Some(literal),
        }
    }
}

/// A `fill` or `stroke` value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Paint {
    None,
    Color(ColorValue),
    /// A paint server by id, with the fallback used when it does not
    /// resolve: `None` for no paint.
    Server(String, Option<ColorValue>),
}

/// A `filter` value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum FilterValue {
    None,
    /// `url(#id)` references, applied in order.
    Urls(Vec<String>),
    /// A list with a filter function, which the renderer does not
    /// implement: the element draws unfiltered.
    Functions,
}

/// A property's declared value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Declared<T> {
    Value(T),
    Inherit,
}

/// The declared properties of an element.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Declarations {
    pub fill: Option<Declared<Paint>>,
    pub fill_opacity: Option<Declared<f32>>,
    pub fill_rule: Option<Declared<FillRule>>,
    pub stroke: Option<Declared<Paint>>,
    pub stroke_opacity: Option<Declared<f32>>,
    pub stroke_width: Option<Declared<Length>>,
    pub stroke_linecap: Option<Declared<Cap>>,
    pub stroke_linejoin: Option<Declared<Join>>,
    pub stroke_miterlimit: Option<Declared<f32>>,
    pub stroke_dasharray: Option<Declared<Option<Arc<[Length]>>>>,
    pub stroke_dashoffset: Option<Declared<Length>>,
    pub clip_rule: Option<Declared<FillRule>>,
    pub color: Option<Declared<ColorValue>>,
    pub color_interpolation: Option<Declared<Space>>,
    pub color_interpolation_filters: Option<Declared<Space>>,
    pub visibility: Option<Declared<bool>>,
    pub opacity: Option<Declared<f32>>,
    pub stop_color: Option<Declared<ColorValue>>,
    pub stop_opacity: Option<Declared<f32>>,
    pub flood_color: Option<Declared<ColorValue>>,
    pub flood_opacity: Option<Declared<f32>>,
    pub clip_path: Option<Declared<Option<String>>>,
    pub mask: Option<Declared<Option<String>>>,
    pub filter: Option<Declared<FilterValue>>,
    pub display: Option<Declared<bool>>,
    pub mix_blend_mode: Option<Declared<Mode>>,
    pub isolation: Option<Declared<bool>>,
    pub mask_type: Option<Declared<MaskKind>>,
    pub non_scaling_stroke: Option<Declared<bool>>,
    pub overflow_visible: Option<Declared<bool>>,
}

/// The value as declared, `inherit` or one `parse` accepts; `None` when
/// it does not parse. O(l).
fn declared<T>(value: &str, parse: impl FnOnce(&str) -> Option<T>) -> Option<Declared<T>> {
    let value = value.trim();
    if value.eq_ignore_ascii_case("inherit") {
        return Some(Declared::Inherit);
    }
    parse(value).map(Declared::Value)
}

/// `read`, which matches lower-case keywords, over a value in either case.
/// O(l).
fn keyword<T>(read: impl FnOnce(&str) -> Option<T>) -> impl FnOnce(&str) -> Option<T> {
    move |value| read(&value.to_ascii_lowercase())
}

/// What follows `prefix`, in either case, at the start of `value`. O(1).
fn after<'a>(value: &'a str, prefix: &str) -> Option<&'a str> {
    let (start, rest) = value.split_at_checked(prefix.len())?;
    start.eq_ignore_ascii_case(prefix).then_some(rest)
}

impl Declarations {
    /// Records `name: value`, ignoring an unknown property or a value
    /// that does not parse; `opentype` reads `var(--colorN)` as palette
    /// entry N. Whether `name` is a property of the list. O(l).
    pub fn declare(&mut self, name: &str, value: &str, opentype: bool) -> bool {
        let color = |v: &str| color(v, opentype);
        let paint = |v: &str| paint(v, opentype);
        macro_rules! set {
            ($field:ident, $parse:expr) => {{
                if let Some(v) = declared(value, $parse) {
                    self.$field = Some(v);
                }
            }};
        }
        match name {
            "fill" => set!(fill, paint),
            "fill-opacity" => set!(fill_opacity, opacity),
            "fill-rule" => set!(fill_rule, keyword(fill_rule)),
            "stroke" => set!(stroke, paint),
            "stroke-opacity" => set!(stroke_opacity, opacity),
            "stroke-width" => set!(stroke_width, |v| units::length(v)
                .filter(|l| l.value >= 0.0)),
            "stroke-linecap" => set!(
                stroke_linecap,
                keyword(|v| match v {
                    "butt" => Some(Cap::Butt),
                    "round" => Some(Cap::Round),
                    "square" => Some(Cap::Square),
                    _ => None,
                })
            ),
            "stroke-linejoin" => set!(
                stroke_linejoin,
                keyword(|v| match v {
                    // SVG 2's `miter-clip` and `arcs` fall back to miter.
                    "miter" | "miter-clip" | "arcs" => Some(Join::Miter),
                    "round" => Some(Join::Round),
                    "bevel" => Some(Join::Bevel),
                    _ => None,
                })
            ),
            "stroke-miterlimit" => set!(stroke_miterlimit, |v| units::number(v)
                .filter(|&n| n >= 0.0)
                .map(|n| n as f32)),
            "stroke-dasharray" => set!(stroke_dasharray, dasharray),
            "stroke-dashoffset" => set!(stroke_dashoffset, units::length),
            "clip-rule" => set!(clip_rule, keyword(fill_rule)),
            "color" => {
                // `currentColor` in `color` is the parent's: inherit.
                match declared(value, color) {
                    Some(Declared::Value(v)) if v == Literal::Current.into() => {
                        self.color = Some(Declared::Inherit);
                    }
                    Some(v) => self.color = Some(v),
                    None => {}
                }
            }
            "color-interpolation" => set!(
                color_interpolation,
                keyword(|v| match v {
                    "srgb" | "auto" => Some(Space::Srgb),
                    "linearrgb" => Some(Space::Linear),
                    _ => None,
                })
            ),
            "color-interpolation-filters" => {
                set!(
                    color_interpolation_filters,
                    keyword(|v| match v {
                        "srgb" => Some(Space::Srgb),
                        "linearrgb" | "auto" => Some(Space::Linear),
                        _ => None,
                    })
                )
            }
            "visibility" => set!(
                visibility,
                keyword(|v| match v {
                    "visible" => Some(true),
                    "hidden" | "collapse" => Some(false),
                    _ => None,
                })
            ),
            "opacity" => set!(opacity, opacity),
            "stop-color" => set!(stop_color, color),
            "stop-opacity" => set!(stop_opacity, opacity),
            "flood-color" => set!(flood_color, color),
            "flood-opacity" => set!(flood_opacity, opacity),
            "clip-path" => set!(clip_path, reference),
            "mask" => set!(mask, reference),
            "filter" => set!(filter, filter),
            "display" => set!(
                display,
                keyword(|v| match v {
                    "none" => Some(false),
                    "inline" | "block" | "inline-block" | "list-item" | "run-in" | "compact"
                    | "marker" | "table" | "inline-table" | "table-row-group"
                    | "table-header-group" | "table-footer-group" | "table-row"
                    | "table-column-group" | "table-column" | "table-cell" | "table-caption"
                    | "flex" | "inline-flex" | "grid" | "inline-grid" | "contents" => Some(true),
                    _ => None,
                })
            ),
            "mix-blend-mode" => set!(mix_blend_mode, keyword(blend_mode)),
            "isolation" => set!(
                isolation,
                keyword(|v| match v {
                    "auto" => Some(false),
                    "isolate" => Some(true),
                    _ => None,
                })
            ),
            "mask-type" => set!(
                mask_type,
                keyword(|v| match v {
                    "luminance" => Some(MaskKind::Luminance),
                    "alpha" => Some(MaskKind::Alpha),
                    _ => None,
                })
            ),
            "vector-effect" => set!(
                non_scaling_stroke,
                keyword(|v| match v {
                    "none" => Some(false),
                    "non-scaling-stroke" => Some(true),
                    _ => None,
                })
            ),
            "overflow" => set!(
                overflow_visible,
                keyword(|v| match v {
                    "visible" | "auto" => Some(true),
                    "hidden" | "scroll" | "clip" => Some(false),
                    _ => None,
                })
            ),
            _ => return false,
        }
        true
    }

    /// Records the declarations of a `style` attribute, of two of one
    /// property an `!important` one winning, else the later. O(l).
    pub fn declare_style(&mut self, style: &str, opentype: bool) {
        let declarations = split_declarations(style);
        for pass in [false, true] {
            for declaration in &declarations {
                let Some((name, value)) = declaration.split_once(':') else {
                    continue;
                };
                let (value, important) = match value.rsplit_once('!') {
                    Some((value, word)) if word.trim().eq_ignore_ascii_case("important") => {
                        (value, true)
                    }
                    _ => (value, false),
                };
                if important == pass {
                    let name = name.trim().to_ascii_lowercase();
                    self.declare(&name, value.trim(), opentype);
                }
            }
        }
    }
}

/// The declarations of a `style` value, split at semicolons outside
/// parentheses and quotes, comments removed. O(l).
fn split_declarations(style: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut depth = 0u32;
    let mut quote = None;
    let mut chars = style.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            current.push(c);
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut last = ' ';
                for c in chars.by_ref() {
                    if last == '*' && c == '/' {
                        break;
                    }
                    last = c;
                }
            }
            '"' | '\'' => {
                quote = Some(c);
                current.push(c);
            }
            '(' => {
                depth += 1;
                current.push(c);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                current.push(c);
            }
            ';' if depth == 0 => out.push(std::mem::take(&mut current)),
            _ => current.push(c),
        }
    }
    out.push(current);
    out
}

/// An opacity: a number or a percentage, clamped to 0 to 1. O(l).
fn opacity(value: &str) -> Option<f32> {
    let length = units::length(value)?;
    let v = match length.unit {
        units::Unit::None => length.value,
        units::Unit::Percent => length.value / 100.0,
        _ => return None,
    };
    Some(v.clamp(0.0, 1.0) as f32)
}

fn fill_rule(value: &str) -> Option<FillRule> {
    match value {
        "nonzero" => Some(FillRule::NonZero),
        "evenodd" => Some(FillRule::EvenOdd),
        _ => None,
    }
}

/// A `stroke-dasharray`: `none`, or lengths none of which is negative,
/// shared by the styles that take it, so inheriting it is O(1). O(l).
fn dasharray(value: &str) -> Option<Option<Arc<[Length]>>> {
    if value.eq_ignore_ascii_case("none") {
        return Some(None);
    }
    let lengths = units::lengths(value)?;
    if lengths.is_empty() || lengths.iter().any(|l| l.value < 0.0) {
        return None;
    }
    Some(Some(lengths.into()))
}

/// A mix-blend-mode keyword. O(1).
pub(super) fn blend_mode(value: &str) -> Option<Mode> {
    Some(match value {
        "normal" => Mode::SourceOver,
        "multiply" => Mode::Multiply,
        "screen" => Mode::Screen,
        "overlay" => Mode::Overlay,
        "darken" => Mode::Darken,
        "lighten" => Mode::Lighten,
        "color-dodge" => Mode::ColorDodge,
        "color-burn" => Mode::ColorBurn,
        "hard-light" => Mode::HardLight,
        "soft-light" => Mode::SoftLight,
        "difference" => Mode::Difference,
        "exclusion" => Mode::Exclusion,
        "hue" => Mode::Hue,
        "saturation" => Mode::Saturation,
        "color" => Mode::Color,
        "luminosity" => Mode::Luminosity,
        _ => return None,
    })
}

/// The id of a same-document `url(#id)`, with what follows it; `None`
/// when `value` does not start with a `url()` or it references another
/// document. O(l).
pub(super) fn url(value: &str) -> Option<(String, &str)> {
    let rest = after(value, "url(")?;
    let end = rest.find(')')?;
    let inner = rest[..end].trim();
    let inner = inner
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| inner.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(inner)
        .trim();
    let id = inner.strip_prefix('#')?;
    if id.is_empty() {
        return None;
    }
    Some((id.to_owned(), rest[end + 1..].trim()))
}

/// The id of an `href` to an element of the same document: `#id`.
/// O(l).
pub(super) fn href(value: &str) -> Option<&str> {
    let id = value.trim().strip_prefix('#')?;
    (!id.is_empty()).then_some(id)
}

/// A `clip-path` or `mask`: `none` or a same-document `url()`. O(l).
fn reference(value: &str) -> Option<Option<String>> {
    if value.eq_ignore_ascii_case("none") {
        return Some(None);
    }
    match url(value)? {
        (id, "") => Some(Some(id)),
        _ => None,
    }
}

/// A `filter`: `none`, a list of same-document `url()`s, or a list with
/// filter functions. O(l).
fn filter(value: &str) -> Option<FilterValue> {
    if value.eq_ignore_ascii_case("none") {
        return Some(FilterValue::None);
    }
    let mut ids = Vec::new();
    let mut rest = value.trim();
    while !rest.is_empty() {
        if after(rest, "url(").is_some() {
            let (id, after) = url(rest)?;
            ids.push(id);
            rest = after;
        } else {
            let open = rest.find('(')?;
            let name = &rest[..open];
            const FUNCTIONS: [&str; 10] = [
                "blur",
                "brightness",
                "contrast",
                "drop-shadow",
                "grayscale",
                "hue-rotate",
                "invert",
                "opacity",
                "saturate",
                "sepia",
            ];
            if !FUNCTIONS.iter().any(|f| f.eq_ignore_ascii_case(name)) {
                return None;
            }
            return Some(FilterValue::Functions);
        }
    }
    Some(FilterValue::Urls(ids))
}

/// A `fill` or `stroke` value. O(l).
fn paint(value: &str, opentype: bool) -> Option<Paint> {
    // Context paints, used by markers and `use` content, are not drawn.
    if ["none", "context-fill", "context-stroke"]
        .iter()
        .any(|word| word.eq_ignore_ascii_case(value))
    {
        return Some(Paint::None);
    }
    if after(value, "url(").is_some() {
        let (id, rest) = url(value)?;
        let fallback = if rest.is_empty() || rest.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(color(rest, opentype)?)
        };
        return Some(Paint::Server(id, fallback));
    }
    color(value, opentype).map(Paint::Color)
}

/// CSS Color 4's 148 named colours, sorted, from its table.
const KEYWORDS: [(&str, [u8; 3]); 148] = [
    ("aliceblue", [0xf0, 0xf8, 0xff]),
    ("antiquewhite", [0xfa, 0xeb, 0xd7]),
    ("aqua", [0x00, 0xff, 0xff]),
    ("aquamarine", [0x7f, 0xff, 0xd4]),
    ("azure", [0xf0, 0xff, 0xff]),
    ("beige", [0xf5, 0xf5, 0xdc]),
    ("bisque", [0xff, 0xe4, 0xc4]),
    ("black", [0x00, 0x00, 0x00]),
    ("blanchedalmond", [0xff, 0xeb, 0xcd]),
    ("blue", [0x00, 0x00, 0xff]),
    ("blueviolet", [0x8a, 0x2b, 0xe2]),
    ("brown", [0xa5, 0x2a, 0x2a]),
    ("burlywood", [0xde, 0xb8, 0x87]),
    ("cadetblue", [0x5f, 0x9e, 0xa0]),
    ("chartreuse", [0x7f, 0xff, 0x00]),
    ("chocolate", [0xd2, 0x69, 0x1e]),
    ("coral", [0xff, 0x7f, 0x50]),
    ("cornflowerblue", [0x64, 0x95, 0xed]),
    ("cornsilk", [0xff, 0xf8, 0xdc]),
    ("crimson", [0xdc, 0x14, 0x3c]),
    ("cyan", [0x00, 0xff, 0xff]),
    ("darkblue", [0x00, 0x00, 0x8b]),
    ("darkcyan", [0x00, 0x8b, 0x8b]),
    ("darkgoldenrod", [0xb8, 0x86, 0x0b]),
    ("darkgray", [0xa9, 0xa9, 0xa9]),
    ("darkgreen", [0x00, 0x64, 0x00]),
    ("darkgrey", [0xa9, 0xa9, 0xa9]),
    ("darkkhaki", [0xbd, 0xb7, 0x6b]),
    ("darkmagenta", [0x8b, 0x00, 0x8b]),
    ("darkolivegreen", [0x55, 0x6b, 0x2f]),
    ("darkorange", [0xff, 0x8c, 0x00]),
    ("darkorchid", [0x99, 0x32, 0xcc]),
    ("darkred", [0x8b, 0x00, 0x00]),
    ("darksalmon", [0xe9, 0x96, 0x7a]),
    ("darkseagreen", [0x8f, 0xbc, 0x8f]),
    ("darkslateblue", [0x48, 0x3d, 0x8b]),
    ("darkslategray", [0x2f, 0x4f, 0x4f]),
    ("darkslategrey", [0x2f, 0x4f, 0x4f]),
    ("darkturquoise", [0x00, 0xce, 0xd1]),
    ("darkviolet", [0x94, 0x00, 0xd3]),
    ("deeppink", [0xff, 0x14, 0x93]),
    ("deepskyblue", [0x00, 0xbf, 0xff]),
    ("dimgray", [0x69, 0x69, 0x69]),
    ("dimgrey", [0x69, 0x69, 0x69]),
    ("dodgerblue", [0x1e, 0x90, 0xff]),
    ("firebrick", [0xb2, 0x22, 0x22]),
    ("floralwhite", [0xff, 0xfa, 0xf0]),
    ("forestgreen", [0x22, 0x8b, 0x22]),
    ("fuchsia", [0xff, 0x00, 0xff]),
    ("gainsboro", [0xdc, 0xdc, 0xdc]),
    ("ghostwhite", [0xf8, 0xf8, 0xff]),
    ("gold", [0xff, 0xd7, 0x00]),
    ("goldenrod", [0xda, 0xa5, 0x20]),
    ("gray", [0x80, 0x80, 0x80]),
    ("green", [0x00, 0x80, 0x00]),
    ("greenyellow", [0xad, 0xff, 0x2f]),
    ("grey", [0x80, 0x80, 0x80]),
    ("honeydew", [0xf0, 0xff, 0xf0]),
    ("hotpink", [0xff, 0x69, 0xb4]),
    ("indianred", [0xcd, 0x5c, 0x5c]),
    ("indigo", [0x4b, 0x00, 0x82]),
    ("ivory", [0xff, 0xff, 0xf0]),
    ("khaki", [0xf0, 0xe6, 0x8c]),
    ("lavender", [0xe6, 0xe6, 0xfa]),
    ("lavenderblush", [0xff, 0xf0, 0xf5]),
    ("lawngreen", [0x7c, 0xfc, 0x00]),
    ("lemonchiffon", [0xff, 0xfa, 0xcd]),
    ("lightblue", [0xad, 0xd8, 0xe6]),
    ("lightcoral", [0xf0, 0x80, 0x80]),
    ("lightcyan", [0xe0, 0xff, 0xff]),
    ("lightgoldenrodyellow", [0xfa, 0xfa, 0xd2]),
    ("lightgray", [0xd3, 0xd3, 0xd3]),
    ("lightgreen", [0x90, 0xee, 0x90]),
    ("lightgrey", [0xd3, 0xd3, 0xd3]),
    ("lightpink", [0xff, 0xb6, 0xc1]),
    ("lightsalmon", [0xff, 0xa0, 0x7a]),
    ("lightseagreen", [0x20, 0xb2, 0xaa]),
    ("lightskyblue", [0x87, 0xce, 0xfa]),
    ("lightslategray", [0x77, 0x88, 0x99]),
    ("lightslategrey", [0x77, 0x88, 0x99]),
    ("lightsteelblue", [0xb0, 0xc4, 0xde]),
    ("lightyellow", [0xff, 0xff, 0xe0]),
    ("lime", [0x00, 0xff, 0x00]),
    ("limegreen", [0x32, 0xcd, 0x32]),
    ("linen", [0xfa, 0xf0, 0xe6]),
    ("magenta", [0xff, 0x00, 0xff]),
    ("maroon", [0x80, 0x00, 0x00]),
    ("mediumaquamarine", [0x66, 0xcd, 0xaa]),
    ("mediumblue", [0x00, 0x00, 0xcd]),
    ("mediumorchid", [0xba, 0x55, 0xd3]),
    ("mediumpurple", [0x93, 0x70, 0xdb]),
    ("mediumseagreen", [0x3c, 0xb3, 0x71]),
    ("mediumslateblue", [0x7b, 0x68, 0xee]),
    ("mediumspringgreen", [0x00, 0xfa, 0x9a]),
    ("mediumturquoise", [0x48, 0xd1, 0xcc]),
    ("mediumvioletred", [0xc7, 0x15, 0x85]),
    ("midnightblue", [0x19, 0x19, 0x70]),
    ("mintcream", [0xf5, 0xff, 0xfa]),
    ("mistyrose", [0xff, 0xe4, 0xe1]),
    ("moccasin", [0xff, 0xe4, 0xb5]),
    ("navajowhite", [0xff, 0xde, 0xad]),
    ("navy", [0x00, 0x00, 0x80]),
    ("oldlace", [0xfd, 0xf5, 0xe6]),
    ("olive", [0x80, 0x80, 0x00]),
    ("olivedrab", [0x6b, 0x8e, 0x23]),
    ("orange", [0xff, 0xa5, 0x00]),
    ("orangered", [0xff, 0x45, 0x00]),
    ("orchid", [0xda, 0x70, 0xd6]),
    ("palegoldenrod", [0xee, 0xe8, 0xaa]),
    ("palegreen", [0x98, 0xfb, 0x98]),
    ("paleturquoise", [0xaf, 0xee, 0xee]),
    ("palevioletred", [0xdb, 0x70, 0x93]),
    ("papayawhip", [0xff, 0xef, 0xd5]),
    ("peachpuff", [0xff, 0xda, 0xb9]),
    ("peru", [0xcd, 0x85, 0x3f]),
    ("pink", [0xff, 0xc0, 0xcb]),
    ("plum", [0xdd, 0xa0, 0xdd]),
    ("powderblue", [0xb0, 0xe0, 0xe6]),
    ("purple", [0x80, 0x00, 0x80]),
    ("rebeccapurple", [0x66, 0x33, 0x99]),
    ("red", [0xff, 0x00, 0x00]),
    ("rosybrown", [0xbc, 0x8f, 0x8f]),
    ("royalblue", [0x41, 0x69, 0xe1]),
    ("saddlebrown", [0x8b, 0x45, 0x13]),
    ("salmon", [0xfa, 0x80, 0x72]),
    ("sandybrown", [0xf4, 0xa4, 0x60]),
    ("seagreen", [0x2e, 0x8b, 0x57]),
    ("seashell", [0xff, 0xf5, 0xee]),
    ("sienna", [0xa0, 0x52, 0x2d]),
    ("silver", [0xc0, 0xc0, 0xc0]),
    ("skyblue", [0x87, 0xce, 0xeb]),
    ("slateblue", [0x6a, 0x5a, 0xcd]),
    ("slategray", [0x70, 0x80, 0x90]),
    ("slategrey", [0x70, 0x80, 0x90]),
    ("snow", [0xff, 0xfa, 0xfa]),
    ("springgreen", [0x00, 0xff, 0x7f]),
    ("steelblue", [0x46, 0x82, 0xb4]),
    ("tan", [0xd2, 0xb4, 0x8c]),
    ("teal", [0x00, 0x80, 0x80]),
    ("thistle", [0xd8, 0xbf, 0xd8]),
    ("tomato", [0xff, 0x63, 0x47]),
    ("turquoise", [0x40, 0xe0, 0xd0]),
    ("violet", [0xee, 0x82, 0xee]),
    ("wheat", [0xf5, 0xde, 0xb3]),
    ("white", [0xff, 0xff, 0xff]),
    ("whitesmoke", [0xf5, 0xf5, 0xf5]),
    ("yellow", [0xff, 0xff, 0x00]),
    ("yellowgreen", [0x9a, 0xcd, 0x32]),
];

/// A colour value; `opentype` reads `var(--colorN)` as palette entry N.
/// O(l), and flat however deep fallbacks nest.
pub(super) fn color(value: &str, opentype: bool) -> Option<ColorValue> {
    let mut entries = Vec::new();
    let mut value = Some(value.trim());
    while let Some(inner) = value
        .and_then(|v| after(v, "var("))
        .and_then(|v| v.strip_suffix(')'))
    {
        let (name, fallback) = match inner.split_once(',') {
            Some((name, fallback)) => (name.trim(), Some(fallback.trim())),
            None => (inner.trim(), None),
        };
        if !name.starts_with("--") {
            return None;
        }
        if opentype {
            entries.extend(palette_entry(name));
        }
        value = fallback;
    }
    if entries.len() > MAX_ENTRIES {
        return None;
    }
    let literal = match value {
        Some(value) if value.eq_ignore_ascii_case("currentcolor") => Some(Literal::Current),
        Some(value) => Some(Literal::Rgba(rgba(value)?)),
        None => None,
    };
    Some(ColorValue {
        entries: (!entries.is_empty()).then(|| entries.into()),
        literal,
    })
}

/// The palette entry variable `name` stands for, N of `--colorN`. O(l).
fn palette_entry(name: &str) -> Option<u16> {
    name.strip_prefix("--color")
        .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .filter(|n| n.len() == 1 || !n.starts_with('0'))
        .and_then(|n| n.parse().ok())
}

/// An sRGB colour that is not `currentColor` or a variable. O(l).
fn rgba(value: &str) -> Option<Color> {
    if let Some(hex) = value.strip_prefix('#') {
        let digits: Vec<u8> = hex
            .bytes()
            .map(|b| (b as char).to_digit(16).map(|d| d as u8))
            .collect::<Option<_>>()?;
        let pair = |i: usize| f32::from(digits[i] * 16 + digits[i + 1]) / 255.0;
        let single = |i: usize| f32::from(digits[i] * 17) / 255.0;
        return match digits.len() {
            3 => Some([single(0), single(1), single(2), 1.0]),
            4 => Some([single(0), single(1), single(2), single(3)]),
            6 => Some([pair(0), pair(2), pair(4), 1.0]),
            8 => Some([pair(0), pair(2), pair(4), pair(6)]),
            _ => None,
        };
    }
    let lower = value.to_ascii_lowercase();
    if lower == "transparent" {
        return Some([0.0; 4]);
    }
    if let Ok(index) = KEYWORDS.binary_search_by(|(name, _)| name.cmp(&lower.as_str())) {
        let [r, g, b] = KEYWORDS[index].1;
        return Some([r, g, b].map(|c| f32::from(c) / 255.0)).map(|[r, g, b]| [r, g, b, 1.0]);
    }
    let (name, text) = lower.split_once('(')?;
    let (components, alpha, legacy) = arguments(text.strip_suffix(')')?)?;
    // A number of `whole` or a percentage, as a fraction; `none` is 0.
    let fraction = |component: Component, whole: f64| match component {
        Component::None => Some(0.0),
        Component::Number(n) => Some(n / whole),
        Component::Percent(p) => Some(p / 100.0),
        Component::Angle(_) => None,
    };
    let percent = |component: Component| matches!(component, Component::Percent(_));
    let [r, g, b] = match name {
        "rgb" | "rgba" => {
            // The comma-separated form takes three numbers or three
            // percentages, never both.
            let percents = components.into_iter().filter(|&c| percent(c)).count();
            if legacy && percents % 3 != 0 {
                return None;
            }
            let [r, g, b] = components.map(|c| fraction(c, 255.0));
            [r?, g?, b?]
        }
        "hsl" | "hsla" | "hwb" => {
            let [hue, second, third] = components;
            // `hwb()` has no comma-separated form, and that of `hsl()`
            // takes percentages.
            if legacy && !(name != "hwb" && percent(second) && percent(third)) {
                return None;
            }
            let hue = match hue {
                Component::None => 0.0,
                Component::Number(degrees) | Component::Angle(degrees) => {
                    degrees.rem_euclid(360.0) / 360.0
                }
                Component::Percent(_) => return None,
            };
            let (second, third) = (fraction(second, 100.0)?, fraction(third, 100.0)?);
            if name == "hwb" {
                hwb_to_rgb(hue, second, third)
            } else {
                hsl_to_rgb(hue, second.clamp(0.0, 1.0), third.clamp(0.0, 1.0))
            }
        }
        _ => return None,
    };
    Some([r, g, b, fraction(alpha, 1.0)?].map(|c| c.clamp(0.0, 1.0) as f32))
}

/// An argument of a colour function, an angle in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Component {
    None,
    Number(f64),
    Percent(f64),
    Angle(f64),
}

/// The three components and the alpha, 1 without one, of a colour
/// function's lower-case arguments, and whether commas separate them, the
/// legacy syntax, which has no `none`; else spaces do and a slash comes
/// before the alpha (CSS Color 4, "Color Syntax"). O(l).
fn arguments(text: &str) -> Option<([Component; 3], Component, bool)> {
    let legacy = text.contains(',');
    let mut cursor = Cursor::new(text);
    let mut components = [Component::None; 3];
    for (index, component) in components.iter_mut().enumerate() {
        if legacy && index > 0 {
            separator(&mut cursor, b',')?;
        }
        *component = argument(&mut cursor, legacy)?;
    }
    let mut alpha = Component::Number(1.0);
    if !cursor.at_end() {
        separator(&mut cursor, if legacy { b',' } else { b'/' })?;
        alpha = argument(&mut cursor, legacy)?;
    }
    cursor.at_end().then_some((components, alpha, legacy))
}

/// Skips the byte `separator`, `None` when another comes. O(1).
fn separator(cursor: &mut Cursor, separator: u8) -> Option<()> {
    (cursor.peek() == Some(separator)).then(|| cursor.pos += 1)
}

/// Reads one argument of [`arguments`] and the space around it. O(l).
fn argument(cursor: &mut Cursor, legacy: bool) -> Option<Component> {
    cursor.skip_space();
    let value = cursor.number();
    let start = cursor.pos;
    if value.is_some() && cursor.peek() == Some(b'%') {
        cursor.pos += 1;
    } else {
        while cursor.peek().is_some_and(|b| b.is_ascii_alphanumeric()) {
            cursor.pos += 1;
        }
    }
    let component = match (value, &cursor.bytes[start..cursor.pos]) {
        (None, b"none") if !legacy => Component::None,
        (Some(n), b"") => Component::Number(n),
        (Some(n), b"%") => Component::Percent(n),
        (Some(n), b"deg") => Component::Angle(n),
        (Some(n), b"grad") => Component::Angle(n * 0.9),
        (Some(n), b"rad") => Component::Angle(n.to_degrees()),
        (Some(n), b"turn") => Component::Angle(n * 360.0),
        _ => return None,
    };
    cursor.skip_space();
    Some(component)
}

/// CSS Color 3's HSL to RGB. O(1).
fn hsl_to_rgb(h: f64, s: f64, l: f64) -> [f64; 3] {
    let m2 = if l <= 0.5 {
        l * (s + 1.0)
    } else {
        l + s - l * s
    };
    let m1 = l * 2.0 - m2;
    let hue = |h: f64| {
        let h = h.rem_euclid(1.0);
        if h * 6.0 < 1.0 {
            m1 + (m2 - m1) * h * 6.0
        } else if h * 2.0 < 1.0 {
            m2
        } else if h * 3.0 < 2.0 {
            m1 + (m2 - m1) * (2.0 / 3.0 - h) * 6.0
        } else {
            m1
        }
    };
    [hue(h + 1.0 / 3.0), hue(h), hue(h - 1.0 / 3.0)]
}

/// CSS Color 4's HWB to RGB. O(1).
fn hwb_to_rgb(h: f64, w: f64, b: f64) -> [f64; 3] {
    if w + b >= 1.0 {
        return [w / (w + b); 3];
    }
    hsl_to_rgb(h, 1.0, 0.5).map(|c| c * (1.0 - w - b) + w)
}

/// What colours resolve against: the CPAL palette of an SVG-in-OpenType
/// document, and the initial value of `color`, the text's colour there
/// and black elsewhere; and whether a `currentColor` has resolved to that
/// initial value.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Context {
    /// Each CPAL entry, `None` for one that does not read.
    pub palette: Vec<Option<Color>>,
    pub foreground: Color,
    /// Whether gradients interpolate premultiplied, as the OpenType `SVG `
    /// table requires.
    pub opentype: bool,
    /// Set when a `currentColor` resolves to a colour of `foreground`'s
    /// bits: the inherited initial value, or a `color` of the same bits.
    pub reads_foreground: Cell<bool>,
}

impl ColorValue {
    /// The first of its palette entries that `context` has. O(1), of at
    /// most [`MAX_ENTRIES`].
    fn entry(&self, context: &Context) -> Option<Color> {
        let palette = &context.palette;
        let mut entries = self.entries.iter().flat_map(|entries| entries.iter());
        entries.find_map(|&entry| palette.get(usize::from(entry)).copied().flatten())
    }

    /// Whether no `var()` of it resolves and none has a fallback, which
    /// makes its declaration unset. O(1).
    fn unset(&self, context: &Context) -> bool {
        self.literal.is_none() && self.entry(context).is_none()
    }

    /// The colour as straight sRGB-encoded RGBA, `current` standing for
    /// `currentColor`, which the context records when it is the text
    /// colour. O(1).
    pub fn resolve(&self, current: Color, context: &Context) -> Color {
        if let Some(color) = self.entry(context) {
            return color;
        }
        match self.literal {
            Some(Literal::Rgba(color)) => color,
            Some(Literal::Current) => {
                if current.map(f32::to_bits) == context.foreground.map(f32::to_bits) {
                    context.reads_foreground.set(true);
                }
                current
            }
            None => BLACK,
        }
    }
}

/// An element's computed style.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Style {
    pub fill: Paint,
    pub fill_opacity: f32,
    pub fill_rule: FillRule,
    pub stroke: Paint,
    pub stroke_opacity: f32,
    pub stroke_width: Length,
    pub stroke_linecap: Cap,
    pub stroke_linejoin: Join,
    pub stroke_miterlimit: f32,
    pub stroke_dasharray: Option<Arc<[Length]>>,
    pub stroke_dashoffset: Length,
    pub clip_rule: FillRule,
    /// The resolved `color`.
    pub color: Color,
    pub color_interpolation: Space,
    pub color_interpolation_filters: Space,
    pub visible: bool,
    pub opacity: f32,
    pub stop_color: ColorValue,
    pub stop_opacity: f32,
    pub flood_color: ColorValue,
    pub flood_opacity: f32,
    pub clip_path: Option<String>,
    pub mask: Option<String>,
    pub filter: FilterValue,
    pub display: bool,
    pub mix_blend_mode: Mode,
    pub isolation: bool,
    pub mask_type: MaskKind,
    pub non_scaling_stroke: bool,
    pub overflow_visible: bool,
}

impl Style {
    /// The style of the root's parent: every initial value, `color` being
    /// the context's foreground.
    pub fn initial(context: &Context) -> Style {
        Style {
            fill: Paint::Color(Literal::Rgba(BLACK).into()),
            fill_opacity: 1.0,
            fill_rule: FillRule::NonZero,
            stroke: Paint::None,
            stroke_opacity: 1.0,
            stroke_width: Length::user(1.0),
            stroke_linecap: Cap::Butt,
            stroke_linejoin: Join::Miter,
            stroke_miterlimit: 4.0,
            stroke_dasharray: None,
            stroke_dashoffset: Length::ZERO,
            clip_rule: FillRule::NonZero,
            color: context.foreground,
            color_interpolation: Space::Srgb,
            color_interpolation_filters: Space::Linear,
            visible: true,
            opacity: 1.0,
            stop_color: Literal::Rgba(BLACK).into(),
            stop_opacity: 1.0,
            flood_color: Literal::Rgba(BLACK).into(),
            flood_opacity: 1.0,
            clip_path: None,
            mask: None,
            filter: FilterValue::None,
            display: true,
            mix_blend_mode: Mode::SourceOver,
            isolation: false,
            mask_type: MaskKind::Luminance,
            non_scaling_stroke: false,
            overflow_visible: true,
        }
    }

    /// The computed style of an element with `declared` properties whose
    /// parent's computed style is `self`; its initial `overflow` is hidden
    /// when `hides_overflow`, as for viewport-establishing elements.
    /// O(declared values).
    pub fn child(&self, declared: &Declarations, hides_overflow: bool, context: &Context) -> Style {
        let initial = Style::initial(context);
        macro_rules! inherited {
            ($field:ident) => {
                match &declared.$field {
                    Some(Declared::Value(v)) => v.clone(),
                    Some(Declared::Inherit) | None => self.$field.clone(),
                }
            };
        }
        macro_rules! own {
            ($field:ident, $initial:expr) => {
                match &declared.$field {
                    Some(Declared::Value(v)) => v.clone(),
                    Some(Declared::Inherit) => self.$field.clone(),
                    None => $initial,
                }
            };
        }
        let color = match &declared.color {
            Some(Declared::Value(v)) if !v.unset(context) => v.resolve(self.color, context),
            _ => self.color,
        };
        // A paint of an unresolved var() without a fallback is unset:
        // inherited.
        let paint = |declared: &Option<Declared<Paint>>, parent: &Paint| match declared {
            Some(Declared::Value(Paint::Color(v))) if v.unset(context) => parent.clone(),
            Some(Declared::Value(v)) => v.clone(),
            Some(Declared::Inherit) | None => parent.clone(),
        };
        Style {
            fill: paint(&declared.fill, &self.fill),
            fill_opacity: inherited!(fill_opacity),
            fill_rule: inherited!(fill_rule),
            stroke: paint(&declared.stroke, &self.stroke),
            stroke_opacity: inherited!(stroke_opacity),
            stroke_width: inherited!(stroke_width),
            stroke_linecap: inherited!(stroke_linecap),
            stroke_linejoin: inherited!(stroke_linejoin),
            stroke_miterlimit: inherited!(stroke_miterlimit),
            stroke_dasharray: inherited!(stroke_dasharray),
            stroke_dashoffset: inherited!(stroke_dashoffset),
            clip_rule: inherited!(clip_rule),
            color,
            color_interpolation: inherited!(color_interpolation),
            color_interpolation_filters: inherited!(color_interpolation_filters),
            visible: match &declared.visibility {
                Some(Declared::Value(v)) => *v,
                _ => self.visible,
            },
            opacity: own!(opacity, initial.opacity),
            stop_color: own!(stop_color, initial.stop_color),
            stop_opacity: own!(stop_opacity, initial.stop_opacity),
            flood_color: own!(flood_color, initial.flood_color),
            flood_opacity: own!(flood_opacity, initial.flood_opacity),
            clip_path: own!(clip_path, None),
            mask: own!(mask, None),
            filter: own!(filter, FilterValue::None),
            display: own!(display, true),
            mix_blend_mode: own!(mix_blend_mode, Mode::SourceOver),
            isolation: own!(isolation, false),
            mask_type: own!(mask_type, MaskKind::Luminance),
            non_scaling_stroke: own!(non_scaling_stroke, false),
            overflow_visible: own!(overflow_visible, !hides_overflow),
        }
    }
}
