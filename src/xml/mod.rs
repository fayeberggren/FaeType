//! The XML reader for SVG documents and Fontconfig configuration.
//!
//! [`parse`] reads a whole document into a tree of elements and text, nested
//! at most [`MAX_DEPTH`] deep, SVG's limit, so building, comparing, and
//! dropping the tree stays within the stack; [`parse_within`] also caps the
//! elements read, so an untrusted document's tree stays within a size its
//! reader chooses. It expands the five predefined entities, character references, and general
//! entities declared in the document's internal subset, with nesting at most
//! [`MAX_ENTITY_DEPTH`] and all entity expansions together at most the input's
//! size, so expansion cannot multiply the input. External entities are never
//! fetched: a reference to one is an error. Comments, processing instructions,
//! the XML declaration, and other markup declarations are skipped; names keep
//! their namespace prefixes. Line ends are normalized to `\n`.

use std::collections::HashMap;
use std::fmt;

#[cfg(test)]
mod tests;

/// The deepest nesting of elements, the root at depth 1.
pub const MAX_DEPTH: usize = 256;

/// The deepest nesting of entity references inside entity replacement text.
pub const MAX_ENTITY_DEPTH: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Element {
    pub name: String,
    pub attributes: Vec<Attribute>,
    pub children: Vec<Node>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribute {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    Element(Element),
    /// Character data, with references expanded; adjacent text is merged.
    Text(String),
}

/// Why a document was rejected, at a byte offset into the input with line
/// ends normalized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub offset: usize,
    pub reason: &'static str,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "byte {}: {}", self.offset, self.reason)
    }
}

impl std::error::Error for Error {}

impl Element {
    /// The value of the attribute named `name`. O(a) for a attributes.
    pub fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|attribute| attribute.name == name)
            .map(|attribute| attribute.value.as_str())
    }

    /// The child elements, skipping text. Iterating is O(c) for c children.
    pub fn elements(&self) -> impl Iterator<Item = &Element> {
        self.children.iter().filter_map(|node| match node {
            Node::Element(element) => Some(element),
            Node::Text(_) => None,
        })
    }
}

/// Parses a document and returns its root element. O(n + b log a) for n
/// input bytes, b of them attribute names, and at most a attributes an
/// element; entity expansion adds at most n.
pub fn parse(input: &str) -> Result<Element, Error> {
    parse_within(input, usize::MAX)
}

/// [`parse`], rejecting a document of more than `max_elements` elements.
/// O(n + b log a) as for [`parse`].
pub fn parse_within(input: &str, max_elements: usize) -> Result<Element, Error> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let normalized;
    let input = if input.contains('\r') {
        normalized = input.replace("\r\n", "\n").replace('\r', "\n");
        normalized.as_str()
    } else {
        input
    };
    Parser {
        input,
        pos: 0,
        entities: HashMap::new(),
        expanded: 0,
        elements: 0,
        max_elements,
    }
    .document()
}

enum Entity {
    /// Replacement text: the literal with character references expanded and
    /// general entity references kept for expansion where it is used.
    Internal(String),
    External,
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    entities: HashMap<String, Entity>,
    /// Bytes of replacement text expanded so far, at most `input.len()`.
    expanded: usize,
    /// Elements read so far, at most `max_elements`.
    elements: usize,
    max_elements: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, reason: &'static str) -> Error {
        Error {
            offset: self.pos,
            reason,
        }
    }

    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn starts_with(&self, prefix: &str) -> bool {
        self.rest().starts_with(prefix)
    }

    fn eat(&mut self, prefix: &str) -> bool {
        let found = self.starts_with(prefix);
        if found {
            self.pos += prefix.len();
        }
        found
    }

    fn expect(&mut self, prefix: &str, reason: &'static str) -> Result<(), Error> {
        if self.eat(prefix) {
            Ok(())
        } else {
            Err(self.error(reason))
        }
    }

    /// Skips whitespace and reports whether there was any. O(w) for w
    /// whitespace bytes.
    fn skip_space(&mut self) -> bool {
        let start = self.pos;
        let rest = self.rest();
        self.pos += rest.len() - rest.trim_start_matches([' ', '\t', '\n']).len();
        self.pos > start
    }

    /// Moves past the next `terminator` and returns the text before it. O(t)
    /// for t bytes scanned.
    fn until(&mut self, terminator: &str, reason: &'static str) -> Result<&'a str, Error> {
        let Some(length) = self.rest().find(terminator) else {
            return Err(self.error(reason));
        };
        let start = self.pos;
        self.pos += length + terminator.len();
        Ok(&self.input[start..start + length])
    }

    /// Reads a name: ASCII letters, `_`, `:`, or any character from U+00C0
    /// first, then also digits, `-`, `.`, and U+00B7. O(l) for l name bytes.
    fn name(&mut self) -> Result<&'a str, Error> {
        let rest = self.rest();
        let mut chars = rest.char_indices();
        match chars.next() {
            Some((_, c)) if is_name_start(c) => {}
            _ => return Err(self.error("expected a name")),
        }
        let length = chars
            .find(|&(_, c)| !is_name_char(c))
            .map_or(rest.len(), |(index, _)| index);
        let start = self.pos;
        self.pos += length;
        Ok(&self.input[start..start + length])
    }

    /// Reads a quoted literal and returns its contents. O(l) for l literal
    /// bytes.
    fn quoted(&mut self) -> Result<&'a str, Error> {
        let quote = if self.eat("\"") {
            "\""
        } else if self.eat("'") {
            "'"
        } else {
            return Err(self.error("expected a quoted value"));
        };
        self.until(quote, "unterminated quoted value")
    }

    /// Parses the whole document. O(n + b log a) as for [`parse`].
    fn document(mut self) -> Result<Element, Error> {
        self.misc()?;
        if self.starts_with("<!DOCTYPE") {
            self.doctype()?;
            self.misc()?;
        }
        if !self.starts_with("<") {
            return Err(self.error("expected the root element"));
        }
        let root = self.root()?;
        self.misc()?;
        if self.pos < self.input.len() {
            return Err(self.error("content after the root element"));
        }
        Ok(root)
    }

    /// Skips whitespace, comments, and processing instructions outside the
    /// root element. O(m) for m bytes skipped.
    fn misc(&mut self) -> Result<(), Error> {
        loop {
            self.skip_space();
            if self.eat("<!--") {
                self.until("-->", "unterminated comment")?;
            } else if self.eat("<?") {
                self.until("?>", "unterminated processing instruction")?;
            } else {
                return Ok(());
            }
        }
    }

    /// Reads `<!DOCTYPE`, recording the internal subset's general entities.
    /// O(d) for d declaration bytes.
    fn doctype(&mut self) -> Result<(), Error> {
        self.expect("<!DOCTYPE", "expected a document type declaration")?;
        if !self.skip_space() {
            return Err(self.error("expected whitespace"));
        }
        self.name()?;
        self.skip_space();
        if self.eat("SYSTEM") {
            self.skip_space();
            self.quoted()?;
        } else if self.eat("PUBLIC") {
            self.skip_space();
            self.quoted()?;
            self.skip_space();
            self.quoted()?;
        }
        self.skip_space();
        if self.eat("[") {
            self.internal_subset()?;
            self.skip_space();
        }
        self.expect(">", "unterminated document type declaration")
    }

    /// Reads the internal subset through its closing `]`. After a parameter
    /// entity reference, which this reader never expands, later entity
    /// declarations are skipped, as XML requires of a processor that does not
    /// read the referenced entity. O(d) for d subset bytes.
    fn internal_subset(&mut self) -> Result<(), Error> {
        let mut declare_entities = true;
        loop {
            self.skip_space();
            if self.eat("]") {
                return Ok(());
            } else if self.eat("<!--") {
                self.until("-->", "unterminated comment")?;
            } else if self.eat("<?") {
                self.until("?>", "unterminated processing instruction")?;
            } else if self.eat("%") {
                self.name()?;
                self.expect(";", "expected ';'")?;
                declare_entities = false;
            } else if self.eat("<!ENTITY") {
                self.entity_declaration(declare_entities)?;
            } else if self.eat("<!") {
                self.skip_declaration()?;
            } else {
                return Err(self.error("unexpected content in the internal subset"));
            }
        }
    }

    /// Reads one `<!ENTITY` declaration after its keyword. The first
    /// declaration of a name wins. O(d) for d declaration bytes.
    fn entity_declaration(&mut self, declare: bool) -> Result<(), Error> {
        if !self.skip_space() {
            return Err(self.error("expected whitespace"));
        }
        let parameter = self.eat("%");
        if parameter && !self.skip_space() {
            return Err(self.error("expected whitespace"));
        }
        let name = self.name()?.to_owned();
        if !self.skip_space() {
            return Err(self.error("expected whitespace"));
        }
        let entity = if self.eat("SYSTEM") {
            self.skip_space();
            self.quoted()?;
            Entity::External
        } else if self.eat("PUBLIC") {
            self.skip_space();
            self.quoted()?;
            self.skip_space();
            self.quoted()?;
            Entity::External
        } else {
            let start = self.pos + 1;
            let literal = self.quoted()?;
            Entity::Internal(replacement_text(literal, start)?)
        };
        // An unparsed entity's NDATA notation, if any, is skipped with the
        // rest of the declaration.
        self.until(">", "unterminated entity declaration")?;
        if declare && !parameter {
            self.entities.entry(name).or_insert(entity);
        }
        Ok(())
    }

    /// Skips an `<!ELEMENT`, `<!ATTLIST`, or `<!NOTATION` declaration,
    /// honoring quoted literals. O(d) for d declaration bytes.
    fn skip_declaration(&mut self) -> Result<(), Error> {
        loop {
            match self.rest().find(['>', '"', '\'']) {
                Some(index) if self.rest().as_bytes()[index] == b'>' => {
                    self.pos += index + 1;
                    return Ok(());
                }
                Some(index) => {
                    self.pos += index;
                    self.quoted()?;
                }
                None => return Err(self.error("unterminated declaration")),
            }
        }
    }

    /// Reads the root element and everything inside it with an explicit
    /// stack of open elements. O(r + b log a) for r bytes of the element plus
    /// its entity expansions, b bytes of attribute names, and at most a
    /// attributes an element.
    fn root(&mut self) -> Result<Element, Error> {
        self.expect("<", "expected the root element")?;
        let (root, empty) = self.start_tag()?;
        if empty {
            return Ok(root);
        }
        let mut open = vec![root];
        loop {
            if self.pos >= self.input.len() {
                return Err(self.error("unterminated element"));
            }
            let finished = if self.eat("</") {
                let name_offset = self.pos;
                let name = self.name()?;
                if open.last().is_none_or(|element| element.name != name) {
                    return Err(Error {
                        offset: name_offset,
                        reason: "mismatched end tag",
                    });
                }
                self.skip_space();
                self.expect(">", "expected '>'")?;
                open.pop()
            } else if self.eat("<!--") {
                self.until("-->", "unterminated comment")?;
                None
            } else if self.eat("<![CDATA[") {
                let text = self.until("]]>", "unterminated CDATA section")?;
                push_text(&mut open, text.to_owned());
                None
            } else if self.eat("<?") {
                self.until("?>", "unterminated processing instruction")?;
                None
            } else if self.starts_with("<!") {
                return Err(self.error("declaration inside an element"));
            } else if self.eat("<") {
                if open.len() == MAX_DEPTH {
                    return Err(self.error("elements nested too deeply"));
                }
                let (element, empty) = self.start_tag()?;
                if empty {
                    Some(element)
                } else {
                    open.push(element);
                    None
                }
            } else {
                let start = self.pos;
                let raw = &self.rest()[..self.rest().find('<').unwrap_or(self.rest().len())];
                self.pos += raw.len();
                let mut text = String::with_capacity(raw.len());
                self.character_data(start, raw, &mut text, false, 0)?;
                push_text(&mut open, text);
                None
            };
            if let Some(element) = finished {
                match open.last_mut() {
                    Some(parent) => parent.children.push(Node::Element(element)),
                    None => return Ok(element),
                }
            }
        }
    }

    /// Reads a start tag after its `<` and reports whether it was empty
    /// (`/>`). O(t + b log a) for t tag bytes plus their entity expansions and
    /// a attributes, whose names, b bytes, are sorted.
    fn start_tag(&mut self) -> Result<(Element, bool), Error> {
        if self.elements == self.max_elements {
            return Err(self.error("too many elements"));
        }
        self.elements += 1;
        let name = self.name()?.to_owned();
        let mut attributes: Vec<Attribute> = Vec::new();
        let empty = loop {
            let spaced = self.skip_space();
            if self.eat("/>") {
                break true;
            }
            if self.eat(">") {
                break false;
            }
            if !spaced {
                return Err(self.error("expected whitespace before an attribute"));
            }
            let name = self.name()?.to_owned();
            self.skip_space();
            self.expect("=", "expected '='")?;
            self.skip_space();
            let start = self.pos + 1;
            let raw = self.quoted()?;
            let mut value = String::with_capacity(raw.len());
            self.character_data(start, raw, &mut value, true, 0)?;
            attributes.push(Attribute { name, value });
        };
        if attributes.len() > 1 {
            let mut names: Vec<&str> = attributes.iter().map(|a| a.name.as_str()).collect();
            names.sort_unstable();
            if names.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(self.error("duplicate attribute"));
            }
        }
        Ok((
            Element {
                name,
                attributes,
                children: Vec::new(),
            },
            empty,
        ))
    }

    /// Appends `raw` to `out` with references expanded and, in attribute
    /// values, literal whitespace turned into spaces. `raw` starts at byte
    /// `offset` of the input; inside entity replacement text, where `depth`
    /// counts the expansions around `raw`, `offset` is the outermost
    /// reference's, which errors there report. O(l + e) for l bytes of `raw`
    /// and e bytes of entity expansion.
    fn character_data(
        &mut self,
        offset: usize,
        raw: &str,
        out: &mut String,
        attribute: bool,
        depth: usize,
    ) -> Result<(), Error> {
        let position = |index: usize| if depth == 0 { offset + index } else { offset };
        let at = |index: usize, reason| Error {
            offset: position(index),
            reason,
        };
        let specials: &[char] = if attribute {
            &['&', '<', '\t', '\n']
        } else {
            &['&', '<']
        };
        let mut index = 0;
        while let Some(found) = raw[index..].find(specials) {
            let special = index + found;
            out.push_str(&raw[index..special]);
            index = special + 1;
            match raw.as_bytes()[special] {
                b'<' if depth > 0 => return Err(at(special, "markup in entity replacement text")),
                b'<' => return Err(at(special, "'<' in an attribute value")),
                b'&' => {
                    let Some(length) = raw[special..].find(';') else {
                        return Err(at(special, "unterminated reference"));
                    };
                    let reference = &raw[special + 1..special + length];
                    index = special + length + 1;
                    if let Some(code) = reference.strip_prefix('#') {
                        let c = character_reference(code)
                            .ok_or(at(special, "invalid character reference"))?;
                        out.push(c);
                    } else if let Some(c) = predefined_entity(reference) {
                        out.push(c);
                    } else {
                        let text = match self.entities.get(reference) {
                            Some(Entity::Internal(text)) => text.clone(),
                            Some(Entity::External) => {
                                return Err(at(special, "reference to an external entity"));
                            }
                            None if is_name(reference) => {
                                return Err(at(special, "undeclared entity"));
                            }
                            None => return Err(at(special, "invalid reference")),
                        };
                        if depth == MAX_ENTITY_DEPTH {
                            return Err(at(special, "entity references nested too deeply"));
                        }
                        self.expanded += text.len();
                        if self.expanded > self.input.len() {
                            return Err(at(special, "entity expansion larger than the input"));
                        }
                        self.character_data(position(special), &text, out, attribute, depth + 1)?;
                    }
                }
                _ => out.push(' '),
            }
        }
        out.push_str(&raw[index..]);
        Ok(())
    }
}

/// Appends text to the innermost open element, merging it with a preceding
/// text node. O(l) for l bytes of text.
fn push_text(open: &mut [Element], text: String) {
    let Some(element) = open.last_mut() else {
        return;
    };
    if text.is_empty() {
        return;
    }
    match element.children.last_mut() {
        Some(Node::Text(previous)) => previous.push_str(&text),
        _ => element.children.push(Node::Text(text)),
    }
}

/// An entity value's replacement text: character references expanded,
/// general entity references kept, and parameter entity references rejected,
/// as XML forbids them in the internal subset's entity values. `offset` is
/// the literal's position in the input. O(l) for l literal bytes.
fn replacement_text(literal: &str, offset: usize) -> Result<String, Error> {
    let at = |index: usize, reason| Error {
        offset: offset + index,
        reason,
    };
    if let Some(index) = literal.find('%') {
        return Err(at(index, "parameter entity reference in an entity value"));
    }
    let mut out = String::with_capacity(literal.len());
    let mut index = 0;
    while let Some(found) = literal[index..].find('&') {
        let start = index + found;
        out.push_str(&literal[index..start]);
        let Some(length) = literal[start..].find(';') else {
            return Err(at(start, "unterminated reference"));
        };
        let reference = &literal[start + 1..start + length];
        if let Some(code) = reference.strip_prefix('#') {
            out.push(character_reference(code).ok_or(at(start, "invalid character reference"))?);
        } else if is_name(reference) {
            out.push_str(&literal[start..=start + length]);
        } else {
            return Err(at(start, "invalid reference"));
        }
        index = start + length + 1;
    }
    out.push_str(&literal[index..]);
    Ok(out)
}

/// The character of a reference's digits after `&#`: decimal, or hexadecimal
/// after `x`, if it is a character XML allows. O(l) for l digits.
fn character_reference(code: &str) -> Option<char> {
    let (digits, radix) = match code.strip_prefix('x') {
        Some(hex) => (hex, 16),
        None => (code, 10),
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    let c = char::from_u32(u32::from_str_radix(digits, radix).ok()?)?;
    let allowed = matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..);
    allowed.then_some(c)
}

fn predefined_entity(name: &str) -> Option<char> {
    match name {
        "lt" => Some('<'),
        "gt" => Some('>'),
        "amp" => Some('&'),
        "apos" => Some('\''),
        "quot" => Some('"'),
        _ => None,
    }
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == ':' || c >= '\u{c0}'
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == '-' || c == '.' || c == '\u{b7}'
}

/// Whether `text` is a whole name. O(l) for l bytes.
fn is_name(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(is_name_start) && chars.all(is_name_char)
}
