//! The XML reader for SVG documents and Fontconfig configuration.
//!
//! [`Reader`] gives a document's elements and text one after another, their
//! names and values slices of the document wherever no reference or
//! whitespace rule changes them; [`parse`] builds a tree of them. Elements
//! nest at most [`MAX_DEPTH`] deep, SVG's limit, so comparing and dropping
//! the tree stays within the stack, and a reader takes at most the elements
//! its user chooses, so what an untrusted document makes stays within a size.
//! The five predefined entities, character references, and general entities
//! declared in the document's internal subset expand, with nesting at most
//! [`MAX_ENTITY_DEPTH`] and all entity expansions together at most the input's
//! size, so expansion cannot multiply the input. External entities are never
//! fetched: a reference to one is an error. Comments, processing instructions,
//! the XML declaration, and other markup declarations are skipped; names keep
//! their namespace prefixes. Line ends in text become `\n`. A character that
//! XML forbids is an error wherever it stands, written as it is or as a
//! reference.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

#[cfg(test)]
mod tests;

/// The deepest nesting of elements, the root at depth 1.
pub const MAX_DEPTH: usize = 256;

/// The deepest nesting of entity references inside entity replacement text.
pub const MAX_ENTITY_DEPTH: usize = 8;

/// An element of a tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Element<'a> {
    pub name: &'a str,
    pub attributes: Vec<Attribute<'a>>,
    pub children: Vec<Node<'a>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribute<'a> {
    pub name: &'a str,
    pub value: Cow<'a, str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node<'a> {
    Element(Element<'a>),
    /// Character data, with references expanded; adjacent text is merged.
    Text(Cow<'a, str>),
}

/// What a [`Reader`] comes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event<'a, 'r> {
    /// An element of this name and these attributes starts.
    Start(&'a str, &'r [Attribute<'a>]),
    /// The innermost open element ends.
    End,
    /// Character data in it, with references expanded: a CDATA section's, or
    /// that up to the next markup.
    Text(Cow<'a, str>),
}

/// Why a document was rejected, at a byte offset into it.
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

/// The value of the one of `attributes` named `name`. O(a) for a of them.
pub fn attribute<'r>(attributes: &'r [Attribute], name: &str) -> Option<&'r str> {
    let named = attributes.iter().find(|attribute| attribute.name == name);
    named.map(|attribute| &*attribute.value)
}

impl<'a> Element<'a> {
    /// The value of the attribute named `name`. O(a) for a attributes.
    pub fn attribute(&self, name: &str) -> Option<&str> {
        attribute(&self.attributes, name)
    }

    /// The child elements, skipping text. Iterating is O(c) for c children.
    pub fn elements(&self) -> impl Iterator<Item = &Element<'a>> {
        self.children.iter().filter_map(|node| match node {
            Node::Element(element) => Some(element),
            Node::Text(_) => None,
        })
    }
}

/// Parses a document and returns its root element. O(n + b log a) for n
/// input bytes, b of them attribute names, and at most a attributes an
/// element; entity expansion adds at most n.
pub fn parse(input: &str) -> Result<Element<'_>, Error> {
    let mut reader = Reader::new(input, usize::MAX)?;
    let mut open: Vec<Element> = Vec::new();
    loop {
        match reader.event()? {
            Event::Start(name, attributes) => open.push(Element {
                name,
                attributes: attributes.to_vec(),
                children: Vec::new(),
            }),
            Event::Text(text) => {
                if let Some(parent) = open.last_mut()
                    && !text.is_empty()
                {
                    match parent.children.last_mut() {
                        Some(Node::Text(previous)) => previous.to_mut().push_str(&text),
                        _ => parent.children.push(Node::Text(text)),
                    }
                }
            }
            Event::End => {
                if let Some(element) = open.pop() {
                    match open.last_mut() {
                        Some(parent) => parent.children.push(Node::Element(element)),
                        None => return Ok(element),
                    }
                }
            }
        }
    }
}

/// A reader of a document's elements and text, one after another.
pub struct Reader<'a> {
    input: &'a str,
    pos: usize,
    /// The replacement texts of the internal entities declared, their literals
    /// with character references expanded and general entity references kept
    /// for expansion where they are used; `None` for an external one.
    entities: HashMap<&'a str, Option<String>>,
    /// Bytes of replacement text expanded so far, at most `input.len()`.
    expanded: usize,
    /// The elements it may still read.
    elements: usize,
    /// The names of the open elements, but for one an empty tag starts.
    open: Vec<&'a str>,
    /// Whether the last tag was an empty element's, which ends next.
    empty: bool,
    /// The attributes of the last element that started.
    attributes: Vec<Attribute<'a>>,
}

impl<'a> Reader<'a> {
    /// A reader at the root element of `input`, which may hold at most
    /// `elements` elements. O(p) for the p bytes before it.
    pub fn new(input: &'a str, elements: usize) -> Result<Reader<'a>, Error> {
        let mut reader = Reader {
            input,
            pos: 0,
            entities: HashMap::new(),
            expanded: 0,
            elements,
            open: Vec::new(),
            empty: false,
            attributes: Vec::new(),
        };
        reader.eat("\u{feff}");
        reader.misc()?;
        if reader.eat("<!DOCTYPE") {
            reader.doctype()?;
            reader.misc()?;
        }
        match (reader.next(), reader.after()) {
            (b'<', next) if !matches!(next, b'!' | b'/' | END) => Ok(reader),
            _ => Err(reader.error("expected the root element")),
        }
    }

    /// The next element that starts or ends, or text; the root element's end
    /// is the last. O(l + b log a) for the l bytes read and expanded, b of
    /// them the names of a attributes; an element's name is read again at its
    /// end.
    pub fn event(&mut self) -> Result<Event<'a, '_>, Error> {
        if std::mem::take(&mut self.empty) {
            return self.end();
        }
        loop {
            match (self.next(), self.after()) {
                (b'<', b'/') => {
                    self.pos += 2;
                    let name = self.open.pop().unwrap_or_default();
                    self.expect(name, "mismatched end tag")?;
                    self.skip_space();
                    self.expect(">", "expected '>'")?;
                    return self.end();
                }
                (b'<', b'!' | b'?') => {
                    if self.eat("<![CDATA[") {
                        let text = self.until("]]>", "unterminated CDATA section")?;
                        return Ok(Event::Text(line_ends(text)));
                    } else if !self.skipped()? {
                        return Err(self.error("declaration inside an element"));
                    }
                }
                (b'<', _) => {
                    self.pos += 1;
                    let name = self.start_tag()?;
                    return Ok(Event::Start(name, &self.attributes));
                }
                _ if self.pos == self.input.len() => {
                    return Err(self.error("unterminated element"));
                }
                _ => return Ok(Event::Text(self.character_data(b'<')?)),
            }
        }
    }

    /// Ends an element, and with the root element the document. O(m) for m
    /// bytes after the root element.
    fn end(&mut self) -> Result<Event<'a, '_>, Error> {
        if self.open.is_empty() {
            self.misc()?;
            if self.pos < self.input.len() {
                return Err(self.error("content after the root element"));
            }
        }
        Ok(Event::End)
    }

    fn error(&self, reason: &'static str) -> Error {
        Error {
            offset: self.pos,
            reason,
        }
    }

    fn bytes(&self) -> &'a [u8] {
        &self.input.as_bytes()[self.pos..]
    }

    /// The next byte, [`END`] past the last. O(1).
    fn next(&self) -> u8 {
        *self.input.as_bytes().get(self.pos).unwrap_or(&END)
    }

    /// The byte after the next one, [`END`] past the last. O(1).
    fn after(&self) -> u8 {
        *self.input.as_bytes().get(self.pos + 1).unwrap_or(&END)
    }

    fn eat(&mut self, prefix: &str) -> bool {
        let found = self.bytes().starts_with(prefix.as_bytes());
        if found {
            self.pos += prefix.len();
        }
        found
    }

    #[inline(always)]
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
        while let b' ' | b'\t' | b'\n' | b'\r' = self.next() {
            self.pos += 1;
        }
        self.pos > start
    }

    /// Skips whitespace, which must be there. O(w) for w whitespace bytes.
    fn space(&mut self) -> Result<(), Error> {
        if self.skip_space() {
            Ok(())
        } else {
            Err(self.error("expected whitespace"))
        }
    }

    /// Moves past the next `terminator` and returns the text before it, whose
    /// characters XML has to allow. O(t) for t bytes scanned.
    fn until(&mut self, terminator: &str, reason: &'static str) -> Result<&'a str, Error> {
        let rest = &self.input[self.pos..];
        // Its first byte, which the search for a whole one costs more than.
        let first = |&(at, _): &(usize, &str)| rest[at..].starts_with(terminator);
        let mut found = rest.match_indices(char::from(terminator.as_bytes()[0]));
        let Some((length, _)) = found.find(first) else {
            return Err(self.error(reason));
        };
        let text = &rest[..length];
        check(text, self.pos)?;
        self.pos += length + terminator.len();
        Ok(text)
    }

    /// Reads a name: ASCII letters, `_`, `:`, or any character from U+00C0
    /// first, then also digits, `-`, `.`, and U+00B7. O(l) for l name bytes.
    #[inline(always)]
    fn name(&mut self) -> Result<&'a str, Error> {
        let start = self.pos;
        self.pos += name_length(self.bytes());
        if self.pos == start {
            return Err(self.error("expected a name"));
        }
        Ok(&self.input[start..self.pos])
    }

    /// Reads the quote that opens a literal. O(1).
    fn quote(&mut self) -> Result<u8, Error> {
        let quote @ (b'"' | b'\'') = self.next() else {
            return Err(self.error("expected a quoted value"));
        };
        self.pos += 1;
        Ok(quote)
    }

    /// Reads a quoted literal and returns its contents. O(l) for l literal
    /// bytes.
    fn quoted(&mut self) -> Result<&'a str, Error> {
        let quote = match self.quote()? {
            b'"' => "\"",
            _ => "'",
        };
        self.until(quote, "unterminated quoted value")
    }

    /// Skips whitespace, comments, and processing instructions outside the
    /// root element. O(m) for m bytes skipped.
    fn misc(&mut self) -> Result<(), Error> {
        self.skip_space();
        while self.skipped()? {
            self.skip_space();
        }
        Ok(())
    }

    /// Skips a comment or processing instruction, `false` when none is next.
    /// O(m) for its m bytes.
    fn skipped(&mut self) -> Result<bool, Error> {
        if self.eat("<!--") {
            self.until("-->", "unterminated comment")?;
        } else if self.eat("<?") {
            self.until("?>", "unterminated processing instruction")?;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// Reads a document type declaration after its keyword, recording the
    /// internal subset's general entities. O(d) for d declaration bytes.
    fn doctype(&mut self) -> Result<(), Error> {
        self.space()?;
        self.name()?;
        self.skip_space();
        self.external()?;
        self.skip_space();
        if self.eat("[") {
            self.internal_subset()?;
            self.skip_space();
        }
        self.expect(">", "unterminated document type declaration")
    }

    /// Skips an external identifier, `false` when none is next. O(l) for its
    /// l bytes.
    fn external(&mut self) -> Result<bool, Error> {
        if self.eat("PUBLIC") {
            self.skip_space();
            self.quoted()?;
        } else if !self.eat("SYSTEM") {
            return Ok(false);
        }
        self.skip_space();
        self.quoted()?;
        Ok(true)
    }

    /// Reads the internal subset through its closing `]`. After a parameter
    /// entity reference, which this reader never expands, later entity
    /// declarations are skipped, as XML requires of a processor that does not
    /// read the referenced entity. O(d) for d subset bytes.
    fn internal_subset(&mut self) -> Result<(), Error> {
        let mut declare_entities = true;
        loop {
            self.misc()?;
            if self.eat("]") {
                return Ok(());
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
        self.space()?;
        let parameter = self.eat("%");
        if parameter {
            self.space()?;
        }
        let name = self.name()?;
        self.space()?;
        let entity = if self.external()? {
            None
        } else {
            let start = self.pos + 1;
            Some(replacement_text(self.quoted()?, start)?)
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
        let start = self.pos;
        loop {
            match self.bytes() {
                [b'>', ..] => {
                    check(&self.input[start..self.pos], start)?;
                    self.pos += 1;
                    return Ok(());
                }
                [b'"' | b'\'', ..] => {
                    self.quoted()?;
                }
                [_, ..] => self.pos += 1,
                [] => return Err(self.error("unterminated declaration")),
            }
        }
    }

    /// Reads a start tag after its `<` into `attributes` and gives its name.
    /// O(t + b log a) for t tag bytes plus their entity expansions and a
    /// attributes, whose names, b bytes, are sorted.
    fn start_tag(&mut self) -> Result<&'a str, Error> {
        if self.open.len() == MAX_DEPTH {
            return Err(self.error("elements nested too deeply"));
        }
        let left = self.elements.checked_sub(1);
        self.elements = left.ok_or(self.error("too many elements"))?;
        let name = self.name()?;
        self.attributes.clear();
        loop {
            let spaced = self.skip_space();
            if matches!(self.next(), b'>' | b'/') {
                break;
            }
            if !spaced {
                return Err(self.error("expected whitespace before an attribute"));
            }
            let name = self.name()?;
            self.skip_space();
            self.expect("=", "expected '='")?;
            self.skip_space();
            let quote = self.quote()?;
            let value = self.character_data(quote)?;
            self.expect(
                if quote == b'"' { "\"" } else { "'" },
                "unterminated quoted value",
            )?;
            self.attributes.push(Attribute { name, value });
        }
        self.empty = self.next() == b'/';
        self.pos += usize::from(self.empty);
        self.expect(">", "expected '>'")?;
        if repeats(&self.attributes) {
            return Err(self.error("duplicate attribute"));
        }
        if !self.empty {
            self.open.push(name);
        }
        Ok(name)
    }

    /// Reads up to the byte `end`, `<` for text and else a value's quote, or
    /// to the document's end, with references expanded and line ends as `\n`,
    /// or, in a value, whitespace as spaces. O(l + e) for l bytes and e bytes
    /// of entity expansion.
    #[inline(always)]
    fn character_data(&mut self, end: u8) -> Result<Cow<'a, str>, Error> {
        let rest = &self.input[self.pos..];
        let text = &rest[..plain(rest, end)];
        self.pos += text.len();
        if self.next() == end {
            return Ok(Cow::Borrowed(text));
        }
        self.changed(text, end).map(Cow::Owned)
    }

    /// What [`Self::character_data`] gives where more than its start, `text`,
    /// comes before the byte `end`. O(l + e) for l bytes and e bytes of entity
    /// expansion.
    #[cold]
    fn changed(&mut self, text: &str, end: u8) -> Result<String, Error> {
        let mut out = String::from(text);
        let rest = &self.input[self.pos..];
        self.pos += self.expand(rest, end, 0, self.pos, &mut out)?;
        Ok(out)
    }

    /// Appends `text` to `out` as [`Self::character_data`] reads it, up to the
    /// byte `end`, and gives the length read. Entity replacement text, where
    /// `depth` counts the expansions around it, it reads whole. `offset` is
    /// where `text` starts in the input, or in such a text the outermost
    /// reference, which errors there report. O(l + e) for l bytes read and e
    /// bytes of entity expansion.
    fn expand(
        &mut self,
        text: &str,
        end: u8,
        depth: usize,
        offset: usize,
        out: &mut String,
    ) -> Result<usize, Error> {
        let mut rest = text;
        loop {
            let (plain, special) = rest.split_at(plain(rest, end));
            out.push_str(plain);
            let read = text.len() - special.len();
            let error = |reason| Error {
                offset: if depth == 0 { offset + read } else { offset },
                reason,
            };
            let Some(c) = special.chars().next() else {
                return Ok(read);
            };
            rest = &special[c.len_utf8()..];
            match c {
                _ if depth == 0 && c == char::from(end) => return Ok(read),
                '&' => {
                    let (reference, after) = reference(special).map_err(error)?;
                    rest = after;
                    match reference {
                        Reference::Character(c) => out.push(c),
                        Reference::Entity(name) => {
                            self.entity(name, end, depth, error("").offset, out)?;
                        }
                    }
                }
                '<' if depth == 0 => return Err(error("'<' in an attribute value")),
                '<' => return Err(error("markup in entity replacement text")),
                '\t' | '\n' | '\r' => {
                    let ends_line = c == '\r' && depth == 0;
                    if ends_line {
                        rest = rest.strip_prefix('\n').unwrap_or(rest);
                    }
                    out.push(match c {
                        _ if end != b'<' => ' ',
                        _ if ends_line => '\n',
                        _ => c,
                    });
                }
                _ if !is_allowed(c) => return Err(error("character that XML forbids")),
                _ => out.push(c),
            }
        }
    }

    /// Appends what a reference to the entity `name` at `offset`, inside
    /// `depth` others, stands for in what ends with `end`. O(e) for e bytes of
    /// entity expansion.
    fn entity(
        &mut self,
        name: &str,
        end: u8,
        depth: usize,
        offset: usize,
        out: &mut String,
    ) -> Result<(), Error> {
        if let Some(c) = predefined_entity(name) {
            out.push(c);
            return Ok(());
        }
        let error = |reason| Error { offset, reason };
        let text = match self.entities.get(name) {
            Some(Some(text)) => text.clone(),
            Some(None) => return Err(error("reference to an external entity")),
            None => return Err(error("undeclared entity")),
        };
        if depth == MAX_ENTITY_DEPTH {
            return Err(error("entity references nested too deeply"));
        }
        self.expanded += text.len();
        if self.expanded > self.input.len() {
            return Err(error("entity expansion larger than the input"));
        }
        self.expand(&text, end, depth + 1, offset, out)?;
        Ok(())
    }
}

/// The length of the start of `text` that stands as it is in what ends with
/// `end`: text for `<`, else a value. O(n) for it.
fn plain(text: &str, end: u8) -> usize {
    match end {
        b'<' => run::<TEXT>(text.as_bytes()),
        _ => run::<VALUE>(text.as_bytes()),
    }
}

/// Whether two of `attributes` have one name. O(a) for a of them where each name
/// leaves a mark of its own, else O(b log a) for b bytes of names.
fn repeats(attributes: &[Attribute]) -> bool {
    let (mut marks, mut shared) = (0_u64, false);
    for attribute in attributes {
        let name = attribute.name.as_bytes();
        let ends = name.first().zip(name.last());
        let ends = ends.map_or(0, |(&a, &b)| 7 * u32::from(a) + u32::from(b));
        let mark = 1 << (ends.wrapping_add((name.len() as u32).wrapping_mul(11)) % 64);
        shared |= marks & mark != 0;
        marks |= mark;
    }
    if !shared {
        return false;
    }
    let mut names: Vec<&str> = attributes.iter().map(|a| a.name).collect();
    // By length first, which most names differ in.
    names.sort_unstable_by_key(|name| (name.len(), *name));
    names.windows(2).any(|pair| pair[0] == pair[1])
}

/// `text` with each line end as `\n`. O(l) for l bytes.
fn line_ends(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}

/// An entity value's replacement text: line ends as `\n`, character
/// references expanded, general entity references kept, and parameter entity
/// references rejected, as XML forbids them in the internal subset's entity
/// values. `offset` is the literal's position in the input. O(l) for l
/// literal bytes.
fn replacement_text(literal: &str, offset: usize) -> Result<String, Error> {
    let error = |rest: &str, reason| Error {
        offset: offset + literal.len() - rest.len(),
        reason,
    };
    let mut out = String::with_capacity(literal.len());
    let mut rest = literal;
    while let Some(length) = rest.find(['&', '%']) {
        let (text, special) = rest.split_at(length);
        out.push_str(&line_ends(text));
        if special.starts_with('%') {
            let reason = "parameter entity reference in an entity value";
            return Err(error(special, reason));
        }
        let (reference, after) = reference(special).map_err(|reason| error(special, reason))?;
        match reference {
            Reference::Character(c) => out.push(c),
            Reference::Entity(_) => out.push_str(&special[..special.len() - after.len()]),
        }
        rest = after;
    }
    out.push_str(&line_ends(rest));
    Ok(out)
}

/// What a reference stands for.
enum Reference<'a> {
    Character(char),
    /// The entity of this name.
    Entity(&'a str),
}

/// The reference that starts `text`, and the text after it. O(l) for the l
/// bytes to its `;`.
fn reference(text: &str) -> Result<(Reference<'_>, &str), &'static str> {
    let (name, rest) = text[1..].split_once(';').ok_or("unterminated reference")?;
    let reference = if let Some(code) = name.strip_prefix('#') {
        Reference::Character(character_reference(code).ok_or("invalid character reference")?)
    } else if is_name(name) {
        Reference::Entity(name)
    } else {
        return Err("invalid reference");
    };
    Ok((reference, rest))
}

/// Fails at the first character of `text`, which lies `offset` bytes into the
/// input, that XML forbids. O(l) for its l bytes.
fn check(text: &str, offset: usize) -> Result<(), Error> {
    // Few texts hold a byte that one starts with.
    let start = run::<ALLOWED>(text.as_bytes());
    match text[start..].char_indices().find(|&(_, c)| !is_allowed(c)) {
        Some((at, _)) => Err(Error {
            offset: offset + start + at,
            reason: "character that XML forbids",
        }),
        None => Ok(()),
    }
}

/// Whether a document may hold `c` (XML 1.0, 2.2, `Char`). O(1).
fn is_allowed(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{fffd}' | '\u{10000}'..)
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
    is_allowed(c).then_some(c)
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

/// What stands for the byte after a document's last: one that XML forbids.
const END: u8 = 0;

/// The first byte of U+FFFE and U+FFFF, which XML forbids, and of others.
const NONCHARACTER: u8 = 0xef;

/// The classes of a byte: whether it may start a name, stand in one, stay as it
/// is in text or in a quoted value, or stand in a document.
const START: u8 = 1;
const NAME: u8 = 2;
const TEXT: u8 = 4;
const VALUE: u8 = 8;
const ALLOWED: u8 = 16;

/// Whether `b` is of `class`. [`NONCHARACTER`] is of none, and U+0080 to
/// U+00BF, whose first byte is 0xc2, may not stand in a name, but for U+00B7.
/// O(1).
#[inline(always)]
const fn is(b: u8, class: u8) -> bool {
    let letter = matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'_' | b':' | 0xc3..);
    let digit = matches!(b, b'0'..=b'9' | b'-' | b'.' | 0x80..=0xc1);
    let line = (b == b'\t') | (b == b'\n');
    let markup = (b == b'&') | (b == b'<');
    let quote = (b == b'"') | (b == b'\'');
    let of = match class {
        START => letter,
        NAME => letter | digit,
        TEXT => ((b >= b' ') | line) & !markup,
        VALUE => (b >= b' ') & !markup & !quote,
        _ => (b >= b' ') | line | (b == b'\r'),
    };
    of & (b != NONCHARACTER)
}

/// The classes of each byte.
const CLASSES: [u8; 256] = {
    let mut classes = [0; 256];
    let mut b = 0;
    while b < 256 {
        let mut class = START;
        while class <= ALLOWED {
            classes[b] |= if is(b as u8, class) { class } else { 0 };
            class <<= 1;
        }
        b += 1;
    }
    classes
};

/// How many of the first of `bytes` are of `CLASS`. Past each 32 of them it
/// tries that many at once. O(n) for n of them.
fn run<const CLASS: u8>(bytes: &[u8]) -> usize {
    let mut length = 0;
    while let Some(&b) = bytes.get(length)
        && CLASSES[usize::from(b)] & CLASS != 0
    {
        length += 1;
        if length % 32 == 0 {
            let all = |block: &&[u8; 32]| block.iter().fold(true, |all, &b| all & is(b, CLASS));
            let blocks = bytes[length..].as_chunks().0;
            length += 32 * blocks.iter().take_while(all).count();
        }
    }
    length
}

/// The length of the name at the start of `bytes`, a text's, 0 for none.
/// O(l) for it.
#[inline(always)]
fn name_length(bytes: &[u8]) -> usize {
    let (mut length, mut class) = (0, START);
    while let Some(&b) = bytes.get(length) {
        length += if CLASSES[usize::from(b)] & class != 0 {
            1
        } else {
            // A character whose first byte alone does not tell.
            match bytes[length..] {
                [0xc2, 0xb7, ..] if length > 0 => 2,
                [0xef, 0xbf, 0xbe | 0xbf, ..] => break,
                [0xef, ..] => 3,
                _ => break,
            }
        };
        class = NAME;
    }
    length
}

/// Whether `text` is a whole name. O(l) for l bytes.
fn is_name(text: &str) -> bool {
    !text.is_empty() && name_length(text.as_bytes()) == text.len()
}
