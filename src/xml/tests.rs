use std::borrow::Cow;

use super::{Attribute, Element, Error, Event, MAX_DEPTH, Node, Reader, parse};

fn element<'a>(
    name: &'a str,
    attributes: &[(&'a str, &'a str)],
    children: Vec<Node<'a>>,
) -> Element<'a> {
    Element {
        name,
        attributes: attributes
            .iter()
            .map(|&(name, value)| Attribute {
                name,
                value: value.into(),
            })
            .collect(),
        children,
    }
}

fn text(text: &str) -> Node<'_> {
    Node::Text(text.into())
}

fn reason(input: &str) -> &'static str {
    parse(input).expect_err("the input is malformed").reason
}

#[test]
fn reads_a_wayland_protocol_tree() {
    let input = r#"<?xml version="1.0" encoding="UTF-8"?>
<protocol name="wayland">
  <!-- A comment. -->
  <copyright>Copyright &#169; 2008 Kristian H&#xF8;gsberg</copyright>
  <interface name="wl_display" version="1">
    <request name="sync"><arg name="callback" type="new_id" interface="wl_callback"/></request>
  </interface>
</protocol>
"#;
    let arg = element(
        "arg",
        &[
            ("name", "callback"),
            ("type", "new_id"),
            ("interface", "wl_callback"),
        ],
        vec![],
    );
    let request = element("request", &[("name", "sync")], vec![Node::Element(arg)]);
    let interface = element(
        "interface",
        &[("name", "wl_display"), ("version", "1")],
        vec![text("\n    "), Node::Element(request), text("\n  ")],
    );
    let copyright = element(
        "copyright",
        &[],
        vec![text("Copyright © 2008 Kristian Høgsberg")],
    );
    let expected = element(
        "protocol",
        &[("name", "wayland")],
        // The whitespace around the comment merges into one text node.
        vec![
            text("\n  \n  "),
            Node::Element(copyright),
            text("\n  "),
            Node::Element(interface),
            text("\n"),
        ],
    );
    assert_eq!(parse(input), Ok(expected));
}

#[test]
fn finds_attributes_and_child_elements() {
    let root = parse(r#"<a x="1" y="2">t<b/>u<c/></a>"#).unwrap();
    assert_eq!(root.attribute("y"), Some("2"));
    assert_eq!(root.attribute("z"), None);
    let names: Vec<&str> = root.elements().map(|e| e.name).collect();
    assert_eq!(names, ["b", "c"]);
}

#[test]
fn expands_predefined_entities_and_character_references() {
    let root =
        parse(r#"<a v="&lt;&gt;&amp;&apos;&quot;&#65;&#x42;">&lt;&#x1F600;&amp;amp;</a>"#).unwrap();
    assert_eq!(root.attribute("v"), Some("<>&'\"AB"));
    assert_eq!(root.children, [text("<😀&amp;")]);
}

#[test]
fn normalizes_line_ends_and_attribute_whitespace() {
    let root = parse("<a v=\"1\t2\r\n3&#9;4\">x\r\ny\rz</a>").unwrap();
    assert_eq!(root.attribute("v"), Some("1 2 3\t4"));
    assert_eq!(root.children, [text("x\ny\nz")]);
    let input =
        "<!DOCTYPE a [<!ENTITY e \"1\r\n2\r&#13;\n\">]><a v='&e;'>&e;<![CDATA[\r\n\r]]></a>";
    let root = parse(input).unwrap();
    assert_eq!(root.attribute("v"), Some("1 2   "));
    assert_eq!(root.children, [text("1\n2\n\r\n\n\n")]);
}

#[test]
fn reads_names_and_unchanged_values_as_slices() {
    let input = "<a·é b=\"c d\" e='&amp;'>f</a·é>";
    let mut reader = Reader::new(input, 1).unwrap();
    let Ok(Event::Start(name, [b, e])) = reader.event() else {
        panic!("an element of two attributes");
    };
    assert_eq!((name, b.name, e.name), ("a·é", "b", "e"));
    assert!(matches!(&b.value, Cow::Borrowed("c d")));
    assert!(matches!(&e.value, Cow::Owned(value) if value == "&"));
    let content = reader.event();
    assert!(matches!(content, Ok(Event::Text(Cow::Borrowed("f")))));
    assert!(matches!(reader.event(), Ok(Event::End)));
}

#[test]
fn keeps_cdata_literal_and_skips_instructions() {
    let root = parse("\u{feff}<a><![CDATA[<b>&amp;]]><?pi data?>!</a>").unwrap();
    assert_eq!(root.children, [text("<b>&amp;!")]);
}

#[test]
fn accepts_single_quotes_and_space_around_equals() {
    let root = parse("<a v = 'say \"hi\"' ></a >").unwrap();
    assert_eq!(root.attribute("v"), Some("say \"hi\""));
}

#[test]
fn expands_internal_subset_entities() {
    let input = r#"<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd" [
  <!ENTITY ns_svg "http://www.w3.org/2000/svg">
  <!ENTITY ns_both "&ns_svg; &#38;#38;">
  <!ELEMENT svg ANY>
  <!ATTLIST svg note CDATA "a > b">
  <!-- comment -->
]>
<svg xmlns="&ns_svg;">&ns_both;</svg>"#;
    let root = parse(input).unwrap();
    assert_eq!(root.attribute("xmlns"), Some("http://www.w3.org/2000/svg"));
    // `&#38;#38;` becomes `&#38;` in the replacement text, then `&` where it
    // is used, as XML 1.0's appendix D shows.
    assert_eq!(root.children, [text("http://www.w3.org/2000/svg &")]);
}

#[test]
fn keeps_the_first_declaration_of_an_entity() {
    let root = parse(r#"<!DOCTYPE a [<!ENTITY e "1"><!ENTITY e "2">]><a>&e;</a>"#).unwrap();
    assert_eq!(root.children, [text("1")]);
}

#[test]
fn ignores_entity_declarations_after_a_parameter_entity_reference() {
    let input = r#"<!DOCTYPE a [<!ENTITY % p "x"> %p; <!ENTITY e "1">]><a>&e;</a>"#;
    assert_eq!(reason(input), "undeclared entity");
}

#[test]
fn limits_entity_nesting_to_eight() {
    let declarations: String = (1..=9)
        .map(|i| format!("<!ENTITY e{i} \"&e{};\">", i + 1))
        .collect();
    let input = |reference: usize| {
        format!("<!DOCTYPE a [{declarations}<!ENTITY e10 \"x\">]><a>&e{reference};</a>")
    };
    // e3 nests through e10: eight expansions.
    assert_eq!(parse(&input(3)).unwrap().children, [text("x")]);
    // e2 needs nine.
    assert_eq!(reason(&input(2)), "entity references nested too deeply");
}

#[test]
fn rejects_recursive_entities() {
    assert_eq!(
        reason(r#"<!DOCTYPE a [<!ENTITY e "&e;">]><a>&e;</a>"#),
        "entity references nested too deeply"
    );
}

#[test]
fn limits_entity_expansion_to_the_input_size() {
    let input = r#"<!DOCTYPE a [
<!ENTITY a "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa">
<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
]><a>&c;</a>"#;
    assert_eq!(reason(input), "entity expansion larger than the input");
    // The same entities used within the budget expand.
    let small = input.replace("<a>&c;</a>", "<a>&a;&a;</a>");
    assert_eq!(parse(&small).unwrap().children, [text(&"a".repeat(100))]);
}

#[test]
fn never_fetches_external_entities() {
    let input = r#"<!DOCTYPE a [<!ENTITY x SYSTEM "file:///etc/passwd">]><a>&x;</a>"#;
    assert_eq!(reason(input), "reference to an external entity");
}

#[test]
fn rejects_markup_in_entity_replacement_text() {
    assert_eq!(
        reason(r#"<!DOCTYPE a [<!ENTITY e "<b/>">]><a>&e;</a>"#),
        "markup in entity replacement text"
    );
    assert_eq!(
        reason(r#"<!DOCTYPE a [<!ENTITY e "&#60;b/>">]><a>&e;</a>"#),
        "markup in entity replacement text"
    );
}

#[test]
fn rejects_malformed_documents() {
    assert_eq!(reason(""), "expected the root element");
    assert_eq!(reason("text"), "expected the root element");
    assert_eq!(reason("</>"), "expected the root element");
    assert_eq!(reason("<![CDATA[]]><a/>"), "expected the root element");
    assert_eq!(reason("<·/>"), "expected a name");
    assert_eq!(reason("<a>"), "unterminated element");
    assert_eq!(reason("<a></b>"), "mismatched end tag");
    assert_eq!(reason("<a/><b/>"), "content after the root element");
    assert_eq!(reason("<a/>text"), "content after the root element");
    assert_eq!(reason(r#"<a x="1" x="2"/>"#), "duplicate attribute");
    let many: String = (0..20).map(|i| format!("a{i}='' ")).collect();
    assert_eq!(reason(&format!("<a {many}a7=''/>")), "duplicate attribute");
    assert_eq!(
        reason(r#"<a x="1"y="2"/>"#),
        "expected whitespace before an attribute"
    );
    assert_eq!(reason(r#"<a x="<"/>"#), "'<' in an attribute value");
    assert_eq!(reason(r#"<a x="1/>"#), "unterminated quoted value");
    assert_eq!(reason("<a>&#0;</a>"), "invalid character reference");
    assert_eq!(reason("<a>&#xD800;</a>"), "invalid character reference");
    assert_eq!(reason("<a>&#x;</a>"), "invalid character reference");
    assert_eq!(reason("<a>&nope;</a>"), "undeclared entity");
    assert_eq!(reason("<a>& b;</a>"), "invalid reference");
    assert_eq!(reason("<a>&amp</a>"), "unterminated reference");
    assert_eq!(reason("<a><!-- x</a>"), "unterminated comment");
    assert_eq!(
        reason("<a><!ELEMENT a ANY></a>"),
        "declaration inside an element"
    );
    assert_eq!(
        reason(r#"<!DOCTYPE a [<!ENTITY e "%p;">]><a/>"#),
        "parameter entity reference in an entity value"
    );
}

#[test]
fn rejects_characters_that_xml_forbids_wherever_they_stand() {
    let places = [
        "<a>é #</a>",
        "<a b='é #'/>",
        "<a>&lt;é #</a>",
        "<a><![CDATA[#]]></a>",
        "<a><!--#--></a>",
        "<a><?b #?></a>",
        "<!DOCTYPE a [<!ENTITY b '#'>]><a/>",
        "<!DOCTYPE a [<!ELEMENT b #>]><a/>",
    ];
    for place in places {
        for forbidden in ["\0", "\u{1}", "\u{1f}", "\u{fffe}", "\u{ffff}"] {
            let error = Error {
                offset: place.find('#').unwrap(),
                reason: "character that XML forbids",
            };
            assert_eq!(parse(&place.replace('#', forbidden)), Err(error));
        }
        for allowed in ["\t", "\u{7f}", "\u{80}", "\u{f000}", "\u{fffd}"] {
            assert!(parse(&place.replace('#', allowed)).is_ok());
        }
    }
    // Nor may a name hold them, but others that start with the same byte.
    assert_eq!(parse("<ａ·ｂ/>").unwrap().name, "ａ·ｂ");
    assert_eq!(reason("<\u{ffff}/>"), "expected a name");
    assert_eq!(
        reason("<a\u{fffe}/>"),
        "expected whitespace before an attribute"
    );
}

#[test]
fn reports_the_offset_of_an_error() {
    assert_eq!(
        parse("<a>\n</b>"),
        Err(Error {
            offset: 6,
            reason: "mismatched end tag"
        })
    );
    let input = r#"<!DOCTYPE a [<!ENTITY e "&f;">]><a>&e;</a>"#;
    assert_eq!(
        parse(input),
        Err(Error {
            offset: input.find("&e;").unwrap(),
            reason: "undeclared entity"
        })
    );
}

#[test]
fn limits_element_nesting() {
    let nested = |depth: usize| format!("{}{}", "<a>".repeat(depth), "</a>".repeat(depth));
    let input = nested(MAX_DEPTH);
    let mut element = &parse(&input).unwrap();
    let mut levels = 1;
    while let Some(child) = element.elements().next() {
        element = child;
        levels += 1;
    }
    assert_eq!(levels, MAX_DEPTH);
    assert_eq!(reason(&nested(MAX_DEPTH + 1)), "elements nested too deeply");
    assert_eq!(
        reason(&format!(
            "{}<a/>{}",
            "<a>".repeat(MAX_DEPTH),
            "</a>".repeat(MAX_DEPTH)
        )),
        "elements nested too deeply"
    );
}

#[test]
fn counts_elements_against_a_limit() {
    let read = |limit: usize| {
        let mut reader = Reader::new("<a><b/><c><d/></c></a>", limit).unwrap();
        // Four elements start and end.
        (0..8).try_for_each(|_| reader.event().map(drop))
    };
    assert_eq!(read(4), Ok(()));
    let error = read(3).expect_err("four elements");
    assert_eq!(error.reason, "too many elements");
}
