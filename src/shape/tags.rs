//! What a run's script and language say before any font is asked: their tags
//! in OpenType, the script's shaper, and its direction (`run.md`, Directions,
//! Scripts and languages, Languages, Which shaper).

#[rustfmt::skip]
#[path = "tables/languages.rs"]
mod data;

use std::ops::Range;

use super::{Direction, Shaper};
use crate::tables::Tag;
use crate::unicode::props::{GeneralCategory, GraphemeBreak, Script, get, script_code};

/// Up to three tags, in the order in which a table is asked for them.
pub(super) type Tags = [Option<Tag>; 3];

fn list(tags: &[&[u8; 4]]) -> Tags {
    std::array::from_fn(|place| tags.get(place).map(|tag| Tag::new(tag)))
}

/// The tags of a script, without those that stand for any script. O(1).
pub(super) fn tags_of(script: Script) -> Tags {
    let mut code = script_code(script);
    code[0].make_ascii_lowercase();
    list(match script {
        Script::Bengali => &[b"bng3", b"bng2", b"beng"],
        Script::Devanagari => &[b"dev3", b"dev2", b"deva"],
        Script::Gujarati => &[b"gjr3", b"gjr2", b"gujr"],
        Script::Gurmukhi => &[b"gur3", b"gur2", b"guru"],
        Script::Kannada => &[b"knd3", b"knd2", b"knda"],
        Script::Malayalam => &[b"mlm3", b"mlm2", b"mlym"],
        Script::Oriya => &[b"ory3", b"ory2", b"orya"],
        Script::Tamil => &[b"tml3", b"tml2", b"taml"],
        Script::Telugu => &[b"tel3", b"tel2", b"telu"],
        Script::Myanmar => &[b"mym2", b"mymr"],
        Script::Hiragana => &[b"kana"],
        Script::Lao => &[b"lao "],
        Script::Nko => &[b"nko "],
        Script::Vai => &[b"vai "],
        Script::Yi => &[b"yi  "],
        _ => return list(&[&code]),
    })
}

/// The OpenType tags of a script in the order in which a font is asked for
/// them, without `DFLT` and `latn` for fonts that lack them all. O(1).
pub fn script_tags(script: Script) -> Vec<Tag> {
    tags_of(script).into_iter().flatten().collect()
}

/// The shaper of a script for which `GSUB` chose `tag`, or `None` if it chose
/// none or is missing. O(1).
pub(super) fn shaper(script: Script, tag: Option<Tag>) -> Shaper {
    use Script::*;
    let tag = tag.map_or([0; 4], |tag| tag.0);
    match script {
        Syriac if &tag == b"DFLT" => Shaper::Default,
        Arabic | Syriac => Shaper::Arabic,
        Hebrew => Shaper::Hebrew,
        Khmer => Shaper::Khmer,
        Thai | Lao => Shaper::Thai,
        Hangul => Shaper::Hangul,
        _ if &tag == b"DFLT" || &tag == b"latn" => Shaper::Default,
        Myanmar if &tag == b"mymr" => Shaper::Default,
        Myanmar => Shaper::Myanmar,
        Bengali | Devanagari | Gujarati | Gurmukhi | Kannada | Malayalam | Oriya | Tamil
        | Telugu => {
            if tag[3] == b'3' {
                Shaper::Universal
            } else {
                Shaper::Indic
            }
        }
        Adlam | Ahom | Balinese | Batak | BeriaErfe | Bhaiksuki | Brahmi | Buginese | Buhid
        | Chakma | Cham | Chorasmian | CyproMinoan | DivesAkuru | Dogra | Duployan
        | EgyptianHieroglyphs | Elymaic | Garay | GunjalaGondi | MasaramGondi | Grantha
        | GurungKhema | Hanunoo | PahawhHmong | NyiakengPuachueHmong | Javanese | Jurchen
        | KayahLi | Kawi | Kharoshthi | Khojki | KhitanSmallScript | KiratRai | Kaithi
        | TaiTham | Lepcha | Limbu | Mahajani | Makasar | Mandaic | Manichaean | Marchen
        | Medefaidrin | Modi | Mongolian | MeeteiMayek | Multani | NagMundari | Nandinagari
        | Newa | Nko | OlOnal | OldUyghur | ProtoCuneiform | PhagsPa | PsalterPahlavi | Miao
        | Rejang | HanifiRohingya | Saurashtra | Seal | Sharada | Siddham | Sidetic | Khudawadi
        | Sinhala | Sogdian | OldSogdian | Soyombo | Sundanese | Sunuwar | SylotiNagri
        | Tagbanwa | Takri | TaiLe | TaiViet | TaiYo | Tifinagh | Tagalog | Tibetan | Tirhuta
        | Tangsa | Todhri | TolongSiki | Toto | TuluTigalari | Vithkuqi | Wancho | Yezidi
        | ZanabazarSquare => Shaper::Universal,
        _ => Shaper::Default,
    }
}

/// Whether a script takes another shaper than the Default one and Hangul's
/// when `GSUB` chose `gsub_script` for it, or `None` if it chose no tag or is
/// missing. O(1).
pub fn own_shaper(script: Script, gsub_script: Option<Tag>) -> bool {
    !matches!(
        shaper(script, gsub_script),
        Shaper::Default | Shaper::Hangul
    )
}

/// The direction of a script's letters, or `None` for a script written either
/// way. O(1).
#[rustfmt::skip]
pub fn native_direction(script: Script) -> Option<Direction> {
    use Script::*;
    match script {
        OldHungarian | OldItalic | Runic | Tifinagh => None,
        Adlam | Arabic | ImperialAramaic | Avestan | Chorasmian | Cypriot | Elymaic | Garay
        | Hatran | Hebrew | Kharoshthi | Lydian | Mandaic | Manichaean | MendeKikakui
        | MeroiticCursive | MeroiticHieroglyphs | OldNorthArabian | Nabataean | Nko | OldTurkic
        | OldUyghur | Palmyrene | InscriptionalPahlavi | PsalterPahlavi | Phoenician
        | InscriptionalParthian | HanifiRohingya | Samaritan | OldSouthArabian | Sidetic
        | Sogdian | OldSogdian | Syriac | Thaana | Yezidi => Some(Direction::RightToLeft),
        _ => Some(Direction::LeftToRight),
    }
}

/// Whether a run holds decimal digits or regional indicators and no letter. A
/// right-to-left script asked for left to right is then shaped as asked.
/// O(characters).
pub(super) fn digits_without_letters(run: &str) -> bool {
    use GeneralCategory::*;
    let mut digits = false;
    for character in run.chars() {
        let properties = get(character);
        match properties.general_category {
            Lu | Ll | Lt | Lm | Lo => return false,
            Nd => digits = true,
            _ => digits |= properties.grapheme_break == GraphemeBreak::RegionalIndicator,
        }
    }
    digits
}

/// The scripts and variants that have a tag of their own.
const BY_SUBTAG: [(u64, &[u8; 4]); 10] = [
    (number(b"arevmda"), b"HYE "),
    (number(b"fonipa"), b"IPPH"),
    (number(b"fonnapa"), b"APPH"),
    (number(b"fonupa"), b"UPPH"),
    (number(b"geok"), b"KGE "),
    (number(b"polyton"), b"PGR "),
    (number(b"provenc"), b"PRO "),
    (number(b"syre"), b"SYRE"),
    (number(b"syrj"), b"SYRJ"),
    (number(b"syrn"), b"SYRN"),
];

/// The tags of a language with a script or a region, the first row that fits.
/// `zh` stands for the languages that it encompasses too, but for `lzh` and
/// `yue`.
const BY_PLACE: [(u64, u64, &[&[u8; 4]]); 10] = [
    (number(b"zh"), number(b"hans"), &[b"ZHS "]),
    (number(b"zh"), number(b"hk"), &[b"ZHH "]),
    (number(b"zh"), number(b"mo"), &[b"ZHTM", b"ZHH "]),
    (number(b"zh"), number(b"tw"), &[b"ZHT "]),
    (number(b"zh"), number(b"hant"), &[b"ZHT "]),
    (number(b"lzh"), number(b"hans"), &[b"ZHS "]),
    (number(b"yue"), number(b"hans"), &[b"ZHS "]),
    (number(b"ga"), number(b"latg"), &[b"IRT "]),
    (number(b"mnw"), number(b"th"), &[b"MONT"]),
    (number(b"ro"), number(b"md"), &[b"MOL ", b"ROM "]),
];

/// What [`number`] gives for two letters, and for three.
const TWO_LETTERS: Range<u64> = 1 << 5..1 << 10;
const THREE_LETTERS: Range<u64> = 1 << 10..1 << 15;

/// The OpenType tags of a language, a BCP 47 string in any case, or of what
/// can be read of a malformed one. O(bytes + log `LANGUAGES`).
pub(super) fn language_tags(language: &str) -> Tags {
    let is_hyphen = |byte: &u8| matches!(byte, b'-' | b'_');
    let text = language.as_bytes();
    let end = text
        .iter()
        .position(|byte| !byte.is_ascii_alphanumeric() && !is_hyphen(byte));
    let text = &text[..end.unwrap_or(text.len())];
    let whole = number(text);
    if let Ok(row) = data::GRANDFATHERED.binary_search_by_key(&whole, |row| row.0) {
        return by_code(data::GRANDFATHERED[row].1.into());
    }

    let subtags = text.split(is_hyphen).take_while(|subtag| subtag.len() != 1);
    let mut names = subtags.map(number).peekable();
    let first = names.next().unwrap_or(0);
    let second = names.next_if(|name| THREE_LETTERS.contains(name));
    let code = second.unwrap_or(first);
    let script = names.peek().copied().unwrap_or(0);
    let mut region = 0;
    for name in names {
        if let Some(row) = BY_SUBTAG.iter().find(|row| row.0 == name) {
            return list(&[row.1]);
        }
        if region == 0 && TWO_LETTERS.contains(&name) {
            region = name;
        }
    }

    let tags = by_code(code);
    let chinese = tags[0] == Some(Tag::new(b"ZHS "));
    let code = if chinese { number(b"zh") } else { code };
    let mut rows = BY_PLACE.iter().filter(|row| row.0 == code);
    match rows.find(|row| row.1 == script || row.1 == region) {
        Some(row) => list(row.2),
        None => tags,
    }
}

/// The tags of a language by its code alone. O(log `LANGUAGES`).
fn by_code(code: u64) -> Tags {
    let first = data::LANGUAGES.partition_point(|row| u64::from(row.0) < code);
    let rows = data::LANGUAGES[first..].iter();
    let mut rows = rows.take_while(|row| u64::from(row.0) == code).peekable();
    if rows.peek().is_none() && THREE_LETTERS.contains(&code) {
        let [a, b, c] = [10, 5, 0].map(|shift| b'@' + (code >> shift & 31) as u8);
        return list(&[&[a, b, c, b' ']]);
    }
    std::array::from_fn(|_| data::TAGS.get(usize::from(rows.next()?.1)).map(Tag::new))
}

/// A name of letters in any case and hyphens as a number, five bits each, or 0
/// if it has anything else or more than the 12 that have room. O(1).
const fn number(name: &[u8]) -> u64 {
    let (mut number, mut place) = (0, 0);
    if name.len() > 12 {
        return 0;
    }
    while place < name.len() {
        let value = match name[place] {
            b'-' | b'_' => 27,
            letter if letter.is_ascii_alphabetic() => letter & 31,
            _ => return 0,
        };
        number = number << 5 | value as u64;
        place += 1;
    }
    number
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};

    use super::*;

    /// Every script by its code.
    fn scripts() -> BTreeMap<String, Script> {
        let scripts = ('\0'..=char::MAX).map(|c| get(c).script);
        let scripts: HashSet<Script> = scripts.collect();
        assert_eq!(scripts.len(), 178);
        let code = |script| script_code(script).escape_ascii().to_string();
        let scripts = scripts.into_iter();
        scripts.map(|script| (code(script), script)).collect()
    }

    /// The tags in the form of `tests/data/languages.txt`.
    fn text(tags: Tags) -> String {
        let tags: Vec<_> = tags.iter().flatten().map(|tag| tag.0).collect();
        let tags = tags.iter().map(|tag| tag.escape_ascii().to_string());
        let tags: Vec<_> = tags.map(|tag| tag.trim_end().to_string()).collect();
        match tags.is_empty() {
            true => "-".to_string(),
            false => tags.join(" "),
        }
    }

    #[test]
    fn every_script_has_the_tags_of_the_registry() {
        let named = "Beng bng3 bng2 beng, Deva dev3 dev2 deva, Gujr gjr3 gjr2 gujr, \
             Guru gur3 gur2 guru, Knda knd3 knd2 knda, Mlym mlm3 mlm2 mlym, \
             Orya ory3 ory2 orya, Telu tel3 tel2 telu, Taml tml3 tml2 taml, \
             Mymr mym2 mymr, Hira kana, Kana kana, Laoo lao, Nkoo nko, Vaii vai, Yiii yi";
        for (code, script) in scripts() {
            let row = named.split(", ").find_map(|row| row.strip_prefix(&code));
            let expected = row.map_or(code.to_ascii_lowercase(), |tags| tags[1..].to_string());
            assert_eq!(text(tags_of(script)), expected, "{code}");
            let tags: Vec<Tag> = tags_of(script).into_iter().flatten().collect();
            assert_eq!(script_tags(script), tags, "{code}");
        }
    }

    #[test]
    fn every_script_has_the_direction_of_its_letters() {
        let from_the_right = "Adlm Arab Armi Avst Chrs Cprt Elym Gara Hatr Hebr Khar Lydi Mand \
             Mani Mend Merc Mero Narb Nbat Nkoo Orkh Ougr Palm Phli Phlp Phnx Prti Rohg Samr \
             Sarb Sidt Sogd Sogo Syrc Thaa Yezi";
        for (code, script) in scripts() {
            let expected = if from_the_right.contains(&code) {
                Some(Direction::RightToLeft)
            } else if "Hung Ital Runr Tfng".contains(&code) {
                None
            } else {
                Some(Direction::LeftToRight)
            };
            assert_eq!(native_direction(script), expected, "{code}");
        }
    }

    #[test]
    fn every_script_has_its_shaper_for_each_tag_that_gsub_can_choose() {
        let indic = "Deva Beng Guru Gujr Orya Taml Telu Knda Mlym";
        let universal = "Adlm Ahom Bali Batk Berf Bhks Brah Bugi Buhd Cakm Cham Chrs Cpmn Diak \
             Dogr Dupl Egyp Elym Gara Gong Gonm Gran Gukh Hano Hmng Hmnp Java Jurc Kali Kawi \
             Khar Khoj Kits Krai Kthi Lana Lepc Limb Mahj Maka Mand Mani Marc Medf Modi Mong \
             Mtei Mult Nagm Nand Newa Nkoo Onao Ougr Pcun Phag Phlp Plrd Rjng Rohg Saur Seal \
             Shrd Sidd Sidt Sind Sinh Sogd Sogo Soyo Sund Sunu Sylo Tagb Takr Tale Tavt Tayo \
             Tfng Tglg Tibt Tirh Tnsa Todr Tols Toto Tutg Vith Wcho Yezi Zanb";
        for (code, script) in scripts() {
            let fallbacks = [None, Some(*b"DFLT"), Some(*b"dflt"), Some(*b"latn")];
            let fallbacks = fallbacks.map(|tag| tag.map(Tag));
            let chosen = tags_of(script).into_iter().filter(Option::is_some);
            for tag in chosen.chain(fallbacks) {
                let name = tag.map_or(*b"none", |tag| tag.0);
                let expected = match (code.as_str(), &name) {
                    ("Arab", _) => Shaper::Arabic,
                    ("Syrc", b"DFLT") => Shaper::Default,
                    ("Syrc", _) => Shaper::Arabic,
                    ("Hebr", _) => Shaper::Hebrew,
                    ("Khmr", _) => Shaper::Khmer,
                    ("Thai" | "Laoo", _) => Shaper::Thai,
                    ("Hang", _) => Shaper::Hangul,
                    (_, b"DFLT" | b"latn") => Shaper::Default,
                    ("Mymr", b"mymr") => Shaper::Default,
                    ("Mymr", _) => Shaper::Myanmar,
                    (code, [.., b'3']) if indic.contains(code) => Shaper::Universal,
                    (code, _) if indic.contains(code) => Shaper::Indic,
                    (code, _) if universal.contains(code) => Shaper::Universal,
                    _ => Shaper::Default,
                };
                assert_eq!(shaper(script, tag), expected, "{code} {tag:?}");
                let own = !matches!(expected, Shaper::Default | Shaper::Hangul);
                assert_eq!(own_shaper(script, tag), own, "{code} {tag:?}");
            }
        }
    }

    #[test]
    fn digits_and_flags_count_until_a_letter_comes() {
        for (run, expected) in [
            ("", false),
            ("1", true),
            ("\u{661}\u{66B}\u{662}", true),
            ("(12:30)", true),
            ("\u{1F1F3}\u{1F1F4}", true),
            ("...", false),
            // A mark, a Roman numeral and a superscript are none of them.
            ("\u{64B}\u{2160}\u{B2}", false),
            ("12 \u{627}", false),
            ("a1", false),
            ("1\u{2B0}", false),
        ] {
            assert_eq!(digits_without_letters(run), expected, "{run:?}");
        }
    }

    #[test]
    fn every_language_has_the_tags_of_the_registries() {
        let rows = include_str!("../../tests/data/languages.txt").lines();
        let rows: Vec<_> = rows.filter(|row| !row.starts_with('#')).collect();
        assert_eq!(rows.len(), 1286);
        let mut listed = Vec::new();
        for row in rows {
            let (code, tags) = row.split_once(' ').unwrap();
            for code in [code.to_string(), code.to_ascii_uppercase()] {
                assert_eq!(text(language_tags(&code)), tags, "{code}");
            }
            listed.push(code);
        }
        // Any other code gives its own capitals if it has three letters.
        for code in (0..27 * 26 * 26).map(|n| [n / 676, n / 26 % 26 + 1, n % 26 + 1]) {
            let letters = code.iter().filter(|letter| **letter != 0);
            let code: String = letters
                .map(|&letter| (b'`' + letter as u8) as char)
                .collect();
            if !listed.contains(&code.as_str()) {
                let expected = match code.len() {
                    3 => code.to_ascii_uppercase(),
                    _ => "-".to_string(),
                };
                assert_eq!(text(language_tags(&code)), expected);
            }
        }
    }

    #[test]
    fn a_script_a_variant_or_a_region_can_decide() {
        // The languages that `zh` encompasses, but for `lzh` and `yue`.
        let encompassed = "cdo cjy cmn cnp cpx csp czh czo gan hak hnm hsn luh mnp nan sjc wuu";
        for code in encompassed.split(' ').chain(["zh"]) {
            for (rest, tags) in [
                ("", "ZHS"),
                ("-hans", "ZHS"),
                ("-Hans-HK", "ZHS"),
                ("-hans-tw", "ZHS"),
                ("-hk", "ZHH"),
                ("-Hant-HK", "ZHH"),
                ("-mo", "ZHTM ZHH"),
                ("-Hant-MO", "ZHTM ZHH"),
                ("-tw", "ZHT"),
                ("-Hant", "ZHT"),
                ("-hant-cn", "ZHT"),
                ("-cn", "ZHS"),
                ("-latn-tw", "ZHT"),
                // The first region counts, and a script directly behind.
                ("-cn-hk", "ZHS"),
                ("-tw-hk", "ZHT"),
                ("-cn-hant", "ZHS"),
            ] {
                let language = format!("{code}{rest}");
                assert_eq!(text(language_tags(&language)), tags, "{language}");
            }
        }
        for (language, tags) in [
            ("lzh-hans", "ZHS"),
            ("lzh-hant", "ZHT"),
            ("lzh-hk", "ZHT"),
            ("yue-hans-hk", "ZHS"),
            ("yue-tw", "ZHH"),
            ("ga-latg", "IRT"),
            ("ga-latn", "IRI IRT"),
            ("mnw-th", "MONT"),
            ("mnw-mm", "MON MONT"),
            ("ro-md", "MOL ROM"),
            ("ro-ro", "ROM"),
            ("ro-cyrl-md", "MOL ROM"),
            ("ko-hk", "KOR KOH"),
            ("hy-arevmda", "HYE"),
            ("en-fonipa", "IPPH"),
            ("en-US-fonnapa", "APPH"),
            ("fi-fonupa", "UPPH"),
            ("ka-Geok", "KGE"),
            ("el-polyton", "PGR"),
            ("fr-provenc", "PRO"),
            ("syr-Syre", "SYRE"),
            ("syr-syrj", "SYRJ"),
            ("syc-syrn", "SYRN"),
            // The first in the string wins, before any region.
            ("zh-hk-polyton-fonipa", "PGR"),
            ("syr-syrj-fonipa", "SYRJ"),
            // As a language they are nothing.
            ("fonipa", "-"),
            ("syre", "-"),
        ] {
            assert_eq!(text(language_tags(language)), tags, "{language}");
        }
    }

    #[test]
    fn a_malformed_string_counts_as_far_as_it_can_be_read() {
        for (language, tags) in [
            ("TR_tr.UTF-8", "TRK"),
            ("zh_HK.UTF-8@pinyin", "ZHH"),
            ("i_lux.UTF-8", "LTZ"),
            ("I-LUX", "LTZ"),
            ("en GB", "ENG"),
            ("tr\0", "TRK"),
            ("tr\u{E9}", "TRK"),
            ("\u{E9}tr", "-"),
            (".tr", "-"),
            // A second subtag of three letters takes the first one's place.
            ("zh-yue", "ZHH"),
            ("zh-yue-hans", "ZHS"),
            ("en-kor", "KOR"),
            ("abcd-hak", "ZHS"),
            ("en-aba", "-"),
            ("en-1ab", "ENG"),
            ("en-us-yue", "ENG"),
            // From a subtag of one character on nothing counts.
            ("en-u-kor", "ENG"),
            ("zh-u-co-hk", "ZHS"),
            ("zh-x-foo-hk", "ZHS"),
            ("el-x-polyton", "ELL"),
            ("x-tr", "-"),
            ("i-tr", "-"),
            ("q", "-"),
            // What is grandfathered is so as a whole.
            ("zh-min", "ZHS"),
            ("zh-min-hk", "MIN MLY"),
            ("i-lux-lu", "-"),
            // Neither letters nor a code.
            ("", "-"),
            ("-", "-"),
            ("---", "-"),
            ("-tr", "-"),
            ("-kor", "KOR"),
            ("e1", "-"),
            ("1ab", "-"),
            ("12", "-"),
            ("qqqq", "-"),
            ("zh--hk", "ZHH"),
            ("zh-12-hk", "ZHH"),
            ("zh-hk-", "ZHH"),
        ] {
            assert_eq!(text(language_tags(language)), tags, "{language:?}");
        }
    }

    #[test]
    fn a_long_string_is_read_to_its_end() {
        let many = |subtag: &str| format!("zh{}-hk", subtag.repeat(100_000));
        assert_eq!(text(language_tags(&many("-abcdefgh"))), "ZHH");
        assert_eq!(text(language_tags(&many("-abcdefghi"))), "ZHH");
        assert_eq!(text(language_tags(&many("-"))), "ZHH");
        assert_eq!(text(language_tags(&many("-1"))), "ZHS");
        assert_eq!(text(language_tags(&"zh".repeat(100_000))), "-");
        let polyton = many("-tw") + "-polyton";
        assert_eq!(text(language_tags(&polyton)), "PGR");
    }
}
