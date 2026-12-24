//! `src/unicode/tables/case.rs`: full case mappings and folding, from
//! `UnicodeData.txt`, `SpecialCasing.txt`, and `CaseFolding.txt`.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::trie;
use crate::ucd::{self, CODE_POINTS, Ucd};

/// The bit of a value that says that a mapping of the code point has a condition.
const CONDITIONAL: u16 = 1 << 15;

/// What a code point becomes in lowercase, uppercase, case folding, and
/// titlecase; `None` for itself.
type Case = [Option<Vec<u32>>; 4];

/// The places of the mappings that a text is searched for.
const LOWER: usize = 0;
const UPPER: usize = 1;
const FOLD: usize = 2;

/// One conditional mapping of `SpecialCasing.txt`.
struct Special {
    point: u32,
    language: Option<String>,
    condition: Option<String>,
    /// The code point's record where it applies, without a folding.
    case: Case,
}

/// Generates `tables/case.rs`. O(code points + UCD files).
pub fn generate(ucd: &Ucd, header: &str) -> Result<String, String> {
    let mut cases: HashMap<u32, Case> = HashMap::new();
    let single = |field: &str| -> Result<Option<Vec<u32>>, String> {
        let point = (!field.is_empty()).then(|| ucd::code_point(field));
        Ok(point.transpose()?.map(|point| vec![point]))
    };
    for datum in ucd::unicode_data(&ucd.read("UnicodeData.txt")?)? {
        let upper = single(datum.uppercase)?;
        // An empty Simple_Titlecase_Mapping is the Simple_Uppercase_Mapping.
        let title = single(datum.titlecase)?.or(upper.clone());
        let case = [single(datum.lowercase)?, upper, None, title];
        cases.insert(datum.first, case);
    }

    let mut specials = Vec::new();
    for line in ucd::lines(&ucd.read("SpecialCasing.txt")?)? {
        let mapping = |field: usize| {
            let target = ucd::sequence(line.fields[field])?;
            Ok::<_, String>((target != [line.first]).then_some(target))
        };
        // The file gives the lowercase, the titlecase, then the uppercase.
        let case = [mapping(0)?, mapping(2)?, None, mapping(1)?];
        let conditions = line.fields.get(3).copied().unwrap_or("");
        if conditions.is_empty() {
            cases.insert(line.first, case);
            continue;
        }
        let mut special = Special {
            point: line.first,
            language: None,
            condition: None,
            case,
        };
        for word in conditions.split_whitespace() {
            if word.chars().all(|c| c.is_ascii_lowercase()) {
                special.language = Some(word.to_string());
            } else {
                special.condition = Some(word.replace('_', ""));
            }
        }
        specials.push(special);
    }
    // Letters of ASCII are looked for most often.
    specials.sort_by_key(|special| special.point >= 0x80);

    let mut turkic = Vec::new();
    for line in ucd::lines(&ucd.read("CaseFolding.txt")?)? {
        let target = ucd::sequence(line.fields[1])?;
        match line.fields[0] {
            "C" | "F" => cases.entry(line.first).or_default()[FOLD] = Some(target),
            "T" => {
                let [from, to] = [line.first, target[0]].map(char::from_u32);
                let pair = (from.zip(to)).filter(|_| target.len() == 1);
                turkic.push(pair.ok_or("CaseFolding.txt: a T folding is not one character")?);
            }
            "S" => {}
            status => return Err(format!("CaseFolding.txt: unknown status {status}")),
        }
    }

    let mut sequences = String::new();
    let mut records: Vec<[i32; 4]> = Vec::new();
    // The number of the record of what `point` becomes.
    let mut record = |point: u32, case: &Case| {
        let of = case.each_ref().map(|target| match target.as_deref() {
            None => 0,
            Some(&[single]) => (single as i32 - point as i32) << 1,
            Some(target) => {
                let target: String = target.iter().filter_map(|&c| char::from_u32(c)).collect();
                let start = sequences.find(&target).unwrap_or_else(|| {
                    sequences.push_str(&target);
                    sequences.len() - target.len()
                });
                (start << 6 | target.len() << 1 | 1) as i32
            }
        });
        let place = records.iter().position(|record| *record == of);
        place.unwrap_or_else(|| {
            records.push(of);
            records.len() - 1
        }) as u16
    };
    record(0, &Case::default());
    let mut values = vec![0; CODE_POINTS];
    for point in 0..CODE_POINTS as u32 {
        if let Some(case) = cases.get(&point) {
            values[point as usize] = record(point, case);
        }
    }
    let special_records: Vec<u16> = (specials.iter().map(|s| record(s.point, &s.case))).collect();
    for point in
        (specials.iter().map(|special| special.point)).chain(turkic.iter().map(|t| t.0.into()))
    {
        values[point as usize] |= CONDITIONAL;
    }
    // The values of the characters that change by each mapping, in a language at
    // least.
    let changed = [LOWER, UPPER, FOLD].map(|kind| {
        let changing = cases.iter().filter(|(_, case)| case[kind].is_some());
        let conditional = specials.iter().filter(|special| {
            let otherwise = cases
                .get(&special.point)
                .and_then(|case| case[kind].as_ref());
            special.case[kind].as_ref() != otherwise
        });
        let points = changing.map(|(&point, _)| point);
        let points = points.chain(conditional.map(|special| special.point));
        (points.map(|point| values[point as usize])).collect::<HashSet<u16>>()
    });

    let conditions = specials.iter().filter_map(|s| s.condition.as_deref());
    let conditions = Vec::from_iter(conditions.collect::<BTreeSet<_>>()).join(", ");
    let mut out = String::from(header);
    let doc = "The casing contexts of `SpecialCasing.txt` (Unicode, Table 3-17).";
    let condition = format!("#[derive(Clone, Copy)]\npub enum Condition {{ {conditions} }}");
    trie::item(&mut out, doc, &condition);
    let doc = "A conditional mapping of `SpecialCasing.txt`: `c` maps by the place `case` of\n\
        `MAPPINGS`, which has no folding, where `condition` holds, in text of\n\
        `language`, a BCP 47 primary subtag; `None` stands for any.";
    let special = "pub struct Special {
    pub c: char,
    pub language: Option<&'static str>,
    pub condition: Option<Condition>,
    pub case: u16,
}";
    trie::item(&mut out, doc, special);
    let doc = "The bit of a value that says that `SPECIAL` or `TURKIC_FOLDS` has the\n\
        character; the others are its place in each of the `MAPPINGS`.";
    let conditional = format!("pub const CONDITIONAL: u16 = {CONDITIONAL:#X};");
    trie::item(&mut out, doc, &conditional);
    let mappings = [0, 1, 2, 3].map(|kind| {
        let of: Vec<i32> = records.iter().map(|record| record[kind]).collect();
        format!("{of:?}")
    });
    let doc = "What characters become, for each `Kind` in its order and each value: twice\n\
        the way to another character, or an odd number whose bits from 6 on are the\n\
        start of a sequence in `SEQUENCES` and whose bits 1 to 5 its length.";
    let element = format!("[i32; {}]", records.len());
    trie::array(&mut out, doc, "MAPPINGS", &element, &mappings);
    let sequences = sequences.escape_unicode();
    let sequences = format!("pub static SEQUENCES: &str = \"{sequences}\";");
    trie::item(
        &mut out,
        "The sequences that characters become.",
        &sequences,
    );

    let specials = specials.iter().zip(special_records).map(|(special, case)| {
        let c = char::from_u32(special.point).expect("a character");
        let language = &special.language;
        let condition = special.condition.as_ref();
        let condition = condition.map_or("None".into(), |of| format!("Some(Condition::{of})"));
        format!(
            "Special {{ c: {c:?}, language: {language:?}, condition: {condition}, case: {case} }}"
        )
    });
    let specials: Vec<String> = specials.collect();
    let doc = "The conditional mappings, those of ASCII first.";
    trie::array(&mut out, doc, "SPECIAL", "Special", &specials);
    let doc = "The Turkic foldings, status T of `CaseFolding.txt`.";
    let turkic: Vec<String> = turkic.iter().map(|pair| format!("{pair:?}")).collect();
    trie::array(&mut out, doc, "TURKIC_FOLDS", "(char, char)", &turkic);

    let trie = trie::build(&values, 6);
    trie.write(&mut out, "the case mappings");
    let sets = changed.map(|changed| trie::set(&trie, &values, |value| changed.contains(&value)));
    trie::sets(
        &mut out,
        "The characters that change in lowercase, uppercase, and case folding",
        &sets,
    );
    Ok(out)
}
