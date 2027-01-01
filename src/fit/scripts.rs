//! Reference characters of the outline analysis: per script, the
//! standard characters whose horizontal stems give the standard stem
//! height, and the characters whose extrema give each blue zone. They are
//! those of FreeType's autofitter as the ttfautohint manual lists them
//! (`ttfautohint.html`, "Feature Analysis" and "Blue Zones", version
//! 1.8.4), the characters that need shaping (clusters and joining forms)
//! left out; the subscript, superscript, and Khmer-symbol styles, which
//! FreeType selects by code point ranges rather than script, are not
//! listed. CJK, which that manual does not cover, has its own: the top
//! and bottom of ideographs with horizontal strokes at their extremes. So do
//! the digits, for a face without Latin letters.

use super::super::unicode::props::Script;

/// The reference characters of a script, or of several that share them.
pub struct Characters {
    /// The scripts, none for the first three of [`REFERENCES`].
    pub scripts: &'static [Script],
    pub standard: &'static str,
    pub zones: &'static [Zone],
}

/// A blue zone: whether it aligns tops or bottoms, whether only flat
/// extrema measure it, and its characters.
pub struct Zone {
    pub top: bool,
    pub flat_only: bool,
    pub characters: &'static str,
}

const fn zone(top: bool, flat_only: bool, characters: &'static str) -> Zone {
    Zone {
        top,
        flat_only,
        characters,
    }
}

/// The places in [`REFERENCES`] of the characters that more than a script
/// chooses: what [`Reference::of`](super::Reference::of) falls back to. Those
/// after it stand in for it, in their order, in a face without Latin letters.
pub const LATIN: u8 = 0;
pub const KHUTSURI: u8 = 2;

/// The reference characters that a [`Reference`](super::Reference) holds the
/// place of, as the file of a shared strike does: another order needs another
/// `shared::strike::FORMAT`.
pub const REFERENCES: &[Characters] = &[
    // Latin.
    Characters {
        scripts: &[],
        standard: "oO0",
        zones: &[
            // Top of capital letters.
            zone(true, false, "THEZOCQS"),
            // Bottom of capital letters.
            zone(false, false, "HEZLOCUS"),
            // Top of ‘small f’ like letters.
            zone(true, false, "fijkdbh"),
            // Top of small letters.
            zone(true, false, "uvxzoesc"),
            // Bottom of small letters.
            zone(false, false, "nrxzoesc"),
            // Bottom of descenders of small letters.
            zone(false, false, "pqgjy"),
        ],
    },
    // Digits.
    Characters {
        scripts: &[],
        standard: "0",
        zones: &[
            // Top of digits.
            zone(true, false, "0123456789"),
            // Bottom of digits.
            zone(false, false, "0123456789"),
        ],
    },
    // Georgian Khutsuri.
    Characters {
        scripts: &[],
        standard: "ႶႱⴙ",
        zones: &[
            // Top of Asomtavruli letters.
            zone(true, false, "ႱႧႹႼႤႥႳႺ"),
            // Bottom of Asomtavruli letters.
            zone(false, false, "ႤႥႧႨႦႱႪႫ"),
            // Top of Nuskhuri letters.
            zone(true, false, "ⴁⴗⴂⴄⴅⴇⴔⴖ"),
            // Bottom of Nuskhuri letters.
            zone(false, false, "ⴈⴌⴖⴎⴃⴆⴋⴢ"),
            // Top of ascender Nuskhuri letters.
            zone(true, false, "ⴐⴑⴓⴕⴙⴛⴡⴣ"),
            // Bottom of Nuskhuri descender letters.
            zone(false, false, "ⴄⴅⴔⴕⴁⴂⴘⴝ"),
        ],
    },
    // Adlam.
    Characters {
        scripts: &[Script::Adlam],
        standard: "𞤌𞤮",
        zones: &[
            // Top of capital letters.
            zone(true, false, "𞤌𞤅𞤈𞤏𞤔𞤚"),
            // Bottom of capital letters.
            zone(false, false, "𞤂𞤖"),
            // Top of small letters.
            zone(true, false, "𞤬𞤮𞤻𞤼𞤾"),
            // Bottom of small letters.
            zone(false, false, "𞤤𞤨𞤩𞤭𞤴𞤸𞤺𞥀"),
        ],
    },
    // Arabic.
    Characters {
        scripts: &[Script::Arabic],
        standard: "ـلح",
        zones: &[
            // Top of letters with vertical stroke.
            zone(true, false, "اإلكطظ"),
            // Bottom of letters.
            zone(false, false, "تثطظك"),
            // Glyph joining.
            zone(true, false, "ـ"),
        ],
    },
    // Armenian.
    Characters {
        scripts: &[Script::Armenian],
        standard: "օՕ",
        zones: &[
            // Top of capital letters.
            zone(true, false, "ԱՄՒՓԲԳԴՕ"),
            // Bottom of capital letters.
            zone(false, false, "ՒՈՓՃՇՍՏՕ"),
            // Top of ascenders of small letters.
            zone(true, false, "եէիմվփֆփ"),
            // Top of small letters.
            zone(true, false, "այւսգջրօ"),
            // Bottom of small letters.
            zone(false, false, "հոճաեծսօ"),
            // Bottom of descenders of small letters.
            zone(false, false, "բըիլղպփց"),
        ],
    },
    // Avestan.
    Characters {
        scripts: &[Script::Avestan],
        standard: "𐬚",
        zones: &[
            // Top of letters.
            zone(true, false, "𐬀𐬁𐬐𐬛"),
            // Bottom of letters.
            zone(false, false, "𐬀𐬁"),
        ],
    },
    // Bamum.
    Characters {
        scripts: &[Script::Bamum],
        standard: "ꛁꛯ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꚧꚨꛛꛉꛁꛈꛫꛯ"),
            // Bottom of letters.
            zone(false, false, "ꚭꚳꚶꛬꚢꚽꛯ꛲"),
        ],
    },
    // Bengali.
    Characters {
        scripts: &[Script::Bengali],
        standard: "০৪",
        zones: &[
            // Baseline (flat glyphs only).
            zone(true, true, "অডতনবভলক"),
            // Top of ascenders.
            zone(true, false, "ইটঠিীৈৗ"),
            // Top of baseline.
            zone(true, false, "ওএডতনবলক"),
            // Bottom of base characters.
            zone(false, false, "অডতনবভলক"),
        ],
    },
    // Buhid.
    Characters {
        scripts: &[Script::Buhid],
        standard: "ᝋᝏ",
        zones: &[
            // Top of letters.
            zone(true, false, "ᝐᝈ"),
            // Top of large letters.
            zone(true, false, "ᝅᝊᝎ"),
            // Top of small letters.
            zone(true, false, "ᝂᝃᝉᝌ"),
            // Bottom of letters.
            zone(false, false, "ᝀᝃᝆᝉᝋᝏᝑ"),
        ],
    },
    // Chakma.
    Characters {
        scripts: &[Script::Chakma],
        standard: "𑄤𑄉𑄛",
        zones: &[
            // Top of letters.
            zone(true, false, "𑄃𑄅𑄉𑄙𑄗"),
            // Bottom of letters.
            zone(false, false, "𑄅𑄛𑄝𑄗𑄓"),
        ],
    },
    // Canadian Syllabics.
    Characters {
        scripts: &[Script::CanadianAboriginal],
        standard: "ᑌᓚ",
        zones: &[
            // Top of letters.
            zone(true, false, "ᗜᖴᐁᒣᑫᑎᔑᗰ"),
            // Bottom of letters.
            zone(false, false, "ᗶᖵᒧᐃᑌᒍᔑᗢ"),
            // Top of small letters.
            zone(true, false, "ᓓᓕᓀᓂᓄᕄᕆᘣ"),
            // Bottom of small letters.
            zone(false, false, "ᕃᓂᓀᕂᓗᓚᕆᘣ"),
            // Top of superscript letters.
            zone(true, false, "ᐪᙆᣘᐢᒾᣗᔆ"),
            // Bottom of superscript letters.
            zone(false, false, "ᙆᗮᒻᐞᔆᒡᒢᓑ"),
        ],
    },
    // Carian.
    Characters {
        scripts: &[Script::Carian],
        standard: "𐊫𐋉",
        zones: &[
            // Top of letters.
            zone(true, false, "𐊧𐊫𐊬𐊭𐊱𐊺𐊼𐊿"),
            // Bottom of letters.
            zone(false, false, "𐊣𐊧𐊷𐋀𐊫𐊸𐋉"),
        ],
    },
    // Cherokee.
    Characters {
        scripts: &[Script::Cherokee],
        standard: "ᎤᏅꮕ",
        zones: &[
            // Top of capital letters.
            zone(true, false, "ᏆᎻᎬᏃᎤᏣᎦᏕ"),
            // Bottom of capital letters.
            zone(false, false, "ᏆᎻᎬᏃᎤᏣᎦᏕ"),
            // Top of ascenders of small letters.
            zone(true, false, "ꮒꮤꮶꭴꭾꮗꮝꮿ"),
            // Top of small letters.
            zone(true, false, "ꮖꭼꮓꮠꮳꭶꮥꮻ"),
            // Bottom of small letters.
            zone(false, false, "ꮖꭼꮓꮠꮳꭶꮥꮻ"),
            // Bottom of descenders of small letters.
            zone(false, false, "ᏸꮐꭹꭻ"),
        ],
    },
    // Coptic.
    Characters {
        scripts: &[Script::Coptic],
        standard: "Ⲟⲟ",
        zones: &[
            // Top of capital letters.
            zone(true, false, "ⲌⲎⲠⳞⲞⲐⲤⳊ"),
            // Bottom of capital letters.
            zone(false, false, "ⳐⳘⳞⲎⲞⲐⳜⲰ"),
            // Top of small letters.
            zone(true, false, "ⲍⲏⲡⳟⲟⲑⲥⳋ"),
            // Bottom of small letters.
            zone(false, false, "ⳑⳙⳟⲏⲟⲑⳝⳒ"),
        ],
    },
    // Cypriot.
    Characters {
        scripts: &[Script::Cypriot],
        standard: "𐠅𐠣",
        zones: &[
            // Top of letters.
            zone(true, false, "𐠍𐠙𐠳𐠱𐠅𐠓𐠣𐠦"),
            // Bottom of letters.
            zone(false, false, "𐠃𐠊𐠛𐠣𐠳𐠵𐠐"),
            // Top of small letters.
            zone(true, false, "𐠈𐠏𐠖"),
            // Bottom of small letters.
            zone(false, false, "𐠈𐠏𐠖"),
        ],
    },
    // Cyrillic.
    Characters {
        scripts: &[Script::Cyrillic],
        standard: "оО",
        zones: &[
            // Top of capital letters.
            zone(true, false, "БВЕПЗОСЭ"),
            // Bottom of capital letters.
            zone(false, false, "БВЕШЗОСЭ"),
            // Top of small letters.
            zone(true, false, "хпншезос"),
            // Bottom of small letters.
            zone(false, false, "хпншезос"),
            // Bottom of descenders of small letters.
            zone(false, false, "руф"),
        ],
    },
    // Devanagari.
    Characters {
        scripts: &[Script::Devanagari],
        standard: "ठवट",
        zones: &[
            // Top of ascenders.
            zone(true, false, "ईऐओऔिीोौ"),
            // Top of baseline.
            zone(true, false, "कमअआथधभश"),
            // Top of baseline (flat glyphs only).
            zone(true, true, "कनमउछटठड"),
            // Bottom of base characters.
            zone(false, false, "कनमउछटठड"),
            // Bottom of descenders.
            zone(false, false, "ुृ"),
        ],
    },
    // Deseret.
    Characters {
        scripts: &[Script::Deseret],
        standard: "𐐄𐐬",
        zones: &[
            // Top of capital letters.
            zone(true, false, "𐐂𐐄𐐋𐐗𐐑"),
            // Bottom of capital letters.
            zone(false, false, "𐐀𐐂𐐄𐐗𐐛"),
            // Top of small letters.
            zone(true, false, "𐐪𐐬𐐳𐐿𐐹"),
            // Bottom of small letters.
            zone(false, false, "𐐨𐐪𐐬𐐿𐑃"),
        ],
    },
    // Ethiopian.
    Characters {
        scripts: &[Script::Ethiopic],
        standard: "ዐ",
        zones: &[
            // Top of letters.
            zone(true, false, "ሀሃዘፐማበዋዐ"),
            // Bottom of letters.
            zone(false, false, "ለሐበዘሀሪዐጨ"),
        ],
    },
    // Georgian Mkhedruli.
    Characters {
        scripts: &[Script::Georgian],
        standard: "იეაᲘ",
        zones: &[
            // Top of Mkhedruli letters.
            zone(true, false, "გდევთიოღ"),
            // Bottom of Mkhedruli letters.
            zone(false, false, "აზმსშძხჰ"),
            // Top of ascender Mkhedruli letters.
            zone(true, false, "სხქზმშჩწ"),
            // Bottom of descender Mkhedruli letters.
            zone(false, false, "ევჟტუფქყ"),
            // Top of ascender Mtavruli letters.
            zone(true, false, "ᲜᲟᲳᲸᲒᲔᲝᲴ"),
            // Bottom of descender Mtavruli letters.
            zone(false, false, "ᲘᲲᲝᲩᲛᲨᲯᲽ"),
        ],
    },
    // Glagolitic.
    Characters {
        scripts: &[Script::Glagolitic],
        standard: "Ⱅⱅ",
        zones: &[
            // Top of capital letters.
            zone(true, false, "ⰅⰔⰪⰄⰂⰊⰫⰋ"),
            // Bottom of capital letters.
            zone(false, false, "ⰅⰄⰂⰪⰞⰡⰊⰔ"),
            // Top of small letters.
            zone(true, false, "ⰵⱄⱚⰴⰲⰺⱛⰻ"),
            // Bottom of small letters.
            zone(false, false, "ⰵⰴⰲⱚⱎⱑⰺⱄ"),
        ],
    },
    // Gothic.
    Characters {
        scripts: &[Script::Gothic],
        standard: "𐌴𐌾𐍃",
        zones: &[
            // Top of letters.
            zone(true, false, "𐌲𐌶𐍀𐍄𐌴𐍃𐍈𐌾"),
            // Bottom of letters.
            zone(false, false, "𐌶𐌴𐍃𐍈"),
        ],
    },
    // Greek.
    Characters {
        scripts: &[Script::Greek],
        standard: "οΟ",
        zones: &[
            // Top of capital letters.
            zone(true, false, "ΓΒΕΖΘΟΩ"),
            // Bottom of capital letters.
            zone(false, false, "ΒΔΖΞΘΟ"),
            // Top of ‘small beta’ like letters.
            zone(true, false, "βθδζλξ"),
            // Top of small letters.
            zone(true, false, "αειοπστω"),
            // Bottom of small letters.
            zone(false, false, "αειοπστωκν"),
            // Bottom of descenders of small letters.
            zone(false, false, "βγημρφχψ"),
        ],
    },
    // Gujarati.
    Characters {
        scripts: &[Script::Gujarati],
        standard: "ટ૦",
        zones: &[
            // Top of letters.
            zone(true, false, "તનઋઌછટર૦"),
            // Bottom of letters.
            zone(false, false, "ખગઘઞઇઈઠજ"),
            // Top of ascenders.
            zone(true, false, "ઈઊિી"),
            // Bottom of descenders.
            zone(false, false, "ુૃૄ"),
            // Top of Gujarati digits.
            zone(true, false, "૦૧૨૩૭"),
        ],
    },
    // Gurmukhi.
    Characters {
        scripts: &[Script::Gurmukhi],
        standard: "ਠਰ੦",
        zones: &[
            // Top of ascenders.
            zone(true, false, "ਇਈਉਏਓੳਿੀ"),
            // Top of baseline.
            zone(true, false, "ਕਗਙਚਜਤਧਸ"),
            // Top of baseline (flat glyphs only).
            zone(true, true, "ਕਗਙਚਜਤਧਸ"),
            // Bottom of characters.
            zone(false, false, "ਅਏਓਗਜਠਰਸ"),
            // Top of Gurmukhi digits.
            zone(true, false, "੦੧੨੩੭"),
        ],
    },
    // Hebrew.
    Characters {
        scripts: &[Script::Hebrew],
        standard: "ם",
        zones: &[
            // Top of letters.
            zone(true, false, "בדהחךכםס"),
            // Bottom of letters.
            zone(false, false, "בטכםסצ"),
            // Bottom of descenders of letters.
            zone(false, false, "קךןףץ"),
        ],
    },
    // Nyiakeng Puachue Hmong.
    Characters {
        scripts: &[Script::NyiakengPuachueHmong],
        standard: "𞄨",
        zones: &[
            // Top of letters.
            zone(true, false, "𞄀𞄁𞄈𞄑𞄧𞄬"),
            // Bottom of letters.
            zone(false, false, "𞄁𞄜𞄠𞄡𞄤𞅂"),
        ],
    },
    // Kayah Li.
    Characters {
        scripts: &[Script::KayahLi],
        standard: "ꤍ꤀",
        zones: &[
            // Top of letters.
            zone(true, false, "꤅ꤏ꤁ꤋ꤀ꤍ"),
            // Bottom of letters.
            zone(false, false, "꤈ꤘ꤀ꤍꤢ"),
            // Top of ascending letters.
            zone(true, false, "ꤖꤡ"),
            // Bottom of descending letters.
            zone(false, false, "ꤑꤜꤞ"),
        ],
    },
    // Khmer.
    Characters {
        scripts: &[Script::Khmer],
        standard: "០",
        zones: &[
            // Top of letters.
            zone(true, false, "ខទនឧឩា"),
            // Bottom of letters.
            zone(false, false, "ខឃចឋបមយឲ"),
        ],
    },
    // Kannada.
    Characters {
        scripts: &[Script::Kannada],
        standard: "೦ಬ",
        zones: &[
            // Top of letters.
            zone(true, false, "ಇಊಐಣ"),
            // Bottom of letters.
            zone(false, false, "ಅಉಎಲ೦೨೬೭"),
        ],
    },
    // Lao.
    Characters {
        scripts: &[Script::Lao],
        standard: "໐",
        zones: &[
            // Top of letters.
            zone(true, false, "າດອມລວຣງ"),
            // Bottom of letters.
            zone(false, false, "າອບຍຣຮວຢ"),
            // Top of ascenders.
            zone(true, false, "ປຢຟຝ"),
            // Top of large ascenders.
            zone(true, false, "ໂໄໃ"),
            // Bottom of descenders.
            zone(false, false, "ງຊຖຽໆຯ"),
        ],
    },
    // Lisu.
    Characters {
        scripts: &[Script::Lisu],
        standard: "ꓳ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꓡꓧꓱꓶꓩꓚꓵꓳ"),
            // Bottom of letters.
            zone(false, false, "ꓕꓜꓞꓡꓛꓢꓳꓴ"),
        ],
    },
    // Medefaidrin.
    Characters {
        scripts: &[Script::Medefaidrin],
        standard: "𖹡𖹛𖹯",
        zones: &[
            // Top of capital letters.
            zone(true, false, "𖹀𖹁𖹂𖹃𖹏𖹚𖹟"),
            // Bottom of capital letters.
            zone(false, false, "𖹀𖹁𖹂𖹃𖹏𖹚𖹒𖹓"),
            // Top of ascenders of small letters.
            zone(true, false, "𖹤𖹬𖹧𖹴𖹶𖹾"),
            // Top of small letters.
            zone(true, false, "𖹠𖹡𖹢𖹹𖹳𖹮"),
            // Bottom of small letters.
            zone(false, false, "𖹠𖹡𖹢𖹳𖹭𖹽"),
            // Bottom of descenders of small letters.
            zone(false, false, "𖹥𖹨𖹩"),
            // Top of Medefaidrin digits.
            zone(true, false, "𖺀𖺅𖺈𖺄𖺍"),
        ],
    },
    // Malayalam.
    Characters {
        scripts: &[Script::Malayalam],
        standard: "ഠറ",
        zones: &[
            // Top of letters.
            zone(true, false, "ഒടഠറചപ"),
            // Bottom of letters.
            zone(false, false, "ടഠധശഘചഥല"),
        ],
    },
    // Mongolian.
    Characters {
        scripts: &[Script::Mongolian],
        standard: "ᡂᠪ",
        zones: &[
            // Top of base stem.
            zone(true, false, "ᠳᠴᠶᠽᡂᡊ"),
            // Bottom of base stem.
            zone(false, false, "ᡃ"),
        ],
    },
    // Myanmar.
    Characters {
        scripts: &[Script::Myanmar],
        standard: "ဝငဂ",
        zones: &[
            // Top of letters.
            zone(true, false, "ခဂငဒဝၥ၊။"),
            // Bottom of letters.
            zone(false, false, "ငဎဒပဗဝ၊။"),
            // Top of ascenders of characters.
            zone(true, false, "ဩြ၍၏၆ါိ"),
            // Bottom of descenders of letters.
            zone(false, false, "ဉညဥဩဨ၂၅၉"),
        ],
    },
    // N’Ko.
    Characters {
        scripts: &[Script::Nko],
        standard: "ߋ߀",
        zones: &[
            // Top of letters.
            zone(true, false, "ߐ߉ߒߟߖߜߠߥ"),
            // Bottom of letters.
            zone(false, false, "߀ߘߡߠߥ"),
            // Top of small letters.
            zone(true, false, "ߏߛߋ"),
            // Bottom of small letters.
            zone(false, false, "ߎߏߛߋ"),
        ],
    },
    // Ol Chiki.
    Characters {
        scripts: &[Script::OlChiki],
        standard: "ᱛ",
        zones: &[
            // Top of letters.
            zone(true, false, "ᱛᱜᱝᱡᱢᱥ"),
            // Bottom of letters.
            zone(false, false, "ᱛᱜᱝᱡᱢᱥ"),
        ],
    },
    // Old Turkic.
    Characters {
        scripts: &[Script::OldTurkic],
        standard: "𐰗",
        zones: &[
            // Top of letters.
            zone(true, false, "𐰗𐰘𐰧"),
            // Bottom of letters.
            zone(false, false, "𐰉𐰗𐰦𐰧"),
        ],
    },
    // Osage.
    Characters {
        scripts: &[Script::Osage],
        standard: "𐓂𐓪",
        zones: &[
            // Top of capital letters.
            zone(true, false, "𐒾𐓍𐓒𐓓𐒻𐓂𐒵𐓆"),
            // Bottom of capital letters.
            zone(false, false, "𐒰𐓍𐓂𐒿𐓎𐒹"),
            // Bottom of descenders of capital letters.
            zone(false, false, "𐒼𐒽𐒾"),
            // Top of small letters.
            zone(true, false, "𐓵𐓶𐓺𐓻𐓝𐓣𐓪𐓮"),
            // Bottom of small letters.
            zone(false, false, "𐓘𐓚𐓣𐓵𐓡𐓧𐓪𐓶"),
            // Top of ascenders of small letters.
            zone(true, false, "𐓤𐓦𐓸𐓹𐓛"),
            // Bottom of descenders of small letters.
            zone(false, false, "𐓤𐓥𐓦"),
        ],
    },
    // Osmanya.
    Characters {
        scripts: &[Script::Osmanya],
        standard: "𐒆𐒠",
        zones: &[
            // Top of letters.
            zone(true, false, "𐒆𐒉𐒐𐒒𐒘𐒛𐒠𐒣"),
            // Bottom of letters.
            zone(false, false, "𐒀𐒂𐒆𐒈𐒊𐒒𐒠𐒩"),
        ],
    },
    // Hanifi Rohingya.
    Characters {
        scripts: &[Script::HanifiRohingya],
        standard: "𐴰",
        zones: &[
            // Top of letters with vertical stroke.
            zone(true, false, "𐴃𐴀𐴆𐴖𐴕"),
            // Bottom of letters.
            zone(false, false, "𐴔𐴖𐴕𐴑𐴐"),
            // Glyph joining.
            zone(true, false, "ـ"),
        ],
    },
    // Saurashtra.
    Characters {
        scripts: &[Script::Saurashtra],
        standard: "ꢝ꣐",
        zones: &[
            // Top of letters.
            zone(true, false, "ꢜꢞꢳꢂꢖꢒꢝꢛ"),
            // Bottom of letters.
            zone(false, false, "ꢂꢨꢺꢤꢎ"),
        ],
    },
    // Shavian.
    Characters {
        scripts: &[Script::Shavian],
        standard: "𐑴",
        zones: &[
            // Top of letters.
            zone(true, false, "𐑕𐑙"),
            // Bottom of letters.
            zone(false, false, "𐑔𐑖𐑗𐑹𐑻"),
            // Bottom of descenders of letters.
            zone(false, false, "𐑟𐑣"),
            // Top of small letters.
            zone(true, false, "𐑱𐑲𐑳𐑴𐑸𐑺𐑼"),
            // Bottom of small letters.
            zone(false, false, "𐑴𐑻𐑹"),
        ],
    },
    // Sinhala.
    Characters {
        scripts: &[Script::Sinhala],
        standard: "ට",
        zones: &[
            // Top of letters.
            zone(true, false, "ඉකඝඳපයලෆ"),
            // Bottom of letters.
            zone(false, false, "එඔඝජටථධර"),
            // Bottom of descenders of letters.
            zone(false, false, "දඳඋල"),
        ],
    },
    // Sundanese.
    Characters {
        scripts: &[Script::Sundanese],
        standard: "᮰",
        zones: &[
            // Top of letters.
            zone(true, false, "ᮋᮞᮮᮽ᮰ᮈ"),
            // Bottom of letters.
            zone(false, false, "ᮄᮔᮕᮗ᮰ᮆᮈᮉ"),
            // Bottom of descenders of letters.
            zone(false, false, "ᮼ᳄"),
        ],
    },
    // Tamil.
    Characters {
        scripts: &[Script::Tamil],
        standard: "௦",
        zones: &[
            // Top of letters.
            zone(true, false, "உஒஓறஈகஙச"),
            // Bottom of letters.
            zone(false, false, "கசலஶஉஙடப"),
        ],
    },
    // Tai Viet.
    Characters {
        scripts: &[Script::TaiViet],
        standard: "ꪒꪫ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꪆꪔꪒꪖꪫ"),
            // Bottom of letters.
            zone(false, false, "ꪉꪫꪮ"),
        ],
    },
    // Telugu.
    Characters {
        scripts: &[Script::Telugu],
        standard: "౦౧",
        zones: &[
            // Top of letters.
            zone(true, false, "ఇఌఙఞణఱ౯"),
            // Bottom of letters.
            zone(false, false, "అకచరఽ౨౬"),
        ],
    },
    // Tifinagh.
    Characters {
        scripts: &[Script::Tifinagh],
        standard: "ⵔ",
        zones: &[
            // Top of letters.
            zone(true, false, "ⵔⵙⵛⵞⴵⴼⴹⵎ"),
            // Bottom of letters.
            zone(false, false, "ⵔⵙⵛⵞⴵⴼⴹⵎ"),
        ],
    },
    // Thai.
    Characters {
        scripts: &[Script::Thai],
        standard: "าๅ๐",
        zones: &[
            // Top of letters.
            zone(true, false, "บเแอกา"),
            // Bottom of letters.
            zone(false, false, "บปษฯอยฮ"),
            // Top of ascenders of letters.
            zone(true, false, "ปฝฟ"),
            // Top of large ascenders of letters.
            zone(true, false, "โใไ"),
            // Bottom of descenders of letters.
            zone(false, false, "ฎฏฤฦ"),
            // Bottom of large descenders of letters.
            zone(false, false, "ญฐ"),
            // Top of Thai digits.
            zone(true, false, "๐๑๓"),
        ],
    },
    // Vai.
    Characters {
        scripts: &[Script::Vai],
        standard: "ꘓꖜꖴ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꗍꘖꘙꘜꖜꖝꔅꕢ"),
            // Bottom of letters.
            zone(false, false, "ꗍꘖꘙꗞꔅꕢꖜꔆ"),
        ],
    },
    // Yezidi.
    Characters {
        scripts: &[Script::Yezidi],
        standard: "𐺋𐺦",
        zones: &[
            // Top of letters.
            zone(true, false, "𐺁𐺂𐺃𐺄𐺆𐺉𐺋"),
            // Bottom of letters.
            zone(false, false, "𐺁𐺄𐺆𐺋𐺍𐺐"),
            // Top of ascenders of letters.
            zone(true, false, "𐺀𐺠𐺡"),
            // Bottom of descenders of letters.
            zone(false, false, "𐺂𐺃𐺕𐺛𐺜𐺝𐺨"),
        ],
    },
    // CJK ideographs and bopomofo.
    Characters {
        scripts: &[Script::Han, Script::Bopomofo],
        standard: "田王三工正五",
        zones: &[
            // Top of ideographs.
            zone(true, true, "王三工正五百言目"),
            // Bottom of ideographs.
            zone(false, true, "王三工正五旦且皿"),
        ],
    },
    // Hangul.
    Characters {
        scripts: &[Script::Hangul],
        standard: "미음국명한글",
        zones: &[
            // Top of syllables.
            zone(true, false, "가나다라마바사아자차카타파하한글미음"),
            // Bottom of syllables.
            zone(false, false, "가나다라마바사아자차카타파하한글미음"),
        ],
    },
    // Hiragana.
    Characters {
        scripts: &[Script::Hiragana],
        standard: "てこにえきさす",
        zones: &[
            // Top of kana.
            zone(true, false, "てこにえきさすせそなぬねはひふまみめも"),
            // Bottom of kana.
            zone(false, false, "てこにえきさすせそなぬねはひふまみめも"),
        ],
    },
    // Katakana.
    Characters {
        scripts: &[Script::Katakana],
        standard: "エニロユヨコヒ",
        zones: &[
            // Top of kana.
            zone(true, false, "エニロユヨコヒモキサテチトナヌネ"),
            // Bottom of kana.
            zone(false, false, "エニロユヨコヒモキサテチトナヌネ"),
        ],
    },
];
