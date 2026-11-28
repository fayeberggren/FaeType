//! Reference characters of the outline analysis: per script, the
//! standard characters whose horizontal stems give the standard stem
//! height, and the characters whose extrema give each blue zone. They are
//! those of FreeType's autofitter as the ttfautohint manual lists them
//! (`ttfautohint.html`, "Feature Analysis" and "Blue Zones", version
//! 1.8.4), the characters that need shaping (clusters and joining forms)
//! left out; the subscript, superscript, and Khmer-symbol styles, which
//! FreeType selects by code point ranges rather than script, are not
//! listed. CJK, which that manual does not cover, has its own: the top
//! and bottom of ideographs with horizontal strokes at their extremes.

/// One script's reference characters.
pub struct Script {
    /// ISO 15924 codes of the Unicode scripts it covers.
    pub codes: &'static [[u8; 4]],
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

pub const SCRIPTS: &[Script] = &[
    // Adlam.
    Script {
        codes: &[*b"Adlm"],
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
    Script {
        codes: &[*b"Arab"],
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
    Script {
        codes: &[*b"Armn"],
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
    Script {
        codes: &[*b"Avst"],
        standard: "𐬚",
        zones: &[
            // Top of letters.
            zone(true, false, "𐬀𐬁𐬐𐬛"),
            // Bottom of letters.
            zone(false, false, "𐬀𐬁"),
        ],
    },
    // Bamum.
    Script {
        codes: &[*b"Bamu"],
        standard: "ꛁꛯ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꚧꚨꛛꛉꛁꛈꛫꛯ"),
            // Bottom of letters.
            zone(false, false, "ꚭꚳꚶꛬꚢꚽꛯ꛲"),
        ],
    },
    // Bengali.
    Script {
        codes: &[*b"Beng"],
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
    Script {
        codes: &[*b"Buhd"],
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
    Script {
        codes: &[*b"Cakm"],
        standard: "𑄤𑄉𑄛",
        zones: &[
            // Top of letters.
            zone(true, false, "𑄃𑄅𑄉𑄙𑄗"),
            // Bottom of letters.
            zone(false, false, "𑄅𑄛𑄝𑄗𑄓"),
        ],
    },
    // Canadian Syllabics.
    Script {
        codes: &[*b"Cans"],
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
    Script {
        codes: &[*b"Cari"],
        standard: "𐊫𐋉",
        zones: &[
            // Top of letters.
            zone(true, false, "𐊧𐊫𐊬𐊭𐊱𐊺𐊼𐊿"),
            // Bottom of letters.
            zone(false, false, "𐊣𐊧𐊷𐋀𐊫𐊸𐋉"),
        ],
    },
    // Cherokee.
    Script {
        codes: &[*b"Cher"],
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
    Script {
        codes: &[*b"Copt"],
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
    Script {
        codes: &[*b"Cprt"],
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
    Script {
        codes: &[*b"Cyrl"],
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
    Script {
        codes: &[*b"Deva"],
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
    Script {
        codes: &[*b"Dsrt"],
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
    Script {
        codes: &[*b"Ethi"],
        standard: "ዐ",
        zones: &[
            // Top of letters.
            zone(true, false, "ሀሃዘፐማበዋዐ"),
            // Bottom of letters.
            zone(false, false, "ለሐበዘሀሪዐጨ"),
        ],
    },
    // Georgian Khutsuri.
    Script {
        codes: &[*b"Geok"],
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
    // Georgian Mkhedruli.
    Script {
        codes: &[*b"Geor"],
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
    Script {
        codes: &[*b"Glag"],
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
    Script {
        codes: &[*b"Goth"],
        standard: "𐌴𐌾𐍃",
        zones: &[
            // Top of letters.
            zone(true, false, "𐌲𐌶𐍀𐍄𐌴𐍃𐍈𐌾"),
            // Bottom of letters.
            zone(false, false, "𐌶𐌴𐍃𐍈"),
        ],
    },
    // Greek.
    Script {
        codes: &[*b"Grek"],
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
            zone(false, false, "αειοπστω"),
            // Bottom of descenders of small letters.
            zone(false, false, "βγημρφχψ"),
        ],
    },
    // Gujarati.
    Script {
        codes: &[*b"Gujr"],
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
    Script {
        codes: &[*b"Guru"],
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
    Script {
        codes: &[*b"Hebr"],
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
    Script {
        codes: &[*b"Hmnp"],
        standard: "𞄨",
        zones: &[
            // Top of letters.
            zone(true, false, "𞄀𞄁𞄈𞄑𞄧𞄬"),
            // Bottom of letters.
            zone(false, false, "𞄁𞄜𞄠𞄡𞄤𞅂"),
        ],
    },
    // Kayah Li.
    Script {
        codes: &[*b"Kali"],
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
    Script {
        codes: &[*b"Khmr"],
        standard: "០",
        zones: &[
            // Top of letters.
            zone(true, false, "ខទនឧឩា"),
            // Bottom of letters.
            zone(false, false, "ខឃចឋបមយឲ"),
        ],
    },
    // Kannada.
    Script {
        codes: &[*b"Knda"],
        standard: "೦ಬ",
        zones: &[
            // Top of letters.
            zone(true, false, "ಇಊಐಣ"),
            // Bottom of letters.
            zone(false, false, "ಅಉಎಲ೦೨೬೭"),
        ],
    },
    // Lao.
    Script {
        codes: &[*b"Laoo"],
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
    // Latin.
    Script {
        codes: &[*b"Latn"],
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
    // Lisu.
    Script {
        codes: &[*b"Lisu"],
        standard: "ꓳ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꓡꓧꓱꓶꓩꓚꓵꓳ"),
            // Bottom of letters.
            zone(false, false, "ꓕꓜꓞꓡꓛꓢꓳꓴ"),
        ],
    },
    // Medefaidrin.
    Script {
        codes: &[*b"Medf"],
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
    Script {
        codes: &[*b"Mlym"],
        standard: "ഠറ",
        zones: &[
            // Top of letters.
            zone(true, false, "ഒടഠറചപ"),
            // Bottom of letters.
            zone(false, false, "ടഠധശഘചഥല"),
        ],
    },
    // Mongolian.
    Script {
        codes: &[*b"Mong"],
        standard: "ᡂᠪ",
        zones: &[
            // Top of base stem.
            zone(true, false, "ᠳᠴᠶᠽᡂᡊ"),
            // Bottom of base stem.
            zone(false, false, "ᡃ"),
        ],
    },
    // Myanmar.
    Script {
        codes: &[*b"Mymr"],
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
    Script {
        codes: &[*b"Nkoo"],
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
    Script {
        codes: &[*b"Olck"],
        standard: "ᱛ",
        zones: &[
            // Top of letters.
            zone(true, false, "ᱛᱜᱝᱡᱢᱥ"),
            // Bottom of letters.
            zone(false, false, "ᱛᱜᱝᱡᱢᱥ"),
        ],
    },
    // Old Turkic.
    Script {
        codes: &[*b"Orkh"],
        standard: "𐰗",
        zones: &[
            // Top of letters.
            zone(true, false, "𐰗𐰘𐰧"),
            // Bottom of letters.
            zone(false, false, "𐰉𐰗𐰦𐰧"),
        ],
    },
    // Osage.
    Script {
        codes: &[*b"Osge"],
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
    Script {
        codes: &[*b"Osma"],
        standard: "𐒆𐒠",
        zones: &[
            // Top of letters.
            zone(true, false, "𐒆𐒉𐒐𐒒𐒘𐒛𐒠𐒣"),
            // Bottom of letters.
            zone(false, false, "𐒀𐒂𐒆𐒈𐒊𐒒𐒠𐒩"),
        ],
    },
    // Hanifi Rohingya.
    Script {
        codes: &[*b"Rohg"],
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
    Script {
        codes: &[*b"Saur"],
        standard: "ꢝ꣐",
        zones: &[
            // Top of letters.
            zone(true, false, "ꢜꢞꢳꢂꢖꢒꢝꢛ"),
            // Bottom of letters.
            zone(false, false, "ꢂꢨꢺꢤꢎ"),
        ],
    },
    // Shavian.
    Script {
        codes: &[*b"Shaw"],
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
    Script {
        codes: &[*b"Sinh"],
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
    Script {
        codes: &[*b"Sund"],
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
    Script {
        codes: &[*b"Taml"],
        standard: "௦",
        zones: &[
            // Top of letters.
            zone(true, false, "உஒஓறஈகஙச"),
            // Bottom of letters.
            zone(false, false, "கசலஶஉஙடப"),
        ],
    },
    // Tai Viet.
    Script {
        codes: &[*b"Tavt"],
        standard: "ꪒꪫ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꪆꪔꪒꪖꪫ"),
            // Bottom of letters.
            zone(false, false, "ꪉꪫꪮ"),
        ],
    },
    // Telugu.
    Script {
        codes: &[*b"Telu"],
        standard: "౦౧",
        zones: &[
            // Top of letters.
            zone(true, false, "ఇఌఙఞణఱ౯"),
            // Bottom of letters.
            zone(false, false, "అకచరఽ౨౬"),
        ],
    },
    // Tifinagh.
    Script {
        codes: &[*b"Tfng"],
        standard: "ⵔ",
        zones: &[
            // Top of letters.
            zone(true, false, "ⵔⵙⵛⵞⴵⴼⴹⵎ"),
            // Bottom of letters.
            zone(false, false, "ⵔⵙⵛⵞⴵⴼⴹⵎ"),
        ],
    },
    // Thai.
    Script {
        codes: &[*b"Thai"],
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
    Script {
        codes: &[*b"Vaii"],
        standard: "ꘓꖜꖴ",
        zones: &[
            // Top of letters.
            zone(true, false, "ꗍꘖꘙꘜꖜꖝꔅꕢ"),
            // Bottom of letters.
            zone(false, false, "ꗍꘖꘙꗞꔅꕢꖜꔆ"),
        ],
    },
    // Yezidi.
    Script {
        codes: &[*b"Yezi"],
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
    // CJK ideographs, kana, bopomofo, and hangul.
    Script {
        codes: &[*b"Hani", *b"Hira", *b"Kana", *b"Bopo", *b"Hang"],
        standard: "田",
        zones: &[
            // Top of ideographs.
            zone(true, true, "王三工正五百言目"),
            // Bottom of ideographs.
            zone(false, true, "王三工正五旦且皿"),
        ],
    },
];
