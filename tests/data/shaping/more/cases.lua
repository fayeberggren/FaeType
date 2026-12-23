-- Cases for rules of run.md and clusters-of-letters.md. Each asks for one rule.
local SHORT = "--no-positions "
local BEHIND = SHORT .. "--unicodes-before=U+0020" -- so that the text begins with no circle
local function as(tag, table) return (table:gsub("DFLT", tag, 1)) end
local marks = F.gdef { [1] = "a b c", [3] = "m n o p" }

group "run-more"
------------------------------------------------------------------------
-- GSUB whose ccmp turns a into x0, or into x1, x2… for the languages listed.
local function languages(tags)
  local w, n = F.words, #tags
  local rows, systems, at, features = "", w { 0, 0xFFFF, 1, 0 }, 2 + 6 * (n + 1), ""
  local list = w { n + 1 } .. "ccmp" .. w { at }
  features = w { 0, 1, 0 }
  for i, tag in ipairs(tags) do
    rows = rows .. tag .. w { 4 + 6 * n + 8 * i }
    systems = systems .. w { 0, 0xFFFF, 1, i }
    list = list .. "ccmp" .. w { at + 6 * i }
    features = features .. w { 0, 1, i }
  end
  local scripts = w { 1 } .. "DFLT" .. w { 8, 4 + 6 * n, n } .. rows .. systems
  local lookups, body = { n + 1 }, ""
  for i = 0, n do
    lookups[i + 2] = 2 + 2 * (n + 1) + #body
    body = body .. w { 1, 0, 1, 8 } .. F.single { a = "x" .. i }[2]
  end
  list = list .. features
  return w { 1, 0, 10, 10 + #scripts, 10 + #scripts + #list } .. scripts .. list .. w(lookups) .. body
end
note "Languages: a second subtag of three letters counts in place of the first"
face("languages", { GSUB = languages { "ENG ", "KOR ", "ZHH ", "ZHS " } })
for _, l in ipairs { "zh-hak", "zh-yue", "abcd-hak", "en-kor", "en-aba", "en-1ab", "en-us-yue", "en-u-kor", "qqqq", "q" } do
  case("a", SHORT .. "--language=" .. l)
end
note "Stages: the Default, Hebrew, Thai and Hangul shapers have one stage after rvrn, Arabic more"
face("one-stage", { GSUB = F.layout({ { "ccmp", 1 }, { "liga", 0 }, { "rvrn", 2 } },
  { { F.single { x1 = "x2" } }, { F.single { a = "x1" } }, { F.single { c = "a" } } }) })
for _, s in ipairs { "latn", "hebr", "thai", "hang", "arab" } do case("ac", SHORT .. "--script=" .. s) end
note "What a caller asks for: a range for calt reaches Hangul letters, the whole run does not"
face("hangul-calt", { GSUB = F.layout({ { "calt", 0 }, { "ljmo", 1 } },
  { { F.single { u1100 = "x1", u1161 = "x2" } }, { F.single { u1100 = "x3" } } }) })
case("u1100 u1161 u1100", SHORT)
case("u1100 u1161 u1100", SHORT .. "--features=calt")
case("u1100 u1161 u1100", SHORT .. "--features=calt[0:2]")
case("u1100 u1161 u1100", SHORT .. "--features=calt[1:3]")
note "Hangul: a letter outside a syllable has no feature"
case("u1100 u1100 u1161", SHORT)
note "Values: one past the list of alternates changes nothing"
face("alternates", { GSUB = F.layout({ { "salt", 0 } }, { { F.alternate { a = "x1 x2 x3" } } }) })
for _, v in ipairs { 1, 3, 4, 256 } do case("a", SHORT .. "--features=salt=" .. v) end
for _, v in ipairs { 257, 1000193 } do case("a", SHORT .. "--features=salt=" .. v, "[a=0]", "a value is any number") end
note "Room: 33 features that differ from glyph to glyph; the one named last is off"
do
  local features, asked, out = {}, {}, {}
  for i = 1, 33 do
    features[i] = { ("f%03d"):format(i), i - 1 }
    asked[i], out[i] = ("f%03d[%d:%d]=1"):format(i, i - 1, i), (i < 33 and "x1=" or "a=") .. i - 1
  end
  local list = {}
  for i = 1, 33 do list[i] = { F.single { a = "x1" } } end
  face("features-33", { GSUB = F.layout(features, list) })
  case(("a"):rep(33), SHORT .. "--features=" .. table.concat(asked, ","), "[" .. table.concat(out, "|") .. "]", "32 find room")
end
note "Order of marks: classes 14, 16, 19, 21, 23, 30 to 33, 130 and 132"
face("letters", {})
case("a u05B4 u05B6", SHORT)
case("a u05B9 u05BF u05BC", SHORT)
case("a u0650 u064F u064E u0651", SHORT)
case("a u0F72 u0F74", SHORT)
note "Fallback positions of marks: classes 202, 214 and 23, centred and touching"
for _, m in ipairs { "u0327", "u1DCE", "u05BF" } do case("a " .. m, "") end
note "Tone marks: one with an advance goes before the syllable, one without stays behind"
case("u1100 u1161 u302E", SHORT)
case("a u302E", SHORT .. "--script=hang")
F.narrow = "u302E"
face("letters-narrow", {})
F.narrow = nil
case("u1100 u1161 u302E", SHORT)
case("a u302E", SHORT .. "--script=hang")
note "Thai: the NIKHAHIT goes before the marks above the letter, and stops at one below"
case("u0E01 u0E48 U+0E33", SHORT .. "--script=thai")
case("u0E01 u0E38 u0E48 U+0E33", SHORT .. "--script=thai")
case("U+0E33", SHORT .. "--script=thai")
case("a b U+0E33", SHORT .. "--script=thai")
note "The result: a glyph whose cluster joining lowers loses its own flag"
face("flag-lowered", { GDEF = marks, GSUB = F.layout({ { "ss01", 0 }, { "ss02", 2 }, { "ss03", 3 } }, {
  { F.context(5, { { "a m", { { 0, 1 } } } }) }, { F.single { x9 = "x8" } },
  { flag = F.IGNORE.mark, F.ligature { { "a b", "x1" } } }, { F.context(5, { { "b c", { { 0, 1 } } } }) },
}) })
case("amb", SHORT .. "--show-flags --features=ss01")
case("amb", SHORT .. "--show-flags --features=ss01,ss02")
note "The cluster of a removed glyph: it lends its flag along, in a font without a space"
F.without = "space"
face("flag-lent", { GPOS = F.layout({}, {}), GSUB = F.layout({ { "ss01", 0 } }, { { F.context(5, { { "alf zwnj", { { 0, 1 } } } }) }, { F.single { alf = "x1" } } }) })
F.without = nil
case("alf zwnj bet", SHORT .. "--show-flags")
case("alf zwnj bet", SHORT .. "--show-flags --features=ss01")

note "Directions: a ZWNJ keeps its two letters apart in a run against the script too"
face("turned-ligature", { GSUB = F.layout({ { "liga", 0 } }, { { F.ligature { { "b a", "x1" } } } }) })
case("a b", SHORT .. "--direction=rtl")
case("a zwnj b", SHORT .. "--direction=rtl", "[b=2|space=0|a=0]", "a ZWNJ is in the cluster of its letter")

group "letters-more"
------------------------------------------------------------------------
note "Kinds stay with glyphs: a halant in a ligature no longer holds a left matra; split again it does, when it has the virama's glyph"
local half = F.ligature { { "u0915 u094D", "x1" } }
local function deva(features, lookups) return { GSUB = as("dev2", F.layout(features, lookups)) } end
face("half-none", deva({ { "half" } }, {}))
case("u0915 u094D u0915 u093F", SHORT)
face("half-ligature", deva({ { "half", 0 } }, { { half } }))
case("u0915 u094D u0915 u093F", SHORT)
note "A shaper's features and the caller's: half for the whole run, for a range, and off"
case("u0915 u094D", SHORT)
case("u0915 u094D", SHORT .. "--features=half")
case("u0915 u094D u0915 u094D", SHORT .. "--features=half[0:1]")
case("u0915 u094D u0915", SHORT .. "--features=half=0")
case("u0915 u094D u0915", SHORT .. "--features=half[0:9]=0")
note "A ZWNJ takes half back to the nearest letter, and no farther"
case("u0915 u094D u0915 zwnj u094D", SHORT)
face("half-split", deva({ { "half", 0 }, { "cjct", 1 } }, { { half }, { F.multiple { x1 = "u0915 u094D" } } }))
case("u0915 u094D u0915 u093F", SHORT)
face("half-split-other", deva({ { "half", 0 }, { "cjct", 1 } }, { { half }, { F.multiple { x1 = "u0915 x2" } } }))
case("u0915 u094D u0915 u093F", SHORT)
note "The caller's half for the whole run: a ZWNJ takes it from the letter before it, and nothing else"
face("half-zwnj", deva({ { "half" }, { "nukt", 0 }, { "akhn", 0 } }, { { F.single { u0915 = "x1" } } }))
case("u0915 zwnj u094D u0915", SHORT)
case("u0915 zwnj u094D u0915", SHORT .. "--features=half", "[x1=0|space=1|u094D=1|x1=3]",
  "a ZWNJ takes half and no feature that is on for the whole run")
face("half-zwnj-taken", deva({ { "half", 0 } }, { { F.single { u0915 = "x1" } } }))
case("u0915 zwnj u094D u0915", SHORT .. "--features=half")
note "Stages: Myanmar's basic features one after the other within syllables, the others together across them"
face("myanmar-stages", { GSUB = as("mym2", F.layout({ { "rphf", 3 }, { "pref", 2 }, { "blwf", 1 }, { "pstf", 0 }, { "pres", 4 } }, {
  { F.single { x3 = "x4" } }, { F.single { x2 = "x3" } }, { F.single { x1 = "x2" } }, { F.single { u1000 = "x1" } },
  { F.ligature { { "x4 x4", "x5" } } },
})) })
case("u1000 u1000", SHORT)
face("myanmar-inside", { GSUB = as("mym2", F.layout({ { "pstf", 0 } }, { { F.ligature { { "u1000 u1000", "x5" } } } })) })
case("u1000 u1000", SHORT)
note "Stages: Myanmar's features of the direction and of fractions come before ccmp, though its lookup is the first"
for _, f in ipairs { { "ltra", "" }, { "frac", "--features=frac" } } do
  face("myanmar-" .. f[1], { GSUB = as("mym2", F.layout({ { "ccmp", 0 }, { f[1], 1 } }, { { F.single { u1000 = "x1" } }, { F.single { u1000 = "x2" } } })) })
  case("u1000", SHORT .. f[2])
end
note "Myanmar's order: a kinzi goes by its kinds, also where its halant or its ra is a ligature"
F.lent = { [0x1004] = "x1", [0x103A] = "x2", [0x1039] = "x3" }
face("kinzi-halant", { GSUB = as("mym2", F.layout({ { "ccmp", 0 } }, { { F.ligature { { "x3 u1000", "x4" } } } })) })
case("U+1004 U+103A U+1039 u1000 uFE00", SHORT)
face("kinzi-ra", { GDEF = F.gdef { [1] = "x1 u1000", [3] = "x2 x3" }, GSUB = as("mym2", F.layout({ { "ccmp", 0 } }, {
  { flag = F.IGNORE.mark, F.ligature { { "x1 u1000", "x4" } } } })) })
case("U+1004 U+103A U+1039 u1000 uFE00", SHORT)
F.lent = nil
note "Reph: Ra of Bengali, Assamese and Tamil; and any two glyphs that rphf takes"
for _, r in ipairs { { "bng2", "u09B0", "u09CD", "u0995" }, { "bng2", "u09F0", "u09CD", "u0995" }, { "tml2", "u0BB0", "u0BCD", "u0B95" } } do
  local tag, ra, halant, ka = table.unpack(r)
  face("reph-" .. ra, { GSUB = as(tag, F.layout({ { "rphf", 0 } },
    { { F.ligature { { ra .. " " .. halant, "x1" }, { ka .. " " .. halant, "x2" } } } })) })
  case(ra .. " " .. halant .. " " .. ka, SHORT)
  case(ka .. " " .. halant .. " " .. ra, SHORT)
end
note "The base: a pref pair that became a ligature goes before it; one that did not holds it"
face("pref-ligature", { GSUB = as("mlm2", F.layout({ { "pref", 0 } }, { { F.ligature { { "u0D4D u0D30", "x1" } } } })) })
case("u0D15 u0D4D u0D30 u0D46", SHORT)
face("pref-context", { GSUB = as("mlm2", F.layout({ { "pref", 0 } }, { { F.context(5, { { "u0D4D u0D30", {} } }) } })) })
case("u0D15 u0D4D u0D30 u0D46", SHORT)
note "Malayalam's pref ligature goes directly before the base, not before the half form"
face("pref-half", { GSUB = as("mlm2", F.layout({ { "pref", 0 }, { "half", 1 } },
  { { F.ligature { { "u0D4D u0D30", "x1" } } }, { F.ligature { { "u0D15 u0D4D", "x2" } } } })) })
case("u0D15 u0D4D u0D15 u0D4D u0D30", SHORT)
note "The base: with pref on for the whole run a glyph behind it holds it, and the reph's ligature is none of pref's"
face("pref-given", deva({ { "rphf", 0 }, { "pref" } }, { { F.ligature { { "u0930 u094D", "x1" } } } }))
case("u0930 u094D u0915 zwj", SHORT .. "--features=pref")
note "The base: a halant left behind a ligature is none, so the matra goes before the ligature"
face("base-taken", { GSUB = as("mlm2", F.layout({ { "akhn", 0 } }, { { F.ligature { { "u0D15 u0D4D u0D15", "x1" } } } })) })
case("u0D15 u0D4D u0D15 u0D46 u0D4D", SHORT)
case("u0D15 u0D4D u0D15 u0D4D u0D4D u0D15 u0D46 u0D4D", SHORT .. "--show-flags",
  "[x1=0|u0D4D=0|dotted=2#1|u0D4D=2#1|u0D46=5#1|u0D15=5#1|u0D4D=5#1]", "a cluster that begins in the syllable before is flagged")
note "Reph: with no base behind it, its Ra is the base, and the letters take the places of their forms"
face("reph-alone", { GSUB = as("bng2", F.layout({ { "rphf", 0 }, { "blwf", 1 } },
  { { F.ligature { { "u09B0 u09CD", "x1" } } }, { F.ligature { { "u09CD u0995", "x2" } } } })) })
case("u09B0 u09CD u0995 u09CD u09B0 u09CD zwj", SHORT)
note "Reph: it goes behind the first halant and a ZWJ after that"
case("u09B0 u09CD u0995 u09CD zwj u0995", SHORT)
note "Reph: Telugu's needs a ZWJ; rphf may take two glyphs or all three"
face("reph-telugu-three", { GSUB = as("tel2", F.layout({ { "rphf", 0 } }, { { F.ligature { { "u0C30 u0C4D zwj", "x1" } } } })) })
case("u0C30 u0C4D zwj u0C15", SHORT)
case("u0C30 u0C4D u0C15", SHORT)
face("reph-telugu-two", { GSUB = as("tel2", F.layout({ { "rphf", 0 } }, { { F.ligature { { "u0C30 u0C4D", "x1" } } } })) })
case("u0C30 u0C4D zwj u0C15", SHORT)
case("u0C30 u0C4D u0C15", SHORT)
note "Moves of USE: what pref replaced goes to the front, or stops behind a plain halant"
face("use-pref", { GSUB = as("bali", F.layout({ { "pref", 0 } }, { { F.ligature { { "u1B44 u1B13", "x1" } } } })) })
case("u1B13 u1B44 u1B13", SHORT)
face("use-pref-stop", { GSUB = as("bali", F.layout({ { "pref", 0 } },
  { { F.chain(6, { "u1B44" }, { "u1B13" }, {}, { { 0, 1 } }) }, { F.single { u1B13 = "x1" } } })) })
case("u1B13 u1B44 u1B13", SHORT)
note "Moves of USE: a vowel sign that a caller's rphf replaced is an R, which stays where it is"
face("use-rphf-range", { GSUB = as("bali", F.layout({ { "rphf", 0 } }, { { F.single { u1B3E = "x1" } } })) })
case("u1B13 u1B44 u1B13 u1B3E", SHORT .. "--features=rphf[2:3]")
case("u1B13 u1B44 u1B13 u1B44 u1B13 u1B3E", SHORT .. "--features=rphf[4:5]", "[u1B13=0|u1B44=0|u1B13=2|u1B44=2|u1B13=4|x1=4]",
  "it is an R whoever turned rphf on there")
note "Moves of USE: a later piece stays where it is, also once it has taken a mark"
face("use-piece-with-mark", { GDEF = F.gdef { [1] = "u1B13 x1 x2", [3] = "u1B3E" },
  GSUB = as("bali", F.layout({ { "ccmp", 0 }, { "blwf", 2 } },
    { { F.chain(6, { "u1B13" }, { "u1B3E" }, {}, { { 0, 1 } }) }, { F.multiple { u1B3E = "x1 x2" } }, { F.ligature { { "x2 u1B3E", "x3" } } } })) })
case("u1B13 u1B3E", SHORT)
case("u1B13 u1B3E u1B3E", SHORT)
note "Moves of USE: a vowel sign that is at home in a ligature stays"
face("use-at-home", { GDEF = F.gdef { [1] = "u1B13 x2", [3] = "u1B3E" },
  GSUB = as("bali", F.layout({ { "ccmp", 0 }, { "blwf", 2 } },
    { { F.chain(6, { "u1B13", "u1B3E" }, { "u1B3E" }, {}, { { 0, 1 } }) }, { F.single { u1B3E = "x2" } }, { flag = 8, F.ligature { { "u1B13 x2", "x1" } } } })) })
case("u1B13 u1B3E", SHORT)
case("u1B13 u1B3E u1B3E", SHORT)
note "Order of Arabic marks: a row of any length is sorted and moved"
face("arabic", {})
case("u0628 " .. ("u064E "):rep(24) .. "u0654", SHORT)
case("u0628 " .. ("u064E "):rep(49) .. "u0654", SHORT, "[" .. ("u064E=0|"):rep(49) .. "u0654=0|u0628=0]",
  "a row of any length is sorted")
note "Stretching: one, two, three, five and nine letters under a mark of three pieces"
face("stretch", { GSUB = as("syrc", F.layout({ { "stch", 0 } }, { { F.multiple { u070F = "x1 x2 x3" } } })) })
for _, n in ipairs { 1, 2, 3, 5, 9 } do case("u070F " .. ("u0712 "):rep(n), "") end

note "[S6] USE: a hidden character that a lookup of any stage replaced is drawn"
local function bali(features, lookups) return { GSUB = as("bali", F.layout(features, lookups)) } end
local DRAWN = "a hidden character that was replaced is an ordinary glyph (S6)"
for _, f in ipairs { "rvrn", "locl", "ccmp", "rphf" } do
  face("use-hidden-" .. f, bali({ { f, 0 } }, { { F.single { zwj = "x1" } } }))
  case("u1B13 zwj", SHORT, "[u1B13=0|x1=0]", DRAWN)
end
for _, f in ipairs { "pref", "blwf", "pres", "calt" } do
  face("use-hidden-" .. f, bali({ { f, 0 } }, { { F.single { zwj = "x1" } } }))
  case("u1B13 zwj", SHORT)
end
for _, f in ipairs { "ccmp", "nukt" } do
  face("indic-hidden-" .. f, deva({ { f, 0 } }, { { F.single { zwj = "x1" } } }))
  case("u0915 zwj", SHORT)
end
note "The cut is made once, before every lookup: a ligature lies in the syllable of its first glyph"
local EARLY = "the syllables are cut before the first lookup"
for _, f in ipairs { "rvrn", "ltra", "ltrm", "ccmp" } do
  local own = f ~= "ccmp" or nil
  face("use-cut-" .. f, bali({ { f, 0 } }, { { F.ligature { { "u1B13 u1B13", "x1" } } } }))
  case("u1B13 u1B13 u1B3E", SHORT, own and "[x1=0|u1B3E=0]", own and EARLY)
  face("indic-cut-" .. f, deva({ { f, 0 } }, { { F.ligature { { "u0915 u0915", "x1" } } } }))
  case("u0915 u0915 u093F", SHORT, own and "[x1=0|u093F=0]", own and EARLY)
end
note "USE: the features of the direction and `rand` come before the script's first stage"
for _, f in ipairs { "ltra", "ltrm", "rand" } do
  face("use-first-" .. f, bali({ { "ccmp", 0 }, { f, 1 } }, { { F.single { u1B13 = "x1" } }, { F.single { u1B13 = "x2" } } }))
  case("u1B13", SHORT)
end
note "Two syllables stay two when what stood between them is taken or deleted"
face("cut-taken", deva({ { "ccmp", 0 } }, { { F.ligature { { "u094D zwnj", "x1" } } } }))
case("u0915 u094D zwnj u0915 u093F", SHORT)
face("cut-deleted", deva({ { "ccmp", 0 }, { "rphf", 1 } }, { { F.multiple { zwnj = {} } }, { F.ligature { { "u0930 u094D", "x1" } } } }))
case("u0915 u094D zwnj u0915 u093F", SHORT)
case("u0930 u094D zwnj u0915", SHORT)
face("cut-split", deva({ { "ccmp", 0 } }, { { F.multiple { u0915 = "u0915 x3" } } }))
case("u0915 u094D u0915 u093F", SHORT)
note "USE: the unseen characters at the start of the run are a syllable, which no match leaves"
local WITHIN = "a match stays inside its syllable"
for _, c in ipairs { "cgj", "uFE00" } do
  face("use-start-" .. c, bali({ { "ccmp", 0 } }, { { F.ligature { { c .. " u1B13", "x1" } } } }))
  case(c .. " u1B13", BEHIND, "[space=0|u1B13=1]", WITHIN)
  case("u1B13 " .. c .. " u1B13", SHORT)
end
note "USE: the circle of a broken syllable is there before the first lookup"
local FIRST = "the circles come before the first lookup"
for _, f in ipairs { "rvrn", "ccmp", "blwf" } do
  face("use-circle-" .. f, bali({ { f, 0 } }, { { F.ligature { { "dotted u1B44", "x1" } } } }))
  case("u1B44", BEHIND, "[x1=0]", FIRST)
  case("dotted u1B44", SHORT)
end
face("use-circle-pres", bali({ { "pres", 0 } }, { { F.ligature { { "dotted u1B44", "x1" } } } }))
case("u1B44", SHORT)
note "A lookup that skips bases skips a circle of the text, and not one that the shaper put there"
face("circle-skipped", { GDEF = F.gdef { [1] = "a b u0915 dotted", [3] = "u0941" }, GSUB = as("dev2", F.layout({ { "calt", 0 } }, {
  { flag = F.IGNORE.base, F.ligature { { "dotted u0941", "x1" }, { "u0941 dotted", "x2" }, { "u0941 u0941", "x3" } } } })) })
for _, t in ipairs { "a u0941", "u0915 u0941 a u0941", "u0915 u0941 dotted u0941", "dotted u0941" } do case(t, SHORT .. "--script=deva") end
note "Vowel signs: Devanagari's and Bengali's sequences in runs of either script"
face("letters", {})
case("u0905 u093E", SHORT .. "--script=deva")
case("u0905 u093E", SHORT .. "--script=beng", "[u0905=0|dotted=0|u093E=0]", "every sequence of the file counts in a run of any of these scripts")
case("u0985 u09BE", SHORT .. "--script=beng")
case("u0985 u09BE", SHORT .. "--script=deva", "[u0985=0|dotted=0|u09BE=0]", "every sequence of the file counts in a run of any of these scripts")
note "Without a base matras keep their order; a halant before a ZWJ holds no left matra, even where that ZWJ is the base"
case("u0915 u093F u094D zwj u093E", SHORT .. "--script=deva")
case("u0930 u094D zwj u093F", SHORT .. "--script=deva")
case("u0915 u093F zwnj u093F zwj", SHORT .. "--script=deva --show-flags", "[u093F=0|u093F=0|space=0|u0915=0|space=2#1]",
  "a break inside a cluster that the sort has torn is unsafe")
note "A halant behind a left matra goes before it, unless nothing else is there"
F.without = "dotted"
face("no-dotted", {})
F.without = nil
for _, t in ipairs { "u093F u094D", "zwnj u093F u094D", "u0915 u093F u094D" } do case(t, SHORT .. "--script=deva") end
case("zwnj u093F zwnj u093F u094D", SHORT .. "--script=deva")
case("u093F zwnj u0941 u094D u093E", SHORT .. "--script=deva", "[u0941=0|u094D=0|u093F=0|space=0|u093E=0]",
  "without a base clusters out of order become one")
note "Reph: where rphf takes a halant first, what that becomes stays in front"
F.without = "dotted"
face("reph-halant", deva({ { "rphf", 0 }, { "vatu", 1 } }, { { F.ligature { { "u094D u0930", "x1" } } }, { F.ligature { { "u094D u0930", "x2" } } } }))
F.without = nil
case("u094D u0930 u094D u0915", SHORT)
note "The base: a ZWJ behind a halant ends the search, also when it begins a ligature"
face("base-zwj", deva({ { "ccmp", 0 }, { "half", 1 } }, { { F.ligature { { "zwj u0915", "x1" } } }, { F.ligature { { "u0915 u094D", "x2" } } } }))
case("u0915 u094D zwj u0915", SHORT)
note "Old Devanagari: blwf is on at Ra and halant before the base, also where they begin a ligature"
F.without = "dotted"
face("ra-halant", { GSUB = as("deva", F.layout({ { "ccmp", 0 }, { "blwf", 1 } }, { { F.ligature { { "u0930 u094D", "x1" } } }, { F.single { u094D = "x2" } } })) })
F.without = nil
case("u0930 u094D u094D u0915", SHORT)
note "The old model: the halant's move joins nothing behind the last letter"
face("halant-old", { GSUB = as("deva", F.layout({ { "blwf", 0 } }, { { F.ligature { { "u0930 u094D", "x1" } } } })) })
case("u0915 u094D u0930 uFE00", SHORT)
note "init: where a word goes on it is off, and the boundary is flagged, unless the word goes on from the context"
face("init-bengali", { GSUB = as("bng2", F.layout({ { "init", 0 } }, { { F.single { u09BF = "x1" } } })) })
case("u0995 u09BF", SHORT .. "--show-flags")
case("u0995 u0995 u09BF", SHORT .. "--show-flags")
case("space u0995 u09BF", SHORT .. "--show-flags")
case("dotted u09BF u0995 u09BF", SHORT .. "--show-flags", "[x1=0|dotted=0|x1=2#1|u0995=2#1]",
  "a break is unsafe where a word goes on from the character before, though its glyph stands elsewhere")
case("u0995 u09BF", SHORT .. "--show-flags --unicodes-before=0995")
case("u0995 u09BF", SHORT .. "--show-flags --unicodes-before=0020")
note "Stages: rclt counts where the language system lists it: without lookups, with feature variations that take them away, and off"
local function arab(features, variations) return as("arab", F.layout(features, { { F.single { a = "x1" } }, { F.single { a = "x2", x1 = "x3" } } }, variations)) end
face("rclt-none", { GSUB = arab { { "calt", 1 }, { "liga", 0 } } })
case("a", SHORT .. "--script=arab")
face("rclt-empty", { GSUB = arab { { "calt", 1 }, { "liga", 0 }, { "rclt" } } })
case("a", SHORT .. "--script=arab")
case("a", SHORT .. "--script=arab --features=rclt=0")
face("rclt-taken", { GSUB = arab({ { "calt", 1 }, { "liga", 0 }, { "rclt", 0 } }, F.variations { { false, { [2] = {} } } }) })
case("a", SHORT .. "--script=arab")
note "Stretching: in a font with stch, all that is split in its stage is a mark; a piece split again counts anew, and one split in a later stage stays what it was"
local function syrc(features, lookups) return as("syrc", F.layout(features, lookups)) end
local SPLIT = { F.multiple { u070F = "x1 x2 x3" } }
local AGAIN = { F.multiple { x2 = "x4 x5" } }
local TEXT = "u070F u0712 u0712 u0712 u0712 u0712 u0712 u0712"
face("stretch-rtla", { GSUB = syrc({ { "rtla", 1 }, { "stch", 0 } }, { SPLIT, { F.multiple { u0628 = "x1 x2 x3" } } }) })
case("u0628 u0712 u0712 u0712", "--script=syrc --show-flags")
face("stretch-no-stch", { GSUB = syrc({ { "rtla", 0 } }, { SPLIT }) })
case(TEXT, "--script=syrc")
face("stretch-again", { GSUB = syrc({ { "stch", 0, 1 } }, { SPLIT, AGAIN }) })
case(TEXT, "--script=syrc")
face("stretch-later", { GSUB = syrc({ { "stch", 0 }, { "ccmp", 1 } }, { SPLIT, AGAIN }) })
case(TEXT, "--script=syrc")
note "Stretching: a piece is as wide as its glyph is in the font, and keeps its shift across the line"
face("stretch-moved", { GSUB = syrc({ { "stch", 0 } }, { SPLIT }), GPOS = syrc({ { "kern", 0 } }, { { F.adjust("x1 x2 x3", { x = 11, y = 22, w = 1000 }) } }) })
case(TEXT, "--script=syrc")
note "One syllable over and over in one font: alone, behind others, changed by rvrn, behind an a that looks like its halant, with U+034F, and with a feature off in a part"
do
  local SYLLABLE = "u1B13 u1B44 u1B13 u1B3E"
  local function bali(options, ...) case(table.concat({ ... }, " "), "--show-flags --script=bali" .. options) end
  face("syllable-again", { GSUB = as("bali", F.layout({ { "blwf", 0 }, { "calt", 1 }, { "rvrn", 2, 5 } }, {
    { F.ligature { { "u1B44 u1B13", "x0" } } },
    { F.chain(6, {}, { "x0" }, { "u1B3E" }, { { 0, 4 } }) }, -- before another syllable
    { F.chain(6, { "space" }, { "u1B13" }, {}, { { 0, 3 } }) },
    { F.single { u1B13 = "x9" } }, { F.single { x0 = "x2" } }, { F.single { a = "u1B44" } },
  })) })
  bali("", SYLLABLE)
  bali("", SYLLABLE, SYLLABLE, SYLLABLE)
  bali("", SYLLABLE, "space", SYLLABLE, "a", SYLLABLE, SYLLABLE)
  bali("", "space", SYLLABLE, SYLLABLE)
  bali("", SYLLABLE, "u1B13 cgj u1B44 u1B13 u1B3E", SYLLABLE)
  bali(" --features=blwf[4:8]=0", SYLLABLE, SYLLABLE, SYLLABLE)
  bali(" --features=blwf[2:6]=0", SYLLABLE, SYLLABLE, SYLLABLE)
  bali(" --unicodes-before=0020", SYLLABLE, SYLLABLE)
end

group "engine-more"
------------------------------------------------------------------------
note "[S1] a lookup does not start at a glyph that its own flags skip"
face("start-skipped", { GDEF = marks, GSUB = F.layout({ { "calt", 0 } }, { { flag = F.IGNORE.mark, F.single { a = "x1", m = "x2" } } }) })
case("am", "")
note "[S8] a nested lookup takes glyphs behind the input of the outer rule, and behind its lookahead"
face("nested-far", { GSUB = F.layout({ { "calt", 0 } }, {
  { F.chain(6, {}, { "a", "b" }, { "c" }, { { 1, 1 } }) }, { F.ligature { { "b c d", "x1" } } },
}) })
case("abcd", "--show-flags")
case("abce", "--show-flags")
note "[T6] a lookup index past the end of the list is passed over, and the others of the feature apply"
face("index-past", { GSUB = F.layout({ { "calt", 0, 7 } }, { { F.single { a = "x1" } } }) })
case("ab", "")
note "[Q8] across the line a shift carries on until a pair changes it; −32.768 returns to the baseline; the run is flagged"
face("kern-carry", { kern = F.kern { { rows = { { "a", "b", 100 }, { "b", "c", 30 }, { "c", "d", -0x8000 } }, bits = 5 } } })
case("abecde", "--show-flags")
case("eacb", "--show-flags")
face("kern-leftwards-carry", { kern = F.kern { { rows = { { "bet", "alf", 100 }, { "gaml", "bet", 30 } }, bits = 5 } } })
case("alf bet gaml", "--show-flags")
note "[Q8] along the line −32.768 is a value like others"
face("kern-lowest", { kern = F.kern { { rows = { { "a", "b", -0x8000 } } } } })
case("ab", "--show-flags")
note "[Q9] a second subtable across the line replaces the shift of a pair, and counts from the baseline after a return"
face("kern-carry-twice", { kern = F.kern {
  { rows = { { "a", "b", 100 }, { "b", "c", 30 }, { "c", "d", -0x8000 } }, bits = 5 },
  { rows = { { "a", "b", 50 }, { "c", "d", 20 } }, bits = 5 },
} })
case("abc", "--show-flags")
case("abcd", "--show-flags")
case("abcde", "--show-flags")
note "[G2, G4] without GDEF classes a new glyph keeps the old one's class: the same glyph from a mark is skipped, from a letter not"
face("class-kept", { GSUB = F.layout({ { "ccmp", 0, 1 } }, { { F.single { acute = "x1", u00B4 = "x1" } }, { flag = F.IGNORE.mark, F.single { x1 = "x2" } } }) })
case("b u00B4 a acute", SHORT)
note "Contexts of GSUB and GPOS that are equal byte for byte, at equal offsets, and begin at other glyphs: a in GSUB, c in GPOS"
local function contexts(kind, first)
  local w, cover = F.words, F.coverage(first)
  local function rule(second) return F.join { 1, w { 2, 1, second, 0, 3 } } end
  return { { kind, F.join { 1, cover, 1, rule(G.b) } } },
    { { kind, F.join { 2, cover, F.classes { [1] = "d" }, 1, rule(1) } } },
    { { kind, F.join { 3, 2, 1, cover, F.coverage "e", 0, 3 } } }
end
local function alike(kind, first, change)
  local one, two, three = contexts(kind, first)
  return F.layout({ { kind == 5 and "calt" or "dist", 0, 1, 2 } }, { one, two, three, { change } })
end
face("tables-alike", { GSUB = alike(5, "a", F.single { a = "x1" }), GPOS = alike(7, "c", F.adjust("c", { w = 100 })) })
case("abcbadcdaece", "--show-flags")
case("cbabcdadceae", "--show-flags")
note "Glyphs 65.534 and 65.535, the last numbers there are, put out by a substitution: as neighbours, and as the first of a rule"
local LAST = { 65534, 65535 }
face("glyphs-last", { GSUB = F.layout({ { "calt", 0, 1 }, { "ss01", 2 } }, {
  { F.single { a = LAST[1], b = LAST[2] } },
  { F.ligature { { { LAST[1], "c" }, "x1" }, { { LAST[2], "c" }, "x2" } } },
  { F.single { [LAST[1]] = "x3", [LAST[2]] = "x4" } },
}), GPOS = F.layout({ { "dist", 0 } }, { { F.pair {
  { LAST[1], LAST[1], { w = 10 } }, { LAST[1], LAST[2], { w = 20 } }, { LAST[2], LAST[1], { w = 30 } },
  { LAST[2], LAST[2], { w = 40 } }, { "d", LAST[2], { w = 50 } }, { LAST[2], "d", { w = 60 } },
} } }) })
for _, t in ipairs { "ab", "aabba", "acbc", "dbd", "b" } do case(t, "--show-flags") end
case("abdab", "--show-flags --features=ss01")
note "Glyph 0 beside glyph 0: characters that the font lacks, and U+0000"
face("notdefs", { GSUB = F.layout({ { "ss01", 0 } }, { { F.ligature { { ".notdef .notdef", "x1" } } } }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.pair { { ".notdef", ".notdef", { w = 10 } }, { ".notdef", "a", { w = 20 } }, { "a", ".notdef", { w = 30 } } } } }) })
for _, t in ipairs { "U+0000", "U+0000 U+0000", "U+E000 U+E001 U+E002", "a U+0000 U+E000 a" } do case(t, "--show-flags") end
case("U+E000 U+0000 U+E000 a", "--show-flags --features=ss01")
