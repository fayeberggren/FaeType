-- Marks named here are plain letters that GDEF calls marks, so that each keeps a
-- cluster of its own and no normalisation interferes.
local M, B, L = F.IGNORE.mark, F.IGNORE.base, F.IGNORE.ligature
local plain = "a b c d e f g h i j k l q r s t u v w x y z x1 x2 x3 x4 x5 x6 x7 x8 x9"
local marks = F.gdef({ [1] = plain, [2] = "x0", [3] = "m n o p" })

group "engine-classes"
------------------------------------------------------------------------
note "[G1] flag 14 skips classes 1, 2 and 3, and neither 4 nor a glyph without a class"
face("class-numbers", {
  GDEF = F.gdef { [1] = "a", [2] = "b", [3] = "m", [4] = "d" },
  GSUB = F.layout({ { "calt", 0 } }, { { flag = 14, F.ligature { { "z z", "x1" } } } }),
})
for _, t in ipairs { "zaz", "zbz", "zmz", "zdz", "zez" } do case(t) end
note "[G2] without GDEF: Mn is a mark; Mc, Me and hidden characters are bases"
face("class-unicode", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { flag = M, F.ligature { { "cgj a", "x1" }, { "zwj a", "x2" }, { "circle a", "x3" }, { "stem a", "x4" }, { "acute a", "x5" } } },
  { flag = B, F.ligature { { "acute grave", "x6" } } },
}) })
for _, t in ipairs { "b cgj a", "b zwj a", "b circle a", "b stem a", "b acute a" } do case(t, "--show-flags --features=ss01") end
case("b acute circle grave", "--show-flags --features=ss02")
note "[G3] a GDEF without classes still gives its mark filtering sets"
face("class-sets-only", {
  GDEF = F.gdef(nil, nil, { "acute" }),
  GSUB = F.layout({ { "calt", 0 } }, { { set = 0, F.ligature { { "a b", "x1" } } } }),
})
case "a grave b"
case "a acute b"
note "[G4] the class after a replacement, without GDEF classes"
face("class-after", { GSUB = F.layout({ { "ss01", 0, 1, 2, 3 }, { "ss02", 1, 4, 3, 5 }, { "ss03", 6, 2 } }, {
  { F.single { acute = "x0" } },
  { F.ligature { { "d e", "x3" }, { "f", "x3" } } },
  { flag = M, F.ligature { { "b c", "x1" } } },
  { flag = L, F.ligature { { "g h", "x2" } } },
  { F.multiple { x3 = { "x5", "x6" } } },
  { flag = B, F.ligature { { "acute grave", "x7" } } },
  { F.ligature { { "acute grave", "x8" } } },
}) })
case("b acute c", "--show-flags --features=ss01")
case("b acute grave c", "--show-flags --features=ss03")
case("gdeh", "--show-flags --features=ss01")
case("gfh", "--show-flags --features=ss01")
case("gdeh", "--show-flags --features=ss02")
case("z acute d e grave", "--show-flags --features=ss02")
note "[G4] with GDEF classes the new glyph has the class listed for it"
face("class-after-gdef", {
  GDEF = F.gdef { [1] = "a b c d x4", [3] = "x3" },
  GSUB = F.layout({ { "calt", 0, 1, 2 } }, {
    { F.single { a = "x3", d = "x4" } },
    { F.ligature { { "e e", "x3" } } },
    { flag = M, F.ligature { { "b c", "x1" } } } }),
})
for _, t in ipairs { "bac", "bdc", "beec" } do case(t) end
note "[T1] [T2] a lookup of two types: every subtable is read as the header's type, here into bytes past the end, so the second one is not there"
face("mixed-types", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.ligature { { "a b", "x2" } }, F.multiple { a = { "x4", "x5" } } }, { F.single { b = "x3" } } }) })
case("ab", nil, "[x2=0+790]", "the subtable and the lookup beside it count (T2)")
case("ba", nil, "[x3=0+800|a=1+510]", "the subtable and the lookup beside it count (T2)")
note "[T3] a range that runs backwards covers nothing"
face("range-backwards", { GSUB = F.layout({ { "calt", 0 } }, { { { 1, F.join { 1, F.words { 2, 2, G.c, G.a, 0, G.e, G.f, 3 }, 1 } } } }) })
case "abcdef"
note "[T4] each part of GDEF counts by itself: the classes do beside mark classes past the end; with a major version 2 none counts"
face("gdef-broken", { GDEF = F.words { 1, 0, 12, 0, 0, 0xFFF0 } .. F.classes { [3] = "a" },
  GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { "b c", "x1" } } } }) })
case("bac", nil, "[x1=0+780|a=0@-510,0+0]", "GDEF's classes are there (T4)")
face("gdef-version-2", { GDEF = F.words { 2, 0, 12, 0, 0, 0 } .. F.classes { [3] = "a" },
  GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { "b c", "x1" } } } }) })
case "bac"
face("gdef-whole", { GDEF = F.words { 1, 0, 12, 0, 0, 0 } .. F.classes { [3] = "a" },
  GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { "b c", "x1" } } } }) })
case "bac"
note "[T5] a GDEF that holds counts, whatever the lengths of the tables"
local function fill(s, n) return s .. ("\0"):rep(n - #s) end
face("gdef-lengths", {
  GDEF = fill(F.gdef { [3] = "a" }, 188), GPOS = fill(F.layout({}, {}), 3852),
  GSUB = fill(F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { "b c", "x1" } } } }), 248),
})
case("bac", nil, "[x1=0+780|a=0+0]", "no font's GDEF is distrusted (T5)")

group "engine-skipping"
------------------------------------------------------------------------
face("flags", {
  GDEF = F.gdef({ [1] = plain, [3] = "m n" }, { [1] = "m", [2] = "n" }, { "m" }),
  GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 }, { "ss04", 3 }, { "ss05", 4 } }, {
    { flag = 0x200, set = 0, F.ligature { { "z z", "x1" } } },
    { flag = 0x200, set = 5, F.ligature { { "z z", "x1" } } },
    { flag = M, set = 0, F.ligature { { "z z", "x1" } } },
    { flag = 0x200, F.ligature { { "z z", "x1" } } },
    { set = 5, F.ligature { { "z z", "x1" } } },
  }),
})
note "[S2] a set decides alone; the attachment class beside it counts for nothing"
case("znz", "--show-flags --features=ss01")
case("zmz", "--show-flags --features=ss01")
note "[S2] a set that GDEF does not have counts as no set: the attachment class decides"
case("zmz", "--show-flags --features=ss02")
case("znz", "--show-flags --features=ss02")
case("zmz", "--show-flags --features=ss05")
note "[S2] ignoring marks skips the marks of the set too"
case("zmz", "--show-flags --features=ss03")
note "[S2] an attachment class alone"
case("zmz", "--show-flags --features=ss04")
case("znz", "--show-flags --features=ss04")
note "[S3] a nested lookup's flags do not keep it from its own glyph, only from later ones"
face("nested-flags", {
  GDEF = marks,
  GSUB = F.layout({ { "ss01", 0 }, { "ss02", 2 } }, {
    { F.context(5, { { "a b", { { 1, 1 } } } }) },
    { flag = B, F.ligature { { "b m", "x1" } } },
    { F.context(5, { { "a b", { { 1, 3 } } } }) },
    { flag = B, F.single { b = "x2" } },
  }),
})
case("abcm", "--show-flags --features=ss01")
case("ab", "--show-flags --features=ss02")
face("ranges", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.ligature { { "a b", "x1" } } },
  { F.chain(6, {}, { "a" }, { "b" }, { { 0, 2 } }) },
  { F.single { a = "x2" } },
}) })
note "[S4] every input glyph needs the feature, backtrack and lookahead do not"
case("ab", "--show-flags --features=ss01[0:1]")
case("ab", "--show-flags --features=ss01[0:2]")
case("ab", "--show-flags --features=ss02[0:1]")
note "[S4] a skippable hidden character without the feature is stepped over"
case("a U+2060 b", "--show-flags --features=ss01[0:1],ss01[2:3]")
face("hidden", {
  GSUB = F.layout({ { "calt", 0, 1, 3 }, { "ss01", 4 }, { "ss02", 6 } }, {
    { F.ligature { { "a b", "x1" } } },
    { F.context(5, { { "c d", { { 1, 2 } } } }) },
    { F.single { d = "x2", f = "x3" } },
    { F.chain(6, { "e" }, { "f" }, { "g" }, { { 0, 2 } }) },
    { F.context(5, { { "h zwnj i", { { 2, 5 } } }, { "h zwj i", { { 2, 5 } } } }) },
    { F.single { i = "x4" } },
    { F.ligature { { "h i", "x5" } } },
  }),
  GPOS = F.layout({ { "dist", 0 }, { "mark", 1 } }, {
    { F.pair { { "q", "r", { w = 100 } } } },
    { F.pair { { "s", "t", { w = 100 } } } },
  }),
})
note "[S5] ZWNJ, ZWJ, word joiner, tag character: a ligature's input"
for _, z in ipairs { "zwnj", "zwj", "U+2060", "U+E0061" } do case("a " .. z .. " b") end
note "[S5] a context's input"
for _, z in ipairs { "zwnj", "zwj", "U+2060", "U+E0061" } do case("c " .. z .. " d") end
note "[S5] backtrack and lookahead"
for _, z in ipairs { "zwnj", "zwj", "U+2060", "U+E0061" } do case("e " .. z .. " f " .. z .. " g") end
note "[S5] a hidden character that the rule asks for is matched, not stepped over"
case("h zwnj i", "--show-flags --features=ss01")
case("h zwj i", "--show-flags --features=ss01")
note "[S5] a CGJ between letters is stepped over"
case "a cgj b"
note "[S5] positions: all are skippable, but ZWJ not under mark"
for _, z in ipairs { "zwnj", "zwj", "U+2060", "U+E0061" } do case("q " .. z .. " r") end
for _, z in ipairs { "zwnj", "zwj" } do case("s " .. z .. " t") end
note "[S5] a CGJ between marks: stepped over only when it does not hold them in their order"
face("hidden-cgj", { GSUB = F.layout({ { "calt", 0 } }, {
  { F.ligature { { "acute below", "x1" }, { "below acute", "x2" }, { "acute grave", "x3" } } },
}) })
for _, t in ipairs { "a acute cgj below", "a below cgj acute", "a acute cgj grave" } do case(t) end
note "[S5] a rule by classes that asks for class 0 takes a hidden character that no class lists"
face("hidden-class", { GSUB = F.layout({ { "calt", 0 } }, {
  { { 5, F.join { 2, F.coverage "a", F.classes { [1] = "a b" }, 2, false,
    F.join { 1, F.words { 2, 1, 0, 1, 1 } } } } },
  { F.single { b = "x1", c = "x2", zwj = "x3" } },
}) })
for _, t in ipairs { "ab", "ac", "a zwj b", "a zwj c" } do case(t) end
note "[S6] a hidden character that a lookup replaced is an ordinary glyph"
face("hidden-replaced", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.single { zwj = "zwj", zwnj = "zwnj", ["cgj"] = "x3" } },
  { F.ligature { { "a b", "x1" } } },
}) })
case "a zwj b"
case "a cgj b"
case "a zwnj b"

group "engine-contexts"
------------------------------------------------------------------------
note "[N1] the first rule that matches ends the search, with or without lookups"
face("rule-first", { GSUB = F.layout({ { "calt", 0 }, { "ss01", 2 }, { "ss02", 3 }, { "ss03", 4 } }, {
  { F.context(5, { { "a b", {} }, { "a", { { 0, 1 } } } }), F.context(5, { { "a", { { 0, 1 } } } }) },
  { F.single { a = "x1", b = "x2", c = "x3" } },
  { F.context(5, { { "a", { { 0, 1 } }, count = 0 }, { "a b", { { 0, 1 } } } }) },
  { F.context(5, { { "a", {}, null = true }, { "a b", { { 0, 1 } } } }) },
  { F.context(5, { { "a", { { 0, 1 } }, count = 1 }, { "a b", { { 1, 1 } } } }) },
}) })
case "abac"
note "[N2] a rule that counts 0 input glyphs, and a null rule, match the glyph and do nothing"
case("ab", "--show-flags --features=-calt,ss01")
case("ab", "--show-flags --features=-calt,ss02")
case("ab", "--show-flags --features=-calt,ss03")
note "[N1] ... and the glyphs that such a rule took begin no other"
face("rule-taken", { GSUB = F.layout({ { "calt", 0 } }, {
  { F.context(5, { { "a b", {} }, { "b c", { { 0, 1 } } } }) }, { F.single { b = "x1" } },
}) })
case "bc"
case "abc"
note "[N3] after a match the search goes on behind the last input glyph"
face("rule-resume", { GDEF = marks, GSUB = F.layout({ { "calt", 0 } }, {
  { flag = M, F.context(5, { { "a a", { { 0, 1 } } }, { "m", { { 0, 1 } } } }) },
  { F.single { a = "x1", m = "x2" } },
}) })
case "aaa"
case "amaaa"
note "[N3] ... in GPOS too: the second glyph of `a b` does not begin `b c`"
face("rule-resume-positions", { GPOS = F.layout({ { "ss01", 0 } }, {
  { F.context(7, { { "a b", { { 0, 1 } } }, { "b c", { { 0, 1 } } } }) }, { F.adjust("a b", { w = 100 }) },
}) })
case("bc", "--show-flags --features=ss01")
case("abc", "--show-flags --features=ss01")
note "[N4] a longer result: the new glyphs take the positions behind the record's own"
local each = { { F.single { x0 = "x4", x1 = "x4", x2 = "x4", x3 = "x4", a = "x4", b = "x4", c = "x4", m = "x4" } },
  { F.single { x0 = "x5", x1 = "x5", x2 = "x5", x3 = "x5", x4 = "x5", a = "x5", b = "x5", c = "x5", m = "x5" } },
  { F.single { x0 = "x6", x1 = "x6", x2 = "x6", x3 = "x6", a = "x6", b = "x6", c = "x6", m = "x6" } } }
local function nested(name, first, flag, records, more)
  local list = { { flag = flag, F.context(5, { { "a b c", records } }) }, each[1], each[2], each[3], first }
  for _, l in ipairs(more or {}) do list[#list + 1] = l end
  face(name, { GDEF = marks, GSUB = F.layout({ { "calt", 0 } }, list) })
end
nested("grow-first", { F.multiple { a = { "x0", "x1" } } }, 0, { { 0, 4 }, { 1, 1 }, { 2, 2 }, { 3, 3 } })
case "abc"
nested("grow-middle", { F.multiple { b = { "x0", "x1", "x2" } } }, 0, { { 1, 4 }, { 0, 1 }, { 3, 2 }, { 4, 3 } })
case "abc"
note "[N4] glyphs that the context stepped over have no position"
nested("grow-marks", { F.multiple { a = { "x0", "x1" } } }, M, { { 0, 4 }, { 1, 1 }, { 2, 2 }, { 3, 3 } })
case "ambmc"
note "[N5] a shorter result takes the positions behind the record's own, whichever glyph went"
nested("shrink-ligature", { F.ligature { { "a b", "x0" } } }, 0, { { 0, 4 }, { 1, 1 }, { 2, 2 } })
case "abcc"
nested("shrink-delete", { F.multiple { a = {} } }, 0, { { 0, 4 }, { 0, 1 }, { 1, 2 }, { 2, 3 } })
case "abc"
nested("shrink-unmatched", { F.ligature { { "a m", "x0" } } }, M, { { 0, 4 }, { 0, 3 }, { 1, 1 }, { 2, 2 } })
case "ambc"
case "abc"
nested("shrink-last", { F.multiple { c = {} } }, 0, { { 2, 4 }, { 2, 1 }, { 1, 2 } })
case "abc"
case "abcb"
note "[N6] a nested ligature that reaches past the input: the search goes on at the ligature itself"
face("nested-beyond", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 3 } }, {
  { F.context(5, { { "a b", { { 1, 1 } } }, { "x0 d", { { 0, 2 } } }, { "x0", { { 0, 2 } } } }) },
  { F.ligature { { "b c", "x0" } } },
  { F.single { x0 = "x1" } },
  { F.context(5, { { "a b", { { 0, 4 } } }, { "x2", { { 0, 5 } } } }) },
  { F.ligature { { "a b", "x2" } } },
  { F.single { x2 = "x3" } },
}) })
case("abcd", "--show-flags --features=ss01")
case("abc", "--show-flags --features=ss01")
case("ab", "--show-flags --features=ss02")
note "[N7] records out of order run in the order listed; one past the input is passed over"
face("records", { GSUB = F.layout({ { "calt", 0 } }, {
  { F.context(5, { { "a b", { { 1, 1 }, { 0, 1 }, { 1, 2 }, { 2, 1 }, { 0, 9 } } } }) },
  { F.single { a = "x1", b = "x2", c = "x3" } },
  { F.single { x2 = "x4" } },
}) })
case "abc"
note "[N8] a nested reverse chaining lookup does nothing"
face("nested-reverse", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.context(5, { { "a", { { 0, 1 } } } }) },
  { F.reverse({ a = "x1" }, {}, {}) },
}) })
case("a", "--show-flags --features=ss01")
case("a", "--show-flags --features=ss02")
note "[N9] eight levels of nesting"
do
  local list = {}
  for i = 1, 8 do list[i] = { F.context(5, { { "a", { { 0, i } } } }) } end
  list[9], list[10] = { F.single { a = "x1" } }, { F.single { b = "x2" } }
  face("nested-8", { GSUB = F.layout({ { "calt", 0, 9 } }, list) })
end
case "ab"
note "[N9] a lookup that calls itself without end: the last level goes on with its next record, and later lookups run"
face("nested-endless", { GSUB = F.layout({ { "calt", 0, 2 } }, {
  { F.context(5, { { "a", { { 0, 0 }, { 0, 1 } } } }) }, { F.single { a = "x1" } }, { F.single { b = "x2" } },
}) })
case("ab", nil, "[x1=0+780|x2=1+790]", "the call past the last level does nothing, and the run goes on (N9)")
note "[N9] ... whether or not the run holds the glyph that it begins at"
face("nested-endless-alone", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.context(5, { { "a", { { 0, 0 } } } }) }, { F.single { b = "x1" } },
}) })
case "bb"
case("ab", nil, "[a=0+510|x1=1+780]", "the call past the last level does nothing, and the run goes on (N9)")
note "[N10] rules of 60 and of 100 input glyphs"
local function row(n, last) return ("a "):rep(n - 1) .. (last or "a") end
face("input-long", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.ligature { { row(60), "x1" } } },
  { F.ligature { { row(100), "x1" } } },
}) })
case(("a"):rep(60), "--show-flags --features=ss01")
case(("a"):rep(100), "--show-flags --features=ss02", "[x1=0+780]", "an input of any length matches (N10)")
note "[N10] growth to 60 positions and to 100: the records behind it name the first and the last"
face("grow-long", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.context(5, { { row(20, "b"), { { 0, 2 }, { 0, 4 }, { 59, 5 } } } }) },
  { F.context(5, { { row(20, "b"), { { 0, 3 }, { 0, 4 }, { 99, 5 } } } }) },
  { F.multiple { a = ("x3 "):rep(41) } },
  { F.multiple { a = ("x3 "):rep(81) } },
  { F.single { x3 = "x4" } },
  { F.single { b = "x5" } },
}) })
case(("a"):rep(19) .. "b", "--show-flags --features=ss01")
do
  local out = { "[x4=0+810" }
  for i = 1, 80 do out[#out + 1] = "x3=0+800" end
  for i = 1, 18 do out[#out + 1] = "a=" .. i .. "+510#1" end
  out[#out + 1] = "x5=19+820#1]"
  case(("a"):rep(19) .. "b", "--show-flags --features=ss02", table.concat(out, "|"), "the positions have no limit (N10)")
end

group "engine-ligatures"
------------------------------------------------------------------------
note "[L1] a ligature has the features and the flag of its first glyph; pieces have those of theirs"
face("ligature-keeps", { GSUB = F.layout({ { "calt", 0, 1, 2 }, { "ss01", 3 } }, {
  { F.context(5, { { "z a", {} }, { "d e", {} } }) },
  { F.ligature { { "a b", "x0" }, { "c d", "x0" } } },
  { F.multiple { e = { "x1", "x2" } } },
  { F.single { x0 = "x3", x1 = "x4", x2 = "x5" } },
}) })
case "zab"
case "cde"
for i = 0, 2 do case("abe", "--show-flags --features=ss01[" .. i .. ":" .. i + 1 .. "]") end
note "[L3] after `a b` made one glyph over marks: marks of one letter match together, of two not"
local function member(name, second, flag)
  face(name, { GDEF = marks, GSUB = F.layout({ { "calt", 0, 1 } }, {
    { flag = M, F.ligature { { "a b", "x0" } } },
    { flag = flag, F.ligature { { second, "x1" } } },
  }) })
end
member("member-both", "m n", 0)
case "ambn"
case "amnb"
case "abmn"
note "[L3] ... unless the lookup skips the ligature itself"
member("member-ligature-skipped", "m n", L)
case "ambn"
note "[L3] ... which holds in GSUB only"
local over = { { flag = M, F.ligature { { "a b", "x0" } } } }
face("member-context-skipped", { GDEF = marks,
  GSUB = F.layout({ { "calt", 0 }, { "ss01", 1 } }, { over[1], { flag = L, F.context(5, { { "m n", { { 0, 2 } } } }) }, { F.single { m = "x1" } } }),
  GPOS = F.layout({ { "ss02", 0 } }, { { flag = L, F.context(7, { { "m n", { { 0, 1 } } } }) }, { F.adjust("m", { y = 100 }) } }) })
case("ambn", "--show-flags --features=ss01")
case("ambn", "--show-flags --features=ss02")
case("amnb", "--show-flags --features=ss02")
note "[L4] a free first glyph takes no mark of another ligature, even when the ligature is skipped"
member("member-free-first", "c m", L)
case "camb"
case "cabm"
note "[L4] the ligature itself takes its own marks"
member("member-own", "x0 m", 0)
case "amb"
note "[L4] a context's input obeys both too, its lookahead does not"
face("member-context", { GDEF = marks, GSUB = F.layout({ { "ss01", 0, 1 }, { "ss02", 0, 2 } }, {
  { flag = M, F.ligature { { "a b", "x0" } } },
  { F.context(5, { { "m n", { { 0, 3 } } } }) },
  { F.chain(6, {}, { "m" }, { "n" }, { { 0, 3 } }) },
  { F.single { m = "x2" } },
}) })
case("ambn", "--show-flags --features=ss01")
case("ambn", "--show-flags --features=ss02")
note "[L5] a base with marks makes no ligature that marks belong to"
face("ligature-base-mark", { GDEF = F.gdef({ [1] = plain, [2] = "x0", [3] = "m n o p" }, nil, { "m" }),
  GSUB = F.layout({ { "calt", 0, 1 } }, {
    { set = 0, F.ligature { { "a m", "x1" }, { "a b", "x0" } } },
    { F.ligature { { "n p", "x2" } } },
  }) })
case "anmp"
case "anbp"
note "[L2] a base with marks, here a ligature that GDEF calls a base: later marks of the row lose their letter, one stepped over keeps it"
face("ligature-called-base", { GDEF = F.gdef({ [1] = "a b x0 x5", [3] = "m n" }, nil, { "n" }),
  GSUB = F.layout({ { "calt", 0 }, { "ss01", 1 }, { "ss02", 2 } }, {
    { flag = M, F.ligature { { "a b", "x0" } } },
    { F.ligature { { "x0 m", "x5" } } },
    { set = 0, F.ligature { { "x0 n", "x5" } } },
  }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.attach(5, { m = { 0, 0, 0 }, n = { 0, 0, 0 } },
    { x0 = { { { 100, 700 } }, { { 400, 700 } } }, x5 = { { { 100, 700 } }, { { 400, 700 } } } }) } }) })
case "amnb"
case("amnb", "--show-flags --features=ss01")
case("amnb", "--show-flags --features=ss02")
note "[L6] letters of a ligature of ligatures: the marks attach by the new count"
local places = {}
for i = 1, 6 do places[i] = { { 100 * i, 700 } } end
face("ligature-count", { GDEF = F.gdef { [1] = plain, [2] = "x0 x1 x2 x3", [3] = "m n o p" },
  GSUB = F.layout({ { "calt", 0, 1, 2 } }, {
    { flag = M, F.ligature { { "b c", "x1" } } },
    { flag = M, F.ligature { { "a x1", "x2" }, { "x1 a", "x3" } } },
    { F.ligature { { "n", "p" } } },
  }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.attach(5, { m = { 0, 0, 0 }, o = { 0, 0, 0 }, p = { 0, 0, 0 } },
    { x1 = { places[1], places[2] }, x2 = { places[1], places[2], places[3] }, x3 = { places[1], places[2], places[3] } }) } }) })
case "abmco"
case "ambmcmo"
case "bmcoam"
note "[L6] a ligature that GDEF does not call one brings one letter"
for _, class in ipairs { 1, 2 } do
  local list = { [1] = "a b c", [2] = "x2", [3] = "m n o" }
  list[class] = list[class] .. " x0"
  face("ligature-counted-" .. class, { GDEF = F.gdef(list),
    GSUB = F.layout({ { "calt", 0, 1 } }, { { flag = M, F.ligature { { "a b", "x0" } } }, { flag = M, F.ligature { { "x0 c", "x2" } } } }),
    GPOS = F.layout({ { "dist", 0 } }, { { F.attach(5, { m = { 0, 0, 0 }, n = { 0, 0, 0 }, o = { 0, 0, 0 } }, { x2 = { places[1], places[2], places[3] } }) } }) })
  case "ambnco"
end
note "[L6] a mark in several pieces, behind a glyph of two letters: the number of a later piece counts as its old letter"
face("ligature-over-pieces", { GDEF = F.gdef { [1] = "a b c d", [2] = "x0 x2", [3] = "m n o p" },
  GSUB = F.layout({ { "calt", 0, 1, 2 } }, { { flag = M, F.ligature { { "a b", "x0" } } }, { F.multiple { m = { "n", "o", "p" } } },
    { flag = M, F.ligature { { "x0 c", "x2" } } } }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.attach(5, { n = { 0, 0, 0 }, o = { 0, 0, 0 }, p = { 0, 0, 0 } }, { x2 = { places[1], places[2], places[3] } }) } }) })
case "abmc"
note "[L7] a replacement one to one, and by a ligature of one part, keeps the letter"
case "bnco"
note "[L7] a ligature of one part keeps the width of a replaced space, one of two parts does not"
face("ligature-space", { GSUB = F.layout({ { "calt", 0 } }, { { F.ligature { { "space space", "x2" }, { "space", "x1" } } } }) })
case "U+2003 a"
case "U+2003 U+2003 a"
note "[L8] each letter of a ligature of 18 takes the mark behind it"
places = {}
for i = 1, 18 do places[i] = { { 10 * i, 700 } } end
face("ligature-many", { GDEF = F.gdef { [2] = "x0", [3] = "m n" },
  GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { row(18), "x0" } } } }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.attach(5, { m = { 0, 0, 0 } }, { x0 = places }) } }) })
for _, at in ipairs { 1, 15, 16, 17, 18 } do
  local own = (at == 16 or at == 17) and ("[x0=0+770|m=0@%d,700+0]"):format(10 * at - 770) or nil
  case(("a"):rep(at) .. "m" .. ("a"):rep(18 - at), nil, own, "each letter has a number of its own (L8)")
end
note "[L8] marks of the same letter of two ligatures are not one letter's, however many ligatures lie between"
face("ligature-eighth", { GDEF = F.gdef { [1] = plain, [2] = "x0", [3] = "m n o p" },
  GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { "a b", "x0" } } } }),
  GPOS = F.layout({ { "dist", 0 } }, { { flag = L, F.context(7, { { "m m", { { 0, 1 } } } }) }, { F.adjust("m", { y = 50 }) } }) })
case("amb" .. ("ab"):rep(5) .. "amb")
do
  local out = { "[x0=0+770|m=0+0" }
  for i = 3, 15, 2 do out[#out + 1] = "x0=" .. i .. "+770" end
  case("amb" .. ("ab"):rep(6) .. "amb", nil, table.concat(out, "|") .. "|m=15+0]", "the first ligature and the last are two (L8, L3)")
end
note "[L9] a ligature that begins with a character of category Mn is a letter to later marks"
face("ligature-mn-first", { GSUB = F.layout({ { "calt", 0 } }, { { F.ligature { { "acute a", "x1" } } } }) })
case "z acute a below"
case "z acute below"
note "[L10] pieces of a letter's mark stay with the letter"
face("pieces-member", { GDEF = F.gdef { [1] = plain, [2] = "x0", [3] = "m n o p" },
  GSUB = F.layout({ { "calt", 0, 1 } }, {
    { flag = M, F.ligature { { "a b", "x0" } } },
    { F.multiple { m = { "n", "o" } } },
  }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.attach(5, { n = { 0, 0, 0 }, o = { 0, 0, 0 } }, { x0 = { { { 100, 700 } }, { { 400, 700 } } } }) } }) })
case "amb"

group "engine-replacements"
------------------------------------------------------------------------
note "[R1] a difference wraps at 65.536; a list shorter than its coverage leaves the rest"
face("single", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.delta("b", -1), F.delta("a", 65535) },
  { { 1, F.join { 2, F.coverage "a b", 1, G.x1 } }, F.single { b = "x2" } },
}) })
case("b", "--show-flags --features=ss01")
case("a", "--show-flags --features=ss01")
case("ab", "--show-flags --features=ss02")
note "[R3] alternates count from 1; 0 and a number past the list replace nothing"
face("alternates", { GSUB = F.layout({ { "salt", 0 }, { "ss01", 0 }, { "ss02", 1 } }, {
  { F.alternate { a = { "x1", "x2", "x3" } } }, { F.alternate { a = { "x4", "x5" } }, F.alternate { a = { "x6", "x7", "x8" } } },
}) })
for _, n in ipairs { 0, 1, 2, 3, 4 } do case("a", "--show-flags --features=salt=" .. n) end
note "[R3] past the list, the next subtable gets its chance"
case("a", "--show-flags --features=ss02=3")
note "[R3] one lookup under two features with values: of those that are on, the one named last counts"
local LAST = "the value of the feature that the caller named last (R3)"
case("a", "--show-flags --features=salt=2,ss01=2", "[x2=0+790]", LAST)
case("a", "--show-flags --features=salt=3,ss01=2", "[x2=0+790]", LAST)
case("a", "--show-flags --features=ss01=2,salt=3", "[x3=0+800]", LAST)
case("a", "--show-flags --features=salt=2,ss01=0")
case("a", "--show-flags --features=salt=0,ss01=2")
case("a", "--show-flags --features=salt=1,ss01=1")
note "[R3] drawing flags the whole run"
face("alternates-random", { GSUB = F.layout({ { "rand", 0 } }, { { F.alternate { b = { "x1", "x2", "x3" } } } }) })
case "abab"
case "aaaa"
note "[R3] a number for each glyph"
face("alternates-each", { GSUB = F.layout({ { "salt", 0 } }, { { F.alternate { a = { "x1", "x2" } } } }) })
case("aaaa", "--show-flags --features=salt[0:1]=3,salt[1:2]=2,salt[2:3]=1")
note "[R3] a lookup under rand and another feature: it draws where the caller named neither"
face("alternates-random-shared", { GSUB = F.layout({ { "rand", 0 }, { "ss01", 0 } }, { { F.alternate { a = { "x1", "x2", "x3", "x4" } } } }) })
case "aaaa"
case("aaaa", "--show-flags --features=rand[1:2]=2")
case("aaaa", "--show-flags --features=ss01[1:2]=2", "[x4=0+810|x2=1+790#1|x3=2+800#1|x3=3+800#1]", LAST)
case("aaaa", "--show-flags --features=ss01=2", "[x2=0+790|x2=1+790|x2=2+790|x2=3+790]", LAST)
case("aaaa", "--show-flags --features=rand=0,ss01=3")
face("alternates-random-default", { GSUB = F.layout({ { "calt", 0 }, { "rand", 0 } }, { { F.alternate { a = { "x1", "x2", "x3", "x4" } } } }) })
case("aaaa", nil, "[x4=0+810|x3=1+800#1|x3=2+800#1|x4=3+810#1]", "it draws under rand, whichever other features it has (R3)")
case("aaaa", "--show-flags --features=rand=0")
note "[R4] a sequence of nothing deletes; of one replaces; lookups see the result"
face("sequences", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.multiple { a = {}, b = { "x1" }, c = { "x2", "x3" } } },
  { F.single { x3 = "x4" } },
}) })
case "abc"
case "aa"
note "[R5] of the ligatures of one first glyph the first that matches is taken"
face("ligature-order", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.ligature { { "a b", "x1" }, { "a b c", "x2" } } },
  { F.ligature { { "a b c", "x2" }, { "a b", "x1" }, { "a", "x3" } } },
}) })
case("abc", "--show-flags --features=ss01")
case("abc", "--show-flags --features=ss02")
case("aba", "--show-flags --features=ss02")
note "[R6] reverse chaining: from the end, seeing what it replaced; flags the whole context"
face("reverse", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
  { F.reverse({ a = "x1" }, {}, { "x1 b" }) },
  { F.reverse({ b = "x2" }, { "a", "a" }, { "c", "c" }) },
  { F.reverse({ a = "x1" }, { "x1 b" }, {}) },
}) })
case("caaab", "--show-flags --features=ss01")
case("zaabccz", "--show-flags --features=ss02")
case("baaac", "--show-flags --features=ss03")

group "engine-clusters"
------------------------------------------------------------------------
note "[C2] a deleted glyph: its cluster goes unless it starts the run"
face("delete", { GSUB = F.layout({ { "calt", 0 } }, { { F.multiple { a = {} } } }) })
for _, t in ipairs { "cab", "abc", "aabc", "bca", "a" } do case(t) end
note "[C2] ... in falling clusters the glyph before takes it, with all of its cluster"
for _, t in ipairs { "cab", "abc", "bca", "baac" } do case(t, "--show-flags --direction=rtl") end
case("c acute a b", "--show-flags --direction=rtl")
case("c a b acute", "--show-flags --direction=rtl")
note "[C2] ... and another glyph of its cluster takes its flag"
face("delete-behind", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.multiple { a = { "x1", "x2" } } },
  { F.chain(6, { "c" }, { "x1" }, {}, { { 0, 2 } }) },
  { F.multiple { x1 = {} } },
}) })
case("c a b", nil, "[c=0+530|x2=1+790#1|b=2+520]", "the flag of a deleted glyph stays with its cluster")
note "[C1] joining takes in the skipped glyphs and the whole of the clusters at both ends"
face("join", { GDEF = marks, GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.multiple { c = { "x5", "x6" } } },
  { flag = M, F.ligature { { "a b", "x0" }, { "x6 a", "x1" }, { "b x5", "x2" } } },
}) })
case "zamnbz"
case "zcaz"
case "zbcz"
note "[C3] a glyph whose cluster is lowered loses its flag; the lowest keeps its own"
face("join-flags", { GDEF = marks, GSUB = F.layout({ { "calt", 0, 1 } }, {
  { flag = M, F.context(5, { { "z a", {} }, { "y z", {} } }) },
  { flag = M, F.ligature { { "z a", "x0" } } },
}) })
case "zma"
case "yzma"
note "[C5] what flags: a context its input, a chain from backtrack to lookahead"
face("flag-context", { GSUB = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 }, { "ss04", 3 } }, {
  { F.context(5, { { "b c", {} } }) },
  { F.chain(6, { "a", "b" }, { "c" }, { "d", "e" }, {}) },
  { F.ligature { { "b c", "x1" } } },
  { F.multiple { d = { "x2", "x3" } } },
}) })
for i = 1, 4 do case("zabcdez", "--show-flags --features=ss0" .. i) end
note "[C4] a range is flagged, however long"
face("flag-long", { GDEF = marks, GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.context(5, { { "a b", {} } }) } }) })
case("a" .. ("m"):rep(198) .. "b")
do
  local out = { "[a=0+510" }
  for i = 1, 398 do out[#out + 1] = "m=" .. i .. "@-630,0+0#1" end
  case("a" .. ("m"):rep(398) .. "b", nil, table.concat(out, "|") .. "|b=399+520#1]", "a range of any length is flagged (C4)")
end
