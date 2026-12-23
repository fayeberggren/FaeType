-- Cases for rules of engine.md whose words leave more than one reading, and for
-- section 12, test 2, of the design. Glyph names are those of ../engine/font.lua.
local M, L = F.IGNORE.mark, F.IGNORE.ligature
local marks = F.gdef { [1] = "a b c d e f g", [2] = "x0 x1 x5 x6", [3] = "m n o p x8" }

group "rules-letters"
------------------------------------------------------------------------
note "[L2] a base with a mark that is a ligature itself: the unbroken row behind that is at home in this mark loses its letter"
face("letters-of-mark", { GDEF = F.gdef { [1] = "a b c x9", [3] = "m n o p x7 x8" }, GSUB = F.layout({ { "calt", 0, 1, 2 } }, {
  { flag = M, F.ligature { { "a b", "x7" } } }, -- a mark that is a ligature of two letters
  { F.ligature { { "c x7", "x9" } } },
  { F.ligature { { "m n", "x8" }, { "o n", "x8" } } }, -- only if both or neither are at home
}) })
case "cambn"
case "camobn"
case "ambn"
note "[L6] a ligature takes a mark of its own: those behind that are at home in the same ligature move to the new one"
face("letters-behind-mark", { GDEF = marks, GSUB = F.layout({ { "calt", 0, 1, 2 } }, {
  { flag = M, F.ligature { { "a b", "x0" } } },
  { F.ligature { { "x0 m", "x1" } } },
  { F.ligature { { "x1 n", "x6" } } }, -- only if n is at home in x1 or nowhere
}) })
case "amnb"
case "abmn"
note "[L6] a glyph stepped over has the number of its letter, whichever ligature gave it"
face("letters-of-another", { GDEF = marks, GSUB = F.layout({ { "calt", 0, 1 } }, {
  { flag = M, F.ligature { { "e f g", "x5" }, { "c c d", "x0" } } },
  { F.context(5, { { "x5", { { 0, 2 } } } }) },
  { flag = L | M, F.ligature { { "x5 b", "x6" } } },
}), GPOS = F.layout({ { "dist", 0 } }, { { flag = L, F.context(7, { { "o m", { { 0, 1 } } } }) }, { F.adjust("o", { y = 100 }) } }) })
for _, t in ipairs { "eofgccmdb", "efogccmdb", "eofgcmcdb", "efogcmcdb", "efogmb", "efgomb" } do case(t) end
note "[L3] a hidden glyph that the rule asks for, but of another letter, is not stepped over: it ends the match"
local function pieces(name, second)
  face(name, { GDEF = F.gdef({ [1] = "a b c d", [2] = "x0 x2", [3] = "m n o p" }, nil, { "o" }), GSUB = F.layout({ { "calt", 0, 1, 2, 3 } }, {
    { flag = M, F.ligature { { "a b", "x0" } } },
    { F.multiple { m = { "n", "o" } } }, -- the letters 2 and 1 of x2
    { flag = M, F.ligature { { "x0 c", "x2" } } },
    { set = 0, { 5, F.join { 3, 2, 1, F.coverage "o", F.coverage(second), 0, 4 } } },
    { F.single { o = "x9" } },
  }) })
end
pieces("letters-hidden-asked", "o zwj")
case "abm zwj mc"
case "abmmc"
pieces("letters-hidden", "o")
case "abm zwj mc"
note "[R4] a null offset is a sequence of nothing: it deletes"
local after = { F.single { b = "x9" } }
local function one(name, ...) face(name, { GSUB = F.layout({ { "calt", 0, 1 } }, { { ... }, after }) }); case "bac" end
one("null-sequence", { 2, F.join { 1, F.coverage "a", 1, false } }, F.multiple { a = { "x1" } })
note "[R3] null alternates, a null set of ligatures and a null ligature: the next one is tried"
one("null-alternates", { 3, F.join { 1, F.coverage "a", 1, false } }, F.alternate { a = { "x1" } })
one("null-ligatures", { 4, F.join { 1, F.coverage "a", 1, false } }, F.ligature { { "a", "x1" } })
one("null-ligature", { 4, F.join { 1, F.coverage "a", 1, F.join { 3, false, F.words { G.x2, 0 }, F.words { G.x1, 1 } } } })
note "[R6] a null coverage covers nothing"
one("null-coverage", { 8, F.join { 1, F.coverage "a", 0, 1, false, 1, G.x1 } }, F.reverse({ a = "x2" }, {}, { "c" }))

group "rules-nested"
------------------------------------------------------------------------
note "[N6, N8] a nested ligature takes b c: the same entry goes on at it, and a later one sees it as the next glyph"
face("nested-ligature", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.context(5, { { "a b", { { 1, 2 } } }, { "x0 d", { { 1, 3 } } }, { "c d", { { 0, 3 } } } }) },
  { F.context(5, { { "a x0", { { 0, 3 } } }, { "a b", { { 0, 4 } } } }) },
  { F.ligature { { "b c", "x0" } } },
  { F.single { a = "x1", c = "x3", d = "x4" } },
  { F.single { a = "x9" } },
}) })
case "abcd"
case "abdcd"
case "ababcd"
note "a nested sequence splits b"
face("nested-sequence", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.context(5, { { "a b", { { 1, 2 } } }, { "x6 c", { { 1, 4 } } }, { "c d", { { 0, 3 } } } }) },
  { F.context(5, { { "x6 x3", { { 0, 3 } } }, { "a x5", { { 0, 3 } } }, { "x6 c", { { 0, 4 } } } }) },
  { F.multiple { b = { "x5", "x6" } } },
  { F.single { a = "x1", c = "x3", x6 = "x7" } },
  { F.single { c = "x9", x6 = "x8" } },
}) })
case "abcd"
case "abab"
note "a nested context replaces d, behind the input of the rule that calls it"
face("nested-context", { GSUB = F.layout({ { "calt", 0, 1 } }, {
  { F.context(5, { { "a b", { { 1, 2 } } }, { "c x4", { { 0, 3 } } }, { "c d", { { 0, 4 } } }, { "x4 a", { { 1, 4 } } } }) },
  { F.context(5, { { "b x3", { { 0, 3 } } }, { "b c", { { 0, 4 } } } }) },
  { F.context(5, { { "b c d", { { 2, 3 } } } }) },
  { F.single { b = "x2", c = "x3", d = "x4" } },
  { F.single { a = "x9", b = "x8", c = "x7" } },
}) })
case "abcda"
case "abdcda"
note "a nested lookup deletes b, or b and then c"
face("nested-delete", { GSUB = F.layout({ { "ss01", 0, 1 }, { "ss02", 4, 1 } }, {
  { F.context(5, { { "a b", { { 1, 2 } } }, { "c d", { { 0, 3 } } } }) },
  { F.ligature { { "a x3", "x0" }, { "a c", "x5" }, { "a d", "x6" } } },
  { F.multiple { b = {}, c = {} } },
  { F.single { c = "x3", d = "x4" } },
  { F.context(5, { { "a b", { { 1, 2 }, { 1, 2 } } }, { "d a", { { 0, 3 } } } }) },
}) })
case("abcd", "--show-flags --features=ss01")
case("ababcd", "--show-flags --features=ss01")
case("abcda", "--show-flags --features=ss02")
case("abda", "--show-flags --features=ss02")
note "[N4, N5] a glyph of the input grows and another one shrinks, in turn"
face("nested-both", { GSUB = F.layout({ { "calt", 0 } }, {
  { F.context(5, { { "a b c", { { 0, 1 }, { 2, 2 }, { 1, 3 }, { 0, 1 }, { 4, 4 }, { 3, 4 }, { 2, 4 } } } }) },
  { F.multiple { a = { "a", "x1", "x2" } } },
  { F.multiple { x2 = {} } },
  { F.multiple { x1 = {} } },
  { F.single { b = "x7", c = "x8", x1 = "x5", x2 = "x6" } },
}) })
case "abc"
case "abcabc"

group "rules-formats"
------------------------------------------------------------------------
local fourth = { F.single { a = "x1", b = "x2", c = "x3", d = "x4", e = "x5" } }
local function rules(name, ...) face(name, { GSUB = F.layout({ { "calt", 0 } }, { { ... }, fourth }) }) end
note "contexts by class: the class of the first glyph chooses the set, class 0 too"
rules("context-classes", { 5, F.join { 2, F.coverage "a b c", F.classes { [1] = "a d", [2] = "b" }, 3,
  F.join { 1, F.words { 2, 1, 1, 1, 1 } }, -- 0 1: the second
  F.join { 2, F.words { 3, 1, 1, 0, 0, 1 }, F.words { 2, 1, 2, 0, 1 } }, -- 1 1 0, 1 2: the first
  F.join { 1, F.words { 1, 1, 0, 1 } } } }) -- 2
for _, t in ipairs { "ca", "ade", "ab", "bb", "add", "da" } do case(t) end
note "chained contexts by glyph, with rules in order"
rules("chain-glyphs", { 6, F.join { 1, F.coverage "b", 1, F.join { 3,
  F.words { 2, G.a, G.d, 1, 0, 0 }, -- d a before: nothing happens
  F.words { 1, G.a, 2, G.c, 1, G.e, 2, 0, 1, 1, 1 }, -- a before, e behind b c
  F.words { 0, 1, 1, G.c, 1, 0, 1 } } } })
for _, t in ipairs { "dabce", "abce", "bce", "abc", "ab", "bd" } do case(t) end
note "chained contexts by class, each side with classes of its own"
rules("chain-classes", { 6, F.join { 2, F.coverage "a b", F.classes { [1] = "c", [2] = "a" }, F.classes { [1] = "a b" }, F.classes { [1] = "d", [2] = "e" }, 2, false,
  F.join { 2, F.words { 1, 1, 1, 1, 1, 1, 0, 1 }, F.words { 2, 2, 0, 2, 1, 2, 2, 0, 1, 1, 1 } } } })
for _, t in ipairs { "cad", "cbd", "bad", "dabaec", "abaec", "ad", "ca" } do case(t) end
note "[N2] rules that count no input, or are null, match the glyph alone and do nothing"
local later = { 5, F.join { 3, 1, 1, F.coverage "b", 0, 1 } }
rules("none-context", { 5, F.join { 1, F.coverage "b", 1, F.join { 2, F.words { 0, 1, 0, 1 }, F.words { 1, 1, 0, 1 } } } }, later)
case "bac"
rules("none-chain", { 6, F.join { 1, F.coverage "b", 1, F.join { 2, F.words { 0, 0, 1, G.c, 1, 0, 1 }, F.words { 0, 1, 0, 1, 0, 1 } } } })
case "ba"
case "bc"
rules("null-rule", { 5, F.join { 1, F.coverage "b", 1, F.join { 1, false } } }, later)
case "bac"
rules("null-chain-rule", { 6, F.join { 1, F.coverage "b", 1, F.join { 1, false } } }, later)
case "bac"
note "a null set, and a class or a glyph past the sets: the next subtable is tried"
rules("null-set", { 5, F.join { 2, F.coverage "b", F.classes { [1] = "b" }, 2, false, false } }, later)
case "bac"
rules("past-class-sets", { 5, F.join { 2, F.coverage "b", F.classes { [5] = "b" }, 2, false, false } }, later)
case "bac"
rules("past-glyph-sets", { 5, F.join { 1, F.coverage "a b", 1, false } }, later)
case "bac"
note "null classes give class 0 to every glyph; a null coverage covers none"
rules("null-classes", { 5, F.join { 2, F.coverage "b", false, 1, F.join { 1, F.words { 2, 1, 0, 0, 1 } } } })
case "bac"
rules("null-chain-classes", { 6, F.join { 2, F.coverage "b", false, false, false, 1, F.join { 2, F.words { 0, 1, 1, 1, 1, 0, 1 }, F.words { 0, 1, 1, 0, 1, 0, 1 } } } })
case "bac"
rules("null-coverages", { 5, F.join { 3, 2, 1, F.coverage "b", false, 0, 1 } }, { 6, F.join { 3, 0, 1, F.coverage "b", 1, false, 1, 0, 1 } })
case "bac"
