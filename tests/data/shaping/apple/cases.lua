-- The cases. The label in brackets is the rule of apple.md that a case shows.
-- Entries: rearrangement { state, flags }, contextual { state, flags, marked table,
-- current table }, ligature { state, flags, action }, insertion { state, flags,
-- current list, marked list }. Rows list classes 0 end, 1 other, 2 deleted, 3 line
-- end, then the font's own.

---------------------------------------------------------------- choice of tables
group "aat-select"
note "[T2] morx beside GSUB"
local ccmp = F.layout("ccmp", 1, F.single("a", "x3"))
face("select-gsub", { morx = F.morx { plain { a = "x1" } }, GSUB = ccmp })
case("a", "", "[x3=0+710]", "GSUB serves the face (T2)")
note "[T3] GPOS without a Hebrew script: not used for Hebrew, unless morx serves the run"
local far = F.layout("dist", 1, F.adjust({ "bet" }, 7))
face("select-hebrew-gpos", { GPOS = far })
case "alef bet"
face("select-hebrew-gpos-morx", { GPOS = far, morx = F.morx { plain { c = "x1" } } })
case "alef bet"
note "[T7] marks under morx, without and with glyph classes"
face("select-marks", { morx = F.morx { plain { c = "x1" } } })
case "a acute"
case "alef hiriq"
face("select-marks-gdef", { morx = F.morx { plain { c = "x1" } }, GDEF = F.gdef { a = 1, acute = 3, hiriq = 3, alef = 1 } })
case "a acute"
case "alef hiriq"

note "[T7] letters that GDEF calls marks: they lose their advance in a script without a shaper of its own only"
face("select-marks-class", { morx = F.morx { plain { c = "x1" } }, GDEF = F.gdef { a = 1, b = 3, alef = 1, bet = 3 } })
case "ab"
case "alef bet"
local gpos = F.layout("dist", 1, F.adjust({ "b" }, 7))
face("select-marks-class-gpos", { morx = F.morx { plain { c = "x1" } }, GPOS = gpos, GDEF = F.gdef { a = 1, b = 3, alef = 1, bet = 3 } })
case "ab"
case "alef bet"

---------------------------------------------------------------- settings
group "aat-settings"
local ON = 0xFFFFFFFF
local settings = F.morx {
  default = 1,
  features = {
    { 1, 2, 1, ON }, { 1, 3, 0, ~1 }, { 37, 0, 0, ~6 }, { 37, 1, 2, ~6 }, { 37, 2, 4, ~6 },
    { 17, 1, 8, ~0x18 }, { 17, 2, 0x10, ~0x18 }, { 0, 1, 0, 0 },
  },
  with(plain { a = "x1" }, { flags = 1 }), with(plain { b = "x2" }, { flags = 2 }),
  with(plain { b = "x3" }, { flags = 4 }), with(plain { c = "x4" }, { flags = 8 }),
  with(plain { c = "x5" }, { flags = 0x10 }),
}
local feat = F.feat { { 1, 0, { 2 } }, { 17, 0x8000, { 0, 1, 2 } }, { 37, 0x8000, { 0, 1, 2 } } }
face("settings", { morx = settings, feat = feat })
note "[F7] without a caller's features only the default flags count"
case "abc"
note "[F9] several chains: each has its own flags, and all run in order"
face("settings-chains", {
  feat = feat,
  morx = F.morx { chains = {
    { default = 1, features = { { 37, 1, 0, 0 } }, plain { a = "b" } },
    { default = 1, plain { b = "x1" } },
  } },
})
case "ab"
group "aat-language"
local function language(records, tags, more)
  local t = { default = 0, features = {} }
  local names = { "a", "b", "c", "d", "e", "f" }
  for i, r in ipairs(records) do
    t.features[i] = { 39, r, 1 << (i - 1), ON }
    t[i] = with(plain { [names[i]] = "x" .. i }, { flags = 1 << (i - 1) })
  end
  local tables = { morx = F.morx(t), ltag = tags and F.ltag(tags) }
  for k, v in pairs(more or {}) do tables[k] = v end
  return tables
end
note "[G1] language records follow the run's language, without feat"
face("language", language({ 1, 2, 3, 0 }, { "tr", "EN_us", "zh-hant" }))
case("abcd", "--language=tr")
case("abcd", "--language=tr-CY")
case("abcd", "--language=trv")
case("abcd", "--language=en-US")
case("abcd", "--language=en-us-posix")
case("abcd", "--language=en")
case("abcd", "--language=zh-Hant-TW")
case("abcd", "--language=zh")
face("language-long", language({ 1 }, { ("s"):rep(70) }))
case("a", "--language=" .. ("s"):rep(70), "[x1=0+690]", "a tag of any length is compared whole (G1)")
case("a", "--language=" .. ("s"):rep(69))
note "[G2] a record past the list or with an empty tag does not hold for a run with a language"
face("language-past", language({ 2, 3 }, { "tr", "" }))
case("ab", "--language=tr")
face("language-none", language({ 1 }, nil))
case("ab", "--language=tr")
note "[G3] the record for vertical forms holds in a vertical run"
face("vertical-forms", { morx = F.morx {
  default = 0, features = { { 4, 0, 1, ON }, { 4, 1, 2, ON } },
  with(plain { a = "x1" }, { flags = 1, coverage = ALL }), with(plain { b = "x2" }, { flags = 2, coverage = ALL }),
} })
case "ab"
case("ab", "--direction=ttb", "[x1=0@-345,-845+0,-1000|b=1@-260,-760+0,-1000]", "vertical forms are on by themselves (G3)")

---------------------------------------------------------------- directions
group "aat-direction"
note "[R1] vertical bit, and the bit for both axes"
face("coverage-axis", { morx = F.morx {
  plain { a = "x1" }, with(plain { b = "x2" }, { coverage = VERTICAL }),
  with(plain { c = "x3" }, { coverage = ALL }), with(plain { d = "x4" }, { coverage = VERTICAL | ALL }),
} })
case "abcd"
case("abcd", "--direction=ttb")
case("abcd", "--direction=btt")
note "[R2] the four orders: the first letter marks, the second replaces the marked"
local order = {
  n = 6, class = { a = 4, b = 5, alef = 4, bet = 5 },
  states = { { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, 0, 0, NONE } },
}
for _, c in ipairs { { "layout", 0 }, { "layout-back", BACK }, { "logical", LOGICAL }, { "logical-back", LOGICAL | BACK } } do
  face("direction-" .. c[1], { morx = F.morx {
    with(contextual(order, { { a = "x1", alef = "x1" } }), { coverage = c[2] }),
  } })
  case("ab", FLAGS)
  case("ba", FLAGS)
  case("alef bet", FLAGS)
  case("bet alef", FLAGS)
end

---------------------------------------------------------------- state machines
group "aat-state"
note "[S1] the end of the text is one more step, whose action works on the last glyph; it needs a listed glyph in the run"
local all = { a = "x1", b = "x2", c = "x3", d = "x4" }
local ends = {
  n = 5, class = { a = 4 },
  states = { { 2, 0, 0, 0, 1 }, { 2, 0, 0, 0, 1 }, { 2, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, 0, NONE, 0 } },
}
face("state-end", { morx = F.morx { contextual(ends, { all }) } })
case("c", FLAGS)
case("a", FLAGS)
case("ac", FLAGS)
case("ca", FLAGS)
note "[R4] an action on glyphs the class table does not list needs a listed glyph too"
face("state-other", { morx = F.morx { contextual({
  n = 5, class = { a = 4 },
  states = { { 0, 1, 0, 0, 2 }, { 0, 1, 0, 0, 2 }, { 0, 1, 0, 0, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0 }, { 2, 0, NONE, NONE } },
}, { all }) } })
case("bc", FLAGS)
case("bca", FLAGS, "[x2=0+700|x3=1+710#1|a=2+510#1]", "a piece without the listed glyph skips the subtable (U5)")
note "[R4] a listed glyph that does nothing in the start state does not start the subtable"
face("state-idle", { morx = F.morx { contextual({
  n = 6, class = { a = 4, b = 5 },
  states = { { 0, 1, 0, 0, 0, 2 }, { 0, 1, 0, 0, 0, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0 }, { 0, 0x8000, NONE, NONE } },
}, { all }) } })
case "ac"
case "bc"
note "[R5] no glyph of the run acts in any reachable state: the subtable does not run, and flags nothing"
local leaves = {
  n = 6, class = { a = 4, b = 5 },
  states = { { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 0 }, { 0, 3, 0, 0, 1, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, 0, NONE, 0 }, { 2, 0, NONE, NONE } },
}
face("state-leaves", { morx = F.morx { contextual(leaves, { all }) } })
case("ac", FLAGS)
case("acc", FLAGS)
case("acb", FLAGS)
case("accab", FLAGS)
note "[R6] only the glyphs that the run holds count, however many"
face("state-replaced", { morx = F.morx { plain { a = "x5" }, contextual({
  n = 5, class = { a = 4 },
  states = { { 0, 1, 0, 0, 2 }, { 0, 1, 0, 0, 2 }, { 0, 1, 0, 0, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0 }, { 2, 0, NONE, NONE } },
}, { { c = "x3" } }) } })
case "acc"
case("accc", "", "[x5=0+730|c=1+530|c=2+530|c=3+530]", "a glyph that is replaced starts nothing (R6)")
note "[S2] the text starts in state 0; state 1 and the line-end class are not used"
face("state-line", { morx = F.morx { contextual({
  n = 5, class = { a = 4 },
  states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 2 }, { 0, 0, 0, 3, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0, NONE, 0 }, { 0, 0, NONE, 1 }, { 0, 0, NONE, 1 } },
}, { all, { a = "x5", x1 = "x6" } }) } })
case "aa"
note "[S3] a glyph that is not advanced over is classified again after its replacement"
face("state-stay", { morx = F.morx { contextual({
  n = 7, class = { a = 4, b = 5, c = 6 },
  states = { { 0, 0, 0, 0, 1, 1, 1 }, { 0, 0, 0, 0, 1, 1, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0x4000, NONE, 0 } },
}, { { a = "b", b = "c", c = "x1" } }) } })
case("ac", FLAGS)
note "[S4] a step that stays forever ends when the budget is spent: the subtable goes on over the rest, no later one runs"
face("state-loop", { morx = F.morx { contextual({
  n = 6, class = { a = 4, b = 5 },
  states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0x4000, NONE, NONE }, { 0, 0, NONE, 0 } },
}, { all }), plain { d = "x4" }, contextual(ends, { all }) } })
case "bbaabd"
case "bbbbd"
note "[S5] deleted glyphs stay in the run, as class 2, until the metamorphosis ends"
local after = {
  n = 6, class = { a = 4, c = 5 },
  states = { { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 0 }, { 0, 0, 2, 0, 1, 0 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, 0, 0, NONE } },
}
face("state-deleted", { morx = F.morx { plain { b = NONE }, contextual(after, { all }) } })
case("abc", FLAGS)
case("ac", FLAGS)
note "[S6] a class of nClasses or more is class 1; so is a listed class 0 or 1"
face("state-classes", { morx = F.morx { contextual({
  n = 5, class = { a = 4, b = 9, c = 5 },
  states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 }, { 0, 2, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0, NONE, NONE }, { 0, 0, NONE, 0 } },
}, { all }) } })
case "ab"
case "ac"
case "ad"
note "[U1] a machine that only passes through states flags what a restart would lose"
face("state-unsafe", { morx = F.morx { contextual({
  n = 7, class = { a = 4, b = 5, d = 6 },
  states = {
    { 0, 0, 0, 0, 1, 0, 3 }, { 0, 0, 0, 0, 1, 0, 3 }, { 0, 0, 0, 0, 1, 2, 3 }, { 4, 3, 0, 0, 1, 0, 3 },
  },
  entries = {
    { 0, 0, NONE, NONE }, { 2, 0, NONE, NONE }, { 0, 0, NONE, 0 }, { 3, 0, NONE, NONE }, { 0, 0, NONE, 0 },
  },
}, { all }) } })
case("ab", FLAGS)
case("cab", FLAGS)
case("acb", FLAGS)
case("aab", FLAGS)
case("abb", FLAGS)
case("dcc", FLAGS)
case("adc", FLAGS)
note "[U2] what an insertion subtable has added keeps no later step from flagging"
face("state-unsafe-longer", { morx = F.morx { insertion({
  n = 6, class = { a = 4, b = 5 }, states = { { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, 0x0800 | 2 << 5, 0, NONE } },
}, { "x1", "x2" }) } })
case("ababab", FLAGS, "[a=0+510|x1=1+690#1|x2=1+700#1|b=1+520#1|a=2+510|x1=3+690#1|x2=3+700#1|b=3+520#1|a=4+510|x1=5+690#1|x2=5+700#1|b=5+520#1]",
  "a step behind an insertion is flagged like others (U2)")
note "[S7] class tables of every lookup format"
for _, f in ipairs { 0, 2, 4, 8, 10 } do
  face("state-format-" .. f, { morx = F.morx { contextual(with({
    n = 6, class = { a = 4, b = 5 }, states = leaves.states, entries = leaves.entries,
  }, { format = f }), { { b = "x2" } }) } })
  case "abcb"
end

---------------------------------------------------------------- rearrangement
group "aat-rearrange"
local marks = {
  n = 9, class = { a = 4, b = 5, c = 6, d = 7, e = 8 },
  states = {},
  entries = { { 0, 0 }, { 0, 0x8000 }, { 0, 0x2001 }, { 0, 0x200F }, { 0, 0x0003 } },
}
for i = 1, 2 do marks.states[i] = { 0, 0, 0, 0, 1, 0, 2, 3, 4 } end
note "[MR1, U4] a marks the first, c the last with Ax → xA, d the last with ABxCD → DCxBA, e acts with AxD → DxA"
face("rearrange", { morx = F.morx { rearrange(marks) } })
case("abbc", FLAGS)
case("ac", FLAGS)
case("abbd", FLAGS)
note "[MR2] fewer glyphs than the verb moves: nothing moves, the flags stay; without a first glyph, the run's first"
case("abd", FLAGS)
case("bbd", FLAGS)
case("bbc", FLAGS)
note "[MR3] the marks survive an action"
case("abcbe", FLAGS)
case("abcbce", FLAGS)
note "[MR4] a range of any length is rearranged"
case("a" .. ("b"):rep(48) .. "c", "--no-positions")
case("a" .. ("b"):rep(98) .. "c", "--no-positions", "[" .. ("b=0|"):rep(98) .. "c=0|a=0]", "the range has no limit (MR4)")
note "[MR5] a mark set after the last glyph: nothing moves"
case("bcae", FLAGS)
note "[MR6] right to left"
face("rearrange-rtl", { morx = F.morx { rearrange({
  n = 6, class = { alef = 4, gimel = 5 }, states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0 }, { 0, 0x8000 }, { 0, 0x2001 } },
}) } })
case("alef bet gimel dalet", FLAGS)
case("gimel bet alef dalet", FLAGS)
note "[MR7] an action at the end of the text"
face("rearrange-end", { morx = F.morx { rearrange({
  n = 6, class = { a = 4, b = 5 },
  states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 }, { 3, 0, 0, 0, 0, 2 } },
  entries = { { 0, 0 }, { 2, 0x8000 }, { 2, 0x2000 }, { 0, 0x0003 } },
}) } })
case("abb", FLAGS)
case("abbc", FLAGS)
note "[S1] an entry at the end of the text that marks the last glyph marks the run's last"
face("rearrange-end-mark", { morx = F.morx { rearrange({
  n = 5, class = { a = 4 },
  states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 }, { 2, 0, 0, 0, 0 } },
  entries = { { 2, 0 }, { 2, 0x8000 }, { 0, 0x2001 } },
}) } })
case("abb", FLAGS)

---------------------------------------------------------------- contextual substitution
group "aat-contextual"
note "[MC1] without a mark, the first glyph in processing order is the marked one"
local unmarked = {
  n = 5, class = { b = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0, 0, NONE } },
}
face("contextual-unmarked", { morx = F.morx { contextual(unmarked, { all }) } })
case("acb", FLAGS)
case("b", FLAGS)
case("bab", FLAGS, "[x2=0+700|a=1+510#1|b=2+520#1]", "a piece marks a first glyph of its own (MC7)")
face("contextual-unmarked-back", { morx = F.morx { with(contextual(unmarked, { all }), { coverage = BACK }) } })
case("bca", FLAGS)
note "[MC2] at the end of the text, an action without a mark does nothing"
local function ending(flag)
  return {
    n = 5, class = { a = 4 },
    states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 }, { 2, 0, 0, 0, 1 } },
    entries = { { 0, 0, NONE, NONE }, { 2, flag, NONE, NONE }, { 0, 0, 0, 0 } },
  }
end
face("contextual-end-unmarked", { morx = F.morx { contextual(ending(0), { all }) } })
case("ba", FLAGS)
face("contextual-end-marked", { morx = F.morx { contextual(ending(0x8000), { all }) } })
case("ba", FLAGS)
note "[MC3] marked and current glyph the same: the second replacement sees the first"
face("contextual-same", { morx = F.morx { contextual({
  n = 5, class = { a = 4 },
  states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0xC000, NONE, NONE }, { 0, 0, 0, 1 } },
}, { { a = "b" }, { a = "x1", b = "x2" } }) } })
case "a"
note "[C2] a mark ends with its subtable: the next one starts at the first glyph again"
face("contextual-two", { morx = F.morx { contextual({
  n = 5, class = { a = 4 },
  states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0x8000, NONE, NONE } },
}, { all }), contextual(unmarked, { all }) } })
case("cab", FLAGS)
case("abcab", FLAGS, "[x1=0+690|b=1+520#1|c=2+530#1|a=3+510#1|b=4+520#1]", "a piece marks a first glyph of its own (MC7)")
note "[MC4, MC7] the entry's own mark is set after its replacements; the range from the marked glyph is flagged"
face("contextual-mark-after", { morx = F.morx { contextual({
  n = 6, class = { a = 4, b = 5 },
  states = { { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 2, 0 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 2, 0x8000, 0, NONE } },
}, { { a = "x1" } }) } })
case("aaca", FLAGS)
case("aaa", FLAGS)
note "[MC5] a table of format 10 replaces nothing"
face("contextual-format-10", { morx = F.morx { contextual(leaves, { lookup(10, { b = "x1" }) }) } })
case "ab"
note "[MC6] a replacement by 0xFFFF deletes; the flags of the marked replacement span the pair"
face("contextual-delete", { morx = F.morx { contextual(order, { { a = NONE } }) } })
case("ab", FLAGS)
case("cab", FLAGS)
case("cabd", FLAGS)

note "[X3] a table number past the list replaces nothing, and the good subtable after it counts"
face("contextual-range", { morx = F.morx { contextual({
  n = 6, class = { a = 4, b = 5 }, states = { { 0, 0, 0, 0, 1, 0 }, { 0, 0, 0, 0, 1, 0 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0x4000 } },
}, { all }), plain { a = "x2" } } })
case("ab", "", "[x2=0+700|b=1+520]", "a table that is not there replaces nothing (X3)")

---------------------------------------------------------------- ligatures
group "aat-ligature"
-- b ends a + b → x1; c ends whatever is on top + c → x2 (x1 + c → x3).
local comps = { 0, 0, 1, 1, 2 } -- 0: b, 1: a, 2: c, 3: a or b under c, 4: x1 under c
face("ligature", { morx = F.morx { ligature({
  n = 7, class = { a = 4, b = 5, c = 6 }, states = { { 0, 0, 0, 0, 1, 2, 3 }, { 0, 0, 0, 0, 1, 2, 3 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 }, { 0, 0xA000, 2 } },
}, {
  component("b", 0), component("a", 1, LAST),
  component("c", 2), component("x1", 4, LAST),
}, comps, { "x1", "x2", "x3", "x4" }) } })
note "[ML1] components merge into the first one's place and cluster; glyphs between them stay"
case("ab", FLAGS)
case("adb", FLAGS)
case("dabd", FLAGS)
note "[ML2] the ligature stays on the stack, as a component of the next"
case("abc", FLAGS)
case("abdc", FLAGS)
note "[ML3] a list longer than the stack does nothing and empties the stack"
case("db", FLAGS)
case("dbab", FLAGS)
note "[ML4] pushes under a ligature stay, for a later and longer list"
face("ligature-under", { morx = F.morx { ligature({
  n = 7, class = { a = 4, b = 5, c = 6 }, states = { { 0, 0, 0, 0, 1, 2, 3 }, { 0, 0, 0, 0, 1, 2, 3 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 }, { 0, 0xA000, 2 } },
}, {
  component("b", 0), component("a", 1, LAST),
  component("c", 2), component("x1", 1), component("a", 0, LAST),
}, { 0, 0, 1 }, { "x1", "x2" }) } })
case("aab", FLAGS)
case("aabc", FLAGS)
case("aabac", FLAGS)
note "[ML5] two stores in a list: the sum runs on from the first to the second, which deletes the first's ligature"
face("ligature-sum", { morx = F.morx { ligature({
  n = 6, class = { a = 4, b = 5 }, states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 } },
}, { component("b", 0, STORE), component("a", 1, LAST) }, { 1, 1 }, { "x1", "x2", "x3" }) } })
case("ab", FLAGS)
case("adb", FLAGS)
note "[ML6] one glyph pushed twice in a row is one component"
face("ligature-twice", { morx = F.morx { ligature({
  n = 6, class = { a = 4, b = 5 },
  states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 3, 2 } },
  entries = { { 0, 0, 0 }, { 2, 0xC000, 0 }, { 0, 0xA000, 0 }, { 0, 0x8000, 0 } },
}, { component("b", 0), component("a", 1, LAST) }, { 0, 0 }, { "x1" }) } })
case("ab", FLAGS)
case("aab", FLAGS)
note "[ML7] an action at the end of the text does nothing"
face("ligature-end", { morx = F.morx { ligature({
  n = 6, class = { a = 4, b = 5 }, states = { { 2, 0, 0, 0, 1, 1 }, { 2, 0, 0, 0, 1, 1 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0x2000, 0 } },
}, { component("b", 0), component("a", 1, LAST) }, { 0, 0 }, { "x1" }) } })
case("ab", FLAGS)
note "[ML8] lists of 50 and of 100 components"
local function long(n)
  local a = {}
  for i = 1, n - 1 do a[i] = component("a", 0) end
  a[n] = component("a", 0, LAST)
  return { morx = F.morx { ligature({
    n = 6, class = { a = 4, b = 5 }, states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
    entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0x2000, 0 } },
  }, a, { 0 }, { "x1" }) } }
end
face("ligature-50", long(50))
case(("a"):rep(51) .. "b", "--no-positions")
face("ligature-100", long(100))
case(("a"):rep(101) .. "b", "--no-positions", "[a=0|x1=1|b=101]", "the stack holds every push (ML8)")
note "[ML9] a component or a ligature outside the table ends the list; what it had stored stays"
face("ligature-range", { morx = F.morx { ligature({
  n = 7, class = { a = 4, b = 5, c = 6 }, states = { { 0, 0, 0, 0, 1, 2, 3 }, { 0, 0, 0, 0, 1, 2, 3 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 }, { 0, 0xA000, 2 } },
}, {
  component("b", 0, STORE), component("a", 0x100000, LAST),
  component("c", 1, STORE), component("a", 0, LAST),
}, { 0, 0x4000 }, { "x1" }) } })
case("ab", FLAGS)
case("ac", FLAGS)
note "[ML10] right to left, and processing from the end"
local rtl = {
  n = 6, class = { alef = 4, bet = 5, a = 4, b = 5 }, states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 } },
}
local pairlig = ligature(rtl, { component("bet", 0), component("alef", 1, LAST) }, { 0, 0 }, { "x1" })
face("ligature-rtl", { morx = F.morx { with(pairlig, { coverage = LOGICAL }) } })
case("alef gimel bet dalet", FLAGS)
face("ligature-rtl-layout", { morx = F.morx { with(ligature(rtl, { component("bet", 0), component("alef", 1, LAST) }, { 0, 0 }, { "x1" }), { coverage = 0 }) } })
case("bet gimel alef dalet", FLAGS)
note "[ML11] marks on a ligature: no component is remembered; the marks are placed on the whole ligature"
face("ligature-marks", { morx = F.morx { with(ligature(rtl, { component("bet", 0), component("alef", 1, LAST) }, { 0, 0 }, { "x1" }), { coverage = LOGICAL }) } })
case("alef hiriq bet hiriq")
case("alef bet hiriq")

---------------------------------------------------------------- noncontextual substitution
group "aat-plain"
note "[MN1] every lookup format; an unlisted glyph stays, 0xFFFF deletes"
for _, f in ipairs { 0, 2, 4, 6, 8, 10 } do
  local map = { b = "x1", c = "x2" }
  if f == 0 then for i = 0, F.count - 1 do map[i] = i end map[G.b], map[G.c], map.b, map.c = G.x1, G.x2 end
  face("plain-format-" .. f, { morx = F.morx { plain(map, f) } })
  case "abcd"
end
note "[S8] a value of 0 is glyph 0: a noncontextual and a contextual subtable, a ligature, a list to insert"
face("plain-zero", { morx = F.morx { plain { b = 0 } } })
case("abc", FLAGS)
face("plain-zero-contextual", { morx = F.morx { contextual(leaves, { { b = 0 } }) } })
case("ab", FLAGS)
face("plain-zero-ligature", { morx = F.morx { ligature({
  n = 6, class = { a = 4, b = 5 }, states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 } },
}, { component("b", 0), component("a", 1, LAST) }, { 0, 0 }, { 0 }) } })
case("ab", FLAGS)
face("plain-zero-insertion", { morx = F.morx { insertion({
  n = 5, class = { a = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0x0020, 0, NONE } },
}, { 0 }) } })
case("ab", FLAGS)
note "[C1] with glyph classes in GDEF the new glyph's class counts, here a mark; without them the old one's"
face("plain-class", { morx = F.morx { plain { a = "x1", acute = "x2" } }, GDEF = F.gdef { a = 1, b = 1, acute = 3, x1 = 3, x2 = 1 } })
case "ba"
face("plain-class-none", { morx = F.morx { plain { a = "x1", acute = "x2" } } })
case "ba"
case "b acute"
note "[D1] where the cluster of a deleted glyph goes"
face("plain-delete", { morx = F.morx { plain { b = NONE, bet = NONE } } })
case("abc", FLAGS)
case("bac", FLAGS)
case("bbac", FLAGS)
case("ab", FLAGS)
case("b", FLAGS)
case("bb", FLAGS)
case("alef bet gimel", FLAGS, "[gimel=1+770|alef=0+750]",
  "a glyph that `morx` deleted belongs to no group of marks, and flags none")
case("bet alef gimel", FLAGS)
case("alef gimel bet", FLAGS)
note "[D1] with GPOS in use the glyphs leave before positioning, in the text's order"
face("plain-delete-gpos", { morx = F.morx { plain { b = NONE, bet = NONE } }, GPOS = F.layout("dist", 1, F.adjust({ "c" }, 7)) })
case("abc", FLAGS)
case("bac", FLAGS)
case("alef bet gimel", FLAGS)
case("bet alef gimel", FLAGS)
note "[D2] without GPOS in use the glyphs leave after positioning: a deleted glyph parts the pair for kern"
local ackern = F.kern { { 0, F.pairs { { "a", "c", 30 } } } }
face("plain-delete-kern", { morx = F.morx { plain { b = NONE } }, kern = ackern })
case("abc", FLAGS)
face("plain-delete-gpos-kern", { morx = F.morx { plain { b = NONE } }, GPOS = F.layout("dist", 1, F.adjust({ "c" }, 7)), kern = ackern })
case("abc", FLAGS)
note "[D2] a deleted place is still a mark or hidden when its character was: kern goes past it. With glyph classes a deleted mark is no mark"
local gone = { plain { acute = NONE, zwj = NONE, b = NONE } }
face("plain-delete-kern-marks", { morx = F.morx(gone), kern = ackern })
case("a acute c", FLAGS)
case("a zwj c", FLAGS)
face("plain-delete-kern-classes", { morx = F.morx(gone), kern = ackern, GDEF = F.gdef { a = 1, b = 1, c = 1, acute = 3 } })
case("a acute c", FLAGS)
case("a zwj c", FLAGS)
note "[D2] marks are placed by outlines when the deleted glyphs have left"
face("plain-delete-seat", { morx = F.morx { plain { b = NONE, hiriq = NONE } } })
case("ab acute", FLAGS)
case("a acute", FLAGS)
case("b acute", FLAGS)
case("a hiriq acute", FLAGS)
note "[D3] a deleted place stays deleted, whatever a later subtable writes there or copies from there"
face("plain-delete-revive", { morx = F.morx { plain { a = NONE }, contextual({
  n = 5, class = { b = 4 }, states = { { 0, 0, 1, 0, 2 }, { 0, 0, 1, 0, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0x8000, NONE, NONE }, { 0, 0, NONE, 0 } },
}, { { b = "x2" } }), insertion({
  n = 4, class = { x2 = 1 }, states = { { 0, 0, 1, 0 }, { 0, 0, 1, 0 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 1 << 5, 0, NONE } },
}, { "x1" }) } })
case("cab", FLAGS)
note "[D3] the same for a ligature whose first component was deleted"
face("plain-delete-ligature", { morx = F.morx { plain { a = NONE }, ligature({
  n = 5, class = { b = 4 }, states = { { 0, 0, 1, 0, 2 }, { 0, 0, 1, 0, 2 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 } },
}, { component("b", 0), (1 - 0xFFFF) & 0x3FFFFFFF | LAST }, { 0, 0 }, { "x1" }) } })
case("cab", FLAGS)
note "[D4] a default ignorable stays hidden when morx replaces it, and so does what is inserted beside it"
face("plain-ignorable", { morx = F.morx { plain { zwj = "x1" } } })
case("a zwj b", FLAGS)
face("plain-ignorable-insert", { morx = F.morx { insertion({
  n = 5, class = { zwj = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 1 << 5, 0, NONE } },
}, { "x1" }) } })
case("a zwj b", FLAGS)
note "[D4] a ligature hides or shows with its first component"
face("plain-ignorable-ligature", { morx = F.morx { ligature({
  n = 6, class = { a = 4, zwj = 5 }, states = { { 0, 0, 0, 0, 1, 2 }, { 0, 0, 0, 0, 1, 2 } },
  entries = { { 0, 0, 0 }, { 0, 0x8000, 0 }, { 0, 0xA000, 0 } },
}, { component("zwj", 0), component("a", 1, LAST) }, { 0, 0 }, { "x1" }) } })
case("a zwj b", FLAGS)

---------------------------------------------------------------- insertion
group "aat-insertion"
local AFTER, BEFORE = 0, 0x0800
local function inserting(flag, current, marked)
  return {
    n = 7, class = { a = 4, b = 5, x1 = 6 },
    states = { { 0, 0, 0, 0, 1, 0, 0 }, { 0, 0, 0, 0, 1, 0, 0 }, { 0, 3, 0, 0, 1, 2, 3 } },
    entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, flag, current, marked }, { 2, 0, NONE, NONE } },
  }
end
note "[MI1] after and before the current glyph; the new glyphs take its cluster"
face("insert-after", { morx = F.morx { insertion(inserting(2 << 5, 0, NONE), { "x1", "x2" }) } })
case("abc", FLAGS)
face("insert-before", { morx = F.morx { insertion(inserting(BEFORE | 2 << 5, 0, NONE), { "x1", "x2" }) } })
case("abc", FLAGS)
note "[MI2] after and before the marked glyph"
face("insert-marked-after", { morx = F.morx { insertion(inserting(2, NONE, 0), { "x1", "x2" }) } })
case("adbc", FLAGS)
face("insert-marked-before", { morx = F.morx { insertion(inserting(0x0400 | 2, NONE, 0), { "x1", "x2" }) } })
case("adbc", FLAGS)
note "[MI3] both lists: marked first"
face("insert-both", { morx = F.morx { insertion(inserting(0x0400 | BEFORE | 1 << 5 | 1, 0, 1), { "x1", "x2" }) } })
case("adbc", FLAGS)
note "[MI4] an index with a count of 0 inserts nothing, but flags from the marked to the current glyph"
face("insert-none", { morx = F.morx { insertion(inserting(1 << 5, NONE, 0), { "x1", "x2" }) } })
case("adbc", FLAGS)
note "[MI5] staying: after inserting before, the first new glyph is next; after inserting after, the same glyph"
local function staying(flag)
  return {
    n = 8, class = { a = 4, b = 5, x1 = 6, x2 = 7 },
    states = {
      { 0, 0, 0, 0, 0, 1, 0, 0 }, { 0, 0, 0, 0, 0, 1, 0, 0 }, { 0, 0, 0, 0, 0, 2, 3, 0 },
    },
    entries = {
      { 0, 0, NONE, NONE }, { 2, 0x4000 | flag | 1 << 5, 0, NONE }, { 0, BEFORE | 1 << 5, 1, NONE },
      { 2, BEFORE | 1 << 5, 2, NONE },
    },
  }
end
face("insert-stay-before", { morx = F.morx { insertion(staying(BEFORE), { "x1", "x3", "x4" }) } })
case("abc", FLAGS)
face("insert-stay-after", { morx = F.morx { insertion(staying(AFTER), { "x1", "x3", "x4" }) } })
case("abc", FLAGS)
note "[MI6] at the end of the text the new glyphs follow the last glyph and take its cluster"
local function final(flag, current, marked)
  return {
    n = 5, class = { a = 4 },
    states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 }, { 2, 3, 0, 0, 1 } },
    entries = { { 0, 0, NONE, NONE }, { 2, 0x8000, NONE, NONE }, { 0, flag, current, marked }, { 2, 0, NONE, NONE } },
  }
end
face("insert-end", { morx = F.morx { insertion(final(1 << 5, 0, NONE), { "x1", "x2" }) } })
case("ab", FLAGS)
face("insert-end-before", { morx = F.morx { insertion(final(BEFORE | 1 << 5, 0, NONE), { "x1", "x2" }) } })
case("ab", FLAGS)
face("insert-end-marked", { morx = F.morx { insertion(final(0x0400 | 1, NONE, 0), { "x1", "x2" }) } })
case("bab", FLAGS)
note "[MI7] without a mark the first glyph is the marked one"
local bare = {
  n = 5, class = { b = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0x0401, NONE, 0 } },
}
face("insert-unmarked", { morx = F.morx { insertion(bare, { "x1" }) } })
case("acb", FLAGS)
note "[MI8] a list that reaches past the end of morx inserts nothing"
face("insert-range", { morx = F.morx { insertion(inserting(31 << 5, 0x4000, NONE), { "x1", "x2" }) } })
case("ab", FLAGS)
note "[MI9] marked insertion and set-mark in one entry: the mark is where the glyph was before the insertion"
face("insert-mark-moves", { morx = F.morx { insertion({
  n = 7, class = { a = 4, b = 5, c = 6 },
  states = { { 0, 0, 0, 0, 1, 2, 3 }, { 0, 0, 0, 0, 1, 2, 3 } },
  entries = {
    { 0, 0, NONE, NONE }, { 0, 0x8000, NONE, NONE }, { 0, 0x8401, NONE, 0 }, { 0, 0x0401, NONE, 1 },
  },
}, { "x1", "x2" }) } })
case("abc", FLAGS)
case("adbdc", FLAGS)
note "[MI10] the marked glyph is the current one and the list goes after it: the last new glyph becomes current"
face("insert-mark-current", { morx = F.morx { insertion({
  n = 5, class = { a = 4 },
  states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 2 } },
  entries = { { 0, 0, NONE, NONE }, { 2, 0xC000, NONE, NONE }, { 0, BEFORE | 1 << 5 | 2, 2, 0 } },
}, { "x1", "x2", "x3" }) } })
case("ab", FLAGS)
note "[MI11] 0xFFFF in a list deletes the glyph beside which it is inserted, and the rest of the list"
face("insert-deleted", { morx = F.morx { insertion(inserting(BEFORE | 2 << 5, 0, NONE), { NONE, "x2" }) } })
case("abc", FLAGS)
note "[MI12] right to left"
face("insert-rtl", { morx = F.morx { with(insertion({
  n = 5, class = { bet = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 2 << 5, 0, NONE } },
}, { "x1", "x2" }), { coverage = LOGICAL }) } })
case("alef bet gimel", FLAGS)
face("insert-rtl-layout", { morx = F.morx { insertion({
  n = 5, class = { bet = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 2 << 5, 0, NONE } },
}, { "x1", "x2" }) } })
case("alef bet gimel", FLAGS)
note "[MI8] a list that ends in morx, but behind its own subtable, is read on from there"
face("insert-past", { morx = F.morx { insertion({
  n = 5, class = { a = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 3 << 5, 0, NONE } },
}, { "x1", "x2" }), plain { c = "x3" } } })
case "ab"
note "[MI13] a glyph inserted beside a mark is a mark too, and is placed as one"
face("insert-mark", { morx = F.morx { insertion({
  n = 5, class = { acute = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 1 << 5, 0, NONE } },
}, { "x1" }) } })
case("a acute b", FLAGS)

