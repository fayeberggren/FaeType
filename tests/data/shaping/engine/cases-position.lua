-- As in cases-substitution.lua, letters that GDEF calls marks stand for marks.
local M, B, RTL = F.IGNORE.mark, F.IGNORE.base, F.IGNORE.rtl
local plain = "a b c d e f g h i j k l q r s t u v w x y z x1 x2 x3 x4 x5 x6 x7 x8 x9"
local marks = F.gdef({ [1] = plain, [2] = "x0", [3] = "m n o p" })
local O = { 0, 0, 0 }
local function on(f) return "--show-flags --features=" .. f end

group "engine-values"
------------------------------------------------------------------------
note "[P1] the fields along the line and across it: rightwards, leftwards"
face("adjust", { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 }, { "ss04", 3 }, { "ss05", 4 } }, {
  { F.adjust("a b alf bet", { x = 10, y = 20, w = 40, h = 80 }) },
  { F.device("a", 100, 1) },
  { { 1, F.join { 1, F.coverage "a", 0x8004, 60 } } },
  { F.adjust("a", { w = 5 }), F.adjust("a b", { w = 50 }) },
  { { 1, F.join { 2, F.coverage "a b", 4, 1, 70 } } },
}) })
case("ab", on "ss01")
case("alf bet", on "ss01")
note "[P2] a device table counts only when the caller gives a size in pixels"
case("a", on "ss02")
case("a", on "ss02" .. " --font-ppem=10")
case("a", on "ss02" .. " --font-ppem=40")
note "[P1] the upper byte of a value format is ignored"
case("a", on "ss03")
note "[P1] the first subtable that covers the glyph is the only one"
case("ab", on "ss04")
note "[P1] a list of values shorter than the coverage leaves the rest"
case("ab", on "ss05")

note "[P2] a size of 0 is none, also for a device table that begins at 0: nothing moves, and no pair is flagged for it"
do
  local device = F.words { 0, 5, 3, 0x0101, 0x0101, 0x0101 }
  local cover = F.coverage "a"
  face("device-from-0", { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
    { { 1, F.join { 1, cover, 0x44, 0, device } } },
    { { 2, F.words { 1, 12, 0x44, 0, 1, 12 + #cover } .. cover .. F.words { 1, F.G.b, 0, 8 } .. device } },
  }) })
end
for _, f in ipairs { "ss01", "ss02" } do
  case("ab", on(f))
  case("ab", on(f) .. " --font-ppem=0")
  case("ab", on(f) .. " --font-ppem=3")
end
note "[P3] a pair found with a value of 0 ends the search; a missing pair or class does not"
face("pair-stop", { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
  { F.pair { { "a", "b", { w = 0 } } }, F.pair { { "a", "b", { w = 50 } }, { "a", "c", { w = 60 } } } },
  { F.pairs("a", {}, { [1] = "b" }, 4, 0, { { { { w = 0 } }, { { w = 7 } } } }), F.pair { { "a", "b", { w = 50 } }, { "a", "c", { w = 60 } } } },
  { F.pairs("a", { [3] = "a" }, {}, 4, 0, { { { { w = 7 } } } }), F.pair { { "a", "b", { w = 50 } } } },
}) })
for i = 1, 3 do case("abac", on("ss0" .. i)) end
note "[P4] a second value takes the second glyph out of the next pair"
face("pair-second", { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
  { F.pair { { "a", "a", { w = 10 } } } },
  { F.pair { { "a", "a", { w = 10 }, { w = 100 } } } },
  { F.pair { { "a", "a", { w = 10 }, { x = 0 } } } },
}) })
for i = 1, 3 do case("aaaab", on("ss0" .. i)) end
note "[P4] a next glyph without the feature leaves the first without a pair"
case("aaaab", on "ss01[0:1],ss01[2:5]")
note "[P4] the second glyph of a pair with a second value begins no pair of another subtable either, even where that value is 0"
face("pair-taken", { GPOS = F.layout({ { "ss01", 0 } }, {
  { F.pair { { "a", "b", { w = 10 }, { w = 0 } } }, F.pair { { "b", "c", { w = 100 } } } },
}) })
case("bc", on "ss01")
case("abc", on "ss01")
note "[P4] a hidden glyph is stepped over as the second of a pair, and can be the first of one"
face("pair-hidden-first", { GPOS = F.layout({ { "ss01", 0 } }, {
  { F.pair { { "a", "b", { w = 0 } }, { "zwnj", "b", { w = 9 } } } },
}) })
case("c zwnj b", on "ss01")
case("a zwnj b", on "ss01")
note "[P5] what a pair flags: its glyphs, and one more behind when the second has a value"
face("pair-flags", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 }, { "ss04", 3 }, { "ss05", 4 } }, {
  { flag = M, F.pair { { "a", "b", { w = 0 } } } },
  { flag = M, F.pair { { "a", "b", { w = 10 } } } },
  { flag = M, F.pair { { "a", "b", { w = 0 }, { w = 0 } } } },
  { flag = M, F.pair { { "a", "b", { x = 10 }, { x = 10 } } } },
  { flag = M, F.pair { { "a", "b", { h = 10 } } } },
}) })
for i = 1, 5 do case("zambcd", on("ss0" .. i)) end

note "[T2] outside the table: a device table adds nothing; a base's anchor is null, and the next subtable is tried; so is a cursive glyph's"
do
  local w, far = F.words, 0xF000
  local good = F.attach(4, { m = O }, { a = { { 100, 700 } } })
  face("outside", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
    { { 1, F.join { 1, F.coverage "a", 0x44, 100, far } } },
    { { 4, F.join { 1, F.coverage "m", F.coverage "a", 1, w { 1, 0, 6, 1, 0, 0 }, w { 1, far } } }, good },
    { { 3, F.join { 1, F.coverage "a b", 2, w { 1, 0, 0 }, far, w { 1, 0, 0 }, far } } },
  }) })
  case("a", on "ss01" .. " --font-ppem=10")
  case("am", on "ss02")
  case("ab", on "ss03")
  note "[T2] and so is the own anchor of an attached mark, which is then the point 0, 0 (A8); the adjustment of a stays"
  face("outside-mark", { GDEF = marks, GPOS = F.layout({ { "calt", 0, 1 } }, {
    { { 4, F.join { 1, F.coverage "m", F.coverage "a", 1, w { 1, 0, far }, w { 1, 4, 1, 0, 0 } } }, good },
    { F.adjust("a", { w = 5 }) },
  }) })
  case("am", nil, "[a=0+515|m=1@-515,0+0#1]", "the mark's anchor is null, and the table counts (T2)")
end
note "[P9] halves of variation deltas round up, to the larger number: 0,5, -0,5, 1,5 and -1,5 on an advance of a, b, c and d"
do
  local w, u32 = F.words, F.u32
  local fvar = w { 1, 0, 16, 2, 1, 20, 0, 8 } .. "wght" .. u32(0) .. u32(0) .. u32(0x10000) .. w { 0, 256 }
  -- A store whose item i adds deltas[i] at the end of the one axis.
  local function varied(deltas)
    local classes, region = F.classes { [1] = plain, [3] = "m n o p" }, w { 1, 1, 0, 0x4000, 0x4000 }
    return { fvar = fvar, GDEF = w { 1, 3, 18, 0, 0, 0, 0 } .. u32(18 + #classes) .. classes .. w { 1 } .. u32(12)
      .. w { 1 } .. u32(12 + #region) .. region .. w { #deltas, 1, 1, 0 } .. w(deltas) }
  end
  local function item(i) return w { 0, i, 0x8000 } end
  local function wider(name, i) return { { 1, F.join { 1, F.coverage(name), 0x44, 0, item(i) } } } end
  local function anchor(x, y, dx, dy) return F.join { 3, x, y, dx or false, dy or false } end
  local HALF = "--show-flags --variations=wght=0.5"
  local font = varied { 1, -1, 3, -3 }
  font.GPOS = F.layout({ { "calt", 0, 1, 2, 3 } }, { wider("a", 0), wider("b", 1), wider("c", 2), wider("d", 3) })
  face("round-advance", font)
  case("abcd", HALF)
  note "[P9] each lookup rounds its own: twice 0,5 is 2"
  font = varied { 1, 1 }
  font.GPOS = F.layout({ { "calt", 0, 1 } }, { wider("a", 0), wider("a", 1) })
  face("round-twice", font)
  case("a", HALF)
  note "[P9] of two anchors the difference is rounded, of one coordinate that coordinate"
  font = varied { 1, -1, 1 }
  font.GPOS = F.layout({ { "calt", 1 }, { "mark", 0 } }, {
    { { 4, F.join { 1, F.coverage "m", F.coverage "a", 1, F.join { 1, 0, anchor(0, 0, item(1)) },
      F.join { 1, anchor(100, 700, item(0), item(2)) } } } },
    { { 3, F.join { 1, F.coverage "a b", 2, false, anchor(300, 50, item(0), item(0)), anchor(20, 10, item(1), item(1)), false } } },
  })
  face("round-anchors", font)
  case("am", HALF)
  case("ab", HALF)
end

group "engine-cursive"
------------------------------------------------------------------------
-- Phoenician runs right to left and has the default shaper.
local function curve(flag) return { flag = flag, F.cursive {
  a = { exit = { 400, 300 }, entry = { 50, 100 } }, b = { exit = { 420, 10 }, entry = { 30, 50 } },
  c = { exit = { 450, 70 }, entry = { 11, -20 } }, d = { entry = { 5, 6 } },
  alf = { exit = { 40, 300 }, entry = { 800, 100 } }, bet = { exit = { 20, 10 }, entry = { 830, 50 } },
  gaml = { exit = { 45, 70 }, entry = { 811, -20 } }, delt = { entry = { 805, 6 } },
} } end
local before = { F.adjust("a b c alf bet gaml", { x = 7, y = 13, w = 100, h = 200 }) }
note "[P6] the links rightwards and leftwards, with the flag RIGHT_TO_LEFT off (ss01) and on (ss02)"
face("cursive", { GPOS = F.layout({ { "ss01", 1 }, { "ss02", 2 }, { "ss03", 0, 1 }, { "ss04", 0, 2 },
  { "ss05", 1, 2 }, { "ss06", 2, 1 } }, { before, curve(0), curve(RTL) }) })
local function three(f)
  case("abc", on(f))
  case("alf bet gaml", on(f))
end
three "ss01"
three "ss02"
note "[P6] after an adjustment"
three "ss03"
three "ss04"
note "[P6] a glyph without an entry, or whose neighbour has no exit, does not join"
case("adba", on "ss01")
case("alf delt bet alf", on "ss01")
note "[P6] a join replaces the advance that a pair changed before it"
face("cursive-pair", { GPOS = F.layout({ { "ss01", 0, 1 } }, { { F.context(7, { { "a b", { { 1, 2 } } } }) },
  { F.pair { { "a", "b", { w = 30 } } } },
  { F.cursive { a = { exit = { 400, 0 } }, b = { entry = { 0, 0 } } } } }) })
case("ab", on "ss01")
note "[P7] a second lookup that hangs the glyphs the other way"
local function rehang(name, list) face(name, { GPOS = F.layout({ { "ss01", 0, 1 } }, list) }) end
rehang("cursive-rehang", { curve(RTL), curve(0) })
case("abc", on "ss01")
case("abcab", on "ss01")
rehang("cursive-rehang-pair", { curve(RTL), { F.cursive { a = { exit = { 0, 500 } }, b = { entry = { 0, 100 } } } } })
case("abc", on "ss01")
rehang("cursive-rehang-back", { curve(0), { flag = RTL, F.cursive { b = { exit = { 0, 500 } }, c = { entry = { 0, 100 } } } } })
case("abc", on "ss01")
case("abcab", on "ss01")
note "[P7] a mark that is attached (ss01, or ss04 with a shift before it) and joined, with the flag (ss02) and without (ss03): the latest counts"
do
  local function join(flag) return { flag = flag, F.cursive { b = { exit = { 400, 50 } }, m = { entry = { 30, 10 } }, n = { exit = { 344, 3 } }, c = { entry = { 36, 31 } } } } end
  local seat = { F.attach(4, { m = { 0, 20, 100 }, n = { 0, 20, 100 } }, { b = { { 300, 700 } } }) }
  local list = { seat, join(RTL), join(0), seat, { F.adjust("b", { y = 5 }) }, { F.adjust("m", { y = 7 }) } }
  face("cursive-seat", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 }, { "ss04", 3 },
    { "ss05", 4 }, { "ss06", 5 } }, list) })
end
for _, f in ipairs { "ss01", "ss01,ss02", "ss02,ss04", "ss01,ss02,ss04", "ss01,ss03", "ss03,ss04", "ss02,ss04,ss05", "ss02,ss04,ss06" } do case("bm", on(f)) end
note "[P7] ... and the mark no longer follows its seat, along the line either"
case("bnc", on "ss01")
case("bnc", on "ss01,ss02")
case("bnc", on "ss01,ss03")
note "[P7] a join that would close a ring: the glyph that the other now hangs on lets go"
face("cursive-ring", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.cursive { a = { exit = { 400, 40 }, entry = { 20, 90 } }, m = { exit = { 380, 80 }, entry = { 30, 100 } } } },
  { flag = RTL | M, F.cursive { a = { exit = { 330, 40 }, entry = { 10, 50 } } } },
}) })
case("ama", on "ss01")
case("ama", on "ss01,ss02", "[a=0@0,10+330|m=1@-30,-50+0#1|a=2@-10,0+500#1]", "no glyph hangs on itself (P7)")
note "[P8] a chain of 70 glyphs is added up whole"
face("cursive-long", { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { flag = RTL, F.cursive { a = { entry = { 0, 10 }, exit = { 500, 0 } }, alf = { entry = { 900, 10 }, exit = { 0, 0 } } } },
  { F.cursive { a = { entry = { 0, 10 }, exit = { 500, 0 } }, alf = { entry = { 900, 10 }, exit = { 0, 0 } } } },
}) })
-- The one glyph without a shift is the last of the line and keeps its own advance.
local function chain(glyph, first, last, step, y, advance, own)
  local out = {}
  for i = first, last, step do
    out[#out + 1] = ("%s=%d%s+%d%s"):format(glyph, i, y(i) == 0 and "" or ("@0,%d"):format(y(i)),
      y(i) == 0 and own or advance, i == 0 and "" or "#1")
  end
  return "[" .. table.concat(out, "|") .. "]"
end
local WHOLE = "all links of a chain count (P8)"
case(("a"):rep(70), on "ss01", chain("a", 0, 69, 1, function(i) return 10 * (69 - i) end, 500, 510), WHOLE)
case(("a"):rep(70), on "ss02")
case(("alf "):rep(70), on "ss01")
case(("alf "):rep(70), on "ss02", chain("alf", 69, 0, -1, function(i) return -10 * i end, 900, 960), WHOLE)

group "engine-marks"
------------------------------------------------------------------------
note "[A1] a mark takes the base's shift across the line as it is when it attaches; later shifts do not move it"
local mark = { F.attach(4, { m = O, n = O, he = O, wau = O }, { b = { { 100, 700 } }, c = { { 50, 600 } }, bet = { { 100, 700 } }, gaml = { { 50, 600 } } }) }
face("mark-shifts", { GDEF = F.gdef { [1] = "a b c alf bet gaml", [3] = "m n he wau" }, GPOS = F.layout({ { "ss01", 0, 1 }, { "ss02", 1, 2 }, { "ss03", 2, 3 }, { "ss04", 3, 4 }, { "ss05", 4, 5 } }, {
  mark,
  { flag = M, F.cursive { a = { exit = { 500, 200 } }, b = { entry = { 0, 0 }, exit = { 520, 90 } }, c = { entry = { 0, 0 } },
    alf = { exit = { 0, 200 } }, bet = { entry = { 880, 0 }, exit = { 0, 90 } }, gaml = { entry = { 890, 0 } } } },
  mark,
  { F.adjust("b c bet gaml", { x = 11, y = 1000 }) },
  mark,
  { F.adjust("m", { x = 3, y = 5 }) },
}) })
for i = 1, 5 do case("abmcn", on("ss0" .. i)) end
for i = 1, 5 do case("alf bet he gaml wau", on("ss0" .. i)) end
note "[A2] an adjustment after the attachment adds to it, one before is lost"
face("mark-order", { GDEF = marks, GPOS = F.layout({ { "ss01", 0, 1 }, { "ss02", 1, 2 } }, {
  { F.adjust("m", { x = 3, y = 5 }) }, mark, { F.adjust("m", { x = 3, y = 5 }) },
}) })
case("bm", on "ss01")
case("bm", on "ss02")
note "[A3] the pieces of one glyph: a mark behind them goes to the first"
local function pieces(name, first, subtables, more)
  local list = { { F.multiple(first) } }
  for _, l in ipairs(more or {}) do list[#list + 1] = l end
  face(name, { GDEF = marks, GSUB = F.layout({ { "calt", 0, more and 1 or nil } }, list), GPOS = F.layout({ { "dist", 0 } }, { subtables }) })
end
pieces("pieces", { a = { "x1", "x2", "x3" } }, { F.attach(4, { n = O }, { x1 = { { 100, 700 } }, b = { { 50, 600 } } }) })
case "an"
case "ban"
note "[A3] ... unless a mark comes before a piece, whatever the mark belongs to"
pieces("pieces-mark", { a = { "x1", "m", "x2" } }, { F.attach(4, { n = O }, { x1 = { { 100, 700 } }, b = { { 50, 600 } } }) })
case "an"
pieces("pieces-ligature", { a = { "x1", "x2" } }, { F.attach(4, { n = O }, { x0 = { { 100, 700 } }, b = { { 50, 600 } } }) },
  { { flag = M, F.ligature { { "b x1", "x0" } } } })
case "ban"
case "bman"
note "[A3] ... and a piece that the lookup covers takes the mark itself"
pieces("pieces-covered", { a = { "x1", "x2" } }, { F.attach(4, { n = O }, { x1 = { { 100, 700 } }, x2 = { { 50, 600 } } }) })
case "an"
note "[A3] mark-to-ligature passes over every later piece"
pieces("pieces-ligature-anchors", { a = { "x1", "x2" } }, { F.attach(5, { n = O }, { x0 = { { { 100, 700 } }, { { 400, 700 } } } }) },
  { { flag = M, F.ligature { { "b x1", "x0" } } } })
case "ban"
case "bman"
pieces("pieces-mark-ligature", { a = { "x1", "m", "x2" } }, { F.attach(5, { n = O }, { x1 = { { { 100, 700 } }, { { 400, 700 } } } }) })
case "an"
note "[A3] pieces of a ligature are all a first piece; those of a glyph at home have the number of its letter"
face("pieces-of-ligature", { GDEF = marks,
  GSUB = F.layout({ { "calt", 0, 1 } }, { { flag = M, F.ligature { { "a b", "x0" } } }, { F.multiple { x0 = { "x1", "x2" } } } }),
  GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
    { F.attach(4, { n = O }, { x1 = { { 100, 700 } } }) },
    { F.attach(5, { n = O }, { x1 = { { { 100, 700 } }, { { 400, 700 } } } }) },
    { F.attach(5, { n = O }, { x2 = { { { 100, 700 } }, { { 400, 700 } } } }) },
  }) })
case("abn", on "ss01")
case("abn", on "ss02")
case("anb", on "ss03")
case("abn", on "ss03")
face("pieces-at-home", { GDEF = F.gdef { [1] = "a x1 x2", [2] = "c d x0", [3] = "n" },
  GSUB = F.layout({ { "calt", 0, 1 } }, { { flag = B, F.ligature { { "c d", "x0" } } }, { F.multiple { a = { "x1", "x2" } } } }),
  GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
    { F.attach(4, { n = O }, { x1 = { { 100, 700 } } }) },
    { F.attach(5, { n = O }, { x0 = { { { 100, 700 } }, { { 400, 700 } } } }) },
  }) })
case("cadn", on "ss01")
case("cadn", on "ss02")
note "[A3] a piece that is split again: its pieces count from 0 anew, so a mark goes past the last of them only"
do
  local function again(name, second, first)
    for _, seat in ipairs { "x1", "x2", "x3", "x4" } do
      face("pieces-again-" .. name .. "-" .. seat, { GDEF = marks,
        GSUB = F.layout({ { "ccmp", 0, 1 } }, { { F.multiple { a = first } }, { F.multiple(second) } }),
        GPOS = F.layout({ { "mark", 0 } }, { { F.attach(4, { m = { 0, 0, 100 } }, { [seat] = { { 0, 700 } } }) } }) })
      case "am"
    end
  end
  again("last", { x2 = { "x3", "x4" } }, { "x1", "x2" })
  again("first", { x1 = { "x3", "x4" } }, { "x1", "x2" })
  again("none", { b = { "x3", "x4" } }, { "x1", "x3", "x4" })
end
note "[A3] a mark behind many pieces goes to the first"
for _, k in ipairs { 16, 17 } do
  local list = { "x1" }
  for i = 2, k do list[i] = "x2" end
  pieces("pieces-" .. k, { a = list }, { F.attach(4, { n = O }, { x1 = { { 100, 700 } } }) })
  case("an", nil, k == 17 and "[x1=0+780" .. ("|x2=0+790"):rep(16) .. ("|n=1@%d,700+0#1]"):format(100 - 780 - 16 * 790) or nil,
    "a piece is a later one, however many there are (A3, L8)")
end
local AFRESH = "each subtable and each mark looks for its seat afresh (A4)"
note "[A4] a subtable that covers a later piece finds it, though the one before went past it"
pieces("base-afresh", { a = { "x1", "x2" } }, {
  F.attach(4, { n = O }, { b = { { 100, 700 } } }), F.attach(4, { n = O }, { x2 = { { 50, 600 } } }) })
case("an", nil, "[x1=0+780|x2=0+790|n=1@-740,600+0#1]", AFRESH)
pieces("base-later-piece", { a = { "x1", "x2" } }, { F.attach(4, { n = O }, { x2 = { { 50, 600 } } }) })
case "an"
note "[A4] ... and so does a later mark"
pieces("base-afresh-later", { a = { "x1", "x2" } }, {
  F.attach(4, { m = O }, { x1 = { { 100, 700 } } }), F.attach(4, { n = O }, { x2 = { { 50, 600 } } }) })
case "an"
case("amn", nil, "[x1=0+780|x2=0+790|m=1@-1470,700+0#1|n=2@-740,600+0#1]", AFRESH)
note "[A4] a glyph that no subtable covers is still the base: nothing behind it is looked at"
case "acn"
note "[A5] the lookup's flags count for the mark, not for the search of its base"
face("base-flags", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
  { flag = B, F.attach(4, { m = O }, { a = { { 50, 600 } }, b = { { 100, 700 } } }) },
  { flag = M, F.attach(4, { m = O }, { b = { { 100, 700 } } }) },
  { F.attach(4, { m = O }, { b = { { 100, 700 } } }) },
}) })
case("abm", on "ss01")
case("abm", on "ss02")
note "[A5] marks and hidden characters are passed over; a glyph without the feature ends the search"
case("bnm", on "ss03")
case("b U+2060 m", on "ss03")
case("bam", on "ss01")
case("bam", on "ss01[0:1],ss01[2:3]")
case("bnm", on "ss03[0:1],ss03[2:3]")
face("base-joiner", { GDEF = marks, GPOS = F.layout({ { "dist", 0 }, { "mark", 1 } }, {
  { F.attach(4, { m = O }, { b = { { 100, 700 } } }) }, { F.attach(4, { n = O }, { b = { { 100, 700 } } }) },
}) })
note "[A5] under the feature mark a ZWJ is not passed over, a ZWNJ is"
case "b zwj m"
case "b zwj n"
case "b zwnj n"
note "[A6] mark to mark: the lookup's ignore bits do not count, its attachment class does"
face("mark-mark", { GDEF = F.gdef({ [1] = plain, [2] = "x0", [3] = "m n o p" }, { [1] = "m o p", [2] = "n" }),
  GSUB = F.layout({ { "ss05", 0 }, { "ss06", 1 } }, {
    { flag = M, F.ligature { { "a b", "x0" } } },
    { F.ligature { { "m o", "p" } } },
  }),
  GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
    { flag = B, F.attach(6, { o = O }, { m = { { 100, 700 } }, p = { { 200, 800 } } }) },
    { flag = 0x100, F.attach(6, { o = O }, { m = { { 100, 700 } } }) },
    { F.attach(6, { o = O }, { m = { { 100, 700 } }, p = { { 200, 800 } } }) },
  }) })
case("ambo", on "ss01")
case("amo", on "ss01")
case("amno", on "ss02")
case("amno", on "ss03")
note "[A6] marks of one letter, of two, of a letter and of none"
case("amob", on "ss03,ss05")
case("ambo", on "ss03,ss05")
case("abmo", on "ss03,ss05")
note "[A6] marks made one keep the letter of the first"
case("amoob", on "ss03,ss05,ss06")
note "[A6] a ligature that GDEF calls a mark: any mark but one stepped over in it"
face("mark-ligature", { GDEF = F.gdef({ [1] = "a b", [3] = "m o p" }, nil, { "m p" }),
  GSUB = F.layout({ { "calt", 0 } }, { { set = 0, F.ligature { { "m a", "p" } } } }),
  GPOS = F.layout({ { "dist", 0 } }, { { F.attach(6, { o = O, p = O }, { p = { { 200, 800 } }, o = { { 300, 900 } } }) } }),
})
case "mao"
case "omao"
case "moa"
note "[A7] letters of a ligature: more than its rows, none known, no rows at all"
face("ligature-rows", { GDEF = marks,
  GSUB = F.layout({ { "calt", 0 } }, { { flag = M, F.ligature { { "a b c d", "x0" } } } }),
  GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 } }, {
    { F.attach(5, { m = O }, { x0 = { { { 100, 700 } }, { { 200, 700 } } } }) },
    { F.attach(5, { m = O }, { x0 = {} }), F.attach(5, { m = O }, { x0 = { { { 300, 700 } } } }) },
    { F.attach(5, { m = O }, { x0 = { { { 100, 700 } }, { false }, { { 300, 700 } }, { { 400, 700 } } } }) },
  }) })
for _, t in ipairs { "ambcd", "abmcd", "abcmd", "abcdm" } do case(t, on "ss01") end
case("abcdm", on "ss02")
for _, t in ipairs { "abmcd", "abcmd", "abcdm" } do case(t, on "ss03") end
note "[A8] anchors: a mark's null one is 0, 0; a base's null one, or a class past the count, leaves the pair to the next subtable"
face("anchors", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 } }, { {
  F.attach(4, { m = { 0 }, n = { 1, 10, 20 }, o = { 2, 0, 0 } }, { a = { { 100, 700 }, false } }, 2),
  F.attach(4, { n = O, o = O }, { a = { { 50, 600 } } }),
} }) })
for _, t in ipairs { "am", "an", "ao" } do case(t, on "ss01") end
note "[A8] a mark that the mark array has no record for has class 0 and the anchor 0, 0; a base past its array takes none"
face("anchors-missing", { GDEF = marks, GPOS = F.layout({ { "ss01", 0 } }, { {
  { 4, F.join { 1, F.coverage "m n", F.coverage "a b", 1, F.join { 1, 0, F.words { 1, 10, 20 } }, F.join { 1, F.words { 1, 100, 700 } } } },
  F.attach(4, { m = O }, { b = { { 50, 600 } } }),
} }) })
for _, t in ipairs { "am", "an", "bm" } do case(t, on "ss01") end

group "engine-kern"
------------------------------------------------------------------------
note "[Q2] with a kern feature in GPOS for the run the table is left alone"
local rows = { { "a", "b", 100 }, { "b", "a", 25 }, { "m", "b", 40 }, { "b", "c", -5 }, { "zwj", "c", 9 }, { "alf", "bet", 100 }, { "bet", "alf", 25 } }
face("kern-plain", { GDEF = marks, kern = F.kern { { rows = rows } } })
note "[Q4] a value's halves; the pair in the order it is seen"
case "abc"
case "alf bet"
case("ba", on "kern[0:1]=0")
note "[Q3] any glyph can be first, a mark too; the second is no mark and not hidden"
for _, t in ipairs { "mb", "amb", "a zwj b", "mzmb", "b zwj c" } do case(t) end
note "[Q3] ... all counted from the left end, in right-to-left text too"
face("kern-leftwards", { GDEF = F.gdef { [3] = "he" }, kern = F.kern { { rows = {
  { "bet", "alf", 25 }, { "alf", "gaml", 60 }, { "he", "alf", 40 }, { "gaml", "bet", -5 } } } } })
for _, t in ipairs { "alf bet gaml", "alf he", "he alf", "alf he bet", "gaml alf" } do case(t) end
case("alf bet gaml", on "kern[1:2]=0")
face("kern-plain", { GDEF = marks, kern = F.kern { { rows = rows } } })
note "[Q3] a second glyph without the feature ends the pair"
case("abab", on "kern[1:2]=0")
case("abab", on "kern=0,kern[0:2]=1")
case("amb", on "kern[0:1]=0")
face("kern-gpos", { GDEF = marks, kern = F.kern { { rows = rows } },
  GPOS = F.layout({ { "dist", 0 } }, { { F.adjust("a", { w = 1000 }) } }) })
note "[Q2] beside a GPOS without kern, after its lookups"
case "ab"
face("kern-gpos-kern", { GDEF = marks, kern = F.kern { { rows = rows } },
  GPOS = F.layout({ { "kern", 0 } }, { { F.adjust("a", { w = 1000 }) } }) })
case "ab"
case("ab", on "kern=0")
note "[Q5] subtables add up; the bits for minimum and override count for nothing; a vertical one is passed over"
face("kern-bits", { kern = F.kern { { rows = rows }, { rows = { { "a", "b", 1 } } }, { rows = { { "a", "b", 7 } }, bits = 3 },
  { rows = { { "a", "b", 31 } }, bits = 9 }, { rows = { { "a", "b", 1000 } }, bits = 0 } } })
case "ab"
note "[Q5] a subtable across the line only when GPOS does not position the run"
face("kern-cross", { kern = F.kern { { rows = rows }, { rows = { { "a", "b", 33 } }, bits = 5 } } })
case "abc"
face("kern-cross-gpos", { kern = F.kern { { rows = rows }, { rows = { { "a", "b", 33 } }, bits = 5 } }, GPOS = F.layout({}, {}) })
case "abc"
note "[Q5] Apple's header: a subtable with the bit for variations does nothing"
face("kern-variation", { kern = F.kern({ { rows = rows }, { rows = { { "a", "b", 1000 } }, bits = 0x20 }, { rows = { { "a", "b", 7 } }, bits = 0x80 } }, true) })
case "ab"
note "[Q6] format 2: byte offsets from the subtable's start"
local function square(offset_a, offset_b)
  -- Header of 6 bytes, then width, left table, right table, array.
  return F.words { 4, 14, 20, 26, G.a, 1, offset_a, G.a, 2, offset_b[1], offset_b[2] }:sub(1, 6 + 2) ..
    F.words { G.a, 1, offset_a, G.b, 1, offset_b[1] } .. F.words { 0, 0, 50, 60 }
end
face("kern-square", { kern = F.kern { { format = 2, body = square(30, { 0 }) } } })
case "ab"
case "aa"
face("kern-square-second", { kern = F.kern { { format = 2, body = square(30, { 2 }) } } })
case "ab"
face("kern-square-before", { kern = F.kern { { format = 2, body = square(2, { 0 }) } } })
case "ab"
face("kern-square-past", { kern = F.kern { { format = 2, body = square(300, { 0 }) } } })
case "ab"
note "[Q7] the last subtable's data reach to the table's end, whatever its length says"
face("kern-length-last", { kern = F.kern { { rows = rows }, { rows = rows, length = 6 } } })
case "ab"
local ONCE, TWICE = "[a=0+560|b=1@50,0+570#1]", "[a=0+610|b=1@100,0+620#1]"
local function beside(name, subtables, own)
  face(name, { kern = type(subtables) == "string" and subtables or F.kern(subtables) })
  case("ab", nil, own, "a bad subtable takes no other one along (Q7)")
end
beside("kern-length-none", { { rows = rows }, { rows = rows, length = 0 } }, TWICE)
beside("kern-length-past", { { rows = rows }, { rows = rows, length = 0xFFF0 } }, TWICE)
note "[Q7] an earlier one's length leads to the next one, or to none"
for _, length in ipairs { 20, 0, 0xFFF0 } do
  face("kern-length-" .. length, { kern = F.kern { { rows = rows, length = length }, { rows = rows } } })
  case "ab"
end
note "[Q7] a subtable that does not hold its pairs or its classes is not there, and those beside it count"
local few = F.words { 200, 0, 0, 0, G.a, G.b, 1000 }
beside("kern-few-pairs", { { rows = rows }, { body = few }, { rows = rows } }, TWICE)
beside("kern-few-pairs-last", { { rows = rows }, { body = few } }, ONCE)
beside("kern-few-classes", { { rows = rows }, { format = 2, body = square(30, { 0 }):sub(1, 14) }, { rows = rows } }, TWICE)
note "[Q7] a count past the end takes in the subtables that are there"
beside("kern-count", F.words { 0, 3 } .. F.kern({ { rows = rows }, { rows = rows } }):sub(5), TWICE)

group "engine-variations"
------------------------------------------------------------------------
note "[V1] a font without axes has every coordinate at 0, and its records still count"
local function varied(name, records)
  face(name, { GSUB = F.layout({ { "calt", 0 }, { "ss01", 1 }, { "ss02", 3 } }, {
    { F.single { a = "x1" } }, { F.single { b = "x2" } }, { F.single { a = "x3", b = "x4" } }, { F.single { c = "x5" } },
  }, F.variations(records)) })
end
varied("variation-default", { { { { 0, 0, 0 } }, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
varied("variation-out", { { { { 0, 0.5, 1 } }, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
note "[V1] a null condition set holds, and so does a null condition"
varied("variation-null-set", { { false, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
varied("variation-null-condition", { { { false }, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
note "[V1] every condition must hold, and an unknown one does not"
varied("variation-two", { { { { 0, 0, 0 }, { 5, 0.5, 1 } }, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
varied("variation-unknown", { { { { 0, 0, 0, format = 9 } }, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
note "[V2] the first record that holds governs, even when it does not name the feature"
varied("variation-first", { { { { 0, 0, 0 } }, { [1] = { 2 } } }, { { { 0, 0, 0 } }, { [0] = { 2 } } } })
case("abc", on "ss01,ss02")
note "[V2] its lookups replace the feature's own, by none too"
varied("variation-none", { { false, { [0] = {}, [2] = { 2, 3 } } } })
case("abc", on "ss01,ss02")

group "engine-limits"
------------------------------------------------------------------------
-- Lookup 0 runs lookup 4 at each a, and then spends any budget of a short run
-- by 60 × 60 × 4.000 records that name no glyph. Lookup 5 belongs to ss02. `rule`
-- is another rule of lookup 0.
local function spend(kind, change, later, rule)
  local wide, none = {}, {}
  for i = 1, 60 do wide[i] = { 0, 0 } end
  for i = 1, 4000 do none[i] = { 9, 0 } end
  local function level(to, list)
    local own = {}
    for i, r in ipairs(list) do own[i] = { r[1], to } end
    return { F.context(kind, { { "a", own }, { "x1", own } }) }
  end
  return F.layout({ { "ss01", 0 }, { "ss02", 5 } }, {
    { F.context(kind, { { "a", { { 0, 4 }, { 0, 1 } } }, rule }) },
    level(2, wide), level(3, wide), level(3, none), change, later,
  })
end
local later = { F.single { b = "x3", x1 = "x4" } }
local moved = F.layout({ { "dist", 0 } }, { { F.adjust("a b x1 x3 x4", { w = 1000 }) } })
note "[W3] the budget is spent in a lookup that replaced: that stays, and no later lookup runs, of GPOS either"
face("spent-in-place", { GSUB = spend(5, { F.single { a = "x1" } }, later), GPOS = moved })
case("bab", on "ss01,ss02")
case("bab", on "ss02")
note "[W3] the same while positioning"
face("spent-positions", { GPOS = spend(7, { F.adjust("a", { w = 100 }) }, { F.adjust("a b", { w = 1000 }) }) })
case("bab", on "ss01,ss02")
case("bab", on "ss02")
note "[W5] a b that nothing was done for, as no work was left, comes out whole in the next run"
face("spent-same", { GSUB = spend(5, { F.single { a = "x1" } }, later, { "b", { { 0, 5 } } }) })
case("bab", on "ss01")
case("b", on "ss01")
note "[N9] a lookup that calls itself without end keeps no other from positioning"
face("nested-endless-positions", { GPOS = F.layout({ { "ss01", 0, 1 } }, {
  { F.context(7, { { "a", { { 0, 0 } } } }) }, { F.adjust("a b", { w = 100 }) },
}) })
case("ab", on "ss01", "[a=0+610|b=1+620]", "the call past the last level does nothing, and the run goes on (N9)")

note "[W3] letters of 200 glyphs, whose marks 60 lookups pass over again and again, as in fonts for Duployan: the work of real fonts is no reason to stop, so the last lookup still turns each x0 into x1"
do
  local parts = {}
  for i = 0, 199 do parts[i + 1] = i % 15 == 0 and "x0" or "m" end
  local lookups = { { F.multiple { a = parts } } }
  for _ = 1, 60 do
    local subtables = { flag = 8 }
    for i = 1, 16 do subtables[i] = F.chain(6, {}, { "x0" }, { "x0", "x0", "b" }, {}) end
    lookups[#lookups + 1] = subtables
  end
  lookups[#lookups + 1] = { F.multiple { m = {} } }
  lookups[#lookups + 1] = { F.single { x0 = "x1" } }
  local feature = { "ccmp" }
  for i = 1, #lookups do feature[i + 1] = i - 1 end
  face("letters-of-many-marks", { GDEF = marks, GSUB = F.layout({ feature }, lookups) })
end
case("aaaaaaa", "--no-positions")

group "engine-faetype"
------------------------------------------------------------------------
local KEPT = "no glyph is lost, and marks still go to their seats (W4)"
note "[W4] the budget is spent after the run grew: every glyph stays as the lookup left it"
face("spent-longer", { GSUB = spend(5, { F.multiple { a = { "x1", "x2" } } }, later), GPOS = moved })
case("bab", on "ss01,ss02", "[b=0+520|x1=1+780|x2=1+790|b=2+520]", KEPT)
note "[W4] the same after the run shrank"
face("spent-shorter", { GSUB = spend(5, { F.ligature { { "a c", "x1" } } }, later), GPOS = moved })
case("bacb", on "ss01,ss02", "[b=0+520|x1=1+780|b=3+520]", KEPT)
note "[W4] the budget is spent after a mark was attached: it sits on its seat"
do
  local rec = {}
  for i = 1, 60 do rec[i] = { 0, 3 } end
  local none = {}
  for i = 1, 4000 do none[i] = { 9, 0 } end
  local wide = {}
  for i = 1, 60 do wide[i] = { 0, 4 } end
  face("spent-attached", { GDEF = marks, GPOS = F.layout({ { "ss01", 0, 1 }, { "ss02", 0 } }, {
    { F.attach(4, { m = O }, { b = { { 100, 700 } } }) },
    { F.context(7, { { "a", { { 0, 2 } } } }) },
    { F.context(7, { { "a", rec } }) },
    { F.context(7, { { "a", wide } }) },
    { F.context(7, { { "a", none } }) },
  }) })
end
case("bma", on "ss01", "[b=0+520|m=1@-420,700+0#1|a=2+510]", KEPT)
case("bma", on "ss02")
note "[C6] growth by more than a chain's length, earlier in the same lookup, does not keep it from being flagged"
face("flag-after-growth", { GSUB = F.layout({ { "ss01", 0 } }, {
  { F.chain(6, {}, { "a" }, { "b" }, { { 0, 1 } }), F.chain(6, { "b" }, { "c" }, { "d" }, { { 0, 2 } }) },
  { F.multiple { a = { "x0", "x1", "x2", "x3", "x4" } } },
  { F.single { c = "x5" } },
}) })
case("abcd", on "ss01", "[x0=0+770|x1=0+780|x2=0+790|x3=0+800|x4=0+810|b=1+520#1|x5=2+820#1|d=3+540#1]",
  "a range behind growth is flagged (C6)")
case("bcd", on "ss01")
