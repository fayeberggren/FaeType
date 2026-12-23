local M = F.IGNORE.mark
local DOWN, UP = "--direction=ttb", "--direction=btt"
local FLAGS = " --show-flags"
local function on(f) return FLAGS .. " --features=" .. f end
local function both(text, options)
  case(text, DOWN .. (options or FLAGS))
  case(text, UP .. (options or FLAGS))
end

-- `vhea` and `vmtx`: the advance 700 + 20 × glyph, and a bearing of 40 above.
local function metrics()
  local rows = {}
  for g = 0, F.count - 1 do rows[g + 1] = F.words { 700 + 20 * g, 40 } end
  return { vhea = F.words { 1, 0x1000 } .. ("\0"):rep(30) .. F.words { F.count }, vmtx = table.concat(rows) }
end
local function with(tables)
  local all = metrics()
  for tag, data in pairs(tables) do all[tag] = data end
  return all
end

group "vertical"
------------------------------------------------------------------------
note "vertical.md, Advances and origins: vmtx, its bearing above the box"
face("metrics", metrics())
case("ab", DOWN .. FLAGS)
note "vertical.md, Advances and origins: VORG goes before the box"
face("vorg", with { VORG = F.words { 1, 0, 880, 1, G.b, 700 } })
case("ab", DOWN .. FLAGS)
note "vertical.md, Advances and origins: neither: the ink in the middle of the line"
face("bare", {})
case("ab space", DOWN .. FLAGS)

note "vertical.md, Directions: text from top to bottom keeps its order, whatever its script; from bottom to top its graphemes are turned round and mirrored"
face("directions", with {})
both("a acute b")
both("alf bet")
both("( a )")

note "vertical.md, Features: what is on without being asked for"
do
  local tags = { "abvm", "blwm", "calt", "ccmp", "clig", "curs", "dist", "kern", "liga", "locl", "ltra", "ltrm",
    "rclt", "rlig", "rtla", "rtlm", "valt", "vert", "vhal", "vkrn", "vpal", "vrt2", "vrtr", "vapk" }
  -- Each feature turns a letter of its own into x1.
  local features, lookups, text = {}, {}, ""
  for i, tag in ipairs(tags) do
    local letter = string.char(96 + i)
    features[i], lookups[i], text = { tag, i - 1 }, { F.single { [letter] = "x1" } }, text .. letter
  end
  face("features", with { GSUB = F.layout(features, lookups) })
  both(text)
  case(text, DOWN .. FLAGS .. " --features=liga,vkrn,-vert")
  note "vertical.md, Features: calt is off in Hangul too"
  case(text, DOWN .. FLAGS .. " --script=hang")
  case(text, DOWN .. FLAGS .. " --script=hang --features=calt")
end

note "vertical.md, Features: vert counts in a font that lists it for another script only, and nothing else does"
do
  local own = F.layout({ { "vert", 0 }, { "ccmp", 1 } }, { { F.single { a = "x1" } }, { F.single { b = "x2" } } })
  face("vert-elsewhere", with { GSUB = (own:gsub("DFLT", "kana", 1)) })
  case("ab", DOWN .. FLAGS)
  case("ab", DOWN .. on "ccmp")
  case("ab", DOWN .. on "-vert")
  case("ab", "--direction=ltr" .. on "vert")
end
note "vertical.md, Features: with vrt2 both run, in the order of the lookups"
face("vrt2", with { GSUB = F.layout({ { "vert", 1 }, { "vrt2", 0 } }, { { F.single { a = "b" } }, { F.single { a = "x1", b = "x2" } } }) })
case("ab", DOWN .. FLAGS)
case("ab", DOWN .. on "vrt2")

note "vertical.md, Features: letters that join from right to left stand apart"
do
  local forms = { { "isol", 0 }, { "init", 1 }, { "medi", 2 }, { "fina", 3 } }
  local lookups = {}
  for i = 1, 4 do lookups[i] = { F.single { u0628 = "x" .. i, u0712 = "x" .. i, u07CA = "x" .. i } } end
  local function of(script) return with { GSUB = (F.layout(forms, lookups):gsub("DFLT", script, 1)) } end
  face("joining", of "arab")
  case("u0628 u0628 u0628", DOWN .. FLAGS)
  face("joining-syrc", of "syrc")
  case("u0712 u0712 u0712", DOWN .. FLAGS)
  note "vertical.md, Features: and those of a script that Universal shapes join"
  face("joining-nko", of "nko ")
  case("u07CA u07CA u07CA", DOWN .. FLAGS)
  note "vertical.md, Directions: in a run from bottom to top the text behind it stands above it"
  local BEFORE, BEHIND = " --unicodes-before=07CA", " --unicodes-after=07CA"
  case("u07CA u07CA", DOWN .. FLAGS .. BEFORE)
  case("u07CA u07CA", DOWN .. FLAGS .. BEHIND)
  local why = "letters join the one that they stand beside, so that a break is safe where no flag is"
  case("u07CA u07CA", UP .. FLAGS .. BEFORE, "[x2=1@-395,-540+0,-1280#1|x3=0@-400,-540+0,-1300]", why)
  case("u07CA u07CA", UP .. FLAGS .. BEHIND, "[x3=1@-400,-540+0,-1300#1|x4=0@-405,-540+0,-1320]", why)
  note "vertical.md, Directions: a ZWNJ stands below the letter before it, there too"
  case("u07CA u07CA", UP .. FLAGS .. BEFORE .. ",200C", "[x2=1@-395,-540+0,-1280#1|x3=0@-400,-540+0,-1300]", why)
  case("u07CA u07CA", UP .. FLAGS .. BEHIND .. ",200C", "[x2=1@-395,-540+0,-1280#1|x4=0@-405,-540+0,-1320]", why)
  case("u07CA zwnj u07CA zwnj u07CA", UP .. FLAGS, "[x2=4@-395,-540+0,-1280#1|x4=2@-405,-540+0,-1320|space=2@-470,0+0|x1=0@-390,-540+0,-1260|space=0@-470,0+0]", why)
end
note "vertical.md, Features: a fraction reads downwards"
face("fraction", with { GSUB = F.layout({ { "numr", 0 }, { "dnom", 1 } }, { { F.single { u0031 = "x1", u0032 = "x2" } }, { F.single { u0031 = "x3", u0032 = "x4" } } }) })
both("u0031 u2044 u0032")

note "vertical.md, Positions: the fields of a value: x and y move the glyph, and the advance in y counts, down the line"
face("values", with { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 }, { "ss03", 2 }, { "ss04", 3 } }, {
  { F.adjust("a", { x = 10, y = 20, w = 40, h = 80 }) },
  { { 1, F.join { 1, F.coverage "a", 0x88, 100, F.words { 1, 30, 1 } .. F.words { 0x5555, 0x5555, 0x5555, 0x5555 } } } },
  { F.pair { { "a", "b", { h = 30 } }, { "b", "a", { w = 30 } }, { "a", "c", { y = 7 }, { h = -9 } } } },
  { { 1, F.join { 1, F.coverage "a", 0x44, 100, F.words { 1, 30, 1 } .. F.words { 0x5555, 0x5555, 0x5555, 0x5555 } } } },
}) })
case("ab", DOWN .. on "ss01")
case("ab", UP .. on "ss01")
case("ab", DOWN .. on "ss02")
case("ab", DOWN .. on "ss02" .. " --font-ppem=10")
case("ab", DOWN .. on "ss04" .. " --font-ppem=10")
case("abaca", DOWN .. on "ss03")
case("abaca", UP .. on "ss03")
note "vertical.md, Positions: a join goes down the line"
face("cursive", with { GPOS = F.layout({ { "ss01", 0 }, { "ss02", 1 } }, {
  { F.cursive { a = { entry = { 200, 480 }, exit = { 230, -60 } }, b = { entry = { 260, 500 }, exit = { 240, -10 } } } },
  { flag = F.IGNORE.rtl, F.cursive { a = { entry = { 200, 480 }, exit = { 230, -60 } }, b = { entry = { 260, 500 }, exit = { 240, -10 } } } },
}) })
for _, f in ipairs { "ss01", "ss02" } do
  case("aabc", DOWN .. on(f))
  case("aabc", UP .. on(f))
end
note "vertical.md, Positions: anchors meet, and a mark has no advance"
face("anchors", with { GDEF = F.gdef { [1] = "a b", [3] = "m n" },
  GPOS = F.layout({ { "mark", 0 }, { "mkmk", 1 }, { "ss01", 2 } }, {
    { F.attach(4, { m = { 0, 100, 10 }, n = { 0, 90, 20 } }, { a = { { 250, 600 } }, b = { { 260, 610 } } }) },
    { F.attach(6, { n = { 0, 90, 20 } }, { m = { { 110, 300 } } }) },
    { F.adjust("a", { x = 5, y = 6, h = 7 }) },
  }) })
both("amnb")
both("ambn")
both("am", on "ss01")
note "vertical.md, Positions: a hidden glyph has neither an advance nor an offset along the line"
face("hidden", with { GPOS = F.layout({ { "ss01", 0 } }, { { F.adjust("zwnj", { x = 5, y = 6, h = 7 }) } }) })
both("zwnj a b", on "ss01")
note "vertical.md, Positions: a space that the font lacks is as high as it is wide"
case("a U+2003 U+2006 U+3000 b", DOWN .. FLAGS)
F.without = "u2003"
face("spaces", with {})
case("a u2003 U+2009 b", DOWN .. FLAGS)
F.without = nil

note "vertical.md, Positions: without GPOS marks go by the outlines"
face("beside", (function()
  local tables = with { GDEF = F.gdef { [1] = "a b", [2] = "x1", [3] = "acute below" },
    GSUB = F.layout({ { "ccmp", 0 } }, { { flag = M, F.ligature { { "b b", "x1" } } } }) }
  tables.VORG = F.words { 1, 0, 880, 3, G.a, 700, G.acute, 600, G.below, 650 }
  return tables
end)())
do
  local why = "the way of a mark counts from its base, as in a horizontal run"
  local a = "a=0@-255,-700+0,-720|below=0@-445,-542+0|acute=0@-435,582+0|acute=0@-435,1144+0"
  local b = "b=4@-260,-880+0,-740"
  case("a acute below acute b", DOWN .. FLAGS, "[" .. a .. "|" .. b .. "]", why)
  case("a acute below acute b", UP .. FLAGS, "[" .. b .. "|" .. a .. "]", why)
  for _, way in ipairs { DOWN, UP } do
    case("b acute b acute", way .. FLAGS, "[x1=0@-390,-880+0,-1260|acute=0@-630,942+0|acute=0@-240,942+0]", why)
    -- The letters of a ligature stand as the script goes.
    case("b acute b acute", way .. FLAGS .. " --script=hebr", "[x1=0@-390,-880+0,-1260|acute=0@-240,942+0|acute=0@-630,942+0]", why)
  end
end

note "vertical.md, Presentation forms: a character takes its presentation form when no vert applies"
face("forms", with {})
both("u3002 uFF08 a uFF09 u2014 ( )")
note "vertical.md, Presentation forms: and keeps its own when one does, even if that is for others"
face("forms-vert", with { GSUB = F.layout({ { "vert", 0 } }, { { F.single { a = "x1" } } }) })
both("u3002 uFF08 a uFF09")
case("u3002 uFF08 a uFF09", DOWN .. on "-vert")
note "vertical.md, Presentation forms: and when the font has no form"
F.without = "uFE12"
face("forms-less", with {})
case("u3002 u2014", DOWN .. FLAGS)
F.without = nil

note "vertical.md, Kerning: the vertical subtables of the table kern, when vkrn is asked for"
do
  local across, down = { rows = { { "a", "b", 500 } } }, { rows = { { "a", "b", 101 }, { "b", "c", -50 } }, bits = 0 }
  face("kern", with { kern = F.kern { across, down } })
  case("abc", DOWN .. FLAGS)
  case("abc", DOWN .. on "kern")
  local why = "a value above 0 moves the glyphs apart (kern, Format 0)"
  case("abc", DOWN .. on "vkrn", "[a=0@-255,-540+0,-770|b=1@-260,-591+0,-766#1|c=2@-265,-515+0,-735#1]", why)
  case("abc", UP .. on "vkrn")
  case("cba", UP .. on "vkrn", "[a=2@-255,-540+0,-770#1|b=1@-260,-591+0,-766#1|c=0@-265,-515+0,-735]", why)
  case("abc", DOWN .. on "vkrn[1:3]", "[a=0@-255,-540+0,-720|b=1@-260,-540+0,-715|c=2@-265,-515+0,-735#1]", why)
  case("ab", FLAGS .. " --features=vkrn")
  note "vertical.md, Kerning: across the line a value above 0 goes to the right, from the glyph's own origin"
  face("kern-across", with { kern = F.kern { down, { rows = { { "a", "b", 33 } }, bits = 4 } } })
  case("ac acute", DOWN .. FLAGS)
  case("abc", DOWN .. FLAGS)
  case("abc", DOWN .. on "vkrn", "[a=0@-255,-540+0,-770|b=1@-227,-591+0,-766#1|c=2@-232,-515+0,-735#1]", why)
  face("kern-across-ltr", with { kern = F.kern { { rows = { { "a", "b", 33 } }, bits = 5 } } })
  case("ac acute", DOWN .. FLAGS)
  note "vertical.md, Kerning: a vkrn in GPOS goes before the table"
  face("kern-gpos", with { kern = F.kern { down }, GPOS = F.layout({ { "vkrn", 0 } }, { { F.pair { { "a", "b", { h = 7 } } } } }) })
  case("abc", DOWN .. on "vkrn")
end
