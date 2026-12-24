-- The cases of malformed tables.
local all = { a = "x1", b = "x2", c = "x3", d = "x4" }
group "aat-malformed"
local good = plain { a = "x1" }
local machine = {
  n = 5, class = { b = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
  entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0 } },
}
local function broken(change)
  local m = {}
  for k, v in pairs(machine) do m[k] = v end
  return contextual(with(m, change), { all })
end
-- What the good subtable gives where the other one is not there.
local GOOD, ALONE = "[x1=0+690|b=1+520]", "[x1=0+690]"
local function beside(text, own) case(text, "", own, "a bad subtable takes no other one along (X1)") end
note "[X1] a malformed subtable is not there, and the good one before it counts"
face("malformed-none", { morx = F.morx { good, broken {} } })
case "ab"
face("malformed-classes", { morx = F.morx { good, broken { n = 3 } } })
beside("ab", GOOD)
face("malformed-entry", { morx = F.morx { good, broken { states = { { 0, 0, 0, 0, 9999 }, { 0, 0, 0, 0, 1 } } } } })
beside("ab", GOOD)
face("malformed-state", { morx = F.morx { good, broken { entries = { { 0, 0, NONE, NONE }, { 9999, 0, NONE, 0 } } } } })
beside("ab", GOOD)
note "[X2] an entry that no state names, and a state that no entry names, are not checked"
face("malformed-unused-state", { morx = F.morx { good, broken { states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 9999 } } } } })
case "ab"
face("malformed-unused", { morx = F.morx { good, broken { entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0 }, { 9999, 0, NONE, 0x4000 } } } } })
case "ab"
note "[X3] a substitution table that lies outside replaces nothing"
face("malformed-table", { morx = F.morx { good, broken { entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, 0x4000 } } } } })
beside("ab", GOOD)
note "[X4] an unknown subtable type or lookup format does nothing"
face("malformed-type", { morx = F.morx { good, { 3, "\xFF\xFF\xFF\xFF" }, { 7, "" }, { 4, words { 5, 1, 2, 3 } }, broken {} } })
case "ab"
note "[X16] lookup tables: a segment that ends before it starts, values of 5 bytes, units too short for their content"
local function lookups(name, bytes) face(name, { morx = F.morx { good, { 4, bytes } } }) end
lookups("malformed-segment", words { 4, 6, 1, 6, 0, 0, G.b, G.b, 18, G.x2 })
case "ab"
lookups("malformed-segment-turned", words { 4, 6, 1, 6, 0, 0, G.b, G.c, 18, G.x2, G.x2 })
beside("ab", GOOD)
lookups("malformed-value-2", words { 10, 2, G.b, 1, G.x2 })
case "ab"
lookups("malformed-value-5", words { 10, 5, G.b, 1, 0, 0, 0 })
beside("ab", GOOD)
lookups("malformed-unit", words { 6, 2, 1, 2, 0, 0, G.b, G.x2 })
beside("ab", GOOD)
lookups("malformed-unit-long", words { 6, 6, 1, 6, 0, 0, G.b, G.x2, 0 })
case "ab"
note "[X5] lengths: a chain under 16, a subtable under 12, either past the end. They only say where the next one is"
face("malformed-chain-short", { morx = F.morx { good, length = 12 } })
case("a", "", ALONE, "a length only leads to the next one (X5)")
face("malformed-chain-long", { morx = F.morx { good, length = 9999 } })
case("a", "", ALONE, "a length only leads to the next one (X5)")
face("malformed-subtable-short", { morx = F.morx { with(plain { a = "x1" }, { length = 8 }) } })
case("a", "", ALONE, "a length only leads to the next one (X5)")
face("malformed-subtable-long", { morx = F.morx { with(plain { a = "x1" }, { length = 9999 }) } })
case("a", "", ALONE, "a length only leads to the next one (X5)")
note "[X6] a subtable may hold more than its length says; the length only leads to the next one"
face("malformed-subtable-claim", { morx = F.morx { chains = { { default = 1, with(plain { a = "x1" }, { length = 12 }) } } } })
case "a"
note "[X7] more subtables than the count, and a count past the end"
face("malformed-count", { morx = F.morx { good, count = 2 } })
case("a", "", ALONE, "those that are there count (X7)")
note "[X8] version 1 is read as version 2, version 0 not at all; nothing reads the glyph coverage tables of version 3"
face("malformed-version-0", { morx = F.morx { version = 0, good } })
case "a"
face("malformed-version-1", { morx = F.morx { version = 1, good } })
case "a"
face("malformed-version-3-none", { morx = F.morx { version = 3, good } })
case("a", "", ALONE, "nothing reads the glyph coverage tables (X8)")
face("malformed-version-3-bad", { morx = F.morx { version = 3, tail = u32(9999), good } })
case("a", "", ALONE, "nothing reads the glyph coverage tables (X8)")
face("malformed-version-3", { morx = F.morx { version = 3, tail = u32(0), good } })
case "a"
note "[X9] a feature count past the end"
face("malformed-features", { morx = F.morx { nfeatures = 9999, good } })
case "a"
note "[X10] ligature and insertion lists are checked only when read, but their offsets may not be 0"
local function raw(n, at) -- a state table followed by offsets, the at-th of which is 0
  local body = stx({ n = 4, class = { a = 1 }, states = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } }, entries = { { 0, 0, NONE, NONE } } },
    n == 1 and { words { 0 } } or { words { 0 }, words { 0 }, words { 0 } })
  return at and body:sub(1, 16 + 4 * (at - 1)) .. u32(0) .. body:sub(17 + 4 * at) or body
end
for i = 1, 3 do
  face("malformed-ligature-" .. i, { morx = F.morx { good, { 2, raw(3, i) } } })
  beside("a", ALONE)
end
face("malformed-ligature-0", { morx = F.morx { good, { 2, raw(3) } } })
case "a"
face("malformed-insertion", { morx = F.morx { good, { 5, raw(1, 1) } } })
beside("a", ALONE)
note "[X14] 3.000 subtables"
do
  local t = { default = 1 }
  for i = 1, 2999 do t[i] = with({ 7, "" }, { flags = 0 }) end
  t[3000] = with(plain { a = "x1" }, { flags = 1 })
  face("malformed-many", { morx = F.morx(t) })
end
case("a", "", "[x1=0+690]", "a table can have any number of subtables (X14)")
note "[X3] a list of substitution tables that names one of 6.000 bytes twice, and 1.000 times: none is read before a glyph needs it"
local function repeated(n)
  local table6 = words { 6, 4, 1500, 4, 0, 0 }
  for i = 1, 1500 do table6 = table6 .. words { 100 + i, 0 } end
  return { morx = F.morx { good, { 1, stx({
    n = 5, class = { h = 4 }, states = { { 0, 0, 0, 0, 1 }, { 0, 0, 0, 0, 1 } },
    entries = { { 0, 0, NONE, NONE }, { 0, 0, NONE, n - 1 } },
  }, { function() return u32(4 * n):rep(n) .. table6 end }) } } }
end
face("malformed-checks-2", repeated(2))
case "a"
face("malformed-checks-1000", repeated(1000))
case("a", "", ALONE, "no substitution table is read in advance (X3)")
note "[X1] nor does one in the second chain take the first chain along"
face("malformed-chain-second", { morx = F.morx { chains = { { good }, { broken { n = 3 } } } } })
beside("ab", GOOD)
