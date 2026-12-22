-- Writes the small fonts of the cases from Lua tables. The layouts are those of
-- OpenType 1.9's chapters GSUB, GPOS, GDEF and "Common Table Formats".
local F = {}

local function u8(n) return string.pack(">I1", n & 0xFF) end
local function u16(n) return string.pack(">I2", n & 0xFFFF) end
local function u32(n) return string.pack(">I4", n & 0xFFFFFFFF) end
local function pad(s) return s .. ("\0"):rep(-#s % 4) end
local function words(t)
  local out = {}
  for i, v in ipairs(t) do out[i] = u16(v) end
  return table.concat(out)
end
F.u8, F.u16, F.u32, F.words = u8, u16, u32, words

-- Glyphs: a–z are 1–26, x0–x9 (reached by substitution only) 27–36.
local G, order, cps = {}, {}, {}
local function glyph(name, cp)
  G[name] = #order
  order[#order + 1] = name
  if cp then cps[#cps + 1] = { cp, G[name] } end
end
glyph(".notdef")
for i = 0, 25 do glyph(string.char(97 + i), 0x61 + i) end
for i = 0, 9 do glyph("x" .. i) end
F.codes = {
  acute = 0x301, grave = 0x300, below = 0x323, circle = 0x20DD, stem = 0x1D165, space = 0x20,
  zwj = 0x200D, zwnj = 0x200C, cgj = 0x34F, alf = 0x10900, bet = 0x10901, gaml = 0x10902,
  delt = 0x10903, he = 0x10904, wau = 0x10905, dotted = 0x25CC,
}
for _, n in ipairs { "acute", "grave", "below", "circle", "stem", "space", "zwj", "zwnj", "cgj",
  "alf", "bet", "gaml", "delt", "he", "wau", "dotted" } do glyph(n, F.codes[n]) end
-- More characters, for the cases of ../more: glyphs uXXXX, behind the others.
for _, cp in ipairs(EXTRA or {}) do
  local n = ("u%04X"):format(cp)
  F.codes[n] = cp
  glyph(n, cp)
end
F.G, F.order, F.count = G, order, #order

local function id(n) return type(n) == "string" and G[n] or n end
local function advance(g) return F.narrow and order[g + 1] == F.narrow and 0 or 500 + 10 * g end

-- Joins `head` (a list of 16-bit numbers and blobs) so that each blob becomes a
-- 16-bit offset from the start and its bytes follow. false is a null offset.
local function join(head)
  local at, out, tail = 2 * #head, {}, {}
  for i, v in ipairs(head) do
    if type(v) == "string" then
      out[i], tail[#tail + 1], at = u16(at), v, at + #v
    else
      out[i] = u16(v or 0)
    end
  end
  return table.concat(out) .. table.concat(tail)
end
F.join = join

local function names(t) -- a string of names, or a list
  if type(t) == "table" then return t end
  local out = {}
  for w in t:gmatch("%S+") do out[#out + 1] = w end
  return out
end

local function coverage(t)
  local ids, seen = {}, {}
  for _, n in ipairs(names(t)) do
    if not seen[n] then ids[#ids + 1], seen[n] = id(n), true end
  end
  table.sort(ids)
  return words { 1, #ids } .. words(ids)
end
F.coverage = coverage

-- { [class] = "names" }
local function classes(t)
  local rows = {}
  for class, list in pairs(t) do
    for _, n in ipairs(names(list)) do rows[#rows + 1] = { id(n), class } end
  end
  table.sort(rows, function(a, b) return a[1] < b[1] end)
  local out = { words { 2, #rows } }
  for _, r in ipairs(rows) do out[#out + 1] = words { r[1], r[1], r[2] } end
  return table.concat(out)
end
F.classes = classes

-- The keys of a map by glyph, in glyph order, and their coverage.
local function keyed(map)
  local keys = {}
  for k in pairs(map) do keys[#keys + 1] = k end
  table.sort(keys, function(a, b) return id(a) < id(b) end)
  return keys, coverage(keys)
end

local function push(list, more) for _, v in ipairs(more) do list[#list + 1] = v end return list end
local function ids(t)
  local out = {}
  for i, n in ipairs(names(t)) do out[i] = id(n) end
  return out
end

------------------------------------------------ subtables: { type, bytes }
-- Substitutions
function F.single(map)
  local keys, cov = keyed(map)
  local head = { 2, cov, #keys }
  for _, k in ipairs(keys) do head[#head + 1] = id(map[k]) end
  return { 1, join(head) }
end
function F.delta(list, d) return { 1, join { 1, coverage(list), d } } end
local function sets(kind)
  return function(map)
    local keys, cov = keyed(map)
    local head = { 1, cov, #keys }
    for _, k in ipairs(keys) do
      local g = ids(map[k])
      head[#head + 1] = words { #g } .. words(g)
    end
    return { kind, join(head) }
  end
end
F.multiple, F.alternate = sets(2), sets(3)
-- { { "a b c", "x1" }, ... }; rules of one first glyph keep their order.
function F.ligature(rules)
  local map = {}
  for _, r in ipairs(rules) do
    local g = ids(r[1])
    local set = map[names(r[1])[1]] or {}
    map[names(r[1])[1]] = set
    set[#set + 1] = words { id(r[2]), #g } .. words({ table.unpack(g, 2) })
  end
  local keys, cov = keyed(map)
  local head = { 1, cov, #keys }
  for _, k in ipairs(keys) do head[#head + 1] = join(push({ #map[k] }, map[k])) end
  return { 4, join(head) }
end
local function records(t)
  local out = { n = #t }
  for _, r in ipairs(t) do push(out, { r[1], r[2] }) end
  return out
end
-- Contexts; `kind` is 5 or 6 in GSUB and 7 or 8 in GPOS.
-- { "first rest...", { {position, lookup} ... } } per rule, by glyph. `count`
-- overrides the number of input glyphs, and `null` makes the rule's offset null.
function F.context(kind, rules)
  local map = {}
  for _, r in ipairs(rules) do
    local g = ids(r[1])
    local first = names(r[1])[1]
    local rec = records(r[2])
    map[first] = push(map[first] or {}, { not r.null and words { r.count or #g, rec.n } .. words({ table.unpack(g, 2) }) .. words(rec) })
  end
  local keys, cov = keyed(map)
  local head = { 1, cov, #keys }
  for _, k in ipairs(keys) do head[#head + 1] = join(push({ #map[k] }, map[k])) end
  return { kind, join(head) }
end
-- By coverage: back, input and ahead are lists of "names"; back is in text order.
function F.chain(kind, back, input, ahead, recs)
  local head = { 3, #back }
  for i = #back, 1, -1 do head[#head + 1] = coverage(back[i]) end
  head[#head + 1] = #input
  for _, c in ipairs(input) do head[#head + 1] = coverage(c) end
  head[#head + 1] = #ahead
  for _, c in ipairs(ahead) do head[#head + 1] = coverage(c) end
  local rec = records(recs)
  return { kind, join(push(push(head, { rec.n }), rec)) }
end
function F.reverse(map, back, ahead)
  local keys, cov = keyed(map)
  local head = { 1, cov, #back }
  for i = #back, 1, -1 do head[#head + 1] = coverage(back[i]) end
  head[#head + 1] = #ahead
  for _, c in ipairs(ahead) do head[#head + 1] = coverage(c) end
  head[#head + 1] = #keys
  for _, k in ipairs(keys) do head[#head + 1] = id(map[k]) end
  return { 8, join(head) }
end

-- Positions. A value is a table with any of x, y, w, h.
local fields = { "x", "y", "w", "h" }
local function format(v)
  local f = 0
  for i, k in ipairs(fields) do if v and v[k] then f = f | 1 << (i - 1) end end
  return f
end
local function value(f, v)
  local out = {}
  for i, k in ipairs(fields) do if f & 1 << (i - 1) ~= 0 then out[#out + 1] = v[k] or 0 end end
  return out
end
function F.adjust(list, v) return { 1, join(push({ 1, coverage(list), format(v) }, value(format(v), v))) } end
-- The same advance, plus a device table that adds `pixels` at every size from 1.
function F.device(list, w, pixels)
  return { 1, join { 1, coverage(list), 0x44, w, words { 1, 30, 1 } .. words { pixels * 0x5555, pixels * 0x5555, pixels * 0x5555, pixels * 0x5555 } } }
end
-- { { "a", "b", first, second }, ... }; all rows use the fields of the first row.
function F.pair(rows)
  local f1, f2, map = format(rows[1][3]), format(rows[1][4]), {}
  for _, r in ipairs(rows) do
    map[r[1]] = push(map[r[1]] or {}, { { id(r[2]), words(push(push({ id(r[2]) }, value(f1, r[3])), value(f2, r[4]))) } })
  end
  local keys, cov = keyed(map)
  local head = { 1, cov, f1, f2, #keys }
  for _, k in ipairs(keys) do
    table.sort(map[k], function(a, b) return a[1] < b[1] end)
    local s = u16(#map[k])
    for _, r in ipairs(map[k]) do s = s .. r[2] end
    head[#head + 1] = s
  end
  return { 2, join(head) }
end
-- first and second: { [class] = "names" }; rows[class1][class2] = { first, second }.
function F.pairs(cover, first, second, f1, f2, rows)
  local n2 = 0
  for _, r in ipairs(rows) do n2 = math.max(n2, #r) end
  local head = { 2, coverage(cover), f1, f2, classes(first), classes(second), #rows, n2 }
  for _, r in ipairs(rows) do for i = 1, n2 do
    push(head, value(f1, r[i][1] or {}))
    push(head, value(f2, r[i][2] or {}))
  end end
  return { 2, join(head) }
end
local function anchor(a) return a and words { 1, a[1], a[2] } end
-- { glyph = { entry = {x, y}, exit = {x, y} } }
function F.cursive(map)
  local keys, cov = keyed(map)
  local head = { 1, cov, #keys }
  for _, k in ipairs(keys) do push(head, { anchor(map[k].entry) or false, anchor(map[k].exit) or false }) end
  return { 3, join(head) }
end
local function marks(map)
  local keys, cov = keyed(map)
  local head = { #keys }
  for _, k in ipairs(keys) do push(head, { map[k][1], map[k][2] and anchor { map[k][2], map[k][3] } or false }) end
  return cov, join(head)
end
local function matrix(rows, n)
  local head = { #rows }
  for _, r in ipairs(rows) do for c = 1, n do head[#head + 1] = anchor(r[c]) or false end end
  return join(head)
end
-- marks: { glyph = {class, x, y} }; bases: { glyph = { {x, y}, ... by class } }
function F.attach(kind, m, bases, n)
  n = n or 1
  local mcov, marray = marks(m)
  local keys, cov = keyed(bases)
  local rows = {}
  for i, k in ipairs(keys) do rows[i] = bases[k] end
  if kind == 5 then
    local head = { #rows }
    for _, r in ipairs(rows) do head[#head + 1] = matrix(r, n) end
    return { 5, join { 1, mcov, cov, n, marray, join(head) } }
  end
  return { kind, join { 1, mcov, cov, n, marray, matrix(rows, n) } }
end

------------------------------------------------ the tables
local IGNORE = { base = 2, ligature = 4, mark = 8, rtl = 1 }
F.IGNORE = IGNORE
-- features: { { "calt", 1, 2 }, ... } with lookups counted from 0;
-- lookups: lists of subtables, with flag = number and set = mark filtering set.
function F.layout(features, lookups, variations)
  local index, flist, seen = { 0, 0xFFFF, #features }, u16(#features), {}
  table.sort(features, function(a, b) return a[1] < b[1] end)
  local at, body = 2 + 6 * #features, ""
  for i, f in ipairs(features) do
    index[#index + 1] = i - 1
    flist = flist .. f[1] .. u16(at + #body)
    body = body .. words { 0, #f - 1 } .. words { table.unpack(f, 2) }
  end
  flist = flist .. body
  local script = words { 4, 0 } .. words(index)
  local scripts = words { 1 } .. "DFLT" .. u16(8) .. script
  local list = { #lookups }
  for _, l in ipairs(lookups) do
    local flag = l.flag or 0
    if l.set then flag = flag | 0x10 end
    local n = #l
    local head, at2, tail = { l.kind or l[1][1], flag, n }, 6 + 2 * n + (l.set and 2 or 0), ""
    for _, s in ipairs(l) do head[#head + 1], tail = at2 + #tail, tail .. s[2] end
    if l.set then head[#head + 1] = l.set end
    list[#list + 1] = words(head) .. tail
  end
  local lookuplist = join(list)
  local start = variations and 14 or 10
  local head = words { 1, variations and 1 or 0, start, start + #scripts, start + #scripts + #flist }
  if variations then head = head .. u32(start + #scripts + #flist + #lookuplist) end
  return head .. scripts .. flist .. lookuplist .. (variations or "")
end

-- Feature variations: { { conditions, { [feature index] = {lookup, ...} } }, ... }.
-- conditions: false for a null condition set, or a list of { axis, min, max } in
-- normalised units, where false is a null condition.
function F.variations(records)
  local head, tail = u16(1) .. u16(0) .. u32(#records), ""
  local base = 8 + 8 * #records
  for _, r in ipairs(records) do
    local set
    if r[1] then
      local at, body = 2 + 4 * #r[1], ""
      set = u16(#r[1])
      for _, c in ipairs(r[1]) do
        set = set .. u32(c and at + #body or 0)
        if c then
          local function f(v) return math.floor(v * 16384) end
          body = body .. words { c.format or 1, c[1], f(c[2]), f(c[3]) }
        end
      end
      set = set .. body
    end
    local keys = {}
    for k in pairs(r[2]) do keys[#keys + 1] = k end
    table.sort(keys)
    local subs, body = words { 1, 0, #keys }, ""
    for _, k in ipairs(keys) do
      subs = subs .. u16(k) .. u32(6 + 6 * #keys + #body)
      body = body .. words { 0, #r[2][k] } .. words(r[2][k])
    end
    subs = subs .. body
    local cond = set and base + #tail or 0
    tail = tail .. (set or "")
    head = head .. u32(cond) .. u32(base + #tail)
    tail = tail .. subs
  end
  return head .. tail
end

-- classes: { [class] = "names" }; attach likewise; sets: { "names", ... }
function F.gdef(class, attach, sets)
  local head = { 1, sets and 2 or 0, class and classes(class) or false, false, false, attach and classes(attach) or false }
  if sets then
    local covs, at = {}, 4 + 4 * #sets
    local s = words { 1, #sets }
    for i, t in ipairs(sets) do covs[i] = coverage(t); s = s .. u32(at); at = at + #covs[i] end
    head[#head + 1] = s .. table.concat(covs)
  end
  return join(head)
end

-- `kern`. Subtables: { rows =, bits =, format =, body =, length = }; `apple` is for
-- Apple's header, whose bits are the high byte of its coverage field.
function F.kern(subs, apple)
  local out = apple and u32(0x10000) .. u32(#subs) or words { 0, #subs }
  for _, s in ipairs(subs) do
    local body = s.body
    if not body then
      local rows = {}
      for i, r in ipairs(s.rows) do rows[i] = words { id(r[1]), id(r[2]), r[3] } end
      table.sort(rows)
      local n, p, e = #rows, 1, 0
      while p * 2 <= n do p, e = p * 2, e + 1 end
      body = words { n, p * 6, e, (n - p) * 6 } .. table.concat(rows)
    end
    if apple then
      out = out .. u32(s.length or 8 + #body) .. u8(s.bits or 0) .. u8(s.format or 0) .. u16(0) .. body
    else
      out = out .. words { 0, s.length or 6 + #body } .. u8(s.format or 0) .. u8(s.bits or 1) .. body
    end
  end
  return out
end

local function common()
  local n, metrics, loca, glyf = #order, {}, { u16(0) }, ""
  for g = 0, n - 1 do
    metrics[g + 1] = words { advance(g), 0 }
    -- One triangle: (0, 0), (advance, 0), (100, 500).
    glyf = pad(glyf .. words { 1, 0, 0, advance(g), 500, 2, 0 } .. u8(1):rep(3)
      .. words { 0, advance(g), 100 - advance(g), 0, 0, 500 })
    loca[g + 2] = u16(#glyf // 2)
  end
  -- F.lent: the characters of one face alone, each with the glyph that it lends.
  local all, groups = { table.unpack(cps) }, {}
  for cp, name in pairs(F.lent or {}) do all[#all + 1] = { cp, G[name] } end
  table.sort(all, function(a, b) return a[1] < b[1] end)
  for _, c in ipairs(all) do
    if order[c[2] + 1] ~= F.without then groups[#groups + 1] = u32(c[1]) .. u32(c[1]) .. u32(c[2]) end
  end
  local post, index = "", {}
  for i, name in ipairs(order) do
    index[i] = 257 + i
    post = post .. u8(#name) .. name
  end
  return {
    head = words { 1, 0, 1, 0 } .. u32(0) .. u32(0x5F0F3CF5) .. words { 0, 1000 } .. ("\0"):rep(16)
      .. words { 0, 0, 1000, 1000, 0, 8, 2, 0, 0 },
    hhea = words { 1, 0, 800, -200, 0, 1000, 0, 0, 1000, 1, 0, 0, 0, 0, 0, 0, 0, n },
    maxp = words { 1, 0, n, 3, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 },
    hmtx = table.concat(metrics),
    loca = table.concat(loca),
    glyf = glyf,
    cmap = words { 0, 1, 3, 10 } .. u32(12) .. words { 12, 0 } .. u32(16 + 12 * #groups)
      .. u32(0) .. u32(#groups) .. table.concat(groups),
    post = u32(0x20000) .. ("\0"):rep(28) .. words { n } .. words(index) .. post,
  }
end

function F.write(path, extra)
  local tables = common()
  for tag, data in pairs(extra) do tables[tag] = data end
  local tags = {}
  for tag in pairs(tables) do tags[#tags + 1] = tag end
  table.sort(tags)
  local n, p, e = #tags, 1, 0
  while p * 2 <= n do p, e = p * 2, e + 1 end
  local dir, at, body = u32(0x10000) .. words { n, p * 16, e, (n - p) * 16 }, 12 + 16 * n, ""
  for _, tag in ipairs(tags) do
    local d = tables[tag]
    dir = dir .. tag .. u32(0) .. u32(at) .. u32(#d)
    d = pad(d)
    body, at = body .. d, at + #d
  end
  local f = assert(io.open(path, "wb"))
  f:write(dir, body)
  f:close()
end

return F
