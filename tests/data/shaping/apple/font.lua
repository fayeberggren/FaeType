-- Writes the small fonts of the cases. Everything here follows Apple's and
-- OpenType's published table layouts; a case may override any field to be wrong.
local F = {}

local function u8(n) return string.pack(">I1", n & 0xFF) end
local function u16(n) return string.pack(">I2", n & 0xFFFF) end
local function u32(n) return string.pack(">I4", n & 0xFFFFFFFF) end
local function pad(s, to) return s .. ("\0"):rep(-#s % (to or 4)) end
local function words(t)
  local out = {}
  for i, v in ipairs(t) do out[i] = u16(v) end
  return table.concat(out)
end
F.u8, F.u16, F.u32, F.pad, F.words = u8, u16, u32, pad, words

-- The glyphs that every font here holds. Advance: 500 + 10 × id; marks 200.
local G, order, cps = {}, {}, {}
local function glyph(name, cp)
  G[name] = #order
  order[#order + 1] = name
  if cp then cps[#cps + 1] = { cp, G[name] } end
end
glyph(".notdef")
for i = 0, 7 do glyph(string.char(97 + i), 0x61 + i) end -- a–h: 1–8
for i = 0, 7 do glyph(string.char(65 + i), 0x41 + i) end -- A–H: 9–16
glyph("acute", 0x301) -- 17, a mark
glyph("space", 0x20) -- 18
for i = 1, 6 do glyph("x" .. i) end -- 19–24, reached by substitution only
for i, n in ipairs { "alef", "bet", "gimel", "dalet" } do glyph(n, 0x5CF + i) end -- 25–28
glyph("hiriq", 0x5B4) -- 29, a mark
glyph("zwj", 0x200D) -- 30
F.G, F.order = G, order
F.count = #order
local marks = { acute = true, hiriq = true }
local function advance(id)
  if marks[order[id + 1]] then return 200 end
  if order[id + 1] == "zwj" then return 40 end
  return 500 + 10 * id
end

local function sorted(map)
  local keys = {}
  for k in pairs(map) do keys[#keys + 1] = type(k) == "string" and G[k] or k end
  table.sort(keys)
  local out = {}
  for i, k in ipairs(keys) do
    local v = map[k] or map[order[k + 1]]
    out[i] = { k, type(v) == "string" and G[v] or v }
  end
  return out
end

local function search_header(size, n)
  local p, e = 1, 0
  while p * 2 <= n do p, e = p * 2, e + 1 end
  return words { size, n, p * size, e, (n - p) * size }
end

-- An AAT lookup of 16-bit values from { glyph name or id = value or glyph name }.
function F.lookup(format, map)
  local s = sorted(map)
  if format == 0 then
    local t = {}
    for i = 1, F.count do t[i] = 0 end
    for _, e in ipairs(s) do t[e[1] + 1] = e[2] end
    return words { 0 } .. words(t)
  elseif format == 2 then
    local t = {}
    for i, e in ipairs(s) do t[i] = words { e[1], e[1], e[2] } end
    return words { 2 } .. search_header(6, #s) .. table.concat(t) .. words { 0xFFFF, 0xFFFF, 0 }
  elseif format == 4 then
    local t, values, at = {}, {}, 12 + 6 * (#s + 1)
    for i, e in ipairs(s) do
      t[i] = words { e[1], e[1], at + 2 * (i - 1) }
      values[i] = u16(e[2])
    end
    return words { 4 } .. search_header(6, #s) .. table.concat(t) .. words { 0xFFFF, 0xFFFF, 0 }
      .. table.concat(values)
  elseif format == 6 then
    local t = {}
    for i, e in ipairs(s) do t[i] = words(e) end
    return words { 6 } .. search_header(4, #s) .. table.concat(t) .. words { 0xFFFF, 0 }
  elseif format == 8 or format == 10 then
    local first, last = s[1][1], s[#s][1]
    local t = {}
    for i = 1, last - first + 1 do t[i] = 0 end
    for _, e in ipairs(s) do t[e[1] - first + 1] = e[2] end
    local head = format == 8 and words { 8, first, #t } or words { 10, 2, first, #t }
    return head .. words(t)
  end
end

-- An extended state table. m: n (classes), class {glyph = class}, states (rows of
-- entry numbers), entries (rows of words); extra: blobs whose offsets follow the
-- header, each a string, a function of its own offset, or { flags to add to the
-- offset, blob }.
function F.stx(m, extra)
  extra = extra or {}
  local head = 16 + 4 * #extra
  local class = pad(F.lookup(m.format or 6, m.class))
  local states = {}
  for i, r in ipairs(m.states) do states[i] = words(r) end
  states = pad(table.concat(states))
  local entries = {}
  for i, e in ipairs(m.entries) do entries[i] = words(e) end
  entries = pad(table.concat(entries))
  local o1 = head
  local o2 = o1 + #class
  local o3 = o2 + #states
  local at = o3 + #entries
  local offsets, tail = {}, {}
  for i, blob in ipairs(extra) do
    local high = 0
    if type(blob) == "table" then high, blob = blob[1], blob[2] end
    if type(blob) == "function" then blob = blob(at) end
    offsets[i] = u32(high | at)
    tail[i] = pad(blob)
    at = at + #tail[i]
  end
  return u32(m.n) .. u32(o1) .. u32(o2) .. u32(o3) .. table.concat(offsets) .. class .. states
    .. entries .. table.concat(tail)
end

local function feature_rows(rows)
  local t = {}
  for i, f in ipairs(rows or {}) do t[i] = words { f[1], f[2] } .. u32(f[3]) .. u32(f[4]) end
  return table.concat(t)
end

-- morx: { version, chains = { { default, features = {{type, setting, enable,
-- disable}}, { kind, body, flags, coverage, length } ... } } }; a chain given
-- directly stands for a table of one chain.
function F.morx(t)
  if not t.chains then t = { version = t.version, tail = t.tail, chains = { t } } end
  local chains = {}
  for i, c in ipairs(t.chains) do
    local subs = {}
    for j, s in ipairs(c) do
      local body = pad(s[2])
      subs[j] = u32(s.length or 12 + #body) .. u32((s.coverage or 0) | s[1]) .. u32(s.flags or 1)
        .. body
    end
    local rest = feature_rows(c.features) .. table.concat(subs)
    chains[i] = u32(c.default or 1) .. u32(c.length or 16 + #rest)
      .. u32(c.nfeatures or #(c.features or {})) .. u32(c.count or #c) .. rest
  end
  return words { t.version or 2, 0 } .. u32(t.nchains or #chains) .. table.concat(chains)
    .. (t.tail or "")
end

-- Apple's kern: 32-bit version, subtables with a coverage of 16 bits.
function F.kern(t)
  local subs = {}
  for i, s in ipairs(t) do
    local body = pad(s[2])
    subs[i] = u32(8 + #body) .. words { (s.coverage or 0) | s[1], 0 } .. body
  end
  return u32(0x10000) .. u32(#subs) .. table.concat(subs)
end

-- Pair kerning of format 0, { {left, right, value} ... }.
function F.pairs(rows)
  local t = {}
  for i, r in ipairs(rows) do t[i] = words { G[r[1]], G[r[2]], r[3] } end
  table.sort(t)
  local n, p, e = #t, 1, 0
  while p * 2 <= n do p, e = p * 2, e + 1 end
  return words { n, p * 6, e, (n - p) * 6 } .. table.concat(t)
end

-- feat: { { type, flags, { settings } } ... }
function F.feat(t)
  local at, rows, settings = 12 + 12 * #t, {}, {}
  for i, f in ipairs(t) do
    rows[i] = words { f[1], #f[3] } .. u32(at) .. words { f[2], 256 }
    for _, s in ipairs(f[3]) do settings[#settings + 1] = words { s, 256 } end
    at = at + 4 * #f[3]
  end
  return words { t.version or 1, 0, #t, 0 } .. u32(0) .. table.concat(rows) .. table.concat(settings)
end

function F.ltag(t)
  local at, rows, text = 12 + 4 * #t, {}, {}
  for i, s in ipairs(t) do
    rows[i], text[i], at = words { at, #s }, s, at + #s
  end
  return u32(1) .. u32(0) .. u32(#t) .. table.concat(rows) .. table.concat(text)
end

-- GSUB or GPOS of one lookup under one feature, for DFLT and latn alike.
function F.layout(feature, kind, subtable, flag)
  local script = words { 4, 0 } .. words { 0, 0xFFFF, 1, 0 }
  local scripts = words { 2 } .. "DFLT" .. u16(14) .. "latn" .. u16(14) .. script
  local features = words { 1 } .. feature .. words { 8, 0, 1, 0 }
  local lookups = words { 1, 4, kind, flag or 0, 1, 8 } .. subtable
  local a, b = 10 + #scripts, 10 + #scripts + #features
  return words { 1, 0, 10, a, b } .. scripts .. features .. lookups
end
local function coverage(names)
  local ids = {}
  for i, n in ipairs(names) do ids[i] = G[n] end
  table.sort(ids)
  return words { 1, #ids } .. words(ids)
end
-- One glyph to one glyph (GSUB type 1); every glyph of names by one x advance (GPOS type 1).
function F.single(from, to) return words { 2, 8, 1, G[to] } .. coverage { from } end
function F.adjust(names, x) return words { 1, 8, 4, x } .. coverage(names) end

function F.gdef(classes)
  local t = {}
  for i = 1, F.count do t[i] = 0 end
  for name, class in pairs(classes) do t[G[name] + 1] = class end
  return words { 1, 0, 12, 0, 0, 0 } .. words { 1, 0, F.count } .. words(t)
end

local function common()
  local n = F.count
  local metrics, loca, glyf = {}, { u16(0) }, ""
  for id = 0, n - 1 do
    metrics[id + 1] = words { advance(id), 0 }
    -- One triangle: (0, 0), (advance, 0), (100 + 10 × id, 500 + 10 × id).
    local x, y = 100 + 10 * id, 500 + 10 * id
    glyf = pad(glyf .. words { 1, 0, 0, math.max(advance(id), x), y, 2, 0 } .. u8(1):rep(3)
      .. words { 0, advance(id), x - advance(id), 0, 0, y })
    loca[id + 2] = u16(#glyf // 2)
  end
  local groups = {}
  table.sort(cps, function(a, b) return a[1] < b[1] end)
  for i, c in ipairs(cps) do groups[i] = u32(c[1]) .. u32(c[1]) .. u32(c[2]) end
  local cmap = words { 0, 1, 3, 10 } .. u32(12) .. words { 12, 0 } .. u32(16 + 12 * #groups)
    .. u32(0) .. u32(#groups) .. table.concat(groups)
  local names, index = "", {}
  for i, name in ipairs(order) do
    index[i] = 257 + i
    names = names .. u8(#name) .. name
  end
  return {
    head = words { 1, 0, 1, 0 } .. u32(0) .. u32(0x5F0F3CF5) .. words { 0, 1000 } .. ("\0"):rep(16)
      .. words { 0, 0, 1000, 1000, 0, 8, 2, 0, 0 },
    hhea = words { 1, 0, 800, -200, 0, 1000, 0, 0, 1000, 1, 0, 0, 0, 0, 0, 0, 0, n },
    maxp = words { 1, 0, n, 3, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 },
    hmtx = table.concat(metrics),
    loca = table.concat(loca),
    glyf = glyf,
    cmap = cmap,
    post = u32(0x20000) .. ("\0"):rep(28) .. words { n } .. words(index) .. names,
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
  local dir = u32(0x10000) .. words { n, p * 16, e, (n - p) * 16 }
  local at, body = 12 + 16 * n, ""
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
