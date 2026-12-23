-- lua make.lua <hb-shape 15.2.0>: writes the fonts into fonts/ and the cases,
-- with that program's output as the expected output, into tests/, but for the
-- cases that state FæType's own.
local here = arg[0]:match("^(.*/)") or "./"
package.path = here .. "?.lua;" .. package.path
F = require "font"
G = F.G
local shaper = assert(arg[1], "path of hb-shape")
local file, count = nil, 0

local function run(command)
  local p = assert(io.popen(command))
  local out = p:read("a")
  p:close()
  return (out:gsub("%s+$", ""))
end

local codes = {
  acute = 0x301, space = 0x20, alef = 0x5D0, bet = 0x5D1, gimel = 0x5D2, dalet = 0x5D3,
  hiriq = 0x5B4, zwj = 0x200D,
}

local function write(...) file:write(...) end
function group(name)
  if file then file:close() end
  file = assert(io.open(here .. "tests/" .. name .. ".tests", "w"))
end
function note(text) write("# ", text, "\n") end

local font
function face(name, tables)
  font = name
  F.write(here .. "fonts/" .. name .. ".ttf", tables)
end

-- own: what FæType gives by a rule of its own, worked out by hand, where that differs
-- from the program's output; why: that rule, for the line above the case.
function case(text, options, own, why)
  options = options or ""
  local cp = {}
  for w in text:gmatch("%S+") do
    if codes[w] then cp[#cp + 1] = ("U+%04X"):format(codes[w])
    elseif w:match("^U%+") then cp[#cp + 1] = w
    else for ch in w:gmatch(".") do cp[#cp + 1] = ("U+%04X"):format(ch:byte()) end end
  end
  local path = "../fonts/" .. font .. ".ttf"
  local list = table.concat(cp, ",")
  local out = run(("%s %s %s -u %s"):format(shaper, options, here .. "tests/" .. path, list))
  if out == "" then out = "[]" end -- hb-shape prints an empty line for a run without glyphs
  if own then
    assert(out ~= own, "no difference: " .. font)
    write("# FæType's own: ", assert(why, font), "\n")
  end
  write(path, ";", options, ";", list, ";", own or out, "\n")
  count = count + 1
end

-- Bodies of subtables.
u32, words, stx, lookup = F.u32, F.words, F.stx, F.lookup
NONE, LAST, STORE = 0xFFFF, 0x80000000, 0x40000000
FLAGS = "--show-flags"
VERTICAL, BACK, ALL, LOGICAL = 0x80000000, 0x40000000, 0x20000000, 0x10000000

function with(s, more)
  for k, v in pairs(more) do s[k] = v end
  return s
end
local function ids(list)
  local out = {}
  for i, n in ipairs(list) do out[i] = type(n) == "string" and G[n] or n end
  return words(out)
end
function plain(map, format) return { 4, lookup(format or 6, map) } end
function contextual(m, tables)
  return { 1, stx(m, { function()
    local at, head, body = 4 * #tables, {}, ""
    for i, t in ipairs(tables) do
      if type(t) == "table" then t = lookup(6, t) end
      head[i], body = u32(at + #body), body .. F.pad(t)
    end
    return table.concat(head) .. body
  end }) }
end
function rearrange(m) return { 0, stx(m) } end
function insertion(m, list) return { 5, stx(m, { ids(list) }) } end
function ligature(m, actions, components, ligatures)
  local a = ""
  for _, v in ipairs(actions) do a = a .. u32(v) end
  return { 2, stx(m, { a, words(components), ids(ligatures) }) }
end
-- The action that reads component table entry `at` for glyph `name`, plus flags.
function component(name, at, flags) return (at - G[name]) & 0x3FFFFFFF | (flags or 0) end

dofile(here .. "cases.lua")
dofile(here .. "cases-malformed.lua")
file:close()
print(count .. " cases")
