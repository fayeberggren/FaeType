-- LC_ALL=C lua make.lua <hb-shape 15.2.0>: writes the fonts into fonts/
-- and the cases, with that program's output as the expected output, into tests/,
-- but for the cases that state FæType's own.
local here = arg[0]:match("^(.*/)") or "./"
package.path = here .. "?.lua;" .. here .. "../engine/?.lua;" .. package.path
F = require "font"
G = F.G
local shaper = assert(arg[1], "path of hb-shape")
local file, count, font = nil, 0, nil

local function run(command)
  local p = assert(io.popen(command))
  local out = p:read("a")
  assert(p:close(), command)
  return (out:gsub("%s+$", ""))
end

local function write(...) file:write(...) end
function group(name)
  if file then file:close() end
  file = assert(io.open(here .. "tests/" .. name .. ".tests", "w"))
end
function note(text) write("# ", text, "\n") end
function face(name, tables)
  font = "../fonts/" .. name .. ".ttf"
  F.write(here .. "fonts/" .. name .. ".ttf", tables)
end

-- text: letters stand for themselves, words for F.codes, U+… for themselves.
-- own: what FæType gives by a rule of its own, worked out by hand, where that differs
-- from the program's output; why: that rule, for the line above the case.
function case(text, options, own, why)
  options = options or "--show-flags"
  options = options:gsub("%s+$", "")
  local cp = {}
  for w in text:gmatch("%S+") do
    if F.codes[w] then cp[#cp + 1] = ("U+%04X"):format(F.codes[w])
    elseif w:match("^U%+") then cp[#cp + 1] = w
    else for ch in w:gmatch(".") do cp[#cp + 1] = ("U+%04X"):format(ch:byte()) end end
  end
  local list = table.concat(cp, ",")
  local out = run(("%s %s %s -u %s"):format(shaper, options, here .. "tests/" .. font, list))
  if own then
    assert(out ~= own, "no difference: " .. font)
    write("# FæType's own: ", assert(why, font), "\n")
    out = own
  end
  write(font, ";", options, ";", list, ";", out == "" and "[]" or out, "\n")
  count = count + 1
end

for _, f in ipairs(CASES or { "cases-substitution", "cases-position" }) do dofile(here .. f .. ".lua") end
file:close()
print(count .. " cases")
