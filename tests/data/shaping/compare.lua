-- lua compare.lua <hb-shape 15.2.0> <target/data/harfbuzz>: gives every case to
-- that program and compares its output with the expected one. A case below a line
-- that begins with MARK is FæType's own and must differ; every other one must not.
-- Prints each case that breaks this, and the counts. Takes O(cases) runs.
local MARK = "# FæType's own: "
local here = arg[0]:match("^(.*/)") or "./"
local shaper = assert(arg[1], "path of hb-shape")
local data = assert(arg[2], "path of target/data/harfbuzz")

local function output(command)
  local p = assert(io.popen(command))
  local out = p:read("a"):gsub("%s+$", "")
  p:close()
  return out == "" and "[]" or out
end

local cases, own, wrong = 0, 0, 0
local files = assert(io.popen(("find '%s' -path '*/tests/*.tests' | LC_ALL=C sort"):format(here)))
for file in files:lines() do
  local folder, marked, number = file:match("^(.*/)"), false, 0
  for line in io.lines(file) do
    number = number + 1
    if line:sub(1, #MARK) == MARK then
      marked = true
    elseif line:match("^[^#]") then
      local font, options, text, expected = line:match("^([^;]*);([^;]*);([^;]*);(.*)$")
      local theirs
      font, theirs = font:gsub("^.*target/data/harfbuzz", data)
      font = theirs > 0 and font or folder .. font
      local out = output(("'%s' %s '%s' -u '%s' 2>&1"):format(shaper, options, font, text))
      cases, own = cases + 1, own + (marked and 1 or 0)
      if (out ~= expected) ~= marked then
        wrong = wrong + 1
        print(("%s:%d: %s\n  %s\n  %s"):format(file, number, marked and "does not differ" or "differs", expected, out))
      end
      marked = false
    end
  end
end
files:close()
print(("%d cases, %d of them FæType's own, %d wrong"):format(cases, own, wrong))
