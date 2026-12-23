-- LC_ALL=C lua make.lua <hb-shape 15.2.0>: writes the fonts and the cases of
-- cases.lua, as ../engine/make.lua does, with fonts that have more characters.
EXTRA = {
  0x28, 0x29, 0x31, 0x32, 0x628, 0x712, 0x7CA, 0x2003, 0x2006, 0x2014, 0x2044, 0x3000, 0x3002,
  0xFE12, 0xFE31, 0xFE35, 0xFE36, 0xFF08, 0xFF09,
}
CASES = { "cases" }
dofile((arg[0]:match("^(.*/)") or "./") .. "../engine/make.lua")
