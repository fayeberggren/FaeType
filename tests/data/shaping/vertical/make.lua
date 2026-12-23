-- LC_ALL=C lua make.lua <hb-shape 15.2.0>: writes the fonts and the cases of
-- cases.lua, as ../engine/make.lua does, with fonts that have more characters.
EXTRA = {
  0x28, 0x29, 0x31, 0x32, 0x2044, 0x3000, 0x2003, 0x2006, 0x628, 0x64E, 0x712, 0x7CA, 0x3042, 0x3001, 0x3099,
  0xD15, 0xD4D, 0x182D,
}
CASES = { "cases" }
dofile((arg[0]:match("^(.*/)") or "./") .. "../engine/make.lua")
