-- LC_ALL=C lua make.lua <hb-shape 15.2.0>: writes the fonts and the cases of
-- cases.lua, as ../engine/make.lua does.
CASES = { "cases" }
dofile((arg[0]:match("^(.*/)") or "./") .. "../engine/make.lua")
