"""Writes fontTools' static instances of a variable COLRv1 font for
tests/color.rs.

Usage: python3 -I tools/colr-instances.py FONTTOOLS_LIB FONT OUT

For each axis of FONT, at its minimum and at its maximum with the other
axes at their defaults, writes OUT/TAG=VALUE.ttf: fontTools' instancer's
full instance at that location, its COLR paints with their deltas applied.
VALUE is the user coordinate, as Python's repr of the float writes it. An
extreme whose instance a static font cannot hold is replaced by the
halfway value, and one whose halfway value cannot be held either is
skipped; both are printed.
"""

import os
import sys

sys.path.insert(0, sys.argv[1])

from fontTools.ttLib import TTFont  # noqa: E402
from fontTools.varLib import instancer  # noqa: E402


def main():
    font_path, out = sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    axes = TTFont(font_path)["fvar"].axes
    defaults = {axis.axisTag: axis.defaultValue for axis in axes}
    for axis in axes:
        for extreme in (axis.minValue, axis.maxValue):
            if extreme == axis.defaultValue:
                continue
            # An extreme whose instance needs a value a static table
            # cannot hold, such as a stop offset past F2DOT14's range,
            # falls back to halfway from the default.
            for value in (extreme, (extreme + axis.defaultValue) / 2):
                location = dict(defaults, **{axis.axisTag: value})
                try:
                    font = instancer.instantiateVariableFont(TTFont(font_path), location)
                    font.save(os.path.join(out, "%s=%r.ttf" % (axis.axisTag, value)))
                    break
                except (AssertionError, OverflowError, ValueError) as error:
                    print("%s=%r has no static instance: %r" % (axis.axisTag, value, error))


main()
