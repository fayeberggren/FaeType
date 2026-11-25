"""Writes reference outlines with fontTools for tests/outlines.rs.

Usage: python3 -I tools/outline-reference.py FONTTOOLS_LIB OUT NAME=DIR...

For each TrueType or OpenType file in each directory DIR, at most 1 MiB,
writes OUT/NAME/<file name>.txt: for each face, at the
default location, at each named instance, and at each axis's minimum and
maximum with the others at their defaults, every glyph's advance and its
outline in font units, components decomposed, as fontTools' glyph set at
that location draws it. Lines:

    face INDEX
    location TAG=VALUE ...      (user coordinates, each tag's four bytes in
                                hex; none at the default)
    glyph ID ADVANCE
    M x y | L x y | Q x1 y1 x y | C x1 y1 x2 y2 x y | Z
    error MESSAGE               (fontTools could not draw the glyph)

A face fontTools cannot open is written as "face INDEX" and an error line.
"""

import os
import sys

sys.path.insert(0, sys.argv[1])

from fontTools.pens.basePen import BasePen  # noqa: E402
from fontTools.ttLib import TTCollection, TTFont  # noqa: E402

MAX_SIZE = 1 << 20


def number(value):
    """`value` with nine significant digits. O(1)."""
    return format(float(value), ".9g")


class Recorder(BasePen):
    """Records segments, with quadratic runs split at implied points; each
    drawing call is O(1)."""

    def __init__(self, glyph_set, out):
        super().__init__(glyph_set)
        self.out = out

    def _moveTo(self, p):
        self.out.append("M %s %s" % (number(p[0]), number(p[1])))

    def _lineTo(self, p):
        self.out.append("L %s %s" % (number(p[0]), number(p[1])))

    def _qCurveToOne(self, p1, p2):
        self.out.append("Q %s" % " ".join(number(v) for v in (*p1, *p2)))

    def _curveToOne(self, p1, p2, p3):
        self.out.append("C %s" % " ".join(number(v) for v in (*p1, *p2, *p3)))

    def _closePath(self):
        self.out.append("Z")

    def _endPath(self):
        self.out.append("Z")


def locations(font):
    """The default, each named instance, and each axis's extremes. O(a + i)
    for a axes and i named instances."""
    if "fvar" not in font:
        return [{}]
    axes = font["fvar"].axes
    found = [{}]
    for instance in font["fvar"].instances[:8]:
        found.append(dict(instance.coordinates))
    for axis in axes:
        for value in (axis.minValue, axis.maxValue):
            if value != axis.defaultValue:
                found.append({axis.axisTag: value})
    return found


def dump_face(font, out):
    """Appends every glyph at every location to `out`. O(l × g × s) for l
    locations, g glyphs, and s segments per glyph."""
    glyph_order = font.getGlyphOrder()
    for location in locations(font):
        out.append(
            "location "
            + " ".join(
                "%s=%s" % (tag.encode("latin-1").hex(), number(value))
                for tag, value in location.items()
            )
        )
        glyph_set = font.getGlyphSet(location=location or None)
        for gid, name in enumerate(glyph_order):
            lines = []
            try:
                glyph = glyph_set[name]
                glyph.draw(Recorder(glyph_set, lines))
                out.append("glyph %d %s" % (gid, number(glyph.width)))
                out.extend(lines)
            except Exception as error:  # fontTools rejects the glyph
                out.append("glyph %d 0" % gid)
                out.append("error %s" % str(error).replace("\n", " ")[:200])


def dump(path, out_path):
    """Writes the reference of the font file `path`. O(faces × dump_face)."""
    out = []
    with open(path, "rb") as file:
        tag = file.read(4)
    if tag == b"ttcf":
        try:
            faces = list(TTCollection(path, lazy=True).fonts)
        except Exception as error:
            faces = [error]
    else:
        try:
            faces = [TTFont(path, lazy=True)]
        except Exception as error:
            faces = [error]
    for index, font in enumerate(faces):
        out.append("face %d" % index)
        if isinstance(font, Exception):
            out.append("error %s" % str(font).replace("\n", " ")[:200])
            continue
        try:
            dump_face(font, out)
        except Exception as error:
            out.append("error %s" % str(error).replace("\n", " ")[:200])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as file:
        file.write("\n".join(out) + "\n")


def main():
    """Writes the references of every font file named. O(files × dump)."""
    out_dir = sys.argv[2]
    for argument in sys.argv[3:]:
        name, directory = argument.split("=", 1)
        for entry in sorted(os.listdir(directory)):
            path = os.path.join(directory, entry)
            if not entry.lower().endswith((".ttf", ".otf", ".ttc", ".otc")):
                continue
            if os.path.getsize(path) > MAX_SIZE:
                continue
            dump(path, os.path.join(out_dir, name, entry + ".txt"))


main()
