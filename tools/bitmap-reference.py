"""Writes reference bitmap glyph records with fontTools for tests/bitmaps.rs.

Usage: python3 -I tools/bitmap-reference.py FONTTOOLS_LIB OUT NAME=DIR...

For each TrueType file in each directory DIR, at most 1 MiB, with a CBDT or
sbix table that fontTools opens, writes OUT/NAME/<file name>.txt, one line
per PNG record of every CBDT strike and per record of every sbix strike, as
fontTools decompiles it:

    cbdt STRIKE PPEMX PPEMY GLYPH FORMAT WIDTH HEIGHT X Y ADVANCE SHA256
                                (horizontal bearings and advance, and the
                                PNG data's SHA-256 in hex)
    sbix PPEM GLYPH TYPE X Y SHA256
                                (the record's own origin offsets, its type
                                with spaces as underscores, and its data; a
                                dupe's data is its glyph ID)
    contours GLYPH XMIN YMIN    (each glyph with contours in glyf)
"""

import hashlib
import os
import sys

sys.path.insert(0, sys.argv[1])

from fontTools.ttLib import TTFont  # noqa: E402

MAX_SIZE = 1 << 20


def located_metrics(bitmap, subtable):
    """The record's own metrics, else its index subtable's; O(1)."""
    metrics = getattr(bitmap, "metrics", None) or subtable.metrics
    if hasattr(metrics, "horiBearingX"):
        return (metrics.width, metrics.height, metrics.horiBearingX,
                metrics.horiBearingY, metrics.horiAdvance)
    return (metrics.width, metrics.height, metrics.BearingX, metrics.BearingY,
            metrics.Advance)


def cbdt_lines(font):
    """One line per PNG record of each strike; O(records)."""
    lines = []
    for index, strike in enumerate(font["CBLC"].strikes):
        size = strike.bitmapSizeTable
        glyphs = font["CBDT"].strikeData[index]
        for subtable in strike.indexSubTables:
            if subtable.imageFormat not in (17, 18, 19):
                continue
            for name in subtable.names:
                bitmap = glyphs[name]
                image = bitmap.imageData
                width, height, x, y, advance = located_metrics(bitmap, subtable)
                lines.append(" ".join(str(v) for v in (
                    "cbdt", index, size.ppemX, size.ppemY, font.getGlyphID(name),
                    subtable.imageFormat, width, height, x, y, advance,
                    hashlib.sha256(image).hexdigest())))
    return lines


def sbix_lines(font):
    """One line per record of each strike; O(records)."""
    lines = []
    table = font["sbix"]
    for strike in table.strikes.values():
        for name, glyph in strike.glyphs.items():
            if glyph.graphicType is None:
                continue
            if glyph.graphicType == "dupe":
                data = font.getGlyphID(glyph.referenceGlyphName).to_bytes(2, "big")
            else:
                data = glyph.imageData
            lines.append(" ".join(str(v) for v in (
                "sbix", strike.ppem, font.getGlyphID(name),
                glyph.graphicType.replace(" ", "_"), glyph.originOffsetX,
                glyph.originOffsetY, hashlib.sha256(data).hexdigest())))
    return lines


def contour_lines(font):
    """Each glyph with contours and its lower-left corner; O(glyphs)."""
    if "glyf" not in font:
        return []
    lines = []
    glyf = font["glyf"]
    for gid, name in enumerate(font.getGlyphOrder()):
        glyph = glyf[name]
        if glyph.numberOfContours != 0:
            lines.append(f"contours {gid} {glyph.xMin} {glyph.yMin}")
    return lines


def main():
    out = sys.argv[2]
    for argument in sys.argv[3:]:
        name, directory = argument.split("=", 1)
        os.makedirs(os.path.join(out, name), exist_ok=True)
        for file in sorted(os.listdir(directory)):
            path = os.path.join(directory, file)
            if not file.endswith(".ttf") or os.path.getsize(path) > MAX_SIZE:
                continue
            try:
                font = TTFont(path, lazy=False)
                lines = []
                if "CBLC" in font and "CBDT" in font:
                    lines += cbdt_lines(font)
                if "sbix" in font:
                    lines += sbix_lines(font)
            except Exception:  # noqa: BLE001 - fontTools rejects the font.
                continue
            if not lines:
                continue
            lines += contour_lines(font)
            with open(os.path.join(out, name, file + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")


main()
