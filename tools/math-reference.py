"""Writes fontTools' reading of fonts' MATH tables for tests/math.rs.

Usage: python3 -I tools/math-reference.py FONTTOOLS_LIB OUT NAME=FONT...

For each FONT with a MATH table, writes OUT/NAME/<file name>.txt in font
units: `upem U`, then a section per location, which for a static font is
the default and for a variable font also each axis's extremes, every axis
at its maximum, and every axis halfway to it, each read from fontTools'
instancer's full instance there:

    location [TAG=VALUE...]     (user coordinates; none at the default)
    advance GLYPH ADVANCE       (each glyph's hmtx advance)
    constant NAME VALUE         (each of the 56 MathConstants fields in
                                table order, MathValueRecords by value;
                                none when the table has no MathConstants)
    device RECORD START END FORMAT DELTA...
                                (each hinting device table, formats 1 to
                                3, of a MathValueRecord named RECORD:
                                constant:NAME, italic:GLYPH, accent:GLYPH,
                                height:GLYPH:CORNER:I, kern:GLYPH:CORNER:I,
                                or assembly:AXIS:GLYPH)
    italic GLYPH VALUE          (each glyph with an italics correction)
    accent GLYPH VALUE          (each glyph with a top accent attachment)
    extended GLYPH              (each extended shape)
    kern GLYPH CORNER HEIGHT... ; VALUE...
                                (each corner's MathKern, CORNER one of
                                TopRight, TopLeft, BottomRight, BottomLeft)
    overlap MIN                 (minConnectorOverlap, without MathVariants
                                none)
    variants AXIS GLYPH VARIANT:ADVANCE...
    assembly AXIS GLYPH ITALIC GLYPH:START:END:FULL:FLAGS...
                                (each construction, AXIS V or H, its
                                size variants and its assembly's parts)

Glyphs are glyph IDs. A covered glyph whose index passes its value array
has no value.
"""

import os
import sys

sys.path.insert(0, sys.argv[1])

from fontTools.ttLib import TTFont  # noqa: E402
from fontTools.ttLib.tables import otTables  # noqa: E402
from fontTools.varLib import instancer  # noqa: E402

CORNERS = ("TopRight", "TopLeft", "BottomRight", "BottomLeft")


def device_line(lines, record, value_record):
    """A line for `value_record`'s hinting device table, if it has one;
    O(deltas)."""
    device = getattr(value_record, "DeviceTable", None)
    if device is None or device.DeltaFormat not in (1, 2, 3):
        return
    deltas = " ".join(str(d) for d in device.DeltaValue)
    lines.append(
        f"device {record} {device.StartSize} {device.EndSize} {device.DeltaFormat} {deltas}"
    )


def covered(coverage, values):
    """Each covered glyph name with its value, in coverage order; O(n)."""
    if coverage is None or values is None:
        return []
    return list(zip(coverage.glyphs, values))


def constants_lines(font, math):
    """The 56 constants and their device tables; O(1)."""
    lines = []
    constants = math.MathConstants
    if constants is None:
        return lines
    for converter in otTables.MathConstants.converters:
        value = getattr(constants, converter.name)
        if isinstance(value, otTables.MathValueRecord):
            lines.append(f"constant {converter.name} {value.Value}")
            device_line(lines, f"constant:{converter.name}", value)
        else:
            lines.append(f"constant {converter.name} {value}")
    return lines


def glyph_info_lines(font, math):
    """Italics corrections, top accents, extended shapes, and kerns; O(n)
    for n records."""
    lines = []
    info = math.MathGlyphInfo
    if info is None:
        return lines
    gid = font.getGlyphID
    italic = info.MathItalicsCorrectionInfo
    if italic is not None:
        for name, value in covered(italic.Coverage, italic.ItalicsCorrection):
            lines.append(f"italic {gid(name)} {value.Value}")
            device_line(lines, f"italic:{gid(name)}", value)
    accent = info.MathTopAccentAttachment
    if accent is not None:
        for name, value in covered(accent.TopAccentCoverage, accent.TopAccentAttachment):
            lines.append(f"accent {gid(name)} {value.Value}")
            device_line(lines, f"accent:{gid(name)}", value)
    if info.ExtendedShapeCoverage is not None:
        for name in info.ExtendedShapeCoverage.glyphs:
            lines.append(f"extended {gid(name)}")
    kerns = info.MathKernInfo
    if kerns is not None:
        for name, record in covered(kerns.MathKernCoverage, kerns.MathKernInfoRecords):
            for corner in CORNERS:
                kern = getattr(record, corner + "MathKern")
                if kern is None:
                    continue
                heights = " ".join(str(h.Value) for h in kern.CorrectionHeight)
                values = " ".join(str(k.Value) for k in kern.KernValue)
                lines.append(f"kern {gid(name)} {corner} {heights} ; {values}".replace("  ", " "))
                for i, height in enumerate(kern.CorrectionHeight):
                    device_line(lines, f"height:{gid(name)}:{corner}:{i}", height)
                for i, value in enumerate(kern.KernValue):
                    device_line(lines, f"kern:{gid(name)}:{corner}:{i}", value)
    return lines


def variants_lines(font, math):
    """minConnectorOverlap and every construction; O(n) for n records."""
    lines = []
    variants = math.MathVariants
    if variants is None:
        return lines
    gid = font.getGlyphID
    lines.append(f"overlap {variants.MinConnectorOverlap}")
    for axis, coverage, constructions in (
        ("V", variants.VertGlyphCoverage, variants.VertGlyphConstruction),
        ("H", variants.HorizGlyphCoverage, variants.HorizGlyphConstruction),
    ):
        for name, construction in covered(coverage, constructions):
            records = " ".join(
                f"{gid(r.VariantGlyph)}:{r.AdvanceMeasurement}"
                for r in construction.MathGlyphVariantRecord
            )
            lines.append(f"variants {axis} {gid(name)} {records}".rstrip())
            assembly = construction.GlyphAssembly
            if assembly is None:
                continue
            parts = " ".join(
                f"{gid(p.glyph)}:{p.StartConnectorLength}:{p.EndConnectorLength}:"
                f"{p.FullAdvance}:{p.PartFlags}"
                for p in assembly.PartRecords
            )
            lines.append(
                f"assembly {axis} {gid(name)} {assembly.ItalicsCorrection.Value} {parts}".rstrip()
            )
            device_line(lines, f"assembly:{axis}:{gid(name)}", assembly.ItalicsCorrection)
    return lines


def locations(font):
    """The default, then for a variable font each axis's extremes, every
    axis at its maximum, and every axis halfway to it; O(axes²)."""
    result = [{}]
    if "fvar" not in font:
        return result
    axes = font["fvar"].axes
    defaults = {axis.axisTag: axis.defaultValue for axis in axes}
    for axis in axes:
        for extreme in (axis.minValue, axis.maxValue):
            if extreme != axis.defaultValue:
                result.append(dict(defaults, **{axis.axisTag: extreme}))
    result.append({axis.axisTag: axis.maxValue for axis in axes})
    result.append(
        {axis.axisTag: (axis.defaultValue + axis.maxValue) / 2 for axis in axes}
    )
    return result


def main():
    out = sys.argv[2]
    for argument in sys.argv[3:]:
        name, path = argument.split("=", 1)
        font = TTFont(path)
        if "MATH" not in font:
            continue
        lines = [f"upem {font['head'].unitsPerEm}"]
        for location in locations(font):
            instance = font
            if location:
                instance = instancer.instantiateVariableFont(TTFont(path), location)
            settings = " ".join(f"{tag}={value!r}" for tag, value in location.items())
            lines.append(f"location {settings}".rstrip())
            metrics = instance["hmtx"].metrics
            for gid, glyph in enumerate(instance.getGlyphOrder()):
                lines.append(f"advance {gid} {metrics[glyph][0]}")
            math = instance["MATH"].table
            lines += constants_lines(instance, math)
            lines += glyph_info_lines(instance, math)
            lines += variants_lines(instance, math)
        os.makedirs(os.path.join(out, name), exist_ok=True)
        with open(os.path.join(out, name, os.path.basename(path) + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


main()
