# Vertical runs

A run is vertical when its direction is top to bottom or bottom to top. Every
character in it stands upright, and the pen goes down. The rules of the other
documents hold for such a run too, but for what this one says otherwise.
[`shaping.md`](shaping.md) defines the common words and the marks `H` and `F`.

Shaping does not decide what stands upright. In a vertical line UAX #50 lays
Latin on its side, for example. Text on its side is a horizontal run, whose
glyphs the caller turns.

## Advances and origins

The *advance* of a glyph is how far the pen goes down behind it. Its *origin* is
the point of the glyph that goes to the pen, on the axis of the line.

| | From | Rule |
|---|---|---|
| Advance | `vmtx`, with the deltas of `VVAR` or of `gvar`'s phantom points | OpenType, `vmtx` |
| | Without `vmtx`: from the descender to the ascender of the face, the same for every glyph | `H` |
| Origin, x | Half of the glyph's horizontal advance, rounded down | `H` |
| Origin, y | `VORG`, with the deltas of `VVAR` | OpenType, `VORG`. `H`: also in a font with `glyf`, which that page excludes |
| | Without `VORG`: `vmtx`'s bearing above the glyph's box, which in a font with `glyf` is the top [phantom point](../design.md#outlines-and-variations) | OpenType, `vmtx`. `F`: HarfBuzz has this only with `glyf`, and centres the glyphs of a font with `CFF` as below |
| | Without `vmtx`: what puts the middle of the glyph's box in the middle of its advance, rounded down | `H` |
| | For a glyph without a box: the ascender | `H` |

The box is that of the outline. For a glyph in colour, HarfBuzz takes that of
the picture (`F`).

## The line

Glyphs come out from top to bottom, and a mark stands behind its base. Each
`y_advance` is negative or 0, and `x_advance` is 0. The offsets lead from the
pen to the glyph's own zero point, from which its outline counts: they are the
origin's x and y with the sign changed, plus what positioning adds.

## Directions

The lookups run from top to bottom for every script, one from right to left too
(`H`).

| Requested | What happens | Clusters |
|---|---|---|
| Top to bottom | The text keeps its order | Rise |
| Bottom to top | The graphemes are put in reverse order, each unchanged inside, as in a run shaped [against its script](run.md#directions). Mirrored characters take each other's place, as in one [requested right to left](run.md#mirroring) | Fall |

Bottom to top is for upright text at a right-to-left level of UAX #9. The
[context](run.md#the-start-of-the-text) is turned round too, grapheme by
grapheme: a letter that joins does so with the text behind the run at the run's
top, and with the text before it at the bottom. A grapheme that may reach past
the five characters does not count. `F`: HarfBuzz has the two the other way
round, so that a break where no glyph is flagged can change a letter's form.

## Features

(`H`, but for `vert` and `kern`, whose entries in OpenType's registry say so.)

| Feature | In a vertical run |
|---|---|
| `abvm` `blwm` `ccmp` `locl` `mark` `mkmk` `rand` `rlig` `rvrn`, and [fractions](run.md#fractions), whose numerator stands above | On, as in a horizontal run |
| `vert` | On, in the last stage |
| `calt` `clig` `curs` `dist` `kern` `liga` `rclt` | Off until asked for |
| `ltra` `ltrm` `rtla` `rtlm` | The direction turns none of them on |
| `vrt2` `vrtr` `vkrn` `vpal` `vhal` `valt` `vapk` | Off until asked for |

- **`vert` of any script.** When the language system that the run chose lists no
  `vert`, or the table has none for the run, the first `vert` in the table's
  list of features applies. No other feature does so.
- **`vert` and `vrt2`** both apply when `vrt2` is asked for, in the order of
  their lookups.
- **`vkrn`** is for the caller to turn on. OpenType's registry suggests this for
  most vertical text, but not for the glyphs that a `vpal` of the font covers
  while that is off.
- **The shapers** keep their own features, with two exceptions. Hangul's `calt`
  is off like that of the others. Arabic and Syriac go to the Default shaper, so
  that each letter stands alone, as CSS Writing Modes 4, section 5.1, has it. The
  other joining scripts, such as Mongolian and N'Ko, join down the line.
- **`morx`** runs its subtables for vertical text and has its vertical forms on
  (R1 and G3 of [`apple.md`](apple.md)).

## Presentation forms

(`H`) When no `vert` applies to the run, as the font has none or the caller
turns it off, a character takes its presentation form for vertical text if the
font has a glyph for that. This happens after mirroring, and before anything of
[normalisation](run.md#characters-to-glyphs).

The forms are Unicode's PRESENTATION FORM FOR VERTICAL …, which are FE10–FE19,
FE30–FE44, FE47 and FE48. Each stands for the character that its name goes on
with, or for the FULLWIDTH one of that name. So FF08, a fullwidth parenthesis,
becomes FE35. An ASCII one stays, as UAX #50 lays it on its side.

UAX #50 also lays a character of its class `Tr`, such as a fullwidth
parenthesis, on its side when the font has no vertical form of it. That is for
the caller to do, whom `ShapeCache::has_vertical_form` tells.

## Positions

The page is thought of as turned by a quarter, so that *along the line* is down
and *across the line* is to the right. What the rules of
[`engine.md`](engine.md#9-adjustments-pairs-and-cursive-joins) say of the two
then holds as it stands, with the vertical advance.

| Rule | In a vertical run |
|---|---|
| Values (P1) | Placement counts in both axes. The advance in y makes the glyph's own longer, and the one in x does not count |
| Cursive joins (P6) | The previous glyph ends at its exit and the current one begins at its entry, in y. The flag RIGHT_TO_LEFT says which of the two moves in x |
| Anchors (A1) | They meet, whatever the origins are |
| [Marks](run.md#who-positions-and-the-advances-of-marks) | They lose their advance when they do in a horizontal run, and move back as in one shaped left to right |
| [Hidden glyphs](run.md#default-ignorables) | Their advance and their offset in y are 0. The one in x stays |
| [Spaces](run.md#spaces-and-the-hyphen) that the font lacks | Their widths are the advances. Where the table names a character's advance, the vertical one counts |

### Marks without `GPOS`

They go to the same place on their base [as in a horizontal
run](run.md#fallback-positions-of-marks), whose width is the horizontal advance,
with two differences (`H`): the slices of a ligature stand in the order of a run
requested in the script's native direction, and a double mark is centred on the
box, as the next base is below. `F`: "up" counts from the base. HarfBuzz counts
it from the pen, and so halves the way of most marks above.

## Kerning

The table `kern` works as [`engine.md`](engine.md#11-the-kern-table) has it, on
the turned page and with these differences:

- Its feature is `vkrn` and not `kern`. So it kerns a vertical run only when the
  caller asks for `vkrn` and `GPOS` has none for the run (`H`).
- Only its vertical subtables count (`kern`, "coverage"). The left glyph of a
  pair is the upper one.
- A value above 0 moves the two glyphs apart (`kern`, "Format 0"). `F`: HarfBuzz
  moves them closer.
- Across the line a value above 0 goes to the right (`kern`, "coverage"), and
  the glyph keeps its own origin. `F`: HarfBuzz loses the origin.
- A `kern` with any subtable across the line, vertical or not, leaves marks
  without places by their outlines, also when `vkrn` is off (`H`).
