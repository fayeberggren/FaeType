# FæType design

[Shaping](shaping/shaping.md) · [Codecs](codecs.md) · [Testing](testing.md)

FæType is a Rust library that turns text and fonts into pixels. It finds and
parses fonts, shapes and lays out text, draws glyphs, paths, and strokes,
draws colour glyphs, and renders SVG (Scalable Vector Graphics). It targets
Linux first and depends on the standard library only.

Two choices shape the whole design:

- **Glyphs are vector graphics.** Their outlines go through the same path
  renderer as SVG paths and strokes, and the result is cached.
- **No font code runs.** A TrueType font can carry bytecode that moves its own
  outline points. FæType reads outlines, layout tables, and hint data, and
  never that bytecode.

## Terms

These words are used throughout. Each section explains its own further terms
where they first appear.

| Term | Meaning |
|---|---|
| Glyph | One drawing in a font, numbered by its glyph ID. One character can need several glyphs, and one glyph can stand for several characters |
| `.notdef` | Glyph 0, usually an empty box, drawn for what a font lacks |
| Face | One design in a font file, such as Noto Sans Bold. A collection file holds several |
| Table | A named block of a face's data. Its name is a tag of four characters, such as `glyf` |
| Outline | A glyph's shape: closed contours of lines and curves |
| Em | The square a font's glyphs are designed on, `unitsPerEm` font units a side. A font size is the size the em is drawn at |
| px per em, ppem | The em's size in device pixels |
| Origin and advance | The point a glyph is placed by, and the distance from it to the next glyph's |
| Baseline | A line that a script's letters stand on or hang from. The alphabetic one, on which Latin letters stand, is normally at the height of the glyph origin |
| Script | A writing system, such as Latin or Devanagari |
| Mark | A character drawn on or around a base character, such as an accent or a vowel sign |
| Shaping | Turning a run of characters into placed glyphs: joining letters, forming ligatures, placing marks, and kerning, which adjusts the space between two glyphs |
| Cluster | The characters and glyphs that shaping keeps together as one unit |
| Variable face | A face whose outlines change along axes such as weight. An instance is the face at one setting of its axes |
| Delta | An adjustment that a font adds to a value or a point: a variation delta for an instance, a device delta for a size |
| Fallback | Drawing a character with another face when the chosen one lacks it |
| Hinting, grid fitting | Hints are data that say how an outline aligns to pixels. Grid fitting moves the outline so that its stems and heights land on pixel edges |
| Coverage | How much of each pixel a shape covers, 0 to 255 in the finished 8 bits. A face's character coverage is the set of characters it has glyphs for |
| Atlas | Textures that hold many small drawn glyphs, so that a frame draws text by copying from them |
| CJK | Chinese, Japanese, and Korean |
| R8, RGBA8 | Pixel formats: one byte a pixel, for coverage, and four bytes, for red, green, blue, and alpha (opacity) |
| Retired instructions | The instructions that a CPU completes. FæType measures the cost of CPU work by them, and a budget is a limit on them |

HarfBuzz (shaping), FreeType (glyph rendering), Fontconfig (font discovery),
and resvg (SVG) are the established implementations that FæType follows or
measures itself against.

## Parts

| Part | Owns | Cost |
|---|---|---|
| [Discovery](#discovery) | Font directories, the Fontconfig configuration subset, the cache of what was found | O(directories + files) per rescan |
| [Containers](#containers) | The file formats fonts come in: single fonts, collections, and the compressed web formats | O(output bytes) |
| [Tables](#tables) | Zero-copy, bounds-checked readers over font bytes | O(1) per field read |
| [Outlines](#outlines-and-variations) | Font variations, and the three outline formats: TrueType's `glyf`, the Compact Font Format (CFF), and its variable version CFF2 | O(points) per glyph |
| [Conversion](#conversion) | Making a font file with the other kind of outlines: TrueType's or CFF's | O(points × regions) per glyph |
| [Grid fitting](#grid-fitting) | Fitting by CFF and CFF2 stem hints or by analysing the outline | O(points × log segments) per glyph |
| [Shaping](#shaping) | OpenType Layout with its script shapers, and Apple's `morx` | O(characters × lookups that can begin at them) |
| [Paragraph layout](#paragraph-layout) | Splitting text into runs, fallback, line breaking, reordering, alignment, hit-testing | Per step |
| [Math table](#math-table) | OpenType `MATH` constants, glyph information, and stretchy constructions | Per accessor |
| [Rasterisation](#rasterisation) | One path renderer for glyphs, SVG, and strokes, drawn by cells on the CPU or by compute kernels on the GPU | O(segment crossings + pixels) |
| [Sparse strips](#sparse-strips) | Large paths, drawn only along their edges and as solid spans between | O(segments + tile rows they cross) |
| [SIMD kernels](#simd-kernels) | Vector-instruction forms of the cells' and the paint pipeline's loops, and of small helpers | As the scalar loops |
| [Atlas](#atlas) | Entry keys, packing, page eviction | O(pages), at most 8, per entry |
| [Shared cache](#shared-cache) | Coverage shared between processes, optional | O(log entries) per lookup |
| [Stroker](#stroker) | Centre-line paths turned into fill outlines | O(flattened segments + dash steps + join and cap segments) |
| [Colour glyphs](#colour-glyphs) | A font's colour drawings, in the formats COLRv1, COLRv0, SVG-in-OpenType, CBDT/CBLC, and sbix, and its black-and-white and greyscale bitmaps, in EBDT/EBLC. All are named after their tables | Per format |
| [Paint pipeline](#paint-pipeline) | Colour pictures from COLR and SVG, drawn on the CPU | O(paint operations × covered pixels) |
| [SVG](#svg) | Parser, style resolution, renderer on the path renderer | O(elements + rasterised area) |
| [Unicode](#unicode) | Character properties, normalisation, case, segmentation, bidirectional text | O(n) per algorithm |

`src/compress/` and `src/image/` decode compressed tables and embedded
bitmaps, and the former compresses tables ([Codecs](codecs.md)). `src/xml/`
reads SVG and Fontconfig configuration.

## Status

Each part is built, in the module named here.

| Part | Module | Built |
|---|---|---|
| Containers | `container` | Reading and writing sfnt, TTC/OTC, WOFF, and WOFF2; reading a bare `CFF ` table |
| Tables | `tables` | The tables that [Tables](#tables) lists |
| Faces | `face` | `Face` and `FaceInstance`: metrics, coverage, outlines, `BASE` and baselines, and glyph rasters, grid-fitted, of contours that may overlap by their union |
| Outlines | `outline` | `glyf` with composites, CFF, CFF2, variation instances, stem-hint collection |
| Conversion | `convert` | `glyf` to CFF and CFF2, and either to `glyf`, variations included, with the tables that go with them |
| Grid fitting | `fit` | The modes, stem hints with alignment zones, and outline analysis with the zones and stems of each script in a face, snapping, and interpolation |
| Shaping | `shape` | Every rule of the [shaping documents](shaping/shaping.md), and the shaping cache |
| Paragraph layout | `layout` | `ParagraphLayout`, `Style`, `StyleSpan`, and every step of [Paragraph layout](#paragraph-layout) |
| Math table | `tables::math` | `MathTable` through `FaceInstance::math(size)`: constants, glyph information, kerning, constructions, `stretch` |
| Discovery | `discovery` | `FontCollection`: directories, the Fontconfig subset, face records, the cache, rescan, matching, fallback, inotify watching |
| Rasterisation, CPU | `flatten`, `raster`, `overlap` | Flattening, what fills a glyph or path (`raster::Figure`), from the union of overlapping contours (`overlap`), and the [cells](#cells) that draw it (`raster::cells`) |
| Rasterisation, GPU | `raster::gpu`, `shader` | The batch format (`RasterBatch`), and the accumulation and resolve kernels as SPIR-V 1.5, the binary form of Vulkan shaders, with their bindings, push constants, and dispatches per sequence. They match the cells bit for bit in the SPIR-V interpreter of the tests and on an AMD Radeon RX 9070 XT (RADV GFX1201, Mesa 26.3.3) |
| Sparse strips | `strips` | Binning, strips, gap windings, and spans |
| SIMD kernels | `simd` | The levels that the cells and the paint pipeline are compiled for, AVX2, SSE4.2, and NEON, and four small helpers chosen at compile time ([SIMD kernels](#simd-kernels)). Each matches its scalar form bit for bit, NEON on an Arm Cortex-A76 core of an RK3588S chip |
| Atlas | `atlas` | `GlyphCache`: keys, packing, eviction, glyphs drawn in their face's order of preference (`glyph`, `outline`), lines drawn again from the slots they have (`mark`, `lease`, `renew`), and images kept beside the pages within a budget (`find_image`, `insert_image`) |
| Shared cache | `shared` | `SharedCache`: strike files, their validation and mapping, lookup and insertion by atlas glyph key, publishing, the strike and directory limits, eviction |
| Bitmap glyphs | `bitmap` | CBDT/CBLC, sbix, and EBDT/EBLC glyphs: strike choice, decoding, scaling, placement. The atlas draws colour bitmaps into RGBA8 pages and EBDT bitmaps into R8 pages |
| COLR colour glyphs, paint pipeline | `color`, `paint` | COLRv1 and COLRv0 compiled to the paint pipeline's operations, the face's colour-format preference, and the CPU executor with every paint, composite mode, and limit |
| Stroker | `stroke` | User-space and non-scaling stroking, dashes, joins, caps, zero-length subpaths, limits |
| SVG | `svg` | Parser, style, renderer, filters, lists of a document's shapes, and SVG-in-OpenType, on the XML reader (`xml`) and the PNG and JPEG decoders (`image`) |
| Unicode | `unicode` | Every module of [Unicode](#unicode) |
| Codecs | `compress`, `image` | Every decoder and encoder of [Codecs](codecs.md) |
| Budgets | `tests/budgets/` | A benchmark of every row of the table in [Budgets](#budgets), its check, and the budget file `tests/data/budgets.txt` with measurements at all four CPU levels, but at the x86-64 ones only for the rows that [Budgets](#budgets) names |

## Conformance

| Subject | What governs it |
|---|---|
| Font data | OpenType 1.9 |
| Shaping | OpenType 1.9, Microsoft's script-development specifications, and the Unicode Standard. Where they leave a choice, the output of HarfBuzz, but for the [rules of FæType's own](shaping/shaping.md#where-fætype-differs) |
| Layout | Unicode's Standard Annexes (UAX) #9 for bidirectional text, #14 for line breaking, and #29 for text segmentation, and its Technical Standard (UTS) #51 for emoji, with their conformance files |

## Capability levels

FæType's capabilities fall into three levels:

| Capability level | Adds |
|---|---|
| 1. Simple scripts and emoji | Containers, tables, outlines and variations, discovery, the shared cache; the OpenType Layout engine with the default and Hangul shapers (Latin, Greek, Cyrillic, and CJK) and `morx`; line breaking; rasterisation with both executors and the SIMD kernels, sparse strips, the stroker, and the atlas; colour emoji from COLRv1, COLRv0, and CBDT/CBLC; the paint pipeline; SVG |
| 2. Right-to-left | The Arabic and Hebrew shapers, splitting and reordering bidirectional text, mirrored carets and hit-testing |
| 3. Complex scripts and fine rendering | The Indic, Khmer, Myanmar, and Thai/Lao shapers and the Universal Shaping Engine; [grid fitting](#grid-fitting); SVG-in-OpenType, sbix, and EBDT/EBLC; the `MATH` table |

## Tables

`Directory::parse` checks where a face's table directory lies, and `Font<'a>`
finds a table by going through the directory's records in the font's own bytes.
It reads the first 256 of them, and no font measured has more than 28. Of two
records with one tag the first counts, and one whose table goes past the end of
the font counts as not there. Each table type is a view whose accessors check
offsets against the table's length and return `Result` or `Option`. A malformed
font yields an error or `None` at its first bad read, never undefined behaviour.
Parsing contains no `unsafe`.

Opening a face reads only what every text needs: `head`, `maxp`, `hhea`, the
lengths of `hmtx` and `loca`, and which subtables of `cmap` map characters. A face
reads the rest when something first asks for it, and keeps the places and values
that later uses need:

| Read | When |
|---|---|
| `OS/2` | For the first metrics, or on opening where the best `cmap` subtable is a Symbol one, whose [font page](#cmap-characters-to-glyphs) it gives |
| `vhea`, `vmtx`, `VORG` | For the first vertical text |
| `fvar`, `avar`, and the variation tables | For the first instance with axis settings |
| `CFF ` or `CFF2` | For the first outline: its header, its Top DICT, and the INDEXes that this names. Each font within it, of which a CID-keyed one has many, has its Private DICT read, up to 64 KiB, for the first glyph of that font |
| `name`, `post`, `STAT`, `gasp` | Each time that you ask |

| Group | Tables |
|---|---|
| Required and metrics | `head`, `hhea`, `hmtx`, `maxp`, `name`, `OS/2`, `post`, `vhea`, `vmtx`, `VORG`, `gasp` |
| Character mapping | `cmap` formats 0, 2, 4, 6, 10, 12, 13, and 14 (below) |
| Outlines | `loca` and `glyf`; `CFF ` with Type 2 charstrings (each glyph's outline as a list of drawing operators), local and global subroutines, FDArray and FDSelect (a font's parts and the part each glyph belongs to), and CID-keyed fonts (glyphs numbered by character collection); `CFF2` with `blend`, `vsindex`, and its item variation store |
| Variations | `fvar`, `avar` versions 1 and 2, `gvar` with shared tuples and private point numbers, `HVAR`, `VVAR`, `MVAR`, `STAT`, and item variation stores (shared tables of deltas) with delta-set index maps |
| Layout | `GDEF` (glyph classes, mark sets, ligature carets, variation store), `GSUB` (substitution), `GPOS` (positioning), `BASE` (below), and `kern` formats 0 and 2 with Apple's and Microsoft's headers. `JSTF` is ignored |
| Apple layout | `morx` with `ltag` ([rules](shaping/apple.md)) |
| Math | `MATH` (constants, glyph information, variants) |
| Colour and bitmaps | `COLR` versions 0 and 1 (paint graph, clip boxes, variable paints), `CPAL`, `SVG `, `CBDT`/`CBLC`, `sbix`, `EBDT`/`EBLC` |

TrueType's instruction tables (`fpgm`, `prep`, `cvt `, `cvar`) and glyph
instructions are never run. FæType looks only whether a font has them, to tell
the [fonts that need them](#fonts-that-need-their-bytecode).

| Value | Validation |
|---|---|
| Counts and offsets | Checked against the table's length and the limits stated per table. A count that cannot fit its table rejects that table |
| `unitsPerEm` | Outside 16 to 16.384, it rejects the face |
| Outline points, the metrics of `FaceInstance::metrics`, vertical origins, and `CFF`'s alignment zones | Clamped after variations to ±65.535 units, so that no 16-bit value is cut, or to ±16 × `unitsPerEm` where that is more (`outline::limit`) |
| Advances from `hmtx` and `vmtx` | Clamped after variations to 0 and the same limit, as HarfBuzz gives one below 0 as 0 |
| Values of `GPOS`, `kern`, `MATH`, and `BASE`, and the bounds in a `glyf` glyph's header | Not clamped, as in HarfBuzz. Each is a 16-bit number of font units plus its deltas. Scaled values are floating-point |
| An embedded bitmap's own bearings, origin offsets, and advance | Not clamped. Each is at most a 16-bit number of strike pixels |
| Stem hints | Positions and widths are clamped to the glyph's bounding box. A negative width other than the −20 and −21 of edge hints (hints for one edge alone, Adobe Technical Note 5177), or more than 96 stems in a glyph, drops the glyph's hints |

### `cmap`: characters to glyphs

A `cmap` holds several subtables, each named by a platform and an encoding ID.
A face chooses its best one once, in HarfBuzz's order:

1. 3/0 Symbol, which faces in the style of Wingdings use
2. 3/10, 0/6, 0/4, 3/1, then 0/3 down to 0/0 (Unicode)
3. 1/0 MacRoman, then any other 1/*

| Subtable | How a code point is looked up |
|---|---|
| 3/0 | Directly. A code point from U+0000 to U+00FF that is not found is looked up again at U+F000 plus itself, HarfBuzz's symbol remap, so ASCII text reaches symbol faces. A font page (below) replaces this second lookup |
| 1/0 | Through a translation from Unicode to MacRoman, or to Mac OS Turkish where the subtable's language field is 18, as in OpenType. HarfBuzz ignores that field |
| Any other 1/* | For ASCII only, as in HarfBuzz |
| 0/5 | Holds only the format 14 variation sequences, which pick a glyph for a character followed by a variation selector |

**Font pages.** A Hebrew, Arabic, Farsi, or Thai font made for Windows 3.1 names
its encoding, its font page, in the high byte of `fsSelection` in a version 0
`OS/2`. As in HarfBuzz, the page decides the second lookup in a 3/0 subtable:

| Font page | Second lookup |
|---|---|
| 0, none | At U+F000 plus the code point, as above |
| 0xB2, Simplified Arabic, and 0xB3, Traditional Arabic | At the private-use code that Microsoft's [Legacy Arabic Font Encodings](https://learn.microsoft.com/en-us/typography/legacy/legacy_arabic_fonts) gives the character, a letter in its isolated form; an ASCII mark that has its glyph there at the code of its own byte (`src/tables/cmap/arabic.rs`) |
| Any other | None |

**Codes of one and two bytes.** Format 2 was made for encodings such as
Shift-JIS, in which some bytes are a code alone and others begin one of two
bytes. A code up to 0xFF is looked up as one byte, and one past it as two, the
high byte first. A byte that begins a code maps to nothing by itself.

**A subtable by name.** `Face::cmap_subtable(platform, encoding)` gives the one
you ask for instead, read by its own codes, as PDF's rules for simple TrueType
fonts need 3/0, 3/1, and 1/0 apart. `Face::characters` goes over all that the
face maps, with the glyph of each, so that you can go from a glyph back to a
character.

### Glyph names, codes, and CIDs

A PDF file names the glyphs of its fonts in three ways, which a `Face` answers
from its tables. It reads them when you ask and keeps nothing of them, so a
face that nobody asks costs nothing more. What else a PDF reader needs it brings
itself: Type 1 fonts (`FontFile`), which FæType does not open, the encodings that
PDF names, such as `WinAnsiEncoding`, the Adobe Glyph List, by which a name
stands for a character, and CMaps.

| Function of `Face` | Gives | From |
|---|---|---|
| `glyph_names()` | A glyph's name and a name's glyph, the first of several | A name-keyed CFF font's charset, else `post` versions 1, 2, and 2.5. Versions 3 and 4 hold no names |
| `encoding()` | The glyph of each code from 0 to 255, 0 for none | A name-keyed CFF font's built-in encoding |
| `cids()` | A CID's glyph and a glyph's CID, with the registry, ordering, and supplement of the character collection | A CID-keyed CFF font's charset |

Only a CID-keyed CFF font has `cids()`, which tells the two kinds of CFF font
apart. Names are bytes, as fonts and PDF files give them. One over 255 bytes,
the most that `post` can hold, counts as none.

A subset in a PDF file is often broken. What there is of a charset or an
encoding that ends early counts, and the glyphs after it have no name, CID, or
code. A CID-keyed font with a predefined charset, which Technical Note 5176
does not allow, has each glyph's number as its CID.

### `BASE`: baselines

Scripts sit on different baselines: Latin letters stand on theirs, and
Devanagari letters hang from theirs. `BASE` gives the heights of each.
`FaceInstance::base(size)` (`tables::base`) reads, for the horizontal and the
vertical axis, the baseline tags and, per script:

- its default baseline;
- its baselines' coordinates;
- its minimum and maximum extents, which a language system's `MinMax` and a
  feature's `FeatMinMax` record override.

A coordinate is its `BaseCoord` value × size / units per em, unrounded:

| `BaseCoord` format | Beyond the value |
|---|---|
| 1 | Nothing |
| 2 | Its contour point is not read, as no outline is hinted |
| 3 | It adds its hinting device delta at the size rounded to whole pixels per em, or its VariationIndex delta from the item variation store of `BASE` 1.1 itself |

The minimum and the maximum extent each come from the first of these that
gives one:

1. the language system's feature record
2. the language system's `MinMax`
3. the default `MinMax`'s feature record
4. the default `MinMax`

The `BASE` chapter puts a language system's values before the script's, and
lets an absent one fall back to the script's. It leaves open how the default
`MinMax`'s feature record ranks against a language system's own values, and
FæType takes the language system's first.

A face checks the table when it first reads it, in O(n) for its n bytes:
every subtable lies within it, and every `BaseCoord` is of formats 1 to 3. The
check counts a unit of work for each table or record it reads, and fails past
64 units per byte of the table, or past 2¹⁶ for a table under 1 KiB. That
bounds subtables that many records share. A malformed `BASE` is ignored for
the face.

`FaceInstance::baselines(script, size)` gives a script's baselines for
horizontal text, each a height in pixels above the glyph origin, or none. They
come from the `HorizAxis` record of the first of the script's OpenType tags
that `BASE` lists, else from its `DFLT` (default script) record, as HarfBuzz
reads a script the table does not list. Where the record gives no value:

| Baseline (tag) | Value |
|---|---|
| Alphabetic (`romn`) | 0. OpenType lays out a script that `BASE` does not list by the font's own coordinates, where CSS Inline 3 puts the alphabetic baseline |
| Ideographic under and over (`ideo`, `idtp`), the bottom and top of the box that a CJK character fills | 1 em from the other of the two (CSS Inline 3, A.2). Without either, a face whose `OS/2` code page ranges name a Japanese, Chinese, or Korean code page gives its typographic descender and ascender, moved by `MVAR` (OpenType's baseline tag registry) |
| Ideographic ink over (`icft`) | As far below the em box's top as `icfb` lies above its bottom (the registry) |
| Hanging, ideographic ink under, math (`hang`, `icfb`, `math`) | None |

The dominant baseline is the one a script's glyphs align by. It is the
default baseline of the record read, so for a script that `BASE` does not
list it is the `DFLT` record's, the font-wide information OpenType lays such a
script out by. Without a default baseline, the script decides:

| Script | Dominant baseline |
|---|---|
| Devanagari, Bengali, Gurmukhi, Tibetan | Hanging. CSS Inline 3 (A.2) says how to measure the hanging baseline of these |
| CSS Text 3's block scripts: Bopomofo, Han, Hangul, Hiragana, Katakana, Yi | The ideographic em box's bottom |
| Any other | Alphabetic |

CSS Inline 3 sets no dominant baseline per script: its `dominant-baseline:
auto` is alphabetic for all horizontal text. FæType's choice follows two parts
of OpenType. The `BASE` chapter's examples make the hanging baseline
Devanagari's default, the ideographic one Han's, and the alphabetic one Latin's
and Cyrillic's. The baseline tag registry calls the hanging baseline that of
Tibetan and similar scripts.

## Containers

A font file wraps its tables in one of these containers. A caller may decode
only the tables it names (`container::tables`), as discovery does for the face
records of WOFF and WOFF2 files.

| Format | Design |
|---|---|
| sfnt | The plain layout of TrueType and OpenType files, a directory of tables. A reader ignores its checksums |
| TTC/OTC | A TrueType or OpenType collection of sfnt faces. An index selects one |
| WOFF | The Web Open Font Format: each table compressed by zlib, decompressed into a reconstructed sfnt |
| WOFF2 | Its second version: all tables in one Brotli stream, collections included |
| CFF | A `CFF ` table alone, as PDF files embed fonts (`FontFile3`). [Discovery](#discovery) passes it over |

Of the tables that a face lists under one tag, the first counts, and WOFF and
WOFF2 decode only that one. An sfnt's or collection's table that reaches outside
the file counts as not listed. A WOFF's rejects the face, and so do two of its
tables that share bytes, as W3C WOFF 1.0 requires.

WOFF2 decodes in three parts:

- **Table directory:** known-tag codes stand for common table names.
- **`glyf` and `loca` transform:** points stored as triplets, bounding boxes,
  composite streams, and overlap flags are rebuilt into the two tables. The
  points are packed: equal flags in a row take a count, a coordinate within 255
  of the last point's takes one byte, and an unchanged one takes none.
  `loca`'s offsets take the size the transform states, or four bytes when two do
  not reach the end of `glyf`, and `head` gives that size.
- **`hmtx` transform:** the left side bearings it leaves out are rebuilt.

The output is bounded before allocation by the sum of each untransformed
table's `origLength` and, for `glyf` and `loca`, a bound from `numGlyphs` and
the transformed streams' sizes. Neither may pass what the file may decode
to (below). `totalSfntSize` is only a reference, as W3C WOFF2 requires,
so a mismatch never rejects a font that decodes correctly.

**What opening may cost.** A WOFF or WOFF2 file may decode to 16 MiB and 64
bytes for each of its own, up to 256 MiB, and take 2¹⁹ units of
[work](codecs.md#compression) and 4 for each of its bytes, all its tables
together. No real font of 12.568 files measured, the sfnts among them compressed
as WOFF2, takes a fourth of either. The most a file takes is:

| Part | Instructions |
|---|---|
| Its work | 4,4 × 10⁷, and 340 a byte |
| Reading its bits | 2.300 a byte, for Brotli block switches of two bits each |
| Rebuilding a `glyf` | 41 for each byte that the file may decode to: 7 × 10⁸ in a file of 135 bytes, 9 × 10⁸ in one of 75 kB, and 1,1 × 10¹⁰ from 3,75 MB on, where that is 256 MiB |

A real font takes 60 to 120 instructions for each byte it decodes to.

### CFF fonts that lack tables

A PDF file embeds a CFF font as its `CFF ` table alone, or in an sfnt that need
hold no more than that and a `cmap` (ISO 32000-1, 9.9). When such a font lacks
`head`, `hhea`, `hmtx`, or `maxp`, `container::cff` writes them after a copy of
the font, and every other part of FæType reads that as it reads any face:

| Table | Written from |
|---|---|
| `head` | Units per em: how many the Top DICT's FontMatrix fits into an em upward, rounded. The bounds: its FontBBox |
| `hhea` | The ascender and descender: how far the FontBBox goes above and below the baseline, or 0,8 and 0,2 em without one. No line gap |
| `hmtx` | Each charstring's width, read only up to the operator that gives it. All of a font's together stay within `MAX_WORK` operators and operands, past which a glyph has the default width |
| `maxp` | The number of charstrings |

`hhea` and `hmtx` are written together, as the one counts the other. A `head`
that is there gives the units, whatever FontMatrix says, as in every OpenType
font.

- **FontMatrix.** That of a CID-keyed font is its Top DICT's times its Font
  DICT's, or either where the other is not given. Without one it is 0,001. So is
  one that no font could have: an entry over ±1, or units outside 16 to 16.384.
- **What a matrix does beyond its scale**, such as slanting, narrowing, or
  bringing one Font DICT's units to another's, the face keeps for each Font DICT
  (`Face::matrices`) and draws its outlines through. Such a face fits its glyphs
  by outline analysis, as the stem hints are in the units of the charstrings.
- **The rest is absent.** A face without a `cmap` maps no character, and one
  without `OS/2`, `post`, or `name` has no x-height, no underline, and no name.
  Its glyphs still have [names, codes, and CIDs](#glyph-names-codes-and-cids).

A TrueType font needs its `glyf`, `loca`, `head`, `hhea`, `hmtx`, and `maxp`,
which PDF asks for too. Its other tables may be missing.

### Writing font files

`container::write` makes a font file of the tables you give it: an sfnt of one
face, a collection of several, whose equal tables lie in the file once. The
tables follow one another in the order of their tags, each on four bytes, with
their checksums in the directory and the whole file's in `head`, as OpenType
1.9 asks. It makes no file past the limit of a decoded font.

Three functions convert whole font files. Each takes any of the formats:

| Function | Gives |
|---|---|
| `container::to_woff` | One face as WOFF, which holds no more. Each table is a zlib stream, or as it is where that is no longer |
| `container::to_woff2` | The whole file as WOFF2, a collection with the tables that its faces share |
| `container::unpack` | The sfnt or collection, as every program reads it; of a bare `CFF ` table, an sfnt that holds it alone |

- **WOFF** gives a well-formed font back bit for bit, as W3C WOFF, section 5,
  requires, since it keeps the order in which the tables lie. A font with wrong
  checksums, or with gaps or other bytes between its tables, comes back
  well-formed. Its `DSIG` stays, though section 6 advises to remove it, since
  the signature no longer holds.
- **WOFF2** gives back the same glyphs, but `glyf` may take other bytes. As
  W3C WOFF2 requires, it leaves out `DSIG`, a signature that no longer holds,
  and sets bit 11 of `head`'s `flags`, which says that the font was compressed.
- **Transforms** apply only where they lose nothing. A `glyf` stays as it is
  when `loca` leads back or past the table, or when one of its glyphs ends
  early, has a box without contours, or has contours or flags that do not fit
  its points, or a reserved flag. It also does when its points would take more
  bytes than the whole table, as thousands on one spot can. `hmtx` leaves out
  side bearings that all equal the glyphs' x minima. In a file of several faces
  it stays as it is, because `woff2_decompress` 1.0.3 fails on such a transform
  beside a `glyf` that an earlier face lists. For a box without contours, W3C
  WOFF2, section 5.1, has an encoder reject the font, but untransformed the
  glyph comes through as it is.
- **Offsets.** `woff2_decompress` and browsers lay each rebuilt glyph on four
  bytes, and cut off two-byte offsets that then do not reach the last one. For
  such a font the file states four-byte offsets, in `head` too. In a file of
  several faces, which can share a `head`, its `glyf` stays as it is.
- **Length.** The directory gives the length of the `glyf` that these decoders
  make, not of the one given, since FreeType 2.15 refuses some files that state
  a longer one.
- **Faces that share only one of `glyf` and `loca`** each get a pair of their
  own. W3C WOFF2, section 4.2, has an encoder reject such a collection, but the
  file written shares both or neither, as the section wants, and
  `container::write` makes such collections when only one of the two is equal.
- **Limits.** Neither encoder gives a file that opening would refuse for its
  cost, as above: a font that shrinks so far, such as 20 MB of zeros, is an
  error. To be sure, both unpack what they made.
- **Metadata and private data**, two blocks that WOFF and WOFF2 files may hold
  beside the font, are neither written nor kept.

## Outlines and variations

Outlines are emitted as `move`, `line`, `quad`, `cubic`, and `close` commands
into a buffer the caller provides, in font units or under a 2 × 3 transform.

**`glyf`.** A simple glyph decodes from its streams of flags, x coordinates,
and y coordinates. A composite glyph places other glyphs, its components:

- Composites resolve recursively, at most 16 deep. A top-level glyph visits at
  most 16.384 glyphs and holds at most 200.000 points, HarfBuzz's caps
  (`HB_MAX_GRAPH_EDGE_COUNT`, `HB_GLYF_MAX_POINTS`).
- A component that names a glyph already on its path, a cycle, is skipped, as
  in HarfBuzz.
- Offsets and 2 × 2 transforms apply. Offsets are scaled only under
  `SCALED_COMPONENT_OFFSET`, as Microsoft's default leaves them unscaled.
- A point-matched component (`ARGS_ARE_XY_VALUES` clear) is placed so that its
  point lands on the parent's. Either may be a phantom point (below), as in
  OpenType: a glyph's come after its other points, and the parent's after the
  points it has so far. HarfBuzz takes a parent's number past those points for
  one of the component's own, and FreeType refuses the glyph.
- `gvar` deltas apply to component offsets, and `USE_MY_METRICS` is honoured.
- Each glyph's phantom points, the four extra points that mark its side
  bearings and advances, are kept for variations. The outline moves so that
  its left phantom point lies at x = 0, as HarfBuzz draws it.
- Instructions are skipped by their length field.
- `VARC` is not read, so its variable composites, which HarfBuzz draws, are
  left out.

**CFF and CFF2.** An interpreter reads each glyph's charstring, a list of
drawing operators:

| Limit | Value |
|---|---|
| Operand stack | 48 in CFF, 513 in CFF2 |
| Subroutine nesting | 10 |
| Operators and operands per glyph, across its subroutine calls | 200.000 (HarfBuzz's `HB_CFF_MAX_OPS`) |

It collects stem hints (`hstem`, `vstem`, `hintmask`) for
[grid fitting](#grid-fitting) and skips `cntrmask`. It composes accented glyphs
from a base glyph and an accent, which four extra operands of `endchar` name
(`seac` in Type 1 fonts). It evaluates `blend` against the instance's region
scalars. A CFF charstring that ends without `endchar` draws what it holds, as
FreeType draws it, where HarfBuzz draws nothing.

In CFF alone, as CFF2 removes them, it evaluates the arithmetic, storage, and
conditional operators of Adobe Technical Note 5177, such as `add`, `put`, and
`ifelse`, in 16.16 fixed point as FreeType does. `random` always gives 0,5, so
that a glyph's outline is the same at every load.

**Variation instances.** A variable face's axes and named instances are in
`fvar`. An instance turns the caller's coordinates into normalised ones from
−1 to 1, in Fixed (16.16 fixed point):

1. Each value is clamped to its axis's range in `fvar` and scaled so that the
   axis's minimum, default, and maximum become −1, 0, and 1. An axis that the
   caller leaves out is at its default.
2. `avar`'s segment maps apply. OpenType clamps their result to [−1, 1], but
   HarfBuzz and FreeType leave it as it is, and so does FæType.
3. For `avar` version 2, the deltas of its item variation store apply, each
   limited to 2 either way as in HarfBuzz, and the result is clamped to
   [−1, 1]. The order is that of the avar2 specification
   (`boring-expansion-spec/avar2.md`), which OpenType 1.9.1 does not include.
4. The result is rounded to F2Dot14 (2.14 fixed point), which every other
   table takes.

Region scalars, the share of each delta that applies at the coordinates, are
computed once per instance and cached, those of `gvar`'s shared tuples too. A
region that a glyph's own tuple gives has its scalar computed at each load.
`gvar` deltas move points in O(points × tuples), a tuple being one region's set
of deltas. Points that a tuple does not list are moved by IUP (interpolation of
untouched points): each takes its movement from its nearest listed neighbours
along the contour. A tuple whose header runs past the glyph's data ends the
glyph's tuples, and one that names a shared region that is not there moves
nothing, as in HarfBuzz. Variations cut short in their own header or in their
shared point numbers move nothing either.

**Glyph metrics.** These come from the tables at the instance, rounded to whole
units:

| Metric | Source | Without it |
|---|---|---|
| Advance (`FaceInstance::advance`) | `hmtx`, moved by `HVAR` | Away from the default location, in a face with `gvar`, the distance between the left and right phantom points. Any other face gives `hmtx`'s |
| Vertical advance (`FaceInstance::vertical_advance`) | `vmtx`, moved by `VVAR` | As for the advance, with the top and bottom phantom points and `vmtx` |
| Vertical origin (`FaceInstance::vertical_origin`), the height that vertical text hangs the glyph from, at half of its advance | `VORG`, moved by `VVAR`'s vertical-origin map | In a `glyf` face with `vmtx`, the top phantom point |

[Vertical runs](shaping/vertical.md#advances-and-origins) say what stands in for
both in any other face.

The phantom points are read without the outline. A composite's are those of its
last `USE_MY_METRICS` component, so the read goes from component to component
until a glyph has its own. Those then take the deltas that `gvar` lists for
them, and the packed deltas of the other points are skipped a run at a time. A
glyph costs O(point numbers + tuples × axes + runs of deltas), as the point
numbers that its tuples share are read once.

A read may take 2¹⁶ units of the decoder work below (`MAX_PHANTOM_WORK`). The
heaviest real one measured, of glyph 380 of Geist Pixel, had it no `HVAR`, takes
8.281. An instance keeps the horizontal advances that it reads this way, and those
of `HVAR`, in 512 entries by glyph ID.

A glyph whose outline is malformed can therefore still have its phantom points.
Where they cannot be read, or not within that limit, a glyph advances half an
em, or 1 em in vertical text, and its vertical origin is 1 em. All are 0 for a
glyph that `loca` does not end inside `glyf`. HarfBuzz gives the same metrics
there, and where contours, points, component records or a tuple's data are cut
short, but others in these malformed glyphs:

| Malformed | FæType | HarfBuzz |
|---|---|---|
| A run of point numbers that passes their count | Takes those within the count | Refuses the read for a tuple's own numbers, and ignores the glyph's variations for the shared ones |
| Deltas that run past the glyph's points | Takes those within them | Refuses the read |
| Tuples' data that starts past the end of the glyph's variations | Moves nothing | Refuses the read |
| Variations that run past the end of `gvar` | Moves nothing | Reads them up to that end |
| `USE_MY_METRICS` through more than 16 composites | Refuses the read | Follows them |
| `USE_MY_METRICS` in a loop that the glyph is not part of | Takes the loop's last glyph | Takes its first |

**Decoder work.** Each load counts its work as it goes, charging each part
before it does it. It fails once the count passes 3 × 2²¹ units (`MAX_WORK`),
or the limit a caller gives `FaceInstance::outline_within`.

| Format | One unit for each |
|---|---|
| `glyf` | glyph visited; 6 units for each component record read; contour end and point read; point that a component's placement moves, twice when point-matched |
| `glyf` with `gvar`, on every visit | shared point number; axis of every tuple header; point of each applied tuple, over which IUP infers; delta listed; run of its deltas, charged once they are read |
| Phantom points alone | glyph read on the way to them; 6 units for each component record there; shared point number; axis of every tuple header; 8 units for each applied tuple; point number of its own; phantom point it lists; run of its deltas, charged once they are read, also when they are cut short |
| CFF and CFF2 | operator and operand; operand that `blend` reads |

A `blend` without regions reads its operands and leaves them, so only this
count bounds it.

A glyph's heaviest load lies inside its face's design space, where the most
tuples apply, and not at the axes' ends:

| Heaviest load | Units | The limit is |
|---|---|---|
| Of the HarfBuzz, KaTeX, color-fonts, and Noto Color Emoji fonts in `target/data/` and of `tests/fonts/`, at each axis extreme, named instance, and 16 places inside each design space: glyph 1 of HarfBuzz's `BitcountInk.H.ttf` | 342.484 | 18 times that |
| Found in [searching](#margins-of-real-fonts) variable fonts' design spaces: glyph 1554 of Handjet, at `wght` 100, `ELGR` 1,35, and `ELSH` 15,5 | 3.247.831 | 1,94 times that |

### Fonts that need their bytecode

In some Chinese fonts of the 1990s, such as versions of PMingLiU and DFKai-SB,
each character is a composite of strokes that thousands of characters share, and
only its bytecode gives the strokes their places and lengths. Without it they lie
strewn about. To move each stroke whole would not mend that: of the 1.458 strokes
in subsets of these two fonts, the bytecode changes the shape of 1.448. Discovery
leaves such a font out, so that another font draws the text. A caller who opens
one by its path gets it, and can ask `Face::needs_bytecode`.

The font itself shows it. An ordinary composite's box holds the boxes of its
components. In such a font nearly every glyph has one and the same box, as large
as the em, so a stroke that its record moves lies outside its character's box. A
font needs its bytecode when, of its composites that carry some, most place a
component over a 16th of the em outside their own box. All 152 do in those two
subsets, whose fonts are from one foundry. None of the 96.989 in 489 other fonts
does. A font that draws well without its bytecode but gives its glyphs such boxes
would be taken for one that needs it. None of those 489 is.

## Conversion

`convert(data, to)` makes a font file whose outlines are of the kind you ask
for: TrueType's, quadratic curves in `glyf`, or cubic ones in `CFF ` or, for a
variable font, `CFF2`. It takes any font file of [Containers](#containers) and
gives an sfnt, or a collection for one. Making CFF outlines of a font that [needs
its bytecode](#fonts-that-need-their-bytecode) is refused. A face that has the
kind already keeps its outlines, and of a face with both kinds only the one that
FæType draws counts, `glyf`. The result lists its `Loss`es, each of which has a
sentence for a user to read, such as `the digital signature is left out`.

A `CFF ` table alone, or in a font without `head`, `hhea`, `hmtx`, or `maxp`,
comes out with the ones that it [lacks](#cff-fonts-that-lack-tables), as an
OpenType font too. Where its matrices do more than scale, which `head` has no
place for, its outlines are drawn anew in font units. No other table is made: a
font without a `cmap` still maps no character, and programs that install fonts
may ask for that, `name`, `OS/2`, and `post`.

It reads each glyph with FæType's own decoders, into its outline at the default
location and what each region of its variations adds to that. All that places a
point only adds to it or scales it, so one pass over the glyph gives both, in
which each tuple and each `blend` is read once. A component that a glyph has
several times is read once as well. Glyphs keep their numbers, and every table
that says nothing about outlines is copied byte for byte.

| Subject | To CFF | To TrueType |
|---|---|---|
| Curves | A quadratic curve is a cubic one exactly. Up to 16 that join smoothly become one cubic curve where it keeps within 0,0005 em of them, by default, at each region's peak, and halfway there, as it does if they were cut from one | As few quadratic curves as FæType finds that keep within 0,0005 em of the cubic, or half a font unit where that is more: 0,1 px at 200 px per em |
| Points | On the font's grid, or on halves or finer parts of it until an em has 1.000 of them | On the font's grid. A point on the curve that the two beside it imply is left out, but not at an extreme |
| What repeats | A composite is drawn into its glyph. What the charstrings have in common, from whole contours to a few numbers, is stored once, as subroutines. A charstring of more than 65.535 bytes is cut into some too | A glyph whose contours are those of whole other glyphs is a composite of these, as an accented letter is of the letter and its accent |
| Glyph names | From `post` into the charset. A font without names is keyed by CIDs that are its glyphs' numbers | From the charset into `post`. A font keyed by CIDs has none |
| Metrics | `HVAR` where the font had none, and `VORG` and `VVAR` for vertical layout | `hmtx`, `vmtx`, `hhea`, and `vhea` with the new outlines' bounds |
| Left out | `cvt `, `fpgm`, `prep`, `cvar`, `gasp`, `hdmx`, `VDMX`, `LTSH`, `DSIG` | Stem hints, `DSIG`. `gasp` asks for smoothing at every size |

A quadratic curve that became a cubic one alone comes back as one.

**Rounding.** The points at the default location move to the nearest place of
the grid, and each region's deltas are rounded so that they make good what the
regions before it are off by at its peak. So a point is off by at most half a
place at each peak, however many regions apply there.

**Overlapping contours** stay as they are. A `glyf` glyph has a flag for them. In
a `CFF ` table the losses count such glyphs, as some programs draw a hole where
two contours overlap.

**Points named by other tables.** A conversion changes the points of a contour,
and some tables name a point by its number. A `GPOS` anchor or a `BASE`
coordinate also gives a place, which stays. `GDEF`'s ligature carets, and
Apple's `bsln`, `lcar`, `opbd`, and `kerx` attachments by points, give the
number alone. They are left out, and so is what `kerx` kerns by the tuples of
`gvar`, and the losses say so. The other subtables of `kerx` stay.

**Variable composites.** `VARC` makes a glyph of others, each at a place of its
own in the design space. It names glyphs and axes alone, so it is right over the
other kind of outlines too, and stays: HarfBuzz draws the 10 variable `VARC` fonts
of its tests within 0,2 % of an em of what they were. It is left out, and the
losses say so, where a glyph came out blank or without its variations, and in a
font without `fvar` whose outlines have variations, as only `VARC` uses these.

**Kerning in `kern`.** OpenType has this table beside TrueType's outlines alone,
and browsers ignore it in a font with CFF ones. It stays, for the programs that
read it there, and the losses name it if `GPOS` has no kerning.

**What a variable font cannot keep.** A glyph is not linear in its regions where
a `blend` takes the results of others, or where its variations choose a
subroutine or may turn a `flex1` from one axis to the other. One of more than 464
regions passes the operands that `CFF2` can blend, and one with many points and
regions can pass the 65.535 bytes that `gvar` has for a region's deltas, or the
196.605 that a CFF glyph gets, near the most that HarfBuzz draws of one.
Each keeps its default outline alone, and the losses count it. One with too many
bytes, or whose variations take points farther than the 16 bits of the new
format, first loses its variations along the axis that most of its regions
restrict, then along the next, until it fits, and is right wherever these axes
are at their defaults. The fonts this meets draw a letter with many copies of
one component, as TrueType stores those once: 952 of Bitcount's 1.044 glyphs and
1.575 of Handjet's 1.605 no longer vary with the shape of their dots (`ELSH`),
but still with the weight and the other axes. A font whose regions pass the
65.535 bytes that `CFF2` has for them is refused.

**Hostile fonts.** Reading, finding unions, fitting curves, drawing
charstrings, and finding the points that other tables name take from one budget
for the whole file: 2³⁰ units of decoder work and 2⁸ for each of its bytes, 2³²
at most. A unit is 30 to 110 instructions. Of the fonts tried, Handjet takes the
most, 554 million units, 48 % of its budget. A glyph that cannot be read, or
whose default outline does not fit the other kind, is blank and counted. The new
file has the size limit of a decoded one, and so have the tables made for it
together.

## Grid fitting

At small sizes and low pixel densities, a stem or a letter's top that ends
inside a pixel blurs. Grid fitting moves outline points so that stems and
alignment zones (the heights letters share, such as the baseline and the
x-height) land on the pixel grid. It uses data only, and never font code.

| Condition | Mode |
|---|---|
| Device scale (device pixels per logical pixel) ≥ 1,5, or size ≥ 24 ppem | None. Glyphs are placed at horizontal subpixel positions |
| Lower density and size < 24 ppem | Light: vertical movement only. Horizontal subpixel positions are kept |

A hint style replaces the size rule below device scale 1,5. It is
Fontconfig's `hintstyle` for the matched face, or one the caller passes, such
as GNOME's `font-hinting` when its `font-rendering` is `manual`:

| Hint style | Mode |
|---|---|
| `none` (`hintnone`) | None |
| `slight`, `medium`, `full` | Light |

At scale 1,5 and above no fitting applies whatever the hint style.
Fontconfig's stock `10-hinting-slight.conf` sets `hintslight` everywhere, and
would otherwise make the scale rule unreachable.

Light mode takes its stems and zones from one of two sources:

| Source | Used for | What it gives |
|---|---|---|
| Stem hints | CFF and CFF2 glyphs with usable hints | The charstring's horizontal stems, with `hintmask` selecting the active ones per segment. The alignment zones come from the font's hint settings, its Private DICT: `BlueValues`, `OtherBlues`, `BlueScale`, `BlueShift`, and `BlueFuzz`, clamped to the specification's ranges |
| Outline analysis | `glyf` faces, and CFF glyphs without usable hints | Stems and zones measured from the outlines themselves |

Outline analysis works in two stages:

- **Per script:** it measures standard stem heights and the alignment zones,
  which autohinters call blue zones (baseline, x-height, cap height, ascender,
  descender), from reference characters of Latin, Greek, Cyrillic, Hebrew,
  Arabic, Devanagari, CJK, and other scripts with such zones. The characters
  are those that the ttfautohint manual (1.8.4) lists for FreeType's
  autofitter, without its clusters and its subscript, superscript, and
  Khmer-symbol styles, plus FæType's own CJK set. In a face without Latin
  letters, the digits measure Latin's zones, and in one without digits either,
  the first of the other scripts that it has.
  Symbol faces, those whose best `cmap` subtable is 3/0 without a
  [font page](#cmap-characters-to-glyphs), have no reference characters.
- **Per glyph:** it finds the outline's nearly horizontal stretches (segments),
  links those on opposite sides of the ink into stems, and groups those at one
  height into edges.

Segments, links, edges, and interpolation follow the published design of
FreeType's auto-hinter (freetype.org/autohinting; Turner and Lemberg, TUGboat
24:3), with FæType's own thresholds. FæType adds segments at curve extrema and
at pointed tips at a glyph's top and bottom.

Edges snap to blue zones and the pixel grid, and the outline's points follow.
With stem hints, a point keeps its proportion between the nearest edges of the
stems active where it is drawn, and one past the outermost edge moves with it.
With outline analysis:

| Points | Move |
|---|---|
| Of a segment | With the segment's edge |
| Strong: on-curve points elsewhere where the contour turns by more than about 4,8° | In proportion between the nearest edges below and above, or with the outermost edge when they lie past it |
| Weak: control points and smooth on-curve points | In proportion between the nearest moved points of their contour, or with the nearer one when they lie outside both |

The cost is O(p log s + s log s) per glyph for p points and s segments or stems,
and O(s) more for each `hintmask`, over 96 stems at most.

Whoever draws a text says which reference characters fit a glyph, since the text
tells its script and no search of the font does: `Mode::Light` holds them, and
`Reference::of` gives them for the script of a run (`GlyphRun::script`) and the
character that a glyph draws.

| Character | Fitted by |
|---|---|
| A letter or mark, and a sign that only some scripts use, such as the Arabic comma or the danda | The characters of its text's script. Khutsuri, which Unicode counts as Georgian, has its own |
| One that every script uses (its Script_Extensions are Common alone), such as a digit, a parenthesis, or a currency sign | Latin's, whatever script surrounds it, so that a number looks alike in every row of a list and the [atlas](#atlas) keeps it once |
| One of a script without reference characters, or of a text of no script | Latin's |

An instance measures a script when it first analyses an outline by its reference
characters (`FaceInstance::fit_style`), loading each of them once. A `Scratch`
keeps the zones and stem scaled for the instance, size, and reference it last
fitted by.

A script's reference characters load within 2²⁶ units of
[decoder work](#outlines-and-variations) together (`MAX_REFERENCE_WORK`). One
past that counts as a character that the face lacks. The heaviest found in
[searching](#margins-of-real-fonts) are those of Handjet's Armenian, which take
31.143.119 units, 2,2 times less.

## Shaping

Shaping turns a run of characters in one face, script, language, and direction
into placed glyphs. The [shaping documents](shaping/shaping.md) state every rule
of it, and the code in `src/shape/` cites them by file, section, and number.
This section says how the code carries the rules out. What a caller may rely on
stands in the [module's documentation](../src/shape/mod.rs).

| Files | Own |
|---|---|
| `run.rs` | The order of a run, and what a face keeps |
| `lookups.rs` | The lookups of `GSUB` and `GPOS` and their subtables, as far as they are [there](shaping/shaping.md#what-is-not-there) |
| `tags.rs`, `recipe.rs` | Which lookups and steps a request comes to |
| `read.rs`, `letter.rs` | The way from characters to the first glyphs |
| `row.rs`, `breaks.rs` | The run's glyphs, and every change to them; where the text can't be cut |
| `syllable.rs`, `script/` | What single scripts do |
| `walk.rs` | Where each lookup is tried, and in what order |
| `pieces.rs`, `notes.rs` | Text that is [put together](#text-shaped-before) from what earlier runs had, and what a run shows of how far its rules reach |
| `held.rs`, `ledger.rs` | What runs [learn](#what-a-face-keeps) of the font for the next ones |
| `sieve.rs` | The glyphs that a lookup can begin at, in a few bits |
| `rules.rs`, `compare.rs`, `sets.rs`, `substitute.rs` | One lookup at one glyph |
| `apple.rs` | [`morx`](shaping/apple.md) |
| `vertical.rs` | The presentation forms of [vertical runs](shaping/vertical.md#presentation-forms) |
| `position.rs`, `kern.rs`, `beside.rs` | Advances and offsets: by `GPOS`, by `kern`, and by outlines |
| `work.rs` | The count of work |
| `cache.rs` | The [last runs](#shaping-cache) |

A run passes through these stages. Beside the lookups each is O(glyphs), but
where it sorts n marks of a letter or n glyphs of a syllable, in O(n log n):

1. **Read.** Characters become letters, and letters become glyphs in the row.
2. **Substitute.** The script cuts the row into syllables and takes its first
   steps. Then the lookups of `GSUB` run with the script's steps between them,
   or `morx` does.
3. **Place.** Each glyph takes its advance, and the lookups of `GPOS` and the
   table `kern` run. Until the next stage, an offset counts from the glyph that
   its own hangs or sits on.
4. **Settle.** One pass turns these links into offsets on the line, each link
   once however long the chain is.
5. **Close.** The glyphs go into the order of the page, hidden ones vanish, and
   the glyphs of a cluster share their flag.

### The row

A run is one vector of records from its first character to its last lookup. A
record has 32 bytes: the glyph, its advance and cluster, the character it was
read from, its classes in `GDEF`, its syllable, the ligature that it belongs to,
one bit for each feature that is on at it, and what became of it. So a lookup
that passes over a glyph reads that record and at most a mark filtering set.

- **Only `row.rs` changes a record.** All other code calls its functions, so the
  rules of clusters, flags, ligatures, and hidden characters each stand in one
  place.
- **An edit costs what it changes.** The vector has a gap that goes along with
  the edits, so a pass with any number of them moves each record once. A machine
  of `morx` can come back to its mark from any distance, so what it inserts and
  rearranges there waits until it sets another. The clusters that its ligatures
  join wait until its end.
- **An edit is made whole or not at all.** It is charged to the run's
  [work](#work-and-its-limits) before it begins.
- **A search passes over a glyph once.** While a lookup is at work, the row knows
  the stretches that its searches have gone past, for each thing that one can look
  for under each view, and the next search of that kind gets past them in one
  step. An edit cuts out of them what it touches and leaves the rest. At most one
  stretch for each glyph is kept, or 16.384 in a shorter run, and each has cost
  the run at least sixteen looks.
- **A flag costs the same for any range.** What a rule takes in is kept as its
  lowest and its highest cluster, apart from the glyphs, which may change, move
  and leave. The last stage goes through the clusters once and finds which lie
  inside such a range.

### The recipe

A request (a script, language, direction, features, and the instance's
coordinates) comes to a *recipe*: the lookups in the order in which they run,
the script's steps between them, and who positions the glyphs. Each *entry* of
it has a lookup, the bits by which it is on, the joiners that it steps over, and
whether its matches stay inside a syllable. The walk reads no feature list, no
language system, and no caller's request.

A feature that is on everywhere has no bit. The others share the 32 bits of a
record. The script turns them on at its glyphs, such as `init` at the first
letter of an Arabic word, or the caller does for a range.

A recipe is found in two steps:

1. The *question* is what the request means to this font: the shaper, the script
   and language system that `GSUB` and `GPOS` have for it, the record of the
   feature variations, and those of the caller's features that the font has.
   O(log scripts + log languages), and the caller's features.
2. The recipe is made of the question alone, so all requests that ask the same
   share one.

### The walk

The walk takes the entries in order and tries each one from the first glyph to
the last, or backwards for a reverse chain. At a glyph `rules.rs` asks the
lookup's subtables until one applies. The same function serves `GSUB` and
`GPOS`, and a rule that calls lookups calls it again one level deeper. The cost
is O(entries × subtables × glyphs × log glyphs covered), and that of the rules
begun.

Most lookups do nothing at most glyphs, and two things find that out for less
than a try:

- **Marks.** When earlier runs have [learnt](#what-a-face-keeps) a box, 64 bits
  stand beside each record, one for each of 64 entries, saying whether the entry
  may act on the glyph. An entry goes only to the glyphs marked for it, and one
  that no glyph is marked for is left out whole. An edit takes the marks of the
  glyphs that it changes and of the one before them, and these are asked for
  again before the next entry. Without a box no marks are kept.
- **Sieves.** A recipe keeps which glyphs each entry and each of its subtables
  begin at: 256 and 64 bits, by the last bits of the glyph's number, and the first
  and the last one of a subtable. Of a coverage that lists more than 64 glyphs or
  ranges only the two ends are read. The row has a sieve of its own glyphs, and an
  entry whose sieve shares no bit with it is passed by in one step. A try goes
  through the sieves of the subtables alone, and only where one has the glyph does
  it read of that subtable, first the coverage (shared across subtables that name
  the same one) and then the rest.

A contextual lookup can hold a rule for each distance at which some glyph may
stand, each in a subtable of its own, and Duployan's do. So a try finds the
glyphs around its own once, for all rules of all subtables, each with the last
answer of a class table or a coverage about it.

The rules of a set mostly fail at the same place, the nearest glyph beside the
first one. Before scanning a set of fewer than 32 rules by glyph, a try checks
whether what stands beside the first glyph rules every rule out (`compare.rs`). Where a rule
fails, those behind it that ask for another glyph there are passed over, for a
comparison each (`compare.rs`). A set of eight rules or more keeps lists of the
rules that each failure has left, so that the next failure looks at those alone,
and the same letters go from list to list, a step for each failure (`sets.rs`). A
list costs more than one search, so a set has them once as many of its rules have
been passed over as there are in it.

A subtable with one rule by coverage keeps which glyphs that rule rules out at the
nearest place, 31 bits by the last bits of their numbers, from its first try on.
Then what stands beside the first glyph (including the end of the row or syllable)
tells that the rule doesn't fit before its coverage or anything else of the
subtable is read (`lookups.rs`).

### Scripts

What a script does is a constant, a `Part`, and all scripts share the walk. The
Default and Hebrew parts are empty.

| A part has | For |
|---|---|
| Stages | The features that it asks of `GSUB`, each with where it is on and how it takes joiners and syllables, and a step behind the stage |
| Fixed features | Those that a caller cannot change |
| A kind for each character | What the script takes it for, such as a consonant or a left matra |
| A rewriting of letters | Other characters in the place of a letter's, as for Hangul and Thai |
| An automaton | The cut into syllables, which `tools/ucd-gen/` makes from Unicode's data and the grammars |
| First and last steps | What it does before every lookup, and to the finished glyphs |

A step is a function that works on the row, such as the reordering of syllables.
`script/common.rs` has what the scripts with syllables share. A new script needs
its tags and its shaper in `tags.rs`, and a part if none fits.

### Work and its limits

A hostile font can make a few characters cost any amount of time, so a run
counts its work and stops at a [limit](shaping/shaping.md#limits). The count is
a number of things done, never a time, so a run ends at the same place on every
machine.

- The units weigh alike, so that a font gets as far with one kind of work as
  with another. One is about 400 instructions: what a subtable does at a glyph
  where it begins. A question costs a quarter: whether a subtable begins at a
  glyph, whether a rule or a glyph fits, what `GDEF` says of a new glyph, which
  lookup a rule names. A single step costs a sixteenth: a value compared, a link
  followed, a glyph that the walk goes by, a search looks at, or an edit moves.
- Whatever a font or a text can make repeat is charged. An uncharged loop is a
  fault, and `tests/hostile/` looks for them with fonts built for it.
- What is asked before a run begins has limits of its own: the bytes that the
  check of `morx` reads, however often it comes to the same ones, and the
  subtables that a recipe takes in.
- When the work is spent, no other lookup begins. A script's steps still run, as
  each goes through the row a fixed number of times, but arrange no other
  syllable.

A real font loses nothing to the limit. Noto Sans Duployan needs by far the most,
as a letter can become 290 glyphs there. The most units for each character that
searches among 807 fonts of all scripts have found, with letters chosen for what
they cost:

| Characters | 1 | 3 | 7 | 100 | 10.000 |
|---|---|---|---|---|---|
| Noto Sans Duployan | 34.438 | 32.939 | 32.691 | 31.606 | 31.485 |
| Noto Sans Grantha | 1.156 | 1.457 | 1.407 | 2.154 | 2.183 |
| Noto Nastaliq Urdu | 636 | 760 | 906 | 1.000 | 1.006 |
| All others | 482 | 489 | 491 | 493 | 493 |
| The limit | 75.000 | 68.333 | 66.429 | 65.100 | 33.601 |

And with running text, the most of any piece of that length. The texts are the
Universal Declaration of Human Rights, samples and the translations of desktop
programs, in more than 140 scripts, each repeated where it is too short. For
Duployan they are French, English and Chinook Jargon put into its letters:

| Characters | 100 | 1.000 | 10.000 |
|---|---|---|---|
| Noto Sans Duployan | 10.905 | 10.162 | 10.107 |
| Noto Sans Grantha | 605 | 531 | 520 |
| Noto Nastaliq Urdu | 251 | 235 | 236 |
| All others | 228 | 202 | 199 |

So the first 5.000 characters of a run have twice what the dearest letters need,
and the rest have what any font but Duployan's needs. In that one a run comes out
whole up to 11.000 of the dearest letter, or 39.000 characters of running text.

A hostile font can use all of it, at up to about 1.000 instructions a unit. The
dearest one known, whose rules call one another down to 8.000 subtables that begin
at other glyphs, takes 66 × 10⁹ instructions for a line of 1.000 characters. One
whose rules each look for another glyph past all the joiners takes 52 × 10⁹, and
154 × 10⁹ in HarfBuzz 15.2.0. With four rules of 900 glyphs that fail at the last
one it is 31 × 10⁹, and 69 × 10⁹ in HarfBuzz. A longer run takes 328 × 10⁹ in the
dearest font for its first 5.000 characters and 2,2 × 10⁶ for each further one:
430 × 10⁹ for 51.200. With 32 subtables of 32.000 rules that fail, those take
92 × 10⁹.

Three things take reads of outlines: the advances of a variable font without
`HVAR`, or `VVAR` in a vertical run, the vertical origins of a font without
`VORG`, and the places of marks in a font without `GPOS`. A variable or CFF font
has to load each outline for the last two. A unit of
[decoder work](#outlines-and-variations) then counts five sixteenths. The share
of each of the first 5.000 characters is thus 208.000 of these units, 4,3 times
what the heaviest glyph of a real font without `GPOS` needs, a flag of Noto
Color Emoji's CFF build. Each further one has 7.040, which among those fonts
only glyphs of Noto Color Emoji pass. Once the run's work is spent no other
outline is read. An advance is then that of the default location, and a vertical
origin the ascender, so a run passes its limit by one outline at most.

### What a face keeps

A face keeps what shaping prepares from its first run on, for all its instances
and all threads:

- where its tables stand, and `morx` checked or `kern` indexed if they serve it;
- the last 16 requests with their recipes, which hold the place, the type and the
  two outermost glyphs of every subtable that they come to, and what the
  [only rule](#the-walk) of one asks for once runs have met it;
- what the runs of each recipe have learnt.

Nothing of `GSUB`, `GPOS` and `GDEF` is read or checked in advance: a recipe costs
O(lookups + subtables) of those that its features name, and a run reads the
rules, coverages and values that its glyphs lead it to. Each is judged there, by
[one rule](shaping/shaping.md#what-is-not-there). `morx` is checked and `kern`
indexed once, before their first use. No lock is held while a run shapes.

The runs of one recipe at the same coordinates share what they have learnt: the
[pieces](#text-shaped-before) of the text shaped so far, and a
[box](#what-a-glyph-does) with what the rules do. If a rule asks for the size, they
share it with runs of that size alone. A run takes all this along and brings it back,
so threads never wait for each other. One that finds it gone starts anew. The first
run of a request has nothing, unless its text has 64.000 bytes or more: learning makes
a short run a third dearer, and many a face shapes one short text and no more.

**Its size is bounded.** The recipes of a face and what their runs have learnt take
2 MiB at most while no run is at work. Past that what was longest unused leaves.
Pieces and boxes of 1 MiB learn nothing more, and a recipe keeps those of at most 16
different coordinates and sizes.

#### Text shaped before

Text is made of few things. So a run that comes after others looks nearly all of its
text up (`pieces.rs`), at 200 to 400 instructions a glyph in most scripts.

A run falls into *pieces*, whose glyphs come out the same whatever stands beside
them. A piece is one *letter*, a character with the form that its neighbours give
it, or the letters that a rule, a cluster or a syllable has joined. Kept is

| For | |
|---|---|
| A letter | The number of its piece |
| A piece | Its glyphs, 10 bytes each, and the numbers of its first and its last *side* |
| A side | What rules see from beyond that end: the letters there, and the glyphs nearest to it as they were from entry to entry, with those that one try took or made together. They are as many as the piece's own tries had looked at before one looked across |
| A piece and the next letter | That they join, and to which piece |
| Two letters, or two sides | That they stay apart, with what the pair adds to the first one's advance, and whether a break between them is unsafe |

Nothing is kept of two letters side by side if no try in the one looks at the next
and none in the other looks back, as with most ideographs.

- **What isn't known is learnt in a lesson.** The unknown places of about 512 bytes,
  each with the piece before it and the one behind it, are put one behind the other
  and shaped as one text. It goes the way of every run, but notes how far each try
  looks, what each change joins, and what each pair adds. From that it falls into
  pieces. What a text shows of its pieces holds wherever they stand, so a text made up
  for that teaches as well as a real one. If a rule takes in more than the pieces
  beside a place, the place is learnt by itself, with 8 to 128 characters around it.
  The first lesson goes without a box, as that costs more to fill than it gives back
  for a short text, and once runs need no lessons the box is let go.
- **It never changes a result.** Take a run whose pieces and pairs are all known, and
  go through its tries in their order. If all before one have done to each piece what
  they did in the lesson that it was learnt from, this one sees what it saw then,
  and does the same: a try that looks farther than the piece beside its own has
  joined the pieces between. A pair is known by its sides only if no try across the
  break looked past them. For what can look across from a piece begins at glyphs that
  its side shows, and sees the same there. At the end of the run a piece comes out as
  beside any that it stays apart from, since no rule asks for nothing. Only the table
  `kern` does from right to left, where a mark begins a pair at the end alone. There the
  end is looked up like a piece. `pieces/tests.rs` compares runs that are put together
  with runs through the lookups, on random fonts.
- **Some runs are left to the lookups:** with `morx`; with a table `kern` that moves
  glyphs across the line; turned round; with a feature on a part of the text, or a
  drawn alternate; that begin with a mark; and Indic ones that begin inside a word. So
  is one with something new beside a fraction slash, a stretching mark, or a Universal
  word form, one with a piece of more than 400 glyphs, and one where 128 characters
  around a place don't show how far a rule looks.
- **Lessons take from the run's [work](#work-and-its-limits)**, a sixteenth at most,
  and one notes 3,2 MB at most. A run that would need more goes through the lookups.
- **Once there is no more room,** the run at work goes through the lookups, and the next
  one starts again from nothing.

#### What a glyph does

What an entry does at a glyph mostly depends on this glyph and the next one alone. So
for the lookups the box has (`held.rs`)

| For | |
|---|---|
| A glyph | The entries that begin at it: those that cover it in a subtable and don't pass over it. If there are none, one bit says so |
| A glyph and the next one | Those of them that may still act there, and the sum that the others add to the first one's advance. So a kerned pair costs one addition |

- **It never changes a result.** An entry leaves a pair only once a try there has
  read nothing but these two glyphs, and either did nothing or only added to the
  advance. What isn't known leaves every entry on. `held/tests.rs` compares runs
  with a box in any state with runs without one, on random fonts.
- **Sets of entries are kept once.** Many glyphs share one, so a glyph or a pair
  takes 8 bytes: its key, the number of its set, and its sum.
- **What a run learns counts apart**, up to a sixteenth of its
  [work](#work-and-its-limits). So with a box no run spends more than without.
  As it may spend less, a hostile font's text can depend at the limit on what was
  shaped before, but a real font's never does.

### Shaping cache

A `ShapeCache` belongs to one user, whom it gives the result of an earlier run
again (`Arc<ShapedRun>`). A run is known by all that its result depends on:

- the face and its coordinates, the size, script, language, direction, and
  features;
- its text;
- the characters around it that count, at most 5 on each side, and whether the
  text ends there.

A hit compares all of these, not only a hash, in O(bytes of the text +
features). The hash has a random seed, and a look-up compares a bounded number
of keys, so no text can slow it down. The cache holds at most 4 MiB, its keys
and its table included, and the runs used longest ago leave first.

## Math table

A math font's `MATH` table gives the distances and glyph forms that formulas
need. `MathTable<'a>`, from `FaceInstance::math(size)`, is a bounds-checked
view of it at an instance and a size in device pixels per em. FæType does not
lay out formulas. A caller's math layout does, by TeX's rules, and takes every
dimension from this table.

| Subtable | Accessors |
|---|---|
| `MathConstants` | All 56 constants (below) |
| `MathGlyphInfo` | The italic correction (the space a slanted glyph needs after it); the top accent attachment, by default half the advance that the caller passes; the coverage of extended shapes; and math kerning. A glyph has a kern list with correction heights for each of its four corners, and `kern_at(glyph, corner, height)` searches the heights in it by halving |
| `MathVariants` | `min_connector_overlap`, and the vertical and horizontal constructions of a glyph: size variants with their advances, and assemblies. An assembly builds a large glyph from parts, each with its start and end connector lengths, its full advance, and a flag when it is an extender, a part that repeats |

The constants are:

- three percentages, unscaled: the two script scale-downs and the raise of a
  radical's degree;
- 53 lengths: the axis height, which operators and fraction bars are centred
  on, the values for fractions, radicals, stacks, sub- and superscripts, limits,
  accents, overbars, and underbars, the minimum heights of delimited
  sub-formulas and of display operators, and the leading between formulas.

A length is scaled by size / units per em, unrounded. It includes its hinting
device deltas at the size rounded to whole pixels per em, converted as those
of `GPOS` are, and its VariationIndex deltas from the item variation store of
`GDEF`, as fontTools and HarfBuzz read `MATH`'s.

**Stretching.** `stretch(glyph, axis, target) -> Stretched` finds a form of a
glyph, such as a bracket, that is at least `target` long, if the font has one.
It returns the first of these that exists:

1. The first size variant whose advance reaches `target`.
2. The assembly, when it has at most 64 parts. It takes the fewest
   repetitions of its extenders whose maximal length, with every joint
   overlapped by `min_connector_overlap`, reaches `target`. Extenders repeat at
   most 1.000 times, so an assembly at that cap may fall short of `target`. An
   assembly that no extender lengthens serves only the targets it reaches.
3. The largest variant.
4. `Unchanged`: for a glyph without a construction, for a construction with
   neither a variant nor a usable assembly, and for a NaN target.

An assembly shrinks to its target as the OpenType `MATH` chapter builds
assemblies. Each joint starts from its connectors' full overlap, the length of
the shorter connector. All shrink by the same amount, each stopping at
`min_connector_overlap`, until the length equals `target`. Where the connectors
cannot overlap enough, the length stays above `target`. MathML Core uses one
overlap for all joints, which gives other lengths where the connectors differ.

`stretch` takes O(log constructions + variants + parts²), and walking the
assembly's glyphs O(parts × repetitions).

The smaller forms of script-size letters come from shaping with the `ssty`
feature, and dotless bases for accents from `dtls`, both through ordinary
shaping.

## Paragraph layout

Layout turns a text of one or more paragraphs, with its styles, into lines of
placed glyphs. It takes five steps, each described below:

1. Itemise: split the text into runs that shape alike.
2. Shape each item.
3. Break the lines.
4. Reorder and align each line.
5. Hit-test: turn points into cursors and cursors into carets, on request.

[An edit](#paragraphs-and-edits) of the text takes the first four again for the
paragraphs that it touches, and no others.

| Term | Meaning |
|---|---|
| Bidi level | UAX #9's number for a character's direction in bidirectional text: even runs left to right, odd right to left |
| L1, L2, X9 | Rules of UAX #9. L1 gives the white space that ends a line the paragraph's level, L2 reverses the runs of each level into the order they are drawn in, and X9 removes invisible direction characters |
| Grapheme cluster | What a reader sees as one character, such as a letter with its accents or an emoji sequence (UAX #29) |
| NFC, NFD | Unicode's composed and decomposed forms of the same text |
| VS15, VS16 | The variation selectors U+FE0E and U+FE0F, which ask for a character's text or emoji form |
| Item | A run of text that shapes as one |

### Step 1: itemise

The text splits where one of these changes:

- the bidi level;
- the script, where common and inherited characters, such as punctuation, take
  the surrounding script;
- the presentation, emoji or text (below);
- the face;
- in vertical lines, whether the characters stand upright or lie on their side
  ([Vertical text](#vertical-text));
- the style properties that change shaping: font, size, weight, variations,
  features, letter spacing, and language.

A tab is an item alone, and so is a [box](#step-2-shape).

A change of colour or decoration splits only the painted runs, so Arabic
joining, ligatures, and kerning continue across it. A glyph that spans such a
change paints in the style of its first character. Itemising takes
O(characters).

**Presentation.** A cluster's UTS #51 properties decide whether it is drawn as
emoji or as text, and so the order in which faces are tried for it:

| Cluster | Presentation | Face order |
|---|---|---|
| An emoji ZWJ, modifier, flag, tag, or keycap sequence; an `Emoji` base followed by VS16; or an `Emoji_Presentation` base without VS15 | Emoji | 1. Faces with colour glyphs (COLR, SVG, CBDT, sbix), in chain order. 2. The faces of the `emoji` alias. 3. The rest of the chain |
| An `Emoji` base without `Emoji_Presentation` and without VS16; or an `Emoji` base followed by VS15 | Text | 1. The span's first face and the faces without colour glyphs for the base, in chain order. 2. The rest. So a colour text font chosen first keeps its digits and symbols, and an emoji font after it does not take them |
| Anything else | Text | Chain order |

- A face's `cmap` format 14 entry for the base and selector picks the glyph,
  both for shaping and for the colour test of the text order.
- A ZWJ sequence that the chosen colour face has no ligature for shapes as its
  visible components with the joiners hidden, the fallback that UTS #51
  describes, and stays in one face.
- Each glyph run records its presentation.

**The face of a cluster.** Each grapheme cluster takes the first of these:

1. The first face, in its presentation's order, that covers all its code
   points in either its NFC or its NFD form. So canonically equivalent text
   picks the same face.
2. The first face, in that order, that covers its base character.
3. The chain's first face, which draws what it lacks as `.notdef`.

An edit seeks it once for each distinct cluster of a script, in styles that
share their faces and language, of the text that it lays out.

A cluster of characters that shaping hides, such as a soft hyphen, a word
joiner, or a bidi mark, is asked for no face. It stays in the item of the
cluster before it, or at the start of a run of one level and style in that of
the one after it. So it parts no word that a fallback face draws.

Some characters count as covered without a glyph of their own:

| Characters | Counted as covered by |
|---|---|
| What shaping hides, every `Default_Ignorable_Code_Point` but the Hangul fillers and the shorthand format controls: ZWJ, ZWNJ, variation selectors, bidi marks and isolates, the soft hyphen, the word joiner, CGJ, and tag characters | Every face |
| The tab, and the separators that end lines, which draw nothing | Every face |
| Unicode spaces (`Zs`), except U+1680 OGHAM SPACE MARK, which has a visible glyph | Every face with U+0020, which draws them, as in HarfBuzz's space fallback |

**The chain.** A style names its faces in one of two ways:

- as a chain of face instances;
- as a family list with a weight, width, slope, and variations, which
  [discovery](#discovery) resolves per script and presentation.

The chain of a family list is made from discovery's
[fallback](#discovery) steps:

- Its first three steps, in rank order: the families, the families that the
  aliases add, and the Linux default. Each face is at the axis values that
  matching chose, then at the style's variations.
- For emoji presentation, the default step, which is the `emoji` alias and
  Noto Color Emoji, gives the faces that the table above calls the `emoji`
  alias's.
- A cluster that none of them covers takes the last step, any face that covers
  it, before the face that covers its base.

A family list's first face is the one that matching gives, else its chain's
first, else the first face of the collection that loads. With none, its text
has no glyphs (see [Failure modes](#failure-modes)).

### Step 2: shape

Each item is shaped through the [shaping cache](#shaping-cache) that you pass,
with up to 5 code points of context on each side. The context decides Arabic
joining, and whether a leading mark gets a dotted circle across an item
boundary. Lookups see only the item's own glyphs. That suffices, because changes
of colour and decoration do not split items.

A grapheme cluster takes its first character's level and style. The glyphs that
shaping parts it into, such as those of a conjunct that its face does not form,
stay one cluster. A ligature over several grapheme clusters is parted into
theirs. So every line end, caret, hit, justification opportunity, and ellipsis
falls on a grapheme boundary, and on any of them.

A ligature's parts divide its advance at the carets that the `LigCaretList` of
`GDEF` gives it. Without one they are equal, apart from characters that shaping
hides, which take nothing. The carets of format 2 count as absent, since they
are given as an outline point. The glyphs belong to the first part that shows,
where the ligature begins: no justification goes between it and the parts after
it, and a break inside is unsafe.

**Letter spacing.** A style's `letter_spacing` is a length in pixels, as its
size is, and may be negative. It stands between characters as CSS Text 4 (8.2)
has it:

| Where | Space |
|---|---|
| Between two grapheme clusters | Half of each one's spacing, so the mean where their styles differ. A caret stands between the halves |
| At the ends of a line | None. A right-aligned or justified line ends flush |
| Beside a character that shaping hides | As if that were not there |
| Between two letters or numbers of a cursive script, such as Arabic, Syriac, or Mongolian | None, so a word stays joined and takes space at its ends alone (8.2.1). The scripts are those that Appendix D lists, and the others whose letters have joining types. The ends are those in the order of the text, so where a number follows a letter directly, the space that is due after the number stands between the two |
| In a ligature | None between its parts. Characters that spacing parts form no optional ligature (`liga`, `clig`), unless the style's own features turn it on |
| In a cluster that ends in a Thai or Lao sara am | A whole one before its sara aa, which is a letter of its own (1.3.1) |
| Before an ellipsis | The whole spacing of its own style, which CSS leaves open |

The amount is added to the clusters' advances after shaping. So texts that
differ only in it share their runs in the [shaping cache](#shaping-cache), and
every sum, search, and caret below has it already.

**Inline boxes.** A formula or a picture in a sentence is a box that you draw
yourself. You write U+FFFC OBJECT REPLACEMENT CHARACTER in the text where it
stands, in a span whose style has an `InlineBox`: a width, and an ascent and a
descent about the baseline. So a box moves with the text around it in an edit, and
`Line::boxes` gives the place of each. Shaping makes it a cluster of that width
without glyphs, and it goes through the steps below as any character does, by the
properties of U+FFFC:

| Question | Answer |
|---|---|
| Breaks | One before it and one after it (UAX #14, class CB), except where a character beside it forbids one: a closing bracket, comma, or full stop after it, an opening bracket before it, a word joiner, or a no-break space. CSS Text 4 (6.1) breaks beside a no-break space too, for the sake of old pages |
| Direction | A neutral, which goes with the text around it |
| Height | The line is as high as it, and as the text of its style's first face with its line gap. The gap adds nothing to a higher box (CSS Inline 3, 5.3) |
| Baseline | Its baseline is the alphabetic one of its paragraph, as CSS Inline 3 aligns an image or formula in a sentence. In vertical lines it is the [central](#vertical-text) one |
| Letter spacing | A run of boxes counts as one character (CSS Text 4, 8.2) |
| Decorations | It has no glyph run, so no underline runs across it |

### Step 3: break lines

Lines break greedily at the opportunities of UAX #14, the places where a line
may end, and between the words of Thai, Lao, Khmer, and Myanmar, which have no
spaces between them ([Unicode](#unicode)). Advances come from the shaped runs.

| Case | What happens |
|---|---|
| The break falls at a glyph flagged unsafe to break | Both pieces are shaped again, and the line ends there if it fits as it is then. Shaping sets the flag wherever a substitution, ligature, joining form, or kerning pair spans the boundary |
| The break falls elsewhere | The glyphs split as they are |
| A word is wider than the line, and so has no opportunity in it | It breaks at grapheme boundaries, as with CSS `overflow-wrap: anywhere`. So a line overflows only where one grapheme cluster is wider than it, or where the work below has run out |
| The layout has a line limit, and the text goes on past it | The last line ends with an ellipsis, U+2026 from the fallback chain, after the last grapheme cluster that fits, at the end of the paragraph's own direction |

Words are not hyphenated: a soft hyphen draws nothing and is no place to break,
as with CSS `hyphens: none`.

**Tabs.** A tab draws nothing and advances to the next tab stop, as CSS Text 3
(4.1.2) has it.

- The stops lie at multiples of eight spaces, `tab-size`'s initial value, in the
  first face, size, and letter spacing of the text's first span.
- What follows a tab starts on the stop. The letter spacing before it lies
  before the stop.
- A stop less than half a "0" away is passed over for the next.
- They are measured from the line's start before its indent, where CSS measures
  from the edge of the block that holds it. The two are the same on a line
  aligned to the start. On any other, the line's place depends on its width, and
  so on its tabs, and the stops move with it.
- Justification widens only what follows the last tab among a line's content,
  so that text stays at its stops.
- A tab has a glyph run without glyphs, over which its span's underline can
  run on.

Every other control draws its face's glyph or `.notdef`, visible as CSS Text 3
(4) asks.

**Indent.** `ParagraphStyle::indent` moves the start edge of a paragraph's first
line, on the right in a paragraph that runs right to left, as CSS `text-indent`
does (CSS Text 4, 9.1). The line breaks, aligns, justifies, and is cut in the room
that is left.

- A paragraph is one of UAX #9, so a line after a line separator (U+2028) is not
  a first one, and the empty line after a paragraph separator is.
- A negative indent starts the line outside the layout, which leaves it more
  room.
- The tab stops stay where those of the other lines are. So a list's lines hang
  from its label with an indent of minus the label's room: the text that a tab
  parts from the label starts at the first stop, 0, where the lines below it
  start.

Each paragraph keeps its shaped items, with sums over its clusters: the
advance, the content reached, and the last opportunity before each. It also
lists its mandatory breaks and its tabs.

- **Finding a line's end** starts with a binary search over them, O(lines × log
  clusters), for the last end that fits. Where pieces are shaped again there,
  the line is measured as it is cut, wider or narrower: the search goes back
  until one fits, or forward while they do. It goes forward only
  to ends within twice the width by the shaped items' own advances. So a line
  ends before one that fits when cut but lies farther. Urdu words in Noto
  Nastaliq Urdu have such ends at widths from 0,44 to 0,63 em.
- **The work is bounded.** A paragraph measures 32 clusters in this way for each
  it has. After that, its lines end where the advances of the shaped items put
  them. Such a line overflows where its pieces, shaped again, are wider, and
  `Line::content_width` gives their width.
- **Tabs, and negative advances**, which positioning and negative letter spacing
  can give, make a line's content depend on where the line starts. Its clusters
  are then summed once, up to twice its width.
- **A width fits what it was measured from.** Cluster advances are multiples of
  1/65.536 px, whose sums in `f64` are exact however they are taken. A layout
  whose lines fit keeps them, unless the work runs out, in every width from the
  largest that they report (`Line::content_width`) to the one it was broken in.
- **Breaking again** at another width, line limit, or alignment gives the lines
  that a new layout would. It shapes only the ellipsis and the pieces that a
  line now cuts at an unsafe break.

### Step 4: reorder and align

**Reordering.** Each line's pieces are cut into segments of one bidi level and
one style, which its glyph runs draw. L2 reorders the segments whole, and a
segment's clusters are reversed when its level is odd.

A cluster takes its first character's level after L1, which the paragraph
computes once. At a line's end, L1 gives the paragraph's level only to the
clusters that end the line and whose characters it resets all: white space,
isolate formatters, the characters that X9 removes, and separators. FæType
departs from L1 in one respect: it looks past what else hangs there, such as a
direction mark, so that the white space before that ends the line too.

**Letter spacing** is dropped before the first cluster and after the last of a
line's content, as the line shows them after reordering. Breaking drops it at
the first and last in the order of the text. The two differ only where a line of
several directions also has several spacings at its ends, by half the difference
between these. Such a line can be that much wider than the width it was broken
in, and its `Line::content_width` with it.

**Alignment.** Alignment and justification apply next. Justification widens a
line by an equal share at each opportunity of CSS Text 3 (6.4): after a word
separator, and on either side of a character of a block script (such as Han) or
a wide one. Characters that shaping hides count as absent: two visible ones have
one opportunity between them, whatever is hidden there. Line metrics are
recorded.

Like letter spacing in CSS, which is applied after bidi reordering (7.2), a
share goes between two characters that stand side by side on the line. So a
Hebrew word between two ideographs has one on each of its sides. A word
separator has its share after it in its own direction, and where two separators
meet with these sides, both have theirs there. The ends of the line take none,
nor does the place beside the last tab. So a word separator that reordering puts
at an end of the line keeps its width, where CSS Text 3 (6.4.5) has every word
separator widened: the text stays flush there, and a line whose only
opportunity that would be is not justified.

Khmer, Lao, Myanmar, New Tai Lue, Tai Le, Tai Tham, Tai Viet, and Thai are the
clustered scripts of CSS Text 3 (Appendix D): their words have no visible
separators between them, and spaces widen first. So a line without any of the
opportunities above takes one on either side of each character of these scripts
instead. A line with one widens there alone, however far, as the specification
names no width that would be too far (6.4). No share goes into:

- a grapheme cluster. So a Thai or Lao sara am stays whole, though letter spacing
  parts it;
- a ligature;
- a syllable (1.4), where it is more than a grapheme cluster: before a vowel sign
  or other mark, and in Myanmar before a consonant with an asat or with another
  below it, which ends the syllable before it (Unicode Technical Note #11);
- a run of digits or punctuation that belong to no script of their own.

**Hanging white space.** The white space that ends a line hangs past its width,
as CSS Text 3 hangs spaces, tabs, and other space separators there, where it is
sure to end the line after reordering too:

- the characters that L1 resets;
- U+202F, the narrow no-break space, of bidi class CS (common separator), in an
  item at the paragraph's level. Above that level it stays content, even where
  L2 leaves it at the line's end.

Characters that shaping hides, such as U+200B and direction marks, count as absent
here too, as CSS Text 3 (4.1.1) processes white space as if marks were not there.
So white space before them hangs with them, a mark at a text's end starts no line
of its own, and an ellipsis replaces them with the white space.

**Baselines.** Runs of different scripts, faces, and sizes share a line by
their baselines, in OpenType `BASE`'s model: one run of one script at one size
is dominant, and the other runs align to the baselines it defines.

- A paragraph's dominant run is its first item with a face and a script other
  than Common, Inherited, and Unknown, else its first item with a face.
- That face's baselines for that script at that size
  (`FaceInstance::baselines`, [`BASE`](#base-baselines)) are the paragraph's
  baseline table.
- Each item's own dominant baseline is alphabetic, hanging, or the ideographic
  em box's bottom, by its script. When both faces give that baseline, the
  item's glyph origin sits where it meets the table's same baseline. Otherwise
  it sits where the item's alphabetic baseline meets the table's.
- A face gives hanging and math baselines only through `BASE`, never through
  the fallback values of CSS Inline 3 (A.2). A guess in one face against a
  font's value in the other would move text by their difference.

| Runs | Sit on |
|---|---|
| Whose faces do not both give the item's dominant baseline, such as any run between faces without `BASE`, two CJK faces apart | One alphabetic baseline, as CSS Inline 3's `dominant-baseline: auto` sets all horizontal text |
| CJK or hanging, where both faces give the baseline. Two CJK faces without `BASE` do, as their typographic metrics give their ideographic em boxes | Their own baseline, across faces and sizes |

A line's ascent and descent are those of its pieces' faces, each moved by its
item's shift, as CSS Inline 3 (5.3) adjusts them for the dominant baseline's
offset. The line's baseline is where the dominant run's origins sit, and the
line records the table (`Line::baselines`). This takes O(items) per paragraph,
plus one `FaceInstance::baselines` for each style, script, and face that an edit
lays out.

**Line height.** A line is as high as its ascent, descent, and line gap, with half
the gap above and half below. A font's negative gap counts as none (CSS Inline 3,
3.2.2). `ParagraphStyle::line_height` sets another height, in pixels, by CSS's
half-leading (5.3): what the height leaves beside the ascent and descent of the
text goes half above and half below. A height smaller than the text leaves less
than nothing, so lines overlap, and the text reaches past the heights that hit
tests and edits go by.

- The text is that of one style, the dominant run's, in the style's first face.
  Every line of a paragraph is then as high as is set, and its baseline as far
  below its top, whichever sizes and first faces it mixes. So a label needs no
  more than its size and its line height, and a paragraph with code or a formula
  in it keeps its rhythm.
- A fallback face, one that is not its style's first, raises its line by as much
  as its ascent and descent together exceed the set height, on the side or sides
  where they reach past the line. CSS lets such lines overlap, but whoever set
  the height chose it for the first face and may not know which others the text
  needs: so lines of Myanmar or Tibetan stay apart. Together within the height,
  they raise nothing, so a tall accent may stand a little above its line. At
  14 px in lines of 20, Noto's sans-serif Devanagari raises nothing, its Han
  0,3 px, its Thai 1,2 px, and its Arabic 9,6 px.
- In CSS a span inherits the block's height and lays it about its own text, so a
  span of another size or face makes its line higher than the set height. A
  `line-height` of 0 on the spans gives the lines here, but for a span whose
  text has its middle outside the height, as much larger text can have.
- A box that reaches farther above or below the baseline than the line raises it
  on that side alone. One that the ellipsis hides does not.
- An empty last line lies about the text of its own style.
- `Line::ascent` and `descent` are then how far the line reaches above and below
  its baseline, and its line gap is 0. So a caret is as high as its line.

**Cost.** A line holds a range of its paragraph's segments, each a range of a
shaping placed by its left edge. The position of a cluster or glyph is worked
out when read, from the shaping's sums of advances and the opportunities before
it. So a line allocates nothing, except where it reshapes a piece, sums its
clusters, ends with the ellipsis, has letter spacing, or holds segments of
several bidi levels.

Placing a line costs per segment, O(pieces + h + segments × (log spans +
log levels + log clusters)), for the h clusters that hang at its end and the
paragraph's runs of one level. Where those have several levels, it also costs
per byte of the clusters that end the line.

### Step 5: hit-test

| From | To | How |
|---|---|---|
| A point | A cursor, a place in the text | A binary search over the paragraphs, the lines of one, and the clusters of each segment of the line |
| A cursor | A caret, the rectangle that shows it | The same searches, by offset. One rectangle, or two (split carets) at a boundary between directions |

A caret inside a ligature stands between its parts ([step 2](#step-2-shape)).
The cost is O(log paragraphs + log lines + segments × log clusters). A point
costs log clusters more for each cluster of the line that advances less than
nothing, since the edges from left to right are in order only between those.

### Vertical text

`ParagraphStyle::writing_mode` sets text in vertical lines, which follow each
other to the left (`VerticalRl`) or to the right (`VerticalLr`), as CSS's
`writing-mode` and WebVTT's `vertical` setting have them. Han, kana, and Hangul
stand upright in them, and Latin or Arabic lies on its side, as with CSS's
`text-orientation: mixed`.

**One layout, turned.** A vertical layout is a horizontal one turned a quarter
clockwise. In all that a layout gives and takes, x runs along the lines and y
across them, from their over side, which is on the page's right in both modes.
So lines break, reorder, align, and justify as horizontal ones do, tabs, the
ellipsis, carets, and hits are found alike, and an underline lies below the
baseline, on the page's left. Japanese, Korean, and Mongolian have it on the
right (CSS Text Decoration 3, Appendix B), so for them you draw it above the text
of the layout.

| | On the page |
|---|---|
| The place (x, y) of the layout (`ParagraphLayout::to_page`; `from_page` is the way back) | (height − y, x) |
| `Align::Left`, `Align::Right` | The line's top and bottom |
| The next line | To the left, below in the layout. In `VerticalLr` to the right, above in the layout, whose first line's bottom is then its height |
| A glyph of a run that is `turned` | Turned a quarter clockwise about its origin ([Step 1: outline](#step-1-outline)) |
| Any other glyph | Upright |

In horizontal text `to_page` changes nothing and no run is turned, so a caller
draws every mode with the same code.

**Orientation.** A grapheme cluster stands as UAX #50 has it, by the
`Vertical_Orientation` of its first character:

| Value | Cluster |
|---|---|
| `U`, `Tu` | Upright |
| `R` | Turned |
| `Tr`, such as brackets and the long vowel mark | Upright in its vertical form. Turned where the face has none for it, which draws both right. The fullwidth colon and semicolon stay upright without one, as traditional Chinese sets them and its fonts expect |
| Any, with an enclosing mark, such as a keycap | Upright |

Turned items are shaped as in a horizontal line. Upright ones are shaped from
top to bottom, and their glyphs then written along the line, so that nothing
after that tells the two apart. `GDEF` gives an upright ligature no carets, so
its parts are equal.

**Baselines.** In vertical lines the central baselines of the items meet (CSS
Writing Modes 4, 4.2): halfway between the bottom and the top of the ideographic
em box where `FaceInstance::baselines` gives both, else halfway between ascender
and descender. An upright glyph is centred on it. The line's baseline is still
the dominant run's, as far below the central one as that run's face has it. An
[inline box](#step-2-shape) has its own baseline on the central one, so one that
reaches as far above it as below stands in the middle.

The turned text of a paragraph is centred by one height above its alphabetic
baseline, per em: that at which its first turned word has the central baseline. A
word is an item with a letter or a number, and without one the first turned item
gives the height. So turned words of one size lie level whatever their faces, a
lone foreign word stands in the middle of Han, and words of two sizes share their
middle, as Han of two sizes does.

- CSS (Writing Modes 4, 4.2, and Inline 3, 5.3) and Firefox centre the words of
  each face by that face's own height. Beside Noto Sans, a word of Noto Naskh
  Arabic then stands 0,17 em too high, one of Noto Serif Tibetan 0,33 em. FæType
  departs from that because readers see an uneven line, and nothing tells them
  that two fonts are the reason.
- Chromium takes the height of the style's first face, and sets a lone Arabic
  word 0,22 em to the left of the Noto Sans CJK before it.
- No other baseline has a say in it: Devanagari does not hang from its `BASE`
  baseline, nor do Han brackets that lie for want of a vertical form keep to their
  own em box. A second rule for them would part them from the words beside them.
- A paragraph whose first turned word is Arabic centres that one, so digits from
  Noto Sans CJK then lie 0,16 em to the right of the middle.

An item is as high as in a horizontal line, its ascender and descender together.
An upright one, and the first turned word, take half of that on either side of the
central baseline. Other turned text takes its room where its glyphs lie, as in a
horizontal line, so it can make a line higher on one side. A set
[line height](#step-4-reorder-and-align) goes half on either side. The `vhea`
table's ascender and descender are not read: those of CJK fonts leave no gap
between lines, and a line with a Latin word would stand farther from its
neighbours than one without.

FæType has neither `text-orientation: upright` and `sideways`, nor
`text-combine-upright`, nor ruby.

### Paragraphs and edits

`ParagraphLayout::edit` replaces a range of the text by another text in its own
styles. A new layout is the edit of an empty text, so there is one way to lay a
text out.

- **Independent paragraphs.** A paragraph of UAX #9 (P1) holds all that its
  lines come from: its text, styles, levels, breaks, and shaped items. Its
  offsets and heights count from its own start. So a change elsewhere leaves it
  as it is.
- **What an edit lays out:** the paragraphs from the one that holds the
  character before the range to the one that holds the character after it, whole.
  A separator typed or deleted parts or joins them.
- **Where a paragraph lies.** A layout holds its paragraphs in a balanced binary
  tree (a treap), whose every node sums the bytes, lines, and height under it.
  So the paragraph at an offset or a height is found, and an edited one replaced,
  in O(log paragraphs), expected over the tree's random priorities.
- **The result is that of a new layout** of the text, bit for bit, whatever edits
  led to it. A layout depends on the style of each character, and spans that
  meet in one style count as one. An empty last line, which has no character,
  takes the last style typed there, else that of the text before it.
- **What breaks every line again,** from the shaped items: an edit under a line
  limit, since any paragraph may then hold the last line; and where paragraphs
  that it does not touch have tabs, one that changes the text's first style,
  which the tab stops come from.
- **What to draw again:** the heights that an edit returns, those of the
  paragraphs that it lays out, or all where it breaks every line again or
  changes the width that lines align in, which without a maximum width is that
  of the widest. What lies below has moved by the change of the layout's height.

## Discovery

Discovery finds the fonts installed on a Linux system: it reads the font
directories and the configuration of Fontconfig, the library that Linux
desktops choose fonts with. The result is a `FontCollection`.

### Directories

| Font directory | When its variable is unset |
|---|---|
| `$XDG_DATA_HOME/fonts` | `~/.local/share/fonts` |
| `~/.fonts` | — |
| `$XDG_DATA_DIRS/fonts` | `/usr/local/share/fonts` and `/usr/share/fonts` |
| Every `<dir>` in the Fontconfig configuration | — |

### Configuration

Discovery reads `/etc/fonts/fonts.conf` and the files it includes. These
elements take effect:

| Element | What is read |
|---|---|
| `<dir>` | A font directory |
| `<alias>` | `prefer`, `accept`, and `default`: families to try for another name |
| `<selectfont>` | `acceptfont` and `rejectfont`, by glob and by pattern |
| `<match target="pattern">` | Edits of `family`, `hintstyle`, and `embeddedbitmap`, which allows a font's bitmap strikes |
| `<match target="font">` | Edits of `hintstyle` and `embeddedbitmap`, tested against the matched face's family, weight, and size |

- A `<match>` with any other test is skipped whole and counted. Any other
  element is counted in a diagnostic.
- For a property with a single value, the first value after all edits applies.
- An `<alias>` that names several families, or a `<test>` with several values,
  applies where any of them is there, but under `qual="all"` only the last
  counts. Fontconfig, whose manual gives one, always goes by the last.
- A pattern of `<selectfont>` rejects a variable face only when it leaves
  nothing that Fontconfig lists the face as: its default values, its axes'
  ranges, and each of its named instances. Otherwise the whole face stays.
- Includes nest at most 16 levels. A deeper `<include>` is skipped and counted
  in the diagnostic, and so is one of a file or directory already read
  anywhere in the tree, as Fontconfig skips every file it has loaded.

### Face record

A face record holds what discovery knows of one face, so that fallback ranks
faces without opening them:

- its path, its index in the file, and the file's size and modification time
  (mtime);
- its family and subfamily (name IDs 1, 2, 16, 17, 21, 22);
- its weight, width, and slope (`OS/2`, `head`, the subfamily name when those
  leave a face upright, and `fvar`'s axes and named instances);
- its colour formats;
- the OpenType script tags that its `GSUB` and `GPOS` list, and whether it has
  only Apple's `morx`;
- the code points it covers, as bitsets of 256 each.

A face that [needs its bytecode](#fonts-that-need-their-bytecode) gets no record.
Only one with an `fpgm` that covers 一, as Chinese fonts do, is asked, by at most
64 glyphs spread evenly over it. One in a WOFF or WOFF2 file is not asked, as
its glyphs would have to be decoded.

### Cache

What a program finds is kept for the next one, which then neither reads the
configuration nor walks the font directories nor knows of every face. All
programs of a user share one directory, `$XDG_CACHE_HOME/faetype/` (`~/.cache`
where the variable is unset), or one that the caller gives. It holds three kinds
of file, each named by the checksum of what it depends on:

| File | Holds | A start reads it |
|---|---|---|
| `….basis` | What the other two rest on: a stamp (size, mtime, status-change time) of every path that decided them, the checksum of the index file, and the faces that `<selectfont>` rejects | Always |
| `….look`, one for each query | The faces that matching and the first three steps of [fallback](#fallback) give the query, for every script and language: where each lies, its axis values, how it is drawn, and what orders it | When it asks what a program asked before |
| `….faces` | The index: the records of all faces | When it asks something new, or a character comes that no face of the look has |

**Stamped** are each configuration file and directory, and each place where one
was looked for and was not; each font directory and each one below it; each link
in them; and each file outside `/usr/share`. In `/usr/share` only the package
manager writes, by putting a new file in the place of the old, which its
directory shows.

A start reads the basis and compares every stamp, in O(directories + files
outside `/usr/share`). If all are as they were, nothing else is looked at. If one
is not, or the basis is missing, it [looks at everything](#rescan) and writes a
new basis, and an index if that changed. A look names its basis, so with a new
one it is made again when next asked for.

| Case | What happens |
|---|---|
| A font is overwritten in place in `/usr/share` | A look compares the size and mtime of each file it names, and who reads the index those of all files. A program that needs neither notices within a day, since a basis older than that counts for nothing |
| The clock was set back | A basis from the future counts for nothing |
| Something changed within 2 s before the look, or during it, or could not be read | No basis is written, so the next start looks at everything again |
| The status-change times are the constant of a package store's image | The stamp names the device and inode instead, and holds until the system restarts |
| A path of the configuration depends on the directory the program runs in | No basis is written |
| Two programs write at once | Each writes a file of its own and renames it, so there is always one whole file. The same question gives the same bytes |
| The disk is full, the directory can't be written, or there is no home | The start looks at everything, or makes the look again, as if there were no cache |
| A file is damaged, or made to mislead | Each has a checksum, and every value is checked besides, as any program of the user can write it. The worst it can do is name other fonts that the user may read |

- **What decides a file's name** is all that the answer depends on: the format,
  the paths of the environment, the configuration file, and for a look the whole
  query. A look answers for every language, and discovery evaluates no test of
  the program's name.
- **Never kept** is the face for a character that no face of a look has, since it
  would tell what somebody wrote. A look tells which families were asked for.
- **Only regular files are opened**, here and wherever discovery reads a file, so
  a device or a pipe in a font's place is neither touched nor waited for. The
  files are read into memory rather than mapped, as a mapped file that shrinks
  faults its reader.
- **Cleaning:** a program that writes a basis removes the files that nothing has
  written for a month, and what passes 1.024 files.
- **At most 32 looks** are written by a collection. Past them, matching finds the
  one face that is asked for and makes no look, which costs several times as much.

**Trusted programs.** A password prompt or a lock screen must not show what
another program of its user put in place. It scans with `Options::system()`: the
fonts of `/usr/local/share` and `/usr/share`, `/etc/fonts/fonts.conf` without what
it includes from the home directory, and the cache in `/var/cache/faetype/`, all of
which only the superuser writes. Where a program of the superuser scans with these
options after fonts were installed, that cache serves every such start, and a
day's end doesn't void its basis. Without it each looks at everything.

### Rescan

A rescan walks the font directories recursively, as Fontconfig scans each
`<dir>`, and parses only new and changed files. It looks at every directory and
file, in O(directories + files), unless a [watch](#starting-and-watching) tells
it where something changed.

- **Added and removed entries** show in a directory's mtime and status-change
  time.
- **Links** are followed again, since what a link points to can change without
  its directory.
- **Changed files** show in their own size, mtime, and status-change time. A
  file overwritten in place leaves its directory's times alone.
- **Package stores** give everything in them one mtime, Nix one second after the
  epoch and OSTree the epoch. There only the status-change time tells of an
  update.
- **What is parsed** is the table directory, `COLR`, `OS/2`, `cmap`, `fvar`,
  `head`, `hhea`, `maxp`, `name`, `post`, and the script lists of `GSUB` and
  `GPOS`.
- **What a file may cost:** its faces together read at most four times its size
  and 16 MiB of these tables, a name again each time one is looked up. A WOFF2
  file is decoded once for all its faces.

| Case | What the rescan does |
|---|---|
| A file may not be read for want of permission, though its `stat` succeeds | It is indexed as unreadable, and read again once its size or one of its times changes, as its status-change time does with its permissions |
| The status-change times are the store's constant too, as in the file system image that composefs mounts for OSTree | Every look at such a directory lists it and compares its entries. A file that another of its name and size replaces there goes unseen |
| Reading a file fails otherwise | The next walk reads it again, and the cache is written for it only once that succeeds |
| A file or directory was modified within 2 s before a walk, or after it | The next look checks it again, since coarse timestamps can hide a change |
| The clock has not yet passed a stored time by 2 s, as after it was set back | The current walk lists the directory or reads the file again |

### Matching

A family name goes through the alias list first. Within the family, weight,
width, and slope are matched as CSS matches them. O(faces in family).

The aliases and matches of the configuration are rules, applied in document
order. Most start with a test that some family is there, and do nothing
without it, so discovery finds them by that family's name. A query then costs
what the rules of the names it holds do, however many rules there are.

### Fallback

A run's faces are tried in four steps, per script and language:

1. The caller's chain.
2. The families that the aliases add.
3. The Linux default of the table below.
4. Any face that covers the cluster. For a CJK run, faces that cover the run's
   region's representative orthography rank ahead of others (Hong Kong prefers
   Traditional Chinese ahead of other regions). For clusters with visible
   characters, at most 32 faces whose glyphs for them draw nothing (empty
   outlines and no colour or bitmap glyph, such as Adobe Blank) are passed over
   while any drawing face covers the cluster.

Testing coverage takes O(1) per code point. The last step tests only the faces
that cover something in the same page of 256 code points, which an index made
on first use lists.

**Kept chains.** Paragraph layout asks for the same faces for every text of a
style, so the collection keeps what it found:

| Kept | Found by | At most |
|---|---|---|
| The look of a query | The style's families, weight, width, slope, and size | 64 |
| The faces of steps 1 to 3 for a kind of run | The same and the variations; the script tags that rank its faces (below); the row of a Chinese, Japanese, or Korean run; and whether it is shown as emoji | 64 |
| The last step's face for a cluster | The style, the script tags, the CJK row and emoji presentation, and the cluster | 4.096 |

- A face of a chain is opened when the first cluster comes to it, so a Latin text
  never opens the Chinese fonts behind it.
- Runs of scripts that need no complex shaper share a chain. Chains share the
  instances of the faces they have in common, so grid fitting measures each
  once.
- An entry past the most drops all others of its sort. Layouts keep the chains
  they hold.
- A rescan makes a collection that has none yet.
- Threads share them under one lock, held to look an entry up or add one, and
  not while one is found.

**Order within a step.** It depends on whether the run's script needs a
complex shaper (Arabic and Syriac, Hebrew, the Indic scripts, Khmer, Myanmar,
Thai and Lao, and the scripts of the Universal Shaping Engine):

| Script | Order |
|---|---|
| Needs a complex shaper | First the faces whose `GSUB` or `GPOS` lists the run's script. Last the faces with only Apple's `morx`, since these get default positioning |
| Served by the default or Hangul shaper | The step's own. CSS Fonts 4 § 5.2 asks for shaping data only where the script requires it |

**Linux defaults.**

| Run | Default face |
|---|---|
| Simplified Chinese (`zh-Hans`, also `zh-Hans-HK` and `zh-Hans-TW`, `zh-CN`, `zh-SG`) | Noto Sans CJK SC, Noto Sans SC |
| Traditional Chinese (`zh-Hant`, `zh-TW`), and Bopomofo | Noto Sans CJK TC, Noto Sans TC |
| Hong Kong Chinese (`zh-HK`, `zh-MO`, `zh-Hant-HK`, `yue`) | Noto Sans CJK HK, Noto Sans HK |
| Japanese, and Kana | Noto Sans CJK JP, Noto Sans JP |
| Korean, and Hangul | Noto Sans CJK KR, Noto Sans KR |
| Emoji presentation | The `emoji` alias, then Noto Color Emoji |
| Any other script | The `sans-serif` alias |

**The row of a Han run.** Chinese, Japanese, and Korean share the Han
characters but draw them differently. So a Han run takes the row of the first
of these that names one: its language tag, the caller's interface language, the
process locale's language. Without any it takes Simplified Chinese.

A tag counts as Chinese when its language is `zh`, or any language of the `zh`
macrolanguage (such as `cmn`, `lzh`, `yue`, or `nan`), alone or as `zh`'s
extended language. The codeset of a POSIX locale name is cut off. The first
rule that fits decides:

| Chinese tag | Row |
|---|---|
| With `Hans` | SC |
| With `Hant`, and Hong Kong or Macao | HK |
| With `Hant`, in Cantonese (`yue`) without a region | HK |
| With `Hant`, any other | TC |
| Cantonese | HK |
| With region HK or MO | HK |
| With region TW | TC |
| Any other | SC |

**The region in the alias step.** Fontconfig's alias lists name the CJK regions
in one order for every language, or name only one region, so Japanese text
would take Korean forms. The alias step therefore puts the family of the run's
own region at the first Noto CJK family of each style that the aliases name:
before that family when it is another region's, and after it when it is the
run's own. It adds every name form of the style that the aliases name:

| Style | Name forms |
|---|---|
| Sans | `Noto Sans CJK`, and the Google Fonts subset `Noto Sans` |
| Serif | `Noto Serif CJK`, `Noto Serif` |
| Sans Mono | `Noto Sans Mono CJK` |

The names compare as family names do. This applies to Han, Kana, Hangul, and
Bopomofo runs without emoji presentation. A Han run whose Simplified Chinese
row no language chose waits for the defaults step, so the aliases' own order
comes first, as in Fontconfig.

### Starting and watching

| Step | FæType | Caller |
|---|---|---|
| Start | Where the [cache](#cache) holds, `FontCollection::scan` returns within the start's budget, having opened no font | Opens the faces it embeds |
| Scan | Where it does not, the scan looks at everything. It blocks until done | Runs the scan on its own thread. Until it ends, runs that need a system face draw `.notdef`. Then the caller swaps in the new collection, and reshapes and repaints the affected paragraphs |
| Rescan | A `Watcher` scans, and watches what it finds (below). Its rescan looks only where something changed, and gives a new collection if anything did | Polls the watcher's file descriptor in its event loop. When the watcher reports a change, runs its rescan on its own thread, with the descriptor out of the loop meanwhile |

The watcher uses inotify, the kernel's file-change notices, behind one file
descriptor. A scan or rescan looks at nothing before a watch reports each later
change of what it finds. A start from the cache looks at nothing and so watches
nothing yet: the watcher's descriptor is readable at once and a rescan due, which
does both while the program already draws. So nothing that changes after it began
is lost, and what it found holds until an event says otherwise:

- **Font directories** are watched for their entries. An event names the one that
  was added, removed, or changed. The next rescan looks at that entry, at all
  that is new below it, and at its directory, and lets the rest of the index
  stand.
- **The way** to each font directory, to what a link in one points to, and to
  each configuration file is watched too: every directory passed from `/`, links
  followed, for the entry that the way takes. So a switched link, a renamed
  parent directory, and a font directory that does not exist yet are seen. An
  event there can change what lies elsewhere, so the next rescan looks at
  everything. Events of other entries there, as in a home directory, cause no
  rescan.
- **Without a full report** a rescan looks at everything as well: after more
  events than the kernel queues, and while a watch could not be added or
  something could not be read.
- **A file written in place** is looked at once its writer closes it.
- **inotify does not tell** of a change on another machine of a network file
  system or through another hard link to the file, of a file system mounted over
  a directory, and of one unmounted there but still mounted elsewhere, as a bind
  mount is. The watcher does not ask for the event of a file truncated, or given
  another mtime alone, without being opened for writing, since every write gives
  it too. A rescan that looks at everything finds these, which a caller that
  knows of one can ask for (`Watcher::distrust`), and so does the next start. To
  learn of mounts, poll `/proc/self/mountinfo` for `POLLPRI`.

### Reading font files

| Faces in | Are |
|---|---|
| The font directories under `/usr/share`, which only the package manager writes | Memory-mapped read-only on 64-bit targets, unless the caller clears `Options::map_installed`. Elsewhere they are read into memory. Package managers replace those files rather than truncate them |
| `~/.fonts`, `$XDG_DATA_HOME/fonts`, and `/usr/local/share/fonts`, which users and administrators write, and every other directory | Read into memory. Copying a file over one truncates it in place, which would fault a process that maps it with `SIGBUS` |

The faces of one file share its bytes, mapped or read, across rescans too.

`Options::map_installed` is the caller's choice between memory and safety:

| | Mapped, the default | Read |
|---|---|---|
| Memory | Only the pages that are used, shared by every process that maps the file and with the page cache | Every loaded file whole, in each process |
| A Latin text in Noto Sans on a desktop | 0,3 MiB, shared | 0,6 MiB, private |
| Text in eleven scripts with an emoji there | 3,3 MiB, shared | 30,9 MiB, private |
| A file replaced by a new one, as package managers do | The loaded face keeps the old one | The same |
| A file written over in place, as `cp` onto it does | Its bytes change under the face, for which Rust promises nothing | The loaded face stays as it is |
| A file that gets shorter in place | The next read of a page past its end kills the process with `SIGBUS` | The loaded face stays as it is |

A face loads when the first character comes to it, so the Latin text there costs
Noto Sans alone. Chinese brings Noto Sans CJK (18,6 MiB), and an emoji Noto Color
Emoji (10,2 MiB). Only [a look](#cache) that is made anew loads each of its faces
once, to see that it does, and lets go of those that no text uses.

Map in a program that can be started again. Read where its end costs more than
the memory, as in a compositor, which takes the session with it. A compositor
that opens the [shared cache](#shared-cache) still maps its strikes.

Linux offers a library no way to share the pages and rule the fault out. No flag
of `mmap` holds the pages of a file that shrinks, only the owner of a file or a
privileged process may take a lease on it, and only a `memfd`, which is a copy,
can be sealed against shrinking. A handler for `SIGBUS` would belong to the whole
process.

The standard library has no memory mapping or inotify. So discovery and the
[shared cache](#shared-cache) declare the C library's `mmap`, `munmap`,
`inotify_init1`, `inotify_add_watch`, and `inotify_rm_watch` through
`extern "C"`. Outside tests, FæType's only `unsafe` code is:

- these calls, the ownership of the inotify descriptor, and a mapping's byte
  slice and its `Send` and `Sync`;
- the [SIMD kernels](#simd-kernels)' and helpers' loads, stores, and calls;
- the making of a normalised or case-mapped text's string from its bytes, which
  are whole characters;
- the [cells](#cells)' calls by CPU level, vector loads and stores, additions to
  a row's cells, and writes of runs;
- the lookup hash's call to the SSE4.2 CRC32 instruction, and on AArch64 its
  NEON hash and the NEON comparison of a cached key's bytes;
- the decompressors' reads and writes of several bytes at once, within bounds
  that they check once for a run of symbols;
- the vectors of the checksums and of the image codecs' `lanes` (PNG's filters,
  JPEG's IDCT and colour conversion), and `idct::write`'s row copy within
  asserted bounds.

Each block has its safety comment. Parsing stays safe.

## Shared cache

The shared cache is optional. It serves callers that run several long-lived
processes: they rasterise a glyph once per session and hold its coverage once
in memory. It keeps *strikes*, a strike being one face's glyphs at one size,
in files that every process maps. A process that does not open the cache
rasterises privately.

Time comes from the caller. Each frame starts at its clock
(`SharedCache::begin_frame(now)`), and the per-frame and 10 s rules below count
by it. 10 s is the cache's one interval.

### Location

The strike files lie in `$XDG_RUNTIME_DIR/<app>/faetype/strikes-v<format>/`,
with `<app>` from the caller, or in a directory that the caller gives, which
then holds the files itself.

- Without either, or when `$XDG_RUNTIME_DIR` is unset, relative, or missing,
  the cache stays closed.
- A missing directory is made, with its missing parents, at mode 0700.
- A directory that grants its group or others any access is refused.
- The runtime directory is a tmpfs, a file system in memory, so the files'
  pages are shared memory. PSS (proportional set size), the memory figure that
  divides shared pages among their users, divides them among the processes that
  map them.

### Strike file

There is one file per strike. Its key is:

- the face file's identity: device, inode, size, mtime in ns, and face index.
  The caller gives it (`FaceFile::of(path, index)`), since a face does not
  know its file;
- a hash of the instance's normalised coordinates (FNV-1a with a fixed seed);
- the size in 1/4 px;
- the grid-fitting mode, with the reference characters of light fitting.

The file name is a 64-bit hash of that key with a fixed seed. The header
repeats the full key, which a reader compares.

### Layout

| Part of the file | Content |
|---|---|
| Header, little-endian | The magic `FTst`, the format version, the key, and the entry count |
| Entry table | Entries sorted by glyph ID and subpixel phase, each with its bounds, bearings, and offset into the arena. A lookup takes O(log g) for g entries |
| Coverage arena | One byte a pixel, as the atlas's coverage pages hold it |

A reader accepts a file of at most 2 MiB when:

- its header holds the reader's key and zero reserved bytes;
- every entry has a phase below 16, a zero reserved byte, sides of 1 to
  256 px, an origin within ±2²³ px, and coverage within the arena;
- the entries are in strictly increasing order;
- the coverage of all of them, written one after another, fits 2 MiB.

### Reading

Every strike file is untrusted input, bounds-checked as font tables are:

- It is mapped read-only with `MAP_SHARED`. Only a regular file is opened,
  without following a link or waiting on a FIFO (a named pipe).
- The entry table is read once, when the file is mapped, into the reader's
  memory. So no later bound depends on bytes that another process could
  change.
- A malformed file is ignored.

A glyph is looked up by its atlas key and face file, first in the mapping, then
among the glyphs that this process rasterised and inserted. Strikes hold the
outline coverage that processes with embedded bitmaps off draw, so a key whose
EBDT bitmap replaces the outline is neither looked up nor inserted. Nor is that
of a turned glyph, as vertical text is rare.

After a miss the reader checks the file with `stat`, at most once per frame
per strike:

| The file | What the reader does |
|---|---|
| Has another device or inode than the one mapped | Maps it. The old mapping keeps its inode from being used again, so new times alone cause no new mapping |
| Was replaced by a missing or malformed one | Keeps the old mapping, whose entries still hold for the key |
| Could not be opened | Tries again |

A hit keeps the mapping it reads alive. A GPU caller uploads hits into its
atlas from the mapping. A CPU caller samples coverage straight from it and
keeps no private copy.

### Publishing

A process publishes a strike only when it holds at least 32 inserted glyphs that
the strike's file lacks. It does so at most once per 10 s per strike, and at
exit however recent the last time was:

1. It checks the file with `stat` and maps a replaced one.
2. It makes room in the directory ([below](#limits)), once for all the strikes
   that it publishes then.
3. It writes a new file under a temporary name in the directory: the union of
   the file's entries and its own, those that fit 2 MiB in key order.
4. It maps the new file and renames it over the strike.
5. It drops the glyphs written.

- Readers keep the old inode until they map the new file. A file is never
  modified or truncated in place.
- An entry lost to a process that publishes at the same time costs one
  rasterisation.
- A failed write leaves the glyphs for the next try, 10 s later.
- A strike that would take the files published at once past the directory's
  limit is published the next frame.
- A strike not used for 10 s is closed, and its mapping and unpublished glyphs
  dropped. It is forgotten once 10 s have passed since its last publish and
  its last refresh (below).

Publishing takes O(g + i log(g + i) + c) per strike for its g entries, i
inserted glyphs, and c arena bytes. Making room takes O(e + k log f) once
for all of them, for e directory entries, f of them the cache's files, and k of
those deleted.

### Limits

| Limit | Value |
|---|---|
| One strike | 2 MiB, which also bounds the glyphs that a process inserts into it |
| The directory | 64 MiB of the cache's files. These have names of 16 hexadecimal digits, or `.<strike>.<process>.<write>.tmp` for temporaries |

A publisher that would pass the directory's limit first deletes the cache's
files with the oldest modification time, temporaries that a crashed publisher
left among them. It leaves files of other names alone. Readers keep a deleted
strike mapped, so the limit bounds the directory, not the memory of strikes
still mapped. Publishers do not wait for one another. Several that make room at
the same time may together pass the limit by what they add, until the next
publisher makes room.

**Refreshing.** So that the oldest modification time marks the least recently
used strike, to within about 10 s, each frame's `SharedCache::publish`, and
`SharedCache::close` at exit, refreshes the modification time of each strike
file that the process maps and used within 10 s:

- It does so at most once per 10 s per strike, and a publish counts as one.
  That is at most five system calls (`lstat`, `open`, `fstat`, `futimens`,
  `close`) per strike in use every 10 s, and none during lookups.
- It opens a regular file of 2 MiB or less at the strike's path read-only,
  without following a link or waiting on a FIFO, and checks it again through
  the descriptor. Then it sets the modification time to the system clock with
  `futimens`, which the file's owner may do whatever the descriptor's access
  mode. It writes no contents.
- A file that a publisher renamed over the mapped one is refreshed in its
  place, since it holds the strike's entries too. So is a malformed one, until
  a publisher replaces it.

Access times would not serve. The kernel records one when a process maps a
file, not when it reads coverage through the mapping, and `relatime` and
`noatime` mounts record few or none.

### Trust

Any process of the user outside a sandbox can write the directory, so whoever
wrote a strike chose what its glyphs look like.

- A process that draws trusted interface, such as a password prompt or a lock
  screen, never opens the cache (`SharedCache::open`), and so touches no file
  in the directory. A poisoned cache cannot change what it shows.
- A program that writes a strike in place, as FæType never does, changes the
  coverage that its readers draw. One that truncates a strike in place faults
  them with `SIGBUS`.

### Other memory

Font files under `/usr/share` are already mapped read-only and shared through
the page cache, unless the caller [has them read](#reading-font-files). The files
of [discovery's cache](#cache) are read into memory, and shaping caches stay
private.

## Rasterisation

One path renderer turns outlines into coverage, how much of each pixel the
shape covers. The CPU and the GPU draw it in different ways, but their output is
identical, that of steps 3 and 4 below:

| Drawn on | By | Draws |
|---|---|---|
| The CPU | [Cells](#cells) (`raster::cells`) | Glyphs, paths, and the fills and clips of pictures |
| The GPU | The [GPU executor](#gpu-executor), compute kernels | Glyphs, paths, and [sparse strips](#sparse-strips) |

| Term | Meaning |
|---|---|
| Cell | One accumulator of the raster: a pixel, or 1/16 of one when supersampled |
| Cover | How much of a cell's height a line crosses, positive or negative by its direction |
| Winding | How many times the outline goes around a point, counted with its direction. The nonzero fill rule fills where it is not 0, and the even-odd rule where it is odd |
| Walk | Going along a line through the cells it crosses |
| Supersampled | Drawn at 4 × 4 cells a pixel, then averaged, as some [overlapping contours](#overlapping-contours) are |
| Job | One raster that the GPU fills: an entry of the atlas, or a strip |
| Scratch | The buffer that holds the cells and the coverage while jobs run, 16 MiB (`raster::SCRATCH`) |

A size decides the path a drawing takes:

| Size | Path |
|---|---|
| ≤ 256 px | Rasterised once into an [atlas](#atlas) slot, sampled by instanced quads |
| > 256 px, or geometry that changes every frame, such as a morphing shape | [Sparse strips](#sparse-strips), or on the CPU [cells](#cells), drawn each frame |

### Step 1: outline

The glyph's outline is taken at the instance's coordinates, grid-fitted by its
mode, and moved to device space with its subpixel offset. There are 4
horizontal phases of that offset. Text at a fractional vertical position, such
as in a slide animation, has 4 vertical phases too. Laid-out text sits on whole
device rows, and in vertical lines on whole columns, with the 4 vertical phases.

A glyph that a [vertical line](#vertical-text) turns a quarter clockwise is the
same outline, fitted as when it stands upright, under a transform that swaps the
axes (`FaceInstance::turned_raster`). So its coverage is the upright glyph's,
turned.

The raster is axis-aligned, and its key holds no transform. A caller that
animates scale draws through an offscreen layer. A rotation or skew samples the
entry bilinearly through the instance's transform.

### Step 2: flatten

Curves become line segments, in 24.8 fixed point: 24 whole bits and 8 bits of
fraction, so a unit is 1/256 px. This takes O(segments).

- A curve of degree d is cut into n = ⌈√(d (d − 1) M / (8 tol))⌉ pieces of equal
  parameter step (Wang's formula). M is the largest second difference of its
  control points, |Pᵢ₊₂ − 2 Pᵢ₊₁ + Pᵢ|, and tol = 1/16 px.
- Its points at parameters i / n are joined by chords. A quadratic whose points
  are collinear takes its end alone.
- n and the points are computed in `f64`, and each point is rounded to the
  nearest 1/256 px.
- An outline past ±2²¹ px is parted where it crosses those lines, and its parts
  outside them move onto the square that they bound. This keeps every slope and
  winding inside the square.

The polyline and the curve lie within 1/16 px of each other. On a piece from a
to b, the distance between the chord's point and the curve's at parameter t is
at most (t − a)(b − t) / 2 × max |C''| ≤ d (d − 1) M / (8 n²) ≤ tol, since C''
is d (d − 1) times a convex combination of the second differences. Computing in
`f64` adds less than 2⁻²⁰ px to that bound, and the rounding at most √2/512 px.

### Step 3: accumulate

For each segment and each pixel row it crosses, the segment's signed area is
added to the cell it covers, and the rest of its cover to the next cell, as
font-rs does. The cells are 32-bit integers in 16.16 fixed point.
This takes O(Σ cells crossed).

- **32-bit arithmetic.** No driver needs `shaderInt64`. Multiplying two
  coordinates would reach 2³² in a 256 px entry. So a segment's
  crossings of row and column boundaries step by the whole quotient and the
  remainder of its slope, a digital differential analyser (DDA).
- **Exact crossings.** Each crossing is a grid position plus a remainder over
  the segment's extent, and each area term adds the remainder's share, cover ×
  remainder ÷ extent, rounded to nearest. So each term is off by at most
  1/65.536 of a pixel. Dropping the remainder would put a crossing up to
  1/256 px off and one edge's area up to 1/256 of a pixel, more than the
  reference test's tolerance leaves after 8-bit rounding.
- **Split lines.** Lines longer than 1.024 raster pixels are split, so every
  such product stays below 2²⁹.
- **Whole winding.** A cell's full cover is the difference of its crossings'
  covers, each rounded once. So covers sum exactly along a row, and the winding
  past a line is whole.
- **Beyond the sides.** A cell left of the raster's first column adds to that
  column. So a segment left of the raster carries its whole cover into it, as
  the gaps of [sparse strips](#sparse-strips) count it. A cell right of the
  last column adds nothing.

The GPU executor runs one invocation per segment with atomic adds. Integer
addition does not depend on order, so any order gives the same cells. Its
kernel relies on every point lying within the raster: then an invocation ends
after as many steps as its segment crosses cells, and adds to no cell but the
raster's. `RasterBatch::push` and `Tiling::build` check it, and leave any other
figure to the CPU.

### Step 4: resolve

Each row's cells are summed from the left, and the sum at a cell is its
winding. Coverage is `min(|winding|, 1)` under the nonzero rule, and the
winding folded into 0 to 1 under even-odd, scaled to 8 bits. This takes
O(pixels).

- The GPU resolves under the nonzero rule alone, since a path under even-odd is
  drawn from its [union](#overlapping-contours).
- The GPU resolve writes coverage into a storage buffer, four 8-bit texels per
  `u32` with rows padded to 4 bytes, so it needs no 8-bit storage feature.
- The caller copies it into a page of format R8 (one byte a pixel) with
  `vkCmdCopyBufferToImage`, `bufferRowLength` set to the padded width, so it
  needs no storage-image format feature either.
- RGBA8 pages take the paint pipeline's CPU pictures, and R8 pages those of
  [one colour](#svg), as coverage. The caller uploads them.

### Fill work

A hostile font can ask for a raster of any cost. So before any job of a
glyph's or a path's raster runs, its producer counts the work of filling it,
and refuses it past a limit. A picture counts all that it draws together, before
the first of it. The limits grow with the size s that they draw at
(`raster::work_size`), in whole pixels rounded up and at most 4.096:

| Drawn | s |
|---|---|
| A glyph | Its pixels per em |
| A COLR or SVG glyph's picture | The glyph's pixels per em |
| A stroke of a glyph's outline | The glyph's pixels per em |
| Any other path | The longer side of the area it draws in, never its own extent |
| An SVG document, or a tile of one | The longer side of the area it draws in or of the whole document at that scale, whichever is longer |

| Limit | Units | Why |
|---|---|---|
| Glyph (`raster::max_work`) | 2²⁰ + 2¹⁷ s + 16 s². Past 4.096 px, as many times that as its size is of 4.096 px (`face::max_fill`) | What lies along an outline grows with its length, s times its em's, and the pixels of a raster with s². The floor covers a detailed glyph's many lines at small sizes. Past 4.096 px the tiles along its outline grow on with it. Its lines' walks alone keep the 806.354.944 units there, as each line takes memory |
| Path (`raster::PATH_WORK`) | 4 times the glyph's | A stroke's outline has several times the lines of the path it strokes |
| Picture (`paint::max_work`) | 2²² + 2¹⁷ s + 2⁸ s², and at most 2³¹, which it reaches from 2.649 px | The floor covers a detailed picture's many lines at small sizes, 2¹⁷ s the walks along them, and 2⁸ s² the pixels of dozens of overlapping gradients |

A picture's limit counts its compilation's work, its own surface's pixels, and
everything it draws, in pixel operations ([Paint pipeline](#paint-pipeline)).

**A glyph or path** (`raster::Figure`) counts its outline's own lines, once
flattened and before their [union](#overlapping-contours), whose work counts for
itself:

| Counts | For each |
|---|---|
| 8 units (`raster::CROSSING`) | Point, and boundary between two rows or columns of pixels that a line crosses |
| 1 unit | Pixel of its raster |
| 264 units, where they come to less than the pixels | Tile of 16 × 16 pixels that its lines may touch: one a contour, and one for each boundary between tiles that a line crosses |

Drawn four times as large, it crosses four times the boundaries, and a pixel
counts 4.

**A paint fill or clip** (`raster::Shape`) counts, over the pixels of its bounds
that its layer holds:

| Counts | For each |
|---|---|
| 8 units | Line with a height in their rows, and boundary between two of their rows or columns that it crosses. Drawn four times as large, it crosses four times the boundaries |
| 1 unit | Pixel |

Its picture also counts each of its points once for every band of 32 rows after
the first. A refused glyph or path has its points counted, once each, and
nothing more. At 16 px per em a glyph just within the limit takes at most about
2,4 × 10⁷ instructions to draw.

| Past its limit | Result |
|---|---|
| A glyph | Draws `.notdef` ([Failure modes](#failure-modes)) |
| A stroke or path | Draws nothing |
| A picture | Draws nothing, or, for a glyph, its coverage |

A glyph and a path also draw nothing past 2²⁰ px a side.

### What one draw costs

Each part of a draw has a limit of its own, and one that would pass it is
refused by itself. Nothing adds up over a font: no count carries from one draw
to the next. So a font of heavy glyphs stays slow for as long as it is used, and
never loses a glyph for what it drew before.

| Part of a draw | Limit | Past it |
|---|---|---|
| Loading an outline | 3 × 2²¹ units of [decoder work](#outlines-and-variations) | `.notdef` draws |
| Flattening an outline for its raster | A 16th of the glyph's fill limit, and at most 2²¹ points (`face::max_flattened`) | `.notdef` draws |
| Finding the [union](#overlapping-contours) of its contours | An eighth of the glyph's fill limit, a unit of it counted as 96 | The glyph draws four times as large |
| Filling an outline | The [glyph's fill limit](#fill-work) | `.notdef` draws |
| Its grid fitting | None of its own, since the points and hint masks that a load may give bound it | — |
| Reading an SVG glyph's document | The [limits of a document](#svg), and 128 MiB [once parsed](#colour-glyphs) | The next format draws |
| A COLR or SVG glyph's picture | The [picture's limit](#limits-of-a-picture) | The glyph's coverage draws |
| The images that one glyph's draw tries | 3 × 2²⁵ units of [reading and decoding](#embedded-images) | The image is skipped |

These are the dearest draws measured, in instructions, with the coverage
computed on the CPU:

| Draw | 16 px | 64 px | 256 px |
|---|---|---|---|
| An outline that draws | 8,5 × 10⁸ | 9,4 × 10⁸ | 1,1 × 10⁹ |
| An outline that is refused, and its `.notdef`, which is refused too | 2,1 × 10⁹ | 2,1 × 10⁹ | 2,1 × 10⁹ |
| The first glyph of an SVG document, whose reading it takes besides its picture | 1,2 × 10¹⁰ | 1,2 × 10¹⁰ | 1,2 × 10¹⁰ |
| A COLR or SVG glyph's picture, without images | Under 6,8 × 10⁸ | 1,3 × 10⁹ | 5,4 × 10⁹ |
| An SVG glyph's images, besides its picture | 1,1 × 10¹⁰ | 1,1 × 10¹⁰ | 1,1 × 10¹⁰ |
| A colour bitmap | 7,0 × 10⁹ | 7,0 × 10⁹ | 7,0 × 10⁹ |
| An EBDT composite, of 239 bitmaps of 64 × 64 pixels. A strike has at most 255 px an em | 4,5 × 10⁷ | 4,5 × 10⁷ | – |

**From about 2.650 px a hostile picture holds its caller for up to 12 seconds.**
It may take 2³¹ pixel operations there, and the dearest measured, of a radial
gradient that reflects 13 stops, take 5,3 ns each on one core of a Ryzen 9
9950X3D. The limit is no lower because a real picture takes 1,6 × 10⁹ at
2.900 px. An SVG document may take 512 more for each element and path segment it
has, of which a `rect` counts 10. One with as many as its limits hold, 6,8
million in 8 MB, takes up to 3,5 × 10⁹ more, so 19 seconds, at any size.
Lower `Limits::input` and `Limits::elements` lower that.

| Size, px | A picture at its limit takes up to | Instructions |
|---|---|---|
| 20 | 0,04 s | 6,8 × 10⁸ |
| 64 | 0,07 s | 1,3 × 10⁹ |
| 256 | 0,3 s | 5,4 × 10⁹ |
| 1.024 | 2,2 s | 4,0 × 10¹⁰ |
| 2.048 | 7 s | 1,3 × 10¹¹ |
| 2.649 and more | 12 s | 2,1 × 10¹¹ |

Filters over a pixel or a few retire up to 1,7 times as many instructions, in
less time. A picture that is refused costs what it took up to its limit, and
then what the glyph's coverage takes.

Up to 256 px the dearest outline nears the limits of its load and its fill at
once, and most of its cost is the load. Past that it is of dense curves:

| Size, px | The dearest outline | The heaviest real glyph |
|---|---|---|
| 16 | 8,5 × 10⁸ | 8,8 × 10⁷ |
| 64 | 9,4 × 10⁸ | 9,1 × 10⁷ |
| 256 | 1,1 × 10⁹ | 1,0 × 10⁸ |
| 1.024 | 1,6 × 10⁹ | 1,5 × 10⁸ |
| 4.096 | 7,6 × 10⁹ | 5,2 × 10⁸ |
| 16.384 | 9,8 × 10⁹ | 2,1 × 10⁹ |
| 32.768 | 1,4 × 10¹⁰ | 4,5 × 10⁹ |

| Outlines measured | Instructions |
|---|---|
| Loading in just under 3 × 2²¹ units, most of them for the headers of `gvar` tuples with an intermediate region on the one axis | 7,7 × 10⁸ a load |
| Six combs apart, together 190.812 of the 200.000 points a glyph may have, nearly all of them ends of [chains](#overlapping-contours), at 16 px | 2,0 × 10⁸ a raster |

The dearest refusal is of six such combs whose crossings pass the fill limit
once they are loaded, grid-fitted, and tested. The dearest SVG document is 32 MiB
of `fill:hsl(1 1 1);` in one `style`, entities adding as much again.

| Images measured | Instructions |
|---|---|
| An SVG glyph of RGB PNGs one pixel wide, for the whole limit of units at the most that [one takes](#embedded-images) in them | 1,1 × 10¹⁰ |
| An SVG glyph of 18 16-bit 512 × 512 PNGs of one-bit literals, converted through a `cHRM` matrix | 7,8 × 10⁹ |
| 9 strikes of 1.000 × 1.000 PNGs, each failing at its last row | 6,7 × 10⁹, and 7,0 × 10⁹ with a tenth of 256 × 256 pixels, scaled to 4.096 × 4.096 |
| A bitmap of a 1.216 × 1.216 JPEG of 4 components, each coded 12 times with every coefficient | 5,3 × 10⁹ |
| A PNG of 8,25 MB of deflate blocks that hold only their tables | 4,1 × 10⁹ in a bitmap and 4,6 × 10⁹ in an SVG glyph, where the limit stops them |

**What is paid once.** The [atlas](#atlas) keeps what it draws of up to 256 px a
side for as long as its entry lives, and larger pictures and bitmaps within its
image budget. It remembers what it refuses as well, so a refused picture or
outline is not tried again at each frame: finding one takes about 580
instructions. Larger outlines, and images past the budget, draw anew each frame.
`FaceInstance::raster` keeps nothing between calls. A face keeps the SVG
documents that it has read ([Colour glyphs](#colour-glyphs)).

**What shaping and measuring cost.** This work comes before a draw:

| Work | When | Instructions at most |
|---|---|---|
| Loading a script's reference characters ([Grid fitting](#grid-fitting)) | Once for each script at an instance, when it first analyses an outline of the script. Each setting of a variable face's axes is an instance of its own | 7,9 × 10⁹ a script. 7,6 × 10⁸ for the heaviest real script, Handjet's Armenian |
| Reading a glyph's phantom points, for a varied advance without `HVAR` or `VVAR` or a vertical origin without `VORG` | For a horizontal advance, once while the instance keeps it. Else at each call | 7,7 × 10⁶ a glyph, and for a run towards its [work](#work-and-its-limits) |
| Loading an outline for its extents, which place marks in a font without anchors for them | Once for each mark and each base of a run, which the shaping cache then keeps | 7,7 × 10⁸ a glyph, and towards the [work of the run](#work-and-its-limits) |

### Margins of real fonts

This table gives each limit and, below it, how many times the heaviest real
work fits it:

| Size, px | 8 | 16 | 32 | 64 | 256 | 1.024 | 4.096 |
|---|---|---|---|---|---|---|---|
| Glyph limit | 2.098.176 | 3.149.824 | 5.259.264 | 9.502.720 | 35.651.584 | 152.043.520 | 806.354.944 |
| Glyph | 32,2 | 43,9 | 57,3 | 61,0 | 61,7 | 60,2 | 50,7 |
| Stroke, against 4 × the glyph limit | 12,9 | 12,9 | 12,8 | 13,2 | 14,3 | 15,8 | 19,0 |
| Flattening cap | 131.136 | 196.864 | 328.704 | 593.920 | 2.097.152 | 2.097.152 | 2.097.152 |
| Raster's flattening | 14,6 | 21,7 | 34,1 | 46,9 | 104,6 | 59,2 | 32,2 |
| Picture limit | 5.259.264 | 6.356.992 | 8.650.752 | 13.631.488 | 54.525.952 | 406.847.488 | 2.147.483.648 |
| Colour picture | 7,8 | 9,2 | 11,6 | 15,0 | 7,4 | 6,1 | 2,2 |
| SVG picture | 623,0 | 468,7 | 221,2 | 79,3 | 29,6 | 13,9 | 2,9 |

| Row | What was drawn |
|---|---|
| Glyph, and a raster's flattening | The glyphs of the test data's real fonts, at the default location and 16 places inside each design space |
| Stroke | Every such glyph's outline, 1/25 em wide with round joins, at the glyph's size |
| Colour picture | The pictures of the test data's COLR fonts, the variable ones at each axis's extremes and 16 places inside each design space, and of HarfBuzz's SVG-in-OpenType test fonts, counted in all |
| SVG picture | resvg's test documents, each drawn with its longer side at the size |

Fonts outside the test data were searched for heavier glyphs: 174 variable fonts
for their outlines, and 21 colour fonts of Google Fonts for their pictures. They
were a desktop's, Noto Sans CJK SC's variable build, and Google Fonts families
with unusual axes. Every glyph was weighed at the default location, each axis's
extremes, each corner of the design space (1.024 sampled ones past 10 axes),
each named instance, and at random places. The settings of the heaviest were
then moved axis by axis for as long as that made them heavier. These come closer
to a limit than the test data's:

| Glyph | Times it fits its limit |
|---|---|
| 1554 of Handjet, in loading | 1,94 ([Outlines and variations](#outlines-and-variations)) |
| 1554, 1555, 1562, and 1563 of Handjet, in filling | They pass it from about 165.000 px, where `.notdef` draws |
| 308 of Rubik Pixels, of 298 components | 7,8 the glyph limit and 4,0 the flattening cap at 8 px, and more at larger sizes |
| 303 of Jersey 25 Charted, of 654 components | 33 the glyph limit at 4.096 px |
| 408 of Bitcount Ink, 44 overlapping layers of gradients, with its like in five sister fonts | 2,1 or more the picture limit from 8 to 512 px, 1,9 at 1.024, 1,7 at 2.048, and 1,0 at 3.650. It passes the limit from about 3.700 px, where its outline draws |

- **COLR fills** grow with the size until their picture is 4.096 px a side, so
  2.048, 3.072, and 3.584 px are measured too, with margins of 31,7; 59,6; and
  75,2.
- **A skew by 90°**, at an end of an axis of color-fonts' variable test font,
  takes lines as far as coordinates reach, since its tangent is all but
  infinite. They are cut into thousands of pieces. No real glyph does so, and the
  table leaves it out: at 8 px its fill fits the limit 7,1 times and its picture
  1,1 times.
- **SVG strokes** around a whole picture, as most of resvg's documents have for
  a frame, count each of its pixels: at 4.096 px the heaviest takes 16.759.968.
- **Pictures** of the test data's heaviest glyph, 2461 of color-fonts' noto
  builds, take 990 million pixel operations at 4.096 px. Of the 2.118 SVG files of
  a desktop none measured passes the limit at 2.048, 3.072, or 4.096 px, where the
  heaviest keeps 1,2.
- **Pictures not measured** do not fit the [layer memory](#limits-of-a-picture) in
  64 parts: no glyph's; of resvg's 1.779 documents none at 2.048 px, 4 at 3.072,
  and 16 at 4.096; and of the desktop's 2.118 none, 5, and 11. All of them have
  wide blurs. One more document of each has an element, turned by about 45° and
  blurred, that draws [from half as many pixels](#limits-of-a-picture) along each
  axis: resvg's at 4.096 px, and GIMP's ring at 3.072 too.
- **Images.** The largest found in a colour bitmap font, an 820 × 820 PNG of
  HarfBuzz's `sbix.ttf`, fits the limit of a draw's images 14 times. No real
  font's SVG glyph measured embeds an image. Fontself, a tool that makes bitmap
  SVG fonts, could not be measured, as no font of its was available. It asks for
  glyph images of at most 1.000 × 1.000 pixels. Such a PNG of 16-bit noise with
  alpha, which no compression shrinks, fits an SVG glyph's limit 3,8 times.

### GPU executor

The GPU executor is two compute kernels, accumulate and resolve, as SPIR-V 1.5
modules (Vulkan's shader format), with their buffer bindings, workgroup sizes,
and dispatch counts. FæType's own kernel builder (`shader`) writes them from
Rust, and `raster::gpu::Kernel::spirv` gives each. FæType does not depend on
Vulkan. The caller creates the pipelines and buffers, records the clears,
dispatches, and copies with the dependencies in [Atlas](#atlas), and samples
the pages.

`RasterBatch` holds a frame's jobs, their points and walks, and the sequences
they are split into, each within the scratch. `RasterBatch::push` adds what
fills a glyph or a path, `RasterBatch::push_strip` a strip, and
`RasterBatch::fits` says whether a single job of a given size fits the scratch.
`RasterBatch::words` lays them out as the kernels read them, with each coverage
row's job and row:

| Record | Holds | Words |
|---|---|---|
| Job | Where its cells and its coverage start, its width, and the winding its rows start from | 4 |
| Row | A row of coverage: its job, and its place there | 2 |
| Point | A point of a glyph's or path's polylines, its job, and whether it ends its polyline. Else a line leads to the next record's point, which the kernel walks from end to end | 3 |
| Walk | A line of a strip, clipped to its rows, with its job and where its walk starts and ends | 9 |

| Part | Layout |
|---|---|
| Workgroup | 64 × 1 × 1 invocations (`gpu::WORKGROUP`). Invocation x takes the record that starts at word `first` + x times the `record` words. Those from `count` on do nothing |
| Set 0, binding 0 | Read-only storage buffer of `u32`: the batch's words |
| Set 0, binding 1 | Read-write storage buffer of `i32`: the scratch, a sequence's cells from word 0, then its coverage |
| Push constants | 20 bytes (`gpu::Push`): the first record's word, the count, the job table's word, the coverage's first scratch word, and the words a record takes, by which the accumulation tells points from walks |
| Per sequence, `gpu::plan` | The bytes of cells to clear, then each kernel's dispatches. The accumulation's go over the sequence's points and then its walks, split at 65.535 workgroups, the least `maxComputeWorkGroupCount[0]` that Vulkan guarantees. They need no dependency among themselves |
| Per sequence, `gpu::coverage` | For the copy, each job's byte offset and padded row length in the scratch, none for a job of no pixels. A strip's tiles lie side by side, each copied into its own slot |

A strip is a job like an atlas entry, except that its rows' sums start from its
gap's winding. So the same two kernels fill both.

| What the kernels need | Why |
|---|---|
| No optional device feature | They compute in 32-bit integers, with 32-bit atomic adds on a storage buffer |
| Vulkan 1.2 | SPIR-V 1.5 |
| Vulkan 1.3 or `VK_KHR_synchronization2` | The dependencies |
| `vulkanMemoryModelDeviceScope`, on a device that enables `vulkanMemoryModel` | The atomics take `Device` scope |

They divide only non-negative values. SPIR-V states no rounding for `OpSDiv`,
and Vulkan makes `OpSRem` of a negative operand poison without `maintenance8`.

Tests compare their cells and coverage, bit for bit, with those of steps 3 and 4
in plain code (`raster::reference`), which the CPU's [cells](#cells) give too.

### Cells

On the CPU, `raster::cells::Rasterizer` draws every glyph and path. It fills
*polylines*, lines from point to point, with the coverage of steps 3 and 4, bit
for bit, and works only where they pass. They need not be closed, as a
[union](#overlapping-contours)'s are not, and may lie anywhere. It draws any
rectangle of a raster into a caller's image, which holds 0 before.

- **Cells** are those of steps 3 and 4, in bands of 8 rows, a column's 8 side by
  side. So one vector holds a column of a band, and one addition moves the sums
  of 8 rows on by a pixel.
- **Blocks** are 8 × 8 cells. A word a band has a bit for each block, or for 2,
  4, … of them where a band has more than 64, and a line sets the bits of those
  it touches. Only these blocks are summed and cleared. Between two of them a
  row has one coverage, filled as a run. Where a window has at most 16 blocks,
  all are summed, since marking costs more.
- **Windows** are the bands drawn at a time: 32 KiB of cells, or one band where
  that is more, from 1.022 px wide on. A line waits in a list for the window it
  begins in, then for each next one that it goes on in. It goes on there, as
  below the top of the rectangle, in its exact state, found in O(1).
- **Lines** are set up four at a time. Then each is walked alone, row by row.
  It takes no line longer than 1.024 px: `raster::cut` splits these first.

| Work | Time | Memory |
|---|---|---|
| l lines through r rows and c columns | O(l + r + c) | 4 bytes a line for the lists |
| b blocks touched, at most 2 (r + c), and p pixels in runs, 32 at a time | O(b + p / 32) | 4 bytes a pixel, at most 32 KiB or a band |

**Exactness.** Take the piece of a line within one row and one column. It takes
the time T, 256 for a whole row, and its ends lie E from the column's right edge
together, 256 each for a whole column. So its area is T E / 2, and step 3
rounds it to

    (⌊4 ⌈E⌉ T + ½⌋ − ⌊4 W π + ½⌋ − ⌊⌊256 (T − W)⌋ ⌊256 π⌋ / 2¹⁴ + ½⌋ + 4) >> 3

with π = ⌈E⌉ − E, and W the whole number above T where the line leaves its row,
else the one below. `Rasterizer` holds T and E in `f64`. What it rounds is a
multiple of some 1/n with n ≤ 2¹⁸, the longest line, and `f64` errs by less than
2⁻³⁴ here. So it keeps every distance 2⁻³³ too long, which rounds each half up
and takes no line past an edge that it ends on.

**CPU levels.** The code is one source, compiled for each level that
`simd::Kernel` knows. Two operations are also written by hand: a block's sums,
coverage, and clearing for AVX2, SSE4.2, and NEON, and the areas of the two end
pieces of a row that crosses columns for SSE4.1.

### Sparse strips

A large path touches few of the pixels it spans with an edge. So it is cut into
tiles of 16 × 16 pixels, and only the tiles that an edge touches are
rasterised.

| Term | Meaning |
|---|---|
| Edge tile | A tile that a segment touches |
| Strip | Consecutive edge tiles of one tile row |
| Gap | The tiles between two strips, which no segment touches |
| Span | A gap that the path fills |

**Binning.** The CPU flattens the path. For each tile row that a segment
touches, it records the run of tiles that the segment touches there. That
includes horizontal segments, which add no cover but part windings inside a
tile. Then it sorts the runs by row and column with a radix sort. This takes
O(segments + tile rows they cross).

**Strips.** The GPU executor accumulates and resolves each strip as it does an
atlas entry. One sum per pixel row runs across all of a strip's tiles, so cover
carries from tile to tile. The sum starts from the winding of the gap before
the strip, 0 for the first, so a tile with filled area to its left resolves
correctly. The result goes into slots of the strip page, and the caller draws
each tile as a quad.

**Spans.** No segment crosses a gap, so its winding is the same in all of its
pixel rows: the sum of the signed crossings of the segments to its left. Where a
level segment that a [union](#overlapping-contours) leaves out would part the
gap's rows, that sum is no whole number of tile sides, and the gap joins the
strip on its left. The CPU counts it in one left-to-right pass per tile row. A
filled gap, whose winding is not 0, becomes one quad of full coverage, or one
per tile under a transform that does more than translate. This takes
O(crossings + spans).

**Quads.** A quad is its box alone, with hard edges. So neighbouring tiles and
spans, which share whole edges, split every pixel exactly. An empty pixel
around the strips' raster, as the gutter of an atlas entry, carries the path's
edge past them.

**Strip page.** One 2.048 × 2.048 R8 page (`STRIP_PAGE`) holds 16.384 tiles
(`PAGE_TILES`). When a frame needs more, the caller ends the draws that sample
the page, refills it with the next tiles under the write-after-read dependency
of the [atlas](#atlas), and continues. So strips never need a second page. A
strip that touches no pixel of its pass takes no slots. The caller skips a
strip whose job would pass the scratch, since pushing it panics.

### Overlapping contours

A cell's signed areas are summed before the winding rule clamps them. So where
two contours overlap inside one pixel, the part they both cover counts twice,
and the edges there come out too dark. Accumulation is exact when the winding
over the outline takes only the values 0 and s, for one s of +1 or −1.

A glyph or a path whose contours may overlap is drawn from their *union*, the
lines that enclose once what the contours fill together:

| Outline | Drawn from |
|---|---|
| A glyph, a stroke, and an SVG fill under either rule | Its union |
| Any other path | Its union, if its flag says that contours may overlap (`Path::overlap`), or if it fills under even-odd |

A font's own marks do not count: `OVERLAP_SIMPLE` on a glyph's first point and
`OVERLAP_COMPOUND` on a component. Fonts leave them out where contours overlap,
as Symbols Nerd Font does on 2.546 of its icons, and set them where none do, as
Noto Sans Bold does on its Latin letters. Drawn as they are, those icons would
be up to 208 of 255 steps off at 16 px.

**Finding the union** (`overlap`) works on the flattened 24.8 segments,
those longer than 1.024 px split as for step 3. It keeps the segments that have
the filled side on one side alone, leaves out those inside, and cuts a segment
where that changes. Both fill rules work this way.

**Chains.** A contour goes down and up in turn, so it falls into *chains*, runs
of segments none of which goes the other way. A level segment belongs to the run
before it. Chains start and end in twos, where the contour turns. Each lies in
memory from its top down, and what happens to them is a list in order of height,
so that a horizontal line can pass down over the outline.

**Clean outlines.** Most outlines are their own union: those of the Latin letters
in static fonts, such as Noto Sans, and seven of ten in six variable `gvar`
fonts, such as Adwaita Sans. A first sweep tells it, in O(n) for n points
(`Chains::are_clean`). It holds the chains that the line crosses in order.
Where each runs the other way than the one left of it, and no two neighbours
ever change places, the winding is 0 and one of ±1 in turn. Two neighbours are
looked at only when something comes between them or one of them ends, over the
heights since they became neighbours. This sweep never takes an outline for
clean that is not. One that it cannot tell goes to the second.

**The union** of the others takes a second sweep over the same chains (Bentley
and Ottmann):

- **Neighbours.** The line holds the chains that it crosses, in order, each with
  the winding left of it. Two chains can only cross while they are neighbours, so
  each is looked at against a new neighbour, as far down as both go on.
- **Strips.** Points have whole coordinates, so nothing begins or ends between
  two whole heights. In such a strip the chains are ordered by where they cross
  its middle, and two that cross it at one place by number. Everything happens
  at whole heights, and the windings that are left there follow from each other.
  So the union's lines add up to a whole winding in every pixel row. A segment
  that is cut moves by up to half a unit, 1/512 px, but no row is left open,
  which would draw a streak.
- **Exact order.** Which of two segments lies left is the sign of a sum of
  products in `i64`. No position is computed, so segments on one line stay in
  the order of their numbers from strip to strip.
- **Search.** The chains in order are a linked list, which a chain that starts
  goes along to its place. A search that passes 16 chains raises the last of them
  onto a lane above, on which later searches overtake, and so on for the lanes.
  Few glyphs have one.

At one height, in this order:

1. Chains that end leave.
2. Neighbours that have changed places are sorted, with all beside them that are
   out of order. So k chains through one point take O(k log k).
3. Chains that start are put in, each in its own place.
4. Windings that no longer follow from the one to their left are put right, from
   left to right. Where two neighbours start or end together, none is.
5. New neighbours are looked at. A look compares at most 32 pairs of segments,
   and goes on when the line gets there.

It takes O((n + x) log n) time and O(n + x) memory for n points and x crossings,
where k chains that cross at one place count as k, and 8 bytes a chain for each
lane. Its memory stays with the caller from shape to shape, but for that of a
shape that needs much more than a letter, which it frees.

| Answer | Meaning | Drawn |
|---|---|---|
| `Clean` | The first sweep tells that the windings are 0 and one of ±1 | The outline's own segments |
| `Lines` | The union's lines | These. They hold only some of its level segments, which add no area |
| `TooDear` | The work passed its limit | The outline's own segments, four times as large |

**Its limit** is an eighth of the [fill limit](#fill-work) of the glyph or path,
and in a picture of 2²⁰ + 2¹⁷ s + 64 s² for a picture drawn at s: about what
drawing it four times as large takes instead. A unit of the union's work is a
point, a chain that a search or a sort passes, a pair of segments that a look
compares, or a winding changed. It retires 80 to 150 instructions, or up to 350
in an outline of a few points and in one that crosses itself thousands of times.
It counts as 96 units of fill work (`raster::UNION`). Few glyphs pass the limit:

- 942 glyph rasters and 9.322 strokes of the test data's real fonts, over the
  sizes of [Margins of real fonts](#margins-of-real-fonts).
- Of 34 variable families from Google Fonts, glyphs of Geist Pixel, Tilt Prism,
  Noto Emoji, and Noto Sans Arabic, up to 32 px.
- Of Handjet, whose letters are made of many dots, two in five of the glyphs at
  16 px, at the corners of its design space, and a few at 4.096 px inside it.

**Supersampling** draws the outline four times as large, then averages each 4 × 4
block into its pixel, rounding to nearest. Area counted twice survives only in
cells that the edges of two contours cross, at most 1/16 of a pixel for each.
Only the CPU does it, by its [cells](#cells): the [atlas](#atlas) gives the
pixels to upload, and neither `RasterBatch::push` nor `Tiling::build` takes such
a figure.

**Pictures** draw their fills and clips the same way. A COLR glyph's union is
found again each time the picture uses the glyph. A rectangle, such as a clip
box, draws from its own lines. Each unit of their unions counts for 2
[pixel operations](#limits-of-a-picture). What an SVG fill or stroke has outside
the pixels it draws into first moves to the nearest place on their sides
(`Polygons::clamp`), so a small part of a large document takes no union of the
rest. Only the shapes of a pattern's tile that draw several parts of it stay
whole.

### SIMD kernels

SIMD (single instruction, multiple data) instructions work on several values at
once. FæType uses three such instruction sets: AVX2 and SSE4.2 on x86-64, and
NEON on AArch64. Beside them stands the scalar level, plain Rust, whose results
each of them gives bit for bit.

| Work | Forms | Chosen |
|---|---|---|
| Drawing [cells](#cells) | The same Rust, compiled for each level, and two operations written by hand for each | Once per process, from the CPU's features |
| The [paint pipeline](#paint-pipeline)'s loops over pixels (`Kernel::run`) | The same Rust, compiled for AVX2 and for the build's target features | With the cells' |
| Flattening's coordinate rounding (`round_pack_f64x2`), decoding CFF and CFF2 one-byte operands (`cff_decode_1b_8`), the points of simple `glyf` glyphs (`glyf_points`), and finding the characters of a set in a text (`pairs::find`) | Small inline helpers, by the build's target features | At compile time |

**Choosing the level.** `simd::Kernel::chosen` takes the first of these that
fits, and fixes it for the process on first use:

| Level | Where |
|---|---|
| NEON | Every little-endian AArch64 CPU |
| AVX2 | `std::arch::is_x86_feature_detected!` finds AVX2, AVX, and every SSE feature below it |
| SSE4.2 | It finds SSE4.2, SSE4.1, SSSE3, and SSE3 |
| Scalar | Elsewhere |

Before that first use, `Kernel::choose` fixes another level that the CPU runs,
as `tests/budgets/` does to measure a lower CPU level ([Budgets](#budgets)).
Afterwards it returns false and changes nothing. A `Kernel` is made only after
its detection. `Kernel::supported` lists those that the CPU runs, which tests
call directly.

**Compile-time helpers.** Unit tests compare each with its scalar form:

| Helper | Does | Forms |
|---|---|---|
| `round_pack_f64x2` | Rounds two `f64` coordinates in raster units (±2³⁰) to the nearest `i32`, ties to even, and packs them into a `u64` | SSE2 (`cvtpd2dq`) on x86-64, NEON (`fcvtns` and `xtn`) on little-endian AArch64, and the IEEE-754 shift by 2⁵² + 2⁵¹ elsewhere |
| `cff_decode_1b_8` | Decodes up to 8 consecutive one-byte CFF and CFF2 integers (`32..=246` → `−107..=107`) into `f32` | AVX2 (8 at once), SSE4.2 (4 at once), NEON (8 at once, little-endian AArch64), and a scalar loop elsewhere |
| `glyf_points` | Decodes the points of a simple `glyf` glyph from its flags and its two coordinate streams, with the largest magnitude among them, which tells whether the pen clamps any | AVX2 (8 points at once, both axes together), SSE4.2 and NEON (8 at once, an axis at a time, NEON on little-endian AArch64), and a scalar loop elsewhere |
| `pairs::find` | Finds which of 16 bytes may start a character of a set, by the bits of its first bytes in UTF-8 that a table look-up takes | SSE4.2 (`pshufb`), NEON (`tbl`, little-endian AArch64), and a scalar loop elsewhere |

### Atlas

The atlas keeps drawn glyphs, paths, and small pictures in textures, its pages,
so that a frame copies them instead of drawing them again. `GlyphCache` manages
the keys and slots. The caller owns the textures.

| Part | Design |
|---|---|
| Pages | R8 pages for coverage and RGBA8 pages for colour, premultiplied (already multiplied by its opacity), 1.024 × 4.096 each. The caller needs to hold only the rows that entries take ([below](#atlas)) |
| Budget | At most 8 R8 pages and 4 RGBA8 pages (96 MiB). A new page is allocated only when every page is full, or gets no more rows |
| Packing | In shelves, rows of entries of one height class (multiples of 4 px). Each entry has a 1 px empty gutter around it, so bilinear sampling under a rotation or skew never reads a neighbour. Each class of a page fills one shelf at a time, and an entry goes into the first page whose shelf of its class has room for it, or that has rows for a new one. O(p) for the p pages of its kind |
| Eviction | At the budget, the least recently used page is cleared whole. Entries used in the frame being built, looked up or under a [renewed lease](#atlas), are never evicted. After a frame that found every page used and no room, the next one clears a page as it starts, the one that was cleared the longest ago, so that a letter that stays in each page keeps none of them full. Where that makes too little room, it waits for twice as many frames before each next clear, until a frame has room or lacks it for another number of entries. The page's entries are found no longer from then on, and each later insertion takes two such entries out of the lookup table. So clearing a page costs O(p), and the table never holds more entries than the pages have held at once. Of n that it holds when a page is cleared, that page's are gone n insertions later, and with them their keys' hold on faces and documents |
| Crowded lookup table | A key's hash picks a place in the lookup table, and the entry lies within 16 places from there. When entries crowd those places, the table forgets one. Its pixels stay until its page is cleared, and it is drawn again into a new slot |

An entry too wide for its class's shelf leaves the end of that shelf empty,
which costs little. Eight pages filled with Latin text at nine sizes from 11 to
96 px and CJK at six from 13 to 48 px hold 1,3 % fewer glyphs than if every
shelf were searched for room. ASCII at 13, 16, and 24 px in four phases fills
68 % of the rows it takes, 90 % with 3.000 CJK characters at 16 and 24 px beside
it, and emoji at 20, 32, and 64 px fill 93 %.

**Rows.** A whole R8 page is 4 MiB and a whole RGBA8 page 16 MiB, but most
programs show few letters: English text at 16 px takes 92 KiB, and twelve emoji
of 20 px take 96 KiB. Shelves fill a page from the top, so all below the last one
is empty. Before a new shelf takes rows, the insertion asks the caller whether
the page holds them (`atlas::Hold`). A new page is the same question, with the
next index. A caller can answer in three ways:

| The caller | What it does when it is asked | What it holds |
|---|---|---|
| Keeps pages in its own memory | It makes the page as long as asked, new rows zeros | The rows that entries take |
| Keeps pages as textures | It makes a page with 64 rows or more. It replaces a page that has too few by one twice as high, or more, all zeros. Before the frame's fills it copies the old rows over | At most twice the rows that entries take, or 64 rows. All the copies of a page together are smaller than the page |
| Has a texture array | It says yes for each page that is a layer | 4 or 16 MiB a layer |

No entry moves in any of them, so slots and [leases](#atlas) stay as they are. A
caller that replaces a page's texture keeps its rectangles' corners in texels,
which don't change, rather than as fractions of the page's height. A page that
is cleared starts again without rows. The caller sets those it holds to zeros.

A caller without the memory says no. The entry then goes into a new page, or
into the least recently used one, if that gets its rows. That one is cleared
only then. Otherwise the entry is drawn by itself, as when every page is full,
and the next frame clears a page for it.

A page is narrow and high because the shelf of a height class is often almost
empty: in a page 2.048 px wide, the English text would take 152 KiB. Vulkan
promises images of 4.096 px a side, so a page is no higher.

**Keys.** What an entry is found by:

| Entry | Key |
|---|---|
| Every glyph | The face instance (the face and a hash of the normalised coordinates), the glyph ID, the size in 1/4 px, the subpixel phase, and whether the glyph is turned a quarter clockwise |
| A coverage glyph, also | The grid-fitting mode, with the reference characters of light fitting, and whether the face's EBDT strike of exactly that size replaces outlines |
| A colour glyph, also | The palette of the `CPAL` table and, when its picture reads it ([Colour glyphs](#colour-glyphs)), the text colour's bits |
| A filled path | A hash of its segments, the fill rule, and the device scale |
| A stroked path | A hash of its centre line's commands and its stroke style (`stroke::Stroked`), and the device scale |
| An SVG picture | The document's identity (`atlas::Document`), its size in device pixels, and the device pixels per CSS pixel |
| A finished picture | Its image's ID (`Key::Picture`) |

Each entry stores its segments, its centre line and style, or its document's
identity, and compares it bit for bit on a hit, as the shaping cache compares
its text. So a hash collision is a miss.

**SVG pictures.** The caller draws one with `SvgDocument::image` and inserts what
that gives. A picture [of one colour](#svg) goes into an R8 page, as a letter
does, and takes a quarter of the bytes: 576 at 24 × 24 px instead of 2.304. The
caller keeps its colour beside the key and draws the entry in that, or in any
other, which needs neither a new drawing nor a second entry. The colour belongs
to the key, not to the document: a shape too small to draw at one size may add a
second colour at another.

**Finding a glyph.** `GlyphCache::glyph` draws a glyph in its face's order of
preference ([Colour glyphs](#colour-glyphs)), from the forms that the face has,
read once per face. It looks for these in order:

1. the glyph's colour key without the text colour, then with it;
2. its coverage key;
3. the images kept beside the pages (below), under the same keys.

On a miss it draws the first of these that the glyph has:

| Form | Result |
|---|---|
| A colour presentation | An RGBA8 entry, keyed by the text colour only when the picture reads it. A colour bitmap is placed at the whole pixel nearest its position |
| A bitmap of the EBDT strike, where embedded bitmaps replace outlines at exactly the size | An R8 entry, placed likewise |
| An outline | It is reported to the caller, who finds it in the [shared cache](#shared-cache) by its key, or has `GlyphCache::outline` find what fills it, for a new entry |

A turned glyph's picture or bitmap is drawn upright, at the subpixel phase that
a quarter turn brings to the asked one, and its pixels are turned in O(p) for p
pixels.

**Exceptions:**

| Glyph | What is drawn |
|---|---|
| An outline over a limit, or malformed | `.notdef`'s coverage, under `.notdef`'s key, or nothing where that is refused too |
| Colour, over a limit | Its coverage, the EBDT bitmap or the outline as above, under its own coverage key. One line is logged |
| Colour, whose bitmaps all fail, without an outline | `.notdef`'s colour bitmap under the glyph's own colour key, else `.notdef`'s coverage under `.notdef`'s key |
| That paints nothing | Nothing |
| A picture or bitmap past 256 px a side, or drawn while every page of its kind is full and used this frame | An image of its drawn size, kept as below |
| An outline past an entry's size, or drawn while every R8 page is full and used this frame | [Sparse strips](#sparse-strips), or its [cells](#cells) on the CPU, each frame |
| An outline that only the CPU draws, since its [union](#overlapping-contours) takes too long | Its pixels, uploaded into its entry. Without one, an image, kept as below |

The cache remembers by its coverage key what each colour glyph and refused
outline falls back to, and which glyphs draw nothing, up to 4.096 before it
forgets them all. So neither a picture nor an outline is attempted again
meanwhile, even where the coverage takes no entry. Finding a glyph takes O(k +
log n), for up to nine keys k compared among the entries, the fallbacks, and
the n kept images.

**Images kept beside the pages.** Pixels that take no entry are kept as images of
their own (`atlas::Image`), by the same keys. They are those of colour glyphs,
EBDT glyphs, and outlines that only the CPU draws, and those that a caller gives
for its own pictures, such as SVG pictures past an entry's size (`find_image`,
`insert_image`).

- **Budget.** They are charged at most 64 MiB (`atlas::IMAGE_BUDGET`). Each
  counts its pixels and 512 bytes (`atlas::IMAGE_OVERHEAD`) for its key and
  bookkeeping, so many small images are bounded too. 64 MiB holds the largest
  image that the paint pipeline makes, 4.096 × 4.096 RGBA8, so any one picture
  can be kept. It is as much as the pipeline lets one picture's layers and
  images take while it draws, and twice the pictures of a 3.840 × 2.160 screen.
- **Making room.** The least recently used images that the frame being built
  has not used are dropped. An image is drawn and not kept when it has no
  pixels, does not fit beside the images that this frame used, or passes the
  budget alone. When images crowd their places in the lookup table, it forgets
  one, as for entries, whichever frame used it.
- **Reuse.** A later frame gets the very image kept (`Arc::ptr_eq`) without
  rendering it. A caller that keeps a `Weak` of it beside its upload keeps the
  upload while the image lives.
- **Moving into the pages.** A kept image that `glyph` finds and that fits an
  entry moves into one when an insertion gives it a slot. That may add a page,
  or clear the least recently used page that this frame has not used. A
  caller's own images stay images.
- **Cost.** O(k + log n) per image found for n kept, and O(k + (d + 1) log n)
  amortised to keep one, d dropped.

**Filling the pages.** A frame's misses are batched into one sequence of
passes:

1. Clear the accumulation buffer.
2. Accumulate, one invocation per segment.
3. Resolve per row.
4. Copy into the pages.

A batch that would pass the 16 MiB scratch splits into several sequences in the
same frame. Vulkan orders none of these steps by itself, so the caller records
synchronization2 dependencies between them in each sequence. The strip page
uses the same sequence:

| Before | After | Hazard |
|---|---|---|
| Clear of the accumulation buffer (`vkCmdFillBuffer`, transfer write) | Accumulation (compute atomics) | Read after write |
| Accumulation (compute write) | Resolve (compute read) | Read after write |
| Resolve (compute write of the coverage buffer) | Copy into the page (transfer read) | Read after write |
| Earlier frames' sampling of the page (fragment read) | This frame's copy into it or its clear on eviction (transfer write), with the layout change from `SHADER_READ_ONLY_OPTIMAL` to `TRANSFER_DST_OPTIMAL` | Write after read |
| Copy into the page (transfer write) | This frame's sampling (fragment read), with the layout change back | Read after write |
| A split sequence's resolve and copy (compute and transfer reads of the scratch buffer) | The next sequence's clear (transfer write) | Write after read |

**What stays on the screen.** Most of what a frame shows, the last one showed
too. A renderer keeps what it made of such a line's slots, its rectangles, and
draws them again without a look-up for each letter:

1. When it draws the line, it takes a `mark` before the first letter. After the
   last, `lease` gives a `Lease` of all that was drawn since.
2. In each later frame it asks `renew` first. While that says yes, the slots hold
   what they held, and their pages stay through the frame. It draws the kept
   rectangles, moved by whole pixels or in another colour as it likes.
3. When a page of the line was cleared, `renew` says no. The renderer draws the
   line anew, letter by letter, and takes a new lease.

| Case | What happens |
|---|---|
| The size, the density, a phase, or a text colour that a colour glyph's picture reads changes | The rectangles are no longer right, though the slots are. The renderer throws them away itself. Nobody renews the old size's leases then, so its pages are the first to be cleared |
| A letter is drawn as strips or as an image, or finds no room in the pages | `lease` gives none, and the line is drawn letter by letter in each frame |
| Every page is full and used by leases that this frame renewed | They keep their pages. New letters draw without an entry, and the next frame clears a page as it starts, so that they have room from then on. The lines of that page are drawn anew once |
| New letters would take a page of a line that is still shown | A frame renews all its leases before it draws what is new. Otherwise a new letter may clear the page, and `renew` then says no, so the line is drawn anew, never wrong |
| Windows that are redrawn each at its own time | Each redraw is a frame, which renews the leases of what that window shows. It may clear a page of another window's lines. That window learns it from `renew` at its own next redraw |
| Several lines, or a whole window | One lease can cover any number. Marks nest, and what is drawn under a renewed lease counts for the lease around it |
| Another `GlyphCache`, such as the one made after the graphics device was lost | It renews no lease of the first |
| Several threads | A cache belongs to one at a time, and its leases are plain numbers that go with it |
| The [shared cache](#shared-cache) | It is asked for new entries only, so a kept line does not touch it |

A lease takes 16 bytes. Making one takes O(p) for the p pages, and renewing one
O(p) for the pages that its slots lie in, mostly one.

A caller that keeps no rectangles holds the keys and looks up the slots when it
draws. Either way an evicted entry is drawn again, never stale.

## Colour glyphs

A colour font stores its coloured drawings in one of several formats. When a
face has several, FæType takes the first that it has in this order:

| Format | What it holds | Drawn |
|---|---|---|
| COLRv1 | A graph of paints | By the [paint pipeline](#paint-pipeline) |
| COLRv0 | Layers of solid-coloured glyphs | By the paint pipeline |
| SVG-in-OpenType | SVG documents | By the paint pipeline, through the [SVG](#svg) renderer |
| CBDT/CBLC, sbix | Bitmaps at fixed sizes (strikes) | Scaled (below) |

The results go into RGBA8 pages ([Atlas](#atlas)).

EBDT/EBLC holds monochrome and grey strikes, not colour ones. A strike replaces
the outline only at its exact ppem, and only while Fontconfig's
`embeddedbitmap` is true, its default. It is drawn unscaled. A composite whose
bitmap and components take over 2²⁰ units, one for each pixel and 256 for each
bitmap, draws the outline. Colour bitmaps do not depend on that setting.

**COLRv1.** The paint pipeline evaluates solid paints; linear, radial, and
sweep gradients with their extend modes; glyph clips; transforms; composites in
every COLRv1 mode; and variable paints.

- Paint tables nest at most 64 deep, and a glyph visits at most 65.536. Cycles
  of paint references are detected.
- A `PaintColrGlyph` is clipped to the referenced glyph's `ClipBox`, as
  HarfBuzz, FreeType, and Skia do.
- A glyph without a `ClipBox` whose graph is unbounded is not drawn, as the
  specification requires. Its boundedness rules include one per mode of
  `PaintComposite`:

| Composite mode | Bounded when |
|---|---|
| `CLEAR` | Always |
| `SRC`, `SRC_OUT` | The source is |
| `DEST`, `DEST_OUT` | The backdrop is |
| `SRC_IN`, `DEST_IN` | Either is |
| Any other | Both are |

**SVG-in-OpenType.**

- Each document is parsed on the first glyph that needs it, after decompression
  when it is gzip-compressed, and kept with the face. A face keeps at most 128
  MiB of parsed ones, counted as their elements, properties, outline commands,
  and ids, and forgets them all when the next would pass that. A document that
  takes more by itself is ignored, as one that fails to parse is.
- A compressed document may take 16.384 deflate blocks of Huffman codes, whose
  tables take up to 28.000 instructions to build however little a block holds.
- The glyph's element draws as a `use` in the root's coordinate system, with an
  unclipped viewport of one em square.
- `var(--colorN)` takes the entries of `CPAL`, the font's palettes, and
  `currentColor` starts as the text colour.
- The picture keeps only the rows and columns that it paints: a blur's values run
  on for up to 6,2σ around what it blurs, and show in the nearest 3,7σ.

**CBDT/CBLC and sbix.**

- Images are PNG (CBDT formats 17–19, sbix `png `) or JPEG (sbix `jpg `), as
  [embedded image data](#embedded-images). An sbix `dupe` record, which names
  another glyph's image, is followed once.
- The strike is the nearest at or above the requested size whose record for the
  glyph decodes, else the largest that does. It is scaled through mipmaps,
  smaller copies halved step by step. Recent Apple Color Emoji stores some
  strikes in Apple's undocumented `emjc` format, which FæType does not decode.
- The face orders its strikes by size once, on its first colour bitmap, and
  keeps 4 bytes a strike and 8 for each distinct size. So a draw walks them
  without sorting.
- Only a table's first 1.024 strikes are read (`tables::MAX_STRIKES`), enough
  for every size from 1 to 255 px at each of four bit depths. No real font
  measured has more than 9. So a glyph that no strike draws is not looked for in
  millions of them at every draw.
- A glyph whose bitmap is in another format or fails to decode uses the face's
  outline, else `.notdef`.
- The outline that bit 1 of sbix's flags asks to draw over the bitmap is not
  drawn, which the sbix chapter leaves optional.

A bitmap, colour or EBDT, lies at the whole pixel nearest its position from the
pen, since an atlas entry starts at a whole pixel.

**Text colour.** Paints in the foreground colour use the run's text colour. So
a picture that may read it is keyed by it, whether or not that paint reaches a
pixel:

- a COLR picture, when a colour reference names the foreground (palette index
  0xFFFF);
- an SVG picture, when a `currentColor` resolves to a colour of the text
  colour's bits, the inherited initial `color` or one equal to it.

## Paint pipeline

COLRv1 paint graphs, COLRv0 layers, and [SVG](#svg) documents compile to one
list of operations. An operation fills a coverage path from the path renderer
with a paint, or starts or ends a group. A group has an opacity, a composite or
blend mode, a clip, a mask, or a filter. A picture takes O(paint operations ×
covered pixels), once per size.

| Paint | Forms |
|---|---|
| Solid | One colour |
| Linear gradient | COLRv1's three-point form, to which SVG's two-point form maps. It extends by pad, repeat, or reflect |
| Radial gradient | Two circles, extended likewise. A point takes the colour of the largest ω with r(ω) ≥ 0 whose circle passes through it, the cone's tip included, as the COLR chapter's notes and SVG's focal circle place it |
| Sweep gradient | Extended likewise |
| Image | Extended likewise |

**Composite modes.** COLRv1's composite modes and SVG's `mix-blend-mode` both
name those of W3C Compositing and Blending Level 1: the Porter–Duff operators
(clear, source, destination, the four pairs `over`, `in`, `out`, and `atop`,
xor, and plus) and the separable and non-separable blend modes.

**Executor.** The CPU executor writes the finished picture as RGBA8 pixels, or
an SVG picture of [one colour](#svg) as its coverage, for an atlas slot, or above
256 px for an image of its drawn size. The caller uploads it. The GPU kernels
draw coverage only.

- It first plans the picture from the operations: the pixels that each step
  works on, and what it takes ([Limits of a picture](#limits-of-a-picture)). It
  then runs the steps over bands of 32 rows, or over all of them at once where
  [images take turns](#embedded-images) or the bands would take too much memory.
- [Cells](#cells) draw each fill's or clip's coverage, for the pixels of its
  layer alone, at most 32 rows at a time. A shape around all of those pixels
  needs none.
- A layer is cut into tiles of 16 × 8 pixels. One whose pixels all have one
  colour is only this colour, and one that shows a gradient alone only names it. Where
  a shape, a clip, and a mask cover all of such a tile, it changes in one step. Only
  the others hold pixels. So flat areas take a step for each tile and no memory, and
  a gradient's colours are computed only where they show.
- A tile holds its pixels in blocks of eight neighbours, each component's eight
  values together, and a shape's coverage in the same eights. So the loops skip
  or work on eight pixels at once ([SIMD kernels](#simd-kernels)).
- Encoding a pixel is the dearest step of a plain picture. So tiles of one colour in
  a row are encoded once, as are the rows or columns of a gradient that has all of
  them alike, and a block like the one above it or before it copies that one's result.
- A picture rasterises once per key while it is kept: in an atlas entry, or
  past an entry's size as an image within the [atlas](#atlas)'s 64 MiB image
  budget. `GlyphCache::glyph` keeps those of glyphs. A caller keeps its own,
  such as those of SVG documents, through `insert_image`. A picture that the
  budget has no room for beside this frame's images is drawn again each frame.
- A caller that animates scale draws a picture once at its largest scale.

**Colour space.** Values in linear light are amounts of light, which mix as
light does. sRGB-encoded values are those that image files and screens hold. A
*premultiplied* colour is already multiplied by its opacity.

| What | Computed in | Following |
|---|---|---|
| Gradient stops, SVG | sRGB-encoded values, unpremultiplied, and premultiplied afterwards | Chromium and resvg (tiny-skia's `gradient.rs`) |
| Groups, SVG | sRGB-encoded values, premultiplied | SVG's initial `color-interpolation` of `sRGB` |
| Gradients, COLR | Linear light, premultiplied | OpenType's CPAL chapter |
| Composites and blends, COLR | Linear light | The COLR chapter |
| Gradients, SVG-in-OpenType | The space that `color-interpolation` selects, premultiplied | The CPAL chapter, for the SVG table too |
| Filter primitives | Linear light, SVG's initial `color-interpolation-filters`, or sRGB-encoded values where that property computes to `sRGB`, which Inkscape writes on its filters | resvg, which converts them primitive by primitive |
| The finished picture | Converted when written, premultiplied in linear light and then sRGB-encoded, and blended into the scene in linear light like any image | The atlas encoding ([Codecs](codecs.md)) |

### Limits of a picture

| Limit | Value |
|---|---|
| A glyph's picture | 4.096 × 4.096 pixels. Along an axis where the glyph paints more, those nearest the middle of its em square (`paint::picture_area`) |
| Group depth | 64 |
| One group layer | 4.096 × 4.096 pixels, or 8.192 a side in an image drawn before the picture |
| Memory of the layers and images alive at once | 64 MiB, past which the picture draws in parts, at most 64. It counts the rows that are drawn at once of the group layers, 32 or all, at 16 bytes a pixel of premultiplied `f32` colour, so 2²² layer pixels; the rows that filters hold and what their blurs work in; and what the picture's [images](#embedded-images) take past 16 s² bytes, s as below, up to 256 MiB: what images that cover the picture once take, each drawn at just over half its size. It does not count the picture's own working surface, up to 2 MiB, or 256 MiB at 4.096 × 4.096 where all rows are drawn at once; nor a shape's coverage, a byte for each pixel of the rows drawn at once; nor the shapes' points, 8 bytes each, of which a picture compiles to at most 2²³. A pattern's tile or a filtered image, drawn before the picture, counts its layers beside the images drawn before the picture that something still shows, its own among them, and of the surface it draws on what passes the s² pixels that the picture's own may take: only one exists at a time |
| Pixel operations | 2²² + 2¹⁷ s + 2⁸ s², and at most 2³¹, which it reaches from 2.649 px (`paint::max_work`). s is a COLR or SVG glyph's pixels per em, or the longer side of a whole SVG document or of the area it draws in, whichever is longer, in whole pixels rounded up. An SVG document may take 512 more for each element and path segment it has, whatever its size (`svg::OWN_WORK`): drawing one that covers next to nothing takes no more, so a map of half a million points draws as an icon too |
| Compiled COLR glyph | 64 MiB of ops, outline commands, flattened points, and colour stops |
| Decoding work of a COLR glyph | 2²⁴ units, and no more than its picture's limit, which its drawing then shares |

A picture that would pass another limit is abandoned: a glyph draws its monochrome
outline, an SVG draws nothing, and one log line names it.
[Margins of real fonts](#margins-of-real-fonts) gives how far real pictures
stay under these limits, and [What one draw costs](#what-one-draw-costs) what a
picture at its limit takes.

**Layers.** A layer holds only the pixels that it paints and that the layers below
use, of the rows drawn at once. It reads as transparent past them, so the picture is
the one that layers over all of it would give. A layer takes memory for a tile with the
first operation that gives its pixels different colours, and frees it with its
composite. The limit counts all of its pixels, whatever they hold.

**Filters.** The images of a filter are made together, from top to bottom and at
most 32 rows at a time. Each is ahead of what reads it by the rows that this needs
below its own, and holds a row only while something still reads it; an image read
only in the step that made it returns its tiles to a spare list for the next node:

| Read by | Rows of the image held beside those being made |
|---|---|
| A primitive that works on each pixel alone | None |
| A blur | None. It gives each row to its samples once, and holds up to 32 / d + 30 rows of samples, for the d pixels from one to the next |
| Something that moves it, and something that does not | As many as it moves by |
| A blur, and something that reads the image too, such as a shadow and what lies over it | Up to 6,2 σ + 1, those ahead that the blur reaches |

So a filter takes memory for its width and its reach, not for its height. What it
reads of its group is drawn in the same way, a band of rows whenever the filter needs
one, or all rows at once where the group's own layers and filters then take less.
All filters that reach one band of the picture are at work in it together. Where they
pass the memory, the picture draws all of its rows at once, and one filter after
another, if that takes less.

**Parts.** A picture whose layers would pass the memory draws in parts, one after
another: its upper and lower half, each halved again while it does not fit. The
pixels that each layer will hold tell what a part takes, so one that does not
fit is halved before it draws. The parts give the picture that drawing it whole
would, bit for bit.

- Each part reads all the operations and goes through every point again. It
  draws, shades, and composites only its own rows, and the rows that a blur
  reads around them.
- Each part counts reading the operations, and so does each that is halved.
- All parts are planned before the first draws, which counts all that each takes,
  and so are those of the images that draw before the picture. So a picture that
  passes a limit draws nothing.
- A picture that does not fit in 64 parts is abandoned, such as one with shadows so
  wide that the rows held for them take all of the memory. Embedded images
  that have no room beside the layers are left out before that.

**Pattern tiles and filtered images** draw before the picture, with as many
pixels for a unit as it is long on the device. A filtered element that fills the
picture and is turned by 45° shows √2 times the picture's sides, so a filtered
image may have 8.192 pixels a side. One that would pass that draws from half as
many pixels along each axis, or else a quarter, an eighth, or a 16th of them, and
so a little softer. A non-scaling stroke in it keeps its width in the picture's
pixels. One that would pass it even then is left out alone.

- What the images and the rest of the picture take is known before any of them
  draws. Where it passes the memory or the pixel operations, the picture compiles
  again, up to four times, and no image may then have more than a third of the
  pixels that the largest had. So the largest draws from half as many pixels along
  each axis, a quarter of them and those that rounding up adds, and small ones
  stay sharp.
- An image has a 16th of the pixels along each axis at least. A picture without
  the room for that draws nothing, rather than lack the image.
- What the compilations that failed took counts apart from the picture's, up to
  as much again. Past that the picture draws nothing.
- A filter's region may show far more pixels than its element paints, and only
  these make the image. How many they are is not known the first time that a
  picture compiles, so each image then draws from all of its pixels. The region
  decides only where the picture has no room.
- How much of an image shows is not known the first time that an SVG glyph
  compiles, since what the glyph paints decides its pixels. It then has all of
  its filter's region that anything paints.

An image draws in parts too, which each read the rows around them again for its
blurs. One that would so take more than three times the pixel operations it takes
whole counts as one that does not fit, and the number halves although more pixels
might fit. The ring of GIMP's colour triangle, an image, takes 2,6 times as many
in 8 parts at 2.250 px, and 7,8 times in 30 parts at 2.656 px. The whole picture
takes 16,6 × 10⁹ instructions at the first of these sizes, the most measured, and
3,9 × 10⁹ at the second, where the ring draws from half as many pixels along each
axis. The blur hides that these are fewer: at 2.048 px, where all of them fit,
half of them give the same picture to one step of 8 bits.

No COLR glyph's picture passes the memory, up to 4.096 px a side. Of resvg's
1.779 documents these do, all with filters:

| Size | Documents in parts | Most parts | Work, against drawing whole |
|---|---|---|---|
| 1.024 px | 1 | 2 | 1,05 times |
| 2.048 px | 99 | 32 | 1,16 times on average, 7,76 at most |
| 3.072 px | 258 | 36 | 1,14 times on average, 5,82 at most |
| 4.096 px | 266 | 44 | 1,29 times on average, 4,64 at most |

**Filter regions** may have any size. A filter runs over the part of its region
that the picture's pixels come from: those pixels, moved by the filter's offsets
and widened by the reach of its blurs. What it gives them does not depend on how
much more it runs over. A picture is abandoned where a shape spans more than
8.192 px across of that part.

**A tile**, a piece of an SVG document that the caller draws by itself, has the
limits of the whole document, so it draws wherever the whole does. Its own size
says little about its work, since wide blurs read far around it: a few shadows
over most of an icon make a small tile take a large part of the whole's work. Of
the 2.118 SVG files of a desktop and 1.779 of resvg's, drawn 1.024 px large, none
loses a tile of 64 px.

A hostile document can take the whole's limit in every tile. And a caller that
scales documents by anything but their size, `SvgDocument::size`, lets each
choose its limits: one that declares 4.096 px or more has those of 4.096 px in
an area of any size.

**Pixel operations** count the parts below, all before anything is drawn:

- reading the operations: 32 for each operation and filter primitive, 8 for
  each gradient stop, and one for each point and filter input;
- each pixel of the picture's own surface;
- each pixel that a layer clears or composites, twice for a composite under a
  blend mode, or that a fill covers without a shape, or with one around all of
  the pixels its layer holds;
- each pixel across any other fill's or clip's bounds, in the rows its layer
  holds, once for both its coverage and its colour;
- 2 more for each pixel that a sweep gradient colours, and 7 more for that
  of an image which is turned or skewed;
- 1 more for each pixel of a gradient that repeats or reflects, and
  ⌊log₂ (n + 2) / 4⌋ more for its n stops, none for up to 13;
- the pixels of a filter primitive's result, once and once more for each input,
  or twice more for two mixed under a blend mode; for an offset by a fraction of
  a pixel, which adds up to four moved images, once more along one axis and three
  times more along both; 1 for each four sums of nine values that a [blur](#svg)
  takes, 2 to 9 a pixel in all four components; and the pixels converted between
  linear light and sRGB-encoded values, as an input or as the filter's result;
- 8 for each line of a fill or clip that has a height, and for each boundary
  between rows or columns that it crosses ([Fill work](#fill-work)), and 1 for
  each point in each band of 32 rows after the first.

Each region counts whole blocks of eight pixels along its rows, as they are
drawn.

**Compiling an SVG picture** charges the same limit beforehand, and its pattern
tiles and filtered images draw within it. Where parts of up to four
of a pattern's tiles show, each draws alone. Their content compiles once, or,
where the tile has over four times the parts' pixels, for each part whose images
hold only what it shows. Compiling
counts the points that flattening samples, each dash length resolved, and 2
pixel operations for each unit of its [unions](#overlapping-contours)' work and
16 for each of its strokes', which makes each of these cost what others do. On a
CPU with AVX2:

| Pixel operation | Retired instructions |
|---|---|
| A 16th of a stroke's unit, with its outline written as polygons | 1 to 28. The heaviest strokes are of curves much tighter than the pen, up to the limit of vertices |
| Half a union's unit | 40 to 75, or up to 175 where an outline crosses itself thousands of times |
| Of a solid fill | 3 to 6, or up to 34 over a row one pixel high |
| Of a gradient | 16 to 81, the most of one that reflects up to 13 stops within a few pixels |
| Of an image | 8 to 57, the most of one drawn smaller than it is, or up to 102 over a row one pixel high |
| Of a group | 4 to 25, under a blend mode too |
| Of a filter | 7 to 36, or up to 98 of a blur over a row one pixel high |
| Of the picture's own | 4 to 29, the most of a translucent picture in sRGB-encoded values, or up to 430 of colours all but midway between two bytes |
| Of reading the operations | 7 to 116, the most for points whose lines the bounds leave out |

What preparing an operation takes is among these. So over a single pixel each of
them takes more, 84 to 162, the most of a drop shadow between pixels.

**A COLR glyph's decoding work** counts:

- each distinct glyph's outline load once, by its
  [decoder work](#outlines-and-variations), whether it succeeds or fails. The
  load stops once it passes what the glyph has left;
- on every visit, the commands transformed, the points that flattening samples,
  kept or dropped, and 2 for each unit of its
  [union](#overlapping-contours)'s work;
- each varied paint field's delta, at the most regions per delta set that the
  store has, with four for every clip-box lookup.

The most that any glyph of Noto Color Emoji's COLRv1 build, of
googlefonts/color-fonts' noto, noto_flags, twemoji, and test fonts, or of
HarfBuzz's subset of Bitcount Ink spends is 380.760 units at 20 px per em and
3.447.148 at 4.096 px, a fifth of the cap, both by the subset's.

## Stroker

`stroke(path, style, transform, tolerance) -> (Path, u64)` turns a centre-line
path into an overlap-flagged fill outline for nonzero winding. It serves a
caller's centre-line icon paths. SVG strokes take the same outline as polygons
in raster units, from `f64` points, through `Strokes`, which keeps its memory
from one stroke to the next. Either goes to the ordinary rasteriser, so stroked
and filled paths share coverage, the atlas, and the executors.

| Step | Module | Cost |
|---|---|---|
| Flatten | `stroke::line` | O(chords) |
| Dash | `stroke::dash` | O(steps along the dashes), and the flattening of what they cover |
| Sides, joins, and caps | `stroke::sides` | O(chords + arc segments) |

The `u64` is the work that the stroke took, for callers that stroke untrusted
paths many times. A stroke past a limit gives that limit's own count. It counts
a unit for each:

- command, dash length, and vertex flattened;
- step along the dashes: a piece of a segment measured for them, a length of the
  pattern passed, and a step of the search for where one ends;
- outline point.

**Spaces.** The path is flattened, dashed, and outlined in user space, and the
finished outline is then transformed to device space. So a non-uniform scale or
skew shapes the pen, and dash lengths stay in user units. The tolerance is the
rasteriser's divided by the transform's largest singular value, and at least
2⁻²² of the path's extent plus half the width. Two modes transform first and
stroke in device space: `vector-effect: non-scaling-stroke`, and the
absolute-width mode, for icon strokes that keep their width at every size. In an
image that an SVG draws [from fewer pixels](#limits-of-a-picture), the first
strokes in the picture's pixels instead.

**Flatten.** The pen is a line of the stroke's width across the path, and SVG
2's stroke of a curve is what that line sweeps over. Its ends lie half the
width h off the curve, so a curve's chords have to follow the pen as well as
the curve:

- A curve takes ⌈√((M + h θ²) / (8 tol))⌉ equal parameter steps, for M its
  largest second derivative and θ its turn, taken from its directions at both
  ends and in the middle.
- A step is halved, at most 6 times, where the curve turns unevenly:
  - while a side would leave the pen's end by more than the tolerance;
  - on a curve tighter than the pen, where the pen's inner end runs back, while
    that end lies more than the tolerance along the chord from where it is
    drawn.
- Each vertex keeps the curve's own normal there, the pen's place. The first
  and last are the path's own, from its control points.
- What a chord still turns by, at a cusp or the tip of a needle, the pen turns
  by on the spot: around its circle on both sides.
- Points inside a curve lie out across it by a twelfth of the second difference,
  and those of a round join or cap by two thirds of what an arc's segment falls
  short in its middle. So a polygon encloses the area that its curve does, and
  strays from it to both sides by at most the tolerance.

**Dashes.** `stroke-dasharray` and `stroke-dashoffset` split each subpath by
distance along the path itself, as SVG 2 measures it. A dash covers whole
segments and parts of them, and each part is flattened from the curve itself.
So a dash starts and ends at the curve's own point, across its own direction.

- An array of odd length repeats. One that sums to 0 draws the undashed stroke.
- The pattern is walked once, as the segments come. Only the first dash of a
  subpath waits for the subpath's end.
- A zero-length dash takes both caps along the path's direction at its
  position, at a vertex the later segment's (SVG 2). So it draws a whole dot or
  square.
- A closed subpath's first and last dashes that meet at its start are one dash,
  joined there. SVG 2 does not say so.

A curve is measured by the 3-point Gauss–Legendre rule on its speed, in pieces.
It is halved, at most 128 times, while the rule on a piece and the sum on its
halves differ by more than the piece's share of the error allowed, or while the
curve turns back within it. The curves of a path share a quarter of the
tolerance equally, so a path of any number of them measures within an estimated
quarter of it. The rule then holds for any part of a piece, and Newton's method
finds a dash's end in it from the end before, halving the range where a step
would leave it.

**Sides.** The pen's two sides become one closed polygon per open subpath or
dash, or two per closed subpath. They wind the same way round all that the pen
sweeps over, wherever that overlaps itself, so nonzero winding fills the union:

- On a curve tighter than half the width, the pen's places at both ends of a
  chord cross, and its side runs back. SVG 2's stroke holds the triangle beyond
  the crossing. The chord's own outline winds it the wrong way round, so the
  side goes twice round it the right way. For a run of such chords it goes
  round all their triangles together, without the cuts that they share.
- Where the pen turns on the spot within a curve, the inner side goes once
  round the sector it sweeps. At a cusp that is half a turn, so that both sides
  cover a disc, which SVG 2 does not say.

**Joins.** The outer side of each vertex between two segments gets the join:

| Join | Shape |
|---|---|
| `miter` | The sides run on until they meet, cut to `bevel` past `stroke-miterlimit` × width (default 4) |
| `round` | An arc in segments of 2 acos(1 − tol / h), at least 4 a turn, the last one shorter |
| `bevel` | A straight cut |

- The inner side runs through the vertex, or straight to where both sides meet
  if that lies beside each chord there and at most half of it away.
- An open end is cut across the path's direction.

**Caps.** `butt` ends at the point, `square` extends half the width, and `round`
adds a half circle. A zero-length subpath draws a dot for `round` and `square`
caps and nothing for `butt`, as SVG specifies.

**Degenerate input.**

- A subpath of zero length gets its cap, oriented along +x as SVG 2 specifies.
  Other zero-length segments are dropped.
- These give an empty outline: a width or tolerance that is not positive and
  finite, non-finite coordinates, a transform that is not finite or not
  invertible, and a stroke past 2¹⁹ flattened vertices, 2²¹ steps along its
  dashes, or 2²¹ outline points (32 MiB).
- A stroke holds one subpath or two dashes at a time beside its outline: their
  vertices, and the points of its sides that run back (36 MiB at most).

## SVG

FæType renders static SVG documents: icons, illustrations, and glyphs. It runs
nothing in them and fetches nothing outside them.

| Stage | Does |
|---|---|
| Parse | Reads SVG-namespace elements and attributes into a typed tree, through `src/xml/`. Unknown elements, `script`, `foreignObject`, `style`, and event attributes (`on*`) are skipped, elements with their subtrees |
| Style | Gives each element its properties (below) |
| Resolve | Units, viewports, references, transforms, and path data (below) |
| Geometry | Turns basic shapes into paths, and strokes into outlines through the [stroker](#stroker) |
| Paint | Solid colours; linear and radial gradients (spread modes, `gradientTransform`, `href` inheritance); patterns, rendered to an image of their tile, or, along an axis on which that takes fewer pixels, of the part of the tiles that shows within the shape's bounds; and `image` elements whose `href` is a `data:image/png;base64,` or `data:image/jpeg;base64,` URI, drawn into their box with `preserveAspectRatio` |
| Composite | Group opacity, `mix-blend-mode`, nested clip paths, and luminance and alpha masks, as offscreen layers. A group of one fill with nothing but an opacity takes no layer: the fill's colours take the opacity |
| Filter | Applies filter primitives (below) |

Ignored are `text` elements, `marker`, `image` elements with any other `href`,
SMIL (SVG's own) and CSS animation, scripts and event attributes,
`foreignObject`, `<style>` sheets, `xml-stylesheet` instructions, CSS rules and
imports, link targets, and every reference outside the document.

**Style.** Properties come from presentation attributes and from the `style`
attribute, read as `property: value` declarations. Inkscape writes filters and
masks there. There are no selectors, rules, at-rules, or `@import`. These
properties are read:

- `fill`, `stroke`, `opacity`, `fill-opacity`, `stroke-*`, `stop-color`,
  `stop-opacity`, `fill-rule`, and `clip-rule`;
- `clip-path`, `mask`, `mask-type`, `filter`, `flood-color`, and
  `flood-opacity`;
- `color`, `color-interpolation`, and `color-interpolation-filters`;
- `display`, `visibility`, `overflow`, and `vector-effect`;
- `mix-blend-mode` and `isolation`, only in `style`.

| Case | Rule |
|---|---|
| A declaration and an attribute of one element | The declaration wins |
| An `!important` declaration | Wins over the others of its `style` |
| Inheritance, `currentColor`, `inherit` | Supported |
| `var(--colorN, fallback)` in a paint of an SVG-in-OpenType document | Takes CPAL palette entry N, as the OpenType `SVG ` table defines |
| Any other `var()` | Takes its fallback |
| A `var()` without a resolvable entry or a fallback | Is unset |
| A colour whose `var()`s, nested in one another's fallbacks, name over 32 palette entries | Invalid |
| ICC colours, defined by a colour profile, and mixed numbers and percentages in comma-separated `rgb()` | Invalid |

**Resolve.**

- **Units:** px, pt, pc, mm, cm, in, %, em with a 16 px default, and ex as half
  an em.
- **Viewports:** nested `svg` elements make new ones. `viewBox` and
  `preserveAspectRatio` apply.
- **Elements:** `symbol` draws through `use`. `switch` draws its first child
  without conditional attributes. `a` draws its children as a group.
- **References:** `#id` in the same document, from `use`, gradients, patterns,
  clips, masks, and filters, at most 32 deep. Cycles are rejected.
- **Path data:** all commands. An arc becomes cubics (below).

**Curves for arcs.** An arc in path data, a circle, an ellipse, and a rounded
corner are drawn as cubics. A document keeps them as cubics of at most a quarter
of a turn each. When a shape is drawn or listed its transform is known, and the
cubics of all its arcs are halved, none to three times, until they keep two
bounds in pixels:

- none lies farther than 1/64 px from its arc;
- they run at most 1/32 px longer than the arcs, added up over the whole path,
  however often it winds round. A dash along them moves by at most that.

| Cubics of at most | Distance from the arc, at most | Excess length a turn, at most | Serves circles of a radius up to |
|---|---|---|---|
| 1/4 turn | 2,7 × 10⁻⁴ of the ellipse's larger radius | 2,2 × 10⁻³ of it | 14 px |
| 1/8 turn | 4,3 × 10⁻⁶ | 3,4 × 10⁻⁵ | 917 px |
| 1/16 turn | 6,7 × 10⁻⁸ | 5,3 × 10⁻⁷ | 58.700 px |
| 1/32 turn | 1,1 × 10⁻⁹ | 8,4 × 10⁻⁹ | 3,7 × 10⁶ px. Past that the points, 32-bit floats, round by more |

A clip, mask, or filter goes by an element's box in user space, the same at any
scale. The box of a circle, an ellipse, or a `rect` is exact, since their
quarters end at their extremes. That of path data is the box of cubics of at
most 1/16 turn. A gradient, a pattern, and a clip on a clip path's shape go by
the box of the cubics that are drawn.

**Filters.** `feGaussianBlur`, `feOffset`, `feFlood`, `feComposite`, `feMerge`,
`feColorMatrix`, `feBlend`, and `feDropShadow` apply. Any other primitive passes
its input through. BackgroundImage, BackgroundAlpha, FillPaint, and StrokePaint
read as transparent.

- Blurs are Gaussian (below).
- An offset by a fraction of a pixel mixes the nearest pixels bilinearly, in the
  primitive's colour space.
- A filter's region and its primitives' subregions hold every pixel that they
  cover in part (Filter Effects 1, section 9.4). A region may have any size
  ([Limits of a picture](#limits-of-a-picture)).
- A side less than 1/512 px from the edge of a pixel counts as on it, and an
  offset so near a whole number of pixels as that number, as rounding puts them
  there.
- Under a rotation or skew, filters run in an image whose pixels lie along the
  axes of user space, as many for a unit as the unit is long on the device, or
  [fewer where they do not fit](#limits-of-a-picture). That image then draws
  where the element stands.

**Blurs.** `feGaussianBlur` and the shadow of `feDropShadow` convolve
premultiplied colours, along each axis on its own, with the Gaussian's values at
whole pixels over the sum of these values (`paint::blur`):

| σ, px | A pixel is | It depends on pixels up to |
|---|---|---|
| Up to 1,8 | The weighted sum of its neighbours | ⌈5σ⌉ − 1 px away |
| More | The weighted sum of the nine nearest of samples σ / 1,45 apart. Each of these is the weighted sum of the pixels that have it among their nine nearest. Both weights are a Gaussian of σ / √2, which applied twice is one of σ | ⌈6,2σ⌉ px away |

- **Error:** no picture brings a pixel further from the exact convolution than
  0,03 steps of 8 bits, or 0,18 where linear light is then encoded as sRGB.
- **Position:** the samples lie at multiples of their distance from the device's
  origin, so a pixel has the same bits in every tile and part of a picture.
- **Cost:** past a σ of 1,8 a wider blur has fewer samples and takes less. The
  table gives the retired instructions of a blur of all four components in the
  `x86-64-v2` build on a CPU with AVX2, and the memory it works in beside the 16
  bytes a pixel read or written. A shadow blurs the alpha alone, in a quarter of
  the instructions.

| σ, px | 0,5 | 1 | 1,5 | 2 | 5 | 20 | 100 |
|---|---|---|---|---|---|---|---|
| Instructions a pixel of 32² px | 117 | 117 | 195 | 178 | 162 | 146 | 146 |
| Instructions a pixel of 128² px | 63 | 63 | 110 | 108 | 80 | 68 | 64 |
| Instructions a pixel of 1.024² px | 48 | 48 | 88 | 87 | 59 | 46 | 42 |
| Bytes a pixel of 1.024² px | 4,2 | 4,2 | 4,4 | 6,0 | 2,6 | 0,9 | 0,4 |

| Limit | Value |
|---|---|
| Input | 256 MiB, or 32 MiB of an SVG-in-OpenType document, after gunzipping it. The largest found in a real font, Noto Color Emoji, takes 14,1 MB |
| Elements | 400.000 in the document. The most found in a real one, the largest of Noto Color Emoji's `SVG ` table, are 105.581. References may draw 100.000 more than the document has: each element counts each time it is drawn or read for one that is, as gradient stops and filter primitives are, whether it draws anything or not. Bounding boxes measure at most as many again, each element once for a viewport |
| Path data | 64 MiB of outline commands, 28 bytes each and 8 more for an arc's cubic, for all the path data and points in the document, drawn or not |
| Compiled picture | 64 MiB of ops, outlines, stops, and filter primitives with their inputs |
| Nesting | 256, drawn within a 2 MiB thread's stack even unoptimised |
| Path segments | 262.144 more than the document has, once references expand, since nested `use` can multiply segments without bound under the element count, and as many measured for bounding boxes. Each command that a shape draws counts, an arc's cubics at a quarter of a turn each: 6 commands for a circle or ellipse, and 10 for a rounded rect, as which parsing counts any rect |
| Entities | Nested at most 8 deep, their expanded text at most the input size. The five predefined entities, character references, and the general entities that a document defines itself apply. Illustrator writes the last for its namespaces. External entities are never fetched |

**One colour.** Most line icons come to a single colour. Such a picture is a
shape and that colour, as a letter is, and `SvgDocument::image` gives it so: its
coverage, one byte a pixel instead of four, with the colour beside it. Any other
picture it gives as `render` does.

| In the picture | One colour |
|---|---|
| Solid fills and strokes of the same colour, `currentColor` among them; semi-transparent ones; a group's opacity; a clip path of one shape | Yes. All but the first only say how much of the colour a pixel holds |
| A second colour, in the area drawn or beside it; a gradient, pattern, or image; a mask, a clip path of several shapes, a filter, or a blend mode | No |

The coverage is the picture's alpha, bit for bit. Drawn in the picture's colour
over an opaque ground it gives the picture to within a step of 255, and drawn in
another colour the picture in that. Only the faintest edge pixels of
semi-transparent shapes may lie further off, up to 7 steps for a bright colour
on black, where the 8 bits of alpha are coarse.

**Shapes.** `SvgDocument::shapes` gives the shapes that a document draws,
instead of a picture, to a caller that strokes and fills them itself, such as
one that keeps the centre lines of icons. The renderer's own walk finds them, in
the order in which they draw. Each has:

- its path of lines and quadratic and cubic curves in its user space, and the
  transform from there to pixels. A stroke under a skew or an uneven scale is
  not the stroke of a transformed path, so the two stay apart. The path has as
  few curves for its arcs as keep the bounds above under that transform. To draw
  the shapes larger later, list them under the larger transform, or accept
  bounds that grow with the scale;
- its fill, as a paint and a fill rule, and its stroke, as a paint and the
  [stroker](#stroker)'s style, whichever it has. A paint is a solid colour or a
  gradient;
- its opacity, which fades fill and stroke as one.

Such a list cannot hold everything. What it lacks it names: `clip-path`, `mask`,
`filter`, `mix-blend-mode`, the `opacity` of a group, the `overflow` of a nested
viewport that clips to it, `pattern`, and `image`. The shapes under such a
property are still listed, as if it were not there. When it names nothing, its
shapes drawn one over another are all that `render` draws. A few pixels may
differ, since the public flattener and stroker take and give points as 32-bit
floats, and the renderer rounds its 64-bit ones only once:

- by 1 step of 255 in coverage. In a pixel that is almost clear that is up to 13
  steps of a colour, which is encoded in sRGB;
- by more in a stroke far from the pixels' origin, since the public stroker's
  transform is 32-bit too. Past 2¹⁶ px it moves by up to 1/256 px, and past
  2²⁰ px by up to 1/16 px.

A standalone document over a limit is rejected at parse. A picture or a list of
shapes over a limit is an error, never a part of one. An SVG-in-OpenType
document's elements and path segments drawn count only as a glyph of it draws,
which may draw 100.000 and 262.144 however many the document has.

### Embedded images

Bitmaps inside fonts (CBDT, sbix) and SVG documents are pixel data, never code.
`src/image/` decodes each under limits for untrusted input, and FæType only
samples the result. Metadata, ICC profiles, and frames after the first have no
effect, as [Codecs](codecs.md) ignores `iCCP`. Decoding base64 takes O(input
bytes).

| Limit | Past it |
|---|---|
| 65.535 pixels a side of an SVG's image, the most that a JPEG's header can hold | The image is skipped, and the rest draws, as for one that fails to decode |
| 4.096 pixels a side of a colour bitmap, as it decodes and once scaled | The image is skipped |
| 3 × 2²⁵ units of reading and decoding work (below) for all the images that one glyph's draw tries (`image::MAX_WORK`). For those of a standalone SVG document, 2²⁹ units and 64 more for each byte of its image files (`image::document_work`) | An image that would pass it is skipped |
| The [paint limit](#limits-of-a-picture) of 64 MiB, for an SVG picture's images, and 16 s² bytes beside it (`paint::image_memory`) | The images take turns (below). Pattern tiles and filtered images, which draw before the picture, cannot: where they pass 56 MiB and 16 s² bytes together, the largest [draw from fewer pixels](#limits-of-a-picture) |
| 56 MiB and 16 s² bytes for one image (`paint::max_image`). Only a rotation, a skew, or a glyph several em wide can show so much of one | It decodes into averages of more pixels |
| 48 blocks coded for every 64 padded pixels, over all scans of a JPEG. That is twice the most that any encoder measured codes ([Codecs](codecs.md)) | The JPEG fails before it decodes, and counts only its reading |

A JPEG codes its pixels in blocks of 8 × 8, grouped into MCUs (minimum coded
units), and may repeat over them in several scans. Its padded pixels are those
of whole MCUs.

**What an SVG picture takes of an image** follows what it draws of it, not the
image's own size (`svg/image.rs`):

- **Reduction.** Where a device pixel holds r of the image's pixels along one of
  its axes, the image decodes into averages of ⌊(r + 1) / 1,5⌋ of them along
  it: exact averages of premultiplied sRGB-encoded pixels for PNG (as the
  bilinear filter that then samples them weighs them), and transform averages
  per component for JPEG when both axes reduce by 2, 4, or 8. So an image drawn
  at more than half its size gives its own pixels, and a smaller one at most
  two along an axis for each device pixel.
- **Part.** Only the pixels that show decode into memory: those inside the
  picture's area, the image's viewport, and a pattern's or filter's part. The
  decoder reads the others and drops them.
- **Reuse.** An image drawn again at the same reduction takes the part that it
  drew the last time when that holds its own. When it does not, it takes the
  whole image, for the next times to find, unless that passes 56 MiB and
  16 s² bytes.
- **Turns.** An image decodes when the first fill that shows it draws, and is
  held for the next. Where the memory does not hold all of them beside the
  layers, not even with the picture drawn in parts, a part draws all of its rows
  at once, and the images decoded first are dropped as the next needs their room
  (`paint::Images`). So an image decodes again only for a fill after others that
  took its room, and for the next part. Each part decodes within a share of the
  decoding work as large as its share of the rows, so that all show the same
  images.

The decoders give an image's rows in order and hold a few at a time
([Codecs](codecs.md#images)). So a photograph of 50 megapixels drawn 400 pixels
wide takes about 1 MB, and any number of photographs side by side fit in the
picture's 16 s² bytes. Of photographs one over another, which each cover a 4:3
picture and draw at just over half their size, where they take the most, six are
held at 1.000 pixels across, two at 2.000, and one at 4.096. More take turns.

The averages come nearer to the exact average of the image over each device
pixel than bilinear samples of its own pixels do. This is the root of the mean
squared error, in steps of 255, over parts of four photographs and textures,
drawn upright and turned by 17°:

| r | Of its own pixels | Of the averages |
|---|---|---|
| 2,3 | 2,5 | 1,7 |
| 3,4 | 3,8 | 1,5 |
| 4,8 | 4,9 | 1,4 |
| 7,2 | 6,0 | 1,5 |

**Reading and decoding work** counts in units (`image::Work`), each before the
work is done, whether the image then decodes or not:

| Counted | Units |
|---|---|
| Each image tried, and each time it decodes again | 256 |
| Each byte of its data | 1 for a PNG, 4 for a JPEG |
| Once its header passes, each pixel, a JPEG's padded pixels | 2 |
| Each byte of a PNG's filtered rows, the pixels as PNG prepares them for compression, and of an interlaced one that is averaged all but the last pass's again | 2 |
| Each deflate block of a PNG with Huffman codes, whose tables take up to 28.000 instructions to build however little it holds | 1.024 |
| Setting up a PNG's conversion by `gAMA` or `cHRM`, whose tables take 68.000 instructions, and 25.000 more for a palette | 1.024 |
| Each block that each of a JPEG's scans codes, counted from its markers | 24 |

Scaling a colour bitmap counts nothing. Its 4.096 pixels a side bound it, before
and after, and a draw scales one at most.

A unit retires at most about 61 instructions in the inputs measured (at
x86-64-v2), but up to 84 in PNGs one pixel wide:

| Input measured | Instructions a unit |
|---|---|
| A 512 × 512 PNG of one-bit literals whose `cHRM` primaries convert through a matrix | 20 |
| A PNG of one pixel with `gAMA` conversion (or a palette through a `cHRM` matrix) | 56 (42) |
| A sequential JPEG of 4 components, each coded 12 times | 9 to 23 |
| A JPEG 1 to 8 pixels wide (512 × 512: up to 11,4) | up to 61 |
| PNG deflate blocks that hold only their tables (8,25 MB: 1,16 × 10⁹ instructions) | 20 |
| An 8-bit RGB PNG one pixel wide, whose rows each cost more than their pixel | 84 |

None of these units count as a picture's pixel operations.

**What fits.** In a glyph an 8-bit PNG with alpha of 3.840 × 2.160 pixels fits
up to about 1,9 bytes a pixel, which a photograph may pass, and none of
4.096 × 4.096 does. A JPEG of 4.096 × 4.096 fits up to 0,7 bytes a pixel. A
standalone document of 537 million units and 64 a byte draws as many photographs
as its 256 MiB hold, such as five of 50 megapixels at 40 MB each:

| Image | Units a pixel, and more for each byte |
|---|---|
| JPEG, 4:2:0, in one scan | 2,6, and 4 |
| JPEG, 4:4:4, in the 10 scans of `cjpeg -progressive` | 7,3, and 4 |
| JPEG, in as many scans as its limits allow | 20, and 4 |
| PNG, 8-bit RGBA | 10, and 1 |
| PNG, 16-bit RGBA, interlaced | 26, and 1 |

So of images that take next to no bytes, it draws a JPEG of up to 200 megapixels,
or an 8-bit PNG of up to 53, once.

A document costs what its images take and what its picture does, each up to its
own limit ([Limits of a picture](#limits-of-a-picture)). The dearest images
measured are those of one PNG, a pixel wide and 60.000 high, drawn at 1.100
sizes: a document of 140 kB takes 4,6 × 10¹⁰ instructions. Each byte of image
data allows up to 5.400 more, so a document of 256 MiB up to 1,1 × 10¹². A
program that draws documents it does not trust can lower that with
`svg::Limits::input`.

## Unicode

`tools/ucd-gen/` generates the tables of `src/unicode/` from the Unicode
Character Database (UCD), pinned at 18.0.0, and the repository holds the
result. Updating the UCD is one change that regenerates the tables and runs
every conformance file.

| Module | Content | Cost |
|---|---|---|
| `props` | The properties of a character, and its class for the passes over a text (below) | O(1) |
| `normalize` | The normalisation forms NFC and NFD, and their compatibility versions NFKC and NFKD, which also replace variants such as full-width letters. Hangul is composed by rule (below) | O(n) |
| `case` | Full case mapping and folding, with the special casing of Turkic languages and Lithuanian when a language is given | O(n) |
| `segment` | Grapheme clusters (UAX #29, extended), words, and sentences, and line-break opportunities (UAX #14, tailored as below), by automata (below) | O(n) |
| `complex` | The words of Thai, Lao, Khmer, and Myanmar text (below) | O(n) |
| `bidi` | UAX #9: paragraph levels, isolates, bracket pairs, and line reordering (L1–L4), in one pass (below) | O(n) per paragraph. Bracket pairing keeps a 63-entry stack |

**Properties.** Characters with the same values share a record of them:

- General category, script, and script extensions
- `Bidi_Mirroring_Glyph`, for a bracket also the one it pairs with
- Joining type and group
- The classes for line and grapheme breaks
- `Default_Ignorable_Code_Point`, East Asian width, emoji properties, and
  vertical orientation
- Indic positional category
- Canonical combining class, and whether a character has case

**Classes.** A class is a byte that says all that segmentation and bidi ask about
a character. There are 247. What one of the passes takes each for is a table of
256 bytes: the column of its automaton, the bidi class, or the kind of bracket.

One trie of three stages leads to a character's `Place`, which gives its class and
its record. The stages part the code points where UTF-8 does, so
`Place::read` takes the bytes of a text as they are, and a character of up to three
bytes skips the first stage. The trie takes 110 KiB.

A pass over a text of your own can read each character's place once and give its
class to several rules at a time, as `segment::flags` does for grapheme clusters
and lines:

- `Automaton::step` takes the `Cell` of one kind of boundary from character to
  character, from `Automaton::start` on, and `Cell::answers` says what lies before
  each.
- `Class::bidi` and `Class::bracket` give what UAX #9 asks.
- `Class` is its number, by which you can keep a table of your own. The numbers
  change with each version of Unicode, so make the table while the program runs.

**Normalisation.** Most characters stay as they are in a form. Two kinds may
not: those that the form replaces, and those that may join the one before them,
as marks do. For each form, the generator writes the set of these characters. A
pass over the text visits only them (`scan::Scan`):

1. `pairs::find` tells which of the next 16 bytes may start one, from bits 3 to
   5 of the second byte and of the third. The scripts of India and South-East Asia
   share the first bytes E0 and E1, so for these it tells the groups of 8 characters
   apart.
2. A word of 64 bits for each block of 64 characters tells whether it is one.

The result is made only once something changes, and the text between changes is
copied as bytes (`scan::Edit`). A text already in the form is returned as it is,
without memory of its own. `is_normalized` stops at the first change. The tables
take 97 kB.

**Case mapping.** Of the characters past ASCII a pass visits only those that the
mapping changes, by the same kind of set. ASCII changes its case while the text
between them is copied. The same pass also stops at the letter of each word that
becomes a title, and at the I and J of ASCII for the languages that map them in
their own way. A text that does not change is returned as it is. The tables take
21 kB.

**Boundary rules.** `tools/ucd-gen/src/segment.rs` holds the rules of UAX #14
and UAX #29 in the annexes' own notation. The generator compiles each set to an
automaton, a table with a row for each state and a column for the characters that
no rule of the set tells apart. A cell is the next state, whether
there is a boundary before the character, and whether it is a mark on the one
before it. Where a rule also reads what follows a boundary, the cell of a later
character decides it, so a text is read once, in order, and nothing is kept but
the cell and the last place that waits.

The automata share one table of 32 KiB, with room for 256 states, of which they have
171. So a cell gives the place of the next row as it is, and no step needs a check that
it lies in the table.

**Line-break tailoring.** The opportunities are those of CSS
`line-break: normal`, with one rule for Thai and Lao repetition signs:

- Class CJ (small kana) breaks as class NS, which allows no break before it.
- No break falls before PO or after PR, the classes of signs such as % and $,
  when their East_Asian_Width is A, F, or W.
- In Chinese or Japanese text a break may fall before U+301C and U+30A0.
- No break falls across spaces between a Thai or Lao letter and U+0E46 or U+0EC6
  (W3C Thai layout gap, issue 45).

**Bidirectional text.** `bidi::Paragraph` holds the runs of one level, each by the
byte where it ends, and none where all characters are at the paragraph's level. A
paragraph at level 0 without characters written right to left, Arabic numbers, and
explicit formatting is found by the same kind of set as in normalisation, and is
not resolved.

Else one pass resolves it. For each isolating run sequence it keeps what the text
so far says to the rest: the last type, the last strong one, and where the
characters start that wait for what follows. When it is known, they get their level
at once. What follows is read ahead in two places: from an opening bracket to the one
that closes it, and to the end of an isolate that takes its direction from its first
strong character (FSI) or lies between brackets. What an isolate holds is noted for
those in it too, so none is read ahead twice. `line_runs` gives a line's runs after
L1, and `visual_runs` puts them in visual order by the reversals of L2, one for
each level.

**Words without spaces.** Thai, Lao, Khmer, Myanmar, Chinese, and Japanese
text writes its words without spaces, and the annexes leave it to the program
to find them. For Thai, Lao, Khmer, and Myanmar, both line break opportunities
and word selection (`segment::words`) come from one reading of the text; for
Chinese and Japanese, only `segment::words` uses learnt word starts while
`line_breaks` follows UAX #14:

1. The spelling cuts a run of letters into units, the places where a word can
   start: in Thai, Lao, Khmer, and Myanmar a vowel stays with its consonant, a
   stacked or silenced letter with the one before it, and the sign that repeats
   a word with that word; in Chinese and Japanese each Han, hiragana, or
   katakana character (with any combining mark or variation selector on it) is
   one unit.
2. Each unit, alone, with the one before it, and with the two before it, names
   a row of a table by a hash. The row holds four weights, which say how much
   speaks for a word's start two units before, one before, at, and after the
   unit.
3. A word starts where the twelve weights of a place sum to more than the
   script's bound. Lao has a lower bound for lines than for words, since its
   authors mark places for lines between the parts of a compound too.

Thai, Lao, Khmer, and Myanmar share one table (`words.bin`) of 2^18 rows of
4 weights of 4 bits (512 KiB); Chinese and Japanese share a second table
(`words_cj.bin`) of 2^19 rows in the same layout (1 MiB). There is no list of
words at run time, so an unknown word is judged by its spelling and its
neighbours as a known one is. `segment::words` and `line_breaks` need no heap
for them: the annexes' automaton stops at a run, which is then read for its
words, and goes on after it with the run's last base character and any trailing
mark, all that the rules need of it.

`tools/ucd-gen/` learns the weights by logistic regression from sentences whose
words people marked, from texts whose authors typed zero width spaces between
words, from text put together from counts of which word follows which, and for
Chinese and Japanese from Voice of America news and ALT parallel sentences
labelled by ICU's `cjdict`, a weighted walk over its Han words, and the
hand-marked KNBC and TALPCo Japanese corpora ([Test data](testing.md#test-data)).
In the Thai text, a compound of common words is parted the more often the fewer
lists of words hold it. The generator sums the weights as rounded for each
table, so what it learns allows for the rounding and for rows that two hashes
share.

## API

| Type | Role |
|---|---|
| `FontCollection` | Discovery's results and the loaded faces. `match_face`, `fallback`, and `fallback_chain`, the faces that fallback tries in order. `Send + Sync`, so a caller's thread can build it |
| `Face` | A parsed face, and whether it [needs its bytecode](#fonts-that-need-their-bytecode) |
| `FaceInstance` | A face at variation coordinates: metrics, coverage, outlines, rasters, and the grid-fitting analysis |
| `FaceInstance::math(size)` | The [`MATH`](#math-table) view, with `stretch` |
| `FaceInstance::base(size)`, `baselines(script, size)` | The [`BASE`](#base-baselines) view. A script's baselines for horizontal text, and the one it aligns by |
| `Style`, `StyleSpan` | A span's faces and size (`Style::new`), features, [letter spacing](#step-2-shape), language, colour, decoration (underline, overline, line-through), and the [inline box](#step-2-shape) that U+FFFC stands for in it. The faces are `Faces::Chain`, a fallback chain of face instances, or `Faces::Families`, a collection's family list with a weight, width, slope, and variations |
| `convert(data, to) -> Converted` | A font file [with the other kind of outlines](#conversion), and what it lost (`Loss`) |
| `shape(instance, run, features) -> ShapedRun` | [Shaping](#shaping) a run: glyph IDs, advances and offsets in font units, clusters as byte offsets from the run's start, and where a line can break. `ShapeCache::shape` is the cached form, and `ShapeCache::has_vertical_form` says whether a character may stand upright |
| `ParagraphLayout::new(cache, text, spans, style)` | A text of one or more paragraphs laid out through your `ShapeCache` (below), by a `ParagraphStyle`: its writing mode and direction, the width and number of its lines, their alignment and [height](#step-4-reorder-and-align), and the [indent](#step-3-break-lines) of the first |
| `GlyphCache` | The [atlas](#atlas) (below) |
| `raster::Figure` | What fills a glyph (`Scratch::figure`, after `FaceInstance::raster`) or a path under a fill rule (`Path::figure`): its `raster()`, and its `shape()`, the polylines from that raster's corner |
| `raster::cells::Rasterizer` | [Cells](#cells): `fill` draws a figure into your R8 buffer on the CPU. `Scratch::fill` does so for the last glyph |
| `RasterBatch` | The jobs of the GPU executor: `push` adds a figure's, unless it is [supersampled](#overlapping-contours), and `push_strip` a strip's |
| `strips::Tiling` | A figure's [sparse strips](#sparse-strips) and spans (`build`), unless it is supersampled |
| `stroke(path, style, transform, tolerance) -> (Path, u64)` | The [stroker](#stroker). `Stroked` is a centre line and its style, as an atlas key holds them |
| `raster::gpu::{Kernel, Push, plan, coverage}` | The [GPU executor](#gpu-executor)'s SPIR-V modules and push constants, and each sequence's clear, dispatches, and copies |
| `shared::SharedCache` | The [shared cache](#shared-cache): `open(dir)`, `begin_frame(now)`, `find(file, key)` and `insert` on atlas glyph keys, `publish`, and `close` |
| `SvgDocument::parse(bytes, limits)`, `size()`, `render(transform, area)`, `image(transform, area)`, `shapes(transform)` | [SVG](#svg) into an RGBA picture through the paint pipeline, into what an atlas keeps of it, or into its shapes |

`ParagraphLayout` gives:

- its `lines()`, or those from a height down (`lines_from(y)`), with their
  metrics and baseline table (`Line::baselines`), and their number
  (`line_count()`);
- each line's glyph runs (`Line::runs`), with their style, whose `glyphs()`
  places each glyph as it is read, and whose `x()` and `width()` say where to
  draw a decoration;
- the place of each of its boxes (`Line::boxes`);
- `to_page` and `from_page`, which turn a place of [vertical text](#vertical-text)
  onto the page and back;
- `edit(cache, range, text, spans)`, which replaces a range of the text, lays
  out only the [paragraphs it touches](#paragraphs-and-edits), and returns the
  heights to draw again;
- `hit_test` and `caret`;
- whether `max_lines` cut the text (`truncated`), with the ellipsis on the last
  line when it did;
- `rebreak(cache, max_width, max_lines, align)`, which breaks the shaped items
  again.

`GlyphCache` manages the entry keys, packing, eviction, and the pages that a
frame clears:

- `glyph(instance, glyph, style, scratch, hold)` draws a glyph in its face's
  order of preference, and `outline` draws the outline that it reports. Each
  says what the caller fills with the scratch's figure, uploads, or draws
  without an entry (`Drawn`). The caller batches the misses. `hold` is asked
  whether a page holds the [rows](#atlas) that a new entry needs.
- `mark`, `lease`, and `renew` let a caller draw a line again from the slots it
  has, without a look-up for each letter.
- `find_image` and `insert_image` keep images beside the pages by key, within a
  budget.

## Failure modes

What FæType does when it cannot draw something as asked:

| Failure | Behaviour |
|---|---|
| Malformed font or required table | The face is rejected, and logged once per file |
| A required table that a broken subset still leaves readable | It is read as follows. A `loca` too short for `maxp`'s glyphs: the face has as many as it holds. A `loca` that ends a glyph before its start or past `glyf`: the glyph's data goes on to the end of `glyf`. An `indexToLocFormat` other than 0 and 1: 1. An FDSelect that names a font past FDArray: the last. A glyph outside FDSelect's ranges: the nearest range's font. A byte that CFF reserves in a DICT: skipped |
| A font that [needs its bytecode](#fonts-that-need-their-bytecode) | Discovery leaves it out. Opened by its path, it draws its strokes where its records place them |
| Malformed optional table (colour, `MATH`, `BASE`, variations, vertical metrics) | The table is ignored for the face |
| A font with every required table but no outlines, bitmaps or colour pictures | Discovery passes over the face. Opened by its path, it draws nothing, which `Face::can_draw` tells in advance |
| Malformed `CFF ` or `CFF2` in a font with every required table | The face has no outlines, which is logged once, so the row above holds for it if it has no pictures either. Where only the Private DICT of one font within the table can't be read, only that font's glyphs draw as `.notdef`, and discovery passes over the face if the table has no other font |
| Damage in `GSUB`, `GPOS`, `GDEF`, `kern` or `morx` | What can't be read whole [is not there](shaping/shaping.md#what-is-not-there), and nothing beside it changes |
| Stem hints dropped by validation | The glyph is fitted by outline analysis, or not fitted |
| A run's [limit](shaping/shaping.md#limits) of glyphs or work reached | No further lookup applies, and each glyph stays as the lookups so far left it |
| A character that no face has | `.notdef` of the primary face |
| A face whose `hhea`, or whichever table gives its metrics, has 0 for both ascender and descender | It takes `OS/2`'s typographic ones, or its Windows ones where those are 0 too. Without either, its lines have no height |
| A family-list style whose collection has no face that loads, so no primary face | Its text lays out without glyphs, advance, or line height. Lines, cursors, carets, and breaking again work, and nothing is drawn |
| An outline, its flattening, or its fill over a limit (below) | `.notdef` of its face, logged once per face, or nothing when `.notdef` is itself over a limit. The [atlas](#atlas) remembers which. `FaceInstance::polygons` returns the error and leaves its polygons as they were |
| A glyph whose raster passes 2²⁰ px a side | Nothing |
| COLR or SVG over limits | Monochrome coverage: the outline, or the EBDT bitmap that replaces it at a strike's size. One log line names the glyph each time its picture is abandoned, which the [atlas](#atlas) then remembers |
| Stroke past its limits (2¹⁹ vertices, 2²¹ points, 2²¹ steps along its dashes), or a stroke's or path's fill past 4 times the [fill-work limit](#fill-work) of the size it draws at | An empty outline |
| Atlas full of glyphs used this frame | The remaining coverage glyphs draw through sparse strips each frame. The remaining colour glyphs and EBDT bitmaps draw as images kept beside the pages within their budget, and anew each frame only where the budget has no room for them. The next frame clears a page as it starts; where that is not enough, frames do so ever more rarely until what is shown changes |
| Corrupt file in discovery's cache | Discarded and made again |
| Malformed or mismatched shared-cache strike | Ignored. The glyph is rasterised privately |
| Standard error closed or broken, or its disk full | The log line is dropped |

The limits on an outline glyph are:

- composite depth, visits, points, decoder work, and charstring operations
  ([Outlines and variations](#outlines-and-variations));
- a flattening of 2²¹ points (`MAX_FLATTENED`), and in a raster a 16th of its
  size's glyph limit (`face::max_flattened`). The heaviest glyph of the
  test data's real fonts samples 65.101 points at 4.096 px per em, and 970.705
  at 2²⁰ px, where its raster spans 648.561 px;
- its size's [fill-work limit](#fill-work).

## Budgets

A budget is the most instructions that an operation may retire, at P99: 99 of
100 samples take no more. Every row of the table at the end of this section is
measured, shaping Devanagari and Arabic apart. That makes 27 measurements per
CPU level on x86-64. On AArch64 these have none: shaping and its cache, a
keystroke, a Latin, an overlapping, and a CJK glyph, the union, the stroked
icon, the sparse-strip fill, the GPU's CPU-side work, the emoji, and the label in
a generic family. Each is within its ceiling, but for a face's first two runs in Arabic.

**CPU levels.** A CPU level is the set of instructions that a build may use:

| CPU level | Build | Kernels |
|---|---|---|
| `x86-64-v2` | The workspace's x86-64 builds, by `.cargo/config.toml` | SSE4.2 |
| `x86-64-v3` | `RUSTFLAGS="-C target-cpu=x86-64-v3"` | AVX2 |
| `armv8-a` | The plain AArch64 build | NEON |
| `armv8.2-a` | `RUSTFLAGS="-C target-feature=+dotprod,+fp16"` | NEON |

**Ceilings.** The table sets the ceilings, and `tests/budgets/main.rs` repeats
them to check each run. The Ceiling column binds `x86-64-v3` and `armv8.2-a`, and
the next column `x86-64-v2` and `armv8-a`. A row without a value there has its
Ceiling at every CPU level.

- Where FreeType, HarfBuzz, or cairo does the same work, the ceiling is what the
  best one measured spends on the same glyphs at the same P99, rounded up.
  FæType must match or beat it.
- Where none does, the ceiling is the operation's measured minimum work with a
  margin, or what the operation saves.

**How a row is measured.** `tests/budgets/` runs each row's operation in a
release build on the test data's fonts, and the stroke row on an icon it draws.

- Each sample comes after runs that warm what the operation keeps between
  calls, but for a face's first two runs and the cold scan. It counts the
  user-space instructions that the measuring thread retires, through Linux's
  `perf_event_open`.
- A row's result is the nearest-rank P99 of its samples, in the row's unit.
- The suite measures the CPU level that its build targets. Before any row it
  makes the cells and the paint pipeline use that level (`simd::Kernel::choose`),
  whatever wider one the measuring CPU could run.
- The release profile compiles the crate as one codegen unit. With the default
  16, an edit elsewhere in the crate moves a row's count by up to 16 %.

**What the counts depend on.** They hold only for the Rust toolchain and C
library that `tests/data/budgets.txt` names. The C library is the measuring
system's own build:

| Architecture | Measured on |
|---|---|
| x86-64 | CachyOS's glibc 2.44 for x86-64-v4. Its string, memory, allocation, and maths functions run the same AVX-512 code at both CPU levels, as Rust's precompiled standard library runs its x86-64 baseline code |
| AArch64 | Debian 13's glibc 2.41, on the Cortex-A76 cores of an RK3588S |

**The budget file.** `tests/data/budgets.txt` holds each row's result per CPU
level. It also holds the CPU features outside the level by which a generic
glibc picks its string and memory code, and binds only runs with the same
features. They are AVX-512 vectors and ERMS (fast `rep movsb`) on x86-64, and
SVE (scalable vectors) on AArch64. On AArch64, glibc 2.41 also picks by MOPS
(memory-copy instructions), MTE (memory tagging), the `DC ZVA` block size, and
the CPU model, which neither the file nor a run records.

| A row's result | Outcome |
|---|---|
| Passes its file value by more than 2 % or 5 instructions of its unit, whichever is more | The run fails |
| Passes its ceiling for the CPU level | The run fails, unless the file marks the row `over` at that level. That is a known excess, which each run reports and still checks against its file value |
| Is more than 5 % below its file value | It is reported, for the file to be lowered |

The file holds the highest of a row's runs, so 2 % is well over what a row of a
thousand instructions or more moves past it. Between runs of one build the label
in a generic family moves by 2,2 %, shaping by up to 2,4 % across 60 fresh faces,
as the tables of what a face has learnt take random seeds, and any other row by
0,8 % at most. 5 instructions are over the most that a smaller row moves between
builds that change little or none of its code (3, the re-break).

**What the rows count beyond their names:**

| Row | Counts |
|---|---|
| Shape | A whole sentence as one run, per glyph shaped, in a face that has shaped it twice before. After its second run a face keeps [all that it learns](#what-a-face-keeps) of a sentence |
| Shape, a face's first two runs | All that the rows above leave out: each of their sentences shaped twice in a face just opened, both runs together. The first makes the recipe, and the second learns. Opening the face isn't counted. The ceilings are what HarfBuzz 15.2.0, as CachyOS builds it, spends on the same two runs: 676.151 instructions in Latin, 1.320.553 in Devanagari, and 365.657 in Arabic |
| Shaping cache hit | The hit, less one instruction per 8 bytes of the run and its context |
| Light grid fitting | The fitted load less the plain load of the same glyph |
| Paragraph re-break | A laid-out paragraph broken again at each of eight widths in turn, per grapheme cluster of the paragraph |
| Keystroke | A letter put after each character in turn of the middle one of 200 Latin paragraphs, per grapheme cluster of that paragraph: its preparation, a shaping cache miss, and its lines |
| Atlas hit | The finds of one drawn sentence, per glyph |
| Line drawn again under its lease | The renewals of the leases of 48 lines, per line, whose slots lie in two pages |
| CPU rasterisation | From glyph ID to coverage: the outline load, flattening, union of overlapping contours, clearing the image, and the [cells](#cells)' fill. A stroked icon counts from its centre line |
| Sparse strips | From glyph ID to the words that the GPU reads: the outline load, flattening, strips, and batch |
| GPU rasterisation, CPU-side work | A frame of one sentence's distinct glyphs, per glyph: their flattening and jobs, the batch's words, each sequence's dispatch plan with its push constants, and each job's copy region (`raster::gpu`) |
| Cold discovery scan | A scan without an index cache, and writing it, per face recorded. It sees the 852 font files (842 faces) that `tests/data/budgets-fonts.txt` lists, through a tree of links to them alone. They are fetched at pinned commits, and none is derived |
| Start that asks what an earlier one asked | A scan of the same files whose cache holds, and the faces that `sans-serif` tries, opened. As none of the files is under `/usr/share`, each is compared with its stamp |
| Start that asks something new | The same at a size that no start asked for, for which the index and the configuration are read |
| Start that looks at everything (index valid) | The first again without its basis, while every file and directory is unchanged |
| Label in a generic family | A paragraph layout of "Open file" in `sans-serif`, whose alias names four of those files' families, after a first one, through one shaping cache |

The Measured columns give each row's P99 in `tests/data/budgets.txt` as a
multiple of its ceiling at that CPU level:

| Operation | Ceiling | `x86-64-v2`, `armv8-a` | Measured, `x86-64-v3` | Measured, `x86-64-v2` | Measured, `armv8.2-a` | Measured, `armv8-a` |
|---|---|---|---|---|---|---|
| Shape, Latin with kerning and ligatures | 1.500 per glyph | — | within (0,2 ×) | within (0,2 ×) | not measured | not measured |
| Shape, Devanagari or Arabic | 6.000 per glyph | — | Devanagari within (0,06 ×); Arabic within (0,06 ×) | Devanagari within (0,06 ×); Arabic within (0,06 ×) | not measured | not measured |
| Shape, a face's first two runs, Latin | 680.000 per sentence | — | within (0,8 ×) | within (0,8 ×) | not measured | not measured |
| Shape, a face's first two runs, Devanagari | 1.330.000 per sentence | — | within (0,92 ×) | within (0,93 ×) | not measured | not measured |
| Shape, a face's first two runs, Arabic | 370.000 per sentence | — | over (1,6 ×) | over (1,7 ×) | not measured | not measured |
| Shaping cache hit | 300 per run + 1 per 8 bytes of text compared | — | within (0,95 ×) | within (0,95 ×) | not measured | not measured |
| Outline load, `glyf`, 40 points | 3.000 | — | within (0,6 ×) | within (0,7 ×) | within (0,9 ×) | within (0,9 ×) |
| Outline load, CFF2 with variations | 47.000 | — | within (0,5 ×) | within (0,5 ×) | within (0,5 ×) | within (0,5 ×) |
| Light grid fitting, 16 ppem | 20.000 per glyph | — | within (0,7 ×) | within (0,7 ×) | within (0,9 ×) | within (0,9 ×) |
| Paragraph re-break, cached runs | 200 per cluster | — | within (0,6 ×) | within (0,6 ×) | within (0,7 ×) | within (0,7 ×) |
| Typing a letter into a long Latin text | 2.500 per cluster of its paragraph | — | within (0,5 ×) | within (0,5 ×) | not measured | not measured |
| Atlas hit (`GlyphCache::find`) | 120 per glyph | — | within (0,8 ×) | within (0,8 ×) | within (0,8 ×) | within (0,8 ×) |
| Line drawn again under its lease (`GlyphCache::renew`) | 60 per line | — | within (0,6 ×) | within (0,6 ×) | not measured | not measured |
| Shared-cache hit, lookup and copy out of the mapping, 16 px glyph | 900 | — | within (0,5 ×) | within (0,5 ×) | within (0,4 ×) | within (0,4 ×) |
| CPU rasterisation, 16 px Latin glyph, greyscale | 48.000 | 55.000 | within (0,7 ×) | within (0,6 ×) | not measured | not measured |
| CPU rasterisation, 16 px glyph of contours that may overlap, greyscale | 110.000 | 140.000 | within (0,4 ×) | within (0,3 ×) | not measured | not measured |
| CPU rasterisation, 16 px glyph of a variable CJK font, greyscale | Its budget file only | — | No ceiling | No ceiling | Not measured | Not measured |
| Union of contours, 16 px glyph, 120 segments, 3 contours | 84.000 | — | within (0,7 ×) | within (0,7 ×) | not measured | not measured |
| Stroke and rasterise a 24 px centre-line icon | 190.000 | 200.000 | within (0,4 ×) | within (0,4 ×) | not measured | not measured |
| Sparse strips of a 512 px glyph: tiling and batching | 200.000 | — | within (0,8 ×) | within (0,8 ×) | not measured | not measured |
| GPU rasterisation, CPU-side work: flattening and batching, without the outline load and the union | 4.000 per glyph | — | within (0,7 ×) | within (0,8 ×) | not measured | not measured |
| Paint pipeline picture, 20 px COLRv1 emoji | Its budget file only | — | No ceiling | No ceiling | No ceiling | No ceiling |
| `MATH` constant or kern lookup | 200 | — | within (0,8 ×) | within (0,9 ×) | within (0,9 ×) | within (0,9 ×) |
| `stretch` to a 10-repetition assembly | 3.000 | — | within (0,4 ×) | within (0,4 ×) | within (0,5 ×) | within (0,5 ×) |
| Cold discovery scan | 120.000 per face | — | within (0,7 ×) | within (0,7 ×) | within (0,8 ×) | within (0,8 ×) |
| Start that asks what an earlier one asked | 750.000 | — | within (0,9 ×) | within (0,9 ×) | not measured | not measured |
| Start that asks something new | 3 × 10⁶ | — | within (0,9 ×) | within (0,9 ×) | not measured | not measured |
| Start that looks at everything (index valid) | 3 × 10⁶ | — | within (0,9 ×) | within (0,95 ×) | not measured | not measured |
| Label in a generic family, 9 characters, laid out again | Its budget file only | — | No ceiling | No ceiling | Not measured | Not measured |

## Tests

This section says what the tests check. [Testing](testing.md) lists the suites
and how to run them. The fonts, documents, and expected results of other
projects serve as data only.

### Shaping

Every line of HarfBuzz's shaping test data and of `tests/data/shaping/` must
give the glyphs, clusters, advances, offsets, and unsafe-to-break flags that it
expects ([how the cases are made](testing.md#the-shapers-cases)). Each run is
also cut before every cluster without the flag, and the pieces must give the
same glyphs.

These lines are not run. `tests/shaping/` lists them with their reasons:

| Lines | Why not |
|---|---|
| `kerx`, `trak`, `mort`, and format 1 of `kern` | FæType does not read [these tables](#tables) |
| CoreText, DirectWrite, Uniscribe, Graphite, kbts, macOS's fonts, and HarfBuzz's shaper without tables | They test another shaper |
| Zawgyi, Arabic presentation forms, and lookups that `FeatureVariations` 1.1 varies | FæType [leaves them out](shaping/shaping.md#what-fætype-leaves-out) |
| Cluster levels other than 0, synthetic slant and bold, and a glyph for variation sequences that the font lacks | They are options of HarfBuzz's program |
| Resource-fork fonts, and faces without `head`, `hhea`, or `hmtx` | FæType does not open them |
| Single lines | Their expected output is rounded at the scaled size, or FæType [differs](shaping/shaping.md#where-fætype-differs) |

A line with a ligature that stands whole in a damaged table must give the ligature,
by FæType's own [rule](shaping/shaping.md#what-is-not-there).

Of a line on a colour face the extents are not compared: HarfBuzz gives the
bounds of a glyph's bitmap or picture, and FæType its outline's.

### Outlines, fitting, and rasterisation

- **Outlines and variations against a reference:** every glyph of HarfBuzz's
  API test fonts and of the test fonts in `tests/fonts/`, at the default
  location, each named instance, and each axis's extremes, against HarfBuzz's
  drawing of it, segment by segment, with its advance and vertical origin. Where
  FæType departs from HarfBuzz, the test lists each such glyph with its reason.
  KaTeX's WOFF and WOFF2 fonts decode to exactly the glyphs, advances, and
  character mapping of their TTF builds. The `CFF ` table of every OTF, opened
  alone, gives the glyphs, names, codes, and CIDs of the whole font, and its
  advances and units per em but for the fonts made for tests whose `hmtx` or
  `head` contradicts their charstrings, which the test lists.
- **Font files:** every test font compressed to WOFF and WOFF2 and unpacked has
  the same tables, and where WOFF2 rebuilds `glyf`, the same glyphs and
  outlines.
- **Conversion:** every font of the test data goes to the other kind of
  outlines and back. Each time its glyphs keep their advances, vertical origins,
  and names, lines of text in six scripts shape alike, the tables that say
  nothing about outlines keep their bytes, and no pixel at 16, 64, and 256 px
  changes by more than edges that move by a thousandth of an em change it.
- **Accuracy:** letters unfitted and grid-fitted, the shapes of emoji pictures,
  and icons filled and stroked, from 8 to 288 px, against the exact area that
  their curves fill of each pixel. The mean, the 99th percentile, and the
  largest error of each face and size stay at or below the recorded ones
  ([Testing](testing.md#accuracy)).
- **Golden coverage:** every glyph of a corpus at three sizes, unfitted,
  grid-fitted, and in colour, against recorded hashes of its pixels. The corpus
  is pinned by revision. It holds a font of every script that Noto covers,
  TrueType, CFF, and CFF2 outlines, variable faces at three locations, and
  colour glyphs in COLRv1, CBDT, and SVG form
  ([Testing](testing.md#golden-coverage)). The repository keeps the hashes, and
  no picture of a font. GPU coverage matches the CPU's bit for bit, including at
  the coordinate extremes.
- **Instructions:** each TrueType face of that corpus that has `fpgm`, `prep`,
  `cvt `, `cvar`, or glyph instructions, a composite's among them, draws every
  glyph the same without them.
- **SIMD:** each compile-time helper gives its scalar form's result bit for bit
  on random and extreme input, on x86-64 and AArch64.
- **Cells:** at every CPU level that the test machine supports, they draw each
  glyph of the corpus as the *reference* does, steps 3 and 4 in plain code of
  64-bit integers. So they do random polylines, any part of whose raster is the
  same part of the whole, and lines from end to end of the coordinates. Each
  cell of a random line is the reference's too. Drawn four times as large,
  random polygons average what the reference gives at that size. Every printable
  ASCII glyph of the bundled faces, at 300 to 600 px, comes out of its strips as
  out of its cells, on x86-64 and on an Arm Cortex-A76 core of an RK3588S chip.
- **Validation:** fonts with out-of-range counts, coordinates, deltas, stem
  hints, and blue values load with the clamping rules applied.
- **Rasterisation reference:** an `f64` computation of the exact filled area
  per pixel from the same flattened segments, by horizontal strips at every row
  boundary, end point, and intersection, O(s² + strips × s) for s segments. It
  runs on random sets of overlapping contours and on every glyph of the corpus,
  a variable face's at its default location, each axis's extremes, each named
  instance, and 16 places inside its design space.

  | Outlines | Match the reference within |
  |---|---|
  | Whose windings are 0 and one of ±1 | 1/255 per pixel |
  | Supersampled, where no cell is crossed by two contours' edges | 1/255 |
  | Supersampled, elsewhere | 1/255 plus 1/16 for each such cell |

- **Union:** beside every height where a point of either lies, and halfway
  between two, the winding of the union's lines is 1 where the outline fills,
  and 0 elsewhere, but for half a unit beside each segment. This holds for
  random outlines on grids of a few steps, which share points, segments, and
  lines, for some at the ends of the 24.8 range, and for every glyph of the
  variable fonts in the corpus at every named instance. An outline whose
  windings are 0 and one of ±1 comes back as it is. Nested contours take linear
  work, chains that start right of 16.000 others pass few of them, and an
  outline of too many crossings stops soon after its limit.
- **Sparse strips:** strips match the atlas path bit for bit on shapes with
  filled interiors between edge tiles, such as a ring and a bowl. Every
  printable ASCII glyph of Comic Mono and Comic Neue, Regular and Bold, at 300
  to 600 px per em, on and off the pixel grid, put together of its strips and
  spans, equals its whole raster.
- **Variations:** each named instance of Source Sans 3's variable font, in
  TrueType and in CFF2 outlines, against the static font that its makers build
  of that weight, at 48 px. The static fonts round each point to a whole unit
  and cut curves anew, so a pixel may differ by as much as moving an edge by 3
  units, 1/1.000 em each, changes it: 36 of 255 steps. Advances may differ by a
  unit. The test lists the characters that it leaves out, 2 of 1.614 in the
  TrueType outlines and 104 in the CFF2 ones, whose points the variable font
  itself puts elsewhere.
- **GPU executor:** both kernels pass `spirv-val --target-env vulkan1.2`. An
  interpreter of the emitted SPIR-V, built for the tests, runs each sequence's
  plan and fails on races, out-of-bounds accesses, and operations that Vulkan
  leaves undefined or poison. It matches the reference's cells and coverage bit
  for bit on the raster tests' shapes, strips, random overlapping contours, a
  two-sequence batch, and real glyphs. Opt-in device tests
  ([Testing](testing.md#run-the-gpu-kernels-on-a-device)) record the same plans
  on a real GPU's compute-only queue, each batch only after the interpreter has
  run it to its end without an out-of-bounds access, and compare the same cells
  and coverage bit for bit, matching on an AMD Radeon RX 9070 XT (RADV GFX1201, Mesa 26.3.3).

### Stroker

- A reference draws a stroke as SVG 2 defines it: the union of the pen's line
  across the path at each of thousands of points, with its joins and caps. It
  adds the stroker's two rules that SVG 2 does not have, the disc at a cusp and
  the one dash across a closed subpath's start. It shares nothing with the
  stroker but the style. Every cap and join, whole and dashed, thin and thicker
  than the curves are tight, lies within the tolerance of it both ways. So do
  cusps, near-cusps, dashes of tight curves, curves that end in sharp joins, and
  transformed strokes.
- Each pixel of 100 random strokes, and [on request](testing.md#unit-tests) of
  3.000, is covered within an 8th of what the reference covers, and no pixel is
  wound both ways round.
- Dashed paths of 20.480 cubics 10 px long that turn back twice each, and of
  65.783 waves 5 px long, as a map may hold in one coastline, are drawn.
- A straight stroke covers each pixel within 1/255 of its rectangle's part of
  it.
- A stroked circle under scale (8, 1), (1, 8), and a shear deviates from the
  exact transformed offset curve by at most the tolerance in device space.
- Every icon of Lucide is stroked at 16, 20, 24, 32, 40, and 48 logical px and
  at scales 1, 1,5, and 2, with strokes of 1, 2, 2,5, and 3 px, once of the
  icon's grid of 24 px and once of the screen. The outline fills each pixel
  within a 10th of what a round pen sweeps over. The picture that `svg` draws
  of the icon's document is within an 8th.
- Dash ends along spirals and along waves of parabolas and of cubics with
  inflections, over four turns, lie within the tolerance of the cut at their
  exact length along the curve.

### Math and baselines

- **Math:** STIX Two Math, Latin Modern Math, and HarfBuzz's MATH test fonts,
  the variable one at fontTools' instances, against fontTools' reading of them.
  It covers every constant, each glyph's italic correction, top accent
  attachment, extended shape, kern lists, and constructions, and each hinting
  device table at the sizes it covers.
- **`stretch`:** the variant chosen, the repetitions, each glyph's offset, and
  the length, for parentheses, brackets, braces, radicals, and arrows at 20
  target sizes, against assemblies built part by part from the font data.
- **Baselines:** every `BASE` table of HarfBuzz's test fonts, at the default
  location, each named instance, and each axis's extremes. Among the fonts are
  subsets of Noto Sans CJK, variable in CFF2 and TrueType outlines, Noto Serif
  HK, and Source Sans Pro. Every baseline's coordinate or absence and the
  extents per language are compared with HarfBuzz's
  `hb_ot_layout_get_baseline` and `hb_ot_layout_get_font_extents`, and the tag
  and script lists with the reference tool's own reading of the table's bytes.

### Layout and Unicode

- **Layout:**
  - the conformance files of UAX #9, #14, and #29;
  - random edits, each of which leaves the layout that its text has when new;
  - the examples of CSS Text 4 for letter spacing, and random texts whose
    spaced letters must lie where wider ones do;
  - boxes between letters: their breaks, order, places, and the height of their
    lines;
  - indents of random texts, which must lie as they do after a box of that width;
  - white space before hidden characters at line ends, which hangs as without
    them;
  - line heights, larger and smaller than the text, over mixed sizes and faces,
    and with fallback faces that fit them and that do not;
  - fallback across mixed scripts;
  - Latin, Han, and Devanagari runs that share a line by their baselines, in
    fonts with and without `BASE`, at one size and two;
  - every fully-qualified sequence of UTS #51's `emoji-test.txt`, up to the
    emoji version that each face supports. It selects the colour face, and
    shapes to one glyph with Noto Color Emoji in COLRv1 and CBDT forms;
  - VS15 sequences, which select a text face when one covers the base;
  - ZWJ sequences that a face lacks, which fall back to their components.
- **Unicode:**
  - `NormalizationTest.txt`, `GraphemeBreakTest.txt`, `WordBreakTest.txt`,
    `SentenceBreakTest.txt`, `LineBreakTest.txt`, `BidiTest.txt`, and
    `BidiCharacterTest.txt`;
  - every mapping of `CaseFolding.txt`. Folding maps several characters to one,
    so it is checked directly rather than by a round trip;
  - segmentation boundaries partition the input, and bidi reordering is a
    permutation;
  - regenerating the tables from the same data gives the same tables.

### Colour, SVG, and images

- **Atlas, drawing:** COLRv1, COLRv0, SVG-in-OpenType, CBDT, and sbix glyphs of
  hand-built faces, at four phases, at their strikes' sizes and scaled, and
  EBDT bitmaps draw through the atlas exactly as rendered directly, both when
  inserted and when found a frame later. A picture or outline past an entry
  draws on its own.
- **Atlas, turned glyphs:** outlines, colour glyphs of each format, and EBDT
  bitmaps, turned, are the upright ones turned, at each of the 16 phases:
  pictures bit for bit, outlines within 2/255 of coverage.
- **Atlas, keys:** keys tell apart the text colours that a picture reads,
  sizes, phases, palettes, fitting modes, and the embedded-bitmap setting. A
  key finds no entry of another that shares its hash. A caller's SVG picture is
  found by its key. A table crowded by colliding keys keeps its charges exact.
- **Atlas, full pages:** with its pages full and used, a frame draws its last
  glyphs on their own and keeps every entry it drew, and the next frame clears a
  page. 46 letters that stay where 45 have room are drawn anew nine times in
  1.000 frames, and a list that scrolls after them has room again in the frame
  after each one without. Pages in which only a letter that stays is still shown
  are cleared in their turn too. A picture and an EBDT bitmap kept while the
  pages were full move into entries, without a render, once a page has room.
- **Atlas, refused rows:** an outline whose page gets no more rows draws on its
  own, while others go on into the rows there are, and lies in an entry in the
  next frame. No page is cleared for an entry that wouldn't get its rows there.
- **Atlas, cleared pages:** over thousands of insertions of random sizes that
  clear pages again and again, a key finds the slot last given for it until
  that slot's page is cleared and nothing from then on, and no two entries of a
  page overlap. The lookup table holds no more entries than the pages have held.
- **Atlas, leases:** over 200.000 random steps on two caches, whose marks nest
  and overlap, whose frames renew and draw in any order, and whose pages get
  another number of rows in each frame, `renew` says yes exactly until a page of
  the lease is cleared. Every slot under it then holds what was drawn there, and
  no frame clears a page that it used. Every slot lies in the rows that its page
  got. Real letters under a lease keep the pixels that they were drawn with,
  beside letters of another density that fill their page. Images, strips, letters
  without room, marks of an earlier frame, and other caches give no lease.
- **Atlas, kept images:**
  - a 300 px picture renders once, counted by the renders, and later frames get
    the very image kept;
  - with a budget of three images, a fourth drops the least recently used
    rather than the first kept;
  - an image that does not fit beside this frame's draws without being kept,
    and the next frame drops the least recently used of the others for it;
  - an image past the budget alone draws each frame without being kept.
- **Atlas, real fonts:** every colour glyph of Noto Color Emoji's COLRv1 and
  CBDT builds at 20 px per em, off the pixel grid, is given to upload with its
  direct render's pixels and origin, and is found in its entry the next frame.
  The first 8 of each build whose picture at 300 px passes an entry's size are
  given as images likewise, and the next frame gets the same images.
- **Colour glyphs:** every glyph of googlefonts/color-fonts' COLRv1 test fonts,
  static and variable, with and without a `ClipList`, at the default and each
  axis extreme, against an `f64` evaluation of the COLR rendering rules of the
  [paint pipeline](#paint-pipeline), with the path renderer's coverage computed
  exactly. The variable font is also compared with HarfBuzz's static instances.
  Every colour glyph of Noto Color Emoji's COLRv1 build and of color-fonts'
  emoji builds stays within the decoding-work cap at 20, 256, 1.024, and
  4.096 px.
- **SVG:** the images of the resvg project's test suite, within the supported
  features, compared premultiplied in sRGB-encoded values against the interval
  that resvg's 8-bit storage stands for:

  | Pixels | Within |
  |---|---|
  | Most | One step of 8 bits |
  | Off edges, where resvg chains 8-bit operations | Two steps |
  | On antialiased edges, a 3 × 3 neighbourhood that spans more than 8 steps | 64 steps, the bound for resvg's 4 × 4 coverage sampling (tiny-skia's `path_aa.rs`). One of its sample rows is 4/16 of a pixel's coverage, 64 of 255 steps, against the exact coverage computed here |

  Each known difference is listed with its reason and a bound.
- **SVG, shapes:** every Lucide icon, and every document of that suite whose
  list of shapes lacks nothing, is drawn from its list at 16 to 256 px and
  compared with the picture that `render` draws. No byte may differ by more than
  1 step in an icon, and 3 in another document.
- **SVG, one colour:** the same icons and documents, drawn by `image` at the same
  sizes. A coverage must be the alpha of `render`'s picture, bit for bit, and in
  its colour give that picture as closely. Every icon must come to one colour.
- **SVG, ignored content:** documents with scripts, event attributes,
  `foreignObject`, `<style>`, unsupported images, and external references render
  bit for bit like the same documents without those parts, and open no file or
  connection.
- **Embedded images:** `data:` PNG and JPEG match reference renderings within
  one 8-bit step. Corrupt, oversized, and decompression-bomb images are skipped
  while the rest draws. Photographs of 12 and 50 megapixels draw side by side in
  under 2 MiB, images drawn smaller come nearer to their exact area averages
  than bilinear samples do, and a part of a picture draws as the whole has it.
- **Bitmap strikes:** sbix `png `, `jpg `, and `dupe`, unsupported formats such
  as `tiff`, which fall back to the outline, and CBDT formats 17 to 19, each
  against reference pixels.

### Discovery and shared cache

- **Discovery:** synthetic Fontconfig trees (includes, aliases, `selectfont`,
  and `match` edits for patterns and fonts), rescans after added, changed, and
  removed files, changes after every look of a scan and of a rescan, on the way
  to every font, and past the kernel's queue of events. For the cache: the same
  answers with it as without, every kind of change between two starts, a font
  that changed though the basis holds, damaged files and ones made to mislead, a
  full disk, no place to write, a clock set back, and two processes that write at
  once.
- **Shared cache:**
  - eight processes that publish the same strike at once leave a valid file,
    whose entries match private rasterisation bit for bit;
  - a reader that holds the old mapping across a replacement keeps drawing
    correct glyphs, and keeps its mapping when only the file's times change;
  - truncated, oversized, wrong-key, and fuzzed strike files are ignored;
  - the directory limit evicts oldest first, and keeps a strike in use, its
    file refreshed at most once per 10 s, over an unused one written after it;
  - strikes due at once make room in one listing of the directory, and one that
    would pass the limit with them is written the next frame;
  - a process that does not open the cache opens no file under its directory.

### Fuzzing

Each fuzzer runs a fixed number of iterations and seeds each by its number, so
that every run does the same, and a failure names the iteration that repeats it.
No input may panic, and what comes of it has to be sound:

| Input | What holds | Where |
|---|---|---|
| Texts of every script with bidi controls, joiners, variation selectors, lone marks, and emoji sequences, in whole and damaged fonts at random coordinates, with random features, ranges, and languages, in all four directions | Clusters are in order, begin at characters, and have one flag each. Shaping through a cache, with nothing or everything learnt, or without the text farther off than the context gives the same. A run cut where the flag allows it gives the same in two pieces, but for the exceptions that `src/shape/mod.rs` lists. No run takes more instructions or glyphs than [its limits](shaping/shaping.md#limits) | `tests/fuzz/` |
| Paragraphs of such texts in styles of up to three fonts, some with letter spacing or an inline box, in horizontal and vertical lines at random widths, line limits, line heights, alignments, and indents, broken again and edited | Each equals a new layout of its text. Clusters partition the text, advances and boxes add up to the lines' widths, each box lies within its line's height, and only what [step 3](#step-3-break-lines) names overflows. A point in a cluster hits it, carets and hits agree, and paint moves nothing. Justification parts neighbours on the page by equal shares, as [step 4](#step-4-reorder-and-align) says, and fills the width, in lines without a tab, a box, or a ligature | `tests/fuzz/` |
| Glyphs about each [limit of an outline](#outlines-and-variations), below and past it: trees of composites, with and without variations, and charstrings of nested subroutines and blends. Then the same fonts damaged | A glyph loads or fails as a count of its visits, points, levels, operands, operators, and work says, takes exactly that work, and draws only within the flattening and fill limits | `tests/fuzz/` |
| Mutated fonts, WOFF and WOFF2 among them: outlines at random coordinates and modes, rasters, colour glyphs, bitmaps, `MATH`, `BASE`, and conversion to the other kind of outlines | [Testing](testing.md#font-fuzzing) lists it | `tests/font_fuzz.rs` |
| Mutated images and compressed streams | [Codecs](codecs.md#tests) | `tests/codec_fuzz.rs` |
| Mutated SVG documents | One that draws gives a picture of the size asked for, and lists its shapes | `tests/svg_fuzz.rs` |
| Runs and rules in small fonts made at random | The same glyphs with and without what a face keeps | The unit tests of `src/shape/` |
| Edits of paragraphs of mixed scripts, tabs, and separators | Each equals a new layout, and draws anew only what it says | `src/layout/tests.rs` |
| Strokes with random paths and styles | They cover what a stroke's definition does | `src/stroke/tests.rs` |
| The cache's files, faces indexed from mutated fonts, and Fontconfig documents | A file of the cache that differs is refused | `src/discovery/tests.rs` |
| Strike files | One that differs is ignored | `src/shared/tests.rs` |

What once failed stays as a test of its own.

## Sources

| Subject | Source |
|---|---|
| Fonts | OpenType 1.9 (<https://learn.microsoft.com/en-us/typography/opentype/spec/>), including `MATH` (<https://learn.microsoft.com/en-us/typography/opentype/spec/math>), `BASE` (<https://learn.microsoft.com/en-us/typography/opentype/spec/base>), and the baseline tag registry (<https://learn.microsoft.com/en-us/typography/opentype/spec/baselinetags>) |
| TrueType outlines | The TrueType Reference Manual (<https://developer.apple.com/fonts/TrueType-Reference-Manual/>) |
| CFF and Type 2 charstrings | Adobe Technical Notes 5176 and 5177 |
| Fonts embedded in PDF files | ISO 32000-1, 9.6 to 9.9 (<https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf>) |
| WOFF2 | <https://www.w3.org/TR/WOFF2/> |
| Script shapers | The Microsoft script-development specifications (<https://learn.microsoft.com/en-us/typography/script-development/>), and the output of HarfBuzz 15.2.0 where they leave a choice |
| Outline limits | HarfBuzz at `ed51d202cfd0`: `src/hb-limits.hh`, `src/OT/glyf/Glyph.hh`, and `src/hb-cff-interp-cs-common.hh` |
| Text | UAX #9, #14, #29, and UTS #51 |
| Myanmar syllables | Unicode Technical Note #11 (<https://www.unicode.org/notes/tn11/>) |
| Baseline alignment | CSS Inline Layout 3 (<https://www.w3.org/TR/css-inline-3/>) |
| SVG | SVG 1.1, SVG 2 (<https://www.w3.org/TR/SVG2/>), and Filter Effects 1 (<https://www.w3.org/TR/filter-effects-1/>) |
| Font configuration | Fontconfig user configuration (<https://www.freedesktop.org/software/fontconfig/fontconfig-user.html>) |

| Technique | From |
|---|---|
| Accumulation-buffer coverage | Raph Levien's font-rs |
| Curve flattening | Wang's formula |
| Sparse strips | Vello |
| Outline-analysis grid fitting | The papers on FreeType's autohinter |

