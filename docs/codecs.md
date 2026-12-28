# Codecs

[Design](design.md) · [Testing](testing.md)

Fonts and SVG documents carry compressed data and bitmaps. `src/compress/` and
`src/image/` decode them, and `src/compress/` also [compresses](#encoders) the
tables of [font files](design.md#containers). Every input is untrusted, so each
decoder works within limits:

- It writes into buffers that the caller provides, and never allocates output
  on its own. An image decoder holds a few rows beside that.
- A `Limits` value caps what a stream may cost: its output and its work.
- The image decoders cap dimensions and a JPEG's scans and the blocks they code,
  and count their work against a limit for all the images of one draw together
  ([Embedded images](design.md#embedded-images)).

So a decompression bomb, a small file that expands to an enormous size, stops
with `LimitExceeded` instead of exhausting memory or time.

## Compression

| Codec | Used by | Decoder |
|---|---|---|
| DEFLATE (RFC 1951), zlib (RFC 1950), gzip (RFC 1952) | WOFF tables, PNG, gzip-compressed SVG-in-OpenType documents | Huffman codes decoded by tables of 11 bits for literals and lengths and 8 for distances, with further tables for longer codes. Up to five literals, or one and a match, for each 8 bytes of input read; matches copied 32 bytes at a time. The fixed codes' tables are made once a process |
| Brotli (RFC 7932) | WOFF2 | Every code by a table of 8 bits, with further tables for longer codes. One loop carries out whole commands, and leaves those with a block switch or at the output's end to a second one. Matches copied as DEFLATE's are |
| CRC-32 | PNG chunks, gzip streams | 64 bytes at a time by carry-less multiplication where the CPU has it, else eight through tables (slice-by-8) |
| SHA-256 | The colour bitmap tests, to compare a strike's images with their recorded hashes ([Testing](testing.md#suites)) | FIPS 180-4, tested with its published vectors |
| Adler-32 | zlib streams | 64 bytes at a time with AVX2, else sums of 32 columns, reduced modulo 65.521 before they can overflow |

`Inflate` is made with the whole stream, in one piece or several that follow
each other, as a PNG's chunks. Its `decompress(out, at)` writes behind the
output that it made before, which `out` holds up to `at`, at least the last
32 KiB of it. It returns where the output now ends, once `out` is full or the
stream has ended, which `done()` tells. So a caller that knows the size decodes
in one call, one that does not lets its buffer grow, and one that reads rows
moves the last 32 KiB back to the front and goes on.

`from_brotli(stream, out, work)` takes the whole stream and decodes it into `out`
in one call. It returns how many bytes the stream holds, or `None` when `out` is
full before the stream ends. Beside `out` it holds the tables of the codes of one
metablock: 0,5 to 2,6 KiB for each, and 8 bytes for each context of each block
type. Both decoders take O(input + output).

| Limit | Value |
|---|---|
| WOFF and WOFF2 output (`Limits::font`) | 16 MiB and 64 bytes for each of the file's, all tables together, up to 256 MiB, above the largest system fonts' uncompressed size |
| WOFF and WOFF2 work (`Limits::font`) | 2¹⁹ units and 4 for each of the file's bytes, all tables together |
| gzip output of an SVG-in-OpenType document (`Limits::SVG`) | 32 MiB, the [SVG](design.md#svg) input limit of such a document |
| gzip work of such a document | 2²⁴ units, 16.384 blocks of Huffman codes ([Colour glyphs](design.md#colour-glyphs)) |
| PNG inflate output | Exactly the filtered rows that the `IHDR` header implies. Each row is one filter byte and ⌈width × bits per pixel ÷ 8⌉ bytes, summed over Adam7's seven passes when interlaced, all but the last of which inflate twice when the image is averaged. Of image data past them no more than 32 bytes are inflated |
| PNG inflate work | What is left of the work of the image's draw ([Embedded images](design.md#embedded-images)) |

Work is what a few bits of a stream, or none, can ask for: code tables for a
block that holds little, and what a code of one symbol gives without reading a
bit.

| Part | Units | Instructions at most |
|---|---|---|
| A DEFLATE block of Huffman codes, fixed or dynamic | 1.024 | 28.000 |
| A Brotli prefix code | 64, and 1 for each symbol of its alphabet | 70 a unit, with reading the lengths of its codes |
| A value of a Brotli context map of more than one tree | 2 | 70 |
| A Brotli command, for as many of a meta-block's commands and literals as are more than its bits | 4 | 135 |
| Four Brotli literals, likewise | 1 | 84 |

### Encoders

`to_zlib` and `to_brotli` each turn their input into literals, bytes written as
they are, and copies of earlier bytes, in three steps:

1. **Matches.** The positions that start with the same two bytes form a binary
   tree. A search at most 32 deep finds, for each length, the nearest earlier
   place with the same bytes. A match of 256 bytes or more is taken whole.
2. **Choice.** The literals and copies are the shortest path through 128 KiB for
   DEFLATE and 1 MiB for Brotli, where each step costs the bits that its symbols
   take. A first path goes by guessed costs, and a second one by those of the
   codes that the first one leads to. In Brotli a copy from one of the last four
   distances takes fewer bits, so the search keeps the cheapest ways to each
   position, each with another last distance: two for the first path and eight for
   the second.
3. **Codes.** Stretches with alike statistics share a prefix code, and in Brotli
   so do contexts. Code lengths are the best that their limit allows
   (package-merge), for counts that are first levelled wherever equal lengths,
   which take fewer bits to write, save more than they cost.

Both take O(n) for n bytes. Of a font's bytes, each takes `to_brotli` about
5.500 instructions and `to_zlib` 1.600. The slowest data found, random bytes of
two values, takes 30.000 with Brotli. A collection of 20 MB takes `to_woff2`
240 MiB of memory. Costs are integers, so the same input gives the same bytes on
every machine.

| Written | Compared with | Size |
|---|---|---|
| WOFF2 files of every font under `/usr/share/fonts` | `woff2_compress` 1.0.3 | 0,7 % smaller in all, and the collections 3,3 %. One font is 9 % larger, the others from 1 % larger to 5 % smaller |
| WOFF2 files of the 958 fonts under `target/data/` that both take, most under 20 KB | `woff2_compress` 1.0.3 | 0,5 % smaller in all. Small fonts with much licence text are up to 9 % larger, and one of 65.535 alike font dictionaries is 61 % smaller |
| zlib streams of the 182 tables of the fonts in `tests/fonts/` and of Noto Sans, Noto Sans Devanagari, Noto Nastaliq Urdu, DejaVu Sans, Liberation Sans, Cantarell, and Nimbus Roman | `gzip -9` 1.15 | 4,7 % smaller in all, without the wrappers |

Brotli has more ways to code data than `to_brotli` uses. These are the ones it
leaves out, with what they would save:

| Never written | Would save |
|---|---|
| Words of the static dictionary | 0,06 % of the installed fonts, and 2 % of the one with most of them. A small test font that is mostly licence text would shrink by 16 % |
| Context modes but the one for signed numbers | Nothing in fonts, and 1 % of text |
| Direct distance codes | 0,05 % |
| Uncompressed metablocks | Up to 70 bytes of a few thousand that nothing shortens, and 16 of each MiB of them |

## Images

Decoders produce RGBA8, red, green, blue, and alpha (opacity) at a byte each.
The caller picks one of two forms:

| Form | Encoding | Use |
|---|---|---|
| Texture | Colour premultiplied, multiplied by its alpha, in linear light and then sRGB-encoded, `encode(decode(c) × a)`, with linear alpha | Sampling through an `_SRGB` format yields linear premultiplied colour, and filtering happens in linear light |
| Straight | sRGB-encoded colour that is not premultiplied, with alpha | The [paint pipeline](design.md#paint-pipeline), which composites SVG pictures in premultiplied sRGB-encoded values. It premultiplies in its own space, so no conversion between the two forms loses precision at low alpha |

An image has at most 65.535 pixels a side. The images of one draw share a limit
of work, and the paint pipeline adds a memory cap per picture
([Embedded images](design.md#embedded-images)). A corrupt or oversized image
fails its own decode only. Decoding takes O(compressed bytes + pixels).

**Parts.** The caller picks what it gets of an image (`image::part::Part`): its
own pixels, or averages of blocks of them, a whole number of pixels along each
axis; and all of those, or a rectangle of them. PNG (and JPEG reductions other
than 2, 4, or 8 along both axes) takes exact averages of premultiplied colour
in sRGB-encoded values; JPEG averages of 2, 4, or 8 pixels along both axes come
from the transform, averaging each component on its own and averaging blocks
cut by the right or bottom edge over their real samples alone. The decoders
produce the image's rows from the top
down and keep none, so the memory of an image is that of the part, whatever the
image's own size:

| Decoder | Holds beside the part |
|---|---|
| PNG | The last 32 KiB of image data inflated, and room for 12 to 32 KiB more, or for two rows where these take more. Beside them up to six rows of pixels, and five more where the part is averaged. An interlaced image that is averaged takes as much for each pass |
| JPEG | The samples of one row of MCUs (with one row above when vertically filtered), and the coefficients of one when the image is progressive. An image 8.160 pixels wide of three components takes 0,2 MB sequential and 0,6 MB progressive, sampled 4:4:4 or 4:2:0. The most, of 65.535 pixels across in four components sampled 4 × 4, is 8,4 MB sequential and 26 MB progressive |

### PNG

PNG serves the CBDT/CBLC and sbix glyph strikes and SVG `data:image/png` images.

- All colour types and bit depths, Adam7 interlacing, and `tRNS` transparency
  decode. An animated PNG gives its static `IDAT` image.
- Interlaced images decode pass after pass into the part. Averages take whole
  rows in order, so their passes decode side by side: the image data inflates up
  to the last pass once to find where each starts, and then each pass inflates
  its own rows from there, about one and a half times what other images inflate.
- The colour space comes from the first of these chunks that the image has, as
  PNG's third edition ranks them:
  1. `cICP`, when it names sRGB exactly: BT.709 primaries, the sRGB transfer,
     matrix coefficients 0, and full range. Any other `cICP` is ignored.
  2. `sRGB`.
  3. `gAMA` and `cHRM`.
- `iCCP`, an embedded ICC colour profile, is ignored, so no ICC engine is
  needed.

### JPEG

JPEG serves sbix `jpg ` strikes and SVG `data:image/jpeg` images. It codes an
image as blocks of 8 × 8 samples per component (such as Y, Cb, and Cr), grouped
into MCUs (minimum coded units). Each pass over them is a scan. A progressive
image refines its blocks over several scans. The decoder first finds where every
scan starts, and then reads all of them side by side, a row of MCUs at a time.

| Feature | Decoded |
|---|---|
| Processes | Baseline, extended sequential (`SOF1`), and progressive, in 8 bits with Huffman coding, and restart markers |
| Huffman tables | The defaults of T.81, the JPEG standard, for a sequential image that defines none, as in Motion JPEG |
| Components | One (greyscale), three, or four |
| Sampling | Factors from 1 to 4 whose ratios to the largest are whole numbers, which covers 4:4:4, 4:2:2, 4:2:0, 4:4:0, and 4:1:1. Fractional ratios fail |
| Upsampling | As `djpeg` does by default: a triangle filter for 2:1 ratios, and replication for the others |
| Reduction | Averages of 2, 4, or 8 pixels along both axes come from the transform, per component, averaging edge blocks over their real samples alone |

Arithmetic coding, the lossless and hierarchical processes, and 12-bit
precision fail the image, which then draws nothing. A progressive image whose
scans leave coefficients unrefined decodes with what they hold, where `djpeg`
estimates them from neighbouring blocks.

What the components mean:

| Image | Colour |
|---|---|
| Three components with a JFIF marker | YCbCr |
| Three, with an Adobe marker and no JFIF marker | As the Adobe marker's transform says |
| Three, with neither, and component IDs `R`, `G`, `B` | RGB |
| Three, any other | YCbCr |
| Four, without an Adobe marker | CMYK, not inverted, so R = (255 − C)(255 − K) / 255, and likewise for G and B |
| Four, with an Adobe marker | CMYK or YCCK by the marker. Its stored CMYK is inverted, so R = C·K / 255 on the stored values, and likewise for G and B |

| Limit | Value |
|---|---|
| Scans | One for a sequential image whose first scan names every component, else 500 |
| Blocks that the scans code | 48 for every 64 of the frame's pixels, padded to whole MCUs |

**Why some images have one scan.** Where the first scan of a sequential image
names every component, it holds the whole image, and `djpeg` too expects the
image to end after it. An image whose first scan names fewer codes the others in
further scans, and a progressive one may always go on.

**Why the blocks are limited.** Each scan passes over the blocks it codes. So the
limit keeps an image's work within a few times its pixels. 48 codes each block
of four full-resolution components 12 times, twice the 6 of `cjpeg -progressive`
for four components, the most of any encoder measured. 184 JPEGs were measured:
those of the test data, and those that cjpeg, jpegtran, ImageMagick,
GraphicsMagick, and libvips encode progressively:

| Image | Blocks for every 64 pixels, at most |
|---|---|
| `cjpeg -progressive` for CMYK | 24 |
| Progressive, three components, that decodes | 14 |
| Sequential | 4, each block once |

`jpeg::decode` counts the blocks and the padded pixels from the markers before
it decodes, charges the image's work for them (`image::Work`), and refuses an
image past a limit there. A 512 × 512 sequential image of 4 components, whose
first scan codes one of them and whose others then code every block 12 times,
takes 188 instructions a pixel with a lone DC coefficient in each block, 413
with one AC coefficient beside it, and 1.520 with all 63, against 7 to 76 for
512 × 512 baseline images.

## Tests

[Testing](testing.md) says how to run these suites and where their data comes
from. The images and streams of other projects serve as data only.

- **DEFLATE, zlib, gzip, and Brotli:** the zlib streams of PngSuite's
  compression-level images, `gzip` output at every level, and the google/brotli
  `tests/testdata` corpus, since the RFCs carry no test vectors. Streams are
  also split at every byte boundary, and bombs must stop at the limit or where
  their buffer ends.
- **Encoders:** what they write of the same files decodes to these and takes no
  more than `gzip -9`. The [container suite](testing.md#font-files) compresses
  every test font.
- **PNG:** the PngSuite images against reference pixels, which libpng decoded
  once without gamma correction and the repository holds. PngSuite has no
  `cICP` images, so `cICP` selection is checked against synthetic chunks. The
  `gAMA` and `cHRM` transforms are checked against their formulas. 16-bit
  samples round to 8 bits as libpng's `png_set_scale_16` does, which decodes the
  references.
- **JPEG:** libjpeg-turbo's test images and image-rs/jpeg-decoder's
  `tests/reftest/images` (progressive, restart, greyscale, non-interleaved, RGB,
  and YCCK files) against reference pixels, each sample within 1.
  `tools/fetch-data.sh` decodes the references with libjpeg-turbo's `djpeg`
  (its accurate integer transform and default upsampling) into `target/data/`,
  so the repository holds no pixels derived from these images. djpeg converts
  four-component output by R = C·K / 255 on the stored values, as FæType does
  for the Adobe-marked files that these corpora hold. Corrupt and truncated
  streams fail without reading out of bounds.
- **Fuzzing:** a seeded mutation loop over the test corpora runs every codec a
  fixed number of times, in a `harness = false` test, since FæType depends on no
  crates. Inputs that crashed a decoder stay as regression tests.
