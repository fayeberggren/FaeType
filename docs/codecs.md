# Codecs

[Design](design.md) · [Testing](testing.md)

`src/compress/` and `src/image/` decode the compressed and bitmap data that
fonts and SVG documents carry. Each decoder works over caller-provided
buffers and never allocates output on its own. A `Limits` value caps a
stream's total output and the window memory kept between calls, and the
image decoders cap dimensions, coefficient memory, and a JPEG's scans and
the blocks they code, so a decompression bomb ends with `LimitExceeded`
instead of exhausting memory. Every input from a font file or SVG document
is untrusted.

## Compression

| Codec | Used by | Decoder |
|---|---|---|
| DEFLATE (RFC 1951), zlib (RFC 1950), gzip (RFC 1952) | WOFF tables, PNG, gzip-compressed SVG-in-OpenType documents | Table-driven Huffman decode with a 10-bit primary table and secondary tables; an 8-byte bit buffer refilled without branches; match copy with an overlapping-copy fast path |
| Brotli (RFC 7932) | WOFF2 | Context modelling, the static dictionary with transforms, metablocks |
| CRC-32 | PNG chunks, gzip streams | Slice-by-8 tables |
| SHA-256 | The golden coverage hashes of the font-corpus tests ([Tests](design.md#tests)) | FIPS 180-4, tested with its published vectors |
| Adler-32 | zlib streams | Running sums, reduced modulo 65.521 every 5.552 bytes, the most that cannot overflow 32 bits |

Each stream decoder's `decompress(input, output)` returns a
`Result<Progress, Error>` of the bytes consumed, the bytes produced, and
completion. Cost O(input + output).

| Limit | Value |
|---|---|
| WOFF and WOFF2 output | 256 MiB, above the largest system fonts' sfnt size (`Limits::FONT`) |
| gzip output of an SVG-in-OpenType document | 16 MiB, the [SVG](design.md#svg) input limit (`Limits::SVG`) |
| PNG inflate output | Exactly the filtered rows the `IHDR` implies: each row one filter byte plus ⌈width × bits per pixel ÷ 8⌉ bytes, summed over Adam7's seven passes when interlaced |
| Brotli window | 16 MiB, RFC 7932's largest (`Limits::FONT`) |
| Progressive JPEG coefficients | 64 MiB at two bytes per sample of every component, so a progressive image decodes up to 2²⁵ samples in all, 4.096 × 4.096 with 4:2:0 colour (48 MiB), while 4:4:4 colour (96 MiB) and four components (128 MiB) at that size fail; sequential images of any allowed size decode |
| JPEG scans | 500, the limit of libjpeg-turbo's `TJFLAG_LIMITSCANS`, coding at most 48 blocks for every 64 of the frame's pixels padded to whole MCUs, so an image's work stays within a few times its pixels: each scan passes over the blocks it codes, and a sequential image's decoder transforms every block of each scan. 48 codes each block of four full-resolution components 12 times, twice the 6 of libjpeg's progressive script for four components (`jcparam.c`), the most of any encoder measured: of the 184 JPEGs measured, those of the test data and those cjpeg, jpegtran, ImageMagick, GraphicsMagick, and libvips encode progressively, libjpeg's script for CMYK codes 24 blocks every 64 pixels, three-component progressive images that decode at most 14, and sequential ones at most 4, each block once. `jpeg::extent` counts the blocks the scans code, and the padded pixels, from the markers before decoding, for the decoding work an image is charged (`image::decode_work`), and `jpeg::decode` refuses an image past either limit before it decodes. A 4.096 × 4.096 sequential image of 4 components whose 12 scans code as many blocks as allowed, each a lone DC coefficient, takes 794 instructions a pixel, against 43 to 465 for baseline images |

## Images

| Format | Used by | Decoder |
|---|---|---|
| PNG | CBDT/CBLC and sbix glyph strikes, SVG `data:image/png` images | All colour types and bit depths, Adam7 interlacing, `tRNS`; colour from `cICP` first, as PNG's third edition ranks it, when it names sRGB exactly (BT.709 primaries, the sRGB transfer, matrix coefficients 0, and full range), any other `cICP` being ignored, else from `sRGB`, else `gAMA` and `cHRM`, with `iCCP` ignored, so no ICC engine is needed; the static `IDAT` image of an APNG |
| JPEG | sbix `jpg ` strikes, SVG `data:image/jpeg` images | Baseline, extended sequential (`SOF1`), and progressive, 8-bit, Huffman coding; restart markers; T.81's default Huffman tables for a sequential image that defines none, as libjpeg-turbo installs them for Motion JPEG; one component (greyscale) or three or four; sampling factors from 1 to 4 whose ratios to the largest are whole numbers, which covers 4:4:4, 4:2:2, 4:2:0, 4:4:0, and 4:1:1, upsampled as libjpeg-turbo's default does, by its triangle filter for 2:1 ratios and by replication for the others, while fractional ratios fail as they do in libjpeg-turbo; three components are YCbCr with a JFIF marker, else as an Adobe marker's transform says, else RGB when the component IDs are `R`, `G`, `B`, else YCbCr, as libjpeg-turbo's `jdapimin.c` decides; four components without an Adobe marker are CMYK, as libjpeg-turbo takes them, and not inverted, so R = (255 − C)(255 − K) / 255; CMYK and YCCK by the Adobe marker, whose stored CMYK is inverted, so R = C·K / 255 on the stored values, and likewise for G and B. A progressive image whose scans leave coefficients unrefined decodes without libjpeg-turbo's block smoothing, which estimates them from neighbouring blocks. Arithmetic coding, the lossless and hierarchical processes, and 12-bit precision fail the image, which then draws nothing |

Decoders produce RGBA8 in one of two forms the caller picks:

| Form | Encoding | Use |
|---|---|---|
| Texture | Colour premultiplied in linear light and then sRGB-encoded, `encode(decode(c) × a)`, with linear alpha | Sampling through an `_SRGB` format yields linear premultiplied colour, and filtering happens in linear light |
| Straight | Straight sRGB-encoded colour with alpha | The [paint pipeline](design.md#paint-pipeline), which composites SVG pictures in premultiplied sRGB-encoded values and premultiplies in its own space, so no conversion between the two forms loses precision at low alpha |

Untrusted-input limits allow at most 4.096 × 4.096 pixels per image; the
paint pipeline adds a per-picture memory cap
([Embedded images](design.md#embedded-images)). A corrupt or oversized image
fails its own decode only. Cost O(compressed bytes + pixels).

## Tests

[Testing](testing.md) says how to run these suites and where their data
comes from.

- DEFLATE, zlib, gzip, and Brotli: the zlib streams of PngSuite's
  compression-level images, `gzip` output at every level, and the
  google/brotli `tests/testdata` corpus, used as data, since the RFCs carry no
  test vectors; streams split at every byte boundary; and bombs that must stop
  at the limit.
- PNG: the PngSuite images, used as data, against reference pixels decoded
  once by libpng without gamma correction and committed. The `gAMA` and
  `cHRM` transforms are checked against their formulas, and `cICP` selection
  against synthetic chunks, since PngSuite has none. 16-bit samples round to
  8 bits, as libpng's `png_set_scale_16` does, which decodes the references.
- JPEG: libjpeg-turbo's test images and image-rs/jpeg-decoder's
  `tests/reftest/images` (progressive, restart, greyscale, non-interleaved,
  RGB, and YCCK files) against reference pixels that `tools/fetch-data.sh`
  decodes with libjpeg-turbo's `djpeg` (accurate integer IDCT and default
  upsampling) into `target/data/`, so no pixels derived from these images are
  committed; each sample within 1. djpeg's PNM writer converts
  four-component output by R = C·K / 255 on the stored values, FæType's
  conversion for the Adobe-marked files these corpora hold. Corrupt and
  truncated streams fail without reading out of bounds.
- Fuzzing of every decoder by a seeded mutation loop over the test corpora,
  a `harness = false` test with a fixed iteration count, since FæType depends
  on no crates; crash reproducers stay as regression tests.
