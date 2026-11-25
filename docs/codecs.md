# Codecs

[Design index](../../DESIGN.md) · [Glyph](glyph.md)

`src/compress/` and `src/image/` decode the compressed and bitmap data that
fonts and SVG documents carry. Each decoder works over caller-provided
buffers and never allocates output on its own. A `Limits` value caps a
stream's total output and the window memory kept between calls, and the
image decoders cap dimensions, coefficient memory, and scans, so a
decompression bomb ends with `LimitExceeded` instead of exhausting memory.
Every input from a font file or SVG document is untrusted. The design follows
Fæheimr's `faeheimr-compress` and `faeheimr-image` specifications, limited to
the formats the template reads.

## Compression

| Codec | Used by | Decoder |
|---|---|---|
| DEFLATE (RFC 1951), zlib (RFC 1950), gzip (RFC 1952) | WOFF tables, PNG, gzip-compressed SVG-in-OpenType documents | Table-driven Huffman decode with a 10-bit primary table and secondary tables; an 8-byte bit buffer refilled without branches; match copy with an overlapping-copy fast path |
| Brotli (RFC 7932) | WOFF2 | Context modeling, the static dictionary with transforms, metablocks |
| CRC-32 | PNG chunks, gzip streams | Slice-by-8 tables |
| SHA-256 | `build.rs`'s check of the committed Lucide files and the glyph goldens' hashes | FIPS 180-4, tested with its published vectors |
| Adler-32 | zlib streams | Running sums, reduced modulo 65521 every 5552 bytes, the most that cannot overflow 32 bits |

Each decoder implements `decompress(input, output) -> Progress`, reporting
bytes consumed, bytes produced, and completion. Cost O(input + output).

| Limit | Value |
|---|---|
| WOFF and WOFF2 output | 256 MiB, above the largest system fonts' sfnt size (`Limits::FONT`) |
| gzip output of an SVG-in-OpenType document | 16 MiB, the [SVG](glyph.md#svg) input limit (`Limits::SVG`) |
| PNG inflate output | Exactly the filtered rows the `IHDR` implies: each row one filter byte plus ⌈width × bits per pixel ÷ 8⌉ bytes, summed over Adam7's seven passes when interlaced |
| Brotli window | 16 MiB, RFC 7932's largest (`Limits::FONT`) |
| Progressive JPEG coefficients | 64 MiB at two bytes per sample of every component, so a progressive image decodes up to 2²⁵ samples in all, 4096 × 4096 with 4:2:0 color (48 MiB), while 4:4:4 color (96 MiB) and four components (128 MiB) at that size fail; sequential images of any allowed size decode |
| JPEG scans | 500, the limit of libjpeg-turbo's `TJFLAG_LIMITSCANS`, so a progressive image's work stays bounded per pixel |

## Images

| Format | Used by | Decoder |
|---|---|---|
| PNG | CBDT/CBLC and sbix glyph strikes, SVG `data:image/png` images | All color types and bit depths, Adam7 interlacing, `tRNS`; color from `cICP` first, as PNG's third edition ranks it, when it names sRGB exactly (BT.709 primaries, the sRGB transfer, matrix coefficients 0, and full range), any other `cICP` being ignored, else from `sRGB`, else `gAMA` and `cHRM`, with `iCCP` ignored, so no ICC engine is needed; the static `IDAT` image of an APNG |
| JPEG | sbix `jpg ` strikes, SVG `data:image/jpeg` images | Baseline, extended sequential (`SOF1`), and progressive, 8-bit, Huffman coding; restart markers; T.81's default Huffman tables for a sequential image that defines none, as libjpeg-turbo installs them for Motion JPEG; one component (grayscale) or three or four; sampling factors from 1 to 4 whose ratios to the largest are whole numbers, which covers 4:4:4, 4:2:2, 4:2:0, 4:4:0, and 4:1:1, upsampled as libjpeg-turbo's default does, by its triangle filter for 2:1 ratios and by replication for the others, while fractional ratios fail as they do in libjpeg-turbo; three components are YCbCr with a JFIF marker, else as an Adobe marker's transform says, else RGB when the component IDs are `R`, `G`, `B`, else YCbCr, as libjpeg-turbo's `jdapimin.c` decides; four components without an Adobe marker are CMYK, as libjpeg-turbo takes them, and not inverted, so R = (255 − C)(255 − K) / 255; CMYK and YCCK by the Adobe marker, whose stored CMYK is inverted, so R = C·K / 255 on the stored values, and likewise for G and B. A progressive image whose scans leave coefficients unrefined decodes without libjpeg-turbo's block smoothing, which estimates them from neighboring blocks. Arithmetic coding, the lossless and hierarchical processes, and 12-bit precision fail the image, which then draws nothing |

Decoders produce RGBA8 in one of two forms the caller picks. For textures,
color is premultiplied in linear light and then sRGB-encoded,
`encode(decode(c) × a)`, with linear alpha, so sampling through an `_SRGB`
format yields linear premultiplied color and filtering happens in linear
light. For glyph's [paint pipeline](glyph.md#paint-pipeline), which composites
SVG pictures in premultiplied sRGB-encoded values, color is straight
sRGB-encoded with alpha, which the pipeline premultiplies in its own space, so no conversion
between the two loses precision at low alpha. Untrusted-input limits
allow at most 4096 × 4096 pixels per image; [glyph](glyph.md#embedded-images)
adds a per-picture memory cap. A corrupt or oversized image fails its own
decode only. Cost O(compressed bytes + pixels).

## Encoding

[Agent access](agent.md#screenshots) returns screenshots as PNG, so the
template also encodes:

| Codec | Encoder |
|---|---|
| DEFLATE and zlib | Hash-chain matching with a fixed chain length and dynamic Huffman codes by package-merge with length limit 15 for literal, length, and distance codes and 7 for the code-length code, whose lengths RFC 1951 stores in 3 bits. O(input × chain length) |
| PNG | 8-bit RGBA, filter chosen per row by the minimum sum of absolute differences, one `IDAT` stream. O(pixels) |
| Base64 | For MCP image content. O(bytes) |

## Tests

- DEFLATE, zlib, gzip, and Brotli: the zlib streams of PngSuite's
  compression-level images, `gzip` output at every level, and the
  google/brotli `tests/testdata` corpus ([test data](../../DESIGN.md#test-data-and-generator-inputs)), used as data, since the RFCs carry no
  test vectors; streams split at every byte boundary; and bombs that must stop
  at the limit.
- PNG: the PngSuite images, used as data, against reference pixels decoded once by libpng without gamma correction and committed; the `gAMA` and `cHRM` transforms are checked against their formulas, and
`cICP` selection against synthetic chunks, since PngSuite has none; 16-bit samples round to 8 bits,
as libpng's `png_set_scale_16` does, which decodes the references.
- JPEG: libjpeg-turbo's test images and image-rs/jpeg-decoder's
  `tests/reftest/images` (progressive, restart, grayscale, non-interleaved,
  RGB, and YCCK files) against reference pixels that `tools/fetch-data.sh`
  decodes with libjpeg-turbo's `djpeg` (accurate integer IDCT and default
  upsampling; its PNM writer converts four-component output by R = C·K / 255
  on the stored values, the template's conversion for the Adobe-marked files
  these corpora hold) into `target/data/`, so no pixels derived from these
  images are committed, each sample within 1, a template tolerance; corrupt
  and truncated streams fail without reading out of bounds.
- Encoders: every encoded PNG and DEFLATE stream decodes to its input.
- Fuzzing of every decoder by a seeded mutation loop over the test corpora,
  a `harness = false` test with a fixed iteration count, since no fuzzing
  crate is allowed; crash reproducers stay as regression tests.
