# FæType

FæType is a Rust library that turns text and fonts into pixels, for Linux
first. It draws glyphs as vector paths and never runs the code that fonts can
carry. It has no dependencies but the standard library.

It goes the whole way from a string to an image:

- finds the installed fonts and picks one for each character;
- shapes text, choosing and placing the glyphs of scripts as different as
  Latin, Arabic, and Devanagari, and lays it out in lines, right-to-left and
  vertical text included;
- draws glyphs, paths, and strokes on the CPU, and has compute kernels with
  which a Vulkan renderer can fill them on the GPU;
- opens the TrueType, OpenType, and CFF fonts that PDF files embed, though not
  their Type 1 fonts, and gives the names, codes, and character identifiers of
  their glyphs;
- draws colour emoji and SVG images, or gives out the shapes of an SVG image;
- converts font files between TTF or OTF, WOFF, and WOFF2, and between TrueType
  and OpenType (CFF) outlines.

[docs/design.md](docs/design.md) describes the design and what is built.

## Example

This lays a paragraph out in the fonts installed on your system and draws it into
an image of one byte a pixel, 255 where a glyph covers the pixel whole:

```rust,no_run
use std::sync::Arc;

use faetype::discovery::{FontCollection, Options, Query};
use faetype::face::Scratch;
use faetype::fit::Mode;
use faetype::layout::{Faces, Families, ParagraphLayout, ParagraphStyle, Style, StyleSpan};
use faetype::raster::{FillRule, rasterize};
use faetype::shape::ShapeCache;

// Find the fonts. A later run reads what it found from "my-app"'s cache.
let fonts = Arc::new(FontCollection::scan(Options::new("my-app")));

// Give the text its style, which may change along it from span to span.
let text = "FæType turns text into pixels: English, עברית, and العربية.";
let faces = Faces::Families(Families {
    collection: fonts,
    query: Query::family("sans-serif"),
    variations: Vec::new(),
});
let style = Style { language: "en".to_owned(), ..Style::new(faces, 32.0) };
let spans = [StyleSpan { range: 0..text.len(), style }];

// Lay it out in lines of at most 400 pixels. The cache keeps shaped words for
// the next text.
let mut cache = ShapeCache::new();
let flow = ParagraphStyle { max_width: 400.0, ..ParagraphStyle::default() };
let layout = ParagraphLayout::new(&mut cache, text, &spans, &flow);

// Draw each glyph where the layout places it.
let (width, height) = (layout.width().ceil() as usize, layout.height().ceil() as usize);
let mut image = vec![0u8; width * height];
let (mut scratch, mut outline) = (Scratch::default(), Vec::new());
for run in layout.lines().flat_map(|line| line.runs()) {
    for glyph in run.glyphs() {
        let (x, y) = (glyph.x.floor(), glyph.y.round());
        let phase = [glyph.x - x, 0.0];
        outline.clear();
        let drawn =
            run.face.raster(glyph.id, run.size, phase, Mode::None, &mut scratch, &mut outline);
        // A space has no outline.
        let Some(drawn) = drawn else { continue };
        let (area, rule) = (drawn.raster, FillRule::NonZero);
        let coverage = rasterize(area.width, area.height, rule, drawn.overlap, &outline);
        for (at, covered) in coverage.into_iter().enumerate() {
            let (row, column) = (at / area.width as usize, at % area.width as usize);
            let x = x as i32 + area.x + column as i32;
            let y = y as i32 + area.y + row as i32;
            if (0..width as i32).contains(&x) && (0..height as i32).contains(&y) {
                let pixel = &mut image[y as usize * width + x as usize];
                *pixel = pixel.saturating_add(covered);
            }
        }
    }
}
```

`atlas::GlyphCache` keeps drawn glyphs for a renderer, colour glyphs too.

## Building and testing

You need Rust 1.88 or later. `cargo build` builds FæType.

To run the tests, fetch the test data with `tools/fetch-data.sh`, then run
`cargo test --workspace --release`. [docs/testing.md](docs/testing.md) lists the
tools that the script needs and what each suite checks.

## Licence

MIT; see [LICENSE](LICENSE). [THIRD-PARTY.txt](THIRD-PARTY.txt) lists the
third-party material that FæType contains, with its licences.
