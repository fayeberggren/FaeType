# FæType

FæType is a Rust library that turns text and fonts into pixels, for Linux
first. It draws glyphs as vector paths and never runs the code that fonts can
carry. It has no dependencies but the standard library.

It goes the whole way from a string to an image:

- finds the installed fonts and picks one for each character;
- shapes text, choosing and placing the glyphs of scripts as different as
  Latin, Arabic, and Devanagari, and lays it out in lines, right-to-left text
  included;
- draws glyphs, paths, and strokes on the CPU, and has compute kernels with
  which a Vulkan renderer can fill them on the GPU;
- draws colour emoji and SVG images, or gives out the shapes of an SVG image.

[docs/design.md](docs/design.md) describes the design and what is built.

## Building and testing

You need Rust 1.88 or later. `cargo build` builds FæType.

To run the tests, fetch the test data with `tools/fetch-data.sh`, then run
`cargo test --workspace --release`. [docs/testing.md](docs/testing.md) lists the
tools that the script needs and what each suite checks.

## Licence

MIT; see [LICENSE](LICENSE). [THIRD-PARTY.txt](THIRD-PARTY.txt) lists the
third-party material that FæType contains, with its licences.
