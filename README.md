# FæType

A Rust font rendering library that draws glyphs as vector paths and never runs font code.

## Building and testing

FæType builds with `cargo build` and depends on the standard library only.
`tools/fetch-data.sh` fetches the test data, and
`cargo test --workspace --release` runs the tests, as
[docs/testing.md](docs/testing.md) describes.
[docs/design.md](docs/design.md) describes the design and what is built so
far.

## Licence

MIT; see [LICENSE](LICENSE).
