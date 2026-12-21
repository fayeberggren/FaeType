# Testing

[Design](design.md) · [Codecs](codecs.md)

FæType's tests are unit tests beside the code and data-driven suites that
read fetched test data from `target/data/`. [Tests](design.md#tests) and the
codecs' [Tests](codecs.md#tests) state what each suite must establish.

## Run the tests

1. Fetch the test data into `target/data/`:

   ```sh
   tools/fetch-data.sh
   ```

   The script needs `git`, `curl`, `tar`, libarchive's `bsdtar`, `gzip`,
   libjpeg-turbo's `djpeg`, LuaJIT, HarfBuzz 14.2 or later with its subset
   and raster libraries, and Python 3, which runs fontTools for the derived
   `bitmaps` and `math` sets only; FæType needs none of them. To fetch only
   some inputs, name them, such as `tools/fetch-data.sh ucd harfbuzz`. A
   rerun fetches only what is missing or pinned differently, and rewrites
   derived data only then, or, for the data HarfBuzz writes, when the system
   library's version, the tool that writes it, or, for the outlines, a file in
   `tests/fonts/` changes.
2. Run every suite of the workspace:

   ```sh
   cargo test --workspace --release
   ```

   SPIRV-Tools' `spirv-val`, when installed, checks the GPU kernels' modules
   under Vulkan 1.2's rules; without it those checks print
   `spirv-val not run: not installed`.

To regenerate the committed Unicode and language-tag tables from the fetched
data, run `cargo run -p ucd-gen`. With `--check`, it writes nothing and fails
when a committed table differs from what the data gives.

## Run the GPU kernels on a device

Three ignored unit tests run the GPU executor's kernels on a real GPU and
compare their cells and coverage with the CPU executor's, bit for bit.
`cargo test` skips them. To run them, name the GPU's DRM render node:

```sh
FAETYPE_TEST_GPU=/dev/dri/renderD128 cargo test --release --lib raster::gpu::tests::device -- --ignored --test-threads=1
```

`/sys/class/drm/renderD*/device` links each node to its PCI device. Without
`FAETYPE_TEST_GPU`, each test prints a line ending in
`not run: FAETYPE_TEST_GPU names no render node` and passes.

| Test | Runs |
|---|---|
| `device_1_runs_kernels_without_loops` | A kernel that does nothing, then one that copies input words and the push constants into the scratch, each with the kernels' bindings between an upload, a clear, and a copy back |
| `device_2_matches_the_cpu_on_one_small_batch` | Step 1, then one batch of a 16 px and an 8 px job |
| `device_3_matches_the_cpu_on_the_corpus` | Steps 1 and 2, then every batch of the interpreter tests |

To watch a first run step by step, run one test at a time, in order, by
appending `--exact raster::gpu::tests::device::<test>`.

The tests need `spirv-val`, which must accept every module they submit.
They load the Vulkan driver straight from its manifest in
`/etc/vulkan/icd.d`, `/usr/local/share/vulkan/icd.d`, or
`/usr/share/vulkan/icd.d`, without the Khronos loader or any layer. The
device needs Vulkan 1.3, `VK_EXT_physical_device_drm`,
`VK_KHR_global_priority`, a queue family with compute and without graphics
that takes `LOW` priority, `robustBufferAccess`, and `synchronization2`.

They bound what they can do to the GPU and the desktop on it:

- The interpreter runs each batch before the device does. The batch goes
  to the device only when every invocation ends within the interpreter's
  step limit without an out-of-bounds access, a race, or an operation Vulkan
  leaves undefined, and matches the CPU. A batch above 2²⁸ interpreted
  instructions, or a dispatch above 128 workgroups, fails the test before
  it reaches the device.
- Work goes to one queue of the compute-only family, never to the graphics
  queue a compositor renders on. Its `LOW` priority only orders its jobs
  after others still waiting for the hardware.
- A submission that has not finished 500 ms after it started, a failed
  submission, or a lost device aborts the process, and a watchdog thread
  aborts it when any call into the driver outlives its limit. Nothing in
  the process can stop a hung job on the GPU: the kernel driver's job
  timeout resets the queue, 2 s on amdgpu, per queue where the firmware
  supports it.

Run them cut off from the desktop session, with `WAYLAND_DISPLAY`,
`WAYLAND_SOCKET`, `DISPLAY`, and `XAUTHORITY` unset, so neither the tests
nor the driver can reach a display server, and check `journalctl -k` after
each test. If it shows a new timeout, ring reset, GPU reset, page fault, or
`MES` failure, stop and reboot before you use the GPU for anything
demanding: on Linux 7.3's amdgpu the firmware can stay unresponsive after
a reset that reported success, and a full reset leaves freed video memory
uncleared until a reboot.

## Suites

| Suite | Checks | Data |
|---|---|---|
| Unit tests (`src/`) | Each module's behaviour; the GPU kernels' SPIR-V through `spirv-val` and an interpreter, against the CPU executor, and, when asked for, on a device ([above](#run-the-gpu-kernels-on-a-device)); the device tests' Vulkan structure layouts and enumerants, driver-manifest reading, and echo kernel, and their watchdog's abort in a child process of the test binary; the shared cache's strike files in temporary directories, with publisher processes and a process that never opens the cache run as child processes of the test binary, the latter watched through inotify | `tests/fonts/`; `harfbuzz`, `katex`, `ucd`, and `ms-font-tools` where the Test data table names a unit test; without them, those of the first two print `not run`, and those of the last two pass without a line |
| `tests/unicode.rs` | `src/unicode/` against the UCD conformance files | `ucd` |
| `tests/compression.rs` | DEFLATE, zlib, gzip, and Brotli streams, whole and in pieces | `pngsuite`, `brotli`, the derived `gzip` streams |
| `tests/images.rs` | PNG and JPEG decoding against reference pixels | `pngsuite` with `tests/data/pngsuite-rgba.gz`, `libjpeg-turbo`, `jpeg-decoder`, the derived `djpeg` references |
| `tests/codec_fuzz.rs` | Seeded mutation fuzzing of every decoder, a fixed iteration count each | The codec corpora |
| `tests/outlines.rs` | Outlines and advances against HarfBuzz, the overlap test against a brute-force test, WOFF and WOFF2 against their TTF builds, and every real glyph within the decoder-work, flattening, overlap-test, and fill-work limits with a margin, filled and stroked at 8 to 4.096 px, each raster's overlap test, flattening, and weighted work within its caps and drain with a margin, and no face's levels moved | `harfbuzz`, `katex`, the derived `outlines`, `tests/fonts/`, `color-fonts`, `noto-emoji` |
| `tests/font_fuzz.rs` | Seeded mutation fuzzing of face opening, outlines, rasters, grid fitting (no horizontal movement, at most 1 px vertically), colour glyphs (COLR pictures and colour bitmaps) and colour presence, EBDT bitmaps, metrics, names, and character mapping, `MATH` tables with stretching, and that a WOFF or WOFF2 face decoded in part (`container::tables`) gives the whole face's tables and lengths, and `BASE` tables with baselines | `tests/fonts/`, then `harfbuzz`, `katex`, and `color-fonts` |
| `tests/fitting.rs` | Grid fitting of 26 faces at 9–23 ppem: movement limits, whole-pixel stems and zones, validation clamps, repeatability; prints refit rates | `katex`, `harfbuzz`, `tests/fonts/` |
| `tests/baselines.rs` | `BASE` tables: every baseline's coordinate or absence and the min/max extents per language for each listed script, `DFLT`, and an unlisted script against HarfBuzz, and each axis's baseline tags and scripts against the reference tool's reading of the table, at the default location, the named instances, and the axis extremes | `harfbuzz`, the derived `baselines` |
| `tests/math.rs` | `MATH` constants, glyph info, kern lists, constructions, and device tables against fontTools; `stretch` of parentheses, brackets, braces, radicals, and arrows at 20 sizes against assemblies built from the font data | `stix-two`, `lm-math`, `harfbuzz`, the derived `math` |
| `tests/color.rs` | COLR glyphs against an `f64` evaluation, the variable font against HarfBuzz's instances, and every colour glyph of the emoji fonts within the decoding-work cap at 20, 256, 1.024, and 4.096 px, and each of its fills and clips within the paint fill-work limit at ten sizes from 8 to 4.096 px; every picture of those glyphs and of HarfBuzz's SVG-in-OpenType test fonts within the picture's work limit with a margin at 8 to 1.024 px; every colour glyph of Noto Color Emoji's COLRv1 and CBDT builds drawn through the atlas as rendered directly, and the first 8 of each whose 300 px pictures pass an entry kept as images | `color-fonts`, the derived `colr-instances`, `noto-emoji`, `harfbuzz` |
| `tests/svg.rs` | resvg's test documents against its reference images within the tolerance model of design.md's Tests, every stroke of theirs within the paint fill-work limit with a margin at 8 to 4.096 px, and every one within the picture's work limit with a margin at 8 to 1.024 px; HarfBuzz's SVG-in-OpenType fonts | `resvg`, `harfbuzz` |
| `tests/svg_fuzz.rs` | Seeded mutation fuzzing of SVG parsing and drawing | `resvg` |
| `tests/bitmaps.rs` | CBDT and sbix strike records against fontTools; strike choice, pixels, and placement | `harfbuzz`, the derived `bitmaps` |
| `tests/shaping.rs` | Shaping against HarfBuzz's expected output | `harfbuzz` |
| `tests/layout.rs` | Paragraph layout through the UCD's line-break and bidi files, its invariants, fallback, ligature carets; runs of Latin, Han, and Devanagari sharing a line by their baselines; re-breaking at every width, equal to a new layout (`ParagraphLayout ==`); colour spans; presentation order (22 clusters, including a span's own face keeping text-presented emoji characters); UTS #51 `emoji-test.txt` in Noto's COLRv1 and CBDT builds; family-list styles, including a collection with no face that loads and an NFD cluster that discovery's fallback covers in NFC | `ucd`, `emoji`, `noto-emoji`, `harfbuzz`, `tests/fonts/` |
| `tests/simd.rs` | Every SIMD kernel the CPU runs against the scalar resolve, byte for byte, on every glyph of the corpus, single-sampled and supersampled, under both fill rules, into padded rows and rows without gaps, the latter by its clearing resolve too, which must leave the cells 0: whole jobs at 8 to 160 px, strip jobs from their gap windings at 600 px; and against the scalar lines, line for line with the same work, within no limit and within the fill's | `harfbuzz`, `katex`, `color-fonts`, `noto-emoji`, `tests/fonts/` |
| `tests/budgets/` | Each row of design.md's Budgets: its P99 of retired user-space instructions against its ceiling and its measured value in `tests/data/budgets.txt`, in release builds | `harfbuzz`, `katex`, `stix-two`, `lm-math`, `noto-emoji`, `color-fonts` |
| `tools/ucd-gen/tests/regenerate.rs` | Regenerating the tables gives the committed files byte for byte | `ucd`, `icu`, `harfbuzz`, `ms-font-tools` |
| `ucd-gen` unit tests | The generator's parsers and trie | None |

Every suite in `tests/` and `regenerate.rs` is a `harness = false` target. It
prints its counts, such as
`shaping: <passed> passed, <failed> failed, <not run> not run`, or one line
per conformance file in `tests/unicode.rs`, such as
`unicode: NormalizationTest.txt: 1.115.081 cases pass`, and exits with a
failure status when a case fails. Its counts and figures group thousands with
full stops and take a decimal comma. When its data is absent, it prints
`<suite>: not run: …`, naming the missing input, and exits with status 0, so
a passing run without data shows "not run" rather than a pass count.
`tests/shaping.rs` also prints one `not run` line per exclusion reason with
its count. `tests/font_fuzz.rs` always runs its seeds from `tests/fonts/`.

Every build of the workspace for x86-64 targets `x86-64-v2`
(`.cargo/config.toml`). `tests/budgets/` measures the level its build
targets and prints the other one as not run: `cargo test --release --test
budgets` measures `x86-64-v2`, and

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release --test budgets --target-dir target/x86-64-v3
```

measures `x86-64-v3`, in a target directory of its own so that the
`x86-64-v2` build stays. It prints each row's P99 with the mean of each part
of its samples, then the rows of `tests/data/budgets.txt` this run
measured, as plain integers to copy into the file. In a debug build, where
the kernel refuses or multiplexes the instruction counter, or where the
counter counts nothing on the core it runs on (such as a little core of an
ARM CPU whose big cores' PMU takes the event: pin the run to the big cores
with `taskset`), it prints `budgets: not run: …` before any row and exits
with status 0. On AArch64, the plain build measures `armv8-a` and
`RUSTFLAGS="-C target-feature=+dotprod,+fp16" cargo test --release --test
budgets --target-dir target/armv8.2-a` measures `armv8.2-a`. The file holds
for the Rust toolchain and C library it names; after an update of either,
or a change to a measured row's code, run each level's command three
times, keep each row's highest value, and update the factors of design.md's
Budgets Measured columns and its Status row.

For an ARM machine without a Rust toolchain, build the test executables on
x86-64 with the AArch64 target and a cross linker, each level in a target
directory of its own; Cargo prints each executable's path:

```sh
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
cargo test --workspace --release --no-run --target aarch64-unknown-linux-gnu
RUSTFLAGS="-C target-feature=+dotprod,+fp16" cargo test --workspace --release --no-run --target aarch64-unknown-linux-gnu --target-dir target/armv8.2-a
```

An executable keeps the absolute paths of the build (`CARGO_MANIFEST_DIR`,
`CARGO_TARGET_TMPDIR`, and the regeneration test's `CARGO_BIN_EXE_ucd-gen`),
so copy to the same paths on the ARM machine the checkout with
`target/data/`, the executables, and from each target directory
`aarch64-unknown-linux-gnu/release/ucd-gen` and an
`aarch64-unknown-linux-gnu/tmp/`. Run each executable from its package's
directory, as Cargo does, pinned to the big cores. Doc tests are not built
this way.

## Test data

The repository commits the test fonts, the reference pixels of
`tests/data/pngsuite-rgba.gz`, the tables generated from fetched data, and
the measured budgets of `tests/data/budgets.txt`, never a fetched corpus.
Third-party material that FæType contains is listed with its licence in
`THIRD-PARTY.txt`.

| Committed | Content | Licence |
|---|---|---|
| `tests/fonts/ComicMono.ttf`, `ComicMono-Bold.ttf` | Comic Mono, opened by unit tests and seeding font fuzzing | MIT (`tests/fonts/ComicMono-LICENSE.txt`) |
| `tests/fonts/ComicNeue-Regular.ttf`, `ComicNeue-Bold.ttf` | Comic Neue, the same | OFL 1.1 (`tests/fonts/ComicNeue-OFL.txt`) |
| `tests/data/pngsuite-rgba.gz` | libpng 1.6.59's decoding of every PngSuite image it accepts, the PNG references of `tests/images.rs` | PngSuite's free-use notice |

`tools/fetch-data.sh` fetches each input that `tools/fetch-data.lock` pins
into `target/data/<name>/`: a git repository by shallow clone at its pinned
commit, checked out only at the listed paths, or a single file by `curl`,
checked against its SHA-256 and unpacked when it is a `.tgz` or `.zip` archive,
a `.zip` that names a member by an absolute path or through `..`, or holds a
link, refused.

| Input | Source | Licence | Used by |
|---|---|---|---|
| `ucd` | The Unicode Character Database 18.0.0 and its conformance files, `unicode.org/Public/18.0.0/ucd/` | Unicode License v3 | `tools/ucd-gen/`, `tests/unicode.rs`, `tests/layout.rs`, `src/shape/arabic.rs`'s unit test |
| `emoji` | UTS #51 18.0's `emoji-test.txt`, `unicode.org/Public/18.0.0/emoji/` | Unicode License v3 | `tests/layout.rs` |
| `icu` | ICU 79.1's dictionary sources for Thai, Lao, Khmer, and Burmese, unicode-org/icu `icu4c/source/data/brkitr/dictionaries/` | ICU's `LICENSE` | `tools/ucd-gen/` |
| `harfbuzz` | harfbuzz/harfbuzz at `6aa278829ef3`: `test/api/fonts/`, `test/shape/data/`, `src/hb-ot-tag-table.hh`, and the glyph-name tables `src/hb-ot-post-macroman.hh` and `src/hb-ot-cff1-std-str.hh` | MIT (`COPYING`); each font under its own licence | `tests/outlines.rs`, `tests/baselines.rs`, `tests/color.rs`, `tests/font_fuzz.rs`, `tests/bitmaps.rs`, `tests/shaping.rs`, `tests/layout.rs`, `tests/fitting.rs`, `tools/ucd-gen/`, `tests/math.rs`, `tests/svg.rs`, `src/raster/gpu/tests.rs`, `src/face.rs`'s unit tests, `src/discovery/tests.rs`, `tests/simd.rs`, `tests/budgets/` |
| `katex` | KaTeX 0.16.22's fonts, each in TTF, WOFF, and WOFF2, KaTeX/KaTeX `fonts/` | OFL 1.1 | `tests/outlines.rs`, `tests/font_fuzz.rs`, `tests/fitting.rs`, `src/raster/gpu/tests.rs`, `tests/simd.rs`, `tests/budgets/`, `src/discovery/tests.rs` |
| `color-fonts` | googlefonts/color-fonts at `e830e042b0e9`: `fonts/test_glyphs-glyf_colr_1*.ttf`, the noto, noto_flags, and twemoji COLRv1 builds in glyf, CFF, and CFF2, `glyph_descriptions.md`, `config/test_glyphs-glyf_colr_1.py` | Apache 2.0 (`LICENSE`) | `tests/color.rs`, `tests/font_fuzz.rs`, `tests/outlines.rs`, `tests/simd.rs`, `tests/budgets/` |
| `noto-emoji` | googlefonts/noto-emoji at v2.051 (`8998f5dd6834`): `fonts/Noto-COLRv1.ttf`, `fonts/NotoColorEmoji.ttf`, `fonts/LICENSE` | OFL 1.1 | `tests/color.rs`, `tests/outlines.rs`, `tests/layout.rs`, `tests/simd.rs`, `tests/budgets/` |
| `resvg` | linebender/resvg 0.50.0: `crates/resvg/tests/tests/`, `resources/` | MIT or Apache-2.0 | `tests/svg.rs`, `tests/svg_fuzz.rs` |
| `ms-font-tools` | microsoft/font-tools at `27a31fa6e5ba`: `USE/IndicShapingInvalidCluster.txt`; at `9dcd14bcc9d9`: `USE/IndicSyllabicCategory-Additional.txt`, `USE/IndicPositionalCategory-Additional.txt` | MIT | `src/shape/vowel.rs`'s unit test; `tools/ucd-gen/` |
| `fonttools` | fontTools 4.68.0, fonttools/fonttools `Lib/` | MIT | `tools/bitmap-reference.py`, `tools/math-reference.py` |
| `stix-two` | STIX Two Math 2.13 b171, stipub/stixfonts at `744a22a4dd62`: `fonts/static_otf/STIXTwoMath-Regular.otf`, `OFL.txt` | OFL 1.1 | `tests/math.rs`, `tests/budgets/` |
| `lm-math` | Latin Modern Math 1.959, GUST's `latinmodern-math-1959.zip`, unpacked | GUST Font License, an instance of LPPL 1.3c (`doc/GUST-FONT-LICENSE.txt`) | `tests/math.rs`, `tests/budgets/` |
| `pngsuite` | PngSuite, the full suite, `www.schaik.com/pngsuite/PngSuite-2017jul19.tgz`; it holds no `cICP` images | PngSuite's free-use notice | `tests/images.rs`, `tests/compression.rs`, `tests/codec_fuzz.rs` |
| `brotli` | google/brotli `tests/testdata` | MIT | `tests/compression.rs`, `tests/codec_fuzz.rs` |
| `libjpeg-turbo` | libjpeg-turbo `testimages/` | IJG and BSD-3-Clause | `tests/images.rs`, `tests/codec_fuzz.rs` |
| `jpeg-decoder` | image-rs/jpeg-decoder `tests/reftest/images/`: progressive, restart, greyscale, non-interleaved, RGB, and YCCK files, with their sources in that directory's `README.md` | MIT or Apache 2.0 for the repository; each image as its source states | `tests/images.rs`, `tests/codec_fuzz.rs` |

The script then writes data derived from the inputs, each set rewritten
when an input it reads was fetched, and a set HarfBuzz writes also when the
system library's version or its tool's SHA-256, and for `outlines` the
SHA-256 of `tests/fonts/`'s files, differs from those its `.done` marker
records:

| Derived | Content | Written by | Used by |
|---|---|---|---|
| `gzip` | `gzip -1` to `-9` of Brotli's uncompressed test files, libjpeg-turbo's test images, and PngSuite | `gzip` | `tests/compression.rs`, `tests/codec_fuzz.rs` |
| `djpeg` | Every fetched JPEG decoded with `djpeg -dct int`, its default upsampling, as PNM; a file djpeg rejects gets no reference | libjpeg-turbo's `djpeg` | `tests/images.rs` |
| `outlines` | HarfBuzz's drawing of every glyph of HarfBuzz's API test fonts and of `tests/fonts/`, at the default location, each named instance, and each axis's extremes | `tools/outline-reference.lua` under LuaJIT, through the system HarfBuzz library | `tests/outlines.rs` |
| `baselines` | HarfBuzz's `hb_ot_layout_get_baseline` and `hb_ot_layout_get_font_extents`, with each axis's baseline tags and scripts read from the table, for every HarfBuzz API test font, in-house shaping font, and text-rendering-tests font with a `BASE` table, at the default location, each named instance, and each axis's extremes, in font units to 1/64 | `tools/base-reference.lua` under LuaJIT, through the system HarfBuzz library | `tests/baselines.rs` |
| `bitmaps` | fontTools' records of every CBDT and sbix strike of HarfBuzz's API test fonts and in-house shaping fonts | `tools/bitmap-reference.py` under `python3 -I` | `tests/bitmaps.rs` |
| `colr-instances` | HarfBuzz's static instances of the variable COLRv1 test font at each axis extreme, each kept only when HarfBuzz draws every glyph of it as it draws the variable font there; where a rotation past ±360° stops that, instances where each rotated glyph has turned whole turns back, which `stand-ins.txt` pairs with the extreme and the glyphs each stands in for; else halfway, or none where that fails too | `tools/colr-instances.lua` under LuaJIT, through the system HarfBuzz library and its subset and raster libraries | `tests/color.rs` |
| `math` | fontTools' reading of the `MATH` tables of STIX Two Math, Latin Modern Math, and HarfBuzz's MATH test fonts, the variable one at its axes' extremes, all at their maxima, and halfway | `tools/math-reference.py` under `python3 -I` | `tests/math.rs` |

The zlib streams of `tests/compression.rs` come from PngSuite's
compression-level images (`z00`, `z03`, `z06`, `z09`) themselves.

To add test data, add a pinned line to `tools/fetch-data.lock` and rerun
`tools/fetch-data.sh` with its name.
