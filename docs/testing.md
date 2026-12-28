# Testing

[Design](design.md) · [Codecs](codecs.md)

FæType has unit tests beside the code, and suites in `tests/` that read fetched
test data from `target/data/`. What each suite must establish is in
[Tests](design.md#tests), and for the codecs in [Tests](codecs.md#tests).

## Run the tests

`tools/fetch-data.sh` needs these tools. FæType itself needs none of them:

| Tool | For |
|---|---|
| `git`, `curl`, `tar`, libarchive's `bsdtar`, `gzip` | Fetching and unpacking |
| libjpeg-turbo's `djpeg` | The JPEG references |
| LuaJIT, and HarfBuzz 14.2 or later with its subset and raster libraries | The data that HarfBuzz writes |
| Python 3, which runs fontTools | The derived `bitmaps` and `math` sets only |

1. Fetch the test data into `target/data/`:

   ```sh
   tools/fetch-data.sh
   ```

   To fetch only some inputs, name them, such as
   `tools/fetch-data.sh ucd harfbuzz`. A rerun fetches only what is missing or
   pinned differently ([Test data](#test-data)).

2. Run every suite of the workspace:

   ```sh
   cargo test --workspace --release
   ```

   It also compiles the [README](../README.md#example)'s example as a doc test,
   which does not run, since what it draws depends on the installed fonts.

   SPIRV-Tools' `spirv-val`, when installed, checks the GPU kernels' modules
   under Vulkan 1.2's rules. Without it those checks print
   `spirv-val not run: not installed`.

To regenerate the committed tables of Unicode, the shaper's syllables, and the
language tags from the fetched data, run
`cargo run --release -p ucd-gen`. With `--check`,
it writes nothing and fails when a committed table differs from what the data
gives.

### Read the results

Every suite in `tests/` but `tests/documents.rs`, and `regenerate.rs`, is its
own program (`harness = false`):

- It prints its counts, such as
  `shaping: <passed> passed, <failed> failed, <not run> not run`.
  `tests/unicode.rs` prints one line per conformance file, such as
  `unicode: NormalizationTest.txt: 1.115.081 cases pass`. Counts group thousands
  with full stops, and figures take a decimal comma.
- It exits with a failure status when a case fails.
- When its data is absent, it prints `<suite>: not run: …`, naming the missing
  input, and exits with status 0. So a passing run without data shows "not run"
  rather than a pass count.
- `tests/shaping/` also prints one `not run` line per exclusion reason, with its
  count.
- `tests/font_fuzz.rs` always runs its seeds from `tests/fonts/` and the font it
  builds, and `tests/fuzz/` its texts in the fonts of `tests/`.

## Run the GPU kernels on a device

Three ignored unit tests run the GPU executor's kernels on a real GPU (or on
software Vulkan) and compare their cells and coverage with the reference's, the
same arithmetic in plain code (`src/raster/reference.rs`), bit for bit.
`cargo test` skips them. To run them on a hardware GPU, name the GPU's render
node, its device file for work without a display:

```sh
FAETYPE_TEST_GPU=/dev/dri/renderD128 cargo test --release --lib raster::gpu::tests::device -- --ignored --test-threads=1
```

`/sys/class/drm/renderD*/device` links each node to its PCI device. To run them
on software Vulkan (`lavapipe`, without touching any hardware GPU):

```sh
FAETYPE_TEST_GPU=cpu cargo test --release --lib raster::gpu::tests::device -- --ignored --test-threads=1
```

Add `FAETYPE_TEST_GPU_VALIDATE=1` with `FAETYPE_TEST_GPU=cpu` to enable
`VK_LAYER_KHRONOS_validation` and fail on any validation error:

```sh
FAETYPE_TEST_GPU=cpu FAETYPE_TEST_GPU_VALIDATE=1 cargo test --release --lib raster::gpu::tests::device -- --ignored --test-threads=1
```

Without `FAETYPE_TEST_GPU`, each test prints a line ending in
`not run: FAETYPE_TEST_GPU names no render node` and passes.

| Test | Runs |
|---|---|
| `device_1_runs_kernels_without_loops` | A kernel that does nothing, then one that copies input words and the push constants into the scratch, each with the kernels' bindings between an upload, a clear, and a copy back |
| `device_2_matches_the_reference_on_one_small_batch` | Step 1, then one batch of a 16 px and an 8 px job |
| `device_3_matches_the_reference_on_the_corpus` | Steps 1 and 2, then every batch of the interpreter tests |

To watch a first run step by step, run one test at a time, in order, by
appending `--exact raster::gpu::tests::device::<test>`.

The tests need:

- `spirv-val`, which must accept every module they submit;
- on a DRM render node:
  - the Vulkan driver's manifest in `/etc/vulkan/icd.d`,
    `/usr/local/share/vulkan/icd.d`, or `/usr/share/vulkan/icd.d`. The tests
    load the driver straight from it, without the Khronos loader or any layer
    (and refuse `FAETYPE_TEST_GPU_VALIDATE=1`);
  - a device with Vulkan 1.3, `VK_EXT_physical_device_drm`,
    `VK_KHR_global_priority`, `robustBufferAccess`, `synchronization2`, and a
    queue family with compute and without graphics that takes `LOW` priority;
- with `FAETYPE_TEST_GPU=cpu`:
  - a Mesa `lavapipe` manifest (`lvp_icd*.json`, from `vulkan-swrast`) in the
    same system directories. If none is installed, the tests fail naming
    `vulkan-swrast` and `lvp_icd` and never fall back to a hardware GPU;
  - a `VK_PHYSICAL_DEVICE_TYPE_CPU` device with Vulkan 1.3,
    `robustBufferAccess`, `synchronization2`, and any queue family with
    `VK_QUEUE_COMPUTE_BIT` (no DRM render node, `VK_EXT_physical_device_drm`,
    `VK_KHR_global_priority`, or compute-only family is required);
  - with `FAETYPE_TEST_GPU_VALIDATE=1`, `libvulkan.so.1` and
    `VK_LAYER_KHRONOS_validation`. The tests restrict `VK_DRIVER_FILES` to the
    `lvp_icd*.json` manifests, clear conflicting loader overrides
    (`VK_ADD_DRIVER_FILES`, `VK_ICD_FILENAMES`, driver and layer overrides),
    and disable implicit layers (`~implicit~` and `NODEVICE_SELECT=1`) before
    loading `libvulkan.so.1` (requiring `--test-threads=1` or a single
    `--exact` test when the environment is not already locked down), enable
    `VK_EXT_debug_utils`, print validation warnings and errors to standard
    error, and fail the test on any validation error.

They bound what they can do to the GPU and the desktop on it:

- The interpreter runs each batch before the device does. The batch goes
  to the device only when every invocation ends within the interpreter's
  step limit without an out-of-bounds access, a race, or an operation Vulkan
  leaves undefined, and matches the CPU. A batch above 2²⁸ interpreted
  instructions, or a dispatch above 128 workgroups, fails the test before
  it reaches the device.
- On a DRM render node, work goes to one queue of the compute-only family,
  never to the graphics queue a compositor renders on. Its `LOW` priority only
  orders its jobs after others still waiting for the hardware.
- A submission that has not finished 500 ms after it started on hardware (or
  60 s on software Vulkan), a failed submission, or a lost device aborts the
  process, and a watchdog thread aborts it when any call into the driver
  outlives its limit. Nothing in the process can stop a hung job on the GPU:
  the kernel driver's job timeout resets the queue, 2 s on amdgpu, per queue
  where the firmware supports it.

Run them cut off from the desktop session, with `WAYLAND_DISPLAY`,
`WAYLAND_SOCKET`, `DISPLAY`, and `XAUTHORITY` unset, so that neither the tests
nor the driver can reach a display server.

The limits count wall-clock time, so other work can make a test abort: the
driver moves its thread from one CPU to the next as it compiles, also to CPUs
that `taskset` rules out, and waits there for its turn. On a busy machine give
the tests precedence, as `systemd-run --user --scope -p CPUWeight=10000` does.

Check `journalctl -k` after each test. If it shows a new timeout, ring reset,
GPU reset, page fault, or `MES` failure (the GPU's scheduling firmware), stop
and reboot before you use the GPU for anything demanding. On Linux 7.3's amdgpu
that firmware can stay unresponsive after a reset that reported success, and a
full reset leaves freed video memory uncleared until a reboot.

## Suites

| Suite | Checks | Data |
|---|---|---|
| Unit tests (`src/`) | Each module's behaviour ([below](#unit-tests)) | `tests/fonts/`, and `harfbuzz`, `katex`, and `ucd` where the [Test data](#test-data) table names a unit test |
| `tests/unicode.rs` | `src/unicode/` against the conformance files of the Unicode Character Database (UCD) | `ucd` |
| `tests/compression.rs` | DEFLATE, zlib, gzip, and Brotli streams, whole and in pieces, and that the encoders' streams decode and are no larger than `gzip -9`'s | `pngsuite`, `brotli`, the derived `gzip` streams |
| `tests/images.rs` | PNG and JPEG decoding against reference pixels | `pngsuite` with `tests/data/pngsuite-rgba.gz`, `libjpeg-turbo`, `jpeg-decoder`, the derived `djpeg` references |
| `tests/containers.rs` | Every test font to WOFF and WOFF2 and back ([below](#font-files)) | `tests/fonts/`, and every font in `target/data/` |
| `tests/codec_fuzz.rs` | Every codec on mutated input, from fixed seeds and for a fixed number of iterations each | The codec corpora |
| `tests/outlines.rs` | Outlines, advances, and vertical origins against HarfBuzz, the union of overlapping contours against the windings, WOFF and WOFF2 against their TTF builds, and `CFF ` tables alone against their OTFs. The limits on real glyphs ([below](#real-fonts-against-the-limits)) | `harfbuzz`, `katex`, the derived `outlines`, `tests/fonts/`, `color-fonts`, `noto-emoji`, `stix-two`, `lm-math` |
| `tests/raster.rs` | CPU coverage against the exact area that the same lines fill of each pixel ([below](#rasters-against-the-exact-area)) | `harfbuzz`, `katex`, `color-fonts`, `noto-emoji`, `noto`, `noto-cjk`, `tests/fonts/` |
| `tests/accuracy.rs` | Letters and icons against the exact area that their curves fill of each pixel, no worse than the recorded errors ([below](#accuracy)) | `katex`, `lm-math`, `stix-two`, `source-sans`, `noto`, `noto-cjk`, `noto-emoji`, `color-fonts`, `lucide`, `tests/fonts/`, `tests/data/accuracy.txt` |
| `tests/golden/` | The pixels of every glyph of a pinned corpus against recorded hashes, and fonts with their hinting instructions against the same fonts without them ([below](#golden-coverage)) | `harfbuzz`, `katex`, `stix-two`, `lm-math`, `noto`, `noto-cjk`, `source-sans`, `noto-emoji`, `color-fonts`, `tests/fonts/`, `tests/data/golden.txt` |
| `tests/masters.rs` | The named instances of a variable font, in TrueType and CFF2 outlines, against the static fonts that its makers build | `source-sans` |
| `tests/icons.rs` | The outline and raster of every Lucide icon's stroke, and the picture of each document, against the area that a round pen sweeps over | `lucide` |
| `tests/font_fuzz.rs` | Everything that reads a font, on mutated fonts from fixed seeds ([below](#font-fuzzing)) | `tests/fonts/` and a font it builds, then `harfbuzz`, `katex`, and `color-fonts` |
| `tests/convert.rs` | Fonts, and their `CFF ` tables alone, converted to the other kind of outlines and back, against the fonts as they were. Font files and directories that you name as arguments take the place of its data | `harfbuzz`, `katex`, `color-fonts`, `noto-emoji`, `lm-math`, `stix-two`, `tests/fonts/` |
| `tests/fitting.rs` | Grid fitting of 26 faces at 9–23 ppem: movement limits, whole-pixel stems and zones, validation clamps, and repeatability. It prints refit rates | `katex`, `harfbuzz`, `tests/fonts/` |
| `tests/baselines.rs` | `BASE` tables against HarfBuzz and the reference tool's reading of them ([below](#baselines)) | `harfbuzz`, the derived `baselines` |
| `tests/math.rs` | `MATH` constants, glyph information, kern lists, constructions, and device tables against fontTools. `stretch` of parentheses, brackets, braces, radicals, and arrows at 20 sizes against assemblies built from the font data | `stix-two`, `lm-math`, `harfbuzz`, the derived `math` |
| `tests/color.rs` | COLR glyphs against an `f64` evaluation, and the variable font against HarfBuzz's instances. The limits on real pictures ([below](#real-fonts-against-the-limits)). Colour glyphs through the atlas ([below](#colour-glyphs-through-the-atlas)) | `color-fonts`, the derived `colr-instances`, `noto-emoji`, `harfbuzz` |
| `tests/svg.rs` | resvg's test documents against its reference images, within the tolerances of design.md's [Tests](design.md#tests), and against the limits ([below](#real-fonts-against-the-limits)). HarfBuzz's SVG-in-OpenType fonts. Pictures drawn from a document's list of shapes, and from its coverage in one colour | `resvg`, `harfbuzz`, `lucide` |
| `tests/svg_fuzz.rs` | SVG parsing, drawing, pictures in one colour, and lists of shapes on mutated documents from fixed seeds | `resvg` |
| `tests/bitmaps.rs` | CBDT and sbix strike records against fontTools, and strike choice, pixels, and placement | `harfbuzz`, the derived `bitmaps` |
| `tests/shaping/` | Shaping, and the glyph names it prints, against the output that the cases expect ([below](#the-shapers-cases)), that a run cut before any cluster without `unsafe_to_break` gives the same glyphs, and that each case comes out the same with a new face and behind any other of its font | `harfbuzz`, `tests/data/shaping/` |
| `tests/documents.rs` | That the sections and rules which the shaper's code and cases cite, and the links in `docs/`, are there | None |
| `tests/hostile/` | Shaping with fonts built in code, and texts chosen, to make it slow: the glyphs and, where the instruction counter opens, that a character retires no more instructions as the text grows or the font asks for more | None |
| `tests/fuzz/` | Random texts, shaped and laid out, and random outlines about their limits, from fixed seeds ([below](#random-texts-and-outlines)) | `tests/fonts/`, `tests/data/shaping/`, then `harfbuzz` and `noto-emoji` |
| `tests/layout.rs` | Paragraph layout ([below](#layout)) | `ucd`, `emoji`, `noto-emoji`, `harfbuzz`, `tests/fonts/` |
| `tests/simd.rs` | The cells at each level that the CPU runs against the reference ([below](#simd-kernels)) | `harfbuzz`, `katex`, `color-fonts`, `noto-emoji`, `tests/fonts/` |
| `tests/dispatch.rs` | That the paint pipeline's loops over pixels run AVX2 where the CPU has it, in release builds for a lower CPU level, by the instructions they retire | None |
| `tests/budgets/` | Each row of design.md's [Budgets](design.md#budgets): its P99 of retired user-space instructions against its ceiling and its measured value in `tests/data/budgets.txt`, in release builds | `harfbuzz`, `katex`, `stix-two`, `lm-math`, `noto-emoji`, `color-fonts`, `source-han-sans` |
| `tools/ucd-gen/tests/regenerate.rs` | Regenerating the tables gives the committed files byte for byte | `ucd`, `words`, `alt`, `ms-font-tools`, `languages` |
| `ucd-gen` unit tests | The generator's parsers, trie, boundary rules, and syllables | None |

### Unit tests

Beyond their module's behaviour, the unit tests check:

- the GPU kernels' SPIR-V through `spirv-val` and an interpreter, against the
  reference, and, when asked for,
  [on a device](#run-the-gpu-kernels-on-a-device);
- the device tests' own parts: their Vulkan structure layouts and enumerants,
  driver-manifest reading, and echo kernel, and their watchdog's abort, in a
  child process of the test binary;
- the shared cache's strike files, in temporary directories. Processes that
  publish and a process that never opens the cache run as child processes of
  the test binary, and inotify watches the latter;
- 100 random strokes against the stroke by its definition, and, when asked for,
  3.000.

`cargo test` skips the sweep of 3.000 strokes. To run it:

```sh
cargo test --release --lib stroke::tests::covers_many -- --ignored
```

A unit test whose data is absent prints a line with `not run: target/data/…`,
naming the missing input, and passes. `cargo test` hides whatever else a passing
unit test prints, such as `spirv-val not run`. To see those lines too, add
`-- --nocapture`.

### Real fonts against the limits

These checks show how far real fonts and documents stay under FæType's limits.
Each fails when a margin falls below its floor. `tests/outlines.rs` checks at
the default location and at 16 places inside each design space, and the
decoder work at the axes' extremes and named instances as well:

| Suite | What must keep its margin | Sizes, px |
|---|---|---|
| `tests/outlines.rs` | Each script's reference characters for grid fitting under their decoder-work limit | |
| `tests/outlines.rs` | Every real glyph under the decoder-work, flattening, and fill-work limits, filled and stroked | 8 to 4.096 |
| `tests/outlines.rs` | Each raster's flattening under its cap | 8 to 4.096 |
| `tests/color.rs` | Every colour glyph of the emoji fonts, and of the variable COLR fonts at each axis's extremes, each named instance, and 16 places inside each design space, under the decoding-work cap | 20, 256, 1.024, and 4.096 |
| `tests/color.rs` | Every picture of those glyphs and of HarfBuzz's SVG-in-OpenType test fonts under the picture's work limit | 8 to 1.024, and within the limit itself at 2.048 |
| `tests/svg.rs` | Every one of resvg's documents under the picture's work limit | 8 to 1.024 |

### Rasters against the exact area

`tests/raster.rs` computes in `f64` the exact area that contours fill of each
pixel. Coverage must lie within 1/255 of it. A raster drawn from the contours'
union may be off by 1/255 more for each line in a pixel, since the lines'
crossings are rounded, and one drawn four times as large by 1/16 of a pixel for
each of its subcells that two lines cross. It compares:

- 100.000 random sets of one to three contours, most of them overlapping pairs,
  under both fill rules, whole and cut by the raster's sides, as their union and
  four times as large;
- every glyph of the corpus at 16 px and a quarter-pixel phase, at the default
  location, each axis's extremes, each named instance, and 16 places inside each
  design space;
- those glyphs grid-fitted at the default location, against the lines that draw
  them.

### Accuracy

`tests/accuracy.rs` measures how near drawings come to their shapes. It computes
the exact area that a shape's curves fill of each pixel, cut in `f64` into lines
that stay within 1/4.096 px of them, overlapping contours as their union. For
each curve through a pixel, that area is off by under a tenth of a level. The
suite's errors, unlike those of `tests/raster.rs`, also hold what flattening,
rounding, and supersampling cost. It draws, at 8, 12, 16, 24, 48, 96, and 288 px
and four positions within a pixel:

- 64 glyphs of each of 17 faces, unfitted against the outline, and grid-fitted
  against the fitted outline. Source Sans is variable and also drawn at the
  greatest value of its axes, and the glyphs of the two emoji fonts are the
  shapes that their pictures consist of;
- 64 of Lucide's icons, the curves of each as one path of an SVG document,
  filled, and stroked with a round pen.

`tests/data/accuracy.txt` holds a line for each face, kind of drawing, and size.
Its three figures are errors in levels of 255, over the pixels that an edge
crosses: the mean, the one that a hundredth of the pixels pass, and the largest.
The nearest level to the exact area would give 0,25, 0,5, and 0,5.

The suite fails when a figure is more than 0,001 above its recorded value, and
names the lines whose figures are that far below. When you change pixels on
purpose, record the errors anew, and say in the commit which lines got worse and
why that is right:

```sh
cargo test --release --test accuracy -- record
```

### Golden coverage

`tests/golden/` draws every glyph of its corpus at 12, 17, and 40 px, at a
quarter-pixel phase of its own for each, unfitted and grid-fitted, and in colour
where the face has a colour glyph. A variable face is drawn at its default
location, and at the least and the greatest value of all its axes.

`tests/data/golden.txt` holds a 32-bit hash for each 32 glyphs of a face at a
location, of all their pixels that are not empty and where they lie. A failure
names the face, the location, and the glyphs. The hashes are the same at every
SIMD level of x86-64. They have not been checked on AArch64.

A TrueType face with hinting instructions is drawn again from a copy without
its `fpgm`, `prep`, `cvt `, and `cvar` tables and its glyphs' instructions, and
must give the same hashes.

When you change pixels on purpose:

1. See what changed:

   ```sh
   tools/golden-compare.sh
   ```

   It draws the corpus with the commit that last recorded the file, or with the
   revision you name, and then with your working tree. For each face it prints
   how many glyphs changed, and for the most changed ones how many pixels, by
   how many steps of 255 at most, and where. The most changed face comes last.
   At the end it counts the changed pixels by the size of their change. The
   drawings take about 900 MB in `target/golden/` while it runs.

2. See whether the pixels came nearer to their shapes or went further from them
   ([above](#accuracy)). While no line of that table gets worse, the hashes may
   be recorded anew:

   ```sh
   cargo test --release --test accuracy
   ```

3. Record the new hashes, and commit the file with your change:

   ```sh
   cargo test --release --test golden -- record
   ```

### Font fuzzing

`tests/font_fuzz.rs` runs these on mutated fonts:

- face opening, metrics, names, character mapping, glyph names, codes, and CIDs,
  and whether a face needs its bytecode;
- `CFF ` tables alone, as well as the whole fonts;
- a font built in the test, whose `cmap` has format 2;
- outlines, rasters, and grid fitting, which must not move a point
  horizontally, nor more than 1 px vertically;
- colour glyphs (COLR pictures and colour bitmaps), whether a face has colour,
  and EBDT bitmaps;
- `MATH` tables with stretching, and `BASE` tables with baselines;
- the faces of WOFF and WOFF2 files decoded in part, all of a file together
  (`container::tables`), which must give each whole face's tables and lengths;
- WOFF and WOFF2 files written of one in eight of the fonts up to 16 KiB, which
  must unpack;
- of one font in eight, conversion to the other kind of outlines and back, whose
  glyphs must all draw.

### Font files

`tests/containers.rs` compresses each font to WOFF and WOFF2 and unpacks it
again. From WOFF, every table must come back as it was, and a well-formed file
bit for bit. From WOFF2, every table but `DSIG`, `glyf`, and `loca` must come
back as it was, and the glyphs with the same outlines, boxes, instructions, and
components. It leaves out files over 1 MiB. To check all fonts in other
directories, name these:

```sh
cargo test --release --test containers -- /usr/share/fonts
```

### Random texts and outlines

`tests/fuzz/` makes the input of each iteration from its number:

| Fuzzer | Iterations | An iteration |
|---|---|---|
| `shaping` | 100.000 | Three runs of one text in one font |
| `layout` | 40.000 | A paragraph in up to three fonts, broken again and edited by turns, five times in all |
| `outlines` | 1.000 | Two fonts made in code, whole and then damaged |

What has to hold is in design.md's [Fuzzing](design.md#fuzzing). A quarter of
the fonts for texts have fields of their shaping and layout tables overwritten.
A third of the runs and half of the paragraphs are vertical. No run is cut in a
damaged font that `morx` serves, or in one of those that `UNCUT` in
`tests/fuzz/fonts.rs` names, which show an exception on the list in
`src/shape/mod.rs` or spend the work of a run.
Nor are lines held to their width in a font that `morx` serves, or in those that
`SPENT` in `tests/fuzz/layout.rs` names, where to find their ends can use up
[the work there is for it](design.md#step-3-break-lines).

A failure prints the range that repeats it, such as
`fuzz: FAILED: layout:17..18`, for as long as the code and the fonts stay the
same. To run it, name the range:

```sh
FAETYPE_FUZZ=layout:17..18 cargo test --release --test fuzz
```

To look for new failures, name a range past the suite's own:

```sh
FAETYPE_FUZZ=shaping:100000..800000 cargo test --release --test fuzz
```

`tests/fuzz/text.rs` makes the texts, features, and styles of both. A new field
of `Style` takes one line there.

### Baselines

`tests/baselines.rs` compares every baseline's coordinate or absence, and the
minimum and maximum extents per language, with HarfBuzz's. It does so for each
listed script, `DFLT`, and an unlisted script, at the default location, the
named instances, and the axis extremes. It also compares each axis's baseline
tags and scripts with the reference tool's reading of the table.

### Colour glyphs through the atlas

`tests/color.rs` draws every colour glyph of Noto Color Emoji's COLRv1 and CBDT
builds through the atlas, which must give what drawing it directly gives. The
first 8 of each build whose 300 px pictures pass an atlas entry must be kept as
images.

### The shaper's cases

A case is a line `font;options;text;expected`: a font's path, options of
HarfBuzz's program `hb-shape`, code points, and what that program prints. It
passes when FæType's result, printed in the same way, is the same text. In place
of the output, `[]` stands for a run without glyphs, and `*` asks only that
shaping ends. A case that names no script has that of its first character whose
script is not Common, Inherited, or Unknown, and one that names no direction the
script's own, else left to right.

The cases are HarfBuzz's own test data and those of `tests/data/shaping/`, whose
fonts have a few glyphs each:

| Folder | Shows | Written by |
|---|---|---|
| `engine`, `rules` | [`engine.md`](shaping/engine.md) | `make.lua` there |
| `apple` | [`apple.md`](shaping/apple.md) | `make.lua` there |
| `more` | More of `engine.md`, `run.md`, and `clusters-of-letters.md` | `make.lua` there |
| `vertical` | [`vertical.md`](shaping/vertical.md) | `make.lua` there |
| `run` | [`run.md`](shaping/run.md), also with fonts of HarfBuzz's test data | Hand |
| `letters` | [`clusters-of-letters.md`](shaping/clusters-of-letters.md) | Hand |

Above each group stands the label of its rule, or its document and section. The
expected output is what HarfBuzz 15.2.0 prints, unless the line above begins
with `# FæType's own:`. There FæType
[differs](shaping/shaping.md#where-fætype-differs), and the output follows by
hand from the rule that the line names.

To change or add a case of a folder with a `make.lua`, edit its script, write
the folder anew, and compare all cases with HarfBuzz again. `compare.lua` prints
each one that differs without saying so, or says so and does not:

```sh
LC_ALL=C lua tests/data/shaping/engine/make.lua <hb-shape 15.2.0>
LC_ALL=C lua tests/data/shaping/compare.lua <hb-shape 15.2.0> target/data/harfbuzz
```

No case shows these rules of `engine.md`: P10, the exact limits, that a run which
spends its budget may come out otherwise (W5), and that the glyph of a sequence
of one is no piece (R4). Nor does one show a run without a language for G2 of
`apple.md`.

In running text the differences are rare. HarfBuzz with nearly all of them built
in gave another result for 37 of 28.362.690 runs (295.738 texts in 557
languages, in each of 887 installed faces that can draw them): 36 differed in
their flags (C6), and one in a dotted circle, in Chakma.

`tests/documents.rs` holds the code and the cases to the documents: every rule
and section that they cite has to stand in `docs/shaping/`.

### Layout

`tests/layout.rs` checks:

- the UCD's line-break and bidi files, through whole paragraphs;
- the layout's invariants, in horizontal and vertical lines, and that breaking
  again at every width equals a new layout (`ParagraphLayout ==`);
- fallback, ligature carets, a Thai word turned round, and colour spans;
- runs of Latin, Han, and Devanagari that share a line by their baselines;
- the order of faces by presentation, in 22 clusters. Among them, a span's own
  face keeps text-presented emoji characters;
- UTS #51's `emoji-test.txt` in Noto's COLRv1 and CBDT builds;
- family-list styles, including a collection with no face that loads, and a
  decomposed (NFD) cluster that discovery's fallback covers in its composed
  form (NFC).

`src/layout/tests.rs` edits 120 texts of mixed scripts, tabs, and separators 60
times each at random, with random widths, line limits, and styles, half of them
in vertical lines. After each edit the layout must equal a new one of its text,
in its lines, glyphs, carets, and hits, and the lines outside the heights that
the edit returns must draw what they drew. `src/layout/tests/vertical.rs` checks
that turned text lies as in a horizontal layout, that the two vertical modes
mirror each other, and where upright glyphs stand.

### SIMD kernels

`tests/simd.rs` draws every glyph of the corpus by its cells at each level that
the CPU runs, whole and at 8 to 600 px, under both fill rules. Each must equal
what the reference draws, byte for byte.

## Measure the budgets

Every build of the workspace for x86-64 targets the
[CPU level](design.md#budgets) `x86-64-v2` (`.cargo/config.toml`).
`tests/budgets/` measures the CPU level that its build targets, and prints the
other one as not run:

| CPU level | Command |
|---|---|
| `x86-64-v2` | `cargo test --release --test budgets` |
| `x86-64-v3` | `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release --test budgets --target-dir target/x86-64-v3` |
| `armv8-a`, on AArch64 | `cargo test --release --test budgets` |
| `armv8.2-a`, on AArch64 | `RUSTFLAGS="-C target-feature=+dotprod,+fp16" cargo test --release --test budgets --target-dir target/armv8.2-a` |

A target directory of its own keeps the other build.

The suite prints each row's P99 with the mean of each part of its samples, then
the rows of `tests/data/budgets.txt` that this run measured, as plain integers
to copy into the file. It prints `budgets: not run: …` before any row, and exits
with status 0:

- in a debug build;
- where the kernel refuses or multiplexes the instruction counter;
- where the counter counts nothing on the core it runs on, such as a little
  core of an ARM CPU whose big cores' counter takes the event. Pin the run to
  the big cores with `taskset`.

The file holds for the Rust toolchain and C library that it names. After an
update of either, or a change to a measured row's code:

1. Run each CPU level's command three times.
2. Keep each row's highest value.
3. Update the factors of the Measured columns in design.md's
   [Budgets](design.md#budgets), and the Budgets row of its
   [Status](design.md#status).

## Test an ARM machine without a Rust toolchain

1. Build the test executables on x86-64 with the AArch64 target and a cross
   linker, each CPU level in a target directory of its own. Cargo prints each
   executable's path:

   ```sh
   export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
   cargo test --workspace --release --no-run --target aarch64-unknown-linux-gnu
   RUSTFLAGS="-C target-feature=+dotprod,+fp16" cargo test --workspace --release --no-run --target aarch64-unknown-linux-gnu --target-dir target/armv8.2-a
   ```

2. Copy these to the same paths on the ARM machine. An executable keeps the
   absolute paths of its build (`CARGO_MANIFEST_DIR`, `CARGO_TARGET_TMPDIR`, and
   the regeneration test's `CARGO_BIN_EXE_ucd-gen`):

   - the checkout with `target/data/`;
   - the executables;
   - from each target directory, `aarch64-unknown-linux-gnu/release/ucd-gen` and
     an `aarch64-unknown-linux-gnu/tmp/`.

3. Run each executable from its package's directory, as Cargo does, pinned to
   the big cores.

Doc tests are not built this way.

## Test data

The repository commits the test fonts, the reference pixels of
`tests/data/pngsuite-rgba.gz`, the tables generated from fetched data, the
expected language tags of `tests/data/languages.txt`, the shaping cases of
`tests/data/shaping/`, and the measured budgets of `tests/data/budgets.txt`,
never a fetched corpus. Third-party material that FæType contains is listed with
its licence in `THIRD-PARTY.txt`. HarfBuzz isn't, as it is a reference for the
tests alone: its test fonts and their expected output are fetched.

| Committed | Content | Licence |
|---|---|---|
| `tests/fonts/ComicMono.ttf`, `ComicMono-Bold.ttf` | Comic Mono, opened by unit tests and seeding `tests/font_fuzz.rs` and `tests/fuzz/` | MIT (`tests/fonts/ComicMono-LICENSE.txt`) |
| `tests/fonts/ComicNeue-Regular.ttf`, `ComicNeue-Bold.ttf` | Comic Neue, the same | OFL 1.1 (`tests/fonts/ComicNeue-OFL.txt`) |
| `tests/data/accuracy.txt` | [The errors](#accuracy) of FæType's own drawings | None needed: it holds no part of a font |
| `tests/data/golden.txt` | Hashes of FæType's own drawings of the [golden corpus](#golden-coverage) | None needed: it holds no part of a font |
| `tests/data/pngsuite-rgba.gz` | libpng 1.6.59's decoding of every PngSuite image it accepts, the PNG references of `tests/images.rs` | PngSuite's free-use notice |
| `tests/data/languages.txt` | The OpenType language system tags of each language code, worked out from the sources of `languages` apart from `tools/ucd-gen/`, for `src/shape/tags.rs`'s unit test | As those sources (`THIRD-PARTY.txt`) |
| `tests/data/shaping/` | [The shaper's cases](#the-shapers-cases): fonts of a few glyphs, each made to show one rule, the texts with the glyphs expected, and the scripts that write them | FæType's own |

### Fetched inputs

`tools/fetch-data.sh` fetches each input that `tools/fetch-data.lock` pins into
`target/data/<name>/`:

- a git repository by shallow clone at its pinned commit, checked out only at
  the listed paths;
- a single file by `curl`, checked against its SHA-256, and unpacked when it is
  a `.tgz` or `.zip` archive. A `.zip` that names a member by an absolute path
  or through `..`, or that holds a link, is refused.

To add test data, add a pinned line to `tools/fetch-data.lock` and rerun
`tools/fetch-data.sh` with its name.

| Input | Source | Licence | Used by |
|---|---|---|---|
| `ucd` | The Unicode Character Database 18.0.0 and its conformance files, `unicode.org/Public/18.0.0/ucd/` | Unicode License v3 | `tools/ucd-gen/`, `tests/unicode.rs`, `tests/layout.rs`, the unit tests of `src/shape/read.rs` and `src/shape/letter.rs` |
| `emoji` | UTS #51 18.0's `emoji-test.txt`, `unicode.org/Public/18.0.0/emoji/` | Unicode License v3 | `tests/layout.rs` |
| `words/thai/` | Wisesight's messages with their words marked, PyThaiNLP/wisesight-sentiment. The Thai National Corpus's counts of words and of pairs of words, and the Thai Textbook Corpus's counts of words, PyThaiNLP/pythainlp and pythainlp-corpus. TALPCo's Thai sentences, matbahasa/TALPCo. Loans from English, wannaphong/thai-english-transliteration-dictionary. ICU 79.1's list of Thai words, unicode-org/icu | CC0 1.0 for the marked messages and the counts, CC BY 4.0 for TALPCo and the loans, Unicode License v3 for ICU's list | `tools/ucd-gen/` |
| `words/lao/` | HVULao_NLP 2, sentences with their words marked, Mendeley Data `5zwym7kwn8` | CC BY 4.0 | `tools/ucd-gen/` |
| `words/khmer/` | Multilingual Open Text 1.11: Khmer news of the Voice of America, whose authors typed zero width spaces between words, bltlab/mot | Public domain, the collection CC BY 4.0 | `tools/ucd-gen/` |
| `words/myanmar/` | TALPCo's Burmese sentences, and myWord's counts of pairs of words, ye-kyaw-thu/myWord | CC BY 4.0, MIT | `tools/ucd-gen/` |
| `words/chinese/` | ICU 79.1's Chinese and Japanese word list `cjdict.txt`, unicode-org/icu. Multilingual Open Text 1.11: Mandarin and Cantonese news of the Voice of America, bltlab/mot | Unicode License v3, Google 3-clause BSD, libtabe BSD, IPADIC; public domain, collection CC BY 4.0 | `tools/ucd-gen/` |
| `words/japanese/` | TALPCo's Japanese sentences, matbahasa/TALPCo. KNB Corpus 1.0 (`KNBC_v1.0_090925_utf8.tar.bz2`), Kyoto University Kurohashi Lab | CC BY 4.0; 3-clause BSD | `tools/ucd-gen/` |
| `alt` | The ALT Parallel Corpus of 06/12/2019, whose Lao sentences have typed zero width spaces and whose Chinese and Japanese sentences are labelled by `cjdict`, `www2.nict.go.jp/astrec-att/member/mutiyama/ALT/` | CC BY 4.0 | `tools/ucd-gen/` |
| `harfbuzz` | harfbuzz/harfbuzz at `ed51d202cfd0`: `test/api/fonts/` and `test/shape/data/` | MIT (`COPYING`); each font under its own licence | `tests/outlines.rs`, `tests/baselines.rs`, `tests/color.rs`, `tests/font_fuzz.rs`, `tests/bitmaps.rs`, `tests/shaping/`, `tests/fuzz/`, `tests/layout.rs`, `tests/fitting.rs`, `tests/math.rs`, `tests/svg.rs`, `src/raster/gpu/tests.rs`, `src/face.rs`'s unit tests, `src/discovery/tests.rs`, `tests/simd.rs`, `tests/raster.rs`, `tests/golden/`, `tests/budgets/`, `tests/convert.rs` |
| `katex` | KaTeX 0.16.22's fonts, each in TTF, WOFF, and WOFF2, KaTeX/KaTeX `fonts/` | OFL 1.1 | `tests/outlines.rs`, `tests/font_fuzz.rs`, `tests/fitting.rs`, `src/raster/gpu/tests.rs`, `tests/simd.rs`, `tests/raster.rs`, `tests/accuracy.rs`, `tests/golden/`, `tests/budgets/`, `src/discovery/tests.rs`, `tests/convert.rs` |
| `color-fonts` | googlefonts/color-fonts at `e830e042b0e9`: `fonts/test_glyphs-glyf_colr_1*.ttf`, the noto, noto_flags, and twemoji COLRv1 builds in glyf, CFF, and CFF2, `glyph_descriptions.md`, `config/test_glyphs-glyf_colr_1.py` | Apache 2.0 (`LICENSE`) | `tests/color.rs`, `tests/font_fuzz.rs`, `tests/outlines.rs`, `tests/simd.rs`, `tests/raster.rs`, `tests/accuracy.rs`, `tests/golden/`, `tests/budgets/`, `tests/convert.rs` |
| `noto-emoji` | googlefonts/noto-emoji at v2.051 (`8998f5dd6834`): `fonts/Noto-COLRv1.ttf`, `fonts/NotoColorEmoji.ttf`, `fonts/LICENSE` | OFL 1.1 | `tests/color.rs`, `tests/outlines.rs`, `tests/fuzz/`, `tests/layout.rs`, `tests/simd.rs`, `tests/raster.rs`, `tests/accuracy.rs`, `tests/golden/`, `tests/budgets/`, `tests/convert.rs` |
| `resvg` | linebender/resvg 0.50.0: `crates/resvg/tests/tests/`, `resources/` | MIT or Apache-2.0 | `tests/svg.rs`, `tests/svg_fuzz.rs` |
| `lucide` | lucide-icons/lucide 1.94.0: `icons/*.svg` | ISC, and MIT for the parts from Feather (`LICENSE`) | `tests/svg.rs`, `tests/icons.rs`, `tests/accuracy.rs` |
| `ms-font-tools` | microsoft/font-tools at `27a31fa6e5ba`: `USE/IndicShapingInvalidCluster.txt`; at `9dcd14bcc9d9`: `USE/IndicSyllabicCategory-Additional.txt`, `USE/IndicPositionalCategory-Additional.txt` | MIT | `tools/ucd-gen/` |
| `languages` | What the language tags come from: CLDR 49, unicode-org/cldr at `96e54b273d2d`: `common/supplemental/supplementalMetadata.xml`; IANA's language subtag registry of 30/11/2026 and OpenType 1.9.1's language system tags of 05/12/2024, both as the Internet Archive keeps them | Unicode License v3; CC0 1.0; Microsoft Learn's terms of use | `tools/ucd-gen/` |
| `fonttools` | fontTools 4.68.0, fonttools/fonttools `Lib/` | MIT | `tools/bitmap-reference.py`, `tools/math-reference.py` |
| `noto` | Noto at one revision, notofonts/notofonts.github.io at `fbe71b8489db`: `fonts/LICENSE`, and the 215 hinted Regular fonts, `fonts/*/hinted/ttf/*-Regular.ttf` but for the UI variants | OFL 1.1 (`fonts/LICENSE`) | `tests/raster.rs`, `tests/accuracy.rs`, `tests/golden/` |
| `noto-cjk` | Noto Sans KR, a CID-keyed CFF font with stem hints, notofonts/noto-cjk at `f8d157532fbf`: `Sans/SubsetOTF/KR/NotoSansKR-Regular.otf`, `Sans/LICENSE` | OFL 1.1 (`Sans/LICENSE`) | `tests/raster.rs`, `tests/accuracy.rs`, `tests/golden/` |
| `source-sans` | Source Sans 3, upright, adobe-fonts/source-sans at `6ff242b93a9b`: the variable font in CFF2 and TrueType outlines, `VF/SourceSans3VF-Upright.*`, and the static font of each named instance, `OTF/*.otf` and `TTF/*.ttf` | OFL 1.1 (`LICENSE.md`) | `tests/accuracy.rs`, `tests/golden/`, `tests/masters.rs` |
| `source-han-sans` | Source Han Sans 2.005, adobe-fonts/source-han-sans at `a4f7cf94edfb`: `Variable/OTF/Subset/SourceHanSansJP-VF.otf`, `LICENSE.txt` | OFL 1.1 | `tests/budgets/` |
| `stix-two` | STIX Two Math 2.13 b171, stipub/stixfonts at `744a22a4dd62`: `fonts/static_otf/STIXTwoMath-Regular.otf`, `OFL.txt` | OFL 1.1 | `tests/math.rs`, `tests/outlines.rs`, `tests/accuracy.rs`, `tests/golden/`, `tests/budgets/`, `tests/convert.rs` |
| `lm-math` | Latin Modern Math 1.959, GUST's `latinmodern-math-1959.zip`, unpacked | GUST Font License, an instance of LPPL 1.3c (`doc/GUST-FONT-LICENSE.txt`) | `tests/math.rs`, `tests/outlines.rs`, `tests/accuracy.rs`, `tests/golden/`, `tests/budgets/`, `tests/convert.rs` |
| `pngsuite` | PngSuite, the full suite, `www.schaik.com/pngsuite/PngSuite-2017jul19.tgz`; it holds no `cICP` images | PngSuite's free-use notice | `tests/images.rs`, `tests/compression.rs`, `tests/codec_fuzz.rs` |
| `brotli` | google/brotli `tests/testdata` | MIT | `tests/compression.rs`, `tests/codec_fuzz.rs` |
| `libjpeg-turbo` | libjpeg-turbo `testimages/` | IJG and BSD-3-Clause | `tests/images.rs`, `tests/codec_fuzz.rs` |
| `jpeg-decoder` | image-rs/jpeg-decoder `tests/reftest/images/`: progressive, restart, greyscale, non-interleaved, RGB, and YCCK files, with their sources in that directory's `README.md` | MIT or Apache 2.0 for the repository; each image as its source states | `tests/images.rs`, `tests/codec_fuzz.rs` |

### Derived data

The script then writes data derived from the inputs. It rewrites a set when it
fetched an input that the set reads. A set that HarfBuzz writes is also
rewritten when one of these differs from what its `.done` marker records:

- the version of the system's HarfBuzz library;
- the SHA-256 of the tool that writes it;
- for `outlines`, the SHA-256 of the files in `tests/fonts/`.

| Derived | Content | Written by | Used by |
|---|---|---|---|
| `gzip` | `gzip -1` to `-9` of Brotli's uncompressed test files, libjpeg-turbo's test images, and PngSuite | `gzip` | `tests/compression.rs`, `tests/codec_fuzz.rs` |
| `djpeg` | Every fetched JPEG decoded with `djpeg -dct int`, its default upsampling, as PNM; a file djpeg rejects gets no reference | libjpeg-turbo's `djpeg` | `tests/images.rs` |
| `outlines` | HarfBuzz's drawing, advance, and vertical origin of every glyph of HarfBuzz's API test fonts and of `tests/fonts/`, at the default location, each named instance, and each axis's extremes | `tools/outline-reference.lua` under LuaJIT, through the system HarfBuzz library | `tests/outlines.rs` |
| `baselines` | HarfBuzz's `hb_ot_layout_get_baseline` and `hb_ot_layout_get_font_extents`, with each axis's baseline tags and scripts read from the table, for every HarfBuzz API test font, in-house shaping font, and text-rendering-tests font with a `BASE` table, at the default location, each named instance, and each axis's extremes, in font units to 1/64 | `tools/base-reference.lua` under LuaJIT, through the system HarfBuzz library | `tests/baselines.rs` |
| `bitmaps` | fontTools' records of every CBDT and sbix strike of HarfBuzz's API test fonts and in-house shaping fonts | `tools/bitmap-reference.py` under `python3 -I` | `tests/bitmaps.rs` |
| `colr-instances` | HarfBuzz's static instances of the variable COLRv1 test font at each axis extreme (below) | `tools/colr-instances.lua` under LuaJIT, through the system HarfBuzz library and its subset and raster libraries | `tests/color.rs` |
| `math` | fontTools' reading of the `MATH` tables of STIX Two Math, Latin Modern Math, and HarfBuzz's MATH test fonts, the variable one at its axes' extremes, all at their maxima, and halfway | `tools/math-reference.py` under `python3 -I` | `tests/math.rs` |

An instance of `colr-instances` is kept only when HarfBuzz draws every glyph of
it as it draws the variable font there. Where a rotation past ±360° stops that,
the script tries these in order:

1. Instances where each rotated glyph has turned whole turns back.
   `stand-ins.txt` pairs them with the extreme and the glyphs that each stands
   in for.
2. An instance halfway, or none where that fails too.

The zlib streams of `tests/compression.rs` come from PngSuite's
compression-level images (`z00`, `z03`, `z06`, `z09`) themselves.
