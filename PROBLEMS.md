# Problems

Open development problems, known limits, and performance gaps for FæType. Entries keep permanent `#N` reference numbers and are ordered highest severity first within each section. Delete an entry only when the underlying issue is completely fixed, never on a technicality.

## FæType

### #108 — FæType: one draw of a hostile font or SVG can cost 10⁹ to 10¹² instructions
- **Severity:** 4/10 (Medium — denial of service by a font or SVG file)
- **Where:** `src/paint/mod.rs` (`MAX_WORK`), `src/image/mod.rs` (`MAX_WORK`), `src/face.rs` (`MAX_REFERENCE_WORK`), `src/color/svg.rs` (`parse`); the numbers are in `docs/design.md`, "What one draw costs"
- **Problem:** each draw has limits and nothing adds up over a font (decided 22/12/2026), so a slow font stays slow. The atlas draws a glyph once and remembers a refused one. Uncached draws pay again: outlines past 256 px, and pictures past the image budget. The most a draw takes, in retired instructions: (1) a `COLR` or SVG picture under 6,8 × 10⁸ at 16 px, 1,3 × 10⁹ at 64, 5,4 × 10⁹ at 256, 4,0 × 10¹⁰ at 1.024 and 2,1 × 10¹¹ from 2.649 px, which is 24 seconds on one core, and up to 1,7 times the instructions, in less time, with filters over a few pixels; (2) a glyph's images 1,1 × 10¹⁰ at any size, and a standalone SVG's 5,7 × 10¹⁰ in a file of 140 kB and 6.800 more for each byte of its images, so 1,4 × 10¹² in one of 256 MiB, which a caller can lower with `svg::Limits::input`; (3) an outline 8,5 × 10⁸ at 16 px, 1,1 × 10⁹ at 256 and 7,6 × 10⁹ at 4.096, or 2,1 × 10⁹ when it and `.notdef` are refused; (4) reading a font's SVG document 1,2 × 10¹⁰, at its first glyph, and again when the face has forgotten it, which it does past 128 MiB of parsed documents. Before a draw, (5) a script's reference characters for light grid fitting take up to 7,9 × 10⁹ a script, again at each new variation setting.
- **Fix:** the limits stay where they are. At some size real fonts come within 1,3 times of (1), 1,9 of (3), 1,8 of (4), whose limit on parsed bytes comes first, and 2,2 of (5). Suggested: cheaper painting, rasterising and decoding, which lowers what a unit costs.
- **Check:** `git show master:src/paint/mod.rs | grep 'MAX_WORK: u64 = 1 << 31'` (true while it finds it)
- **Found:** 16/12/2026

### #178 — FæType: some rows still cost more than the best other library, which holds its release back
- **Severity:** 3/10 (Low — output right; the owner releases it only when no other known option beats it in any feature)
- **Where:** `src/{layout,stroke.rs,raster*}` and remaining unmeasured groups
- **Problem:** measured at `430723818` on 28/12/2026 against the best of fifteen libraries (`rivals/results/main-43072381.md`): FæType beats every rival in **68 of 73** main speed rows (ahead in all shaping, cold-shaping, SVG, emoji, load, fit, and open rows; warm shaping 0,09–0,66 × best rival; `para-latin` 0,76 × and `para-arabic` 0,26 ×). The 5 main speed rows still behind belong to the two deferred redesigns: `draw-glyf-accents-16` (1,004 ×), `draw-gvar-12` (1,10 ×), `draw-gvar-16` (1,05 ×), `stroke-24` (1,16 ×), and `para-japanese` (1,07 ×). In peak heap, 37 of 73 main rows are ahead (44 of 73 in kept heap): large letters (1,7–2,5 ×), `stroke-24` (4,68 ×), and warm-shaping piece tables (1,06–7,6 × HarfBuzz; cold rows are 0,12–0,41 ×). Decoding Inflate, Brotli, PNG, and JPEG beats every rival in both instructions and peak heap, and cached font discovery dropped from ~1,99 M to ~701 k; remaining file-writing, metadata-lookup, layout-vs-Pango, Unicode, and GPU rival comparisons remain open.
- **Fix:** the two preserved redesign branches (`t3/rethink-words` / `t3/rethink-text-pipeline` and `t3/edges*`) address the remaining 5 main speed rows and raster/layout heap ceilings; remaining unmeasured rival groups follow `$RIVALS_DIR/RELEASE.md`.
- **Check:** `RIVALS_ROUNDS=0 $RIVALS_DIR/run.sh`, then `luajit $RIVALS_DIR/bar.lua` on the new file in `results/` (its last line counts the rows behind)
- **Found:** 21/12/2026

### #332 — FæType: drawings with wide or nested drop/inner shadows are refused above about 2.560 px, though resvg, Skia and librsvg draw them
- **Severity:** 3/10 (Low — only at large sizes, but the whole picture is lost)
- **Where:** `paint::MEMORY` (64 MiB of layers and images), which `svg::Limits` cannot raise
- **Problem:** a filter that reads its source both through a blur and unblurred (such as a drop or inner shadow) holds up to 6,2 σ rows of the source between the blur and the composite, which passes the 64 MiB limit when σ is hundreds of pixels across a 4.096 px picture. Of the comparison's 358 SVG documents at 4.096 px, five fail with "picture layers and images over their memory limit": `shadow/vscode-icon` (drawn up to 2.560 px, refused from 3.072 px; nested shadows of σ = 64 and 149 px at 4.096 px) and four GIMP icons (`shadow/gimp-tool-by-color-select`, `shadow/gimp-tool-heal`, `shadow/gimp-tool-posterize`, `shadow/gimp-tool-threshold`; σ = 341 px at 4.096 px).
- **Fix:** suggested: let `paint::MEMORY` grow with the picture's own size, let `svg::Limits` raise it, or draw a wide shadow's unblurred source a second time instead of buffering 6,2 σ rows
- **Check:** `RIVALS_ROUNDS=0 $RIVALS_DIR/run.sh "" 'pictures-shadow-4096 '` (prints "faetype refuses" while it is true)
- **Found:** 24/12/2026

### #118 — FæType: curves take more points than they need, and two operations lie near their budget ceilings
- **Severity:** 2/10 (Low)
- **Where:** `src/flatten.rs` (`Pieces::new`), `tests/data/budgets.txt`
- **Problem:** only speed; nothing is drawn wrongly.
  - `Pieces::new` cuts a curve into pieces of equal parameter step by its largest second difference, so a curve whose control points crowd at one end gets more points than its tolerance needs. The heaviest real glyph, 1.042 of noto_flags' CFF build, takes 65.101 points at 4.096 px (a 32nd of the limit).
  - Two budget rows lie within 2 to 7 % of their ceilings: `math-lookup` (196 of 200 at x86-64-v2) and `shape-cache-hit` (290 of 300 on AArch64), so little can be added to them.
- **Fix:** suggested: spread a curve's points by its curvature, if that costs less than the points it saves; lower each row when its operation is next made faster.
- **Check:** `grep -E '^(math-lookup|shape-cache-hit) ' tests/data/budgets.txt`
- **Found:** 16/12/2026

### #188 — FæType: glyph images larger than any real one, and four glyphs at enormous sizes, pass the limits against hostile fonts
- **Severity:** 1/10 (Low — no font found is affected at a size anyone draws at)
- **Where:** `src/image/mod.rs` (`MAX_WORK`, 3 × 2²⁵ units), `src/face.rs` (`max_fill`)
- **Problem:** a glyph's image is skipped past the image limit: an 8-bit PNG with alpha of 3.840 × 2.160 pixels fits only up to 1,9 bytes a pixel, and none of 4.096 × 4.096 does, though `sbix` allows them. A JPEG of 4.096 × 4.096 fits up to 0,7 bytes a pixel. The largest real strike found is 820 × 820. Glyphs 1554, 1555, 1562 and 1563 of Handjet, at their heaviest variation settings, draw `.notdef` from about 165.000 px.
- **Fix:** suggested: raise the images' limit once decoding is cheaper. For Handjet nothing is planned.
- **Check:** `git show master:docs/design.md | grep '165.000 px'` (true while it finds it)
- **Found:** 22/12/2026

## Upstream reference quirks

### #285 — FreeType: one code of Expert Encoding leads to the wrong glyph
- **Severity:** 1/10 (Low — upstream quirk; only CFF fonts with the predefined Expert Encoding, and only one code)
- **Where:** FreeType `src/cff/cffload.c`, `cff_expert_encoding` (at `84255ea`)
- **Problem:** code 175 has SID 312 (`Dotaccentsmall`), which code 172 also has. Adobe's Technical Note 5176, appendix B, gives 313 (`Macronsmall`). FæType follows the note, so a comparison of the two differs at that code.
- **Fix:** suggested: report it to FreeType.
- **Check:** `curl -s https://raw.githubusercontent.com/freetype/freetype/master/src/cff/cffload.c | grep -c '309, 310, 311,   0, 312,   0,   0, 312'` (1 = still true)
- **Found:** 23/12/2026
