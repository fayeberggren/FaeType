# Problems

Open development problems, known limits, and performance gaps for FæType. Entries keep permanent `#N` reference numbers and are ordered highest severity first within each section. Delete an entry only when the underlying issue is completely fixed, never on a technicality.

## FæType

### #108 — FæType: one draw of a hostile font or SVG can cost 10⁹ to 10¹² instructions
- **Severity:** 4/10 (Medium — denial of service by a font or SVG file)
- **Where:** `~/projects/programming/faetype/src/paint/mod.rs` (`MAX_WORK`), `src/image/mod.rs` (`MAX_WORK`), `src/face.rs` (`MAX_REFERENCE_WORK`), `src/color/svg.rs` (`parse`); the numbers are in `docs/design.md`, "What one draw costs"
- **Problem:** each draw has limits and nothing adds up over a font (decided 22/12/2026), so a slow font stays slow. The atlas draws a glyph once and remembers a refused one. Uncached draws pay again: outlines past 256 px, and pictures past the image budget. The most a draw takes, in retired instructions: (1) a `COLR` or SVG picture under 6,8 × 10⁸ at 16 px, 1,3 × 10⁹ at 64, 5,4 × 10⁹ at 256, 4,0 × 10¹⁰ at 1.024 and 2,1 × 10¹¹ from 2.649 px, which is 24 seconds on one core, and up to 1,7 times the instructions, in less time, with filters over a few pixels; (2) a glyph's images 1,1 × 10¹⁰ at any size, and a standalone SVG's 5,7 × 10¹⁰ in a file of 140 kB and 6.800 more for each byte of its images, so 1,4 × 10¹² in one of 256 MiB, which a caller can lower with `svg::Limits::input`; (3) an outline 8,5 × 10⁸ at 16 px, 1,1 × 10⁹ at 256 and 7,6 × 10⁹ at 4.096, or 2,1 × 10⁹ when it and `.notdef` are refused; (4) reading a font's SVG document 1,2 × 10¹⁰, at its first glyph, and again when the face has forgotten it, which it does past 128 MiB of parsed documents. Before a draw, (5) a script's reference characters for light grid fitting take up to 7,9 × 10⁹ a script, again at each new variation setting.
- **Fix:** the limits stay where they are. At some size real fonts come within 1,3 times of (1), 1,9 of (3), 1,8 of (4), whose limit on parsed bytes comes first, and 2,2 of (5). Suggested: cheaper painting, rasterising and decoding, which lowers what a unit costs.
- **Check:** `git -C ~/projects/programming/faetype show master:src/paint/mod.rs | grep 'MAX_WORK: u64 = 1 << 31'` (true while it finds it)
- **Found:** 16/12/2026

### #178 — FæType: many features cost more than the best other library, which holds its release back
- **Severity:** 3/10 (Low — output right; the owner releases it only when no other known option beats it in any feature)
- **Where:** `~/projects/programming/faetype/src/{shape,svg,paint,color,stroke.rs,raster*}`
- **Problem:** measured at 86d06702 on 24/12/2026 against the best of fifteen libraries (`rivals/results/main-78a466aa.md`, opening and first texts anew): 21 of 73 rows need more instructions, and drawing letters needs more memory at its peak in 29 of 33 rows. Farthest behind: shaping (1,25 to 2,3 ×), paragraphs (1,03 to 1,36 ×), icon strokes (1,16 ×); in memory icon strokes (4,7 ×) and large letters (2,4 to 3 ×). Web fonts, compressed streams, PNG, JPEG and TTF ↔ OTF, measured at 0e5bd40b on 24/12/2026 (`rivals/results/files-0e5bd40b.md`): behind in 44 of 57 rows. Deflate takes 2,7 to 7,1 × the instructions of the best (more than all thirteen others on font tables), a JPEG at an eighth of its size 4,2 ×, PNG 1,9 to 3,6 ×, reading WOFF 2,5 to 3,2 ×, Brotli 2,1 to 2,3 ×. Finding fonts and reading their names, MATH values and other metadata, measured at 86d06702 on 24/12/2026 (`rivals/results/fonts-86d06702.md`): behind in 39 of 57 rows, and in 50 for peak memory. Farthest behind: opening a bare CFF font (26,4 million instructions, FreeType 2,6 million, Skrifa 3.013, as FæType works out every glyph's advance at once), one glyph's name from a font just opened (67 to 237 ×, as every name is put into a table first), a font's first MATH value (93 ×), a character's fallback font (74 to 102 × Skia, which remembers its answers, but a sixth or less of Fontconfig's search), matching a family (39 to 115 ×), a start among ten fonts (18 ×). Many features have no comparison yet: layout against Pango, Unicode functions, GPU drawing.
- **Fix:** after all features and bugs: the missing rows, then the paused branches (`~/.cache/faetype-claude/designs/*/resume-*.md`), then every row in turn. Rules and table: `~/.cache/faetype-claude/rivals/RELEASE.md`.
- **Check:** `RIVALS_ROUNDS=0 ~/.cache/faetype-claude/rivals/run.sh`, then `luajit ~/.cache/faetype-claude/rivals/bar.lua` on the new file in `results/` (its last line counts the rows behind)
- **Found:** 21/12/2026

### #323 — FæType: its word breaks for Thai, Khmer and Lao are less right than the best library's, and words in them, Burmese, Chinese and Japanese can't be selected
- **Severity:** 3/10 (Low)
- **Where:** `~/projects/programming/faetype/src/unicode/complex.rs` (`breaks`), `src/unicode/segment/mod.rs` (`words`)
- **Problem:** against texts whose words people marked, FæType's line breaks reach an F1 of 87,7 % in Thai (libthai 92,1), 85,1 in Khmer (ICU4C 86,4) and 78,3 in Lao (ICU4X's LSTM 80,2). `words` follows UAX #29 alone, so a run of these scripts, or of Chinese or Japanese, has no words inside, where ICU4C and ICU4X find them by dictionary. The release needs output at least as right as every rival's.
- **Fix:** suggested: weigh words by how often they occur, which matching the longest word leaves out; offer dictionary words for selecting, with a Chinese and Japanese dictionary.
- **Check:** `~/.cache/faetype-claude/rivals/groups/text/accuracy.sh "" 'gold'` (FæType's F1 below another's = still true)
- **Found:** 24/12/2026

### #332 — FæType: drawings with large blurs or shadows are refused above about 2.000 px, though resvg, Skia and librsvg draw them
- **Severity:** 3/10 (Low — only at large sizes, but the whole picture is lost)
- **Where:** `~/projects/programming/faetype`: `paint::MEMORY` (64 MiB of layers and images) and `paint::max_work`, neither of which `svg::Limits` can raise
- **Problem:** a layer of 4.096 × 4.096 px alone takes the 64 MiB, so a filtered group nearly as large as the picture fails with "picture layers and images over their memory limit". Of the comparison's 11 documents with filters at 4.096 px, five fail: `blur/siril` (drawn at 2.048 px, refused at 2.560), `shadow/vscode-icon` (refused at 2.048 px, drawn at 1.024), `shadow/pandora-launcher` and `art/earth` (drawn at 3.072 px), and `art/anime` (drawn at 3.072 px) with "picture over its pixel-operation limit".
- **Fix:** suggested: draw filtered layers in bands too, let the limit grow with the picture's own size, or let `Limits` raise both
- **Check:** `RIVALS_ROUNDS=0 ~/.cache/faetype-claude/rivals/run.sh "" 'pictures-art-4096 '` (prints "faetype refuses" while it is true)
- **Found:** 24/12/2026

### #345 — FæType: with Adobe Blank installed, text in many scripts comes out invisible
- **Severity:** 3/10 (Low — only where a font made of blank glyphs is installed, as with a package of all Google Fonts, but then whole texts vanish)
- **Where:** `~/projects/programming/faetype/src/discovery/matching.rs`, `FontCollection::covering` (the last step of `fallback`)
- **Problem:** when none of the families of the font rules has a character, FæType takes the first font in the folders' order that covers it. Adobe Blank covers every character with an empty glyph. Among 4.000 fonts with all Google Fonts it was chosen for 7 of 61 test clusters: Thaana, Cherokee, Bopomofo, Runic, Egyptian hieroglyphs, cuneiform and Gothic, though a Noto font has each. Fontconfig, Pango and Skia choose the Noto font. The same step ignores the language: Simplified and Traditional Chinese and Korean Han characters got Kosugi, a Japanese font, though Noto Sans SC, TC, HK and KR were there (their Google versions, whose names lack "CJK").
- **Fix:** suggested: pass over fonts whose glyphs for the characters are empty, as Adobe Blank's are, and rank the last step's fonts by whether they cover the run's language.
- **Check:** `RIVALS_ROUNDS=0 ~/.cache/faetype-claude/rivals/run.sh "" 'fonts-fallback-4000'`, whose `agree` line says how many answers differ (24 of 61 now)
- **Found:** 24/12/2026

### #347 — FæType: plain Red Hat Text comes out italic, as the fonts' style bits are wrong
- **Severity:** 3/10 (Low — only fonts with this mistake in their data, but Arch's `redhat-fonts` has it)
- **Where:** `~/projects/programming/faetype/src/discovery/record.rs`, `Style::new`
- **Problem:** FæType reads whether a face is italic only from `fsSelection`, or from `macStyle` where a font has no `OS/2` table. `RedHatText-Italic.otf` and `RedHatText-LightItalic.otf` say "regular" there, and only their style name and an italic angle of −12° in `post` tell the truth. Asked for Red Hat Text upright at weight 400 among 300 of this machine's fonts, FæType gives `RedHatText-Italic.otf`, and at weight 100 `RedHatText-LightItalic.otf`. Fontconfig gives `RedHatText-Regular.otf` and the upright variable font.
- **Fix:** suggested: count a face as italic too when its style name says so (name ID 17, else 2), as Fontconfig's answers show, or when `post`'s angle is not 0.
- **Check:** `RIVALS_ROUNDS=0 ~/.cache/faetype-claude/rivals/run.sh "" 'fonts-match-300'`, whose `agree` line for Fontconfig counts 5 differences now, this one among them
- **Found:** 24/12/2026

### #118 — FæType: curves take more points than they need, and three operations lie near their budget ceilings
- **Severity:** 2/10 (Low)
- **Where:** `~/projects/programming/faetype/`, `src/flatten.rs` (`Pieces::new`), `tests/data/budgets.txt`
- **Problem:** only speed; nothing is drawn wrongly.
  - `Pieces::new` cuts a curve into pieces of equal parameter step by its largest second difference, so a curve whose control points crowd at one end gets more points than its tolerance needs. The heaviest real glyph, 1042 of noto_flags' CFF build, takes 65.101 points at 4.096 px (a 32nd of the limit).
  - Three budget rows lie within 2 to 7 % of their ceilings: `discovery-warm` (up to 1.965.609 of 2.000.000), `math-lookup` (196 of 200 at x86-64-v2) and `shape-cache-hit` (290 of 300 on AArch64), so little can be added to them.
- **Fix:** suggested: spread a curve's points by its curvature, if that costs less than the points it saves; lower each row when its operation is next made faster.
- **Check:** `grep -E '^(discovery-warm|math-lookup|shape-cache-hit) ' ~/projects/programming/faetype/tests/data/budgets.txt`
- **Found:** 16/12/2026

### #318 — FæType: justified Thai, Lao, Khmer and Myanmar text widens only at its spaces
- **Severity:** 2/10 (Low — justified lines in those scripts, which put spaces between phrases, not words, so a line without one stays short)
- **Where:** `~/projects/programming/faetype/src/layout/shaped.rs` (`classify`, `is_block`)
- **Problem:** CSS Text 3 (6.4.5) requires an opportunity of justification beside each character of a clustered script too (Khmer, Lao, Myanmar, New Tai Lue, Tai Le, Tai Tham, Tai Viet, Thai and others), with room for "typographic traditions" that speak against it. `classify` gives one only to word separators, block scripts and wide characters, and `docs/design.md` does not name the difference. Found by reading, on 7f63d6c9 and on master.
- **Fix:** suggested: at a lower priority than spaces, as the specification's notes on clustered scripts describe; or say in `docs/design.md` why not
- **Check:** `grep -n "Script::Thai" ~/projects/programming/faetype/src/layout/shaped.rs` (nothing found = still true)
- **Found:** 24/12/2026

### #320 — FæType: a detailed map is refused at small sizes, though every other library draws it
- **Severity:** 2/10 (Low — only drawings of hundreds of thousands of points, and at a small size)
- **Where:** `~/projects/programming/faetype`: `paint::max_work`, which `svg::Limits` can't raise
- **Problem:** a drawing's pixel operations are limited by its size alone, 2²² + 2¹⁷ s + 2⁸ s², while flattening and filling cost by the points too. Wikimedia's blank map of the Philippines (11 MB, about 500.000 points in 18 paths) fails at 64 and 256 px with "picture over its pixel-operation limit" and draws from 512 px, with `Limits` raised for input, elements and segments. resvg, librsvg, Skia, Qt SVG, LunaSVG, GTK and ThorVG draw it at 256 px.
- **Fix:** suggested: leave out points closer together than a fraction of a pixel before counting, or let `Limits` raise this limit too
- **Check:** draw `~/.cache/faetype-claude/rivals/data/pictures/svg/map/philippines.svg` at 256 px with the runner of `~/.cache/faetype-claude/rivals/groups/pictures` (work `pictures-map-256`; it prints "faetype refuses" = still true)
- **Found:** 24/12/2026

### #349 — FæType: a line of Thai or Lao can start with the sign that repeats the word before it
- **Severity:** 2/10 (Low)
- **Where:** `~/projects/programming/faetype/src/unicode/segment/mod.rs` (`line_breaks`, `flags`), rules in `tools/ucd-gen/src/segment.rs`
- **Problem:** `ๆ` and `ໆ` repeat the word before them and are often written after a space, as in `ต่าง ๆ`. UAX #14 allows a line to end at that space, so the sign can start the next line, which W3C's notes on Thai layout (w3.org/TR/thai-gap, issue 45) say it should not.
- **Fix:** suggested: no break between a space and U+0E46 or U+0EC6 when a letter of the script stands before the space, as a tailoring beside those of CSS `line-break: normal`.
- **Check:** in a paragraph of `ต่าง ๆ` as wide as `ต่าง`, whether `ๆ` starts the second line
- **Found:** 24/12/2026

### #188 — FæType: glyph images larger than any real one, and four glyphs at enormous sizes, pass the limits against hostile fonts
- **Severity:** 1/10 (Low — no font found is affected at a size anyone draws at)
- **Where:** `~/projects/programming/faetype/src/image/mod.rs` (`MAX_WORK`, 3 × 2²⁵ units), `src/face.rs` (`max_fill`)
- **Problem:** a glyph's image is skipped past the image limit: an 8-bit PNG with alpha of 3.840 × 2.160 pixels fits only up to 1,9 bytes a pixel, and none of 4.096 × 4.096 does, though `sbix` allows them. A JPEG of 4.096 × 4.096 fits up to 0,7 bytes a pixel. The largest real strike found is 820 × 820. Glyphs 1554, 1555, 1562 and 1563 of Handjet, at their heaviest variation settings, draw `.notdef` from about 165.000 px.
- **Fix:** suggested: raise the images' limit once decoding is cheaper. For Handjet nothing is planned.
- **Check:** `git -C ~/projects/programming/faetype show master:docs/design.md | grep '165.000 px'` (true while it finds it)
- **Found:** 22/12/2026

### #308 — FæType: GIMP's colour triangle takes very long just below 2.669 px
- **Severity:** 1/10 (Low — nobody shows this icon that large; one document of 3.915)
- **Where:** `~/projects/programming/faetype`: `Surface::parts` in `src/paint/mod.rs`, up to 64 parts, for an image that `Compiler::fitted` in `src/svg/render.rs` draws beforehand
- **Problem:** the blur of the icon's turned ring only just fits the memory at these sizes, in 64 parts that each read the blur's rows again. At 2.560 to 2.656 px it takes 58,6 to 63,0 × 10⁹ instructions, and at 2.668 px about 90 × 10⁹, against 13,6 × 10⁹ at 2.048 px and 6 × 10⁹ from 2.669 px, where the ring draws from fewer pixels.
- **Fix:** suggested: keep a part's blurred rows for the next one, or halve the image also where it would draw in many parts
- **Check:** count the instructions of drawing `gimp-color-triangle.svg` at 2.656 px with `faetype::svg` (over 20 × 10⁹ = still true)
- **Found:** 23/12/2026

### #313 — FæType: several large turned SVG elements with filters can leave the whole picture empty
- **Severity:** 1/10 (Low — only a made-up document so far, none of 3.915 real ones)
- **Where:** `~/projects/programming/faetype`: `Compiler::fitted` in `src/svg/render.rs`
- **Problem:** images of turned filtered elements draw before the picture and may take nearly all of its pixel operations, since what the rest will take is not known then. Eight squares of 1,4 times the picture's side, each turned by about 45° with a blur and three offsets, fail with `Paint(Work)` at 4.096 px after about 20 s. One such element alone draws, and one that does not fit even from fewer pixels is left out alone.
- **Fix:** suggested: where the picture passes the work limit after images drew beforehand, compile it once more with those starting from half the pixels
- **Check:** `git -C ~/projects/programming/faetype grep -n 'so it does not count' master -- docs/design.md` (true while it finds it)
- **Found:** 23/12/2026

### #322 — FæType: its XML reader takes raw characters that XML forbids
- **Severity:** 1/10 (Low — the document reads otherwise right)
- **Where:** `~/projects/programming/faetype`: `Reader::character_data` in `src/xml/mod.rs`
- **Problem:** U+0001, U+0002 and U+FFFF written as they are, in text or an attribute, are accepted. XML 1.0, 2.2 ("Char") makes that a fatal error, as roxmltree and libxml2 treat it, and `character_reference` in the same file refuses the same characters as `&#1;`. So one document gives different answers by how it writes them.
- **Fix:** suggested: refuse them where text and values are scanned, or say in the module's documentation that they pass
- **Check:** `printf '<svg><g>\x01</g></svg>'` given to `faetype::xml::parse` returns `Ok` = still true
- **Found:** 24/12/2026

### #346 — FæType: a look for new fonts can report a change when nothing changed
- **Severity:** 1/10 (Low — one needless reload, only within seconds of installing a font)
- **Where:** `~/projects/programming/faetype/src/discovery/mod.rs`, `FontCollection::rescan`
- **Problem:** its documentation promises `None` when nothing changed. When a font file was written less than two seconds before the first scan, the next `rescan` gives a new collection although nothing changed since. This is on purpose (a later write in the same moment could not be told from the first), but only a comment in `src/discovery/scan.rs` says so.
- **Fix:** suggested: say it in `rescan`'s documentation, or compare the file read again with what is known and give `None` when it is the same.
- **Check:** `grep -n -B25 'pub fn rescan' ~/projects/programming/faetype/src/discovery/*.rs | grep -i 'second'` (finds nothing while it is undocumented)
- **Found:** 24/12/2026

### #350 — FæType: a converted variable font can lie a little farther from the original than its documentation promises
- **Severity:** 1/10 (Low — about a thousandth of the letter size, which nobody can see; no letter is wrong)
- **Where:** `~/projects/programming/faetype/src/convert/cubics.rs`, promise in `src/convert.rs`
- **Problem:** curves converted from TrueType to CFF2 are promised to stay within 0,707/1000 em. Between a font's masters SN Pro has a glyph at 1,17, and other real fonts reach 0,74, because joined curves are compared halfway from the default to each peak only. A few points close to an extreme are still lost (Alumni Sans Collegiate One SC, glyphs 786 and 787), `Loss::Curves` and `Loss::Still` can count too little, and Decovar grows from 296.868 to 506.408 bytes when it is converted there and back a second time.
- **Fix:** suggested: one bound proven for the whole design space, or the comparison with neighbouring regions too. In work on `t3/convert-near`.
- **Check:** `git -C ~/projects/programming/faetype log --oneline -5 master -- src/convert/cubics.rs` (no commit about the distance between masters = still true)
- **Found:** 24/12/2026

## Upstream reference quirks

### #285 — FreeType: one code of Expert Encoding leads to the wrong glyph
- **Severity:** 1/10 (Low — upstream quirk; only CFF fonts with the predefined Expert Encoding, and only one code)
- **Where:** FreeType `src/cff/cffload.c`, `cff_expert_encoding` (at `84255ea`)
- **Problem:** code 175 has SID 312 (`Dotaccentsmall`), which code 172 also has. Adobe's Technical Note 5176, appendix B, gives 313 (`Macronsmall`). FæType follows the note, so a comparison of the two differs at that code.
- **Fix:** suggested: report it to FreeType.
- **Check:** `curl -s https://raw.githubusercontent.com/freetype/freetype/master/src/cff/cffload.c | grep -c '309, 310, 311,   0, 312,   0,   0, 312'` (1 = still true)
- **Found:** 23/12/2026
