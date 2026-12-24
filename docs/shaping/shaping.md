# Shaping: the overview

Shaping turns a run of characters in one face, script, language and direction
into placed glyphs. A run goes from left to right or right to left, or down or up
a vertical line. These documents state every rule of it. [The
design](../design.md#shaping) says how the code carries them out, and the
[module's documentation](../../src/shape/mod.rs) what a caller may rely on.

| Read | For |
|---|---|
| [`run.md`](run.md) | Everything before the first lookup and after the last: clusters, directions, the choice of script, language, shaper and features, normalising, hidden characters, `kern` or `GPOS`, marks placed without `GPOS`, Hangul, Hebrew, Thai |
| [`engine.md`](engine.md) | Lookups: `GSUB`, `GPOS`, `GDEF`, `kern`, their clusters and flags, the budget |
| [`clusters-of-letters.md`](clusters-of-letters.md) | Indic, Khmer, Myanmar, the Universal Shaping Engine, Arabic, Syriac and the other joining scripts |
| [`apple.md`](apple.md) | `morx` |
| [`vertical.md`](vertical.md) | What is different in a vertical run, which the others leave aside |

Most rules come from a page of a specification, which the text names. Where the
pages are silent or leave a choice, the output of HarfBuzz 15.2.0 decides, so
that text looks as it does elsewhere, but for the [list](#where-fætype-differs)
at the end. A mark says which it is:

| Mark | The rule is |
|---|---|
| `spec` | That of the page named |
| `H` | Observed in HarfBuzz's output. No page states it, or one says otherwise |
| `spec, H` | That of the page, with something added or changed as observed |
| `F` | FæType's own, against HarfBuzz |

Most rules of `engine.md` and `apple.md` have a label, such as S5. The label, or
the title of the section in the other documents, stands above the
[cases](../testing.md#the-shapers-cases) that show the rule.

## Terms

| Term | Meaning |
|---|---|
| Lookup | One list of a font's layout rules. A `GSUB` lookup replaces glyphs, and a `GPOS` lookup moves them |
| Coverage table | The list of glyphs that a lookup or a table applies to. A glyph's coverage index is its place in it |
| Feature | A named set of lookups, such as `liga` (ligatures). Its name is a tag of four characters |
| Shaper | The rules of one group of scripts: which features, in what order, with what reordering |
| Stage | A group of features whose lookups run together. Stages run one after the other |
| Combining class | Unicode's number for a mark, by which the marks on one base are sorted |
| Default-ignorable | A character with no drawing of its own, such as a joiner or a variation selector |
| Hidden | A default-ignorable that no lookup of `GSUB` has replaced. It is not drawn |
| ZWJ, ZWNJ | The zero-width joiner (U+200D), which asks its neighbours to join, and the zero-width non-joiner (U+200C), which keeps them apart |
| CGJ | The combining grapheme joiner (U+034F), an invisible character that keeps the marks around it from being reordered |
| Halant, or virama | A sign that removes a consonant's built-in vowel, so that it joins the next consonant |
| Matra | A vowel sign, written on any side of its consonant. A split one is written on two sides |
| Reph | The mark that a Ra + halant at a syllable's start becomes, drawn over the syllable, or after it in Kannada and Telugu |
| Dotted circle | U+25CC ◌, inserted as the base of a sign that lacks one |
| USE | The Universal Shaping Engine, Microsoft's design for one shaper that serves many scripts |
| Glyph 0 | The glyph `.notdef`, for a character that the font lacks |

**Before and after** are meant in the order of the lookups: the order of the
text, or its reverse where a run is shaped [against its
script](run.md#directions). The output has the order of the page, left to right
or top to bottom.

**A cluster** is a number that each glyph carries: the place in the text of the
first character that it came from. Glyphs of one cluster belong together.

**Joining a range** gives every glyph in it the lowest cluster of the range. A
neighbour outside the range takes it too, when it shared the cluster of the
range's first glyph or its last, and so do the glyphs beside that neighbour that
shared it.

**The flag** *unsafe to break* on a glyph says that the text cannot be cut
before the glyph's cluster and its halves shaped alone without a change.
**Flagging a range** sets it on every cluster of the range but the lowest, and
there it stays whatever then becomes of the glyphs (C3 of `engine.md`).

## The steps

| Step | What happens | Where |
|---|---|---|
| Choose | The run's script, language, direction and features settle the shaper, the lookups and who positions | [`run.md`](run.md#scripts-and-languages) |
| Prepare | Characters join into first clusters. A mark at the start of the text gets a dotted circle. A run against its script is turned round. Hangul, Thai, Indic and USE change some characters, and mirrored characters take each other's place | [`run.md`](run.md#first-clusters) |
| Normalise and map | Characters split, marks are sorted, characters compose, and `cmap` gives the glyphs | [`run.md`](run.md#characters-to-glyphs) |
| Cut | The scripts with syllables cut the run into them | [`clusters-of-letters.md`](clusters-of-letters.md#cutting-the-run-into-syllables) |
| Substitute | The lookups of `GSUB`, stage by stage, with the script's reordering between them, or `morx` | [`engine.md`](engine.md), [`apple.md`](apple.md) |
| Position | Glyphs take their advances, marks lose theirs early in some shapers, and `GPOS` applies | [`run.md`](run.md#who-positions-and-the-advances-of-marks), [`engine.md`](engine.md#9-adjustments-pairs-and-cursive-joins) |
| End | The rows below | |

### The end

The order matters, as each row works on what the rows above it left:

| | What happens | Where |
|---|---|---|
| 1 | The last lookup of `GPOS`, then `kern` | [`engine.md`](engine.md#11-the-kern-table) |
| 2 | Marks lose their advance, in the shapers that do this late | [`run.md`](run.md#who-positions-and-the-advances-of-marks) |
| 3 | Hidden glyphs lose their advance | [`run.md`](run.md#default-ignorables) |
| 4 | Marks and joined letters take the offsets of what they sit or hang on | P8 of `engine.md` |
| 5 | Without `GPOS`, marks are placed by outlines | [`run.md`](run.md#fallback-positions-of-marks) |
| 6 | A run shaped right to left is turned into the order of the page | |
| 7 | Hidden glyphs take the glyph of the space, or leave | [`run.md`](run.md#default-ignorables) |
| 8 | A stretched mark is repeated | [`clusters-of-letters.md`](clusters-of-letters.md#stretching) |
| 9 | Each glyph takes the flag of its cluster | [`run.md`](run.md#the-result) |

## What is not there

OpenType says what a sound table is, and not what becomes of a broken one. `F`:
one rule holds for `GSUB`, `GPOS`, `GDEF`, `morx` and all that is in them. *What
can't be read whole counts as not there, and nothing beside it changes.*

A part is whole if its header lies within the table, and so does all that its own
counts say it has. What it leads to by an offset is a part of its own. So damage
ends at the part that has it: a lookup keeps its other subtables, a subtable its
other rules, and a base its other anchors.

None but [`morx`](apple.md#9-malformed-tables) is checked in advance. Each part
is judged where a run comes to it, and the answer is the same whoever asks: a
feature that names a lookup, a rule that calls it, a question about a letter's
form, or what a face keeps of earlier runs.

A part that is not there mostly counts like one whose offset is null:

| Not there | What then holds |
|---|---|
| The header of `GSUB` or `GPOS`, or one of its lists of scripts, features and lookups. Also of another version than 1.0 and 1.1 | The face has no such table, and what serves faces without it does (`morx`, `kern`, outlines). HarfBuzz's version 1.2 is newer than OpenType 1.9 |
| A script, a language system, a feature | It names nothing |
| `FeatureVariations`, its list of records, or a table of substituted features, each also of another major version than 1 | It replaces no feature |
| A set of conditions, or a condition | It does not hold |
| A lookup | It does nothing |
| A subtable, one of a type or format that OpenType 1.9 does not define, a context of format 3 without input glyphs, an extension that leads to another one | It begins at no glyph, so the next subtable has its turn. HarfBuzz also reads formats that are newer, such as the 24-bit ones of ISO/IEC 14496-22 |
| A coverage | It covers no glyph |
| A class table | Every glyph has class 0. For `GDEF`'s glyph classes see T4 of [`engine.md`](engine.md#2-which-tables-count) |
| A list of rules, ligatures, alternates or pairs, a single rule or ligature | The next one has its turn. A context rule at a *null* offset does stand in the way of the next one (N2) |
| The pieces that a glyph is taken apart into | The next subtable has its turn. *No pieces*, or a null offset to them, delete the glyph (R4) |
| Marks with their anchors, a list of anchors, an anchor | It is null (A8) |
| A device table | It adds nothing |

[`kern`](engine.md#11-the-kern-table) (Q7) has a check of its own, and counts
whole or not at all.

## Limits

They bound what a hostile font can cost, and are wide enough for heavy
contextual fonts such as those for Nastaliq and Duployan to shape in full. All
are `F`.

| Limit | Value | Past it |
|---|---|---|
| Work of a run | 65.000 [units](../design.md#work-and-its-limits) for each of the first 5.000 characters, 2.200 for each of the rest, and 10.000 more | No further lookup applies ([the budget](engine.md#13-the-budget)) |
| Glyphs of a run | 400 for each character and 10.000 more | The same |
| Nested lookups | 32 levels | The call does nothing, and the run goes on (N9) |
| Syllable | 128 characters | It ends there, and the next one begins |
| Bytes checked in `kern`, or checked and kept of `morx` | 44 for each byte of the table and 10.000 more | `kern` does not count, and of `morx` no further subtable |
| Subtables that a recipe takes in from `GSUB` or `GPOS` | 1 for every 8 bytes of the table and 500 more, but 32.768 at most. No font is known to have more than 5.838 | A lookup past it does nothing |
| Conditions asked of `FeatureVariations` | 1 for every 2 bytes of the table and 500 more | A record with more of them does not hold |

The run's characters are those that the caller gave, without the context. At the
limit of glyphs or work each glyph stays as the lookups so far left it, and
marks still go to their bases, but without `GPOS` only those whose
[outlines](run.md#fallback-positions-of-marks) the work sufficed for. An advance
that only an outline gives is then that of the font's default location, and such a
[vertical origin](vertical.md#advances-and-origins) the ascender.

Nothing else has a limit: not the parts of a rule or a ligature, the marks in a
row, the length of a flagged range, nor the subtables of a table. They are
bounded by the run and the font, and going through them is work.

## What FæType leaves out

| Left out | What happens instead | Why |
|---|---|---|
| `mort`, `kerx`, `ankr`, `trak`, `feat`, formats 1 and 3 of `kern` | They are not read. A face without `GPOS` is positioned by its advances, by formats 0 and 2 of `kern` and by the outlines of its marks | `morx` took the place of `mort`. The others would position what `GPOS` does |
| A caller's features in a run that `morx` serves | They change nothing | OpenType's tags do not map onto Apple's settings |
| Arabic presentation forms for a font without joining features, and private-use glyphs for shifted Thai marks | They are not used | They make up for fonts older than the features |
| Zawgyi, an encoding of Burmese on Unicode's code points | Such text is shaped as if it were Unicode | Its code points mean other characters |
| Conditions and single lookups of `FeatureVariations` (V3), formats and minor versions newer than OpenType 1.9 | They do not hold and apply nothing | FæType follows OpenType 1.9 |
| OpenType tags in the private-use part of a language string | They are not read | A private-use subtag has no agreed meaning |
| The flags *unsafe to concatenate* and *safe to insert tatweel* | A glyph has one flag, *unsafe to break* | Layout asks for no other |

## Where FæType differs

Here HarfBuzz's output is not the reference. A comment that begins with
"FæType's own" stands above a case that shows one of these.

| Subject | FæType | Why |
|---|---|---|
| **Values and features** | | |
| Old fonts with wrong classes in `GDEF` (T5) | Their `GDEF` counts like any other | A list of single fonts to distrust is no rule |
| The value of a feature ([Values](run.md#what-a-caller-asks-for)) | It is any number. Past the list of alternates it changes nothing | A number means itself |
| A lookup under several features (R3) | It takes the value of the one that the caller named last. When the caller named none, it draws at random if `rand` is one of them | The caller's last word counts |
| How many features find [room](run.md#what-a-caller-asks-for) | 32 that differ from glyph to glyph, and any number for the whole run | A feature that is on everywhere needs no room |
| `rand` with a value ([Random alternates](run.md#random-alternates)) | Every value that the caller gives picks that alternate | No value needs a second meaning |
| Ranges for the word forms of USE ([settings](clusters-of-letters.md#a-shapers-features-and-the-callers)) | One that repeats the value of the whole run changes nothing. Any other is lost inside a word | A value means itself |
| `half` at 1 for a whole Indic run ([settings](clusters-of-letters.md#a-shapers-features-and-the-callers)) | A ZWNJ takes `half` away, and nothing else | A ZWNJ prevents half forms |
| [Language tags](run.md#languages) of some codes and of malformed strings | They follow from the registries and from RFC 5646 | These are the sources |
| **Lookups** | | |
| Letters of a ligature and pieces of a glyph (L8, A3) | Each has its own number, however many there are | A mark belongs to its own letter |
| The search for a mark's seat (A4) | Each subtable and each mark searches afresh | What one found says nothing of another |
| Chains of joined glyphs (P8), and how far apart two can be (P10) | They are added up whole, at any distance | A joined line must hold together |
| Joins that would close a ring (P7) | The glyph that the other now hangs on lets go of its own | Nothing can hang on itself |
| Nesting past the limit (N9) | That call does nothing, and the run goes on | One bad rule must not switch off all others |
| Long rules and many positions (N10) | They work at any length | The run bounds them |
| Marks in a row ([Order of marks](run.md#order-of-marks)) | They are sorted, however many | UAX #15 has no limit |
| Long ranges (C4) | They are flagged like short ones | The break is as unsafe |
| A deleted glyph that is flagged, beside another one of its cluster (C3) | The cluster keeps the flag | The break is as unsafe |
| Ranges behind an insertion in the same lookup (C6, and U2 of `apple.md`) | They are flagged | It is the safer flag |
| A rule that keeps to a syllable, and has lost its last glyph (N5) | Its records find no glyph of the next syllable | The feature works one syllable at a time |
| The amounts of the [limits](#limits), and what counts as work | FæType's own | They follow from what this shaper costs |
| Glyphs at the limit (W4, and [section 10](apple.md#10-the-budget) of `apple.md`) | None is lost | Text must not vanish |
| A run that spends its budget (W5) | It may differ by what was shaped before | What a face keeps saves work, and the budget counts work |
| [Damage](#what-is-not-there) in `GSUB`, `GPOS`, `GDEF` (T1, T2, T4) or `morx` (X1) | What can't be read whole is not there, and all beside it counts | One bad offset must not take a font's joins and marks |
| A lookup whose subtables have several types (T1) | Each extension is of the type that it names itself | It says so |
| Number of subtables in `kern` and `morx` (Q7, X14) | It has no limit | The bytes checked bound the time, and what `morx` keeps |
| Places of Thai and Lao marks, 0F39 and 0FC6 [without `GPOS`](run.md#fallback-positions-of-marks) | Thai and Lao marks go by their script and `Indic_Positional_Category`, the other two by their class | Unicode says where they stand. A list of single characters is no rule |
| Bounds of colour glyphs and of some CFF outlines, for the same and for [vertical origins](vertical.md#advances-and-origins) | Those of the outline | One measure for every glyph |
| [Vertical origins](vertical.md#advances-and-origins) of a CFF font with `vmtx` and without `VORG` | `vmtx`'s bearing gives them | OpenType's page on `vmtx` says so |
| The way of a mark above without `GPOS`, in a [vertical run](vertical.md#positions) | It counts from the base | It is that of a horizontal run |
| The table `kern` in a [vertical run](vertical.md#kerning) | A value above 0 moves glyphs apart, and one across the line leaves them their origins | OpenType's page says so |
| **Scripts** | | |
| A run [against its script](run.md#directions) | It is turned round by the graphemes of UAX #29, and no character goes on from the one that follows its own in the text. A [joiner](run.md#joiners-in-a-turned-run) stays between the two letters that it joins or parts | A letter keeps its marks, its syllable, its caret and the side on which it joins |
| The [context](run.md#the-start-of-the-text) of a run that is turned round, against its script or [from bottom to top](vertical.md#directions) | It is turned round with the run | Letters join the ones beside them, and a break is safe where no flag is |
| A Hangul [tone mark](run.md#hangul) before its syllable | It doesn't sort among the marks of the letter before | It belongs to its syllable |
| Hidden characters that a lookup replaced early in a USE run (S6) | They are drawn, as in every other shaper | Text must not vanish, and no page undoes a replacement |
| The [cut into syllables](clusters-of-letters.md#cutting-the-run-into-syllables) | It comes before every lookup, those of `rvrn`, the direction and fractions too | Microsoft's page cuts before it applies any feature |
| The unseen characters at the start of a USE run ([syllables](clusters-of-letters.md#use-syllables)) | No match leaves their syllable | Microsoft's page applies the features one cluster at a time |
| An Indic syllable [without a base](clusters-of-letters.md#clusters-of-indic-syllables), in a font without a dotted circle, whose clusters the arrangements leave out of order | It becomes one cluster | Clusters rise along the run |
| Broken syllables | Every one gets a [dotted circle](clusters-of-letters.md#dotted-circles-in-broken-syllables) | One rule, wherever the sign stands |
| Dotted circles of USE | They come before every lookup | Microsoft's page orders its stages so |
| [Long syllables](clusters-of-letters.md#cutting-the-run-into-syllables) | One that reaches the limit ends there, and keeps its clusters. One that grows later stays whole | Joined clusters would take carets and breaks from the text |
| [Vowel signs](clusters-of-letters.md#vowel-signs-that-imitate-another-letter) | Every sequence of the file counts in a run of any of these scripts | Microsoft's file lists sequences, not scripts |
| 11302, 1DFB and 20F0 in an Indic run, and 1DFB and the nuktas, tones and stackers of no script in a Myanmar one | Their script and category give their [kind](clusters-of-letters.md#kinds-of-indic-characters), and [Myanmar](clusters-of-letters.md#myanmar) has no place for the last three | Unicode's data decide where the pages of Microsoft name no character |
| Letters of another script in an Indic, Khmer or Myanmar run | They have no [kind](clusters-of-letters.md#kinds-of-indic-characters) | The pages of Microsoft describe one script each |
| The [reph](clusters-of-letters.md#reph) before a last halant | It goes directly before the halant after any number of matras | One rule for one matra and for more |
| 0E3B and 0EC7, which are unassigned, before [SARA AM](run.md#thai-and-lao) | They are no marks above, so NIKHAHIT doesn't go before them | Nobody knows what they are |
| A cluster that begins in one syllable and ends in another ([cutting](clusters-of-letters.md#cutting-the-run-into-syllables)) | It is flagged | The break is unsafe |
| The start of an Indic syllable where the glyph and the character before it disagree on [`init`](clusters-of-letters.md#init) | It is flagged | The break is unsafe |
| `init` and `stch` | Unassigned and private-use characters neither continue a word nor stand under a stretched mark | Nobody knows what they are |
| [Stretching](clusters-of-letters.md#stretching) | Copies are bounded by the glyph limit alone, pieces without width are drawn once, and left to right is the mirror image of right to left | A mark covers its text whatever the length, on either side alike |
| Context rules of format 3 when a letter's form is tested | The first glyph is tested [exactly](clusters-of-letters.md#forms-that-the-font-gives-a-letter) | The rule names its glyphs |
| A letter [joined](clusters-of-letters.md#joining-forms) to one before the run, across five marks or more | It is flagged | The break is unsafe: a run sees five characters before it |
| Marks 10EF4, 10EF6 and 10EF9 | They are [modifier combining marks](clusters-of-letters.md#order-of-arabic-marks) | Unicode 18 has them so |
| **`morx`** | | |
| Vertical forms (G3) | They are on in a vertical run | `vert` is on there too |
| A face with `GSUB` and `morx` (T2) | `GSUB` serves it | `GPOS` can then position its glyphs |
| Which glyphs start or finish a subtable (R4 to R6) | Those that the run holds when its turn comes, for any number of classes | Glyphs that are gone cannot start anything |
| Breaks near what a machine has marked or pushed, and in pieces that would skip it (U1, U3, U5) | They are flagged | The break is unsafe |
| Long tags in `ltag` (G1) | They are compared whole | A part of a tag is another tag |
| Long ranges and stacks (MR4, ML8) | A range of any length is rearranged, and the stack holds every push | The run bounds them |
| A letter that `morx` deletes before marks placed by outlines (D2) | It belongs to no group, so none is flagged for it | It has left when the marks are placed |
