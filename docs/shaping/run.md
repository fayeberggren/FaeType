# From text to the first lookup, and from the last lookup to the result

Everything in shaping that is not a lookup, a letter cluster of a complex script
or an Apple table. [`shaping.md`](shaping.md) defines the common words, the
order of the steps and the marks `H` and `F`. A rule here with neither mark is
that of the specification it names.

Code points are hexadecimal without `U+` in tables and lists. "em" is the font's
units per em, and all lengths are integers in font units.

| Term | Meaning here |
|---|---|
| Mark | A character of general category Mn, Mc or Me |
| Class | A mark's place in the [order of marks](#order-of-marks), which follows from its combining class in Unicode. Class 0 is "no class" |
| Grapheme | The characters that share one of the [first clusters](#first-clusters) |
| Requested direction | The direction the caller asks for |
| Shaped direction | The direction the lookups run in ([Directions](#directions)) |
| In force | A feature is in force when the font has it for the run's script and language and its largest value in the run is not 0 |

## The result

- **Order.** Glyphs come out in the order of the page, left to right or top to
  bottom. Text shaped right to left is reversed whole at the end, so a mark
  stands before its base in the output. `H`
- **Clusters.** They rise in the output of a left-to-right or top-to-bottom
  request and fall in that of any other, never both.
- **Flags.** After everything else, each glyph takes the flag of its cluster.
  `H`
- **Empty.** An empty run, and a run whose every glyph is removed, give no
  glyphs.

## First clusters

A character joins the one before it, whatever that is, in these cases and no
others. UAX #29 has more: here Hangul letters, CR LF, prepended marks, ZWNJ and
Indic conjuncts do not join (`H`), unless the run is shaped [against its
script](#directions).

| Joins the character before | Condition |
|---|---|
| Any mark | |
| 200D ZWJ, 1F3FB–1F3FF, FF9E–FF9F, E0020–E007F | |
| A character with `Extended_Pictographic` | Directly after a ZWJ, whatever is before the ZWJ |
| A regional indicator, 1F1E6–1F1FF | It is the 2nd, 4th, 6th… of an unbroken row of them |

The first character of the run starts a grapheme whatever it is.

## Directions

This section is about horizontal runs. [`vertical.md`](vertical.md#directions)
has the others.

**Native directions.** These scripts are right to left by the direction that UAX #9
gives their letters: Adlm Arab Armi Avst Chrs Cprt Elym Gara Hatr Hebr Khar Lydi
Mand Mani Mend Merc Mero Narb Nbat Nkoo Orkh Ougr Palm Phli Phlp Phnx Prti Rohg
Samr Sarb Sidt Sogd Sogo Syrc Thaa Yezi. Hung, Ital, Runr and Tfng have none, so
they are shaped as asked (`H`). Every other script is left to right.

**A request against the script.** (`H`)

- The graphemes are put in reverse order, each unchanged inside but for its
  [joiners](#joiners-in-a-turned-run), and shaped in the script's native
  direction. So Latin asked for right to left gives a mark after its base in the
  output, and no ligature `fi` from `f`, `i`.
- `F` What UAX #29 keeps together is one grapheme here too, such as a letter with
  its SARA AM, the letters of a Hangul syllable, or a conjunct. Only a
  `Prepended_Concatenation_Mark`, such as 06DD, does not join the character after
  it, as it spans a whole row of them.
- `F` No grapheme goes on into the next one of this order, which comes before it
  in the text. Marks sort and compose, and tone marks and SARA AM join, within
  their own. No [syllable](clusters-of-letters.md#cutting-the-run-into-syllables)
  and no [sequence with a vowel
  sign](clusters-of-letters.md#vowel-signs-that-imitate-another-letter) reaches
  over two. Only joining and lookups see them side by side.
- One exception: a run of a right-to-left script, asked for left to right, that
  holds a decimal digit (Nd) or a regional indicator and no letter (any category
  L) is shaped left to right.

**What follows which direction.** (`H`)

| Requested | Shaped |
|---|---|
| Mirroring, `ltra` `ltrm` `rtla` `rtlm`, the slices of a [ligature](#ligatures) | Lookups, which digits of a [fraction](#fractions) are the numerator, the shift of [marks](#who-positions-and-the-advances-of-marks), kerning |

### Joiners in a turned run

`F` A joiner at the end of a grapheme can speak of two things. If it says how its
letter joins the next one, it stands between these two in the new order as well.
If it says how its own letter looks, it stays behind that.

| In a run of | Goes before its grapheme |
|---|---|
| A [joining script](clusters-of-letters.md#joining-scripts) | Every ZWJ and ZWNJ behind the last character of the grapheme that is no joiner and not of Joining_Type T |
| Any other script | Every ZWNJ at the end of the grapheme |

- What goes there keeps its cluster, and several come in reverse order. Marks
  stay with their letter. So a letter joins on the side where its neighbour
  stands: 0628 200D 0020 asked for left to right gives the final form, as 0020
  200D 0628 does in Arabic's own direction, and 0628 200C 0628 two isolated ones.
- A ZWJ behind a halant, as in 0915 094D 200D, thus keeps its half form, a joiner
  before a mark still tells where that stands, and an emoji sequence stays whole.

## The start of the text

**Dotted circle.** (`H`) When the run begins the text, nothing precedes it, and
its first character is a mark, a glyph for 25CC goes before it, in its cluster,
for every shaper. Variation selectors and enclosing marks such as 0488 are marks
too. ZWJ is not. No circle comes when the font has no glyph for 25CC, or when
the caller says that the run does not begin the text.

**Context.** (`H`) Of the text around the run, five characters on each side
count, marks and hidden ones included. They matter to the joining of Arabic-type
letters, to `init` in Indic and to the dotted circle, and to nothing else. No
lookup sees them.

`F` A run that is turned round, [against its script](#directions) or [from bottom
to top](vertical.md#directions), has the text around it turned round too. For
joining and for `init` the text behind the run then stands before its first
glyph, and the text before the run behind its last one. So a letter has the same
form at the start or end of a line as in the whole text, wherever a break is
safe. HarfBuzz leaves the two where they are.

## Scripts and languages

**Script tags.** The OpenType script tag registry gives each script's tags.
These choices are not in it:

- For the nine Indic scripts that have three tags, all are looked for, the one
  ending in 3 first, then 2, then the old one: `bng3 bng2 beng`, `dev3 dev2
  deva`, `gjr3 gjr2 gujr`, `gur3 gur2 guru`, `knd3 knd2 knda`, `mlm3 mlm2 mlym`,
  `ory3 ory2 orya`, `tel3 tel2 telu`, `tml3 tml2 taml`. Burmese: `mym2 mymr`.
  `H`
- Hira, Kana and Hrkt share `kana`. Laoo is `lao `, Nkoo `nko `, Vaii `vai `,
  Yiii `yi `, Zmth `math`. Every other tag is the ISO 15924 code with a small
  first letter, also for a script that the registry lacks (`H`).

**Choice.** `GSUB` and `GPOS` choose apart from each other: the first of the
run's tags that the table lists, else `DFLT`, else `dflt`, else `latn` (`H`
beyond `DFLT`, which OpenType's chapter 2 asks for). With none of them the table
has no features for the run. OpenType has the lists of scripts and language
systems sorted, and an entry out of order need not be found.

**Language system.** The first of the run's [language tags](#languages) that the
script lists, else a record named `dflt` (`H`), else the script's default
language system. With none, the script has no features for the run.

**Two features of one tag** in a language system: the one it lists first
applies. `H`

## Languages

The language string is a BCP 47 tag, whose syntax RFC 5646 states. Its OpenType
language system tags follow from the registries by the rules here (`F`).

**Reading the string.**

- Capitals become small and `_` becomes `-`. The string ends at the first
  character that is no letter, digit or `-`: `TR_tr.UTF-8` is `tr-tr`. `H`
- A string that IANA's language subtag registry lists as grandfathered counts as
  its `Preferred-Value` there, and as its first subtag alone when it has none:
  `i-lux` is `lb`, `zh-min` is `zh`.
- Everything from the first subtag of one character on, such as `-u-` or `-x-`,
  is left out. So a string that begins with `x-` gives no tag, as does a run
  without a language.
- The *language* is the first subtag, or in its place a second one of three
  letters: `zh-yue` is `yue`. The *script* is the subtag of four letters
  directly after it, and the *region* the first subtag of two letters after it.

**The tags** come from the first of these that applies:

1. A script or variant after the language that has a tag of its own. The first
   in the string wins:

   | Subtag | Tag | Subtag | Tag |
   |---|---|---|---|
   | `arevmda` | HYE | `polyton` | PGR |
   | `fonipa` | IPPH | `provenc` | PRO |
   | `fonnapa` | APPH | `syre` | SYRE |
   | `fonupa` | UPPH | `syrj` | SYRJ |
   | `geok` | KGE | `syrn` | SYRN |

2. The language with its script or region. The upper row wins:

   | Language | Script or region | Tags |
   |---|---|---|
   | `zh` and the languages that it encompasses, but for `lzh` and `yue` | `Hans` | ZHS |
   | | HK | ZHH |
   | | MO | ZHTM ZHH |
   | | TW, `Hant` | ZHT |
   | `lzh`, `yue` | `Hans` | ZHS |
   | `ga` | `Latg` | IRT |
   | `mnw` | TH | MONT |
   | `ro` | MD | MOL ROM |

3. The language alone, by the list below. A code of three letters that is not in
   it gives its own capitals (`kor` KOR). Any other gives nothing.

**The list** is `src/shape/tables/languages.rs`, which `tools/ucd-gen/` makes
from the registries by the rules below.
[`tests/data/languages.txt`](../../tests/data/languages.txt) is the same list,
worked out apart, and a test compares the two.

- A code has the tags of the rows of OpenType's registry that name it in their
  column of ISO 639 codes. Where ISO 639-3 gives a code of three letters a form
  of two, the row names the form of two.
- After them come the tags of its `Macrolanguage` in IANA's registry. A code
  that has none by either has those of the languages that it encompasses.
- A code with a `Preferred-Value` has the tags of that value.
- Of several rows, one that names fewer languages comes first, then the alphabet
  decides. Deprecated rows come last. Three tags count at most.
- SYRE, SYRJ, SYRN, KGE and PGR belong only to the subtags of step 1.
- A code of three letters without a tag gives its own capitals. It gives none
  when IANA's registry has the code and the capitals are the tag of another
  language: `aba` is Abé, and ABA is Abaza.
- These codes are decided by name, for themselves and where the rules lead to
  them:

  | Code | Tags | Why |
  |---|---|---|
  | `ary` | MOR ARA | "Moroccan" is Moroccan Arabic, but its row names no code |
  | `dwk` `uki` | KUI | Both are kinds of Kui |
  | `mo` | MOL ROM | "Moldavian" has its own tag beside Romanian |
  | `qu` | QUZ | The other rows are those of single countries |
  | `xwo` | TOD | Todo is the script of Written Oirat |
  | `zh` | ZHS | Most Chinese is written in simplified characters |
  | `lzh` | ZHT | Literary Chinese is written in traditional ones |
  | `yue` | ZHH | Cantonese is written in Hong Kong most of all |

## Which shaper

The run's script and the script tag that `GSUB` chose for it decide (`H`):

| Script | Shaper | The Default shaper instead when |
|---|---|---|
| Arabic | Arabic | — |
| Syriac | Arabic | `GSUB` chose `DFLT` |
| Hebrew | Hebrew | — |
| Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam | Indic, or USE when the tag ends in 3, such as `dev3` | `GSUB` chose `DFLT` or `latn` |
| Khmer | Khmer | — |
| Myanmar | Myanmar | `GSUB` chose `DFLT`, `latn` or the old tag `mymr` |
| Thai, Lao | Thai | — |
| Hangul | Hangul | — |
| The USE scripts | USE | `GSUB` chose `DFLT` or `latn` |
| Every other, such as Latin, Greek, Chinese, Thaana, Samaritan and Mende Kikakui | Default | — |

The tag `dflt`, no matching tag and no `GSUB` at all leave a script its own
shaper.

**USE scripts**, by code (`H`): Adlm Ahom Bali Batk Berf Bhks Brah Bugi Buhd
Cakm Cham Chrs Cpmn Diak Dogr Dupl Egyp Elym Gara Gong Gonm Gran Gukh Hano Hmng
Hmnp Java Jurc Kali Kawi Khar Khoj Kits Krai Kthi Lana Lepc Limb Mahj Maka Mand
Mani Marc Medf Modi Mong Mtei Mult Nagm Nand Newa Nkoo Onao Ougr Pcun Phag Phlp
Plrd Rjng Rohg Saur Seal Shrd Sidd Sidt Sind Sinh Sogd Sogo Soyo Sund Sunu Sylo
Tagb Takr Tale Tavt Tayo Tfng Tglg Tibt Tirh Tnsa Todr Tols Toto Tutg Vith Wcho
Yezi Zanb.

**With `morx`** (`H`) a script's own shaper gives way to one that adds no
feature, stage or reordering of its own, keeps the advances of marks, and takes
`GPOS` without asking for `hebr`. Whether the run may use the `kern` table and
placed marks still follows the script.

## Features

### What is on

In a horizontal run, that is, and [`vertical.md`](vertical.md#features) has the
others:

| Feature | On for | Kind of rule |
|---|---|---|
| `rvrn` | The run, in a stage of its own before all others | OpenType, `rvrn` |
| `ltra` `ltrm` | The run, requested left to right | Registry |
| `rtla` | The run, requested right to left | Registry |
| `rtlm` | Requested right to left: each character that [mirroring](#mirroring) did not replace | `H`: also characters that need no mirror |
| `frac` `numr` `dnom` | [Fractions](#fractions) | `H` |
| `rand` | The run, [drawing at random](#random-alternates) | Registry; the drawing is `H` |
| `abvm` `blwm` `calt` `ccmp` `clig` `curs` `dist` `kern` `liga` `locl` `mark` `mkmk` `rclt` `rlig` | The run | Registry |

To these a script's shaper adds [its own](clusters-of-letters.md#stages), and
[Hangul](#hangul) three. Any other feature is off until asked for, whatever the
registry suggests (`H`).

**Two shapers take features away.** (`H`) In the Indic and Khmer shapers `liga`
never applies, *not even when the caller asks for it*, for the run or for a
range. Khmer's `clig` is always on, even when the caller turns it off.

### Stages

- After `rvrn`, the Default, Hebrew, Thai and Hangul shapers have a single
  stage. A feature that both the table above and [another shaper's
  stages](clusters-of-letters.md#stages) name belongs to the earlier of its two
  stages. `H`
- `rand` runs in the first of a shaper's stages, with the direction and fraction
  features. `H`
- A feature that only the caller names belongs to the last stage. `GPOS` has one
  stage. `H`
- In a stage each lookup runs once over the whole run, in the order of the
  lookup list, whatever the order of the features (OpenType, chapter 2).
- One lookup under several features of a stage runs once, at the glyphs where
  any of them is on. It steps over joiners (S5 of
  [`engine.md`](engine.md#4-what-a-lookup-sees)) when all of these features
  allow it. Whether it keeps to syllables is decided by one of the features
  alone: a required feature, which does not, else the one whose tag comes first
  in byte order. `H`

**Required feature.** OpenType's chapter 2 has it applied always. So it is on
for the whole run, a caller cannot turn it off, and no value or range reaches
it. It runs in the stage of its tag when a feature of that tag is on in the run,
and otherwise in the first stage, with `rvrn` (`H`).

### What a caller asks for

A request is a tag, a value and a range.

**Several requests for one tag** count in their order, after the default (`H`):

- A request for the whole run sets the value everywhere.
- A request for a range lays its value over what is there, for its range only.
- When the last request is for the whole run, no range counts. When a range
  comes last, *all* ranges of that tag count, also those before a whole-run
  request: `salt[0:1]=1, salt=0, salt[2:3]=1` is on, off, on.
- Requests for ranges are laid over the shaper's own choices too: `calt[0:2]`
  switches `calt` on for Hangul letters that the shaper leaves out.

**Which glyphs a range holds.** (`H`) A glyph is in the range when its cluster
is, once graphemes, normalisation and dotted circles have joined clusters, and
before any lookup and any reordering of syllables. The end is exclusive. A range
that begins at a mark misses it, and one over a base alone takes its marks
along. An empty or reversed range holds nothing.

**Values.** (`F`)

- 0 turns the feature off. A tag whose largest value in the run is 0 counts as
  absent.
- In an alternate substitution, *n* picks the *n*-th alternate. Past the end of
  the list it changes nothing. In any other lookup every value but 0 means "on".
- Each lookup of a glyph sees the value that its feature has there, and one that
  serves several features takes its value by R3 of [`engine.md`](engine.md). A
  ligature forms only when the feature is on at every glyph it takes in.

**Room.** (`F`) A feature that is on for the whole run with one value takes no
room, and neither does one that the font lacks. Of the others, which are on at
some glyphs and off at others or have several values, 32 find room, the shaper's
own first. Past that, those that the caller named last are off. Two values of
one feature count twice.

### Random alternates

`rand` is on for the whole run by default, and then it draws. A value that the
caller gives picks that alternate, as in another feature (`F`). R3 of
[`engine.md`](engine.md) says when a lookup under several features draws.

- Each glyph that an alternate substitution replaces draws once, in the order
  the lookup replaces them. The alternate is number (x mod count) + 1. `H`
- The numbers are xₙ₊₁ = 48271 · xₙ mod (2³¹ − 1), from x₀ = 1, so 48271 is what
  the first draw uses. They start afresh in each run. This is the generator that
  the C++ standard calls `minstd_rand`. `H`

### Fractions

A fraction is 2044 FRACTION SLASH with at least one decimal digit (Nd) directly
before it and one directly after it, as the glyphs stand after normalisation. It
reaches as far as the digits do. A mark, a hidden character or a superscript
digit ends it, and 002F is no fraction slash. (`H`; the registry asks for `frac`
when the user does.)

It applies when `frac` is in force, or both `numr` and `dnom` are:

| Characters | Features, shaped left to right | Shaped right to left |
|---|---|---|
| Digits before the slash | `frac` `numr` | `frac` `dnom` |
| The slash | `frac` | `frac` |
| Digits after it | `frac` `dnom` | `frac` `numr` |

The fraction is one flagged range. In `1⁄2⁄3` the `2` belongs to both fractions
and has all three features.

## Mirroring

When the requested direction is right to left, each character with a
`Bidi_Mirroring_Glyph` that the font has a glyph for is replaced by it (UAX #9,
rule L4) before anything of the next section. Every other character gets `rtlm`:
letters, characters such as ∑ that have no mirrored one, and a bracket whose
mirrored one the font lacks.

## Characters to glyphs

The marks of a letter are split, sorted and composed again, so that the letter
becomes what the font has, and `cmap` gives the glyphs. Some shapers differ
(`H`):

| Shaper | Difference |
|---|---|
| Hebrew | One mark [moves](#hebrew) after the sort, and letters and points can compose into presentation forms |
| Arabic | Some marks come [before all classes](clusters-of-letters.md#order-of-arabic-marks) |
| Indic, Khmer, Myanmar, USE | They split wherever the font has the parts, even when it has the composed glyph |
| Indic | 0931, 09DC, 09DD and 0B94 stay whole. 09AF 09BC composes to 09DF, which Unicode excludes. No mark is composed into another mark, so a split vowel sign stays split |
| Khmer | 17BE, 17BF, 17C0, 17C4 and 17C5 split into 17C1 and themselves. No mark is composed into another mark |
| USE | No mark is composed into another mark |
| Hangul | It splits only what the font has no glyph for and composes nothing here, as it puts [syllables](#hangul) together before |

### Splitting

A character splits step by step, one pair mapping of `UnicodeData.txt` at a time
(UAX #15): into its first part and a last one, then the first part again. A step
is *usable* when the font has a glyph for the first part and for every last part
so far. The depth taken is `H`:

| Character | Default, Hebrew, Arabic, Thai | Hangul | Indic, Khmer, Myanmar, USE |
|---|---|---|---|
| No mark follows it | Whole when the font has it, else the first usable step | the same | The last usable step, even when the font has it |
| A mark follows it, or it is such a mark | The last usable step | Whole when the font has it, else the first usable step | The last usable step |

- "No mark follows it" is also true of a mark, such as 0344 alone.
- The parts keep the character's cluster.
- When no step is usable, the character is itself where the font has it. Else
  come, in this order, a [space](#spaces-and-the-hyphen), the hyphen, and glyph 0.
  A character with glyph 0 keeps its properties: a mark stays a mark, a hidden
  one stays hidden.

### Order of marks

Each unbroken row of marks with a class other than 0 is sorted by class, equal
ones keeping their order (UAX #15), however long the row is (`F`).

The classes stand in Unicode's order, with these exceptions (`H`):

| Marks | Order of their classes in Unicode | Source |
|---|---|---|
| Hebrew points | 24 25 21 23 19 11 12 13 15 16 17 18 10 14 20 22 26 | The manual of the font SBL Hebrew, appendix B. That 10 and 14 follow 17 and 18 is observed |
| Arabic marks | 33 27 28 29 30 31 32 34 35 36 | Unicode's FAQ on normalisation |
| Telugu 84 and 91, Thai 103 | 84 91 103, directly before 7 | Observed: Telugu's come before 7 and 9, Thai's before 9 |
| Tibetan vowels | 129 132 130, with the mark 0F39 before them | Observed |
| 0FC6 and 1A60 | After all others | Observed |

### Joining again

UAX #15's composition, with these conditions (`H` where it differs). A mark goes
into the last glyph of class 0 before it when

- both compose to a character that is no composition exclusion,
- the font has that character, and
- every glyph between them was itself composed away, or the one directly before
  the mark has a lower class than the mark.

The glyph of class 0 may be a mark itself, except in the Indic, Khmer and USE
shapers.

So `a` + acute + cedilla is `á` + cedilla: the cedilla sorts first but `a` has
no form with it, and the acute, of a higher class, still reaches the `a`. A
second acute does not, being of the same class as the one before it. A CGJ has
class 0, so it ends a sorted row, and a composition does not reach across it.

### Variation selectors

They are FE00–FE0F and E0100–E01EF here. Mongolian ones are ordinary marks of
class 0 to this section.

- A character with a selector that the font's format 14 `cmap` subtable names,
  among its default entries too, is one glyph for the two, and their clusters
  are one already (OpenType, `cmap`). Otherwise both stay, each with its
  ordinary glyph, and the selector is hidden at the end.
- A second selector after a used one stays.
- In a base with its marks where a selector occurs anywhere, nothing splits, and
  a missing space or hyphen gets no replacement. `H`
- The group still sorts and joins as above, a selector that stayed having class
  0: `a` + acute + selector gives `á` + selector, and `a` + selector + acute
  joins nothing. `H`

### Spaces and the hyphen

A space that the font lacks takes the glyph of 0020, when there is one, and
keeps its own width (`H`; the *Space characters* table of the Unicode core
specification names the widths loosely):

| Space | Width |
|---|---|
| 00A0 | That of 0020 |
| 2000 2002 | em / 2 |
| 2001 2003 3000 | em |
| 2004, 2005, 2006, 2009, 200A | em / 3, / 4, / 6, / 5, / 16, rounded to the nearest, halves up |
| 205F | 4 · em / 18, rounded down |
| 2007 | The advance of the first digit from 0 to 9 that the font has, else of 0020 |
| 2008 | The advance of the full stop, else of the comma, else of 0020 |
| 202F | Half of 0020's advance, rounded towards 0 |

- 2000 and 2001 split into 2002 and 2003 first (UAX #15), when the font has
  these.
- 1680 has no replacement, as it is drawn as a line.
- The width is set before `GPOS` and kerning, which add to it. It holds whatever
  `GSUB` made of the glyph, except in a ligature.

2011 NON-BREAKING HYPHEN takes the glyph of 2010 when the font lacks it. `H`

## Default ignorables

**Which.** `Default_Ignorable_Code_Point` of Unicode's
`DerivedCoreProperties.txt`, without 115F, 1160, 3164, FFA0 and 1BCA0–1BCA3.
Those eight show their glyph, or glyph 0 when the font lacks them. `H`

They keep their own glyphs through `GSUB` and `GPOS`, so that an emoji sequence
can form a ligature that names the ZWJ as a part. S5 and S6 of
[`engine.md`](engine.md#4-what-a-lookup-sees) say how lookups meet them, and
that one which a lookup of `GSUB` replaced is hidden no more.

**Positions.** (`H`) After the last lookup and kerning, a hidden glyph's advance
becomes 0, and so does its offset along the line. Its offset across the line
stays.

**Glyphs.** (`H`) Last of all, each takes the glyph of 0020. In a font without
one they are removed, a hidden character with glyph 0 too, and their clusters go
the way of C2 of [`engine.md`](engine.md#8-clusters-and-unsafe-to-break), in the
order of the output.

## Who positions, and the advances of marks

**Who.** (`H`)

| Provider | Positions the run when | Shapers |
|---|---|---|
| `GPOS` | The font has a valid one. It need *not* list the run's script: a table without any script still counts, and then nothing kerns or places marks | All. In the Hebrew shaper it counts only when it chose `hebr` |
| `kern` | No `kern` feature comes from `GPOS` for the run, or `GPOS` does not position it. The feature turned off for the whole run counts as missing, but then `kern` is off as well | Default, Arabic, Hebrew, Hangul |
| [Placement by outlines](#fallback-positions-of-marks) | Neither `GPOS` nor a `kern` table with a subtable that moves glyphs across the line positions it. Whether the feature `kern` is on makes no difference | Default, Arabic, Hebrew, Hangul |

**Marks lose their advance** by shaper (`H`). A mark is here a glyph of `GDEF`
class 3, or in a font without `GDEF` classes one of a character of category Mn
that is not hidden:

| When | Shapers |
|---|---|
| Before `GPOS`, whose lookups can then add to it | Myanmar, USE |
| After `GPOS` and kerning | Default, Arabic, Hebrew, Thai |
| Never | Hangul, Indic, Khmer |

- With `morx` it happens only in scripts of the Default shaper.
- **The shift.** When neither `GPOS` nor a `kern` across the line is there, and
  the run is shaped left to right, the mark also moves back by the advance it
  loses, so that it hangs over the glyph before it. Shaped right to left it does
  not move. With `morx` it never does.

## Fallback positions of marks

All of it but the places of Thai and Lao marks and the bounds is `H`. The
Unicode core specification describes the classes only as places around a letter.

**Bounds.** (`F`) The ink of a mark or base is the bounds of its outline, as
`FaceInstance::extents` gives them. HarfBuzz's differ for glyphs in colour, for
some accented glyphs of CFF fonts, and by a unit for some CFF outlines. Loading
outlines is [work](../design.md#work-and-its-limits). Once the run's is spent, a
base has no box, and a mark goes with its origin to that of its base.

**Groups.** A group is a base, which is a glyph that is neither a mark nor
hidden, with all marks and hidden glyphs after it. The group is a flagged range,
which shows only where clusters differ, as over 200B. Marks before the run's
first base stay where they are, unless a hidden glyph precedes them: then the
first hidden glyph is their base, at the width its own glyph has. A ligature
whose first character is an Mn counts as a base, unless all its characters are
marks.

**The box.** It starts as the base's: from the base's x offset, as wide as the
base's advance in the font (not the kerned one), and as high as its ink, moved
by its y offset. Its origin is the base's as drawn, so offsets of the base carry
over. An empty outline, as a space has, is ink of size 0 on the origin. When the
font has no outline or bitmap table for the glyph, there is no box: then the
marks of category Mn lose their advance, with the shift of the section above,
and stay where they are.

**Each mark with a class** loses its advance and takes a place on the box. The
classes are Unicode's own numbers, whatever the [order of
marks](#order-of-marks):

| Place | Unicode's classes |
|---|---|
| Below, centred | 10–18, 20, 22, 29, 32, 129, 132, 220 |
| Below, to the right | 222 |
| Below, to the left | 218 |
| Below, centred, touching | 202 |
| Below, to the left, touching | 200 |
| Below, double | 233 |
| Above, centred | 26–28, 30, 31, 33–36, 130, 230 |
| Above, to the right | 24, 232 |
| Above, to the left | 19, 25, 228 |
| Above, centred, touching | 23, 214 |
| Above, to the right, touching | 216 |
| Above, double | 234 |
| Centred, at its own height | Every other class but 0, such as 1, 6–9, 21, 84, 91, 224, 226, 240 |

**Thai and Lao marks** do so too, whatever their class, 0 included. They go by
their script and their `Indic_Positional_Category` in Unicode (`F`): Thai's to
the right, Lao's centred, those of the category Bottom (0E38–0E3A, 0EB8–0EBA and
0EBC) below, and all others, whose category is Top, above.

**Across.** Left and right put the mark's ink edge on the same edge of the box.
Centred puts the ink's left edge (box width − ink width) / 2, rounded towards 0,
to the right of the box's. A double mark's ink is centred on the box's right edge
when the shaped direction is left to right, and on its left edge when it is right
to left.

**Up and down.** The gap is em / 16, rounded down, and 0 for the touching
places.

- Below: the ink's top goes to the box's bottom − gap. A mark that would have to
  move up for that keeps its height.
- Above: the ink's bottom goes to the box's top + gap. When the mark has to move
  by y ≤ 0 for that, it moves by only half: y − (y / 2 rounded towards 0).

**The next mark** starts from the ink edge of the mark just placed, when it has
the same place in the table and the same letter of a ligature. Otherwise it
starts from the base's own box again. So a mark above, to the right, does not
climb over an acute.

**Others in the group.** Any other glyph, such as a spacing mark, an enclosing
one or a hidden character, keeps its advance and its place, and the marks after
it still land on the base. A mark with an empty outline is placed as a point.

### Ligatures

A base of the class *ligature* that a ligature of n letters made is cut into n
slices of width / n, and a mark lands on the slice of the letter it followed. A
mark that followed no letter of that ligature, such as every mark after the
ligature's last glyph, takes the last one. Letter i, from 0, is slice i from the
left when the *requested* direction is left to right and slice n − 1 − i when it
is right to left. A base of any other class stays whole (`H`), as a ligature
that `GDEF` calls none does.

## Hangul

The Hangul shaper works on syllables before normalisation. The Unicode core
specification's section 3.12 has the arithmetic, and OpenType's Korean page
names `ljmo`, `vjmo` and `tjmo`. What it does by what the font has is `H`.

| Letters | All, old ones included | Those that compose |
|---|---|---|
| L, leading | 1100–115F, A960–A97C | 1100–1112 |
| V, vowel | 1160–11A7, D7B0–D7C6 | 1161–1175 |
| T, trailing | 11A8–11FF, D7CB–D7FB | 11A8–11C2 |

LV and LVT are the syllables AC00–D7A3 without and with a trailing letter. The
first row that holds counts:

| Text | Condition | Result |
|---|---|---|
| L V, L V T | All letters compose and the font has the syllable | The syllable |
| L V, L V T | Otherwise | The letters, each with its feature |
| LV T | T composes and the font has the LVT | The LVT |
| LV T | The font has the LV, its L and its V | L V T, each with its feature, the T even when the font lacks it |
| LV, LVT | The font lacks it and has all its letters | The letters, each with its feature. A T after them stays outside, without a feature |
| LVT | The font lacks it and has its LV and T, and no variation selector follows | LV T, the T outside |
| LV, LVT | Otherwise | As it is, glyph 0 when the font lacks it. A T after it stays outside |

- Every result is one cluster. It takes in nothing but the text of its row.
- L V is read with a T of any kind that follows. So a T that does not compose
  keeps the L and the V apart too.
- It is unsafe to break between an LV, or its letters, and a T that stayed
  outside. One case is safe: a T that does not compose, after an LV that became
  letters.
- A letter outside these rows has no feature. The three features step over
  joiners.
- `calt` is off for every L, V and T, though it stays on for syllables and other
  text. A caller's range for `calt` turns it on for them. For this tag every
  range counts, even before a last request for the whole run.

**Tone marks** 302E and 302F are written before their syllable.

| Before the tone mark | Its glyph's advance | Result |
|---|---|---|
| A result of the table, but for a syllable of glyph 0 and a T outside, or 25CC, which the font may lack | Not 0, or no glyph | Tone, syllable, in one cluster |
| the same | 0 | Unchanged: syllable, tone |
| Anything else, another tone mark included | Not 0, or no glyph | Tone, dotted circle |
| the same | 0 | Dotted circle, tone |

- The dotted circle comes only when the font has 25CC, and shares the tone
  mark's cluster. Without it the tone mark stays alone.
- A tone mark that moved stays beside its syllable, whatever marks end the letter
  before it. `F`
- Marks that follow are sorted but nothing is composed. Marks keep their
  advances, except those that [fallback placement](#fallback-positions-of-marks)
  puts on a syllable.

## Hebrew

**Presentation forms.** (`H`) When `GPOS` applies no `mark` feature to the run,
a letter and a point also compose into the forms FB1D to FB4E that
`UnicodeData.txt` decomposes into them, by the rules of [Joining
again](#joining-again), though Unicode excludes these from composition. FB2A and
FB2B also compose with 05BC, into FB2C and FB2D. `mark` is missing when `GPOS`
has no `hebr` script, when its language system does not list it, and when the
caller turns it off for the whole run. A caller's range that turns it off
everywhere does not count.

**Order.** (`H`) After the sort *one* mark moves per sorted row: at the first
place where a patah or qamats, then a sheva or hiriq, then a meteg or a mark of
class 220 stand side by side, the last two change places. Later places stay. In
Unicode's numbers these are 17 or 18, 10 or 14, and 22 or 220, which
[sort](#order-of-marks) in that order.

## Thai and Lao

OpenType's Thai and Lao page asks for the split of SARA AM and the move of
NIKHAHIT. The marks it passes and the clusters are `H`.

- 0E33 becomes 0E4D 0E32, and 0EB3 becomes 0ECD 0EB2, even when the font has the
  first and lacks the others.
- 0E4D or 0ECD moves before the unbroken row of marks directly before it that
  are above the letter: 0E31, 0E34–0E37 and 0E47–0E4E in Thai, 0EB1, 0EB4–0EB7,
  0EBB and 0EC8–0ECE in Lao. Marks of either script count in both. A mark below
  stops it.
- One cluster joins the character before the place where it lands, if any, and
  everything up to and including the 0E32 or 0EB2.
- It happens before normalisation, and only in the Thai shaper: a run of another
  script keeps SARA AM whole.
