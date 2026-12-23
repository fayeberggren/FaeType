# Scripts whose letters form syllables or join

Indic, Khmer, Myanmar, every script of the Universal Shaping Engine (USE), and
the joining scripts. [`shaping.md`](shaping.md) defines the common words and the
marks `H` and `F`. A rule here with neither mark is that of the specification it
names. In a list or table under one `H`, all of it is meant.

- "Microsoft's page" is the page for the script under
  <https://learn.microsoft.com/en-us/typography/script-development/>:
  `devanagari`, `bengali`, … `khmer`, `myanmar`, `arabic`, `syriac`, `use`.
- "The category" of a character is its `Indic_Syllabic_Category`, "the position"
  its `Indic_Positional_Category`, both of Unicode 18.0.0.
- Code points are hexadecimal without `U+`.

| Term | Meaning here |
|---|---|
| Syllable | The unit that a shaper cuts the run into. Microsoft's page for USE calls it a cluster |
| Kind | What a shaper takes a character for, such as consonant or matra. Glyphs inherit it from their characters |
| Head, slot | A syllable is a *head* and what follows it. A table of *slots* lists what may follow, in its order. Every slot may stay empty, and nothing can stand between two slots |

## What all four syllable shapers share

The four are Indic, Khmer, Myanmar and USE.

### Kinds stay with glyphs

A character gets its kind after normalisation, so a split vowel's parts have one
each. (`H` for the rest of this section.)

- A replaced glyph keeps its kind. A ligature has the kind of its first
  component, and each piece of a glyph that was split has the kind of the whole.
- A ligature no longer *is* a letter, halant, matra or joiner where a rule below
  asks for one, and stays so when it is split later. Rules that care say "plain"
  for a glyph that never ligated. Khmer and Myanmar go by the kind alone, but for
  the base of a Myanmar syllable.

### Cutting the run into syllables

Each shaper has a table of its types of syllable. At each point the longest
syllable of any type wins (`H`), and of equally long ones the type listed first.
A syllable has at least one character, also where a type's head and slots may
all be empty.

- **When.** `F` The cut is made once, on the characters, before every lookup, as
  the page for USE cuts before it applies any feature.
- **Afterwards** no lookup changes a boundary. A ligature lies in the syllable
  of its first glyph, and a piece in that of its glyph. A syllable that lost its
  first glyphs keeps its type. Two syllables stay two when what stood between
  them is taken or deleted: Ka, halant, ZWNJ, Ka with the ZWNJ deleted is no
  conjunct.
- **Lookups stay inside.** Where the [stages](#stages) say so, a match with its
  backtrack and lookahead lies in one syllable (the pages ask for this).
- **Flags.** Each syllable is flagged as a range when it is cut. So no break is
  safe inside one, whatever the font does. `H` The next syllable can begin inside
  the last cluster of this one. No break is safe before that cluster, wherever its
  glyphs go. `F`
- **Long syllables.** `F` A match ends at the [limit](shaping.md#limits) at the
  latest, and the next syllable begins there. The clusters stay as they are.
- **Turned round.** `F` In a run [against its script](run.md#directions) a
  syllable ends with its grapheme at the latest.
- **Growth.** `F` A syllable that grows later stays one syllable, whatever its
  length.

### Vowel signs that imitate another letter

The Indic shaper and USE put a dotted circle into the sequences of
`IndicShapingInvalidCluster.txt`, as Microsoft's page for USE asks. The rest is
`H`:

- `F` All sequences of the file count in every run of these shapers.
- The circle is a character 25CC, put before the last character of the sequence
  before normalisation, in that character's cluster. It comes also when the font
  has no 25CC, as glyph 0. It is a base like any other when syllables are cut.
- Default-ignorable characters between the characters do not count.
- The run is read character by character. As soon as a sequence is complete it
  gets its circle, and reading begins anew behind it. So 0A85 0ABE 0AC5 gets one
  circle, after 0A85: the pair is complete before the triple is.
- The range from the first character of the sequence to the last, with any
  default-ignorables after it, is flagged.

### Dotted circles in broken syllables

Each shaper has a type *broken* for signs without a base. Every such syllable
(`F`) gets one circle, however many signs it holds. `H`: Microsoft's page for
USE gives each stray mark a syllable and a circle of its own.

- **Condition.** The font maps 25CC. Otherwise the syllable stays without one.
  `H`: the pages for Khmer and others ask for the missing glyph.
- **Place.** (`H`) Before the syllable's first glyph, but after a leading repha
  (category Consonant_Preceding_Repha, and in USE also Consonant_Prefixed). So a
  broken syllable that begins with Ra and halant gets its circle before the Ra,
  which then makes no reph.
- **What it is.** (`H`) It takes the first glyph's cluster and the features of
  that glyph, and is a base to the arrangement. Until a lookup replaces it, it
  has no `GDEF` class, whatever `GDEF` says of the glyph, so a lookup that skips
  bases does not skip it.
- **When.** See the [stages](#stages). `F`: in USE they come before every
  lookup, as Microsoft's page orders its stages. So a lookup of any stage can
  take the circle. The [joining forms](#joining-forms) are settled before that,
  so a circle parts no two letters that join.

### A shaper's features and the caller's

Each shaper turns some features on for single glyphs: the reph's for the reph,
half forms for what precedes the base, and so on. A caller's settings of these
features change that as follows (`H`):

| Setting | Effect |
|---|---|
| 0 for the whole run | As if the font lacked the feature, also where a rule below asks whether the font has it |
| 1 for the whole run | The feature is on at every glyph, and no later choice of the shaper takes it away. A ZWNJ still takes `half` [in an Indic run](#glyphs-that-each-indic-feature-reaches), and nothing else (`F`) |
| 1 for a range | On in the range as well as where the shaper has it |
| 0 for a range | Works on features that are on for the whole run, and on the joining forms of [joining scripts](#joining-scripts). Without effect on the glyph-by-glyph features of Indic, Khmer and USE, since the shaper chooses those glyphs later |

A value of 2 or more counts as 1 in this table (`F`).

One exception, the word forms of [USE](#word-forms-in-scripts-that-do-not-join):
one with a value for the whole run is on everywhere, and the others go by place.
So does one that only a range sets, or that a range gives another value than the
whole run. In a word the range's setting is then lost, whatever its value (`F`).

## Stages

A stage's lookups run together, in the order of the lookup list. "Alone" gives
each feature a stage of its own. "Inside" keeps matches inside syllables. The
features that [every shaper has](run.md#what-is-on) and a table does not name
are in its last stage ("common"), and the caller's own ones too. `rvrn`, `rand`
and the direction and fraction features come before the first row, but in USE
after the circles (`F`). In Arabic and Syriac all of them but `rvrn` share the
first row's stage (`H`).

**Indic.** Microsoft's pages have this order, except: `locl` and `ccmp` share a
stage, and the old and new models share one order (`H`).

| Stage | Features | Inside | Joiners |
|---|---|---|---|
| 1 | `locl` `ccmp` | Yes | Stepped over |
| | *circles, first arrangement* | | |
| 2–12, alone | `nukt` `akhn` `rphf` `rkrf` `pref` `blwf` `abvf` `half` `pstf` `vatu` `cjct` | Yes | Seen |
| | *second arrangement* | | |
| 13 | `init` `pres` `abvs` `blws` `psts` `haln` | Yes | Seen |
| 13 | common | No | Stepped over |

**Khmer.** Microsoft's page applies `pref`, `blwf`, `abvf` and `pstf` one after
the other. One stage for all is `H`, and so is `cfar`, which it lacks.

| Stage | Features | Inside | Joiners |
|---|---|---|---|
| | *circles, arrangement* | | |
| 1 | `locl` `ccmp` | Yes | Stepped over |
| 1 | `pref` `blwf` `abvf` `pstf` `cfar` | Yes | Seen |
| 2 | `pres` `abvs` `blws` `psts` | No | Seen |
| 2 | common, with `clig` always | No | Stepped over |

**Myanmar.** The order is that of Microsoft's page.

| Stage | Features | Inside | Joiners |
|---|---|---|---|
| 1 | `locl` `ccmp` | Yes | Stepped over |
| | *circles, arrangement* | | |
| 2–5, alone | `rphf` `pref` `blwf` `pstf` | Yes | ZWJ seen |
| 6 | `pres` `abvs` `blws` `psts` | No | ZWJ seen |
| 6 | common | No | Stepped over |

**USE.** The groups are those of Microsoft's page. `H`: stage 5 comes before the
common features instead of beside them.

| Stage | Features | Inside | Joiners |
|---|---|---|---|
| | *circles* | | |
| 1 | `locl` `ccmp` `nukt` | Yes | Stepped over |
| 1 | `akhn` | Yes | ZWJ seen |
| 2, 3, alone | `rphf`, `pref` | Yes | ZWJ seen |
| 4 | `rkrf` `abvf` `blwf` `half` `pstf` `vatu` `cjct` | Yes | ZWJ seen |
| | *arrangement* | | |
| 5 | `isol` `init` `medi` `fina` | No | Stepped over |
| 6 | `abvs` `blws` `haln` `pres` `psts` | No | ZWJ seen |
| 6 | common | No | Stepped over |

**Arabic and Syriac.** Microsoft's pages have the order `ccmp` … `mset`.

| Stage | Features |
|---|---|
| 1 | [`stch`](#stretching) |
| 2 | `ccmp` `locl` |
| 3–9, alone | `isol` `fina` `fin2` `fin3` `medi` `med2` `init` |
| 10 | `rlig` |
| 11 | `calt` |
| 12 | `liga` `clig` `mset`, common |

- None stays inside anything. All named ones but `stch` have "ZWJ seen".
- In Syriac runs, `rlig` and `calt` share a stage. `H`
- When the language system that the run chose in `GSUB` or in `GPOS` lists
  `rclt`, `calt` joins the last stage, with it, and in Syriac `rlig` with both,
  even if the font has no `calt`. `H`: the registry only says that `rclt` and
  `calt` interact. Listing is enough, whether `rclt` has lookups or not, loses
  them to feature variations, or is turned off by the caller.

**Joiners.** What "stepped over" and "seen" mean (`H`, but the pages imply it by
having joiners in the patterns):

| In the tables | Input glyphs | Backtrack and lookahead |
|---|---|---|
| Stepped over | A match steps over ZWJ. ZWNJ stops it | It steps over both |
| ZWJ seen | Both stop it | It steps over both |
| Seen | Both stop it | It steps over ZWJ. ZWNJ stops it |

## Indic

Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada and
Malayalam. Microsoft's nine pages share one text, cited here as "the page".

**Model.** The run is in the *new* model when the tag that `GSUB` chose for it
ends in 2 (`dev2`). Any other tag, no script chosen, or no `GSUB` at all means
the *old* model. (The page has the tags. The rest is `H`.) A tag ending in 3
means USE.

### Kinds of Indic characters

The page lists characters by script. The category gives the same kinds. A
character has one if its `Script_Extensions` have one of the nine scripts, or if
its script is `Common` or `Inherited`. Any other has none.

| Kind | Categories |
|---|---|
| consonant | Consonant, Consonant_Dead |
| ra | Listed below |
| medial | Consonant_Medial, which only 0A75 has |
| stacker | Consonant_With_Stacker |
| repha | Consonant_Preceding_Repha |
| vowel | Vowel_Independent |
| matra | Vowel_Dependent, Pure_Killer |
| halant | Virama |
| nukta | Nukta |
| sign | Bindu, Visarga, Syllable_Modifier, Gemination_Mark, when they have a position |
| loose sign | The same categories, without a position |
| tone | Cantillation_Mark |
| placeholder | Consonant_Placeholder, Number |
| symbol | Avagraha |
| zwj, zwnj | Joiner, Non_Joiner |

These characters have another kind than their category gives (`H`, observed;
some are on the page):

| Kind | Characters |
|---|---|
| ra | 0930 09B0 09F0 0A30 0AB0 0B30 0BB0 0C30 0CB0 0D30 |
| consonant | 0A72 0A73 |
| sign | 0953 0954 |
| tone | 1CE2–1CE8 1CED |
| symbol | 1CE9–1CEC 1CEE–1CF1 A8F2–A8F7 |
| matra | 0A51 |
| late matra | 0A40, which may follow a sign |
| nukta | 0AFB 0B55 |
| placeholder | 09FC 0C80 0D04 2015 2022 25FB–25FE |
| circle | 25CC |

`F` So 11302, which is of Grantha alone, has no kind, while 1DFB is a sign and
20F0 a tone.

A *letter* below is a glyph of the kinds consonant, ra, medial, stacker, vowel,
placeholder or circle.

### Indic syllables

What the slots hold:

| Part | Is |
|---|---|
| nuktas | At most two nuktas |
| full letter | A consonant or ra, then at most one ZWJ, then nuktas |
| link | A halant. One joiner may stand before it. A ZWJ may stand behind it, and one nukta behind that ZWJ |
| vowel sign | A matra, or a late matra with at most one sign or loose sign directly before it. Any number of joiners may stand in front, and one nukta and then one halant behind |
| reph | A ra and a halant, or a repha |

| Slot | Holds |
|---|---|
| 1 | Any number of pairs of a link and a full letter |
| 2 | One medial |
| 3 | One link, *or* a halant and a ZWNJ, *or* any number of vowel signs |
| 4 | One or two signs or loose signs. One joiner may stand before them and one ZWNJ behind them |
| 5 | Any number of tones |

| Type | Head | Slots |
|---|---|---|
| letter | A full letter. A repha or a stacker may stand before it | 1 to 5 |
| letter | A vowel and nuktas. A reph may stand before them | 1 to 5, or a single ZWJ in their place |
| letter | A placeholder and nuktas, with a repha or a stacker before them or not; or a circle and nuktas, with a reph before them or not | 1 to 5 |
| foreign | A symbol and at most one nukta | 4 and 5 |
| foreign | A single loose sign | None |
| broken | Nuktas, with a reph before them or not | 1 to 5 |
| foreign | Any single character | None |

The page has looser rules for the three heads of the type *letter*, with one
matra of each side and no limit on what repeats. What differs is `H`. Above all,
a ZWNJ after a halant ends the syllable, where the page goes on. The arrangements
touch only the types *letter* and *broken*.

### Forms that the font gives a letter

After `locl` and `ccmp`, each glyph that is a letter has a *below-base form*, a
*post-base form*, or neither, and is then a *full* letter:

- below-base when a lookup of `blwf` or of `vatu` takes it with the virama;
- otherwise post-base when a lookup of `pstf` or `pref` does.

"With the virama" means one of the two sequences virama + letter and letter +
virama, with the glyph that the font maps the script's virama to (094D 09CD 0A4D
0ACD 0B4D 0BCD 0C4D 0CCD 0D4D). If it maps none, every letter is full.

"Takes" means that the lookup has a rule whose input is exactly that sequence,
every glyph of it tested (`F`): a ligature, or a context rule, whatever that
rule then does. Lookup flags do not matter. In the new model a context rule with
backtrack or lookahead does not count, except in Malayalam. In the old model it
counts.

The page asks for this test by ligatures without context, with `locl` on, virama +
letter in the new model and letter + virama in the old one. So these are `H`:
both orders in both models, `vatu`, contexts in the old model and Malayalam, and
no `locl`.

### The base

The page's rule finds the base from the end of the syllable: pass letters that
have a below-base or post-base form, post-base ones only after below-base ones
(so once a below-base form was passed, a post-base form is the base), and stop
at the first full letter. If there is none, the letter passed last is the base.
In addition (`H`):

- The search ends at a ZWJ that directly follows a halant, also where either
  begins a ligature. The letter passed last is the base. If none was passed, the
  syllable has no base, and everything in it counts as before the base: matras
  and signs too stay in their order.
- The [reph](#reph) and the joiners after it are not searched.
- 0A75, the medial, ends the search as a full letter but takes the
  [place](#order-inside-the-syllable) of what stands before it. So such a
  syllable has no base either.

**After the basic features** the base can have merged into a ligature, so it is
looked for again (`H`, the page speaks only of "the main consonant"). Let *f* be
the first glyph whose place is *base* or later. The first row that fits gives
the base:

| Case | Base |
|---|---|
| There is no *f* | None: the base is *lost* |
| `pref` was given to a glyph after *f*, and the first such glyph is no ligature, or one that was split again | That glyph, or the first after it that is no plain halant. *Lost* if there is none |
| *f* has the place *base*, or is the syllable's first glyph | *f* |
| Otherwise | The glyph before *f* |

- In Malayalam, unformed below-base letters come first. Look at the pairs of a
  plain halant, with joiners around it, and one glyph, as they follow *f* (or
  the base of the `pref` row) without a gap. The last of these glyphs that is a
  letter with the place *below* is the base.
- `pref` counts as given also where the caller has it on for the whole run.
- A nukta or a plain halant is never the base while a glyph stands before it:
  the base goes back to the first glyph before it that is neither, or to the
  syllable's first.
- In this search and from here on, a piece of a split ligature that is the
  virama's glyph is a plain halant again.

### Order inside the syllable

The first arrangement, between stages 1 and 2, sorts each syllable by *place*,
keeping the order within a place. The page has the parts and says where matras
go by class. The table states the places completely (`H` beyond the page):

| | Place | What goes there |
|---|---|---|
| 1 | start | Attached glyphs, below, that nothing precedes |
| 2 | reph | The [reph](#reph) |
| 3 | left | Matras of the left. The last typed comes first, each with what is attached to it |
| 4 | before the base | Everything else before the base |
| 5 | base | The base |
| 6 | after main | Matras, below |
| 7 | before below | Matras, and 0B01 |
| 8 | below | Letters after the base with a below-base form, and 0A51 |
| 9 | after below | Matras |
| 10 | post | Letters after the base with a post-base form |
| 11 | after post | Matras |
| 12 | signs | Signs, loose signs, tones and symbols |

**Matras** by position. Left is Left. Above is Top or Top_And_Left. Below is
Bottom, Top_And_Bottom or Top_And_Bottom_And_Left. Every position with Right is
right.

| Script | Above | Below | Right |
|---|---|---|---|
| Devanagari | after below | after below | after below |
| Bengali | after below | after below | after post |
| Gurmukhi | after post | after post | after post |
| Gujarati | after below | after post | after post |
| Oriya | after main | after below | after post |
| Tamil | after below | after post | after post |
| Telugu | before below | before below | 0C41 0C42 before below, 0C43 0C44 after below |
| Kannada | before below | before below | 0CBE 0CC0–0CC2 before below, 0CC3 0CC4 0CC7 0CC8 0CCA 0CCB 0CD5 0CD6 after below |
| Malayalam | after below | after post | after post |

The character's own script decides, not the run's. These are the classes of the
pages' tables, except that the page for Gurmukhi has 0A47 0A48 0A4B 0A4C *after
below*. Bengali 0981 and Gurmukhi 0A01 0A02 0A70 0A71 are *after post* on the
pages and *signs* here. `H`

**Attached glyphs** (`H`). Halants, nuktas, joiners and the medial 0A75 have no
place of their own:

- Each takes the place of the nearest glyph before it that is no sign, or
  *start* if there is none. A halant that would get *left* takes instead the
  place of the nearest glyph before it that is not *left*, if there is one. What
  is attached behind that halant still gets *left*.
- Then each letter after the base gives its place to all that stands between it
  and the previous letter or matra after the base, or else the base. So a halant
  goes with the letter that follows it.
- A sign directly before a late matra goes with the matra.

**Old model.** Before the sort, the first halant after the base, also one that
begins a ligature, moves to just after the last letter of the syllable: Ka,
halant, Da becomes Ka, Da, halant, as the old features expect consonant + halant
(the page). In Kannada it stays when another halant stands anywhere behind that
last letter (`H`).

**Kannada.** Where a syllable begins with Ra, halant, ZWJ, the halant and the
ZWJ change places first and join clusters, so the Ra makes no reph in a usual
font. `H` (The Unicode core specification describes the spelling.)

### Reph

**Which glyphs.** Only at the start of a syllable of three glyphs or more, and
only when the font has `rphf`:

| Script | The reph is | Condition |
|---|---|---|
| Malayalam | The repha 0D4E | None, also in shorter syllables and without `rphf` |
| Telugu | The first two glyphs and the ZWJ behind them | `rphf` [takes](#forms-that-the-font-gives-a-letter) the first two or all three |
| The seven others | The first two glyphs | No joiner follows, and `rphf` takes the two |

- In a usual font the two are Ra and halant. Nothing else asks for that: where
  `rphf` also takes Ka and halant, these become a reph as well. Where it takes a
  halant first, that keeps the place *start* and does not move. `H`
- Joiners that follow belong to the reph too.
- If the rest of the syllable gives no base, the first glyph of the reph is the
  base, and letters after it take the places of their forms. A reph that is one
  or two glyphs with its joiners is then none: the Ra of Ra, halant, Ka, halant,
  ZWJ is a full one. A longer one, as in Telugu, keeps the place *reph*.
- The page has Ra + halant alone. The rest is `H`, and Telugu's ZWJ is from the
  Unicode core specification.

**Final place.** The second arrangement moves the reph when it is at the start
of the syllable and `rphf` made a ligature that was not split again. Malayalam's
repha moves when it is *not* such a ligature. The first of these that applies
gives the place (steps b to e of the page, with exceptions):

1. After the first plain halant between the reph and the base (or the end, if
   the base is lost), and after a ZWJ behind that halant, if that too is before
   the base.
2. By script, when the syllable has a base:

| Script | Place |
|---|---|
| Oriya, Malayalam | After the base and all glyphs up to the place *after main* |
| Bengali | After the base, before the first glyph of the place *post*, *after post* or *signs* |
| The others | At the end, before *signs* |

3. Without a base, at the end, before *signs*.

`H`: Rule 1 holds for Tamil, Telugu and Kannada too, which the page excludes.
The page's Devanagari and Gujarati reph goes before post-base forms, and its
Gurmukhi and Bengali one next to the below-base forms.

When the reph goes to the end, the last glyph before the signs is a plain
halant, and a plain matra stands between the base and it, the reph goes directly
before the halant. `H` for one matra, `F` for more.

### Left matras

The first arrangement puts them at the front. The second moves them, with all
that is attached, towards the base, if the syllable has two glyphs or more and
the base is not its first one:

- In Malayalam and Tamil they go directly before the base. `H`
- Elsewhere they go after the last plain halant before the base (the page). A
  halant that a ZWJ follows does not count, even if that ZWJ is the base, and the
  search goes on before it. (`H`: the page puts the matra after such a ZWJ.)
- If a matra is met before a halant is, or nothing is, they stay in front.
- When the base is lost, the last glyph stands for it here. `H`

### Forms of Ra that go before the base

Among the letters after the base, the first two glyphs side by side that `pref`
takes are given that feature, and no others (the page: one per syllable). If
they became a ligature that was not split again, that moves (the page, with `H`
for the details):

- after the last plain halant or matra before the base, and after a ZWJ that
  follows such a halant, or to the start of the syllable;
- in Malayalam and Tamil, directly before the base.

Otherwise they stay, and hold the [base](#the-base).

### Glyphs that each Indic feature reaches

| Feature | On at |
|---|---|
| `nukt` `akhn` `rkrf` `vatu` `cjct` `pres` `abvs` `blws` `psts` `haln` | All glyphs |
| `rphf` | The reph |
| `half` | All before the base, the reph included |
| `blwf` | All after the base. In the new model also all before it, Telugu and Kannada excepted. In old Devanagari also each Ra + halant before the base that no ZWJ follows, where a ligature counts as its first letter (`H`) |
| `abvf` `pstf` | All after the base |
| `pref` | The pair [above](#forms-of-ra-that-go-before-the-base) |
| `init` | [Below](#init) |

- The base itself has none of the glyph-by-glyph features. `H`
- A ZWNJ, as in Ka, ZWNJ, halant, Ga, takes `half` from the glyphs before it,
  back to the nearest letter and including it (the page has the ZWNJ prevent the
  half form).
- The page gives each feature the glyphs of its part. Reaching all glyphs of a
  side is `H`.

### init

`init` is on at a syllable's first glyph when that has the place *left* after
the second arrangement, and no word goes on before it. A word goes on when the
glyph before, as its own syllable's features leave it (`F`), is a letter, a mark
or a format character (general categories L, M and Cf). For the run's first glyph
the character before its cluster in the text counts, or in a run that is turned
round the one behind the run, which [stands there](run.md#the-start-of-the-text)
(`F`).

| Before the syllable | `init` | Flag |
|---|---|---|
| A glyph with which a word goes on | Off | The two glyphs around the boundary |
| Another glyph | On | The two glyphs, if a word goes on from the character that a run beginning with the syllable would have before it (`F`) |
| The context, whatever it is | By the rule | None |

The page for Bengali has "at the beginning of a word". What a word is, is `H`,
and so are the flags, and `init` in the other eight scripts.

### Clusters of Indic syllables

(`H`)

- The first arrangement in the old model joins everything from the base to the
  end. The halant that moves joins what it crosses first, and then ends that
  range, so what only shares a cluster with the last letter stays apart.
- In the new model, look at the glyphs from the base on. Where the same glyphs
  stand before a boundary as did before the sort, the boundary stays, and the
  glyphs between two such boundaries join. The base begins a new range.
- Neither joins anything before the base, or in a syllable without one, but for
  what the halant crosses (`F`).
- In the second arrangement each move joins the range it crosses: from the
  leftmost left matra's final place through the base, also when the matras stay
  in front, from the syllable's start through the reph's final place, and from
  the `pref` form's final place through its old one.
- If a syllable without a base, which a font without a dotted circle leaves so,
  then has a cluster before a lower one, the whole syllable joins. `F`

## Khmer

**Splits.** The five vowels that Microsoft's page calls split, 17BE 17BF 17C0
17C4 and 17C5, become 17C1 and themselves, before anything else.

**Kinds.** (`H`) Characters of the scripts `Common` and `Inherited` have the
kinds of the [Indic table](#kinds-of-indic-characters), and those of other
scripts none. The script's own have these. A matra has one of four kinds, by its
position. The page's chart has other classes for 17CC (robat), 17D3 (a sign on
numbers) and 17DD (a sign above).

| Kind | Characters |
|---|---|
| consonant, also an independent vowel | 1780–1799 179B–17B3 |
| ra | 179A |
| halant | 17D2, the COENG |
| shifter | 17C9 17CA 17CC |
| over | 17C6 17CB 17CD–17D1 |
| end | 17C7 17C8 17D3 17DD |
| left, above, below, right | 17C1–17C3; 17B7–17BA 17BE; 17BB–17BD; 17B6 17BF 17C0 17C4 17C5 |
| placeholder | 17D9 17E0–17E9, and the circle 25CC |
| none | Every other |

**Syllables.** A *base* below is a consonant or a ra. A *full letter* is a base
and at most one shifter, which may have one joiner before it.

| Slot | Holds |
|---|---|
| 1 | One shifter |
| 2 | Any number of pairs of a halant and a full letter |
| 3 | One halant, which ends the syllable, *or* what the slots 4 to 9 hold |
| 4 | One left matra |
| 5 | One below matra |
| 6 | One above matra. One joiner may stand before it |
| 7 | One right matra |
| 8 | A halant and a base |
| 9 | Any number of ends |

Overs can stand before, between and after the slots 4 to 7, any number in each
place, and each with any number of joiners before it.

| Type | Head | Slots |
|---|---|---|
| letter | A full letter or a placeholder | 1 to 9 |
| broken | None | 1 to 9 |
| foreign | Any single character | None |

The page has at most two subscripts and no overs between the matras. Taking more
is `H`.

**Order.** The syllables *letter* and *broken* are arranged, before any lookup:

- Look at the first two halants that have a glyph after them in the syllable,
  the first glyph not counted. The first of the two that a ra follows goes to
  the front, with its ra. (The page: subscript Ro goes before the base. The
  limit of two is its limit on subscripts.)
- Each left matra goes to the front as well. Whatever goes to the front goes
  before what went there earlier (`H` for two or more).
- A move joins the range from the front to the old place. `H`

**Features.** `pref` is on at the halant and ra that moved. `cfar` is on at all
that stood after them. `blwf`, `abvf` and `pstf` are on at every glyph but the
first, before the moves. `H`: the page picks one of the three by the type of
subscript or vowel. The others are on everywhere.

## Myanmar

Microsoft's page is the source, but where `H` stands.

**Kinds.** As for Khmer, with these for the script's own characters. The page's
names are in parentheses.

| Kind | Characters |
|---|---|
| consonant, also an independent vowel | 1000–1003 1005–101A 101C–102A 103F 104E 1050–1055 105B–105D 1061 1065 1066 106E–1070 1075–1081 108E A9E0–A9E4 A9E7–A9EF A9FA–A9FE AA60–AA6F AA71–AA73 AA7A AA7E AA7F |
| ra | 1004 101B 105A |
| halant | 1039 |
| asat (As) | 103A |
| dot (DB) | 1037 AA7C AA7D |
| anusvara (A) | 1032 1036 |
| medial ya (MY), ra (MR), wa (MW), ha (MH), la | 103B 105E 105F; 103C; 103D 1082; 103E; 1060. The page has 1060 in MH |
| pwo (PT) | 1063 1064 1069–106D AA7B |
| sign (V) | 1038 1087–108D 108F 109A–109C |
| selector (VS) | FE00–FE0F |
| left, above, below, right (VPre…) | 1031 1084; 102D 102E 1033–1035 1071–1074 1085 1086 109D A9E5; 102F 1030 1058 1059; 102B 102C 1056 1057 1062 1067 1068 1083 |
| placeholder (GB) | 1040–104B 1090–1099 A9F0–A9F9 AA74–AA76 116D0–116E3, and the circle 25CC |
| none | Every other |

`F` The slots have no place for a nukta, a tone or a stacker of the Indic table,
so each is a syllable of the type *foreign*.

**Syllables.** A *kinzi* is a ra, an asat and a halant. A *base* is a consonant
or a ra. A *dot group* is a dot and at most one asat.

| Slot | Holds |
|---|---|
| 1 | Any number of pairs of a halant and a base, each with at most one selector behind it |
| 2 | One halant, which ends the syllable, *or* what the slots 3 to 9 hold |
| 3 | Any number of asats |
| 4 | Medials, at most one of each and in this order: ya, an asat, ra, wa, ha, la. One more asat may follow if there is a wa, a ha or a la |
| 5 | Any number of left matras, each with at most one selector behind it |
| 6 | Above matras, below matras and anusvaras, in this order, any number of each, and one dot group |
| 7 | Any number of these rows: a right matra, at most one ha, at most one la, asats, above matras, anusvaras, and at most one dot group |
| 8 | Any number of signs, loose signs and pwos. Behind a pwo can stand anusvaras, one dot and one asat, in this order |
| 9 | One joiner |

| Type | Head | Slots |
|---|---|---|
| letter | A base or a placeholder, and at most one selector. A kinzi may stand before it | 1 to 9 |
| foreign | A single joiner or loose sign | None |
| broken | At most one kinzi and at most one selector | 1 to 9 |
| foreign | Any single character | None |

Beyond the page (`H`): la apart from ha, repeated left matras each with a
selector, and digit zero as a base.

**Order** in the syllables *letter* and *broken*, by the page:

| Part | Goes |
|---|---|
| Left matras | To the front. The last typed comes first (`H`: the page moves them as a block), each with its selector |
| Medial ra | Directly before the base, after what else precedes the base |
| Base | The first letter, a kinzi's not counted, or without one the first glyph that is not in a kinzi. A ligature is no letter (`H`) |
| Kinzi at the start | Directly after the base |
| Anusvara | In the first unbroken row of below matras and anusvaras that begins with a matra, the anusvaras go before the matras |
| The rest | Stays in order |

The other glyphs go by their kind, ligatures or not, and so do the three of a
kinzi. A selector goes where the glyph before it goes, but one directly behind a
kinzi stays before the base. A glyph that moves joins the range it crosses, the
reversal of left matras none beyond that. `H`

**Features.** All are on at every glyph.

## Universal Shaping Engine

Microsoft's page is the source. The names of the classes are the page's, but for
AL, TT, ST, SY, FX and GAP, which it lacks. All deviations are `H`.

### USE classes

By category and position, read with Microsoft's two additional files over
Unicode's (Consonant_Final_Modifier there counts as Syllable_Modifier). The
first row that fits decides:

| Class | Characters |
|---|---|
| O | All characters of the scripts Arabic, Lao, Samaritan, Syriac and Thai |
| CGJ | Joiner (so ZWJ is no class of its own). Every default-ignorable mark, so 034F and all variation selectors |
| B | Number, Consonant, Consonant_Head_Letter, Tone_Letter, Vowel_Independent. Any character of Joining_Type C, D, L or R. Of general category Lo also Avagraha, Bindu, Consonant_Final, Consonant_Medial, Consonant_Subjoined, Vowel, Vowel_Dependent |
| GB | Consonant_Placeholder. *Not* 2015 2022 25FB–25FE, which the page names: they are O |
| AL | 0DCA |
| TT | 1A60 |
| H | Virama |
| ST | Invisible_Stacker. In the page these four are all H |
| N, HN | Brahmi_Joining_Number, Number_Joiner |
| CS, RK, SUB | Consonant_With_Stacker, Reordering_Killer, Consonant_Subjoined |
| R | Consonant_Preceding_Repha, Consonant_Prefixed |
| ZWNJ | Non_Joiner |
| G HR HM J SB SE | Hieroglyphs by category, as on the page |
| M… | Consonant_Medial, Consonant_Initial_Postfixed |
| CM… | Nukta, Gemination_Mark, Consonant_Killer |
| SY… | Symbol_Modifier, which the page has in CM |
| V… | Vowel, Vowel_Dependent, Pure_Killer |
| VM… | Bindu, Visarga, Tone_Mark, Cantillation_Mark, Register_Shifter. Also 1CE2–1CE8 1CED, which have no category |
| F… | Consonant_Final, Consonant_Succeeding_Repha |
| FX… | Syllable_Modifier, the page's FM. Without a position FXPst |
| WJ | Of category Other and default-ignorable, but not 115F 1160 3164 FFA0 1BCA0–1BCA3 |
| GAP | General category Zs, which the page has in O. No sign attaches to GAP and WJ |
| O | Everything else: the page's IND, O, Rsv and S |

The classes with … end in Pre, Abv, Blw or Pst, by the position:

| | V | The others |
|---|---|---|
| Pre | Left and all with Left | Left, Top_And_Bottom_And_Left |
| Abv | Top and all others with Top | Top |
| Blw | Bottom, Overstruck, Bottom_And_Right | Bottom, Overstruck, Bottom_And_Left, Bottom_And_Right |
| Pst | Right | Right |

Overrides beside Microsoft's files: 0F18 0F19 0F3E 0F3F are Vowel_Dependent, and
11302 11303 114C1 have the position Top.

### USE syllables

**Characters that the cut does not see:** every one of the class CGJ, so also
ZWJ and the variation selectors, and a ZWNJ when the next character that is no
CGJ is a mark (general category M), and in a run that is
[turned round](run.md#directions) one of the same grapheme (`F`). They belong to
the syllable they follow. Those at the start of the run are a syllable of their
own of the type *letter*, and `F` no match leaves it. (The page describes both
characters, and has a break between two ZWJ.)

The slots that follow a letter. "Row" means any number of each, in the order
given. A *linker* is an H, AL, ST or TT.

| Slot | Holds |
|---|---|
| 1 | A row of CMAbv, CMBlw |
| 2 | Any number of subjoined letters: a linker and a B, or a SUB, each with what slot 1 holds behind it |
| 3 | One ST or one RK, which ends the slots, *or* what the slots 4 to 9 hold |
| 4 | At most one each of MPre, MAbv, MBlw, MPst, in this order |
| 5 | A row of VPre, VAbv, VBlw, VPst, *or* one H |
| 6 | One AL |
| 7 | A row of VMPre, VMAbv, VMBlw, VMPst |
| 8 | Any number of pairs of a TT and a B |
| 9 | One TT, *or* a row of FAbv, FBlw, FPst and then either a row of FXAbv, FXBlw or one FXPst |

The other things that can follow a head:

| Name | Holds |
|---|---|
| symbol signs | A row of SYAbv, SYBlw, with at least one of the two |
| digits | Any number of pairs of an HN and an N, then at most one HN |
| quadrat | A G, then at most one HR, at most one HM, and any number of SE |

| Type | Head | Followed by |
|---|---|---|
| letter | A B. An R or a CS may stand before it | The slots |
| number | An N | Digits |
| symbol | A GB. An R or a CS may stand before it | The slots |
| symbol | An O, a GB or an SB | The slots or symbol signs |
| foreign | Any number of SB, and a quadrat | Any number of these: a J, any number of SB, and at most one quadrat |
| foreign | A single FXPst | Nothing |
| broken | At most one R | The slots, symbol signs or digits |
| foreign | Any single character | Nothing |

Every syllable of the table but the single characters can end in one ZWNJ.

Differences from the page: any O can carry the signs of a letter, a halant can
follow a medial, Tai Tham's TT and Sinhala's AL have uses of their own, and
final modifiers can repeat. A ZWNJ with nothing before it that no mark follows
is *broken*, and gets a circle. But in a run [against its
script](run.md#joiners-in-a-turned-run), where it stands before what it ends, it
is a syllable of its own without a type (`F`).

### Moves of USE

**What features change.** `pref` is on at all glyphs, and `rphf` at the first
three, a circle included, as the page has it. A repha is made of a letter and its
halant, and the third glyph leaves room for a CS before them or for a nukta or a
joiner with them. Where the first glyph is an R, `rphf` is on at that one alone.

- The first glyph of a syllable that `rphf` replaced, in whatever way, becomes an
  R, whoever turned the feature on there. (`F` where a caller asks for `rphf` on
  a range.)
- The first glyph that `pref` replaced becomes a VPre.

**Order.** In *letter*, *symbol* and *broken* syllables, in the arrangement
after stage 4. A *stop* is a plain glyph of class H, AL or ST.

- An R at the start goes after the base: before the first glyph that is a stop
  or of a class F…, FX…, M…, V… or VM…, or to the end. An R elsewhere does not
  move.
- Each VPre and VMPre goes back to just after the last stop before it, or to the
  start. A later one goes before an earlier one.
- When a lookup split a VPre or VMPre, only its first piece moves, as the page
  has it for split vowels. A later one stays, also once it has taken marks into
  itself ([L2](engine.md#6-ligatures-and-their-marks)), and so does a VPre or
  VMPre that is at home in a ligature (`H`).
- A move joins the range it crosses.
- Medials before the base (MPre) stay, as the page says.

### Word forms in scripts that do not join

The page has `isol`, `init`, `medi` and `fina` for joining scripts only. In the
other USE scripts, a font that has at least one of the four gets them by
syllable (`H`):

- A word is an unbroken row of *letter*, *number* and *broken* syllables. All
  others are outside, so also those of a GB. (`F` where a character that the cut
  does not see stands between it and the R or CS before it.)
- A syllable with a ZWNJ in it is the last of its word.
- All glyphs of the only syllable of a word have `isol`, of the first `init`, of
  the last `fina`, of the others `medi`. This is settled before stage 1.
- Each two neighbours in a word are flagged as one range.

## Joining scripts

The Arabic shaper serves Arabic and Syriac. In USE, these scripts join by the
same rules, letter by letter: Adlam, Chorasmian, Hanifi Rohingya, Mandaic,
Manichaean, Mongolian, N'Ko, Old Uyghur, Phags-pa, Psalter Pahlavi and Sogdian
(`H`).

### Joining forms

Section 9.2 of the Unicode core specification gives the forms from
`Joining_Type` (`DerivedJoiningType.txt`; a character not listed is U).
Join-causing characters (C), such as 0640 and ZWJ, are treated as D, so they too
have the four features. A U or T character has none. A font without these
features gets no forms, though its letters are flagged all the same. In addition
(`H`):

- **Context.** On each side the nearest character of the caller's
  [context](run.md#the-start-of-the-text) that is not T joins as if it were in
  the run. Nothing there counts as U.
- **Alaph**, a character of Joining_Group Alaph, follows this table instead. It
  exists only in the Arabic shaper. (Section 9.3 of the core specification and
  Microsoft's page have the last column's `fin2` and `fin3` at the end of a
  word, and `med2` inside.)

| Before it, T skipped | A letter that joins backwards (D, C, R) follows | None follows |
|---|---|---|
| D, C or L, so it joins | `med2` | `fina` |
| R of the group Dalath_Rish | `isol` | `fin3` |
| Another R | `isol` | `fin2` |
| U or nothing | `isol` | `isol` |

- **Mongolian** 180B–180D and 180F have the feature of the character before
  them, whatever it is, in a run of the script Mongolian. Elsewhere they are
  transparent like other marks, and so is one that begins the run, even if the run
  is [turned round](run.md#directions) and it then stands behind another letter
  (`F`).
- **Flags.** Where a letter joins the next, or an Alaph's form depends on the
  next, the range from the letter through the next letter, marks between them
  included, is flagged. If that next one is context, the range goes to the end
  of the run. Context before the run's first glyph flags nothing, unless five or
  more T characters stand between its letter and the first one of the run. A line
  that is cut before that one no longer sees the letter, so the range from the
  start of the run through it is flagged (`F`). In a run that is
  [turned round](run.md#directions), a grapheme can hold two characters that are
  not T, beside the joiners that [go before it](run.md#joiners-in-a-turned-run):
  a letter and a spacing mark of another script, or a ZWJ and such a mark. The
  next letter on each side of it then stands beside the one that is farther off
  in the text, so all from the one of them to the other is flagged (`F`).

### Order of Arabic marks

UAX #53 has its modifier combining marks (MCM) come first in each row of marks,
if they lead their class. The list is `Modifier_Combining_Mark` of Unicode
18.0.0's `PropList.txt`, all of it (`F`). So a row stands in this order:

1. the modifiers that lead the marks of class 220,
2. those that lead the marks of class 230,
3. all other marks, by their [classes](run.md#order-of-marks).

A modifier leads when only modifiers stand before it in its class. Marks of one
place keep their order.

For the [composition](run.md#joining-again) that follows, the first two places
are classes too, lower than all others (`H`). So a mark there blocks no mark but
one of its own place: 0627 06DC 0653 becomes 0622 06DC, which it does not in
another shaper.

### Stretching

Microsoft's page for Syriac defines `stch`: it splits a glyph into pieces, of
which every second one repeats until the mark covers its text. The rest is `H`.

**Which glyphs.** The first, third, fifth… piece of a glyph that `stch` split is
drawn once. The second, fourth… repeats. Pieces that stand side by side act as
one mark, even if they come from two. Its text is all that follows, up to the
next piece or the first glyph that is neither of these: a default-ignorable that
no lookup replaced, or a letter without case, a mark, a number or a symbol
(general categories Lm, Lo, M, N and S). So Latin letters, spaces and
punctuation end it.

**How often.** After `GPOS` and the zeroing of marks, let *t* be the text's
width, *f* that of the pieces drawn once, *r* that of the *k* repeating ones,
and *s* = *t* − *f* the space left for these.

| Case | Each repeating piece is drawn | Shift |
|---|---|---|
| *r* > 0 and *s* > *r* | *n* = ⌈*s* / *r*⌉ times. Copies overlap by ⌊(*n*·*r* − *s*) / ((*n* − 1)·*k*)⌋ | 0 |
| *s* ≤ *r* | Once | ⌊(*r* − *s*) / 2⌋, so the mark sticks out evenly |
| *r* = 0 < *s* | Once. `F` | 0 |

`F`: only the run's [glyph limit](shaping.md#limits) bounds the copies. Where
they would pass it, each piece is drawn once, without a shift. The
[budget](engine.md#13-the-budget) is then spent (W3), so the pieces of all marks
after it are drawn once too.

**Where.** All pieces get the advance 0 and stay before the text. Each piece's
copies stand side by side in the output. In right-to-left runs they are laid
from the mark's origin, the right edge of the text, to the left: the first
piece's right edge is at the origin plus the shift, and each copy but a piece's
first goes back to the right by the overlap. [Left-to-right
runs](run.md#directions), which are numbers alone, are the mirror image (`F`):
the first piece's left edge is at the origin minus the shift. The range from the
first piece to the end of the text is flagged.
