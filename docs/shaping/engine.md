# Lookups: `GSUB`, `GPOS`, `GDEF` and `kern`

What a font's lookups do to a run. OpenType defines the tables: this text names
the page for each part, and has every point where the page is silent or FæType
does otherwise. [`shaping.md`](shaping.md) defines the common words and the
marks `spec`, `H` and `F`.

## 1. How to read it

| Page | Address |
|---|---|
| Common | *OpenType Layout Common Table Formats*, <https://learn.microsoft.com/en-us/typography/opentype/spec/chapter2> |
| `GSUB`, `GPOS`, `GDEF`, `kern` | The same address, with the table's name in small letters in place of `chapter2` |
| Apple's `kern` | <https://developer.apple.com/fonts/TrueType-Reference-Manual/RM06/Chap6kern.html> |

| Term | Meaning here |
|---|---|
| Rule | One thing that a subtable can match: a ligature, a context rule, a pair, a covered glyph |
| Input | The glyphs of a rule that are not backtrack or lookahead |
| To take | A rule takes the glyphs of the run that match its input |
| Along, across | Along the line and across it: x and y |

## 2. Which tables count

- **T1** `spec, H` `GSUB` and `GPOS` must pass the
  [checks](shaping.md#checks-on-gsub-and-gpos). `H`: every subtable is checked
  and read as the type that its lookup's header names, so a lookup that mixes
  types, which Common forbids, mostly fails and takes the whole table with it. A
  lookup of an undefined type applies nothing, and its subtable offsets are not
  read. An extension that is null or of an unknown format has the undefined type
  0: beside one of another type in the same lookup it takes the table with it,
  else it applies nothing. One that names a defined type at a null offset always
  takes the table with it.
- **T2** `H` These parts may lie outside the table, as they are checked only
  when they are read: a device table, which then adds 0, and the anchor of a
  base, a ligature, a cursive glyph or the mark that another sits on, which then
  counts as null. The own anchor of an attached mark is no such part: when it or
  one of its device tables lies outside, the whole table is rejected.
- **T3** `spec, H` A coverage range whose first glyph is above its last covers
  nothing. A glyph that no class lists has class 0 (Common). A table of an
  unknown format covers nothing, or gives class 0 to all.
- **T4** `H` `GDEF` is checked in the same way and as a whole: one offset that
  leads outside it, even that of a part no lookup uses, makes all of it count as
  absent. So does a major version other than 1. Mark glyph sets are read from
  version 1.2 on, the variation store from 1.3 on. A version from 1.4 on is read
  as 1.3.
- **T5** `F` A `GDEF` that passes T4 counts, whatever font it is in.
- **T6** `H` A lookup index past the end of the lookup list does nothing.

## 3. What a glyph is to a lookup

- **G1** `spec, H` Glyph classes 1, 2 and 3 are base, ligature and mark (`GDEF`,
  "Glyph class definition table"). `H`: a glyph of any other class is none of
  the three, so no lookup flag skips it.
- **G2** `H` Without glyph classes, in a font without `GDEF` or with a null
  offset for them, Unicode decides once, before the first lookup: a character of
  category Mn that is no default-ignorable is a mark. *Everything else is a
  base*, Mc, Me, joiners and variation selectors too.
- **G3** `H` A `GDEF` without glyph classes still gives its mark glyph sets. The
  marks of G2 then have attachment class 0.
- **G4** `H` After a replacement, a font with glyph classes gives the new glyph
  the class it lists for it. Without them:

| Replacement | Class of the new glyph |
|---|---|
| One glyph by one | That of the old one |
| A ligature, in the sense of [section 6](#6-ligatures-and-their-marks) | Ligature |
| Marks into one, or a base with marks into one | That of the first glyph taken |
| One glyph into several | Base when the old one was a ligature, else that of the old one |

- **G5** `H` Beside its class a glyph carries what happened to it, whatever
  replaces it later:
  - *replaced*: by any lookup of `GSUB`, even by itself. It ends hiding (S6).
  - *from a ligature*: it came from a ligature of two or more parts. It ends the
    fixed width of a [replaced space](run.md#spaces-and-the-hyphen) and what the
    complex scripts call "plain".
  - *piece*: it came from one glyph that became two or more. Pieces have numbers
    (A3). Ligating one ends this.

## 4. What a lookup sees

- **S1** `spec, H` An outer lookup runs at each glyph on which one of its
  features is on, first to last, or last to first when its first subtable is of
  the reverse type (Common, "Lookup table"). At a glyph the first subtable that
  applies is the last one tried. `H`: it does not start at a glyph that its own
  flags skip, though Common says that the flags leave the current glyph alone.
- **S2** `spec, H` Common says which flag wins: ignoring marks, else a mark
  filtering set, else a mark attachment class. `H`: a set number that `GDEF`
  does not have counts as no set, so the attachment class decides, and if that
  is 0 too, nothing is filtered.
- **S3** `spec` A nested lookup is applied at the glyph its record names, even
  if its own flags would skip that glyph. They count for all other glyphs it
  looks at, and the outer lookup's no longer do (Common, end of "Lookup table").
- **S4** `H` *Each* input glyph must have the feature on, not the first alone.
  One that has it off ends the match, but a hidden one with it off is stepped
  over like any other. Backtrack and lookahead need no feature (`spec`: Common).
- **S5** `H` **Hidden characters** are *skippable* or not:

| Character | In `GSUB` | In `GPOS` |
|---|---|---|
| ZWJ | Skippable | Skippable |
| ZWNJ | Skippable only in backtrack and lookahead. So it still blocks a ligature | Skippable |
| Mongolian free variation selectors (180B–180D, 180F), tag characters (E0020–E007F), and a CGJ that blocks a reordering | Not skippable | Skippable |
| Any other, such as every other CGJ | Skippable | Skippable |

  - Some features narrow this: the shapers' own ones in `GSUB`, by the column
    "Joiners" of the [stages](clusters-of-letters.md#stages), and `mark` and
    `mkmk` in `GPOS`, which never step over a ZWJ.
  - A skippable one is *taken* when it is what the rule asks for at that place,
    and stepped over otherwise. A rule by classes that asks for class 0 asks for
    every glyph without a class, so it takes a ZWJ that no class lists. One that
    is not skippable can be taken too, and otherwise ends the match.
  - Pairs, cursive joins and the search for the glyph that a mark sits on ask
    for nothing in particular. They step over every skippable one.
  - A CGJ blocks a reordering when its next character has a class other than 0
    and lower than that of the character before it (the classes of [Order of
    marks](run.md#order-of-marks)).
  - For a nested lookup the outer lookup's feature decides about ZWJ and ZWNJ,
    as it does about S4 and S7.
- **S6** `H` A hidden character that a lookup of `GSUB` replaced, even by
  itself, is an ordinary glyph from then on: never stepped over, and drawn. `F`:
  in every shaper and stage. HarfBuzz draws nothing for some of them in USE: in
  Noto Sans Khojki two letters vanish with the ZWJ that begins their ligature
  (1120A 200D 11235 11225).
- **S7** `H` In the [stages](clusters-of-letters.md#stages) that keep to
  syllables, a match ends at the first glyph of another syllable, in input,
  backtrack and lookahead alike. A stepped-over glyph counts too. `GPOS` never
  keeps to them.
- **S8** `H` Nothing else bounds a nested lookup. It can take glyphs behind the
  input of the outer rule, and behind its lookahead.

## 5. Sequences and contexts

Common has the formats ("Common formats for contextual lookup subtables").

- **N1** `spec` The first rule that matches is used, and no later rule or
  subtable is tried at that glyph. This is also true of a rule without records,
  which fonts use to make exceptions.
- **N2** `H` A context rule that counts no input glyphs, and one whose offset is
  null, match the current glyph alone and do nothing, so they too keep later
  rules from being tried. A chained rule of the first kind still needs its
  backtrack and lookahead. A ligature that counts no parts never matches.
- **N3** `spec` The lookup goes on behind the last input glyph, so it does not
  start at the glyphs stepped over between them (Common, "Lookup table").
- **N4** `H` **Positions after growth.** The input glyphs have positions 0, 1,
  2…, and the glyphs stepped over have none. A record finds its glyph by its
  position *when its turn comes*. When a nested lookup at position *p* leaves
  the run *n* glyphs longer, the *n* glyphs directly behind the one at *p* take
  the positions *p* + 1 to *p* + *n*, and all later ones move up by *n*. After
  `a b c` → `x0 x1 b c` position 2 is `b`.
- **N5** `H` **Positions after shrinking.** When it leaves the run *n* glyphs
  shorter, the positions *p* + 1 to *p* + *n* are struck out, as many of them as
  there are, and the later ones move down by *n*. Position *p* itself stays
  where it was. That is right for a ligature of input glyphs. In other cases it
  names odd glyphs:

| Nested lookup at position *p* | Position *p* | The rest |
|---|---|---|
| Deletes its glyph | Names the glyph that follows in the run | The next input glyph has *p*, not *p* + 1. The one after it has *p* + 1 |
| Deletes the last input glyph | Names the first glyph *behind* the input | |
| Takes *n* glyphs that the outer rule stepped over | Names the ligature | The next *n* input glyphs lose their positions, though they are still there |

  `F` In a stage that keeps to syllables, position *p* names the first glyph
  behind the input only if that lies in the same syllable (S7). HarfBuzz lets
  the record act on the next syllable.
- **N6** `H` **Where the lookup goes on.** The end of the input moves with the
  length of the run, but never before the glyph of the record that changed it.
  So when a nested ligature took all glyphs behind it, and one or more behind
  the input too, the outer lookup goes on *at* the ligature and can match it
  again in the same pass. When the nested ligature ends where the input does, it
  goes on behind it.
- **N7** `H` Records run in the order listed, each on what those before it left.
  A record is passed over when its position is not among the present ones, or is
  behind the run's end.
- **N8** `H` A nested lookup of the reverse type does nothing (N9 counts it).
- **N9** `F` Nesting has a [limit](shaping.md#limits). The lookups that the
  records of an outer one call are its first level. A call past the last level
  does nothing, and its rule goes on with the next record. So a lookup that
  calls itself without end stops at the last level, and all others still run.
- **N10** `F` The input, backtrack and lookahead of a rule can have any length,
  and N4 can give any number of positions.
- **N11** `H` These rules hold for `GPOS` too, where N4 to N6 never come into
  play.

## 6. Ligatures and their marks

`GSUB` defines the substitution ("Lookup type 4 subtable"). `GPOS` asks the
engine to keep track of the letter each mark belongs to ("Lookup type 5
subtable") and leaves out how. This section says how.

- **L1** `spec, H` The new glyph stands in the place of the first one taken, and
  the glyphs stepped over follow it in their old order. The lookup goes on
  behind the last glyph taken. `H`: the new glyph has the features of the first
  one, as every piece has those of the glyph it came from.

**Homes.** A glyph can have a *home*: one ligature, and the number of one of its
letters, counted from 1. No glyph has one at the start.

- **L2** `H` What a match of a ligature rule makes depends on the
  [classes](#3-what-a-glyph-is-to-a-lookup) of the glyphs it takes:

| Taken | Result | Homes |
|---|---|---|
| Only marks | A mark | It keeps the home of the first one |
| A base first, then only marks | That base, no new ligature | It keeps what it had. The glyphs directly behind the last mark taken that are at home in that mark lose theirs |
| Any other two or more | A *ligature* | L6 |
| One glyph (L7) | The glyph, replaced | Unchanged |

  So a ligature that `GDEF` calls a base, taken with one of its marks, stays
  that ligature, and its marks behind the taken one count as typed after it.
- **L3** `H` **Marks of different letters do not match together.** When the
  first glyph taken has a home, every other input glyph must have the same home,
  ligature and letter. One exception, in `GSUB` only: when the lookup steps over
  the ligature glyph itself, because of its flags, any glyphs may follow. The
  ligature glyph is looked for in the unbroken row of glyphs directly before the
  first one that are at home in the same ligature or are that ligature.
- **L4** `H` When the first glyph has no home, or is a ligature itself, no other
  input glyph may have a home in *another* ligature. The exception of L3 does
  not apply. A ligature may take its own marks.

  L3 and L4 hold for the input of ligatures and of context rules, in `GSUB` and
  `GPOS`, and for every kind of glyph, though they matter for marks. They do not
  hold for backtrack and lookahead, nor for pairs.
- **L5** `H` So a mark that was stepped over in a base with marks (second row of
  L2) still matches with later marks.
- **L6** `H` **Letters of a new ligature.** Its letters are those of the glyphs
  taken, one after the other. A glyph that is itself a ligature brings as many
  as it has, but only one when its class is not ligature. A piece with a number
  above 0 (A3) brings none, unless it is the first glyph taken. Any other brings
  one, marks too.

  Two groups of glyphs get a home in the new ligature: those stepped over, and
  behind the last glyph taken the unbroken row of those at home in it. Each goes
  with the taken glyph *t* before it. If it had letter *j*, it belongs to the
  *j*-th letter of *t*, by the new count. If it had none, or *t* has no *j*-th,
  it belongs to the last letter of *t*, or to the last so far when *t* brings
  none.

  A later piece without a home has its number (A3) in place of an old letter. So
  a mark in three pieces, stepped over behind a ligature of two letters, ends at
  the letters 2, 1 and 2, though all at 2 would be right.

  Marks typed after the last letter get no home, though they are drawn on it
  (A7).
- **L7** `H` A substitution of one glyph by one, by whichever lookup type,
  leaves the home alone, so a mark that was replaced stays with its letter. A
  ligature rule of one part is such a substitution in every respect.
- **L8** `F` Letters, pieces and ligatures are told apart, however many there
  are: letters and pieces up to the 255th, with which all later ones count.
- **L9** `H` A ligature that began with a character of category Mn counts as a
  letter for the [fallback positions of
  marks](run.md#fallback-positions-of-marks).
- **L10** `H` When a glyph that has a home becomes several pieces, all of them
  have that home. When a ligature does, each of them is that ligature: a mark
  behind finds its letter on whichever it sits (A7).

## 7. Substitutions of single glyphs

- **R1** `spec, H` Single substitution: a difference counts modulo 65.536. `H`:
  a list shorter than its coverage leaves the glyphs past its end to the next
  subtable. This holds for every list that a coverage index points into.
- **R2** `H` Every substitution that applies marks the new glyph as replaced
  (G5), be the glyph the same or not. A context rule by itself does not.
- **R3** `spec, H` Alternate substitution: the feature's value on the glyph is
  the number of the alternate, counted from 1. A number past the list replaces
  nothing, and the next subtable is tried. `F`: one lookup under several
  features that are on at the glyph takes the value of the one that the caller
  named last. When the caller named none of them, it
  [draws](run.md#random-alternates) if `rand` is among them, and else the value
  is 1.
- **R4** `spec, H` Multiple substitution: the pieces stand in the place of the
  glyph, and the lookup goes on behind them. `GSUB` forbids an empty sequence;
  `H`: it deletes the glyph (C2). A sequence of one is a plain substitution.
- **R5** `spec` The ligatures of a set are tried in their order, so a shorter
  one listed first hides a longer one.
- **R6** `spec` Reverse chaining replaces in place, from the last glyph to the
  first. So its lookahead sees glyphs already replaced and its backtrack does
  not.

## 8. Clusters and unsafe to break

OpenType has nothing on either, so this whole section is `H`.
[`shaping.md`](shaping.md#terms) defines what joining a range and flagging it
mean.

**C1. What joins.**

| Event | Clusters |
|---|---|
| A ligature rule of two or more parts | The range from the first to the last glyph taken is joined, glyphs stepped over included |
| One glyph into several | Each piece has the cluster of the old one |
| Deletion | C2 |
| Any other substitution, all positioning | Unchanged |

A neighbour outside the range that joins along does so also where the lookup has
already passed. So `b` with a piece of `c` pulls the other piece of `c` along.

**C2. A glyph that leaves the run**, deleted by a lookup or `morx`, or hidden in
a font without a glyph for the space. "Before" and "next" are meant in the order
that the run has at that moment: the one the lookups see for a deletion, that of
the output for what leaves at the end. Several glyphs leave one after the other,
from the first to the last. What the glyph stood for goes to a neighbour:

- If the next glyph has the same cluster, nothing changes.
- Otherwise it goes to the nearest glyph before it that stays. When this one has
  a higher cluster, it takes the lower one, along with all glyphs directly
  before it that share its cluster. Else it keeps its own, and the cluster of
  the glyph that leaves can be gone from the output.
- When no glyph stays before it, it goes to the next one: this one, with all
  that share its cluster, takes the lower of the two clusters.

A higher cluster before it is found where clusters fall along the run: in the
output of right-to-left text, and among the lookups of a run [against its
script](run.md#directions). When nothing is left, the run is empty.

**C3. Where a flag stays.** A flag belongs to a cluster, as that is a place in
the text, and not to a glyph. So a glyph whose cluster falls has the flag of the
lower one from then on. `F` A cluster also keeps the flag when the glyphs that
were flagged leave it, as long as it has others.

**C4.** `F` A range is flagged whatever its length.

**C5. What is flagged.** Only an *applied* rule flags. The range runs from its
first glyph to its last, everything between them included:

| Rule | Range |
|---|---|
| Context | The input |
| Chained context, reverse chaining | From the farthest backtrack glyph to the farthest lookahead glyph |
| Pair whose subtable has no second value | Both glyphs, when any value that P1 lets count in this run is not 0. A device or variation table that P2 lets count is not 0, whatever it adds |
| Pair whose subtable has a second value | Both glyphs *and the next one*, whatever the values |
| Cursive | The two glyphs joined |
| Mark | From the glyph it sits on to the mark |
| `kern` pair | Both glyphs, when the value is not 0 |
| Alternate drawn at random | The whole run |
| Single, multiple, alternate, ligature; an adjustment of one glyph | None |

A context rule, one without records too, flags its range by the clusters that it
has before its records run.

**C6.** `F` A range is flagged whatever the lookup did to the run before it: one
flag too many costs time, one too few draws wrong text. HarfBuzz leaves out some
ranges behind glyphs that the same lookup added, which shows in a few texts,
such as a number sign with five digits after it in Noto Nastaliq Urdu.

## 9. Adjustments, pairs and cursive joins

- **P1** `spec, H` `GPOS`, "Value record". Placement counts in both axes, the
  advance only along the line. `H`: the upper byte of a value format is ignored.
- **P2** `spec, H` Device tables count only when the caller gives a size in
  pixels per em: `n` pixels are n × em / ppem units. A size of 0 is none, so
  then no device table counts, even one whose sizes begin at 0. `H`: they count
  in variable fonts too. Variation tables count only while an axis is off its
  default.
- **P3** `spec, H` A pair that a subtable has ends the search, even when its
  values are 0. By classes, a subtable has every pair whose first glyph it
  covers, `H` unless a class number is past the subtable's counts.
- **P4** `spec` The second glyph is the next one that is not stepped over. When
  the subtable's second value format is 0, whatever its upper byte (P1), it
  starts the next pair, else the glyph behind it does, even where all second
  values are 0. When it has the feature off, there is no pair (S4). The first
  can be a hidden glyph.
- **P5** C5 says what a pair flags.
- **P6** `spec, H` **Cursive joins** (`GPOS`, "Lookup type 3 subtable"). The
  *current* glyph has an entry, and the *previous* one, the nearest that is not
  stepped over, has an exit; both are in the same subtable. The page adjusts the
  first glyph's advance. `H`: both change, and earlier offsets count:

| Line | Previous glyph | Current glyph |
|---|---|---|
| Left to right | Its advance *becomes* exit x + its x offset | Its advance and x offset both *fall* by entry x + its x offset |
| Right to left | Its advance and x offset both *fall* by exit x + its x offset | Its advance *becomes* entry x + its x offset |

  "Its x offset" is that before the join. A glyph in the middle of a word is
  current first and previous afterwards, and both rows apply to it in turn.

  *Across the line* one of the two hangs on the other, by the flag RIGHT_TO_LEFT
  (`spec`), and its offset there is *replaced* by the distance that makes the
  anchors meet. At the end (P8) the offset of the glyph it hangs on is added,
  with everything that one hangs on. So an earlier adjustment across the line is
  lost for the glyph that hangs, and carried on by the one it hangs on.
- **P7** `H` A glyph hangs on one other or sits on one, never both, and the
  latest join or attachment wins. When a lookup hangs a glyph that already hung
  on others the other way round, all that it was joined to turn with it, so the
  word stays in one piece: with `a` on `b` and `b` on `c`, hanging `b` on `a`
  also hangs `c` on `b`, at the same distances, and `a` starts from 0 across the
  line.
  - A mark that a join hangs on a glyph has left its seat: along the line it
    keeps the offset it has, without following the seat to its place. A glyph
    that is hung on its own mark makes the mark leave it too, and the mark
    starts from 0 across the line. What a mark sits on does not turn with it.
  - The other way round, a mark can be put on a glyph that hangs on it. A1 then
    fixes the mark's offset across the line, that of the glyph included, and the
    glyph still follows the mark at the end.
  - `F` **No rings.** When the glyph hung on, say `a`, already hangs through
    others on the one that is now hung on it, `a` lets go of its own and starts
    from 0 across the line. That needs two lookups that step over different
    glyphs.
- **P8** `H` **The end.** After the last lookup, and after hidden glyphs lost
  their advances, the offsets of glyphs that hang on others or sit on them are
  added up. `F`: along the whole chain, however long.
- **P9** `spec, H` Variation deltas follow *Font Variations Common Table
  Formats*, "Item variation stores". `H`: each value of a value record rounds
  its own delta. An anchor's stays a fraction, and what is rounded is the
  difference of two anchors, or a single coordinate where P6 uses one. Halves
  round up, towards the larger number: 1,5 to 2, −0,5 to 0, −1,5 to −1.
- **P10** `F` A glyph can hang or sit on another at any distance.

## 10. Marks

`GPOS`, "Lookup type 4" to "6 subtable". The *mark* is any glyph that the mark
coverage lists, whatever its class. What it is put on is its *seat* here.

- **A1** `spec, H` The mark goes where its anchor meets that of the seat. Its
  offsets are replaced, not added to. `H`: how it follows the seat afterwards
  differs by axis:

| Axis | What the mark follows |
|---|---|
| Across the line | The seat's offset *at the moment of the attachment*, with all that the seat hangs on by then. A later adjustment or join of the seat does not move the mark |
| Along the line | The seat's place at the end: its final offset, and all advances between the two |

  So a font must join before it places marks, and one that adjusts a base's
  height afterwards leaves its marks behind.
- **A2** `H` An adjustment of the mark itself counts when it comes after the
  attachment. The latest attachment wins.
- **A3** `H` **Pieces.** The seat of a mark-to-base or mark-to-ligature lookup
  is the nearest glyph before the mark that is no mark, is not hidden, and is
  not a *later piece* that must be passed over. The pieces of a glyph have the
  numbers 0, 1, 2…, and later pieces are those above 0. A later piece that the
  subtable covers is never passed over. Of the others,
  - mark-to-ligature passes over every one;
  - mark-to-base passes over one only when the glyph directly before it is a
    piece too, with the number before its own. So it does *not* pass over one
    that follows a mark, whatever this mark belongs to, nor one whose former
    neighbour a ligature has taken. Then the mark finds a seat that the lookup
    does not cover, and stays where it is.

  Three cases differ in their numbers:

| Piece | Its number |
|---|---|
| Of a ligature | 0, for each |
| At home in a ligature, since before it was cut or after | That of its letter, the same for each. So mark-to-ligature passes over them all, and mark-to-base over none |
| Of a glyph that was a piece itself | From 0 anew. When `x1 x2` becomes `x1 x3 x4` the numbers are 0, 0, 1, and a mark behind goes to `x3`. When it becomes `x3 x4 x2` they are 0, 1, 1, and it goes to `x2` |

- **A4** `F` Each subtable and each mark looks for its seat afresh. So a
  subtable that covers only a later piece finds it, whatever an earlier one
  passed over.
- **A5** `H` The search for a seat pays no attention to the lookup's flags: it
  steps over marks and hidden characters, and over nothing else, so a base that
  the lookup ignores is still the seat. A glyph with the feature off that is no
  mark ends the search without a seat. The flags decide only whether the mark is
  one that the lookup runs at.
  - `mark` and `mkmk` do not step over a ZWJ (S5). So a mark behind one does not
    reach the letter before it.
- **A6** `spec, H` **Mark to mark.** The seat is the nearest glyph before, by
  the lookup's flags (`spec`). `H`: of these only the filtering set and the
  attachment class count; the three bits that ignore a class do not. It must be
  a mark by its class (G1, G2). And either both marks have the same home, or
  both have none, or both are pieces of one ligature, or one of them is itself a
  ligature (L2) that `GDEF` calls a mark and the other is not at home in it.
- **A7** `H` **Which letter of a ligature** (`GPOS` leaves this to the engine):

| The mark | The row of anchors |
|---|---|
| Is at home in the seat (L6), at letter *k* | Row *k*, or the last one when there are fewer |
| Is not | The last one |

  A ligature without rows is not covered.
- **A8** `H` A base anchor that is null, a mark class past the class count and a
  seat without a record leave the mark to the next subtable. A mark's own null
  anchor is the point 0, 0. A covered mark without a record has class 0 and that
  same anchor. An anchor of unknown format is the point 0, 0. The contour point
  of format 2 is not read: no outline is hinted, so its coordinates apply.

## 11. The `kern` table

- **Q1** `H` It runs after the lookups of `GPOS`, over the whole run, one
  subtable after the other. [Who
  positions](run.md#who-positions-and-the-advances-of-marks) says when.
- **Q2** `H` What counts is whether the run's language system in `GPOS` *lists*
  `kern`, even with lookups that do nothing. A `kern` that is there only as the
  required feature does not count.
- **Q3** `H` **Pairs.** They are looked for from the left end of the line to the
  right, in right-to-left text too. The second glyph is the next one that is
  neither a mark nor hidden, and it is the first of the next pair, whether this
  one had a value or not. When it has the feature off there is no pair, and the
  search begins anew behind it. So a mark or a hidden character can only be the
  first of a pair, and only at the left end or directly behind a glyph with the
  feature off.
- **Q4** `spec, H` The table's pairs are left and right glyph on the page in
  both directions (`kern`, "Format 0"). `H`: the left glyph's advance grows by
  half the value, rounded down. The right glyph's advance and its offset along
  the line both grow by the rest. So −5 is −3 and −2.
- **Q5** `spec, H` **Subtables** (`kern`, "coverage" fields; Apple's `kern`,
  "coverage"):

| Field | Effect |
|---|---|
| Horizontal, vertical | A subtable counts in runs of its own direction. [`vertical.md`](vertical.md#kerning) has the vertical ones |
| Several subtables | Their values add up |
| Minimum, override | `H`: ignored. The values add up as others do |
| Across the line | Q8. `H`: only when no `GPOS` positions the run |
| Apple's variation bit | `H`: the subtable is passed over |

- **Q6** `spec, H` **Formats** 0 and 2 are read, under both headers. Any other
  does nothing:
  - Format 0 is sorted, and is searched by halving.
  - Format 2, `H`: the two class values are added up to a byte offset from the
    start of the *subtable*, as Apple's page has it, not from that of the array,
    as OpenType's page does. An offset before the array or past the table gives 0.
    So does a glyph that neither class table lists.
- **Q7** `H` **Checks.** The bytes checked are [limited](shaping.md#limits)
  (`F`), the number of subtables is not. The major version is 0, with OpenType's
  header, or 1, with Apple's; any other counts as no table. These reject the
  whole table:
  - a length below that of the subtable's header, or one that reaches past the
    table, *also in the last subtable*;
  - a subtable whose data reach past its length. In the last subtable they may,
    as far as the table goes, since pairs of more than 64 KiB overflow the
    field.
- **Q8** `spec, H` **Across the line** (`kern`, "coverage"; Apple's `kern`,
  "General table information"). A value moves glyphs up. `H`: it is the shift of
  the *second* glyph against the first, not against the baseline. Each glyph
  starts at the shift of its predecessor, so a shift carries on until a pair
  changes it. The value −32.768 returns the second glyph to the baseline and
  ends the carrying there; along the line it is a value like others. If any
  glyph was shifted, the whole run is flagged.
- **Q9** `H` A second subtable across the line replaces the relative shift of
  each pair that it has a value for. It does not add to it. For a glyph that an
  earlier one returned to the baseline, the new value counts from the baseline.

## 12. Feature variations

Common has the format ("Feature variations").

- **V1** `spec, H` Every condition of a set must hold, its limits included; a
  null set always holds; an unknown condition does not. `H`: a null condition
  holds, and an axis that the font does not have is at 0, though Common would
  ignore the record. So variations also act at the default instance, and in a
  font without axes.
- **V2** `spec` The first record that holds is the only one, even when it does
  not name the feature. `GSUB` and `GPOS` each choose their own. The lookups it
  names replace *all* those of the feature, and may be none.
- **V3** `F` Only what OpenType 1.9 defines counts: conditions of format 1, and
  the records of features. A condition of format 2 to 5 does not hold, and the
  single lookups that version 1.1 of the table puts under a condition are not
  read.

## 13. The budget

Everything here is `F`. A run counts its
[work](../design.md#work-and-its-limits) and stops when the amount in
[`shaping.md`](shaping.md#limits) is spent.

- **W1** The budget belongs to the whole run: `GSUB`, the shaper's steps and
  `GPOS` draw on the same one.
- **W2** Each single change of the run is made whole or not at all. What a rule
  had changed when the budget ended stays.
- **W3** Then no other lookup of either table runs, nested ones included. The
  same comes of the glyph limit. No other syllable is arranged. The steps behind
  the lookups still run: marks lose advances, hidden characters vanish, and the
  run comes out.
- **W4** All glyphs stay as the lookups left them, and marks are still placed on
  their seats (P8). HarfBuzz can lose or repeat glyphs there.
- **W5** What a face keeps from earlier runs may save a run work. So a run that
  spends its budget may come out otherwise after other runs than alone. It is
  the only result that may, and it leaves nothing behind that a later run could
  read.
