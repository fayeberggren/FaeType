# Apple's layout table `morx`

How a font that substitutes by `morx` is shaped, with the language tags of
`ltag`. Apple's TrueType Reference Manual defines the tables: this text names
the page for each part, and has every point where the page is silent or FæType
does otherwise. [`shaping.md`](shaping.md) defines the common words and the
marks `spec`, `H` and `F`.

## 1. How to read this

The numbers of the rules have gaps, and T, G, R, S and C here are not those of
[`engine.md`](engine.md).

| Page | Address |
|---|---|
| `morx`, `mort`, `ltag` | <https://developer.apple.com/fonts/TrueType-Reference-Manual/RM06/Chap6morx.html>, and the same with the other names |
| Font Tables (lookup tables, state tables) | <https://developer.apple.com/fonts/TrueType-Reference-Manual/RM06/Chap6Tables.html> |

- **Text order** runs from the run's first character to its last. **Page order**
  runs from left to right or from top to bottom.
- A **machine** is a subtable with a state table. It takes **steps**. A step
  looks at the **current** glyph, or at the end of the text, and reads one
  entry. An entry either **advances** to the next glyph or, with Apple's
  don't-advance flag, **stays**. "Previous" and "next" follow the subtable's
  processing order (R2).
- An entry **sets something up** when it marks the first glyph to rearrange,
  sets the mark, or pushes the glyph. Marking the *last* glyph to rearrange does
  not count.
- A step **acts** when its entry asks for something, by this table. It decides
  which subtables run and what is flagged.

| Subtable | An entry acts when |
|---|---|
| Rearrangement | Its verb is not 0 |
| Contextual | Either table index is not 0xFFFF |
| Ligature | It has the perform-action flag |
| Insertion | At least one of the two counts is not 0, and at least one of the two indices is not 0xFFFF, though not necessarily of the same list |

## 2. When `morx` serves a run

- **T2** `F` `morx` serves a face that has no `GSUB`. Where a face has both,
  FæType uses `GSUB`, whose glyphs `GPOS` can position, and HarfBuzz `morx`.
- **T3** `H` A run that `morx` serves gets nothing of its script's shaper before
  or during substitution: no joining forms, no syllables, no reordering, no
  dotted circles for broken syllables, no composition of its own. It is
  normalised as the Default shaper does it, and mirrored. `GPOS` counts in
  Hebrew without the script `hebr` too.
- **T7** `H` Marks:

  | Script of the run | Advance of a mark | Fallback placement by outlines |
  |---|---|---|
  | One of the Default shaper | 0 for each glyph that `GDEF` (or, without glyph classes, Unicode) calls a mark, as usual | As usual: when neither `GPOS` nor a `kern` across the line is used |
  | One with a shaper of its own | Kept, whatever `GDEF` says, unless fallback placement sets it to 0 | The same, for scripts whose shaper allows it: Arabic, Hebrew, Hangul |

  Fallback placement sets the advance of each mark it places to 0. It places
  marks by combining class, so a letter that `GDEF` calls a mark is not placed.
  When a mark loses its advance by its class, its offset is not moved back by
  that advance, as it otherwise is without `GPOS`.
- **T8** `H` The order over the whole run: `morx`, advances, `GPOS`, `kern`,
  then the late zeroing of marks, the hiding of default ignorables, and fallback
  placement. `GPOS`, `kern` and the fallbacks work as for any other face.

## 3. Which subtables a chain turns on

A chain has default flags and a list of records: feature type, setting, flags to
keep, flags to add. A record **holds** when its setting is requested. Only the
run's language and a vertical direction request settings here. The features a
caller asks for leave `morx` alone (`F`), so every record of another type than 39
and 4 is passed over.

- **F7** `spec` Start from the default flags, and for each holding record in the
  table's order keep and then add its flags (`morx`, "Feature Table"). A
  subtable is on when its flags and the result share a bit.
- **F9** `spec` Each chain has its own flags. All chains run in order, each on
  the output of the one before.
- **G1** `spec, H` A record of type 39 with setting *s* ≥ 1 holds when tag *s* −
  1 of `ltag` matches the run's language (`morx`, "Features and Language Codes";
  `ltag`). It needs neither a request nor `feat`. Setting 0 never holds. `H`:
  both are compared without regard to case and with `_` equal to `-`; they match
  when they are equal, or when the run's language goes on with `-` where the tag
  ends. So the tag `tr` matches `tr-CY` and not `trv`, and the tag `en-US` does
  not match `en`. A tag counts up to its first character that no language tag
  can hold. `F`: it can have any length.
- **G2** `H` A setting past the end of the list, or an empty tag, matches a run
  that has no language at all, and no other run.
- **G3** `F` A record of type 4 (Vertical Substitution) with setting 0 holds in a
  [vertical run](vertical.md#features), as `vert` is on there. HarfBuzz waits for
  a caller's request.

## 4. Which subtables run, and in which direction

- **R1** `spec` A subtable serves horizontal text, vertical text, or both, by
  its coverage bits (`morx`, "Metamorphosis Subtables"). One that does not serve
  the run's direction is passed over.
- **R2** `spec` Its processing order comes from the bits for descending and
  logical order: page order, page order backwards, text order, text order
  backwards. In text from right to left, page order is text order backwards. In
  a vertical run both go down.
- **R4** `H` A subtable with a machine runs only if the run holds a **starting**
  glyph: one that the class table lists, with a class whose entry in state 0
  leads out of state 0, sets something up, or acts. Consequences:

  - An action on class 1 in state 0 does not reach glyphs that the table does
    not list, unless the run also holds a starting glyph. A glyph that the table
    lists with class 1 is listed.
  - An action at the end of the text does not happen without a starting glyph.
  - A glyph listed with a class past the last one never counts.
  - A deleted glyph (section 7) counts if class 2 does.
- **R5** `H` A machine must also be able to **finish**: the run must hold a
  listed glyph (or a deleted one) whose class acts in some state that can be
  reached from state 0. The condition is waived when some reachable state acts
  on class 0 or class 1. A subtable skipped by this rule would not have acted,
  so its only trace is that it flags nothing.
- **R6** `F` "The run holds" means the glyphs that it holds when the subtable's
  turn comes. HarfBuzz can also count those that earlier subtables replaced or
  removed.

## 5. State machines and lookup tables

- **S1** `spec, H` After the last glyph a machine takes one more step, on class
  0 (Font Tables, "State Tables"). It takes exactly one, also when the entry
  stays. For which subtables act on it, and on which glyph:

  | Subtable | At the end of the text |
  |---|---|
  | Rearrangement | Acts as usual. An entry that marks the last glyph here marks the run's last. One that marks the first leaves nothing to rearrange |
  | Contextual | Acts only if some entry has set the mark. Then the marked glyph is replaced, and the last glyph takes the place of the current one |
  | Ligature | Pushes nothing and does nothing |
  | Insertion | Acts as usual, see MI6 |

- **S2** `H` A machine starts in state 0, once per run, whatever words or lines
  the run holds. State 1 (start of line) is a state like any other, and class 3
  (end of line) is never given.
- **S3** `H` After each step the class is read again, from the glyph that is
  then in place. So a step that stays sees the glyph it has just substituted.
- **S4** `H` A step that stays is work (section 10). Once the budget is spent, a
  step that stays advances instead. So an endless loop ends, the subtable goes
  on over the rest of the run, and no later subtable runs.
- **S5** `spec, H` A deleted glyph is glyph 0xFFFF and has class 2 (Font Tables,
  "State Tables"). It keeps its place in the run until section 7 removes it, so
  later subtables step over it as class 2.
- **S6** `spec, H` Glyphs that the class table does not list have class 1. So
  has a glyph listed with a class that is not below the number of classes.
- **S7** `spec, H` Lookup tables have the formats 0, 2, 4, 6, 8 and 10 (Font
  Tables, "Lookup Tables"). Deviations:

  - Format 10 yields nothing, whether it holds classes or glyphs.
  - Format 0 lists the glyphs below the font's number of glyphs.
  - The binary-search fields of the header are ignored, except the unit size and
    the number of units. A unit may be longer than its content. If the last unit
    has 0xFFFF as its glyphs, it is an end marker, counted or not.
- **S8** `H` The value 0 in a substitution table of `morx` replaces the glyph by
  glyph 0, though `morx`, "Lookup tables in a 'morx'", says it means "no
  change". The same goes for a 0 among the ligatures and the glyphs to insert.

## 6. What each subtable does

Common to all five:

- **C1** `H` A glyph substituted in place keeps its cluster and everything
  derived from its character: the general category, and whether it is a default
  ignorable. Its `GDEF` class is read anew when the font has glyph classes, and
  otherwise stays as it was.
- **C2** `H` The marks, the pushes and the state last until the subtable ends.
  They do not pass to the next subtable.

### Rearrangement

The verbs and the two flags are in `morx`, "Indic Rearrangement Subtable".

- **MR1** `H` The clusters of all glyphs from the first one to the last one, or
  to the current one if that lies further, merge into the lowest of them.
- **MR2** `H` If the range has fewer glyphs than the verb moves, nothing moves
  and no clusters merge. The step still flags (U1). If no first glyph was ever
  marked, it is the first of the run; if no last glyph was, nothing moves.
- **MR3** `H` The range stays marked after an action, for the next one.
- **MR4** `F` A range of any length is rearranged.
- **MR5** `H` A range whose first glyph lies after its last is left alone.
- **MR6** `H` "First", "last" and the letters of a verb follow the processing
  order. For a subtable in page order over text from right to left they are the
  order on the page.
- **MR7** `H` An action at the end of the text works like any other.

### Contextual substitution

See `morx`, "Contextual Glyph Substitution Subtable".

- **MC1** `H` Until an entry sets the mark, the marked glyph is the first of the
  run. An action on it works, except at the end of the text (S1).
- **MC2** `H` That exception covers the whole entry: without a mark that was
  set, the last glyph is not replaced either.
- **MC3** `H` The marked glyph is replaced first. When it is also the current
  one, the second replacement starts from the result of the first.
- **MC4** `spec` The entry's own mark is set after both replacements.
- **MC5** `H` A substitution table of format 10 replaces nothing (S7).
- **MC6** `H` A replacement by 0xFFFF deletes the glyph (section 7).
- **MC7** `F` An entry that names a table for the marked glyph flags the range
  from it to the current one, whether or not the table lists the glyph: in a
  piece of the text that begins in between, another glyph is the marked one
  (MC1). At the end of the text every entry that acts flags from the mark to the
  last glyph, since a piece without a mark does nothing there (S1). This comes
  on top of U1.

### Ligatures

See `morx`, "Ligature subtables", and for the stack `mort`, "Ligature
Substitution Subtable". A list of actions takes the pushed glyphs from the
latest back.

- **ML1** `spec, H` The ligature takes the place of the glyph at which it is
  stored, and the other components are deleted. `H`: the clusters of all glyphs
  from there to the last component merge, those of the glyphs between included.
  The glyphs between stay, after the ligature.
- **ML2** `spec` Afterwards the ligature is on top of the stack again and can be
  a component of the next one.
- **ML3** `H` If the list asks for more glyphs than are on the stack, nothing
  more happens, no ligature is stored by the missing action, and the stack is
  empty afterwards.
- **ML4** `H` Pushes that a list did not reach stay below the ligature, for a
  later and longer list.
- **ML5** `H` In a list with several stores, the running sum goes on across a
  store. A later store in the same list takes the earlier ligature for one of
  its components: it deletes it. The pages describe several ligatures from one
  list; you get only the last.
- **ML6** `H` The same place pushed twice in a row is on the stack once.
- **ML7** `H` Nothing happens at the end of the text.
- **ML8** `F` The stack holds every push (the `mort` page has room for 16).
- **ML9** `H` A component or a ligature outside the table ends the list. What
  the list stored before that stays; without a store nothing changes.
- **ML10** `H` Right-to-left text and backward processing change nothing in
  these rules. "Later" is later in processing order, and the ligature stands at
  the component that was pushed first of those used.
- **ML11** `H` A ligature does not remember its components. A mark that follows
  is placed on the ligature as a whole.
- **ML12** `F` Each pushed glyph that a list takes is flagged as a range with
  all glyphs up to the current one, whether or not a ligature comes of it.

### Noncontextual substitution

- **MN1** `spec, H` Each glyph is replaced by its value in the lookup table
  (`morx`, "Non-contextual Glyph Substitution Subtable"). A glyph not listed
  stays. The value 0xFFFF deletes, the value 0 is glyph 0 (S8). Nothing is
  flagged.

### Insertion

See `morx`, "Glyph Insertion Subtable". The flags for "kashida-like" and
"split-vowel-like" lists have no effect.

- **MI1** `H` A new glyph takes the cluster and the character's properties of
  the glyph beside which it is inserted: the marked one for the marked list, the
  current one for the current list. Its glyph class is its own (as for a
  substituted glyph).
- **MI2** `spec` Each list goes before or after its glyph by the entry's flags,
  in the list's order. "Left" and "right" on the page mean earlier and later in
  processing order.
- **MI3** `H` The marked list is inserted first.
- **MI4** `H` An index with a count of 0 inserts nothing. For the marked list
  the range from the marked glyph to the current one is flagged all the same, if
  the entry's marked index is not 0xFFFF.
- **MI5** `H` The next step looks at:

  | Current list | Entry advances | Entry stays |
  |---|---|---|
  | None | The next glyph | The same glyph |
  | Before the current glyph | The glyph after the current one | The first new glyph |
  | After the current glyph | The glyph after the new ones | The current glyph again |

  The last cell deviates: the page says that the first new glyph is next.
- **MI6** `H` At the end of the text the current list goes after the last glyph,
  whatever its flag says, and belongs to that glyph's cluster.
- **MI7** `H` Until an entry sets the mark, the marked glyph is the first of the
  run.
- **MI8** `H` A list that reaches outside `morx` inserts nothing. One that only
  leaves its own subtable is read on (X6).
- **MI9** `H` An entry can insert at the mark and also set the mark. The new
  mark is then the place that the current glyph had *before* this insertion: as
  many glyphs before the current one as were inserted.
- **MI10** `H` If the marked glyph is the current one and the marked list goes
  after it, the last new glyph becomes the current one. The current list is then
  inserted beside that.
- **MI11** `H` 0xFFFF in a list is a deleted glyph, and it takes more with it:
  the rest of the list after it, and the glyph beside which it was inserted, if
  the list was to stand before that. Only broken fonts do this.
- **MI12** `H` In text from right to left "before" and "after" follow the
  processing order (MI2). A list in text order thus reads leftwards on the page.
- **MI13** `H` A glyph inserted beside a mark is a mark too (MI1): fallback
  placement puts it on the base, and it loses its advance.

## 7. Deleted glyphs and hidden glyphs

- **D1** `H` Deleted glyphs leave the run once, when all chains are done. If
  `GPOS` is in use they leave before positioning, in text order. Otherwise they
  leave after `kern`, in page order. C2 of
  [`engine.md`](engine.md#8-clusters-and-unsafe-to-break) has what happens to
  the cluster of a glyph that leaves. As it goes by the order that the run has
  at that moment, the clusters of right-to-left text depend on whether `GPOS` is
  in use: alef, bet, gimel with bet deleted gives gimel cluster 2 with `GPOS`
  and cluster 1 without.
- **D2** `H` Glyphs that leave after positioning take their advance and their
  kerning with them, and until then they stand between their neighbours. A
  deleted place keeps what C1 says, so for `kern` (Q3 of
  [`engine.md`](engine.md#11-the-kern-table)) it is what its character was, with
  no class in a font that has glyph classes:

| The character was | The pair of the glyphs around it |
|---|---|
| A default ignorable | Kerns, as over any hidden glyph |
| A mark, in a font without glyph classes | Kerns, as over any mark |
| A mark, in a font with them; or anything else | Does not kern |

  Marks placed by [outlines](run.md#fallback-positions-of-marks) come when the
  deleted glyphs have left. So a mark behind a deleted letter goes on the letter
  before that, and stays where it is when there is none. `F` The deleted glyph
  then belongs to no group, so none is flagged for it. HarfBuzz flags the glyphs
  around it.
- **D3** `H` Deletion belongs to the place, not to the glyph number. Once a
  place holds 0xFFFF it is removed at the end, even if a later subtable writes
  another glyph there, copies from it, or stores a ligature there.
- **D4** `H` `morx` does not make a default ignorable visible. If a substitution
  gives the glyph of such a character another form, it is
  [hidden](run.md#default-ignorables) at the end just as if it had not been
  touched. A glyph inserted beside it is hidden with it. A ligature is hidden or
  shown as its *first* component would be.

## 8. The unsafe-to-break flag

- **U1** `H` Breaking the text before a glyph is safe when neither side would
  notice. Say the machine reaches the glyph in state *s*. Each side has one
  question, whatever *s* is:
  - Left: this side then ends in state *s*. Does the end of the text do nothing
    in that state?
  - Right: this side starts a machine on the glyph, in state 0. Does the machine
    that comes from the left go on from the glyph as that one does, without an
    action? It does if its step asks for nothing and leads to where that one
    starts, which is state 0 on this glyph, and marks or pushes nothing. It also
    does if the first step of that one asks for nothing either, and the two are
    alike: they lead to the same state, past the glyph or not, and mark or push
    the glyph or not.

  Where a break is not safe in this sense, the previous glyph and the current
  one are flagged as a range. A step that acts always flags. The first glyph has
  no previous one, and the step at the end of the text flags nothing by this
  rule. "Previous" means the previous glyph in its present form, so it can be a
  glyph just inserted.
- **U2** `F` This holds whatever has been inserted before. HarfBuzz leaves out
  some ranges behind glyphs that the subtable inserted.
- **U3** `F` The state is not all that a machine carries over a break: it also
  has the glyphs that it marked or pushed. So a step that uses one of them flags
  all from there to the current glyph: MC7, ML12, and each marked insertion,
  with the new glyphs between (MI4). A rearrangement needs no flag, as it makes
  one cluster of that range (MR1).
- **U4** `H` U1 and U3 flag by the clusters that the range has before the step
  does its work.
- **U5** `F` A piece of the text without a starting glyph skips the subtable
  (R4), and that can matter if state 0 sets something up, acts or is left on
  class 1, or acts on class 0. For such a subtable the glyphs up to the first
  starting one are flagged as a range, and so are those from the last one on. So
  either side of a break keeps a starting glyph, or the break is flagged.

## 9. Malformed tables

A table is checked once, before its first use.

- **X1** `F` [What can't be read whole counts as not
  there](shaping.md#what-is-not-there), and nothing beside it changes: a chain
  keeps its other subtables, and a table its other chains. In HarfBuzz one bad
  subtable takes the whole table.
- **X2** `H` A state table is there with its header, at least four classes, the
  class table, and of the rows and entries those that can be named. The rows go
  up to the highest state that an entry within reach names, the entries up to
  the highest index in those rows. What lies above is not read.
- **X3** `F` Contextual: a substitution table that is not there replaces
  nothing, and the entry that names it does the rest that it asks for.
- **X4** `H` A subtable type or lookup format that is not defined is no fault.
  The subtable does nothing. An undefined lookup format lists no glyph.
- **X5** `F` Behind a length that leads out of the table, or is below 16 bytes for
  a chain and 12 for a subtable, no further one is found. The chain or subtable
  that has the length counts.
- **X6** `H` A subtable may reach past its length. The length only leads to the
  next one, and so does that of a chain.
- **X7** `H` More subtables than the count says are ignored. `F` A count that
  leads past the end takes in those that are there.
- **X8** `H` Version 0 is absent. Version 1 is read like 2. `F` The
  glyph-coverage arrays that `morx` has from version 3 on are not read.
- **X9** `F` A chain whose feature records don't lie in the table is not there.
- **X10** `H` The lists of a ligature or insertion subtable must have an offset
  other than 0. The lists themselves are only checked as they are read (ML9,
  MI8).
- **X13** `H` `ltag` needs a version of 1 or more. `F` A tag that doesn't lie in
  the table is one past the end of the list (G2).
- **X14** `F` A table can have any number of subtables.
- **X15** `F` The bytes that a check looks at have a [limit](shaping.md#limits),
  as for `kern`. The subtables past it are not there.
- **X16** `H` A lookup table of format 10 needs a value size of 1 to 4 bytes, and
  units must be large enough for their content. `F` A segment of format 4 with
  first > last, or with a value outside the table, lists no glyph.

## 10. The budget

`morx` draws on the run's [budget](engine.md#13-the-budget), with each subtable
that it runs, each step that stays and each glyph that it inserts. Once the
budget or the glyph limit is reached, no later subtable runs. `F` An insertion
that hits the glyph limit leaves the glyphs as they were before the entry, and
what follows it in the entry (the mark, the current list) does nothing. HarfBuzz
can lose some there.
