//! Lessons: runs that are shaped to see which pieces they fall into, and how these
//! stand side by side.

use std::ops::Range;

use super::{EDGE, Keys, Link, Number, Pieces, begins_well, has_forms};
use crate::shape::beside::beside;
use crate::shape::breaks::Unsafe;
use crate::shape::notes::{Notes, stand, write};
use crate::shape::position::settle;
use crate::shape::read::{before, behind, read};
use crate::shape::recipe::FRACTION_SLASH;
use crate::shape::run::{Asked, Learnt, close, tables};
use crate::shape::work::Work;
use crate::shape::{Direction, Job, Run, ShapedGlyph};
use crate::unicode::props::{self, GraphemeBreak, JoiningType};

/// Outcome of shaping and learning a lesson.
pub(super) enum Learned {
    Failed,
    Partial,
    /// The lesson covered the entire run from byte 0, returning page-order glyphs directly
    /// so the caller need not re-run `Steps::put`.
    Whole(Vec<ShapedGlyph>),
}

/// Shapes a lesson, the `parts` of the run's text one behind the other, by `work`, and
/// keeps the pieces that it falls into. What a run shows of these is so whatever run
/// it is. False if there is nothing to learn from it, or no room or work left.
/// O(glyphs) but for the lookups and [`Lesson`].
#[cfg(test)]
pub(super) fn learn(
    asked: &Asked,
    parts: &[Range<usize>],
    work: &Work,
    learnt: &mut Learnt,
) -> bool {
    !matches!(
        learn_with_glyphs(asked, parts, work, learnt, false),
        Learned::Failed
    )
}

/// Shapes a lesson and optionally returns the shaped page-order glyphs directly when
/// `want_whole` is true and the lesson succeeded cleanly over the whole run.
/// O(glyphs) but for the lookups and [`Lesson`].
pub(super) fn learn_with_glyphs(
    asked: &Asked,
    parts: &[Range<usize>],
    work: &Work,
    learnt: &mut Learnt,
    want_whole: bool,
) -> Learned {
    let run = asked.run;
    let whole = &run.text[run.range.clone()];
    let mut text = String::new();
    if parts.first().is_some_and(|part| part.start == 0) {
        text.extend(before(run));
        text = text.chars().rev().collect();
    }
    let start = text.len();
    for part in parts {
        text.push_str(&whole[part.clone()]);
    }
    let end = text.len();
    if parts.last().is_some_and(|part| part.end == whole.len()) {
        text.extend(behind(run));
    }
    // It sets how the digits on both sides of it read, however many they are.
    if text[start..end].contains(FRACTION_SLASH) {
        return Learned::Failed;
    }
    let run = &Run {
        text: &text,
        range: start..end,
        ..run.clone()
    };
    let asked = Asked { run, ..*asked };
    let Some(mut pieces) = learnt.pieces.take() else {
        return Learned::Failed;
    };
    // To fill a box costs more than it gives back for a short text, so the first lesson
    // goes without one.
    if !pieces.is_empty() {
        learnt.hold(asked.recipe);
    }
    let outcome = asked.with_job(&[], work, learnt, |job| {
        job.row.notes = Some(Notes::new(end - start).into());
        read(job);
        tables(job);
        take_apart(job, Keys::new(&asked, 0, work), &mut pieces, want_whole)
    });
    learnt.pieces = Some(pieces);
    outcome
}

/// Ends the run at work, whose tables are done, and keeps its pieces and how they stand
/// side by side in `pieces`. These are its `letters`. O(glyphs) but for [`Lesson`].
fn take_apart(job: &mut Job, letters: Keys, pieces: &mut Pieces, want_whole: bool) -> Learned {
    if pieces.is_full() {
        return Learned::Failed;
    }
    // What stands beside a letter is placed by where that one has come to.
    if job.recipe.beside {
        settle(job);
        beside(job);
    }
    stand(job, u16::MAX);
    let Some(mut lesson) = Lesson::new(job, letters, pieces) else {
        return Learned::Failed;
    };
    if lesson.join(job, pieces).is_none() {
        return Learned::Failed;
    }
    lesson.add_up(job);
    let Some(parts) = lesson.parts(pieces) else {
        return Learned::Failed;
    };
    if lesson.keep(&parts, pieces).is_none() {
        return Learned::Failed;
    }
    if !job.recipe.beside {
        settle(job);
    }
    let mut glyphs = close(job);
    let rtl = job.recipe.shaped == Direction::RightToLeft;
    if rtl {
        glyphs.reverse();
    }
    let down = job.recipe.shaped.is_vertical();
    if pieces.keep(&parts, &glyphs, down).is_none() {
        return Learned::Failed;
    }
    if want_whole && glyphs.first().is_none_or(|first| first.cluster == 0) {
        // `lesson.add_up` held cross-piece sums in `lesson.sums` for `Pieces`;
        // apply them (and their unsafe-break flags) directly before returning.
        let mut cursor = 0usize;
        for pair in parts.windows(2) {
            let [_, next] = pair else { continue };
            let start = next.start;
            let (added, sum) = lesson.sums[next.letter];
            let next_at = glyphs[cursor..]
                .iter()
                .position(|glyph| glyph.cluster >= start)
                .map_or(glyphs.len(), |off| cursor + off);
            if added {
                if sum != 0 && next_at > 0 {
                    let last = &mut glyphs[next_at - 1];
                    match down {
                        true => last.y_advance = last.y_advance.wrapping_sub(sum),
                        false => last.x_advance = last.x_advance.wrapping_add(sum),
                    }
                }
                for glyph in &mut glyphs[next_at..] {
                    if glyph.cluster != start {
                        break;
                    }
                    glyph.unsafe_to_break = true;
                }
            }
            cursor = next_at;
        }
        if rtl {
            glyphs.reverse();
        }
        return Learned::Whole(glyphs);
    }
    Learned::Partial
}

/// Whether a hidden glyph of the run will hand its cluster on to the next one. In a font
/// without a space it is taken out at the end ([`close`]). O(glyphs).
fn hands_on(job: &Job) -> bool {
    let row = &job.row;
    let backwards = job.recipe.shaped == Direction::RightToLeft;
    let begins = |place| match place {
        0 => true,
        _ => backwards && row.cluster(place - 1) != row.cluster(place),
    };
    (0..row.len()).any(|place| row[place].hidden != 0 && begins(place))
        && job.instance.face().cmap_glyph(' ').is_none()
}

/// A piece of a lesson.
pub(super) struct Part {
    /// Its first letter, and the first byte of that.
    letter: usize,
    pub start: u32,
    /// 0 if nothing is to be kept of it.
    pub number: Number,
}

/// A run at work whose lookups are done, by its letters. The end of the run counts as
/// one more, without a key.
struct Lesson {
    keys: Vec<u32>,
    numbers: Vec<Number>,
    /// The first byte of each.
    starts: Vec<u32>,
    /// Whether a piece begins with it.
    apart: Vec<bool>,
    /// Whether the glyph before it sits on another one. From right to left the advance
    /// of such a glyph counts for where it stands.
    sits: Vec<bool>,
    /// Whether pairs of glyphs across the break before it add something, and how much.
    sums: Vec<(bool, i32)>,
    /// Where a break is unsafe between pieces.
    flags: Unsafe,
    /// Whether the letters have forms.
    forms: bool,
    /// Whether nothing but lookups reaches from one cluster to another.
    free: bool,
    notes: Notes,
}

impl Lesson {
    /// The run at work, whose `letters` get their numbers in `pieces`, with only what a
    /// rule or a cluster holds together joined. `None` if there is nothing to learn from
    /// the run, or no room. O(glyphs + sums × log letters).
    fn new(job: &mut Job, letters: Keys, pieces: &mut Pieces) -> Option<Lesson> {
        let notes = *job.row.notes.take()?;
        let range_len = job.run.range.len();
        let most = if range_len == 0 {
            1
        } else {
            let first = job.run.text.as_bytes()[job.run.range.start];
            if first < 0x80 {
                range_len + 1
            } else if first < 0xE0 {
                range_len / 2 + 2
            } else {
                range_len / 3 + 2
            }
        };
        let [mut keys, mut starts] = [(); 2].map(|()| Vec::with_capacity(most));
        let mut numbers = Vec::with_capacity(most);
        for (at, key) in letters {
            keys.push(key);
            starts.push(at as u32);
            numbers.push(pieces.letter(key)?);
        }
        // What the end of the work cuts off is nothing to learn from.
        if notes.strays.get() || job.work.spent() || hands_on(job) {
            return None;
        }
        let count = starts.len();
        starts.push(job.run.range.len() as u32);
        numbers.push(EDGE);

        let row = &job.row;
        let forms = has_forms(job.recipe, job.run);
        let [breaks, joins] = [row.breaks(), &notes.joins].map(|its| its.clone().end());
        let [mut apart, mut sits] = [(); 2].map(|()| vec![false; count + 1]);
        let [first, last] = notes.ends;
        let begins = keys
            .first()
            .is_some_and(|&key| begins_well(character_of(key, forms)));
        (apart[0], apart[count]) = (!first && begins, !last);
        sits[count] = (row.len().checked_sub(1)).is_some_and(|last| job.links.sits(last));
        // A piece begins only where a glyph does.
        let mut letter = 1;
        for place in 0..row.len() {
            let cluster = row.cluster(place);
            while starts[letter] < cluster {
                letter += 1;
            }
            if starts[letter] == cluster {
                apart[letter] = !breaks.before(cluster) && !joins.before(cluster);
                let before = place
                    .checked_sub(1)
                    .filter(|&its| row.cluster(its) < cluster);
                sits[letter] |= before.is_some_and(|before| job.links.sits(before));
            }
        }
        for &(place, _) in &notes.sums {
            let next = row.cluster(place + 1);
            let letter = starts.partition_point(|&start| start < next);
            apart[letter] &= !(sits[letter] && row.cluster(place) < next);
        }
        Some(Lesson {
            keys,
            numbers,
            starts,
            apart,
            sits,
            sums: vec![(false, 0); count + 1],
            flags: notes.flags.clone().end(),
            forms,
            free: job.recipe.part.automaton.is_none() && !forms,
            notes,
        })
    }

    /// The number of the piece that begins with the start of the run, or 0 if the run
    /// begins with a mark, as none does that falls into pieces.
    fn start(&self) -> Number {
        match self.keys.first() {
            Some(_) if begins_well(self.character(0)) => EDGE,
            _ => 0,
        }
    }

    /// Joins what else belongs together: what did so in other lessons, and all but two
    /// of the pieces that one try looked at. `None` if the work ends.
    /// O(rounds × (letters + looks × log letters)), where each round but the last joins
    /// some.
    fn join(&mut self, job: &Job, pieces: &Pieces) -> Option<()> {
        // A look costs about a third of a unit in each round.
        let round = (self.keys.len() + 5 * self.notes.looks.len()) as u64;
        let mut begun = Vec::with_capacity(self.apart.len());
        while job.work.pass(round) {
            if !self.joins_more(pieces, &mut begun) {
                // What the notes on each side cost.
                let left = job.work.pass((self.notes.rows() * self.keys.len()) as u64);
                return left.then_some(());
            }
        }
        None
    }

    /// A round of that. Whether it joined any.
    fn joins_more(&mut self, pieces: &Pieces, begun: &mut Vec<usize>) -> bool {
        let mut more = false;
        let mut own = self.start();
        // For each letter how many pieces begin up to it.
        begun.clear();
        for (apart, &number) in self.apart.iter_mut().zip(&self.numbers) {
            let joined = pieces.known_to_join(own, number);
            more |= *apart && joined != 0;
            *apart &= joined == 0;
            own = if *apart { number } else { joined };
            begun.push(begun.last().unwrap_or(&0) + usize::from(*apart));
        }
        let starts = &self.starts;
        let piece = |look: u32| match look {
            0 => 0,
            _ => begun[starts.partition_point(|&start| start < look) - 1],
        };
        for look in &self.notes.looks {
            let [first, own, last] = look.map(piece);
            if last - first > 1 {
                more = true;
                // The one at the far end stays apart.
                let joined = match last > own + 1 || first == own {
                    true => first + 1..last,
                    false => first + 2..last + 1,
                };
                let from = begun.partition_point(|&piece| piece < joined.start);
                let to = begun.partition_point(|&piece| piece < joined.end);
                self.apart[from..to].fill(false);
            }
        }
        more
    }

    /// Adds up what pairs of glyphs add across the breaks between pieces, and has `job`
    /// add what they do inside of one. O(clusters + sums × log letters).
    fn add_up(&mut self, job: &mut Job) {
        for &(place, sum) in &self.notes.sums {
            let [own, next] = [place, place + 1].map(|place| job.row.cluster(place));
            let letter = self.starts.partition_point(|&start| start < next);
            if own != next && self.apart[letter] {
                let (added, all) = &mut self.sums[letter];
                (*added, *all) = (true, *all + i32::from(sum));
            } else {
                job.add_sum(place, sum);
            }
        }
        job.row.flag_all(&self.notes.flags);
    }

    /// The pieces, by the numbers that `pieces` has for them. The first one begins with
    /// the start of the run and the last one ends with its end, which are pieces by
    /// themselves mostly. `None` if there is no room. O(letters).
    fn parts(&self, pieces: &mut Pieces) -> Option<Vec<Part>> {
        let part = |letter: usize, number| Part {
            letter,
            start: self.starts[letter],
            number,
        };
        let mut parts = vec![part(0, self.start())];
        for (letter, &number) in self.numbers.iter().enumerate() {
            let last = parts.last_mut()?;
            if self.apart[letter] {
                parts.push(part(letter, number));
            } else if last.number != 0 {
                let key =
                    (last.number == self.numbers[last.letter]).then(|| self.keys[last.letter]);
                last.number = pieces.joined(last.number, key, number)?;
            }
        }
        Some(parts)
    }

    /// Keeps how `parts`, those of the run, stand side by side. `None` if a sum is too
    /// large to keep. O(parts) but for [`Lesson::side`].
    fn keep(&self, parts: &[Part], pieces: &mut Pieces) -> Option<()> {
        let is_letter = |part: &Part| part.number == self.numbers[part.letter];
        let last = self.starts[self.keys.len()];
        let mut side_bytes = Vec::new();
        let mut side_words = Vec::new();
        for (place, pair) in parts.windows(2).enumerate() {
            let [own, next] = pair else { continue };
            let (start, (added, sum)) = (next.start, self.sums[next.letter]);
            let flag = added || self.flags.before(start);
            // How far the tries across the break look into the two.
            let [its, all] = self.notes.across(start);
            let mut shut = its.map(|own| self.free && own == 0 && (added || !flag));
            shut[0] = shut[0] && !self.hangs(next.letter);
            // Letters are looked up by themselves, as most text is made of them.
            let letters = (own.number == EDGE || is_letter(own)) && is_letter(next);
            let end = parts.get(place + 2).map_or(last, |behind| behind.start);
            if own.number > EDGE {
                let side = (!letters && shut != [true; 2]).then_some(
                    |told: &mut Vec<u8>, out: &mut Vec<u32>| {
                        self.side(next.letter, own.start..start, its[0], true, told, out)
                    },
                );
                pieces.tell(
                    own.number,
                    1,
                    shut[0],
                    side,
                    &mut side_bytes,
                    &mut side_words,
                );
            }
            // Behind a run's start it doesn't show whether the first letter would go on
            // from another.
            if next.number > EDGE && own.number > EDGE {
                let side = (!letters && shut != [true; 2]).then_some(
                    |told: &mut Vec<u8>, out: &mut Vec<u32>| {
                        self.side(next.letter, start..end, its[1], false, told, out)
                    },
                );
                pieces.tell(
                    next.number,
                    0,
                    shut[1],
                    side,
                    &mut side_bytes,
                    &mut side_words,
                );
            }
            if own.number != 0 && next.number != 0 {
                let link = Link::Apart {
                    flag,
                    sum: sum.try_into().ok()?,
                };
                pieces.put_link([own.number, next.number], link, letters, all);
            }
        }
        for part in parts {
            if let Some(&key) = self.keys.get(part.letter)
                && is_letter(part)
            {
                pieces.shut(key, part.number);
            }
        }
        Some(())
    }

    /// Whether it hangs on what stands before the last letter in front of `letter`
    /// what that one does with the next (GB11, GB12). O(1).
    fn hangs(&self, letter: usize) -> bool {
        let last = letter.checked_sub(1).map(|last| self.character(last));
        let whole = [GraphemeBreak::ZWJ, GraphemeBreak::RegionalIndicator];
        last.is_some_and(|last| whole.contains(&props::get(last).grapheme_break))
    }

    /// The character of a letter. O(1).
    fn character(&self, letter: usize) -> char {
        character_of(self.keys[letter], self.forms)
    }

    /// The side at the break before `letter` of the piece of these `bytes`, its `last`
    /// one or its first, whose own tries looked at `count` glyphs of it: how many glyphs
    /// it takes in, the letters that could do something there, and what the glyphs were
    /// that a try may see. `None` if some could do something with others that doesn't
    /// show here.
    /// O(bytes + letters that joining passes over, and [`Notes::stood`]).
    fn side(
        &self,
        letter: usize,
        bytes: Range<u32>,
        count: u32,
        last: bool,
        told: &mut Vec<u8>,
        out: &mut Vec<u32>,
    ) -> bool {
        let reach = count.max(1);
        // Among glyphs taken or made at once, the same place is another number of glyphs
        // from the break before and behind the try.
        let count = reach.saturating_add(self.notes.grown(bytes.clone()));
        if count == u32::MAX || last && self.hangs(letter) {
            return false;
        }
        told.clear();
        write(told, count);
        told.push(last.into());
        if last {
            for letter in (0..letter).rev() {
                write(told, self.keys[letter] + 1);
                let joining = props::get(self.character(letter)).joining_type;
                if !self.forms || joining != JoiningType::T {
                    break;
                }
            }
            told.push(0);
            let cuts = &self.notes.cuts;
            let syllable = cuts.partition_point(|&(cluster, _)| cluster < bytes.end);
            told.extend(syllable.checked_sub(1).map(|at| cuts[at].1));
            told.push(self.sits[letter].into());
        } else {
            write(told, self.keys[letter]);
        }
        self.notes.stood(bytes, last, count as usize, told);
        // Marks the end before zero-padding, as what is told can end with a 0.
        told.push(1);
        told.resize(told.len().next_multiple_of(4), 0);
        let (words, _) = told.as_chunks();
        out.clear();
        out.reserve(1 + words.len());
        out.push(reach);
        out.extend(words.iter().map(|&word| u32::from_le_bytes(word)));
        true
    }
}

/// The character of a letter key, formed or plain. O(1).
fn character_of(key: u32, forms: bool) -> char {
    char::from_u32(if forms { key >> 4 } else { key }).unwrap_or('\0')
}
