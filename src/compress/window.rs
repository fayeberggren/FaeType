//! The output history back-references reach into, and the match copy.
//!
//! A decoder writes straight into the caller's output, so within one call
//! a match copies inside it. Output from earlier calls is gone from the
//! caller's buffer, so each call that returns unfinished saves the last
//! window of its output in a ring here, grown only as far as output
//! arrives, which a later match reads before continuing in the new output.

#[derive(Clone)]
pub(super) struct History {
    ring: Vec<u8>,
    size: usize,
    /// Where the next byte goes once the ring is full.
    end: usize,
}

impl History {
    /// A history that keeps the last `size` bytes.
    pub(super) fn new(size: usize) -> Self {
        History {
            ring: Vec::new(),
            size,
            end: 0,
        }
    }

    /// How many bytes it holds.
    pub(super) fn len(&self) -> usize {
        self.ring.len()
    }

    /// Appends output, keeping the last `size` bytes. O(min(n, size)) for
    /// n bytes.
    pub(super) fn append(&mut self, mut data: &[u8]) {
        if data.len() > self.size {
            data = &data[data.len() - self.size..];
        }
        if self.ring.len() < self.size {
            let n = data.len().min(self.size - self.ring.len());
            self.ring.extend_from_slice(&data[..n]);
            data = &data[n..];
        }
        while !data.is_empty() {
            let n = data.len().min(self.size - self.end);
            self.ring[self.end..self.end + n].copy_from_slice(&data[..n]);
            self.end = (self.end + n) % self.size;
            data = &data[n..];
        }
    }

    /// Copies into `out` the bytes from `back` ≤ [`History::len`] bytes
    /// before the history's end onward. O(out.len()).
    fn copy_from(&self, back: usize, out: &mut [u8]) {
        let len = self.ring.len();
        let start = if len < self.size {
            len - back
        } else {
            (self.end + len - back) % len
        };
        let first = out.len().min(len - start);
        out[..first].copy_from_slice(&self.ring[start..start + first]);
        let rest = out.len() - first;
        out[first..].copy_from_slice(&self.ring[..rest]);
    }
}

/// Copies a match of `length` bytes from `distance` bytes back to
/// `out[at..]`, as far as `out` has room, reading the history for the part
/// before this call's output. The caller has checked that the distance
/// reaches no further back than the output and history hold. Returns the
/// bytes copied. O(copied).
pub(super) fn copy_match(
    out: &mut [u8],
    at: usize,
    history: &History,
    distance: usize,
    length: usize,
) -> usize {
    // Most matches are short: copying a fixed 16 bytes takes no call, and
    // the output that follows overwrites those past the match.
    if length <= 16 && (16..=at).contains(&distance) && out.len() - at >= 16 {
        out.copy_within(at - distance..at - distance + 16, at);
        return length;
    }
    let length = length.min(out.len() - at);
    let mut done = 0;
    if distance > at {
        // The match starts in the history.
        let from_history = (distance - at).min(length);
        history.copy_from(distance - at, &mut out[at..at + from_history]);
        done = from_history;
    }
    let at = at + done;
    let remaining = length - done;
    if remaining > 0 {
        copy_within(out, at, distance, remaining);
    }
    length
}

/// Copies `length` bytes from `distance` bytes back within `out`, where
/// the source may overlap the destination and repeats with period
/// `distance`. Copies the whole source at once when it does not overlap,
/// fills for a distance of 1, and otherwise doubles the repeated span with
/// each copy. O(length).
#[inline]
fn copy_within(out: &mut [u8], at: usize, distance: usize, length: usize) {
    let start = at - distance;
    if distance >= length {
        out.copy_within(start..start + length, at);
    } else if distance == 1 {
        let byte = out[start];
        out[at..at + length].fill(byte);
    } else {
        let mut copied = 0;
        while copied < length {
            // out[start..at + copied] repeats with period `distance`, so
            // its first `at + copied - start` bytes continue it.
            let n = (at + copied - start).min(length - copied);
            out.copy_within(start..start + n, at + copied);
            copied += n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_last_window_across_appends() {
        let mut history = History::new(4);
        history.append(b"ab");
        assert_eq!(history.ring, b"ab");
        history.append(b"cdef");
        assert_eq!((history.ring.as_slice(), history.end), (&b"efcd"[..], 2));
        history.append(b"0123456789");
        assert_eq!((history.ring.as_slice(), history.end), (&b"8967"[..], 2));
        let mut out = [0; 4];
        history.copy_from(4, &mut out);
        assert_eq!(&out, b"6789");
        history.copy_from(1, &mut out[..1]);
        assert_eq!(out[0], b'9');
    }

    #[test]
    fn copies_overlapping_matches_as_repetitions() {
        let mut out = *b"abc..........";
        assert_eq!(copy_match(&mut out, 3, &History::new(8), 3, 10), 10);
        assert_eq!(&out, b"abcabcabcabca");
        let mut out = *b"x.....";
        copy_match(&mut out, 1, &History::new(8), 1, 5);
        assert_eq!(&out, b"xxxxxx");
        let mut out = *b"abcd....";
        copy_match(&mut out, 4, &History::new(8), 4, 4);
        assert_eq!(&out, b"abcdabcd");
    }

    #[test]
    fn continues_a_match_from_the_history_into_the_output() {
        let mut history = History::new(8);
        history.append(b"123456");
        // Five back from the second byte: "3456" from the history, then the
        // output's own "z3".
        let mut out = *b"z.....";
        assert_eq!(copy_match(&mut out, 1, &history, 5, 6), 5);
        assert_eq!(&out, b"z3456z");
    }
}
