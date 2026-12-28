//! Copying what a match repeats of the output before it.

/// How many bytes are copied at once.
pub(super) const BLOCK: usize = 32;

/// Copies `length` bytes to `at` from `distance` before it, 1 to `at`, where
/// those already copied lie too. The [`BLOCK`] bytes after them may change as
/// well. O(length).
#[inline(always)]
pub(super) fn copy_match(out: &mut [u8], at: usize, distance: usize, length: usize) {
    debug_assert!(distance > 0);
    let left = (out.len() - at).checked_sub(BLOCK);
    if distance <= at && left.is_some_and(|left| length <= left) {
        // SAFETY: as just checked.
        unsafe { copy_quickly(out.as_mut_ptr(), at, distance, length) }
    } else {
        copy_exactly(out, at, distance, length);
    }
}

/// [`copy_match`] for the buffer that starts at `start`. O(length).
///
/// # Safety
///
/// `distance` is between 1 and `at`, and the buffer has [`BLOCK`] bytes after
/// the match.
#[inline(always)]
pub(super) unsafe fn copy_quickly(start: *mut u8, at: usize, distance: usize, length: usize) {
    // SAFETY: the match starts at least `distance` after `start` and ends at
    // least `BLOCK` before the buffer does.
    unsafe {
        let (to, end) = (start.add(at), start.add(at + length));
        if distance < BLOCK {
            repeat(end, distance, -(length as isize));
        } else {
            to.copy_from_nonoverlapping(to.sub(distance), BLOCK);
            if length > BLOCK {
                copy_blocks(end, distance, BLOCK as isize - length as isize);
            }
        }
    }
}

/// Copies the bytes before `end`, from `at` on, which counts from there, from
/// `distance` before them, in whole blocks. O(length).
///
/// # Safety
///
/// `at` is at most 0, `distance` is at least [`BLOCK`], and the bytes from
/// `distance` before `at` to [`BLOCK`] after `end` are of one buffer.
#[inline(always)]
unsafe fn copy_blocks(end: *mut u8, distance: usize, mut at: isize) {
    // SAFETY: each block starts at `end` or before it, so it ends at most
    // `BLOCK` after it.
    unsafe {
        let from = end.sub(distance);
        loop {
            end.offset(at)
                .copy_from_nonoverlapping(from.offset(at), BLOCK);
            at += BLOCK as isize;
            if at >= 0 {
                break;
            }
        }
    }
}

/// [`copy_blocks`] for a `distance` below [`BLOCK`], so of bytes that repeat:
/// twice as far back lie the same ones. O(length).
///
/// # Safety
///
/// As for [`copy_blocks`], but for the least distance.
#[inline(always)]
unsafe fn repeat(end: *mut u8, mut distance: usize, mut at: isize) {
    // SAFETY: as in `copy_blocks`; where `distance` doubles, `at` has come as
    // far as it grows by, so it reaches back to the same byte.
    unsafe {
        while distance < BLOCK {
            end.offset(at)
                .copy_from(end.offset(at).sub(distance), BLOCK);
            at += distance as isize;
            distance *= 2;
            if at >= 0 {
                return;
            }
        }
        copy_blocks(end, distance, at);
    }
}

/// [`copy_match`], but no byte after the match changes. O(length).
#[cold]
fn copy_exactly(out: &mut [u8], mut at: usize, mut distance: usize, length: usize) {
    let end = at + length;
    while at < end {
        let now = distance.min(end - at);
        out.copy_within(at - distance..at - distance + now, at);
        at += now;
        distance *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_what_lies_the_distance_before() {
        let start: Vec<u8> = (1..=80).collect();
        for distance in 1..=start.len() {
            for length in 0..=100 {
                for room in [0, 1, BLOCK - 1, BLOCK, 90] {
                    let mut out = start.clone();
                    out.resize(start.len() + length + room, 0);
                    copy_match(&mut out, start.len(), distance, length);
                    let mut expected = start.clone();
                    for _ in 0..length {
                        expected.push(expected[expected.len() - distance]);
                    }
                    let end = expected.len();
                    assert_eq!(out[..end], expected, "{distance} {length} {room}");
                    let after = end + BLOCK.min(room);
                    assert!(out[after..].iter().all(|&byte| byte == 0));
                }
            }
        }
    }
}
