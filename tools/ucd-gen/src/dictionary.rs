//! `src/unicode/tables/<script>.dict`: the words of one of ICU's dictionary
//! sources as a minimal acyclic automaton, which `src/unicode/complex`
//! reads.
//!
//! The file is little-endian `u32`s: the alphabet's length, its code points
//! in order, then the edges. Each node's edges lie together, sorted by
//! symbol; an edge is `symbol | final << 8 | last << 9 | child << 10`, where
//! the symbol is the code point's index in the alphabet, `final` marks that
//! the edge ends a word, `last` that it ends its node's list, and `child` is
//! the index of the target node's first edge, 0 when it has none. Edge 0 is
//! unused and the root's edges start at 1.

use std::collections::{BTreeMap, HashMap};

/// A trie node: whether a word ends here, and its children by symbol.
#[derive(Default)]
struct Node {
    end: bool,
    children: BTreeMap<u8, usize>,
}

/// Reads an ICU dictionary source: one word per line, after an optional
/// tab its frequency, which is ignored, `#` lines being comments. O(t + w
/// log w × l) for t bytes of text and w words of at most l characters.
pub fn words(text: &str) -> Vec<Vec<char>> {
    let mut words: Vec<Vec<char>> = text
        .trim_start_matches('\u{FEFF}')
        .lines()
        .map(|line| line.split('\t').next().unwrap_or("").trim())
        .filter(|word| !word.is_empty() && !word.starts_with('#'))
        .map(|word| word.chars().collect())
        .collect();
    words.sort();
    words.dedup();
    words
}

/// Builds the file for `words`. O(c log c) for the c characters of all the
/// words, which the alphabet sorts.
pub fn generate(words: &[Vec<char>]) -> Result<Vec<u8>, String> {
    let mut alphabet: Vec<char> = words.iter().flatten().copied().collect();
    alphabet.sort();
    alphabet.dedup();
    if alphabet.len() > 256 {
        return Err(format!(
            "an alphabet of {} characters, more than 256",
            alphabet.len()
        ));
    }
    let symbol = |c: char| alphabet.binary_search(&c).expect("in the alphabet") as u8;

    let mut nodes = vec![Node::default()];
    for word in words {
        let mut node = 0;
        for &c in word {
            let next = nodes.len();
            node = *nodes[node].children.entry(symbol(c)).or_insert(next);
            if node == next {
                nodes.push(Node::default());
            }
        }
        nodes[node].end = true;
    }

    // Minimize: nodes with the same ending and the same children are one.
    // Children have higher indices than their parents, so a reverse pass
    // sees every child first.
    let mut canonical = vec![0usize; nodes.len()];
    let mut unique: HashMap<(bool, Vec<(u8, usize)>), usize> = HashMap::new();
    let mut shapes: Vec<(bool, Vec<(u8, usize)>)> = Vec::new();
    for index in (0..nodes.len()).rev() {
        let node = &nodes[index];
        let shape = (
            node.end,
            node.children
                .iter()
                .map(|(&symbol, &child)| (symbol, canonical[child]))
                .collect(),
        );
        let next = shapes.len();
        canonical[index] = *unique.entry(shape.clone()).or_insert_with(|| {
            shapes.push(shape);
            next
        });
    }

    // Lay out the edge lists breadth-first from the root.
    let root = canonical[0];
    let mut start: HashMap<usize, u32> = HashMap::new();
    let mut order = vec![root];
    let mut next_edge = 1u32;
    start.insert(root, next_edge);
    next_edge += shapes[root].1.len() as u32;
    let mut at = 0;
    while at < order.len() {
        let node = order[at];
        at += 1;
        for &(_, child) in &shapes[node].1 {
            if shapes[child].1.is_empty() || start.contains_key(&child) {
                continue;
            }
            start.insert(child, next_edge);
            next_edge += shapes[child].1.len() as u32;
            order.push(child);
        }
    }
    if next_edge >= 1 << 22 {
        return Err(format!("{next_edge} edges, more than 22 bits address"));
    }

    let mut out = Vec::new();
    let mut push = |value: u32| out.extend_from_slice(&value.to_le_bytes());
    push(alphabet.len() as u32);
    for &c in &alphabet {
        push(c as u32);
    }
    push(0);
    for &node in &order {
        let edges = &shapes[node].1;
        for (position, &(symbol, child)) in edges.iter().enumerate() {
            let last = position + 1 == edges.len();
            let child_start = start.get(&child).copied().unwrap_or(0);
            push(
                symbol as u32
                    | (shapes[child].0 as u32) << 8
                    | (last as u32) << 9
                    | child_start << 10,
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `word` is in the file `data`. O(word length × alphabet).
    fn contains(data: &[u8], word: &str) -> bool {
        let read =
            |index: usize| u32::from_le_bytes(data[4 * index..4 * index + 4].try_into().unwrap());
        let letters = read(0) as usize;
        let alphabet: Vec<u32> = (1..=letters).map(read).collect();
        let edge = |index: usize| read(1 + letters + index);
        let mut list = 1;
        let mut end = false;
        for c in word.chars() {
            let Ok(symbol) = alphabet.binary_search(&(c as u32)) else {
                return false;
            };
            if list == 0 {
                return false;
            }
            let mut index = list;
            loop {
                let value = edge(index);
                if (value & 0xFF) as usize == symbol {
                    end = value >> 8 & 1 == 1;
                    list = (value >> 10) as usize;
                    break;
                }
                if value >> 9 & 1 == 1 {
                    return false;
                }
                index += 1;
            }
        }
        end
    }

    #[test]
    fn sources_skip_comments_and_frequencies() {
        let text = "\u{FEFF}  # header\nb\na\t100\n\n#x\nab\na\n";
        let found: Vec<String> = words(text)
            .into_iter()
            .map(|word| word.into_iter().collect())
            .collect();
        assert_eq!(found, vec!["a", "ab", "b"]);
    }

    #[test]
    fn the_automaton_holds_exactly_the_words() {
        let list = ["tap", "taps", "top", "tops", "to", "a"];
        let mut words: Vec<Vec<char>> = list.iter().map(|word| word.chars().collect()).collect();
        words.sort();
        let data = generate(&words).unwrap();
        for word in list {
            assert!(contains(&data, word), "{word}");
        }
        for word in ["t", "ta", "tapss", "b", "", "op"] {
            assert!(!contains(&data, word), "{word}");
        }
        // "tap" and "top" share their ending "s", so the automaton has 7
        // edges where the trie has 8.
        let edges = data.len() / 4 - 1 - 5 - 1;
        assert_eq!(edges, 7);
    }
}
