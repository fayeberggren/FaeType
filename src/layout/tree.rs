//! The paragraphs of a layout in order, in a treap: a binary search tree
//! ordered by place and a heap by random priorities, so of depth O(log p)
//! for p paragraphs, as expected over the priorities, whatever the edits.
//! Each node sums up its subtree, so that the paragraph at a byte offset or
//! a height is found, and any part of the text replaced, without touching
//! the paragraphs after it.

use std::hash::{BuildHasher, Hasher, RandomState};
use std::vec;

use super::paragraph::Paragraph;

/// What paragraphs in a row add up to.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Extent {
    pub bytes: usize,
    pub rows: usize,
    /// The height of their lines, each on the grid of
    /// [`on_grid`](super::shaped::on_grid), so the sum is exact.
    pub height: f64,
    /// The widest content of their lines.
    pub content: f32,
    /// Whether they hold a tab.
    pub tabs: bool,
}

impl Extent {
    /// The extent of these paragraphs and then `next`. O(1).
    fn then(&self, next: &Extent) -> Extent {
        Extent {
            bytes: self.bytes + next.bytes,
            rows: self.rows + next.rows,
            height: self.height + next.height,
            content: self.content.max(next.content),
            tabs: self.tabs || next.tabs,
        }
    }
}

/// Paragraphs in order, or none.
#[derive(Clone, Debug, Default)]
pub(super) struct Tree(Option<Box<Node>>);

#[derive(Clone, Debug)]
struct Node {
    paragraph: Paragraph,
    own: Extent,
    /// At least its children's.
    priority: u64,
    left: Tree,
    right: Tree,
    /// Its subtree's.
    sum: Extent,
}

impl Node {
    /// Sums up its subtree, its children's sums and its own extent being
    /// right. O(1).
    fn sum_up(&mut self) {
        let left = self.left.sum();
        self.sum = left.then(&self.own).then(&self.right.sum());
    }
}

impl Tree {
    /// `paragraphs` in order. O(p) for p of them, plus the lines of each.
    pub fn new(paragraphs: Vec<Paragraph>) -> Tree {
        fn next(paragraphs: &mut vec::IntoIter<Paragraph>, count: usize) -> Tree {
            if count > 1 {
                let left = next(paragraphs, count / 2);
                return left.join(next(paragraphs, count - count / 2));
            }
            Tree(paragraphs.next().map(|paragraph| {
                let own = paragraph.extent();
                Box::new(Node {
                    paragraph,
                    own,
                    // Each `RandomState` has keys of its own.
                    priority: RandomState::new().build_hasher().finish(),
                    left: Tree::default(),
                    right: Tree::default(),
                    sum: own,
                })
            }))
        }
        let count = paragraphs.len();
        next(&mut paragraphs.into_iter(), count)
    }

    /// What all its paragraphs add up to. O(1).
    pub fn sum(&self) -> Extent {
        self.0
            .as_ref()
            .map_or_else(Extent::default, |node| node.sum)
    }

    /// Its paragraphs, then `next`'s. O(log p) for p in both.
    pub fn join(self, next: Tree) -> Tree {
        match (self.0, next.0) {
            (None, tree) | (tree, None) => Tree(tree),
            (Some(mut a), Some(mut b)) => Tree(Some(if a.priority >= b.priority {
                a.right = a.right.join(Tree(Some(b)));
                a.sum_up();
                a
            } else {
                b.left = Tree(Some(a)).join(b.left);
                b.sum_up();
                b
            })),
        }
    }

    /// Its paragraphs that start before byte offset `at`, and the others.
    /// O(log p) for p of them.
    pub fn split(self, at: usize) -> (Tree, Tree) {
        let Some(mut node) = self.0 else {
            return (Tree::default(), Tree::default());
        };
        let start = node.left.sum().bytes;
        if start < at {
            let (before, after) = node.right.split(at.saturating_sub(start + node.own.bytes));
            node.right = before;
            node.sum_up();
            (Tree(Some(node)), after)
        } else {
            let (before, after) = node.left.split(at);
            node.left = after;
            node.sum_up();
            (before, Tree(Some(node)))
        }
    }

    /// Its paragraphs from the first up to whose end `past` holds of what
    /// they add up to, as it does from there on. O(log p) for p of them.
    pub fn seek(&self, past: impl Fn(&Extent) -> bool) -> Paragraphs<'_> {
        let mut found = Paragraphs(Vec::new());
        found.descend(Extent::default(), self, past);
        found
    }

    /// Changes each paragraph in order. O(p) for p of them, plus the
    /// changes and the lines of each.
    pub fn update(&mut self, change: &mut impl FnMut(&mut Paragraph)) {
        if let Some(node) = &mut self.0 {
            node.left.update(change);
            change(&mut node.paragraph);
            node.own = node.paragraph.extent();
            node.right.update(change);
            node.sum_up();
        }
    }
}

/// Paragraphs in order, each with what those before it add up to: the nodes
/// that come next, the first last, each to be followed by its right subtree.
/// O(1) a paragraph, over all of them.
pub(super) struct Paragraphs<'a>(Vec<(Extent, &'a Node)>);

impl<'a> Paragraphs<'a> {
    /// Adds the paragraphs of `tree`, which come after `before` and before
    /// those it holds, from the first up to whose end `past` holds. O(depth).
    fn descend(&mut self, mut before: Extent, tree: &'a Tree, past: impl Fn(&Extent) -> bool) {
        let mut tree = tree;
        while let Some(node) = &tree.0 {
            let start = before.then(&node.left.sum());
            let end = start.then(&node.own);
            if past(&end) {
                self.0.push((start, node));
                tree = &node.left;
            } else {
                before = end;
                tree = &node.right;
            }
        }
    }
}

impl<'a> Iterator for Paragraphs<'a> {
    type Item = (Extent, &'a Paragraph);

    fn next(&mut self) -> Option<(Extent, &'a Paragraph)> {
        let (before, node) = self.0.pop()?;
        self.descend(before.then(&node.own), &node.right, |_| true);
        Some((before, &node.paragraph))
    }
}

#[cfg(test)]
mod tests {
    use super::super::itemize::Itemizer;
    use super::*;
    use crate::shape::cache::ShapeCache;

    impl Tree {
        /// The most nodes from it down to one without children. O(p).
        fn depth(&self) -> usize {
            self.0
                .as_ref()
                .map_or(0, |node| 1 + node.left.depth().max(node.right.depth()))
        }
    }

    /// The paragraph `text`, without a style.
    fn paragraph(text: &str) -> Paragraph {
        let (cache, itemizer) = (&mut ShapeCache::new(), &mut Itemizer::default());
        Paragraph::new(cache, text, Vec::new(), None, itemizer)
    }

    #[test]
    fn paragraphs_joined_in_any_order_are_found_from_a_shallow_root() {
        // Paragraphs of 1 to 9 bytes, joined one after another, at the end
        // or at the start.
        let text = "abcdefgh\n";
        let texts: Vec<&str> = (0..2000).map(|k| &text[k * 7 % 9..]).collect();
        let bytes: usize = texts.iter().map(|text| text.len()).sum();
        let one = |text| Tree::new(vec![paragraph(text)]);
        let (mut at_end, mut at_start) = (Tree::default(), Tree::default());
        for text in &texts {
            at_end = at_end.join(one(text));
        }
        for text in texts.iter().rev() {
            at_start = one(text).join(at_start);
        }
        let paragraphs = texts.iter().map(|text| paragraph(text)).collect();
        for mut tree in [at_end, at_start, Tree::new(paragraphs)] {
            assert_eq!(tree.sum().bytes, bytes);
            // About 2 ln p ≈ 15 levels deep on the way to a paragraph; over
            // 60 anywhere has a chance below 10⁻⁹.
            assert!(tree.depth() <= 60, "{}", tree.depth());
            let mut start = 0;
            for (index, text) in texts.iter().enumerate() {
                let found = tree.seek(|end| end.bytes > start).next();
                let (before, paragraph) = found.expect("a paragraph");
                assert_eq!((before.bytes, &*paragraph.source.text), (start, *text));
                if index % 100 == 0 {
                    let (before, after) = tree.split(start);
                    assert_eq!(before.sum().bytes, start);
                    assert_eq!(after.sum().bytes, bytes - start);
                    tree = before.join(after);
                }
                start += text.len();
            }
            let all = tree
                .seek(|_| true)
                .map(|(_, paragraph)| &*paragraph.source.text);
            assert!(all.eq(texts.iter().copied()));
        }
    }
}
