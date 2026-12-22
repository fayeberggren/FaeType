//! A binary search tree for the [sweep](super), which knows the order of
//! its nodes: the tree only balances them.
//!
//! It is a relaxed AVL tree, which insertions balance and removals leave
//! alone (Sen, Tarjan, and Kim, *Deletion Without Rebalancing in Binary
//! Search Trees*, 2016, <https://doi.org/10.1145/2903142>). Each node has
//! a rank, greater than its children's, where a missing child's is −1. The
//! greatest rank grows in insertions alone, and reaches r only once φʳ or
//! more were made, φ = (1 + √5) / 2: so whatever order an outline asks
//! for, after i insertions the tree is at most 1 + log_φ i nodes high.

/// No node: what stands wherever a node lacks a child, and above the root,
/// its left child.
pub const NONE: u32 = 0;

/// The sides of a node or a chain, as indices.
pub const LEFT: usize = 0;
pub const RIGHT: usize = 1;

#[derive(Default)]
pub struct Tree {
    nodes: Vec<Node>,
}

#[derive(Clone, Copy)]
struct Node {
    parent: u32,
    child: [u32; 2],
    rank: i32,
}

impl Tree {
    /// An empty tree for nodes numbered from 1 up to below `nodes`. O(n)
    /// for n of them.
    pub fn new(nodes: usize) -> Tree {
        let node = Node {
            parent: NONE,
            child: [NONE; 2],
            rank: 0,
        };
        let mut nodes = vec![node; nodes];
        nodes[NONE as usize].rank = -1;
        Tree { nodes }
    }

    /// The tree's root, [`NONE`] when it is empty. O(1).
    pub fn root(&self) -> u32 {
        self.child(NONE, LEFT)
    }

    /// The child on `side` of `node`. O(1).
    #[inline(always)]
    pub fn child(&self, node: u32, side: usize) -> u32 {
        self.nodes[node as usize].child[side]
    }

    /// Hangs `node`, not yet in the tree, on `side` of `parent`, which has
    /// no child there; the steps that balance the tree take. O(log i)
    /// after i insertions, O(1) amortised.
    pub fn insert(&mut self, mut node: u32, parent: u32, side: usize) -> u64 {
        self.hang(parent, side, node);
        let mut steps = 0;
        // The rank of `node` has just grown, perhaps to its parent's.
        loop {
            let Node { parent, rank, .. } = self.nodes[node as usize];
            if parent == NONE || self.rank(parent) > rank {
                return steps;
            }
            steps += 1;
            let side = self.side(parent, node);
            if self.rank(self.child(parent, 1 - side)) == rank - 1 {
                self.nodes[parent as usize].rank += 1;
                node = parent;
                continue;
            }
            self.nodes[parent as usize].rank -= 1;
            let inner = self.child(node, 1 - side);
            if self.rank(inner) == rank - 1 {
                self.nodes[inner as usize].rank += 1;
                self.nodes[node as usize].rank -= 1;
                self.rotate(inner);
                self.rotate(inner);
            } else {
                self.rotate(node);
            }
            return steps;
        }
    }

    /// Takes out `node`, before `next` in the order. When it has two
    /// children, `next` lies below it, without a left child, and takes its
    /// place. O(1).
    pub fn remove(&mut self, node: u32, next: u32) {
        let [left, right] = self.nodes[node as usize].child;
        if left == NONE || right == NONE {
            self.replace(node, left.max(right));
            return;
        }
        self.replace(next, self.child(next, RIGHT));
        self.nodes[next as usize].rank = self.rank(node);
        self.replace(node, next);
        self.hang(next, LEFT, left);
        self.hang(next, RIGHT, self.child(node, RIGHT));
    }

    /// Hangs `other` where `node` hangs. O(1).
    fn replace(&mut self, node: u32, other: u32) {
        let parent = self.nodes[node as usize].parent;
        self.hang(parent, self.side(parent, node), other);
    }

    /// Turns `node` and its parent over: the parent becomes its child, and
    /// takes the child that lay between them. O(1).
    fn rotate(&mut self, node: u32) {
        let parent = self.nodes[node as usize].parent;
        let side = self.side(parent, node);
        let between = self.child(node, 1 - side);
        self.replace(parent, node);
        self.hang(parent, side, between);
        self.hang(node, 1 - side, parent);
    }

    /// Hangs `child` on `side` of `parent`. O(1).
    fn hang(&mut self, parent: u32, side: usize, child: u32) {
        self.nodes[parent as usize].child[side] = child;
        self.nodes[child as usize].parent = parent;
    }

    /// The side of `parent` its child `node` hangs on. O(1).
    fn side(&self, parent: u32, node: u32) -> usize {
        usize::from(self.child(parent, RIGHT) == node)
    }

    /// The rank of `node`. O(1).
    fn rank(&self, node: u32) -> i32 {
        self.nodes[node as usize].rank
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Appends the nodes under `node` to `order`, from left to right,
    /// checking each one's parent and rank: the nodes on the longest way
    /// down. O(n) for n nodes.
    fn walk(tree: &Tree, node: u32, order: &mut Vec<u32>) -> usize {
        if node == NONE {
            return 0;
        }
        for side in [LEFT, RIGHT] {
            let child = tree.child(node, side);
            assert!(tree.rank(child) < tree.rank(node));
            assert!(child == NONE || tree.nodes[child as usize].parent == node);
        }
        let left = walk(tree, tree.child(node, LEFT), order);
        order.push(node);
        let right = walk(tree, tree.child(node, RIGHT), order);
        1 + left.max(right)
    }

    /// Inserts `count` nodes, each at the place that `place` chooses among
    /// those there, given how many they are, and after each removes the
    /// nodes whose place `leave` names, given their count too. Every
    /// sixteenth time it checks the whole tree against a plain list of the
    /// nodes in order, its height against the bound its insertions set, and
    /// the steps they took. The greatest height. O(n²) for n nodes.
    fn drive(
        count: usize,
        mut place: impl FnMut(usize) -> usize,
        mut leave: impl FnMut(usize) -> Option<usize>,
    ) -> usize {
        let mut tree = Tree::new(count + 1);
        let mut order: Vec<u32> = Vec::new();
        let (mut highest, mut steps) = (0, 0);
        for inserted in 1..=count {
            let at = place(order.len());
            let left = at.checked_sub(1).map_or(NONE, |left| order[left]);
            let right = order.get(at).copied().unwrap_or(NONE);
            // Of two nodes side by side one lies below the other, and so
            // lacks the child between them.
            let (parent, side) = if left != NONE && tree.child(left, RIGHT) == NONE {
                (left, RIGHT)
            } else {
                (right, LEFT)
            };
            steps += tree.insert(inserted as u32, parent, side);
            order.insert(at, inserted as u32);
            while let Some(at) = leave(order.len()) {
                tree.remove(order[at], order.get(at + 1).copied().unwrap_or(NONE));
                order.remove(at);
            }
            if inserted % 16 != 0 && inserted != count {
                continue;
            }
            let mut seen = Vec::new();
            let height = walk(&tree, tree.root(), &mut seen);
            assert_eq!(seen, order);
            let golden = (1.0 + 5f64.sqrt()) / 2.0;
            assert!(height as f64 <= 1.0 + (inserted as f64).log(golden));
            assert!(steps <= 4 * inserted as u64, "{steps} of {inserted}");
            highest = highest.max(height);
        }
        highest
    }

    #[test]
    fn stays_low_and_in_order_wherever_nodes_come_and_go() {
        let never = |_| None;
        // Every node at the left end, at the right end, in the middle, and
        // at either end in turn: 2.048 nodes, which no tree holds in fewer
        // than 12 levels.
        let mut turn = 0;
        let mut ends = |count| {
            turn += 1;
            if turn % 2 == 0 { 0 } else { count }
        };
        let heights = [
            drive(2048, |_| 0, never),
            drive(2048, |count| count, never),
            drive(2048, |count| count / 2, never),
            drive(2048, &mut ends, never),
        ];
        assert_eq!(heights, [12, 12, 14, 12]);
        // Coming at the right end and leaving at the left, 32 nodes there
        // between: no removal balances the tree, and it still stays as low
        // as 33 nodes allow.
        let first = |count| (count > 32).then_some(0);
        assert_eq!(drive(8192, |count| count, first), 6);
        // Leaving inside instead, right of the first node and left of the
        // last.
        let second = |count| (count > 32).then_some(1);
        assert_eq!(drive(8192, |count| count, second), 6);
        let last = |count: usize| (count > 32).then(|| count - 2);
        assert_eq!(drive(8192, |_| 0, last), 6);
        // Anywhere, with some leaving after each that comes, of up to 512.
        let state = std::cell::Cell::new(0x9e37_79b9_7f4a_7c15u64);
        let random = |bound: usize| {
            let mut x = state.get();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state.set(x);
            (x % bound as u64) as usize
        };
        let any =
            |count: usize| (count > 512 || count > 0 && random(2) == 0).then(|| random(count));
        drive(40_000, |count| random(count + 1), any);
    }
}
