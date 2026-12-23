#!/bin/sh
# Shows what a change of FæType's pixels changed: draws the corpus of
# tests/golden/ with an earlier revision and with the working tree, and
# prints which glyphs differ, by how many pixels, and by how much.
#
# Usage: tools/golden-compare.sh [revision]    without one, the last commit
# that recorded tests/data/golden.txt.
#
# The revision needs a tests/golden/ that draws the same corpus at the same
# sizes. Its checkout, build, and drawings stay in target/golden/ until the
# script ends. Needs git and cargo.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/target/golden"
cd "$root"
revision=${1:-$(git log -1 --format=%H -- tests/data/golden.txt)}
if [ -z "$revision" ]; then
    echo "golden-compare: no commit records tests/data/golden.txt" >&2
    exit 1
fi

clean() {
    git worktree remove --force "$work/tree" 2>/dev/null || true
    rm -rf "$work"
}
trap clean EXIT
trap 'exit 1' INT TERM
clean
mkdir -p "$work"
git worktree add --quiet --detach "$work/tree" "$revision"
mkdir "$work/tree/target"
ln -s "$root/target/data" "$work/tree/target/data"
(cd "$work/tree" && CARGO_TARGET_DIR="$work/build" \
    cargo test --release --quiet --test golden -- keep "$work/drawings")
cargo test --release --quiet --test golden -- against "$work/drawings"
