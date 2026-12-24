#!/bin/sh
# Fetches the test data that tools/fetch-data.lock pins into target/data/,
# then writes the data derived from it: gzip streams of the fetched files at
# every level into target/data/gzip/, libjpeg-turbo's decoding of every
# fetched JPEG into target/data/djpeg/, the system HarfBuzz library's
# outlines of the HarfBuzz test fonts and tests/fonts/ into
# target/data/outlines/, its reading of the HarfBuzz test fonts' BASE
# tables into target/data/baselines/, fontTools' reading of the HarfBuzz
# bitmap fonts' strikes into target/data/bitmaps/, HarfBuzz's instances of
# the variable COLRv1 test font into target/data/colr-instances/, and
# fontTools' reading of the MATH fonts' tables into target/data/math/.
# Rerunning fetches only what is missing or pinned differently, and
# rewrites the derived data only then, or, for the data HarfBuzz writes,
# when the system library's version, the tool that writes it, or, for the
# outlines, a file in tests/fonts/ changes.
#
# Usage: tools/fetch-data.sh [name...]    with names, fetches only those
# inputs.
#
# Needs git, curl, tar, libarchive's bsdtar, gzip, libjpeg-turbo's djpeg,
# LuaJIT, HarfBuzz 14.2 or later with its subset and raster libraries, and
# Python 3, which runs fontTools for the bitmap and MATH references only;
# FæType needs none of them.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
data="$root/target/data"
lock="$root/tools/fetch-data.lock"
names=" $* "
changed=0

# The SHA-256 of file $1, or of standard input for -, in hex.
sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

# Clones repository $2 at commit $3 into target/data/$1/, shallowly, and
# when paths (gitignore patterns) follow, checks out only those, fetching
# only their files.
fetch_git() {
    name=$1
    dir="$data/$1"
    url=$2
    commit=$3
    shift 3
    if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$commit" ]; then
        # The lock may list other paths at the same commit.
        if [ $# -gt 0 ]; then
            git -C "$dir" sparse-checkout set --no-cone "$@"
        fi
        return
    fi
    echo "fetching $name at $commit"
    rm -rf "$dir"
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$url"
    if [ $# -gt 0 ]; then
        git -C "$dir" config extensions.partialClone origin
        git -C "$dir" sparse-checkout set --no-cone "$@"
        git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$commit"
    else
        git -C "$dir" fetch -q --depth 1 origin "$commit"
    fi
    git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
    changed=1
}

# Downloads $2 into target/data/$1/, at path $4 or under the URL's name,
# checks it against SHA-256 $3, and unpacks it there when it is a
# gzip-compressed tar archive or a zip archive, into a directory cleared of
# an earlier fetch; a zip archive naming a member by an absolute path or
# through "..", or holding a link, is refused. The download takes its final
# name last, so its presence marks a complete fetch.
fetch_file() {
    dir="$data/$1"
    file="$dir/${4:-$(basename "$2")}"
    if [ -f "$file" ] && [ "$(sha256 "$file")" = "$3" ]; then
        return
    fi
    echo "fetching $1/${file#"$dir"/}"
    case "$file" in
        *.tgz | *.tar.gz | *.zip) rm -rf "$dir" ;;
    esac
    mkdir -p "$(dirname "$file")"
    # Mendeley Data refuses curl under its own name.
    curl -fsSL -A fetch-data.sh -o "$file.part" "$2"
    actual=$(sha256 "$file.part")
    if [ "$actual" != "$3" ]; then
        rm -f "$file.part"
        echo "$1: $2 has SHA-256 $actual, not $3" >&2
        exit 1
    fi
    case "$file" in
        *.tgz | *.tar.gz) tar -xzf "$file.part" -C "$dir" ;;
        *.zip)
            # bsdtar lists names with backslashes as slashes and drive
            # letters kept; without -P it also refuses such names itself.
            if bsdtar -tf "$file.part" \
                | grep -Eq '^([A-Za-z]:)?/|(^|/|^[A-Za-z]:)\.\.(/|$)' \
                || bsdtar -tvf "$file.part" | grep -q '^[lh]'; then
                rm -f "$file.part"
                echo "$1: $2 holds a link or names a member outside its directory" >&2
                exit 1
            fi
            bsdtar -xf "$file.part" -C "$dir"
            ;;
    esac
    mv "$file.part" "$file"
    changed=1
}

mkdir -p "$data"
grep -v '^#' "$lock" | while read -r name kind pin source paths; do
    [ -n "$name" ] || continue
    case "$names" in
        "  " | *" $name "*) ;;
        *) continue ;;
    esac
    changed=0
    # The paths are split into words on purpose, and not globbed.
    set -f
    # shellcheck disable=SC2086
    case "$kind" in
        git) fetch_git "$name" "$source" "$pin" $paths ;;
        file) fetch_file "$name" "$source" "$pin" $paths ;;
        *) echo "$lock: $name has unknown kind $kind" >&2; exit 1 ;;
    esac
    set +f
    # The loop runs in a subshell, so each fetch is reported through a file.
    if [ "$changed" = 1 ]; then : > "$data/.changed-$name"; fi
done
# A derived set is rewritten when an input it reads was fetched.
for input in brotli libjpeg-turbo pngsuite; do
    if [ -f "$data/.changed-$input" ]; then rm -f "$data/gzip/.done"; fi
done
for input in libjpeg-turbo jpeg-decoder; do
    if [ -f "$data/.changed-$input" ]; then rm -f "$data/djpeg/.done"; fi
done
if [ -f "$data/.changed-harfbuzz" ]; then rm -f "$data/outlines/.done" "$data/baselines/.done"; fi
for input in harfbuzz fonttools; do
    if [ -f "$data/.changed-$input" ]; then rm -f "$data/bitmaps/.done"; fi
done
if [ -f "$data/.changed-color-fonts" ]; then rm -f "$data/colr-instances/.done"; fi
for input in stix-two lm-math harfbuzz fonttools; do
    if [ -f "$data/.changed-$input" ]; then rm -f "$data/math/.done"; fi
done
rm -f "$data"/.changed-*

# The files the gzip streams compress: the Brotli corpus's uncompressed
# files, libjpeg-turbo's test images, and PngSuite.
gzip_sources() {
    find "$data/brotli/tests/testdata" -type f ! -name '*.compressed*'
    find "$data/libjpeg-turbo/testimages" -type f
    find "$data/pngsuite" -type f -name '*.png'
}

# Each derived set waits until the inputs it reads are fetched.
if [ ! -f "$data/gzip/.done" ] && [ -d "$data/brotli" ] && [ -d "$data/libjpeg-turbo" ] \
    && [ -d "$data/pngsuite" ]; then
    echo "writing gzip streams"
    rm -rf "$data/gzip"
    gzip_sources | while read -r source; do
        relative=${source#"$data"/}
        mkdir -p "$data/gzip/$(dirname "$relative")"
        for level in 1 2 3 4 5 6 7 8 9; do
            gzip -c "-$level" "$source" > "$data/gzip/$relative.$level.gz"
        done
    done
    : > "$data/gzip/.done"
fi

# djpeg's output for every fetched JPEG, with the accurate integer IDCT and
# its default upsampling. djpeg exits with status 2 after warnings, its
# output written; a file it rejects gets no reference.
if [ ! -f "$data/djpeg/.done" ] && [ -d "$data/libjpeg-turbo" ] && [ -d "$data/jpeg-decoder" ]; then
    # IJG libjpeg's djpeg upsamples differently, so the references need
    # libjpeg-turbo's.
    if ! djpeg -version 2>&1 | grep -q libjpeg-turbo; then
        echo "the JPEG references need libjpeg-turbo's djpeg" >&2
        exit 1
    fi
    echo "writing djpeg references"
    rm -rf "$data/djpeg"
    find "$data/libjpeg-turbo/testimages" "$data/jpeg-decoder/tests/reftest/images" \
        -type f -name '*.jpg' | while read -r source; do
        relative=${source#"$data"/}
        output="$data/djpeg/$relative.pnm"
        mkdir -p "$(dirname "$output")"
        status=0
        djpeg -dct int -pnm -outfile "$output" "$source" 2>/dev/null || status=$?
        if [ "$status" != 0 ] && [ "$status" != 2 ]; then
            rm -f "$output"
        fi
    done
    : > "$data/djpeg/.done"
fi

# The SHA-256 of the names and contents of the files directly in
# directory $1, dotfiles included, as the outline tool lists them. O(n log
# n + b) for n files of b bytes.
directory_sha256() {
    ls -A "$1" | while IFS= read -r name; do
        if [ -f "$1/$name" ]; then printf '%s %s\n' "$(sha256 "$1/$name")" "$name"; fi
    done | LC_ALL=C sort | sha256 -
}

# The system HarfBuzz library's version, read through LuaJIT's FFI, or
# empty without either. Each set HarfBuzz writes records it, its tool's
# SHA-256, and that of the inputs it reads from outside target/data/, in
# its .done marker.
harfbuzz=$(luajit -e '
local ffi = require("ffi")
ffi.cdef("const char *hb_version_string(void);")
local found, hb = pcall(ffi.load, "harfbuzz")
if not found then hb = ffi.load("libharfbuzz.so.0") end
io.write(ffi.string(hb.hb_version_string()))' 2>/dev/null) || harfbuzz=

# Whether derived set $1, which HarfBuzz writes with tool $2 from inputs
# outside target/data/ of SHA-256 $3, if any, is absent or was written by
# another version than the system's, another tool, or from other such
# inputs, the stamp a rewrite records taken into $writing before the tool
# runs.
# Without LuaJIT and HarfBuzz to tell, a set HarfBuzz wrote is kept with a
# warning, and any other is an error.
harfbuzz_stale() {
    stamp=$(cat "$data/$1/.done" 2>/dev/null) || stamp=
    if [ -n "$harfbuzz" ]; then
        writing="harfbuzz $harfbuzz $(sha256 "$2")${3:+ $3}"
        [ "$stamp" != "$writing" ]
        return
    fi
    case "$stamp" in
        "harfbuzz "*)
            echo "keeping $1, written by $stamp: LuaJIT or the HarfBuzz library is missing" >&2
            return 1
            ;;
    esac
    echo "the $1 references need LuaJIT and the HarfBuzz library" >&2
    exit 1
}

# Puts derived set $1, written into $1.part, in place, stamped with
# $writing, the HarfBuzz version, the tool's SHA-256, and its other
# inputs'; a write that fails leaves the earlier set.
harfbuzz_done() {
    echo "$writing" > "$data/$1.part/.done"
    rm -rf "${data:?}/$1"
    mv "$data/$1.part" "$data/$1"
}

# HarfBuzz's outlines of every HarfBuzz test font and tests/fonts/ font, at
# the default location, the named instances, and the axis extremes, which
# tests/outlines.rs compares FæType's decoding with.
tool="$root/tools/outline-reference.lua"
if [ -d "$data/harfbuzz" ] \
    && harfbuzz_stale outlines "$tool" "$(directory_sha256 "$root/tests/fonts")"; then
    echo "writing reference outlines with HarfBuzz $harfbuzz"
    rm -rf "$data/outlines.part"
    luajit "$tool" "$data/outlines.part" \
        "harfbuzz=$data/harfbuzz/test/api/fonts" "bundled=$root/tests/fonts"
    harfbuzz_done outlines
fi

# HarfBuzz's reading of the BASE table of every HarfBuzz API test font,
# in-house shaping font, and text-rendering-tests font that has one, at the
# default location, the named instances, and the axis extremes, which
# tests/baselines.rs compares FæType's reading with.
tool="$root/tools/base-reference.lua"
if [ -d "$data/harfbuzz" ] && harfbuzz_stale baselines "$tool"; then
    echo "writing reference baselines with HarfBuzz $harfbuzz"
    rm -rf "$data/baselines.part"
    fonts="$data/harfbuzz/test"
    luajit "$tool" "$data/baselines.part" "api=$fonts/api/fonts" \
        "in-house=$fonts/shape/data/in-house/fonts" \
        "text-rendering-tests=$fonts/shape/data/text-rendering-tests/fonts"
    harfbuzz_done baselines
fi

# fontTools' records of every CBDT and sbix strike of the HarfBuzz API test
# fonts and in-house shaping fonts, which tests/bitmaps.rs compares FæType's
# reading and drawing with.
if [ ! -f "$data/bitmaps/.done" ] && [ -d "$data/harfbuzz" ] && [ -d "$data/fonttools" ]; then
    echo "writing reference bitmaps"
    rm -rf "$data/bitmaps"
    python3 -I "$root/tools/bitmap-reference.py" "$data/fonttools/Lib" "$data/bitmaps" \
        "harfbuzz=$data/harfbuzz/test/api/fonts" \
        "shape=$data/harfbuzz/test/shape/data/in-house/fonts"
    : > "$data/bitmaps/.done"
fi

# HarfBuzz's static instances of the variable COLRv1 test font at each
# axis's extremes, which tests/color.rs compares FæType's variable paints
# with.
tool="$root/tools/colr-instances.lua"
if [ -d "$data/color-fonts" ] && harfbuzz_stale colr-instances "$tool"; then
    echo "writing COLR instances with HarfBuzz $harfbuzz"
    rm -rf "$data/colr-instances.part"
    luajit "$tool" "$data/color-fonts/fonts/test_glyphs-glyf_colr_1_variable.ttf" \
        "$data/colr-instances.part"
    harfbuzz_done colr-instances
fi

# fontTools' reading of the MATH tables of STIX Two Math, Latin Modern
# Math, and HarfBuzz's MATH test fonts, the variable one at its instances,
# which tests/math.rs compares FæType's reading and stretching with.
if [ ! -f "$data/math/.done" ] && [ -d "$data/stix-two" ] && [ -d "$data/lm-math" ] \
    && [ -d "$data/harfbuzz" ] && [ -d "$data/fonttools" ]; then
    echo "writing MATH references"
    rm -rf "$data/math"
    fonts="$data/harfbuzz/test/api/fonts"
    python3 -I "$root/tools/math-reference.py" "$data/fonttools/Lib" "$data/math" \
        "stix-two=$data/stix-two/fonts/static_otf/STIXTwoMath-Regular.otf" \
        "lm-math=$data/lm-math/latinmodern-math-1959/otf/latinmodern-math.otf" \
        "harfbuzz=$fonts/math-variations.ttf" "harfbuzz=$fonts/MathTestFontFull.otf" \
        "harfbuzz=$fonts/MathTestFontEmpty.otf" "harfbuzz=$fonts/MathTestFontPartial1.otf" \
        "harfbuzz=$fonts/MathTestFontPartial2.otf" "harfbuzz=$fonts/MathTestFontPartial3.otf" \
        "harfbuzz=$fonts/MathTestFontPartial4.otf"
    : > "$data/math/.done"
fi
