//! Regenerating the generated tables from the pinned data gives the
//! committed files byte for byte, so generation is deterministic and the
//! tables are current. Without every `ucd`, `icu`, `harfbuzz`,
//! `ms-font-tools`, and `languages` input `tools/fetch-data.lock` pins, which
//! `tools/fetch-data.sh ucd icu harfbuzz ms-font-tools languages` fetches, the
//! suite prints "not run" and passes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// The paths under the workspace root of the lock's `ucd`, `icu`,
/// `harfbuzz`, `ms-font-tools`, and `languages` inputs: a file's path, given
/// or its URL's name, and a repository's checked-out paths. O(lock length).
fn inputs(root: &Path) -> Vec<PathBuf> {
    let lock = fs::read_to_string(root.join("tools/fetch-data.lock")).expect("reading the lock");
    let mut paths = Vec::new();
    for line in lock.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let &[
            name @ ("ucd" | "icu" | "harfbuzz" | "ms-font-tools" | "languages"),
            kind,
            _pin,
            source,
            ref rest @ ..,
        ] = fields.as_slice()
        else {
            continue;
        };
        let dir = root.join("target/data").join(name);
        match kind {
            "file" => {
                let name = rest
                    .first()
                    .copied()
                    .unwrap_or_else(|| source.rsplit('/').next().unwrap_or(""));
                paths.push(dir.join(name));
            }
            _ => paths.extend(rest.iter().map(|path| dir.join(path.trim_matches('/')))),
        }
    }
    paths
}

/// O(lock length + the generator's run).
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if let Some(missing) = inputs(&root).into_iter().find(|path| !path.exists()) {
        let shown = missing
            .strip_prefix(&root)
            .unwrap_or(&missing)
            .display()
            .to_string();
        println!(
            "regenerate: not run: {shown} is missing (tools/fetch-data.sh ucd icu harfbuzz ms-font-tools languages fetches it)"
        );
        return ExitCode::SUCCESS;
    }
    let status = Command::new(env!("CARGO_BIN_EXE_ucd-gen"))
        .arg("--check")
        .status()
        .expect("running ucd-gen");
    if status.success() {
        println!("regenerate: the committed tables match the pinned data");
        ExitCode::SUCCESS
    } else {
        println!("regenerate: FAILED, ucd-gen --check found differences");
        ExitCode::FAILURE
    }
}
