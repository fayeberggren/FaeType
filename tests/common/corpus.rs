//! The font files that suites walk, and the sharing of work among the CPUs.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Appends the font files under `dir` to `out`, sorted, WOFF and WOFF2
/// builds left out as the TTFs' copies. O(f log f) for f files.
pub fn font_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            font_files(&path, out);
        } else if path.extension().is_some_and(|extension| {
            ["ttf", "otf", "ttc", "otc"].contains(&extension.to_string_lossy().as_ref())
        }) {
            out.push(path);
        }
    }
}

/// `work`'s result for each of `items`, in their order, each CPU taking the
/// next item when it has finished one. O(n log n) beside the n items' work.
pub fn share<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = Mutex::new(items.iter().enumerate());
    let take = || next.lock().unwrap().next();
    let done = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            scope.spawn(|| {
                while let Some((index, item)) = take() {
                    let result = work(item);
                    done.lock().unwrap().push((index, result));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(index, _)| *index);
    done.into_iter().map(|(_, result)| result).collect()
}
