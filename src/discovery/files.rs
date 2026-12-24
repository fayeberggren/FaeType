//! The font files a collection opens (`docs/design.md`, Discovery, Reading font
//! files): each once, its faces and their instances shared by everything that
//! asks for them.

use std::collections::{HashMap, HashSet};
use std::fs::Metadata;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use super::record::{FaceRecord, MAX_FILE};
use super::{package_managed, scan, store};
use crate::face::{Face, FaceInstance};
use crate::lookup::Seed;
use crate::map;
use crate::outline::Setting;

/// The most instances of a face kept to be shared; past them all are dropped,
/// as a weight that moves makes one for each step.
const INSTANCES: usize = 16;

/// A file's bytes, shared by the faces loaded from it.
type Shared = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// A font file as an index or a look knows it.
pub(super) struct FontFile {
    pub path: PathBuf,
    pub size: u64,
    pub mtime: i64,
    /// Whether it may be mapped, where it is an installed one.
    map: bool,
    opened: Mutex<Vec<Opened>>,
}

/// A face asked for, by its index in the file.
struct Opened {
    index: u32,
    /// `None` when it does not load.
    face: Option<Arc<Face>>,
    instances: Vec<(Vec<Setting>, FaceInstance)>,
}

/// Whether `meta` is of a file of `size` and `mtime`: a regular one, whatever its
/// status-change time, which a new hard link to the file moves too, as each
/// deployment of OSTree makes. O(1).
fn is(meta: &Metadata, size: u64, mtime: i64) -> bool {
    meta.is_file() && meta.len() == size && scan::mtime(meta) == mtime
}

/// Whether the file at `path` is still one of `size` and `mtime`. O(path length).
pub(super) fn holds(path: &Path, size: u64, mtime: i64) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| is(&meta, size, mtime))
}

impl FontFile {
    /// The file's bytes, mapped if it lies under `/usr/share` and may be, and
    /// read whole otherwise. O(file bytes) when read.
    fn read(&self) -> Option<Shared> {
        if self.size > MAX_FILE {
            return None;
        }
        let (file, meta) = store::open(&self.path).ok()?;
        if !is(&meta, self.size, self.mtime) {
            return None;
        }
        let bytes: Shared = if self.map && package_managed(&self.path) {
            Arc::new(map::Mapping::open(&file).ok()?)
        } else {
            let mut bytes = Vec::with_capacity(self.size as usize + 1);
            file.take(self.size + 1).read_to_end(&mut bytes).ok()?;
            Arc::new(bytes)
        };
        ((*bytes).as_ref().len() as u64 == self.size).then_some(bytes)
    }

    /// What `take` takes of the face `index`, parsed on first use from the
    /// file's bytes, which the faces of the file share. It has none when the file
    /// cannot be read or has changed, or the face does not parse, the failure
    /// logged once. One at a time, so that no two threads read the file. O(file
    /// bytes + as for [`Face::parse`]) once, else O(f) for the f faces opened.
    fn with<T>(&self, index: u32, take: impl FnOnce(&mut Opened) -> T) -> T {
        let mut opened = self.opened.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = opened.iter().position(|face| face.index == index) {
            return take(&mut opened[at]);
        }
        let mut faces = opened.iter().filter_map(|opened| opened.face.as_ref());
        let held = faces.find_map(|face| face.shared());
        let bytes = held.or_else(|| self.read()).ok_or("unreadable or changed");
        let parse = |bytes| {
            let face = Face::parse_shared(bytes, index).ok();
            face.filter(Face::can_draw).ok_or("does not parse")
        };
        let face = bytes.and_then(parse);
        let log = |reason: &&str| {
            let path = self.path.display();
            crate::log::line(format_args!("face {index} of {path} {reason}"));
        };
        opened.push(Opened {
            index,
            face: face.inspect_err(log).ok().map(Arc::new),
            instances: Vec::new(),
        });
        take(opened.last_mut().expect("just added"))
    }

    /// The face `index`; `None` when it does not load. O(1) once it was asked
    /// for.
    pub fn face(&self, index: u32) -> Option<Arc<Face>> {
        self.with(index, |opened| opened.face.clone())
    }

    /// Lets go of the faces that nothing uses. O(f) for the f faces opened.
    pub fn rest(&self) {
        let mut opened = self.opened.lock().unwrap_or_else(PoisonError::into_inner);
        let used = |face: &Arc<Face>| Arc::strong_count(face) > 1;
        opened.retain(|opened| opened.face.as_ref().is_none_or(used));
    }

    /// The face `index` at `settings`; `None` when it does not load. O(as for
    /// [`FaceInstance::new`]) once.
    pub fn instance(&self, index: u32, settings: &[Setting]) -> Option<FaceInstance> {
        self.with(index, |opened| {
            let face = opened.face.as_ref()?;
            let instances = &mut opened.instances;
            if let Some((_, instance)) = instances.iter().find(|(own, _)| own == settings) {
                return Some(instance.clone());
            }
            if instances.len() == INSTANCES {
                instances.clear();
            }
            let instance = FaceInstance::new(face.clone(), settings);
            instances.push((settings.to_vec(), instance.clone()));
            Some(instance)
        })
    }
}

/// The files of a collection, by path.
pub(super) struct Files {
    /// Whether installed ones may be mapped.
    map: bool,
    files: Mutex<HashMap<Vec<u8>, Arc<FontFile>, Seed>>,
}

impl Files {
    pub fn new(map: bool) -> Files {
        let files = Mutex::default();
        Files { map, files }
    }

    /// The file at `path` of `size` and `mtime`. O(path length) expected.
    pub fn get(&self, path: &Path, size: u64, mtime: i64) -> Arc<FontFile> {
        let mut files = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        let key = path.as_os_str().as_bytes();
        let known = files.get(key);
        if let Some(file) = known.filter(|file| (file.size, file.mtime) == (size, mtime)) {
            return file.clone();
        }
        let file = Arc::new(FontFile {
            path: path.to_owned(),
            size,
            mtime,
            map: self.map,
            opened: Mutex::default(),
        });
        files.insert(key.to_owned(), file.clone());
        file
    }

    /// The file of `face`. O(path length) expected.
    pub fn of(&self, face: &FaceRecord) -> Arc<FontFile> {
        self.get(face.path(), face.size, face.mtime)
    }

    /// Those of `old` that `new` has unchanged, as a rescan reuses their
    /// records. O(k + f + l) expected for the k files here, the f of both
    /// indexes, and the l bytes of the paths of those that have the size of one
    /// here.
    pub fn carried(&self, old: &scan::Index, new: &scan::Index) -> Files {
        let files = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        // Few are ever opened, so most need no look-up by path.
        let sizes: HashSet<u64, Seed> = files.values().map(|file| file.size).collect();
        let opened = |file: &&scan::FileEntry| sizes.contains(&file.size);
        let before = old.files.iter().filter(opened);
        let before: HashSet<_, Seed> = before.map(|file| Arc::as_ptr(&file.records)).collect();
        let same = new.files.iter().filter(opened);
        let same = same.filter(|file| before.contains(&Arc::as_ptr(&file.records)));
        let same = same.filter_map(|file| {
            let (path, kept) = files.get_key_value(file.path().as_os_str().as_bytes())?;
            ((kept.size, kept.mtime) == (file.size, file.mtime))
                .then(|| (path.clone(), kept.clone()))
        });
        Files {
            map: self.map,
            files: Mutex::new(same.collect()),
        }
    }
}
