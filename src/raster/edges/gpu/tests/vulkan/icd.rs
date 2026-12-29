//! Vulkan drivers (ICDs) loaded directly through their manifests, without
//! the Khronos loader, so no implicit layer (a desktop's overlay or device
//! selection layer) runs inside the device tests: the manifests in the
//! system directories the loader searches, each driver's library opened
//! with `dlopen`, and the loader–driver interface negotiated
//! (`vk_icdNegotiateLoaderICDInterfaceVersion`) before
//! `vk_icdGetInstanceProcAddr` is called, as the Khronos loader–driver
//! interface (`LoaderDriverInterface.md`) requires. In validated CPU mode
//! alone, [`load_loader`] opens `libvulkan.so.1` after the caller restricts
//! the loader to `lvp_icd*.json` manifests and disables implicit layers.
//!
//! The standard library has no dynamic loading, so this module declares
//! the C library's `dlopen`, `dlsym`, and `dlerror`.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use super::functions::GetInstanceProcAddr;
use super::types::{ResultCode, SUCCESS};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

/// `RTLD_NOW`, and `RTLD_LOCAL`, which is 0, from glibc's `<dlfcn.h>`.
const RTLD_NOW: c_int = 2;

/// The system directories, of those the Khronos loader searches for
/// driver manifests on Linux, that driver packages install into, in the
/// loader's order; the per-user and `XDG_CONFIG_DIRS` ones are left out.
const MANIFEST_DIRECTORIES: [&str; 3] = [
    "/etc/vulkan/icd.d",
    "/usr/local/share/vulkan/icd.d",
    "/usr/share/vulkan/icd.d",
];

/// The loader–driver interface versions accepted: 5, from which a driver
/// takes any `apiVersion`, to 7, the latest.
const INTERFACE_VERSIONS: std::ops::RangeInclusive<u32> = 5..=7;

/// A driver whose library is loaded and whose interface is negotiated. Its
/// library is never unloaded, so its commands stay valid for the process.
pub struct Driver {
    pub manifest: PathBuf,
    pub get_instance_proc_addr: GetInstanceProcAddr,
}

/// The manifests of the search directories, each directory's `*.json`
/// files in byte order of their names. O(m log m) for m files.
pub fn manifests() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for directory in MANIFEST_DIRECTORIES {
        let Ok(entries) = std::fs::read_dir(directory) else {
            continue;
        };
        let mut names: Vec<PathBuf> = entries
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "json")
            })
            .collect();
        names.sort_by(|a, b| a.as_os_str().as_bytes().cmp(b.as_os_str().as_bytes()));
        found.extend(names);
    }
    found
}

/// Whether `path` names a Mesa lavapipe software-driver manifest
/// (`lvp_icd*.json`). O(n) for the name's n bytes.
fn is_cpu_manifest(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("lvp_icd") && name.ends_with(".json"))
}

/// The software-driver manifests (`lvp_icd*.json`) of the search
/// directories, in byte order of their names. O(m log m) for m files.
pub fn cpu_manifests() -> Vec<PathBuf> {
    manifests()
        .into_iter()
        .filter(|path| is_cpu_manifest(path))
        .collect()
}

/// Loads the Khronos loader (`libvulkan.so.1`) for validated CPU mode.
/// Callers must restrict `VK_DRIVER_FILES` to software manifests and
/// disable implicit layers before calling this.
pub fn load_loader() -> Result<Driver, String> {
    // SAFETY: `libvulkan.so.1` is the system Vulkan loader, loaded only in
    // `FAETYPE_TEST_GPU=cpu` validation mode with `VK_DRIVER_FILES`
    // restricted to software ICDs.
    let handle = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), RTLD_NOW) };
    if handle.is_null() {
        return Err(format!("dlopen libvulkan.so.1: {}", last_error()));
    }
    // SAFETY: `handle` is a library dlopen returned, never closed.
    let get_instance_proc_addr = unsafe { dlsym(handle, c"vkGetInstanceProcAddr".as_ptr()) };
    if get_instance_proc_addr.is_null() {
        return Err("libvulkan.so.1 exports no vkGetInstanceProcAddr".into());
    }
    Ok(Driver {
        manifest: PathBuf::from("libvulkan.so.1"),
        // SAFETY: the loader exports `vkGetInstanceProcAddr` with this
        // signature, and the library stays loaded.
        get_instance_proc_addr: unsafe {
            std::mem::transmute::<*mut c_void, GetInstanceProcAddr>(get_instance_proc_addr)
        },
    })
}

/// Loads the driver `manifest` names and negotiates its interface.
/// O(n) for the manifest's n bytes, besides the driver's own work.
pub fn load(manifest: &Path) -> Result<Driver, String> {
    let text = std::fs::read_to_string(manifest).map_err(|error| error.to_string())?;
    let library = library_path(manifest, &text)?;
    let path = CString::new(library.as_os_str().as_bytes())
        .map_err(|_| "a library path with a NUL byte".to_string())?;
    // SAFETY: `path` is a NUL-terminated string; the library is a Vulkan
    // driver that its package installed, run as the Khronos loader runs
    // it.
    let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
    if handle.is_null() {
        return Err(format!("dlopen {}: {}", library.display(), last_error()));
    }
    let symbol = |name: &CStr| {
        // SAFETY: `handle` is a library dlopen returned, never closed, and
        // `name` is NUL-terminated.
        unsafe { dlsym(handle, name.as_ptr()) }
    };
    let negotiate = symbol(c"vk_icdNegotiateLoaderICDInterfaceVersion");
    let get_instance_proc_addr = symbol(c"vk_icdGetInstanceProcAddr");
    if negotiate.is_null() || get_instance_proc_addr.is_null() {
        return Err(format!(
            "{} exports no vk_icdNegotiateLoaderICDInterfaceVersion or vk_icdGetInstanceProcAddr",
            library.display()
        ));
    }
    // SAFETY: the loader–driver interface gives the exported symbol this
    // signature.
    let negotiate: unsafe extern "system" fn(*mut u32) -> ResultCode =
        unsafe { std::mem::transmute(negotiate) };
    let mut version = *INTERFACE_VERSIONS.end();
    // SAFETY: negotiation is the first call into the driver, with a valid
    // pointer to the highest version this loader supports.
    let result = unsafe { negotiate(&mut version) };
    if result != SUCCESS || !INTERFACE_VERSIONS.contains(&version) {
        return Err(format!(
            "{}: negotiation gave VkResult {result} and interface version {version}",
            library.display()
        ));
    }
    Ok(Driver {
        manifest: manifest.to_path_buf(),
        // SAFETY: as for `negotiate`; the library stays loaded.
        get_instance_proc_addr: unsafe {
            std::mem::transmute::<*mut c_void, GetInstanceProcAddr>(get_instance_proc_addr)
        },
    })
}

/// The C library's message for the last failed `dlopen`.
fn last_error() -> String {
    // SAFETY: dlerror returns null or a NUL-terminated message that stays
    // valid until the next dl call on this thread.
    let message = unsafe { dlerror() };
    if message.is_null() {
        return "unknown error".into();
    }
    // SAFETY: as above.
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

/// The library a manifest of `file_format_version` 1.x names in
/// `ICD.library_path`: an absolute path, a path relative to the manifest,
/// or a bare name for `dlopen`'s own search. O(n) for n bytes.
fn library_path(manifest: &Path, text: &str) -> Result<PathBuf, String> {
    let json = Json::parse(text)?;
    let version = json.get("file_format_version").and_then(Json::string);
    if !version.is_some_and(|version| version.starts_with("1.")) {
        return Err(format!("file_format_version {version:?} is not 1.x"));
    }
    let library = json
        .get("ICD")
        .and_then(|icd| icd.get("library_path"))
        .and_then(Json::string)
        .ok_or("no ICD.library_path")?;
    let library = Path::new(library);
    Ok(
        if library.is_absolute() || library.components().count() == 1 {
            library.to_path_buf()
        } else {
            manifest.parent().unwrap_or(Path::new("/")).join(library)
        },
    )
}

/// A JSON value, as much of one as manifests need: numbers keep their
/// text.
#[derive(Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// The deepest nesting a manifest may have.
const MAX_DEPTH: u32 = 32;

impl Json {
    /// The document `text`, which must hold one value and white space.
    /// O(n) for n bytes.
    fn parse(text: &str) -> Result<Json, String> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
        };
        let value = parser.value(0)?;
        parser.space();
        if parser.at != parser.bytes.len() {
            return Err(format!("text after the value at byte {}", parser.at));
        }
        Ok(value)
    }

    /// The member `key` of an object. O(k) for k members.
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    fn string(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    /// Skips white space. O(s) for s bytes of it.
    fn space(&mut self) {
        while self
            .bytes
            .get(self.at)
            .is_some_and(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.at += 1;
        }
    }

    /// Skips white space, then `byte`. O(s) for s bytes of white space.
    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.space();
        if self.bytes.get(self.at) == Some(&byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at byte {}", byte as char, self.at))
        }
    }

    /// A value nested `depth` deep. O(n) for its n bytes.
    fn value(&mut self, depth: u32) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err("nested too deeply".into());
        }
        self.space();
        let rest = &self.bytes[self.at..];
        for (word, value) in [
            ("null", Json::Null),
            ("true", Json::Bool(true)),
            ("false", Json::Bool(false)),
        ] {
            if rest.starts_with(word.as_bytes()) {
                self.at += word.len();
                return Ok(value);
            }
        }
        match rest.first() {
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.bytes.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    match self.bytes.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(format!("expected , or ] at byte {}", self.at)),
                    }
                }
            }
            Some(b'{') => {
                self.at += 1;
                let mut members = Vec::new();
                self.space();
                if self.bytes.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Object(members));
                }
                loop {
                    self.space();
                    let key = self.string()?;
                    self.expect(b':')?;
                    members.push((key, self.value(depth + 1)?));
                    self.space();
                    match self.bytes.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Object(members));
                        }
                        _ => return Err(format!("expected , or }} at byte {}", self.at)),
                    }
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.at;
                while self.bytes.get(self.at).is_some_and(|byte| {
                    matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                }) {
                    self.at += 1;
                }
                let text = std::str::from_utf8(&self.bytes[start..self.at]).expect("ASCII");
                Ok(Json::Number(text.to_string()))
            }
            _ => Err(format!("no value at byte {}", self.at)),
        }
    }

    /// A string from its opening quote, its escapes decoded, UTF-16
    /// surrogate pairs joined. O(n) for its n bytes.
    fn string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.at) != Some(&b'"') {
            return Err(format!("expected a string at byte {}", self.at));
        }
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let byte = *self.bytes.get(self.at).ok_or("an unterminated string")?;
            self.at += 1;
            match byte {
                b'"' => return String::from_utf8(out).map_err(|_| "a string not in UTF-8".into()),
                b'\\' => {
                    let escape = *self.bytes.get(self.at).ok_or("an unterminated escape")?;
                    self.at += 1;
                    let decoded = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let high = self.hex4()?;
                            let code = if (0xd800..0xdc00).contains(&high)
                                && self.bytes[self.at..].starts_with(b"\\u")
                            {
                                self.at += 2;
                                let low = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&low) {
                                    return Err("an unpaired surrogate".into());
                                }
                                0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00)
                            } else {
                                high
                            };
                            char::from_u32(code).ok_or("an unpaired surrogate")?
                        }
                        _ => return Err(format!("an unknown escape at byte {}", self.at)),
                    };
                    let mut buffer = [0; 4];
                    out.extend_from_slice(decoded.encode_utf8(&mut buffer).as_bytes());
                }
                0..0x20 => return Err("a control character in a string".into()),
                _ => out.push(byte),
            }
        }
    }

    /// Four hexadecimal digits. O(1).
    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .bytes
            .get(self.at..self.at + 4)
            .and_then(|digits| std::str::from_utf8(digits).ok())
            .and_then(|digits| u32::from_str_radix(digits, 16).ok())
            .ok_or("a bad \\u escape")?;
        self.at += 4;
        Ok(digits)
    }
}

#[test]
fn reads_a_manifest_s_library_path() {
    let manifest = Path::new("/usr/share/vulkan/icd.d/radeon_icd.json");
    let text = r#"{
        "ICD": {"api_version": "1.4.363", "library_path": "libvulkan_radeon.so"},
        "file_format_version": "1.0.1"
    }"#;
    assert_eq!(
        library_path(manifest, text),
        Ok(PathBuf::from("libvulkan_radeon.so"))
    );
    let relative = r#"{"file_format_version": "1.0.0",
        "ICD": {"library_path": "../lib/libvulkan_x.so", "is_portability_driver": false,
                "list": [1, -2.5e3, null, "\u00e6\ud83d\ude00"]}}"#;
    assert_eq!(
        library_path(manifest, relative),
        Ok(PathBuf::from(
            "/usr/share/vulkan/icd.d/../lib/libvulkan_x.so"
        ))
    );
    assert!(library_path(manifest, r#"{"file_format_version": "2.0.0"}"#).is_err());
    assert!(library_path(manifest, r#"{"file_format_version": "1.0.0", "ICD": {}}"#).is_err());
    assert!(library_path(manifest, r#"{"ICD": } "#).is_err());
    assert!(Json::parse(&"[".repeat(40)).is_err());
    assert_eq!(
        Json::parse(r#"["\u00e6\ud83d\ude00\n"]"#),
        Ok(Json::Array(vec![Json::String("æ😀\n".into())]))
    );
}

#[test]
fn selects_only_lavapipe_manifests() {
    for path in [
        "/usr/share/vulkan/icd.d/lvp_icd.json",
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        "/etc/vulkan/icd.d/lvp_icd.aarch64.json",
    ] {
        assert!(is_cpu_manifest(Path::new(path)), "{path}");
    }
    for path in [
        "/usr/share/vulkan/icd.d/radeon_icd.json",
        "/usr/share/vulkan/icd.d/intel_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/nvidia_icd.json",
        "/usr/share/vulkan/icd.d/lvp_icd.txt",
    ] {
        assert!(!is_cpu_manifest(Path::new(path)), "{path}");
    }
}
