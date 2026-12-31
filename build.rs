use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(has_avx512)");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Ok(out) = Command::new(rustc).arg("--version").output() {
        let ver = String::from_utf8_lossy(&out.stdout);
        if let Some(version) = ver.split_whitespace().nth(1) {
            let mut parts = version.split('.');
            if let (Some(major), Some(minor)) = (
                parts.next().and_then(|v| v.parse::<u32>().ok()),
                parts.next().and_then(|v| v.parse::<u32>().ok()),
            ) && (major > 1 || (major == 1 && minor >= 89))
            {
                println!("cargo::rustc-cfg=has_avx512");
            }
        }
    }
}
