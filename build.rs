use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_avx512)");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Ok(out) = Command::new(rustc).arg("--version").output() {
        let ver = String::from_utf8_lossy(&out.stdout);
        if let Some(minor) = ver
            .split_whitespace()
            .nth(1)
            .and_then(|v| v.split('.').nth(1))
            .and_then(|m| m.parse::<u32>().ok())
            && minor >= 89
        {
            println!("cargo::rustc-cfg=has_avx512");
        }
    }
}
