//! CLI golden vector exporter for `gcore` / `gchiplet` / `gchip`.
//!
//! Usage:
//!   `cargo run -p gc-golden --target-dir /tmp/cargo-golden-rust -- --out-dir /tmp/gc_vecs [--seed 2026]`

use gc_golden::export::export_all_vectors;
use std::env;
use std::path::PathBuf;
use std::process;

fn main() {
    let mut out_dir = PathBuf::from("/tmp/gc_vecs");
    let mut seed: u64 = 0x6763_0100;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --out-dir requires a path argument");
                    process::exit(2);
                };
                out_dir = PathBuf::from(val);
            }
            "--seed" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --seed requires a u64 argument");
                    process::exit(2);
                };
                seed = val.parse::<u64>().unwrap_or_else(|e| {
                    eprintln!("error: invalid --seed '{val}': {e}");
                    process::exit(2);
                });
            }
            "-h" | "--help" => {
                println!("Usage: gc-golden [--out-dir <DIR>] [--seed <U64>]");
                return;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                process::exit(2);
            }
        }
    }

    match export_all_vectors(&out_dir, seed) {
        Ok(n) => {
            println!(
                "gc-golden: exported {n} .hex test vector files + manifest.json to {} (seed={seed})",
                out_dir.display()
            );
        }
        Err(e) => {
            eprintln!("error: failed to export golden vectors: {e}");
            process::exit(1);
        }
    }
}
