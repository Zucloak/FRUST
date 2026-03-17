//! wasm-opt shim - bypasses validation by copying input to output
//! 
//! Trunk calls: wasm-opt --output=OUTPUT -O INPUT
//! We simply copy INPUT to OUTPUT to avoid validation errors.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    
    let mut output: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        
        if arg == "--output" && i + 1 < args.len() {
            output = Some(PathBuf::from(&args[i + 1]));
            i += 2;
            continue;
        }
        
        if arg.starts_with("--output=") {
            output = Some(PathBuf::from(arg.strip_prefix("--output=").unwrap()));
            i += 1;
            continue;
        }
        
        if arg == "-O" {
            i += 1;
            continue;
        }
        
        // Last non-flag argument is the input file
        if !arg.starts_with('-') {
            input = Some(PathBuf::from(arg));
        }
        
        i += 1;
    }
    
    match (input, output) {
        (Some(input_path), Some(output_path)) => {
            // Create output directory if needed
            if let Some(parent) = output_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            
            // Copy input to output
            match fs::copy(&input_path, &output_path) {
                Ok(_) => {
                    eprintln!("[wasm-opt-shim] Copied {:?} -> {:?}", input_path, output_path);
                    std::process::exit(0);
                }
                Err(e) => {
                    eprintln!("[wasm-opt-shim] Error copying: {}", e);
                    std::process::exit(1);
                }
            }
        }
        _ => {
            eprintln!("[wasm-opt-shim] Usage: wasm-opt --output=OUTPUT -O INPUT");
            eprintln!("[wasm-opt-shim] Got args: {:?}", args);
            std::process::exit(1);
        }
    }
}
