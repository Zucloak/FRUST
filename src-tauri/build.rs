//! Build script for FRUST backend
//!
//! Automatically detects NVIDIA GPU architecture and CUDA version to set
//! appropriate compute capability. Handles the case where newer CUDA versions
//! don't support older GPU architectures.
//!
//! GPU Architecture Support:
//! - Pascal (SM 61): GT 1030, GTX 1080 - CUDA 11.x-12.x only
//! - Volta (SM 70): V100 - CUDA 11.x-12.x only  
//! - Turing (SM 75): RTX 2080, RTX 4000 - CUDA 11.x-13.x
//! - Ampere (SM 80): RTX 3090, A100 - CUDA 11.x-13.x
//! - Ada Lovelace (SM 89): RTX 4090 - CUDA 12.x-13.x
//! - Hopper (SM 90): H100 - CUDA 12.x-13.x

use std::process::Command;

/// GPU architecture info detected from nvidia-smi
struct GpuInfo {
    name: String,
    compute_cap: String,
}

/// CUDA version info
struct CudaVersion {
    major: u32,
    minor: u32,
}

fn main() {
    // Check if CUDA feature is being built
    let cuda_enabled = std::env::var("CARGO_FEATURE_CUDA").is_ok();
    
    if !cuda_enabled {
        println!("cargo:warning=Building without CUDA support");
        tauri_build::build();
        return;
    }

    // Get CUDA version from nvcc
    let cuda_version = detect_cuda_version();
    
    // Detect GPU architecture
    let gpu_info = detect_gpu_architecture();
    
    // Determine the best compute capability for this system
    let compute_cap = determine_compute_cap(&gpu_info, &cuda_version);
    
    // Set the compute capability
    println!("cargo:rustc-env=CUDA_COMPUTE_CAP={}", compute_cap);
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    
    // Print build info
    if let Some(ref gpu) = gpu_info {
        println!("cargo:warning=Detected GPU: {} (SM {})", gpu.name, gpu.compute_cap);
    }
    if let Some(ref ver) = cuda_version {
        println!("cargo:warning=Detected CUDA: {}.{}", ver.major, ver.minor);
    }
    println!("cargo:warning=Building with CUDA compute capability sm_{}", compute_cap);
    
    tauri_build::build()
}

/// Detect CUDA version from nvcc
fn detect_cuda_version() -> Option<CudaVersion> {
    let output = Command::new("nvcc")
        .arg("--version")
        .output()
        .ok()?;
    
    let stdout = String::from_utf8_lossy(&output.stdout);
    
    // Parse version from output like "Cuda compilation tools, release 12.1"
    for line in stdout.lines() {
        if line.contains("release") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            for (i, part) in parts.iter().enumerate() {
                if *part == "release" && i + 1 < parts.len() {
                    let version_str = parts[i + 1].trim_end_matches(',');
                    if let Some((major, minor)) = version_str.split_once('.') {
                        if let (Ok(maj), Ok(min)) = (major.parse::<u32>(), minor.parse::<u32>()) {
                            return Some(CudaVersion { major: maj, minor: min });
                        }
                    }
                }
            }
        }
    }
    None
}

/// Detect GPU architecture using nvidia-smi
fn detect_gpu_architecture() -> Option<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=name,compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().next()?;
    
    // Parse "GPU Name, X.Y" format
    let parts: Vec<&str> = line.split(',').collect();
    if parts.len() >= 2 {
        let name = parts[0].trim().to_string();
        let compute_cap = parts[1].trim().replace('.', "");
        return Some(GpuInfo { name, compute_cap });
    }
    
    None
}

/// Determine the best compute capability based on GPU and CUDA version
fn determine_compute_cap(gpu_info: &Option<GpuInfo>, cuda_version: &Option<CudaVersion>) -> String {
    // If user explicitly set CUDA_COMPUTE_CAP, respect it
    if let Ok(cap) = std::env::var("CUDA_COMPUTE_CAP") {
        let valid_caps = ["61", "70", "75", "80", "86", "89", "90"];
        if valid_caps.contains(&cap.as_str()) {
            return cap;
        } else {
            println!("cargo:warning=Invalid CUDA_COMPUTE_CAP '{}', auto-detecting", cap);
        }
    }
    
    // Get GPU compute capability if detected
    let gpu_cap = gpu_info.as_ref().map(|g| g.compute_cap.as_str()).unwrap_or("75");
    
    // Get CUDA major version
    let cuda_major = cuda_version.as_ref().map(|v| v.major).unwrap_or(12);
    
    // CUDA 13+ dropped support for Pascal (SM 61) and Volta (SM 70)
    // See: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
    match (gpu_cap, cuda_major) {
        // Pascal (SM 61) - not supported in CUDA 13+
        ("61", 13..) => {
            println!("cargo:warning=Pascal GPU (SM 61) not supported by CUDA 13.x");
            println!("cargo:warning=Falling back to SM 75 (Turing) - may not work on your GPU");
            println!("cargo:warning=Consider installing CUDA 12.x or using wgpu-only build");
            "75".to_string()
        }
        
        // Volta (SM 70) - not supported in CUDA 13+
        ("70", 13..) => {
            println!("cargo:warning=Volta GPU (SM 70) not supported by CUDA 13.x");
            println!("cargo:warning=Falling back to SM 75 (Turing) - may not work on your GPU");
            println!("cargo:warning=Consider installing CUDA 12.x or using wgpu-only build");
            "75".to_string()
        }
        
        // Turing (SM 75) - supported in CUDA 11-13
        ("75", _) => "75".to_string(),
        
        // Ampere (SM 80, 86) - supported in CUDA 11-13
        ("80", _) => "80".to_string(),
        ("86", _) => "86".to_string(),
        
        // Ada Lovelace (SM 89) - supported in CUDA 12-13
        ("89", _) => "89".to_string(),
        
        // Hopper (SM 90) - supported in CUDA 12-13
        ("90", _) => "90".to_string(),
        
        // Unknown GPU - use safe default based on CUDA version
        _ => {
            if cuda_major >= 13 {
                println!("cargo:warning=Unknown GPU architecture, defaulting to SM 75 (Turing)");
                "75".to_string()
            } else {
                println!("cargo:warning=Unknown GPU architecture, defaulting to SM 61 (Pascal)");
                "61".to_string()
            }
        }
    }
}
