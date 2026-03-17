//! # WebGPU Compute Module
//!
//! Provides GPU-accelerated parallel compute for:
//! - Saliency scoring (L2 norm + attention blending)
//! - RAG vector similarity search
//! - KV-cache sparsification decisions
//!
//! Falls back gracefully to CPU when WebGPU is unavailable.

use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Global WebGPU availability flag
static WEBGPU_AVAILABLE: AtomicBool = AtomicBool::new(false);
static WEBGPU_CHECKED: AtomicBool = AtomicBool::new(false);

/// Check if WebGPU is available in the browser.
pub fn is_webgpu_available() -> bool {
    WEBGPU_AVAILABLE.load(Ordering::Relaxed)
}

/// Check if WebGPU has been checked.
pub fn is_webgpu_checked() -> bool {
    WEBGPU_CHECKED.load(Ordering::Relaxed)
}

/// Initialize WebGPU - check availability and prompt user if needed.
pub async fn init_webgpu() -> Result<bool, String> {
    let window = web_sys::window().ok_or("No window object")?;
    
    // Check for WebGPU support via navigator.gpu
    let navigator = window.navigator();
    
    // Use JS interop to check for gpu property
    let has_gpu = js_sys::Reflect::has(&navigator, &JsValue::from_str("gpu"))
        .unwrap_or(false);
    
    WEBGPU_CHECKED.store(true, Ordering::Relaxed);
    
    if !has_gpu {
        web_sys::console::log_1(&"WebGPU not supported in this browser".into());
        WEBGPU_AVAILABLE.store(false, Ordering::Relaxed);
        return Ok(false);
    }
    
    // Try to get GPU adapter
    let gpu = js_sys::Reflect::get(&navigator, &JsValue::from_str("gpu"))
        .map_err(|_| "Failed to get GPU object")?;
    
    if gpu.is_undefined() || gpu.is_null() {
        web_sys::console::log_1(&"WebGPU GPU object is null".into());
        WEBGPU_AVAILABLE.store(false, Ordering::Relaxed);
        return Ok(false);
    }
    
    // Request adapter
    let request_adapter = js_sys::Reflect::get(&gpu, &JsValue::from_str("requestAdapter"))
        .map_err(|_| "requestAdapter not found on GPU")?;
    
    let request_adapter_fn = js_sys::Function::from(request_adapter);
    let adapter_promise = request_adapter_fn.call0(&gpu)
        .map_err(|e| format!("Failed to call requestAdapter: {:?}", e))?;
    
    let adapter_result = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(adapter_promise))
        .await;
    
    match adapter_result {
        Ok(adapter) => {
            if adapter.is_undefined() || adapter.is_null() {
                web_sys::console::log_1(&"No WebGPU adapter available".into());
                WEBGPU_AVAILABLE.store(false, Ordering::Relaxed);
                return Ok(false);
            }
            
            web_sys::console::log_1(&"WebGPU adapter found! GPU acceleration available.".into());
            WEBGPU_AVAILABLE.store(true, Ordering::Relaxed);
            Ok(true)
        }
        Err(e) => {
            web_sys::console::log_1(&format!("WebGPU adapter request failed: {:?}", e).into());
            WEBGPU_AVAILABLE.store(false, Ordering::Relaxed);
            Ok(false)
        }
    }
}

/// Initialize WebGPU asynchronously (non-blocking).
pub fn init_webgpu_async() {
    spawn_local(async move {
        let _ = init_webgpu().await;
    });
}

/// Compute L2 norms for a batch of vectors (CPU fallback).
pub fn compute_l2_norms(data: &[f32], seq_len: usize, head_dim: usize) -> Vec<f32> {
    let mut norms = Vec::with_capacity(seq_len);
    for pos in 0..seq_len {
        let mut sum = 0.0f32;
        for d in 0..head_dim {
            let val = data[pos * head_dim + d];
            sum += val * val;
        }
        norms.push(sum.sqrt());
    }
    norms
}

/// Blend L2 and attention scores.
pub fn blend_scores(l2_scores: &[f32], attention_scores: &[f32], weight: f32) -> Vec<f32> {
    l2_scores.iter()
        .zip(attention_scores.iter())
        .map(|(&l2, &attn)| {
            let l2_norm = l2 / 10.0; // Normalize
            (1.0 - weight) * l2_norm + weight * attn
        })
        .collect()
}

/// Compute cosine similarities between query and keys.
pub fn compute_similarities(query: &[f32], keys: &[f32], num_keys: usize, dim: usize) -> Vec<f32> {
    let mut similarities = Vec::with_capacity(num_keys);
    
    // Compute query norm
    let query_norm: f32 = query.iter().map(|x| x * x).sum::<f32>().sqrt();
    
    for k in 0..num_keys {
        let mut dot = 0.0f32;
        let mut key_norm = 0.0f32;
        
        for d in 0..dim {
            let q = query[d];
            let key = keys[k * dim + d];
            dot += q * key;
            key_norm += key * key;
        }
        
        let sim = dot / (query_norm * key_norm.sqrt() + 1e-8);
        similarities.push(sim);
    }
    
    similarities
}

/// Select top-k indices from scores.
pub fn select_top_k(scores: &[f32], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = scores.iter()
        .enumerate()
        .map(|(i, &s)| (i, s))
        .collect();
    
    // Partial sort to get top-k
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    
    indexed.into_iter()
        .take(k)
        .map(|(i, _)| i)
        .collect()
}

/// WGSL shader source for L2 norm computation.
pub const SHADER_L2_NORM: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: vec2<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let seq_len = params.x;
    let head_dim = params.y;
    let pos = global_id.x;
    
    if (pos >= seq_len) {
        return;
    }
    
    var sum: f32 = 0.0;
    for (var d: u32 = 0u; d < head_dim; d++) {
        let val = input[pos * head_dim + d];
        sum += val * val;
    }
    output[pos] = sqrt(sum);
}
"#;

/// WGSL shader source for attention score blending.
pub const SHADER_ATTENTION_BLEND: &str = r#"
@group(0) @binding(0) var<storage, read> l2_scores: array<f32>;
@group(0) @binding(1) var<storage, read> attention_scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> combined: array<f32>;
@group(0) @binding(3) var<uniform> weight: f32;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    let l2 = l2_scores[idx];
    let attn = attention_scores[idx];
    let l2_norm = l2 / 10.0;
    combined[idx] = (1.0 - weight) * l2_norm + weight * attn;
}
"#;

/// WGSL shader source for vector similarity (cosine).
pub const SHADER_SIMILARITY: &str = r#"
@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read_write> similarities: array<f32>;
@group(0) @binding(3) var<uniform> params: vec2<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let num_keys = params.x;
    let dim = params.y;
    let key_idx = global_id.x;
    
    if (key_idx >= num_keys) {
        return;
    }
    
    var dot: f32 = 0.0;
    var query_norm: f32 = 0.0;
    var key_norm: f32 = 0.0;
    
    for (var d: u32 = 0u; d < dim; d++) {
        let q = query[d];
        let k = keys[key_idx * dim + d];
        dot += q * k;
        query_norm += q * q;
        key_norm += k * k;
    }
    
    similarities[key_idx] = dot / (sqrt(query_norm) * sqrt(key_norm) + 1e-8);
}
"#;

/// WebGPU status for display in UI
#[derive(Clone, Debug, Default)]
pub struct WebGpuStatus {
    pub available: bool,
    pub checked: bool,
    pub adapter_name: Option<String>,
}

/// Get WebGPU status for UI display
pub fn get_webgpu_status() -> WebGpuStatus {
    WebGpuStatus {
        available: WEBGPU_AVAILABLE.load(Ordering::Relaxed),
        checked: WEBGPU_CHECKED.load(Ordering::Relaxed),
        adapter_name: None,
    }
}
