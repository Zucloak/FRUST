//! # Stats Bar — no Closure, no setInterval, just async poll

use leptos::prelude::*;
use serde::Deserialize;
use wasm_bindgen_futures::spawn_local;

use crate::tauri_bridge;
use crate::webgpu;

#[derive(Clone, Debug, Deserialize, Default)]
pub struct SystemStats {
    pub ram_used_mb:   f64,
    pub ram_total_mb:  f64,
    pub vram_used_mb:  f64,
    pub vram_total_mb: f64,
    pub kv_cache_mb:   f64,
    #[serde(default)]
    pub ram_pressure_pct: f64,
    #[serde(default)]
    pub sparsity_savings_mb: f64,
    #[serde(default)]
    pub gpu_layers: usize,
    #[serde(default)]
    pub cpu_layers: usize,
    #[serde(default)]
    pub paging_active: bool,
}

fn fmt_mb(mb: f64) -> String {
    if mb >= 1024.0 { format!("{:.1}G", mb / 1024.0) }
    else            { format!("{:.0}M", mb) }
}

fn pct(used: f64, total: f64) -> f64 {
    if total > 0.0 { (used / total * 100.0).min(100.0) } else { 0.0 }
}

#[derive(serde::Serialize)]
struct Empty {}

#[component]
pub fn StatsBar() -> impl IntoView {
    let stats = RwSignal::new(SystemStats::default());
    let webgpu_available = RwSignal::new(false);
    let webgpu_checked = RwSignal::new(false);

    // Initialize WebGPU on mount
    spawn_local(async move {
        // Check WebGPU availability
        let _ = webgpu::init_webgpu().await;
        webgpu_available.set(webgpu::is_webgpu_available());
        webgpu_checked.set(true);
    });

    // Poll system stats every 2s
    spawn_local(async move {
        loop {
            if let Ok(data) = tauri_bridge::invoke::<_, SystemStats>("get_system_stats", &Empty {}).await {
                stats.set(data);
            }
            // Wait 2000ms — use a JS promise/timeout
            let promise = js_sys::Promise::new(&mut |resolve, _| {
                web_sys::window()
                    .unwrap()
                    .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 2000)
                    .unwrap();
            });
            let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
        }
    });

    view! {
        <div style="display:flex;align-items:center;gap:20px;">
            <StatPill
                label="RAM"
                used=Signal::derive(move || stats.get().ram_used_mb)
                total=Signal::derive(move || stats.get().ram_total_mb)
                color="#FF6B2B"
            />
            <Show when=move || { stats.get().vram_total_mb > 0.0 }>
                <StatPill
                    label="VRAM"
                    used=Signal::derive(move || stats.get().vram_used_mb)
                    total=Signal::derive(move || stats.get().vram_total_mb)
                    color="#34d399"
                />
            </Show>
            <Show when=move || { stats.get().kv_cache_mb > 0.5 }>
                <span style="font-size:10px;color:#4a5270;font-family:'JetBrains Mono',monospace;">
                    "KV: "
                    {move || fmt_mb(stats.get().kv_cache_mb)}
                </span>
            </Show>
            <Show when=move || { stats.get().sparsity_savings_mb > 0.5 }>
                <span style="font-size:10px;color:#34d399;font-family:'JetBrains Mono',monospace;">
                    "💾 -"
                    {move || fmt_mb(stats.get().sparsity_savings_mb)}
                </span>
            </Show>
            <Show when=move || { stats.get().gpu_layers > 0 || stats.get().cpu_layers > 0 }>
                <span style="font-size:10px;color:#8b96b0;font-family:'JetBrains Mono',monospace;">
                    "⚡"
                    {move || format!("{}G/{}C", stats.get().gpu_layers, stats.get().cpu_layers)}
                </span>
            </Show>
            // WebGPU status indicator
            <Show when=move || { webgpu_checked.get() }>
                <Show when=move || { webgpu_available.get() }>
                    <span style="font-size:10px;color:#34d399;font-family:'JetBrains Mono',monospace;">
                        "🌐 WebGPU"
                    </span>
                </Show>
                <Show when=move || { !webgpu_available.get() }>
                    <span style="font-size:10px;color:#f59e0b;font-family:'JetBrains Mono',monospace;" title="WebGPU not available - some features may be slower">
                        "🌐 CPU"
                    </span>
                </Show>
            </Show>
            <Show when=move || { stats.get().paging_active }>
                <span style="font-size:10px;color:#f87171;font-family:'JetBrains Mono',monospace;animation:pulse-dot 2s ease-in-out infinite;">
                    "⚠ PAGING"
                </span>
            </Show>
        </div>
    }
}

#[component]
fn StatPill(
    label: &'static str,
    used:  Signal<f64>,
    total: Signal<f64>,
    color: &'static str,
) -> impl IntoView {
    view! {
        <div style="display:flex;align-items:center;gap:8px;">
            <span style="font-size:10px;color:#4a5270;font-family:'JetBrains Mono',monospace;min-width:30px;">{label}</span>
            <div style="width:64px;height:3px;background:rgba(255,255,255,.12);border-radius:2px;overflow:hidden;">
                <div style=move || format!(
                    "height:100%;width:{:.1}%;background:{};border-radius:2px;transition:width .5s ease;",
                    pct(used.get(), total.get()), color
                )></div>
            </div>
            <span style="font-size:11px;color:#8b96b0;font-family:'JetBrains Mono',monospace;min-width:70px;">
                {move || format!("{}/{}", fmt_mb(used.get()), fmt_mb(total.get()))}
            </span>
        </div>
    }
}
