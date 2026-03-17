//! FRUST frontend — Leptos CSR entry point

use leptos::prelude::*;
mod app;
mod components;
mod tauri_bridge;
pub mod webgpu;
pub mod storage;

fn main() {
    console_error_panic_hook::set_once();
    mount_to_body(app::App);
}
