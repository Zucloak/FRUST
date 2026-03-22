use autopilot_client::App;
use leptos::prelude::*;

fn main() {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Debug).expect("Failed to init console log");
    
    mount::mount_to_body(|| {
        view! { <App /> }
    });
}
