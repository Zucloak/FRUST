fn sanitize_output_text(text: &str) -> String {
    let mut clean = text.to_string();
    // Remove in a loop until stable (handles adjacent/nested garbage)
    loop {
        let prev = clean.clone();
        for pat in [
            "</think>", "/think>", "</ think>", "</Think>", "/Think>",
            "<think>", "< think>", "<Think>",
            "</think", "/think", "< /think",
        ] {
            clean = clean.replace(pat, "");
        }
        if clean == prev { break; }
    }
    clean
}

fn main() {
    let text = "I'm FRUST... \n</think";
    println!("Cleaned '{}' -> '{}'", text, sanitize_output_text(text));
}
