//! Tokenizer Building Module
//!
//! This module provides model-specific tokenizer builders.
//! Each model family has its own tokenizer configuration and building logic.

pub mod gemma;
pub mod qwen;

use anyhow::Result;
use tokenizers::Tokenizer;

/// Trait for building tokenizers from GGUF metadata
pub trait TokenizerBuilder {
    /// Build a tokenizer from pre-extracted GGUF tokens and merges
    fn build(
        tokens: &[String],
        merges: &[String],
        bos_token_id: u32,
        eos_token_id: u32,
        unk_token_id: u32,
    ) -> Result<Tokenizer>;
}
