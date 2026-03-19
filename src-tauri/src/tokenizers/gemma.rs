//! Gemma Tokenizer Builder
//!
//! Gemma models use a SentencePiece/Unigram tokenizer with ▁ (U+2581) character
//! to mark word boundaries. This module handles proper decoding of these markers.
//!
//! IMPORTANT: Gemma 3 uses `tokenizer.ggml.model = "llama"` in GGUF but the tokenizer
//! is actually Unigram-based (no BPE merges). We use Unigram model for proper encoding.

use anyhow::Result;
use tokenizers::{Tokenizer, AddedToken};
use tokenizers::models::unigram::Unigram;
use tokenizers::decoders::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::metaspace::Metaspace as PreMetaspace;

use super::TokenizerBuilder;

pub struct GemmaTokenizerBuilder;

impl TokenizerBuilder for GemmaTokenizerBuilder {
    fn build(
        tokens: &[String],
        merges: &[String],
        bos_token_id: u32,
        eos_token_id: u32,
        _unk_token_id: u32,
    ) -> Result<Tokenizer> {
        tracing::info!("Building Gemma Unigram tokenizer with {} vocab, {} merges (ignored for Unigram)", tokens.len(), merges.len());
        
        // Diagnostic: Check if tokens have the ▁ (U+2581) space marker
        let tokens_with_space_marker: Vec<&String> = tokens.iter()
            .filter(|t| t.contains('\u{2581}'))
            .take(10)
            .collect();
        tracing::info!("[DIAG] Tokens with ▁ marker (first 10): {:?}", tokens_with_space_marker);
        
        // Build Unigram model from tokens
        // Unigram uses a list of (token, score) pairs where score is typically log probability
        // Since GGUF doesn't provide scores, we use uniform scores (0.0 for all)
        // The token index in the vocab determines the token ID
        let unigram_pairs: Vec<(String, f64)> = tokens
            .iter()
            .map(|token| (token.clone(), 0.0))
            .collect();
        
        tracing::info!("[DIAG] Building Unigram model with {} tokens", unigram_pairs.len());
        
        // Create Unigram model
        let unigram = Unigram::from(unigram_pairs, Some(0), true)
            .map_err(|e| anyhow::anyhow!("Failed to build Gemma Unigram: {:?}", e))?;
        
        let mut tok = Tokenizer::new(unigram);
        
        // Add Metaspace pre_tokenizer to ensure spaces in prompts are converted to ▁
        // WITHOUT THIS: The Unigram model receives literal spaces and encodes them wildly,
        // causing massive out-of-distribution instruction breakdowns.
        let pre_decoder = PreMetaspace::new('▁', PrependScheme::First, true);
        tok.with_pre_tokenizer(Some(pre_decoder));

        // Add Metaspace decoder to handle ▁ (U+2581) space prefixes properly
        // This is CRITICAL for Gemma models which use SentencePiece-style tokenization
        // The ▁ character (U+2581) should be converted to spaces
        // Parameters: replacement='▁' (the marker used in tokens), prepend_scheme=First, add_prefix_space=true
        // Using First scheme means we only prepend on the first token, not every token
        let decoder = Metaspace::new('▁', PrependScheme::First, true);
        tracing::info!("[DIAG] Metaspace decoder config: replacement='▁', prepend_scheme=First");
        tok.with_decoder(Some(decoder));
        
        // Build special tokens list
        let mut special_tokens_list = Vec::new();
        
        // Add BOS token
        if let Some(bos) = tokens.get(bos_token_id as usize) {
            tracing::info!("[DIAG] BOS token: '{}' at index {}", bos, bos_token_id);
            special_tokens_list.push(AddedToken::from(bos.clone(), true));
        }
        
        // Add EOS token
        if let Some(eos) = tokens.get(eos_token_id as usize) {
            tracing::info!("[DIAG] EOS token: '{}' at index {}", eos, eos_token_id);
            special_tokens_list.push(AddedToken::from(eos.clone(), true));
        }
        
        // Add Gemma special tokens
        for token in tokens.iter() {
            // Add control tokens like <bos>, <eos>, <start_of_turn>, <end_of_turn>, etc.
            if token.starts_with('<') && token.ends_with('>') && !token.contains('▁') {
                special_tokens_list.push(AddedToken::from(token.clone(), true));
            }
        }
        
        tok.add_special_tokens(&special_tokens_list);
        
        // Test the tokenizer to verify it's working correctly
        tracing::info!("[DIAG] Testing tokenizer decode with sample tokens...");
        if tokens.len() > 100 {
            // Try decoding some common tokens to see if spaces are preserved
            let test_tokens: Vec<u32> = vec![1, 100, 200, 300];  // Sample token IDs
            match tok.decode(&test_tokens, false) {
                Ok(decoded) => tracing::info!("[DIAG] Test decode of tokens {:?}: {:?}", test_tokens, decoded),
                Err(e) => tracing::warn!("[DIAG] Test decode failed: {:?}", e),
            }
            
            // Try encoding and decoding a test string
            match tok.encode("Hello world", true) {
                Ok(encoding) => {
                    tracing::info!("[DIAG] Test encode 'Hello world': {:?}", encoding.get_ids());
                    match tok.decode(encoding.get_ids(), false) {
                        Ok(decoded) => tracing::info!("[DIAG] Round-trip decode: {:?}", decoded),
                        Err(e) => tracing::warn!("[DIAG] Round-trip decode failed: {:?}", e),
                    }
                }
                Err(e) => tracing::warn!("[DIAG] Test encode failed: {:?}", e),
            }
            
            // Test newline handling
            match tok.encode("Hello\nWorld\n\n- Item 1\n- Item 2", true) {
                Ok(encoding) => {
                    tracing::info!("[DIAG] Test encode with newlines: {:?}", encoding.get_ids());
                    match tok.decode(encoding.get_ids(), false) {
                        Ok(decoded) => tracing::info!("[DIAG] Round-trip decode with newlines: {:?}", decoded),
                        Err(e) => tracing::warn!("[DIAG] Round-trip decode with newlines failed: {:?}", e),
                    }
                }
                Err(e) => tracing::warn!("[DIAG] Test encode with newlines failed: {:?}", e),
            }
            
            // Check if there are newline tokens in the vocabulary
            let newline_tokens: Vec<(usize, &String)> = tokens.iter()
                .enumerate()
                .filter(|(_, t)| t.contains('\n') || t.as_str() == "\n" || t.contains("\\n"))
                .take(10)
                .collect();
            tracing::info!("[DIAG] Newline tokens in vocab (first 10): {:?}", newline_tokens);
        }
        
        tracing::info!("Gemma Unigram tokenizer built successfully");
        Ok(tok)
    }
}
