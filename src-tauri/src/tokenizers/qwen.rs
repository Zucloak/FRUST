//! Qwen Tokenizer Builder
//!
//! Qwen models use a BPE tokenizer with the Ġ (U+0120) character
//! to mark word boundaries. This module handles proper decoding of these markers.

use anyhow::Result;
use tokenizers::{Tokenizer, AddedToken};
use tokenizers::models::bpe::{BpeBuilder, BPE};
use tokenizers::decoders::byte_level::ByteLevel;

use super::TokenizerBuilder;

pub struct QwenTokenizerBuilder;

impl TokenizerBuilder for QwenTokenizerBuilder {
    fn build(
        tokens: &[String],
        merges: &[String],
        bos_token_id: u32,
        eos_token_id: u32,
        _unk_token_id: u32,
    ) -> Result<Tokenizer> {
        tracing::info!("Building Qwen BPE tokenizer with {} vocab, {} merges", tokens.len(), merges.len());
        
        // Build vocab from tokens
        let vocab: std::collections::HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, token)| (token.clone(), i as u32))
            .collect();
        
        // Parse merges
        let merges_vec: Vec<(String, String)> = merges
            .iter()
            .filter_map(|merge| {
                let parts: Vec<&str> = merge.split_whitespace().collect();
                if parts.len() == 2 {
                    Some((parts[0].to_string(), parts[1].to_string()))
                } else {
                    None
                }
            })
            .collect();
        
        // Convert HashMap to AHashMap for tokenizers
        let vocab_ahash: ahash::AHashMap<String, u32> = vocab.into_iter().collect();
        let bpe_builder = BpeBuilder::new().vocab_and_merges(vocab_ahash, merges_vec);
        
        let bpe = bpe_builder.build()
            .map_err(|e| anyhow::anyhow!("Failed to build Qwen BPE: {:?}", e))?;
        
        let mut tok = Tokenizer::new(BPE::from(bpe));
        
        // Add ByteLevel pre_tokenizer to ensure spaces in user prompts are mapped to Ġ
        // WITHOUT THIS: BPE receives literal spaces, encodes them as raw bytes, and
        // the model receives an alien prompt formatting, triggering space-dropping hallucinations.
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPre;
        tok.with_pre_tokenizer(Some(ByteLevelPre::default()));

        // Add ByteLevel decoder to handle Ġ (U+0120) space prefixes properly
        // This is CRITICAL for GPT-2/Qwen style BPE tokenizers
        // Parameters: add_prefix_space=true, trim_offsets=true, use_regex=true
        tok.with_decoder(Some(ByteLevel::new(true, true, true)));
        
        // Build special tokens list
        let mut special_tokens_list = Vec::new();
        
        // Add standard ChatML special tokens for proper prompt parsing
        for special_str in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"] {
            // Find if this exact string exists in the vocabulary
            if let Some(pos) = tokens.iter().position(|t| t == special_str) {
                // If so, map it to the exact same string but as a special token
                special_tokens_list.push(AddedToken::from(special_str.to_string(), true));
            }
        }
        
        // Ensure BOS token is included if it's not one of the above
        if let Some(bos) = tokens.get(bos_token_id as usize) {
            let bos_str = bos.clone();
            if !special_tokens_list.iter().any(|t| t.content == bos_str) {
                special_tokens_list.push(AddedToken::from(bos_str, true));
            }
        }
        
        // Ensure EOS token is included
        if let Some(eos) = tokens.get(eos_token_id as usize) {
            let eos_str = eos.clone();
            if !special_tokens_list.iter().any(|t| t.content == eos_str) {
                special_tokens_list.push(AddedToken::from(eos_str, true));
            }
        }
        
        tok.add_special_tokens(&special_tokens_list);
        
        tracing::info!("Qwen tokenizer built successfully");
        Ok(tok)
    }
}
