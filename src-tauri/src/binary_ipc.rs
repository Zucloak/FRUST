//! # Binary IPC for Tauri 2.0
//!
//! Provides efficient binary serialization for KV cache and stats transfers
//! between the Rust backend and the WASM frontend.
//!
//! ## Benefits over JSON
//!
//! - **CPU Efficiency**: Avoids serde_json serialization overhead
//! - **Memory Efficiency**: Binary format is ~50% smaller than JSON
//! - **Zero-copy**: Uses bytemuck for direct byte casting where possible
//!
//! ## Usage
//!
//! ```rust,ignore
//! use crate::binary_ipc::{BinaryEncoder, BinaryDecoder};
//!
//! // Encode KV cache block
//! let encoder = BinaryEncoder::new();
//! let bytes = encoder.encode_kv_block(&k_data, &v_data, positions, saliency);
//!
//! // Decode on frontend (via Tauri invoke)
//! let decoder = BinaryDecoder::new(&bytes);
//! let block = decoder.decode_kv_block()?;
//! ```

use anyhow::{Context, Result};
use std::io::{Cursor, Read, Write};

/// Binary format version for compatibility checking.
const BINARY_FORMAT_VERSION: u8 = 1;

/// Magic bytes for identifying our binary format.
const MAGIC_BYTES: &[u8; 4] = b"FKVC"; // FRUST KV Cache

/// Header for binary messages.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BinaryHeader {
    /// Magic bytes for format identification.
    pub magic: [u8; 4],
    /// Format version.
    pub version: u8,
    /// Message type (KV block, stats, etc.).
    pub msg_type: u8,
    /// Reserved for future use.
    pub reserved: [u8; 2],
    /// Payload size in bytes.
    pub payload_size: u32,
}

/// Message types for binary IPC.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageType {
    /// KV cache block data.
    KvBlock = 1,
    /// KV cache block metadata only.
    KvBlockMeta = 2,
    /// System statistics.
    SystemStats = 3,
    /// DMS statistics.
    DmsStats = 4,
    /// Saliency scores.
    SaliencyScores = 5,
    /// Tier transfer notification.
    TierTransfer = 6,
    /// Stream event (token, thinking, done, error).
    StreamEvent = 7,
}

/// Stream event types for binary encoding.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEventType {
    /// A token event.
    Token = 1,
    /// A thinking/reasoning token.
    Thinking = 2,
    /// Generation finished.
    Done = 3,
    /// An error occurred.
    Error = 4,
}

/// Binary encoder for efficient serialization.
pub struct BinaryEncoder {
    buffer: Vec<u8>,
}

impl BinaryEncoder {
    /// Create a new encoder with default capacity.
    pub fn new() -> Self {
        Self::with_capacity(4096)
    }
    
    /// Create a new encoder with specified capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(capacity),
        }
    }
    
    /// Encode a KV cache block.
    ///
    /// Format:
    /// - Header (16 bytes)
    /// - Layer index (4 bytes)
    /// - Block index (4 bytes)
    /// - Token count (4 bytes)
    /// - Token positions (token_count * 4 bytes)
    /// - Saliency scores (token_count * 4 bytes, f32)
    /// - K data (variable)
    /// - V data (variable)
    pub fn encode_kv_block(
        &mut self,
        layer_idx: u32,
        block_idx: u32,
        token_positions: &[u32],
        saliency_scores: &[f32],
        k_data: &[u8],
        v_data: &[u8],
    ) -> &[u8] {
        self.buffer.clear();
        
        // Calculate payload size
        let payload_size = 4 + 4 + 4 // layer, block, token_count
            + (token_positions.len() * 4) // positions
            + (saliency_scores.len() * 4) // saliency
            + 4 + k_data.len() // k_data length + data
            + 4 + v_data.len(); // v_data length + data
        
        // Write header
        let header = BinaryHeader {
            magic: *MAGIC_BYTES,
            version: BINARY_FORMAT_VERSION,
            msg_type: MessageType::KvBlock as u8,
            reserved: [0; 2],
            payload_size: payload_size as u32,
        };
        self.buffer.extend_from_slice(bytemuck::bytes_of(&header));
        
        // Write payload
        self.buffer.extend_from_slice(&layer_idx.to_le_bytes());
        self.buffer.extend_from_slice(&block_idx.to_le_bytes());
        let token_count = token_positions.len() as u32;
        self.buffer.extend_from_slice(&token_count.to_le_bytes());
        
        // Write positions
        for &pos in token_positions {
            self.buffer.extend_from_slice(&pos.to_le_bytes());
        }
        
        // Write saliency scores
        for &score in saliency_scores {
            self.buffer.extend_from_slice(&score.to_le_bytes());
        }
        
        // Write K data with length prefix
        self.buffer.extend_from_slice(&(k_data.len() as u32).to_le_bytes());
        self.buffer.extend_from_slice(k_data);
        
        // Write V data with length prefix
        self.buffer.extend_from_slice(&(v_data.len() as u32).to_le_bytes());
        self.buffer.extend_from_slice(v_data);
        
        &self.buffer
    }
    
    /// Encode system statistics.
    pub fn encode_system_stats(
        &mut self,
        cache_mb: f32,
        sparsity_savings_mb: f32,
        gpu_layers: u32,
        cpu_layers: u32,
        paging_active: bool,
        hot_tier_bytes: u64,
        warm_tier_bytes: u64,
        cold_tier_bytes: u64,
    ) -> &[u8] {
        self.buffer.clear();
        
        let payload_size = 4 + 4 + 4 + 4 + 1 + 8 + 8 + 8; // All fields
        
        // Write header
        let header = BinaryHeader {
            magic: *MAGIC_BYTES,
            version: BINARY_FORMAT_VERSION,
            msg_type: MessageType::SystemStats as u8,
            reserved: [0; 2],
            payload_size: payload_size as u32,
        };
        self.buffer.extend_from_slice(bytemuck::bytes_of(&header));
        
        // Write payload
        self.buffer.extend_from_slice(&cache_mb.to_le_bytes());
        self.buffer.extend_from_slice(&sparsity_savings_mb.to_le_bytes());
        self.buffer.extend_from_slice(&gpu_layers.to_le_bytes());
        self.buffer.extend_from_slice(&cpu_layers.to_le_bytes());
        self.buffer.push(paging_active as u8);
        self.buffer.extend_from_slice(&hot_tier_bytes.to_le_bytes());
        self.buffer.extend_from_slice(&warm_tier_bytes.to_le_bytes());
        self.buffer.extend_from_slice(&cold_tier_bytes.to_le_bytes());
        
        &self.buffer
    }
    
    /// Encode saliency scores for a layer.
    pub fn encode_saliency_scores(
        &mut self,
        layer_idx: u32,
        scores: &[f32],
    ) -> &[u8] {
        self.buffer.clear();
        
        let payload_size = 4 + (scores.len() * 4);
        
        // Write header
        let header = BinaryHeader {
            magic: *MAGIC_BYTES,
            version: BINARY_FORMAT_VERSION,
            msg_type: MessageType::SaliencyScores as u8,
            reserved: [0; 2],
            payload_size: payload_size as u32,
        };
        self.buffer.extend_from_slice(bytemuck::bytes_of(&header));
        
        // Write payload
        self.buffer.extend_from_slice(&layer_idx.to_le_bytes());
        for &score in scores {
            self.buffer.extend_from_slice(&score.to_le_bytes());
        }
        
        &self.buffer
    }
    
    /// Encode a tier transfer notification.
    pub fn encode_tier_transfer(
        &mut self,
        block_id: u64,
        from_tier: u8,
        to_tier: u8,
    ) -> &[u8] {
        self.buffer.clear();
        
        let payload_size = 8 + 1 + 1;
        
        // Write header
        let header = BinaryHeader {
            magic: *MAGIC_BYTES,
            version: BINARY_FORMAT_VERSION,
            msg_type: MessageType::TierTransfer as u8,
            reserved: [0; 2],
            payload_size: payload_size as u32,
        };
        self.buffer.extend_from_slice(bytemuck::bytes_of(&header));
        
        // Write payload
        self.buffer.extend_from_slice(&block_id.to_le_bytes());
        self.buffer.push(from_tier);
        self.buffer.push(to_tier);
        
        &self.buffer
    }
    
    /// Encode a stream event for efficient frontend transmission.
    ///
    /// ## Format
    /// - Header (16 bytes)
    /// - Event type (1 byte)
    /// - Payload (variable, depends on event type):
    ///   - Token/Thinking: text_len (4 bytes) + text (variable)
    ///   - Done: tokens_generated (4 bytes) + cache_size_tokens (4 bytes) + cache_ram_mb (4 bytes) + has_dms (1 byte) + dms_stats (optional)
    ///   - Error: message_len (4 bytes) + message (variable)
    pub fn encode_stream_event(
        &mut self,
        event_type: StreamEventType,
        text: Option<&str>,
        tokens_generated: Option<u32>,
        cache_size_tokens: Option<u32>,
        cache_ram_mb: Option<f32>,
        dms_stats: Option<&crate::dms_cache::DmsStats>,
        error_message: Option<&str>,
    ) -> &[u8] {
        self.buffer.clear();
        
        // Calculate payload size based on event type
        let payload_size = match event_type {
            StreamEventType::Token | StreamEventType::Thinking => {
                1 + 4 + text.map(|t| t.len()).unwrap_or(0)
            }
            StreamEventType::Done => {
                let dms_size = if dms_stats.is_some() {
                    4 + 4 + 4 + 4 + 4 // tokens_dms, cache_dms, ratio, evicted, interval
                } else {
                    0
                };
                1 + 4 + 4 + 4 + 1 + dms_size
            }
            StreamEventType::Error => {
                1 + 4 + error_message.map(|m| m.len()).unwrap_or(0)
            }
        };
        
        // Write header
        let header = BinaryHeader {
            magic: *MAGIC_BYTES,
            version: BINARY_FORMAT_VERSION,
            msg_type: MessageType::StreamEvent as u8,
            reserved: [0; 2],
            payload_size: payload_size as u32,
        };
        self.buffer.extend_from_slice(bytemuck::bytes_of(&header));
        
        // Write event type
        self.buffer.push(event_type as u8);
        
        // Write payload based on event type
        match event_type {
            StreamEventType::Token | StreamEventType::Thinking => {
                if let Some(t) = text {
                    self.buffer.extend_from_slice(&(t.len() as u32).to_le_bytes());
                    self.buffer.extend_from_slice(t.as_bytes());
                } else {
                    self.buffer.extend_from_slice(&0u32.to_le_bytes());
                }
            }
            StreamEventType::Done => {
                self.buffer.extend_from_slice(&tokens_generated.unwrap_or(0).to_le_bytes());
                self.buffer.extend_from_slice(&cache_size_tokens.unwrap_or(0).to_le_bytes());
                self.buffer.extend_from_slice(&cache_ram_mb.unwrap_or(0.0).to_le_bytes());
                
                if let Some(dms) = dms_stats {
                    self.buffer.push(1); // has_dms = true
                    self.buffer.extend_from_slice(&(dms.tokens_dms as u32).to_le_bytes());
                    self.buffer.extend_from_slice(&(dms.cache_dms as u32).to_le_bytes());
                    self.buffer.extend_from_slice(&dms.ratio.to_le_bytes());
                    self.buffer.extend_from_slice(&(dms.evicted as u32).to_le_bytes());
                    self.buffer.extend_from_slice(&(dms.interval as u32).to_le_bytes());
                } else {
                    self.buffer.push(0); // has_dms = false
                }
            }
            StreamEventType::Error => {
                if let Some(m) = error_message {
                    self.buffer.extend_from_slice(&(m.len() as u32).to_le_bytes());
                    self.buffer.extend_from_slice(m.as_bytes());
                } else {
                    self.buffer.extend_from_slice(&0u32.to_le_bytes());
                }
            }
        }
        
        &self.buffer
    }
    
    /// Get the current buffer contents.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer
    }
    
    /// Take ownership of the buffer.
    pub fn into_vec(self) -> Vec<u8> {
        self.buffer
    }
}

impl Default for BinaryEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Binary decoder for efficient deserialization.
pub struct BinaryDecoder<'a> {
    cursor: Cursor<&'a [u8]>,
}

impl<'a> BinaryDecoder<'a> {
    /// Create a new decoder from bytes.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            cursor: Cursor::new(data),
        }
    }
    
    /// Read and validate the header.
    pub fn read_header(&mut self) -> Result<BinaryHeader> {
        let mut header_bytes = [0u8; std::mem::size_of::<BinaryHeader>()];
        self.cursor.read_exact(&mut header_bytes)?;
        
        let header: BinaryHeader = bytemuck::pod_read_unaligned(&header_bytes)
            .context("Failed to parse binary header")?;
        
        // Validate magic bytes
        if &header.magic != MAGIC_BYTES {
            anyhow::bail!("Invalid magic bytes: expected {:?}, got {:?}", 
                MAGIC_BYTES, header.magic);
        }
        
        // Check version
        if header.version > BINARY_FORMAT_VERSION {
            anyhow::bail!("Unsupported binary format version: {}", header.version);
        }
        
        Ok(header)
    }
    
    /// Decode a KV cache block.
    pub fn decode_kv_block(&mut self) -> Result<KvBlockData> {
        let header = self.read_header()?;
        
        if header.msg_type != MessageType::KvBlock as u8 {
            anyhow::bail!("Expected KV block message, got type {}", header.msg_type);
        }
        
        // Read layer and block indices
        let layer_idx = self.read_u32()?;
        let block_idx = self.read_u32()?;
        let token_count = self.read_u32()? as usize;
        
        // Read positions
        let mut token_positions = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            token_positions.push(self.read_u32()?);
        }
        
        // Read saliency scores
        let mut saliency_scores = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            saliency_scores.push(self.read_f32()?);
        }
        
        // Read K data
        let k_len = self.read_u32()? as usize;
        let mut k_data = vec![0u8; k_len];
        self.cursor.read_exact(&mut k_data)?;
        
        // Read V data
        let v_len = self.read_u32()? as usize;
        let mut v_data = vec![0u8; v_len];
        self.cursor.read_exact(&mut v_data)?;
        
        Ok(KvBlockData {
            layer_idx,
            block_idx,
            token_positions,
            saliency_scores,
            k_data,
            v_data,
        })
    }
    
    /// Decode system statistics.
    pub fn decode_system_stats(&mut self) -> Result<SystemStatsData> {
        let header = self.read_header()?;
        
        if header.msg_type != MessageType::SystemStats as u8 {
            anyhow::bail!("Expected system stats message, got type {}", header.msg_type);
        }
        
        Ok(SystemStatsData {
            cache_mb: self.read_f32()?,
            sparsity_savings_mb: self.read_f32()?,
            gpu_layers: self.read_u32()?,
            cpu_layers: self.read_u32()?,
            paging_active: self.read_bool()?,
            hot_tier_bytes: self.read_u64()?,
            warm_tier_bytes: self.read_u64()?,
            cold_tier_bytes: self.read_u64()?,
        })
    }
    
    /// Decode a stream event.
    pub fn decode_stream_event(&mut self) -> Result<StreamEventData> {
        let header = self.read_header()?;
        
        if header.msg_type != MessageType::StreamEvent as u8 {
            anyhow::bail!("Expected stream event message, got type {}", header.msg_type);
        }
        
        // Read event type
        let event_type_byte = self.read_u8()?;
        let event_type = match event_type_byte {
            1 => StreamEventType::Token,
            2 => StreamEventType::Thinking,
            3 => StreamEventType::Done,
            4 => StreamEventType::Error,
            _ => anyhow::bail!("Unknown stream event type: {}", event_type_byte),
        };
        
        match event_type {
            StreamEventType::Token | StreamEventType::Thinking => {
                let text = self.read_string()?;
                Ok(StreamEventData {
                    event_type,
                    text: Some(text),
                    tokens_generated: None,
                    cache_size_tokens: None,
                    cache_ram_mb: None,
                    dms_stats: None,
                    error_message: None,
                })
            }
            StreamEventType::Done => {
                let tokens_generated = self.read_u32()?;
                let cache_size_tokens = self.read_u32()?;
                let cache_ram_mb = self.read_f32()?;
                let has_dms = self.read_bool()?;
                
                let dms_stats = if has_dms {
                    Some(DmsStatsData {
                        tokens_dms: self.read_u32()?,
                        cache_dms: self.read_u32()?,
                        ratio: self.read_f32()?,
                        evicted: self.read_u32()?,
                        interval: self.read_u32()?,
                    })
                } else {
                    None
                };
                
                Ok(StreamEventData {
                    event_type,
                    text: None,
                    tokens_generated: Some(tokens_generated),
                    cache_size_tokens: Some(cache_size_tokens),
                    cache_ram_mb: Some(cache_ram_mb),
                    dms_stats,
                    error_message: None,
                })
            }
            StreamEventType::Error => {
                let error_message = self.read_string()?;
                Ok(StreamEventData {
                    event_type,
                    text: None,
                    tokens_generated: None,
                    cache_size_tokens: None,
                    cache_ram_mb: None,
                    dms_stats: None,
                    error_message: Some(error_message),
                })
            }
        }
    }
    
    /// Read a u8 from the stream.
    fn read_u8(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.cursor.read_exact(&mut buf)?;
        Ok(buf[0])
    }
    
    /// Read a u32 from the stream.
    fn read_u32(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.cursor.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }
    
    /// Read a u64 from the stream.
    fn read_u64(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.cursor.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }
    
    /// Read an f32 from the stream.
    fn read_f32(&mut self) -> Result<f32> {
        let mut buf = [0u8; 4];
        self.cursor.read_exact(&mut buf)?;
        Ok(f32::from_le_bytes(buf))
    }
    
    /// Read a bool from the stream.
    fn read_bool(&mut self) -> Result<bool> {
        let mut buf = [0u8; 1];
        self.cursor.read_exact(&mut buf)?;
        Ok(buf[0] != 0)
    }
    
    /// Read a length-prefixed string from the stream.
    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u32()? as usize;
        let mut buf = vec![0u8; len];
        self.cursor.read_exact(&mut buf)?;
        String::from_utf8(buf).context("Invalid UTF-8 string in binary stream")
    }
}

/// Decoded KV block data.
#[derive(Debug, Clone)]
pub struct KvBlockData {
    pub layer_idx: u32,
    pub block_idx: u32,
    pub token_positions: Vec<u32>,
    pub saliency_scores: Vec<f32>,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
}

/// Decoded system statistics.
#[derive(Debug, Clone)]
pub struct SystemStatsData {
    pub cache_mb: f32,
    pub sparsity_savings_mb: f32,
    pub gpu_layers: u32,
    pub cpu_layers: u32,
    pub paging_active: bool,
    pub hot_tier_bytes: u64,
    pub warm_tier_bytes: u64,
    pub cold_tier_bytes: u64,
}

/// Decoded stream event data.
#[derive(Debug, Clone)]
pub struct StreamEventData {
    /// Event type (token, thinking, done, error).
    pub event_type: StreamEventType,
    /// Text content (for Token/Thinking events).
    pub text: Option<String>,
    /// Tokens generated (for Done event).
    pub tokens_generated: Option<u32>,
    /// Cache size in tokens (for Done event).
    pub cache_size_tokens: Option<u32>,
    /// Cache RAM in MB (for Done event).
    pub cache_ram_mb: Option<f32>,
    /// DMS stats (for Done event).
    pub dms_stats: Option<DmsStatsData>,
    /// Error message (for Error event).
    pub error_message: Option<String>,
}

/// DMS statistics for binary transfer.
#[derive(Debug, Clone)]
pub struct DmsStatsData {
    pub tokens_dms: u32,
    pub cache_dms: u32,
    pub ratio: f32,
    pub evicted: u32,
    pub interval: u32,
}

/// Tauri command for binary KV cache transfer.
#[cfg(feature = "wgpu")]
#[tauri::command]
pub fn get_kv_cache_binary(
    state: std::sync::Arc<crate::state::ModelState>,
    layer_idx: u32,
    block_idx: u32,
) -> Result<Vec<u8>, String> {
    let guard = state.engine.lock().map_err(|e| e.to_string())?;
    
    let engine = guard.as_ref()
        .ok_or_else(|| "No model loaded".to_string())?;
    
    // Get the GPU cache if available
    let gpu_cache = engine.handle.gpu_kv_cache.as_ref()
        .ok_or_else(|| "No GPU cache available".to_string())?;
    
    // Get the block data
    let stats = gpu_cache.stats();
    
    // Encode as binary
    let mut encoder = BinaryEncoder::new();
    
    // For now, return a placeholder with stats
    // In a full implementation, we'd get actual block data
    let bytes = encoder.encode_system_stats(
        stats.vram_used_mb,
        0.0, // sparsity savings
        stats.num_layers as u32,
        0,
        false,
        stats.vram_used_mb as u64 * 1024 * 1024,
        0,
        0,
    );
    
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_encode_decode_system_stats() {
        let mut encoder = BinaryEncoder::new();
        let bytes = encoder.encode_system_stats(
            256.5,
            128.25,
            24,
            4,
            true,
            1024 * 1024 * 100,
            1024 * 1024 * 50,
            1024 * 1024 * 25,
        );
        
        let mut decoder = BinaryDecoder::new(bytes);
        let stats = decoder.decode_system_stats().unwrap();
        
        assert!((stats.cache_mb - 256.5).abs() < 0.01);
        assert!((stats.sparsity_savings_mb - 128.25).abs() < 0.01);
        assert_eq!(stats.gpu_layers, 24);
        assert_eq!(stats.cpu_layers, 4);
        assert!(stats.paging_active);
        assert_eq!(stats.hot_tier_bytes, 1024 * 1024 * 100);
    }
    
    #[test]
    fn test_encode_decode_kv_block() {
        let mut encoder = BinaryEncoder::new();
        let positions = vec![0, 1, 2, 3];
        let saliency = vec![0.1, 0.5, 0.3, 0.9];
        let k_data = vec![1u8; 128];
        let v_data = vec![2u8; 128];
        
        let bytes = encoder.encode_kv_block(0, 0, &positions, &saliency, &k_data, &v_data);
        
        let mut decoder = BinaryDecoder::new(bytes);
        let block = decoder.decode_kv_block().unwrap();
        
        assert_eq!(block.layer_idx, 0);
        assert_eq!(block.block_idx, 0);
        assert_eq!(block.token_positions, positions);
        assert_eq!(block.saliency_scores, saliency);
        assert_eq!(block.k_data, k_data);
        assert_eq!(block.v_data, v_data);
    }
}
