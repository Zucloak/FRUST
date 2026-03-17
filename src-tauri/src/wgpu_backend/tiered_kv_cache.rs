//! # Tiered KV Cache Manager
//!
//! Implements a three-tier KV cache system for low-end devices:
//!
//! ## Hot Tier (VRAM)
//! - Recent tokens and sink tokens (always in GPU memory)
//! - Fastest access for attention computation
//! - Size: Limited by hardware tier (30-70% of total capacity)
//!
//! ## Warm Tier (Pinned RAM)
//! - Less recently used tokens
//! - CPU RAM with fast transfer to GPU
//! - Just-in-time prefetching during decode
//!
//! ## Cold Tier (SSD mmap)
//! - Oldest, least salient tokens
//! - Memory-mapped file on disk
//! - Only used for very long conversations on low-end devices
//!
//! ## Transfer Strategy
//! When a token is needed for attention:
//! 1. Check Hot tier (VRAM) - immediate access
//! 2. Check Warm tier (RAM) - async transfer to Hot
//! 3. Load from Cold tier (SSD) - blocking load to Warm, then to Hot

use anyhow::{Context, Result};
use std::collections::{HashMap, VecDeque, BTreeMap};
use std::sync::Arc;
use std::path::PathBuf;
use std::fs::OpenOptions;
use std::io::{Read, Write, Seek, SeekFrom};
use memmap2::MmapMut;

use super::{WgpuDevice, HardwareTier};

/// Size of a KV cache block in tokens.
/// Each block contains K and V for all heads in one layer.
const BLOCK_SIZE_TOKENS: usize = 64;

/// Unique identifier for a KV cache block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId {
    /// Layer index.
    pub layer: usize,
    /// Block index within the layer.
    pub block: usize,
}

/// A single KV cache block.
#[derive(Debug, Clone)]
pub struct KvBlock {
    /// Token positions in this block (relative to conversation start).
    pub token_positions: Vec<usize>,
    /// Key data: [block_size, num_heads, head_dim] as F16 bytes.
    pub k_data: Vec<u8>,
    /// Value data: [block_size, num_heads, head_dim] as F16 bytes.
    pub v_data: Vec<u8>,
    /// Saliency score (higher = more important).
    pub saliency: f32,
    /// Access count for LRU tracking.
    pub access_count: u32,
    /// Last access timestamp (generation step).
    pub last_access: u64,
}

impl KvBlock {
    /// Create a new block with the given capacity.
    pub fn new(block_size: usize, num_heads: usize, head_dim: usize) -> Self {
        let bytes_per_token = num_heads * head_dim * 2; // F16 = 2 bytes
        Self {
            token_positions: Vec::with_capacity(block_size),
            k_data: vec![0u8; block_size * bytes_per_token],
            v_data: vec![0u8; block_size * bytes_per_token],
            saliency: 0.0,
            access_count: 0,
            last_access: 0,
        }
    }
    
    /// Number of tokens currently in this block.
    pub fn len(&self) -> usize {
        self.token_positions.len()
    }
    
    /// Is this block empty?
    pub fn is_empty(&self) -> bool {
        self.token_positions.is_empty()
    }
    
    /// Is this block full?
    pub fn is_full(&self) -> bool {
        self.token_positions.len() >= BLOCK_SIZE_TOKENS
    }
}

/// Which tier a block currently resides in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheTier {
    /// In GPU VRAM (hot).
    Hot,
    /// In pinned system RAM (warm).
    Warm,
    /// On SSD via mmap (cold).
    Cold,
}

impl std::fmt::Display for KvCacheTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvCacheTier::Hot => write!(f, "Hot (VRAM)"),
            KvCacheTier::Warm => write!(f, "Warm (RAM)"),
            KvCacheTier::Cold => write!(f, "Cold (SSD)"),
        }
    }
}

/// Statistics for the tiered cache.
#[derive(Debug, Clone, Default)]
pub struct TieredCacheStats {
    /// Total blocks in hot tier.
    pub hot_blocks: usize,
    /// Total blocks in warm tier.
    pub warm_blocks: usize,
    /// Total blocks in cold tier.
    pub cold_blocks: usize,
    /// Total tokens cached.
    pub total_tokens: usize,
    /// Hot tier memory usage in bytes.
    pub hot_bytes: u64,
    /// Warm tier memory usage in bytes.
    pub warm_bytes: u64,
    /// Cold tier file size in bytes.
    pub cold_bytes: u64,
    /// Number of tier transfers (hot ↔ warm ↔ cold).
    pub tier_transfers: u64,
    /// Number of cache hits (block found in hot tier).
    pub cache_hits: u64,
    /// Number of cache misses (block needed transfer).
    pub cache_misses: u64,
}

/// The tiered KV cache manager.
pub struct TieredKvCacheManager {
    /// The WebGPU device for hot tier buffers.
    device: Arc<WgpuDevice>,
    /// Hardware configuration.
    hardware_tier: HardwareTier,
    /// Number of transformer layers.
    num_layers: usize,
    /// Number of KV heads per layer.
    num_kv_heads: usize,
    /// Dimension per head.
    head_dim: usize,
    
    // ─── Tier Storage ───────────────────────────────────────────────────────
    
    /// Hot tier: GPU buffers per layer.
    hot_buffers: HashMap<usize, wgpu::Buffer>,
    /// Hot tier: Block metadata per layer.
    hot_blocks: HashMap<usize, Vec<KvBlock>>,
    /// Warm tier: Blocks in pinned RAM.
    warm_blocks: HashMap<BlockId, KvBlock>,
    /// Cold tier: Memory-mapped file for SSD storage.
    cold_storage: Option<ColdStorage>,
    
    // ─── Tracking ────────────────────────────────────────────────────────────
    
    /// Current tier location for each block.
    block_tiers: HashMap<BlockId, KvCacheTier>,
    /// LRU queue for hot tier eviction.
    hot_lru: VecDeque<BlockId>,
    /// LRU queue for warm tier eviction.
    warm_lru: VecDeque<BlockId>,
    /// Maximum blocks in hot tier.
    max_hot_blocks: usize,
    /// Maximum blocks in warm tier.
    max_warm_blocks: usize,
    /// Current generation step (for LRU timestamps).
    current_step: u64,
    /// Statistics.
    stats: TieredCacheStats,
    
    // ─── Configuration ───────────────────────────────────────────────────────
    
    /// Number of sink tokens to always keep in hot tier.
    sink_tokens: usize,
    /// Recent window size to keep in hot tier.
    recent_window: usize,
}

/// Cold storage backed by a memory-mapped file.
struct ColdStorage {
    /// The memory-mapped file.
    mmap: MmapMut,
    /// File path.
    path: PathBuf,
    /// Current write offset in the file.
    write_offset: u64,
    /// Block offset map: BlockId -> file offset.
    block_offsets: HashMap<BlockId, u64>,
}

impl ColdStorage {
    /// Magic bytes for cold storage file identification.
    const MAGIC: &[u8; 4] = b"FKVC";
    /// Current cold storage format version.
    const VERSION: u8 = 1;
    /// Header size: magic (4) + version (1) + reserved (3) = 8 bytes.
    const HEADER_SIZE: u64 = 8;
    
    /// Create a new cold storage with the given capacity.
    fn new(path: PathBuf, capacity: u64) -> Result<Self> {
        // Create or open the file
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)
            .context("Failed to create cold storage file")?;
        
        // Pre-allocate space (add header size)
        let total_capacity = capacity + Self::HEADER_SIZE;
        file.set_len(total_capacity)
            .context("Failed to pre-allocate cold storage")?;
        
        // Memory map the file
        let mut mmap = unsafe { MmapMut::map_mut(&file) }
            .context("Failed to mmap cold storage file")?;
        
        // Write header (magic + version)
        mmap[0..4].copy_from_slice(Self::MAGIC);
        mmap[4] = Self::VERSION;
        mmap[5..8].copy_from_slice(&[0, 0, 0]); // reserved
        
        // Flush header to disk for crash safety
        mmap.flush().context("Failed to flush cold storage header")?;
        
        tracing::info!(
            "Cold storage initialized: {}MB at {:?}",
            total_capacity / (1024 * 1024),
            path
        );
        
        Ok(Self {
            mmap,
            path,
            write_offset: Self::HEADER_SIZE,
            block_offsets: HashMap::new(),
        })
    }
    
    /// Write a block to cold storage with checksum for data integrity.
    fn write_block(&mut self, id: BlockId, k_data: &[u8], v_data: &[u8]) -> Result<()> {
        let offset = self.write_offset;
        // Format: [k_len: u32][v_len: u32][checksum: u32][k_data][v_data]
        let checksum = Self::compute_checksum(k_data, v_data);
        let total_size = 12 + k_data.len() + v_data.len(); // 12 bytes for header
        
        // Ensure we have space
        if offset + total_size as u64 > self.mmap.len() as u64 {
            anyhow::bail!(
                "Cold storage full: {} bytes used, {} bytes needed, {} bytes capacity",
                offset, total_size, self.mmap.len()
            );
        }
        
        // Write: [k_len: u32][v_len: u32][checksum: u32][k_data][v_data]
        let data = &mut self.mmap[..];
        let mut offset_usize = offset as usize;
        
        // Write lengths
        let k_len = k_data.len() as u32;
        let v_len = v_data.len() as u32;
        data[offset_usize..offset_usize + 4].copy_from_slice(&k_len.to_le_bytes());
        offset_usize += 4;
        data[offset_usize..offset_usize + 4].copy_from_slice(&v_len.to_le_bytes());
        offset_usize += 4;
        
        // Write checksum
        data[offset_usize..offset_usize + 4].copy_from_slice(&checksum.to_le_bytes());
        offset_usize += 4;
        
        // Write data
        data[offset_usize..offset_usize + k_data.len()].copy_from_slice(k_data);
        offset_usize += k_data.len();
        data[offset_usize..offset_usize + v_data.len()].copy_from_slice(v_data);
        
        self.write_offset += total_size as u64;
        self.block_offsets.insert(id, offset);
        
        // Periodic flush for crash safety (every 1MB)
        if self.write_offset % (1024 * 1024) < total_size as u64 {
            if let Err(e) = self.mmap.flush() {
                tracing::warn!("Failed to flush cold storage: {}", e);
            }
        }
        
        Ok(())
    }
    
    /// Read a block from cold storage with checksum verification.
    fn read_block(&self, id: BlockId) -> Result<(Vec<u8>, Vec<u8>)> {
        let offset = self.block_offsets.get(&id)
            .copied()
            .context(format!("Block {:?} not found in cold storage", id))?;
        
        let data = &self.mmap[..];
        let mut offset_usize = offset as usize;
        
        // Bounds check
        if offset_usize + 12 > data.len() {
            anyhow::bail!("Corrupted cold storage: block offset out of bounds");
        }
        
        // Read lengths
        let k_len = u32::from_le_bytes(data[offset_usize..offset_usize + 4].try_into().unwrap()) as usize;
        offset_usize += 4;
        let v_len = u32::from_le_bytes(data[offset_usize..offset_usize + 4].try_into().unwrap()) as usize;
        offset_usize += 4;
        
        // Read and verify checksum
        let stored_checksum = u32::from_le_bytes(data[offset_usize..offset_usize + 4].try_into().unwrap());
        offset_usize += 4;
        
        // Bounds check for data
        if offset_usize + k_len + v_len > data.len() {
            anyhow::bail!("Corrupted cold storage: data length out of bounds");
        }
        
        // Read data
        let k_data = data[offset_usize..offset_usize + k_len].to_vec();
        offset_usize += k_len;
        let v_data = data[offset_usize..offset_usize + v_len].to_vec();
        
        // Verify checksum
        let computed_checksum = Self::compute_checksum(&k_data, &v_data);
        if stored_checksum != computed_checksum {
            anyhow::bail!(
                "Cold storage checksum mismatch for block {:?}: expected {}, got {}",
                id, stored_checksum, computed_checksum
            );
        }
        
        Ok((k_data, v_data))
    }
    
    /// Compute a simple checksum for data integrity.
    fn compute_checksum(k_data: &[u8], v_data: &[u8]) -> u32 {
        // Simple FNV-1a hash for checksum
        let mut hash: u32 = 2166136261;
        for byte in k_data.iter().chain(v_data.iter()) {
            hash ^= *byte as u32;
            hash = hash.wrapping_mul(16777619);
        }
        hash
    }
    
    /// Get the current file size.
    fn size(&self) -> u64 {
        self.write_offset
    }
    
    /// Flush all pending writes to disk.
    fn flush(&self) -> Result<()> {
        self.mmap.flush().context("Failed to flush cold storage")
    }
}

impl TieredKvCacheManager {
    /// Create a new tiered KV cache manager.
    pub fn new(
        device: Arc<WgpuDevice>,
        hardware_tier: HardwareTier,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_hot_blocks: usize,
        max_warm_blocks: usize,
        enable_cold_storage: bool,
    ) -> Result<Self> {
        let bytes_per_block = BLOCK_SIZE_TOKENS * num_kv_heads * head_dim * 2; // F16
        
        tracing::info!(
            "TieredKvCache: {} layers, {} heads, {} head_dim, max_hot={} blocks, max_warm={} blocks, cold={}",
            num_layers, num_kv_heads, head_dim, max_hot_blocks, max_warm_blocks, enable_cold_storage
        );
        
        // Create cold storage if enabled
        let cold_storage = if enable_cold_storage {
            let temp_dir = std::env::temp_dir();
            let path = temp_dir.join("frust_kv_cache.bin");
            let capacity = max_warm_blocks as u64 * bytes_per_block as u64 * 2; // Double warm capacity
            Some(ColdStorage::new(path, capacity)?)
        } else {
            None
        };
        
        Ok(Self {
            device,
            hardware_tier,
            num_layers,
            num_kv_heads,
            head_dim,
            hot_buffers: HashMap::new(),
            hot_blocks: HashMap::new(),
            warm_blocks: HashMap::new(),
            cold_storage,
            block_tiers: HashMap::new(),
            hot_lru: VecDeque::new(),
            warm_lru: VecDeque::new(),
            max_hot_blocks,
            max_warm_blocks,
            current_step: 0,
            stats: TieredCacheStats::default(),
            sink_tokens: 4,
            recent_window: 64,
        })
    }
    
    /// Append a new token's K and V data to the cache.
    pub fn append(
        &mut self,
        layer_idx: usize,
        token_pos: usize,
        k_data: &[u8],
        v_data: &[u8],
        saliency: f32,
    ) -> Result<()> {
        let bytes_per_token = self.num_kv_heads * self.head_dim * 2;
        
        // Check if we need a new block (separate from the entry call to avoid borrow issues)
        let need_new_block = self.hot_blocks
            .get(&layer_idx)
            .map_or(true, |blocks| blocks.last().map_or(true, |b| b.is_full()));
        
        // Check if eviction is needed before creating new block
        if need_new_block {
            let current_count = self.hot_block_count();
            if current_count >= self.max_hot_blocks {
                self.evict_from_hot()?;
            }
        }
        
        // Now safely get or create blocks
        let blocks = self.hot_blocks.entry(layer_idx).or_insert_with(Vec::new);
        
        if need_new_block {
            let new_block = KvBlock::new(BLOCK_SIZE_TOKENS, self.num_kv_heads, self.head_dim);
            blocks.push(new_block);
        }
        
        // Add the token to the current block
        if let Some(block) = blocks.last_mut() {
            let token_offset = block.len() * bytes_per_token;
            block.k_data[token_offset..token_offset + k_data.len()].copy_from_slice(k_data);
            block.v_data[token_offset..v_data.len()].copy_from_slice(v_data);
            block.token_positions.push(token_pos);
            block.saliency = block.saliency.max(saliency);
            block.last_access = self.current_step;
            
            // Update stats
            self.stats.total_tokens += 1;
            self.stats.hot_bytes += k_data.len() as u64 * 2; // K + V
        }
        
        // Update GPU buffer
        self.update_hot_buffer(layer_idx)?;
        
        Ok(())
    }
    
    /// Get K and V data for a range of tokens.
    /// Returns None if the data needs to be fetched from a lower tier.
    pub fn get(
        &mut self,
        layer_idx: usize,
        token_start: usize,
        token_count: usize,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        let blocks = match self.hot_blocks.get(&layer_idx) {
            Some(b) => b,
            None => return Ok(None),
        };
        
        let bytes_per_token = self.num_kv_heads * self.head_dim * 2;
        let mut k_result = vec![0u8; token_count * bytes_per_token];
        let mut v_result = vec![0u8; token_count * bytes_per_token];
        
        let mut found_all = true;
        let mut result_offset = 0;
        
        for block in blocks {
            for (i, &pos) in block.token_positions.iter().enumerate() {
                if pos >= token_start && pos < token_start + token_count {
                    // Found the token
                    let src_offset = i * bytes_per_token;
                    let dst_offset = result_offset * bytes_per_token;
                    
                    k_result[dst_offset..dst_offset + bytes_per_token]
                        .copy_from_slice(&block.k_data[src_offset..src_offset + bytes_per_token]);
                    v_result[dst_offset..dst_offset + bytes_per_token]
                        .copy_from_slice(&block.v_data[src_offset..src_offset + bytes_per_token]);
                    
                    result_offset += 1;
                }
            }
            
            if result_offset >= token_count {
                break;
            }
        }
        
        if result_offset < token_count {
            // Some tokens not found in hot tier
            found_all = false;
            self.stats.cache_misses += 1;
        } else {
            self.stats.cache_hits += 1;
        }
        
        if found_all {
            Ok(Some((k_result, v_result)))
        } else {
            Ok(None)
        }
    }
    
    /// Promote a block from warm/cold tier to hot tier.
    pub fn promote_to_hot(&mut self, id: BlockId) -> Result<()> {
        let tier = self.block_tiers.get(&id).copied().unwrap_or(KvCacheTier::Hot);
        
        if tier == KvCacheTier::Hot {
            return Ok(()); // Already in hot tier
        }
        
        // Get the block from warm or cold tier
        let block = if tier == KvCacheTier::Warm {
            self.warm_blocks.remove(&id)
        } else {
            // Load from cold storage
            if let Some(ref storage) = self.cold_storage {
                let (k_data, v_data) = storage.read_block(id)?;
                Some(KvBlock {
                    token_positions: (0..BLOCK_SIZE_TOKENS).collect(), // Simplified
                    k_data,
                    v_data,
                    saliency: 0.0,
                    access_count: 1,
                    last_access: self.current_step,
                })
            } else {
                None
            }
        };
        
        if let Some(block) = block {
            // Make room in hot tier if needed
            while self.hot_block_count() >= self.max_hot_blocks {
                self.evict_from_hot()?;
            }
            
            // Add to hot tier
            let blocks = self.hot_blocks.entry(id.layer).or_insert_with(Vec::new);
            blocks.push(block);
            
            // Update tracking
            self.block_tiers.insert(id, KvCacheTier::Hot);
            self.hot_lru.push_back(id);
            self.stats.tier_transfers += 1;
            
            // Update GPU buffer
            self.update_hot_buffer(id.layer)?;
        }
        
        Ok(())
    }
    
    /// Evict the least recently used block from hot tier to warm tier.
    fn evict_from_hot(&mut self) -> Result<()> {
        // Find the LRU block that's not a sink token
        let mut evict_id = None;
        
        while let Some(id) = self.hot_lru.pop_front() {
            if let Some(blocks) = self.hot_blocks.get(&id.layer) {
                if let Some(block) = blocks.get(id.block) {
                    // Don't evict sink tokens or recent window
                    let min_pos = block.token_positions.first().copied().unwrap_or(0);
                    if min_pos >= self.sink_tokens && min_pos < self.stats.total_tokens - self.recent_window {
                        evict_id = Some(id);
                        break;
                    }
                }
            }
        }
        
        if let Some(id) = evict_id {
            // Move block from hot to warm
            if let Some(blocks) = self.hot_blocks.get_mut(&id.layer) {
                if id.block < blocks.len() {
                    let block = blocks.remove(id.block);
                    
                    // Check if warm tier is full
                    if self.warm_blocks.len() >= self.max_warm_blocks {
                        self.evict_from_warm()?;
                    }
                    
                    // Add to warm tier
                    self.warm_blocks.insert(id, block.clone());
                    self.warm_lru.push_back(id);
                    self.block_tiers.insert(id, KvCacheTier::Warm);
                    
                    // Update stats
                    let block_bytes = block.k_data.len() as u64 + block.v_data.len() as u64;
                    self.stats.hot_bytes -= block_bytes;
                    self.stats.warm_bytes += block_bytes;
                    self.stats.tier_transfers += 1;
                    
                    tracing::debug!("Evicted block {:?} from hot to warm tier", id);
                }
            }
        }
        
        Ok(())
    }
    
    /// Evict the least recently used block from warm tier to cold tier.
    fn evict_from_warm(&mut self) -> Result<()> {
        if self.cold_storage.is_none() {
            // No cold storage, just drop the block
            if let Some(id) = self.warm_lru.pop_front() {
                self.warm_blocks.remove(&id);
                self.block_tiers.remove(&id);
            }
            return Ok(());
        }
        
        // Find LRU block
        let mut evict_id = None;
        
        while let Some(id) = self.warm_lru.pop_front() {
            if self.warm_blocks.contains_key(&id) {
                evict_id = Some(id);
                break;
            }
        }
        
        if let Some(id) = evict_id {
            if let Some(block) = self.warm_blocks.remove(&id) {
                // Write to cold storage
                if let Some(ref mut storage) = self.cold_storage {
                    storage.write_block(id, &block.k_data, &block.v_data)?;
                    
                    // Update tracking
                    self.block_tiers.insert(id, KvCacheTier::Cold);
                    
                    // Update stats
                    let block_bytes = block.k_data.len() as u64 + block.v_data.len() as u64;
                    self.stats.warm_bytes -= block_bytes;
                    self.stats.cold_bytes = storage.size();
                    self.stats.tier_transfers += 1;
                    
                    tracing::debug!("Evicted block {:?} from warm to cold tier", id);
                }
            }
        }
        
        Ok(())
    }
    
    /// Update the GPU buffer for a layer.
    fn update_hot_buffer(&mut self, layer_idx: usize) -> Result<()> {
        let blocks = match self.hot_blocks.get(&layer_idx) {
            Some(b) => b,
            None => return Ok(()),
        };
        
        // Calculate total size needed
        let total_tokens: usize = blocks.iter().map(|b| b.len()).sum();
        let bytes_per_token = self.num_kv_heads * self.head_dim * 2;
        let total_bytes = total_tokens * bytes_per_token;
        
        // Create or resize buffer if needed
        let buffer = self.hot_buffers.entry(layer_idx).or_insert_with(|| {
            self.device.create_buffer(total_bytes as u64, Some(&format!("KV_L{}", layer_idx)))
        });
        
        // Write all block data to the buffer
        let mut all_k = Vec::with_capacity(total_bytes);
        let mut all_v = Vec::with_capacity(total_bytes);
        
        for block in blocks {
            all_k.extend_from_slice(&block.k_data[..block.len() * bytes_per_token]);
            all_v.extend_from_slice(&block.v_data[..block.len() * bytes_per_token]);
        }
        
        self.device.write_buffer(buffer, 0, &all_k);
        // Note: V data would need a separate buffer or interleaved storage
        
        self.stats.hot_blocks = self.hot_block_count();
        
        Ok(())
    }
    
    /// Count total blocks in hot tier.
    fn hot_block_count(&self) -> usize {
        self.hot_blocks.values().map(|b| b.len()).sum()
    }
    
    /// Reset the cache for a new conversation.
    pub fn reset(&mut self) {
        self.hot_buffers.clear();
        self.hot_blocks.clear();
        self.warm_blocks.clear();
        self.block_tiers.clear();
        self.hot_lru.clear();
        self.warm_lru.clear();
        self.current_step = 0;
        self.stats = TieredCacheStats::default();
        
        // Reset cold storage
        if let Some(ref mut storage) = self.cold_storage {
            storage.write_offset = 0;
            storage.block_offsets.clear();
        }
        
        tracing::info!("Tiered KV cache reset");
    }
    
    /// Get current statistics.
    pub fn stats(&self) -> &TieredCacheStats {
        &self.stats
    }
    
    /// Increment the generation step (for LRU tracking).
    pub fn step(&mut self) {
        self.current_step += 1;
    }
    
    /// Get the GPU buffer for a layer (for compute operations).
    pub fn get_hot_buffer(&self, layer_idx: usize) -> Option<&wgpu::Buffer> {
        self.hot_buffers.get(&layer_idx)
    }
    
    /// Check if sparsification is needed based on memory pressure.
    pub fn needs_sparsification(&self) -> bool {
        match self.hardware_tier {
            HardwareTier::Integrated => self.hot_block_count() > self.max_hot_blocks / 2,
            HardwareTier::LowEnd => self.hot_block_count() > self.max_hot_blocks * 3 / 4,
            _ => false,
        }
    }
    
    /// Apply sparsification by evicting low-saliency blocks.
    pub fn sparsify(&mut self, eviction_ratio: f64) -> usize {
        let mut evicted = 0;
        let target_evictions = (self.hot_block_count() as f64 * eviction_ratio) as usize;
        
        // Collect blocks with their saliency scores
        let mut block_scores: Vec<(BlockId, f32)> = Vec::new();
        
        for (layer, blocks) in &self.hot_blocks {
            for (block_idx, block) in blocks.iter().enumerate() {
                let min_pos = block.token_positions.first().copied().unwrap_or(0);
                // Don't evict sink tokens
                if min_pos >= self.sink_tokens {
                    block_scores.push((BlockId { layer: *layer, block: block_idx }, block.saliency));
                }
            }
        }
        
        // Sort by saliency (ascending - evict lowest first)
        block_scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        
        // Evict the lowest saliency blocks
        for (id, _) in block_scores.into_iter().take(target_evictions) {
            if self.evict_block_by_id(id).is_ok() {
                evicted += 1;
            }
        }
        
        tracing::info!("Sparsification evicted {} blocks", evicted);
        evicted
    }
    
    /// Evict a specific block by ID.
    fn evict_block_by_id(&mut self, id: BlockId) -> Result<()> {
        if let Some(blocks) = self.hot_blocks.get_mut(&id.layer) {
            if id.block < blocks.len() {
                let block = blocks.remove(id.block);
                
                // Move to warm tier
                if self.warm_blocks.len() >= self.max_warm_blocks {
                    self.evict_from_warm()?;
                }
                
                self.warm_blocks.insert(id, block);
                self.block_tiers.insert(id, KvCacheTier::Warm);
                self.stats.tier_transfers += 1;
                
                return Ok(());
            }
        }
        anyhow::bail!("Block not found: {:?}", id)
    }
}

impl Drop for TieredKvCacheManager {
    fn drop(&mut self) {
        // Clean up cold storage file
        if let Some(ref storage) = self.cold_storage {
            let _ = std::fs::remove_file(&storage.path);
        }
    }
}
