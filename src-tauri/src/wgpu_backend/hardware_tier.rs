//! # Hardware Tier Detection and Management
//!
//! Detects GPU capabilities and configures memory management strategies
//! optimized for different hardware tiers:
//!
//! ## Tier 0: Integrated Graphics (iGPU)
//! - Intel UHD/Iris Graphics, AMD Radeon Vega/RDNA APUs
//! - Unified memory architecture (CPU RAM = GPU VRAM)
//! - Strategy: Use MAP_READ|MAP_WRITE buffers to share memory
//!
//! ## Tier 1: Low-End Discrete (2-4GB VRAM)
//! - GT 1030, GTX 1050, RX 550, etc.
//! - Limited VRAM requires aggressive KV cache offloading
//! - Strategy: Tiered KV cache with RAM overflow
//!
//! ## Tier 2: Mid-Range (4-8GB VRAM)
//! - GTX 1660, RTX 3060, RX 6600, etc.
//! - Standard operation with sparsification
//!
//! ## Tier 3: High-End (8GB+ VRAM)
//! - RTX 3070+, RX 6800+, etc.
//! - Full KV cache in VRAM, no offloading needed

use wgpu::{Device, Adapter, AdapterInfo, DeviceType, Features, BufferUsages, BufferDescriptor};

/// Hardware tier classification for memory management.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTier {
    /// Integrated graphics (Intel/AMD APUs) - unified memory
    Integrated,
    /// Low-end discrete GPU (2-4GB VRAM)
    LowEnd,
    /// Mid-range GPU (4-8GB VRAM)
    MidRange,
    /// High-end GPU (8GB+ VRAM)
    HighEnd,
}

impl HardwareTier {
    /// Returns true if this tier benefits from unified memory optimizations.
    pub fn use_unified_memory(&self) -> bool {
        matches!(self, HardwareTier::Integrated)
    }
    
    /// Returns true if this tier requires KV cache offloading.
    pub fn requires_kv_offloading(&self) -> bool {
        matches!(self, HardwareTier::Integrated | HardwareTier::LowEnd)
    }
    
    /// Returns the recommended KV cache budget in bytes.
    pub fn kv_cache_budget(&self, total_vram: u64) -> u64 {
        match self {
            HardwareTier::Integrated => {
                // For iGPU, reserve only 25% of "VRAM" (actually shared RAM)
                // Leave the rest for model weights and system
                (total_vram as f64 * 0.25) as u64
            }
            HardwareTier::LowEnd => {
                // For 2-4GB cards, use 50% for KV cache
                (total_vram as f64 * 0.50) as u64
            }
            HardwareTier::MidRange => {
                // For 4-8GB cards, use 60% for KV cache
                (total_vram as f64 * 0.60) as u64
            }
            HardwareTier::HighEnd => {
                // For 8GB+ cards, use 70% for KV cache
                (total_vram as f64 * 0.70) as u64
            }
        }
    }
    
    /// Returns the recommended sparsification eviction ratio.
    pub fn default_eviction_ratio(&self) -> f64 {
        match self {
            HardwareTier::Integrated => 0.50,  // Aggressive eviction
            HardwareTier::LowEnd => 0.40,
            HardwareTier::MidRange => 0.30,
            HardwareTier::HighEnd => 0.20,
        }
    }
    
    /// Returns the maximum sequence length to support.
    pub fn max_sequence_length(&self) -> usize {
        match self {
            HardwareTier::Integrated => 2048,
            HardwareTier::LowEnd => 4096,
            HardwareTier::MidRange => 8192,
            HardwareTier::HighEnd => 16384,
        }
    }
}

/// Detected hardware capabilities.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    /// The detected hardware tier.
    pub tier: HardwareTier,
    /// GPU adapter information.
    pub adapter_info: AdapterInfo,
    /// Estimated total VRAM in bytes (for iGPU, this is shared RAM estimate).
    pub total_vram: u64,
    /// Whether the GPU supports F16 operations.
    pub supports_f16: bool,
    /// Whether the GPU supports subgroups (for optimized reductions).
    pub supports_subgroups: bool,
    /// Maximum storage buffer binding size.
    pub max_storage_buffer_size: u64,
    /// Maximum buffer size.
    pub max_buffer_size: u64,
}

impl HardwareProfile {
    /// Detect hardware profile from adapter information.
    pub fn from_adapter(adapter: &Adapter, adapter_info: &AdapterInfo) -> Self {
        let limits = adapter.limits();
        let features = adapter.features();
        
        // Estimate VRAM based on device type and adapter name
        let (tier, total_vram) = Self::classify_device(adapter_info, &limits);
        
        tracing::info!(
            "Hardware Profile: {:?} detected for {} ({:?})",
            tier,
            adapter_info.name,
            adapter_info.device_type
        );
        
        Self {
            tier,
            adapter_info: adapter_info.clone(),
            total_vram,
            supports_f16: features.contains(Features::SHADER_F16),
            // Subgroup support check - use SUBGROUP_VERTEX as proxy in wgpu 0.20
            supports_subgroups: features.contains(Features::SUBGROUP_VERTEX)
                || features.contains(Features::SUBGROUP_BARRIER),
            max_storage_buffer_size: limits.max_storage_buffer_binding_size as u64,
            max_buffer_size: limits.max_buffer_size,
        }
    }
    
    /// Classify device into tier based on adapter info and limits.
    fn classify_device(info: &AdapterInfo, limits: &wgpu::Limits) -> (HardwareTier, u64) {
        match info.device_type {
            DeviceType::IntegratedGpu => {
                // Integrated GPU - estimate based on max buffer size
                // Typically shares system RAM, but we limit to a reasonable portion
                let estimated_vram = Self::estimate_igpu_memory(limits);
                (HardwareTier::Integrated, estimated_vram)
            }
            DeviceType::DiscreteGpu => {
                // Discrete GPU - estimate based on adapter name and limits
                let estimated_vram = Self::estimate_discrete_vram(info, limits);
                let tier = if estimated_vram >= 8 * 1024 * 1024 * 1024 {
                    HardwareTier::HighEnd
                } else if estimated_vram >= 4 * 1024 * 1024 * 1024 {
                    HardwareTier::MidRange
                } else {
                    HardwareTier::LowEnd
                };
                (tier, estimated_vram)
            }
            DeviceType::VirtualGpu => {
                // Virtual GPU - assume low-end
                (HardwareTier::LowEnd, 2 * 1024 * 1024 * 1024)
            }
            DeviceType::Cpu => {
                // CPU fallback - treat as integrated
                (HardwareTier::Integrated, 4 * 1024 * 1024 * 1024)
            }
            _ => {
                // Unknown - assume low-end for safety
                (HardwareTier::LowEnd, 2 * 1024 * 1024 * 1024)
            }
        }
    }
    
    /// Estimate iGPU memory based on buffer limits.
    fn estimate_igpu_memory(limits: &wgpu::Limits) -> u64 {
        // iGPUs share system RAM, but we estimate based on what's usable
        // Typically 25-50% of system RAM is available for GPU use
        // We use max_buffer_size as a proxy for available memory
        let max_buf = limits.max_buffer_size;
        
        // Cap at 8GB for iGPUs (most systems have 16-32GB RAM)
        max_buf.min(8 * 1024 * 1024 * 1024)
    }
    
    /// Estimate discrete GPU VRAM based on adapter name and limits.
    fn estimate_discrete_vram(info: &AdapterInfo, limits: &wgpu::Limits) -> u64 {
        let name_lower = info.name.to_lowercase();
        
        // Try to detect from name patterns
        // NVIDIA patterns
        if name_lower.contains("rtx 4090") || name_lower.contains("rtx 4080") {
            return 24 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("rtx 4070") || name_lower.contains("rtx 3090") || name_lower.contains("rtx 3080") {
            return 12 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("rtx 4060") || name_lower.contains("rtx 3070") || name_lower.contains("rtx 3060") {
            return 8 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("rtx 3050") || name_lower.contains("gtx 1660") || name_lower.contains("gtx 1650") {
            return 4 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("gt 1030") || name_lower.contains("gtx 1050") {
            return 2 * 1024 * 1024 * 1024;
        }
        
        // AMD patterns
        if name_lower.contains("rx 7900") || name_lower.contains("rx 6900") || name_lower.contains("rx 6800") {
            return 16 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("rx 6700") || name_lower.contains("rx 6750") {
            return 10 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("rx 6600") || name_lower.contains("rx 5600") {
            return 8 * 1024 * 1024 * 1024;
        }
        if name_lower.contains("rx 550") || name_lower.contains("rx 560") || name_lower.contains("rx 570") {
            return 4 * 1024 * 1024 * 1024;
        }
        
        // Fallback: use max buffer size as a lower bound
        // Assume at least 2GB for any discrete GPU
        limits.max_buffer_size.max(2 * 1024 * 1024 * 1024)
    }
}

/// Buffer creation strategy based on hardware tier.
#[derive(Debug, Clone)]
pub enum BufferStrategy {
    /// Standard GPU-only buffer (discrete GPU).
    GpuOnly,
    /// Unified memory buffer with CPU mapping (iGPU).
    UnifiedMemory,
}

impl BufferStrategy {
    /// Create a buffer with the appropriate strategy.
    pub fn create_buffer(
        &self,
        device: &Device,
        size: u64,
        label: Option<&str>,
        read_only: bool,
    ) -> wgpu::Buffer {
        match self {
            BufferStrategy::GpuOnly => {
                // Standard GPU buffer - no CPU access
                device.create_buffer(&BufferDescriptor {
                    label,
                    size,
                    usage: BufferUsages::STORAGE
                        | BufferUsages::COPY_DST
                        | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            }
            BufferStrategy::UnifiedMemory => {
                // Unified memory buffer - CPU can read/write directly
                // This avoids data duplication on iGPUs
                let mut usage = BufferUsages::STORAGE
                    | BufferUsages::COPY_DST
                    | BufferUsages::COPY_SRC;
                
                if !read_only {
                    usage |= BufferUsages::MAP_READ | BufferUsages::MAP_WRITE;
                } else {
                    usage |= BufferUsages::MAP_READ;
                }
                
                device.create_buffer(&BufferDescriptor {
                    label,
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            }
        }
    }
}

/// Configuration for hardware-aware memory management.
#[derive(Debug, Clone)]
pub struct HardwareConfig {
    /// The hardware profile.
    pub profile: HardwareProfile,
    /// Buffer creation strategy.
    pub buffer_strategy: BufferStrategy,
    /// KV cache configuration.
    pub kv_cache_config: KvCacheConfig,
}

/// KV cache configuration based on hardware tier.
#[derive(Debug, Clone)]
pub struct KvCacheConfig {
    /// Maximum tokens to keep in VRAM (hot tier).
    pub hot_tier_tokens: usize,
    /// Maximum tokens to keep in RAM (warm tier).
    pub warm_tier_tokens: usize,
    /// Whether to enable SSD offloading (cold tier).
    pub enable_ssd_offload: bool,
    /// Eviction ratio for sparsification.
    pub eviction_ratio: f64,
    /// Number of sink tokens to always keep.
    pub sink_tokens: usize,
}

impl KvCacheConfig {
    /// Create KV cache config for a hardware tier.
    pub fn for_tier(tier: HardwareTier, vram_budget: u64, num_layers: usize, num_heads: usize, head_dim: usize) -> Self {
        // Calculate bytes per token per layer: K + V = 2 * num_heads * head_dim * sizeof(f16)
        let bytes_per_token_per_layer = 2 * num_heads * head_dim * 2; // f16 = 2 bytes
        let bytes_per_token = bytes_per_token_per_layer * num_layers;
        
        // Calculate max tokens that fit in VRAM budget
        let max_vram_tokens = (vram_budget / bytes_per_token as u64) as usize;
        
        match tier {
            HardwareTier::Integrated => {
                // For iGPU: small hot tier, large warm tier
                Self {
                    hot_tier_tokens: (max_vram_tokens as f64 * 0.3) as usize,
                    warm_tier_tokens: (max_vram_tokens as f64 * 0.7) as usize,
                    enable_ssd_offload: true,
                    eviction_ratio: 0.50,
                    sink_tokens: 4,
                }
            }
            HardwareTier::LowEnd => {
                // For low-end: medium hot tier, medium warm tier
                Self {
                    hot_tier_tokens: (max_vram_tokens as f64 * 0.5) as usize,
                    warm_tier_tokens: (max_vram_tokens as f64 * 0.5) as usize,
                    enable_ssd_offload: true,
                    eviction_ratio: 0.40,
                    sink_tokens: 4,
                }
            }
            HardwareTier::MidRange => {
                // For mid-range: mostly in VRAM
                Self {
                    hot_tier_tokens: max_vram_tokens,
                    warm_tier_tokens: 0,
                    enable_ssd_offload: false,
                    eviction_ratio: 0.30,
                    sink_tokens: 8,
                }
            }
            HardwareTier::HighEnd => {
                // For high-end: everything in VRAM
                Self {
                    hot_tier_tokens: max_vram_tokens,
                    warm_tier_tokens: 0,
                    enable_ssd_offload: false,
                    eviction_ratio: 0.20,
                    sink_tokens: 8,
                }
            }
        }
    }
}

impl HardwareConfig {
    /// Create hardware configuration from adapter.
    pub fn from_adapter(adapter: &Adapter, adapter_info: &AdapterInfo, num_layers: usize, num_heads: usize, head_dim: usize) -> Self {
        let profile = HardwareProfile::from_adapter(adapter, adapter_info);
        
        let buffer_strategy = if profile.tier.use_unified_memory() {
            BufferStrategy::UnifiedMemory
        } else {
            BufferStrategy::GpuOnly
        };
        
        let kv_budget = profile.tier.kv_cache_budget(profile.total_vram);
        let kv_cache_config = KvCacheConfig::for_tier(
            profile.tier,
            kv_budget,
            num_layers,
            num_heads,
            head_dim,
        );
        
        tracing::info!(
            "Hardware Config: tier={:?}, vram={:.1}GB, buffer_strategy={:?}, kv_hot={}, kv_warm={}, eviction={:.0}%",
            profile.tier,
            profile.total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            buffer_strategy,
            kv_cache_config.hot_tier_tokens,
            kv_cache_config.warm_tier_tokens,
            kv_cache_config.eviction_ratio * 100.0
        );
        
        Self {
            profile,
            buffer_strategy,
            kv_cache_config,
        }
    }
}
