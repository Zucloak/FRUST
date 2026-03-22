//! # Mastery System - Passive Learning with RAG
//!
//! Background "Research & Digest" loop that continuously learns and tracks progress.
//!
//! ## Features
//!
//! - **Mastery Topics**: Configurable knowledge domains (Rust, Python, CUDA, etc.)
//! - **Progress Tracking**: Semantic density measurement per topic
//! - **RAG Pipeline**: Retrieval-Augmented Generation for knowledge ingestion
//! - **Background Crawler**: Headless browser for research
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                     MASTERY SYSTEM                          │
//! ├─────────────────────────────────────────────────────────────┤
//! │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
//! │  │   Mastery     │  │     RAG       │  │   Progress    │   │
//! │  │   Topics      │──│   Pipeline    │──│   Tracker     │   │
//! │  └───────────────┘  └───────────────┘  └───────────────┘   │
//! │          │                  │                  │            │
//! │          v                  v                  v            │
//! │  ┌─────────────────────────────────────────────────────┐   │
//! │  │              Mastery Database                       │   │
//! │  │  • Topic embeddings                                  │   │
//! │  │  • Knowledge chunks                                  │   │
//! │  │  • Progress metrics                                  │   │
//! │  └─────────────────────────────────────────────────────┘   │
//! └─────────────────────────────────────────────────────────────┘
//! ```

pub mod topics;
pub mod rag;
pub mod progress;
pub mod crawler;

pub use topics::{MasteryTopic, TopicRegistry, TopicCategory};
pub use rag::{RagPipeline, KnowledgeChunk, EmbeddingStore};
pub use progress::{ProgressTracker, MasteryProgress, SemanticDensity};
pub use crawler::{ResearchCrawler, CrawlResult, CrawlConfig};

use std::sync::Arc;
use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

/// Mastery system configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteryConfig {
    /// Enable mastery system
    pub enabled: bool,
    /// Background research interval (seconds)
    pub research_interval_secs: u64,
    /// Maximum chunks per topic
    pub max_chunks_per_topic: usize,
    /// Embedding dimension (e.g., 384 for all-MiniLM-L6-v2)
    pub embedding_dim: usize,
    /// Similarity threshold for chunk deduplication
    pub similarity_threshold: f32,
    /// Enable automatic training
    pub auto_train: bool,
    /// Training interval (seconds)
    pub train_interval_secs: u64,
}

impl Default for MasteryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            research_interval_secs: 300, // 5 minutes
            max_chunks_per_topic: 1000,
            embedding_dim: 384,
            similarity_threshold: 0.95,
            auto_train: false,
            train_interval_secs: 3600, // 1 hour
        }
    }
}

/// Mastery system state
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteryState {
    /// Whether the system is running
    pub running: bool,
    /// Active topics (topic_id -> active)
    pub active_topics: HashMap<String, bool>,
    /// Progress per topic
    pub progress: HashMap<String, MasteryProgress>,
    /// Total knowledge chunks
    pub total_chunks: usize,
    /// Last research timestamp
    pub last_research: Option<u64>,
    /// Last training timestamp
    pub last_training: Option<u64>,
}

impl Default for MasteryState {
    fn default() -> Self {
        Self {
            running: false,
            active_topics: HashMap::new(),
            progress: HashMap::new(),
            total_chunks: 0,
            last_research: None,
            last_training: None,
        }
    }
}

/// Main mastery system
pub struct MasterySystem {
    /// Configuration
    config: Arc<RwLock<MasteryConfig>>,
    /// State
    state: Arc<RwLock<MasteryState>>,
    /// Topic registry
    topics: Arc<RwLock<TopicRegistry>>,
    /// RAG pipeline
    rag: Arc<RwLock<RagPipeline>>,
    /// Progress tracker
    progress: Arc<RwLock<ProgressTracker>>,
}

impl MasterySystem {
    /// Create a new mastery system
    pub fn new(config: MasteryConfig) -> Self {
        Self {
            config: Arc::new(RwLock::new(config)),
            state: Arc::new(RwLock::new(MasteryState::default())),
            topics: Arc::new(RwLock::new(TopicRegistry::default())),
            rag: Arc::new(RwLock::new(RagPipeline::new(config.embedding_dim))),
            progress: Arc::new(RwLock::new(ProgressTracker::new())),
        }
    }

    /// Get current state
    pub async fn get_state(&self) -> MasteryState {
        self.state.read().await.clone()
    }

    /// Get configuration
    pub async fn get_config(&self) -> MasteryConfig {
        self.config.read().await.clone()
    }

    /// Update configuration
    pub async fn set_config(&self, config: MasteryConfig) {
        *self.config.write().await = config;
    }

    /// Toggle a topic active/inactive
    pub async fn toggle_topic(&self, topic_id: &str, active: bool) {
        let mut state = self.state.write().await;
        state.active_topics.insert(topic_id.to_string(), active);
    }

    /// Get all topics with their status
    pub async fn get_topics(&self) -> Vec<(MasteryTopic, bool, MasteryProgress)> {
        let topics = self.topics.read().await;
        let state = self.state.read().await;
        let progress = self.progress.read().await;

        topics.list().iter().map(|topic| {
            let active = state.active_topics.get(&topic.id).copied().unwrap_or(false);
            let prog = progress.get(&topic.id).cloned().unwrap_or_default();
            (topic.clone(), active, prog)
        }).collect()
    }

    /// Add a custom topic
    pub async fn add_topic(&self, topic: MasteryTopic) {
        let mut topics = self.topics.write().await;
        topics.register(topic);
    }

    /// Remove a topic
    pub async fn remove_topic(&self, topic_id: &str) {
        let mut topics = self.topics.write().await;
        topics.unregister(topic_id);
    }

    /// Ingest knowledge into a topic
    pub async fn ingest(&self, topic_id: &str, content: &str) -> Result<usize, String> {
        let mut rag = self.rag.write().await;
        let chunks = rag.ingest(topic_id, content).await?;
        
        // Update progress
        let mut progress = self.progress.write().await;
        progress.update_chunks(topic_id, chunks.len());
        
        Ok(chunks.len())
    }

    /// Query knowledge from active topics
    pub async fn query(&self, query: &str, top_k: usize) -> Vec<KnowledgeChunk> {
        let state = self.state.read().await;
        let active_ids: Vec<_> = state.active_topics
            .iter()
            .filter(|(_, &active)| active)
            .map(|(id, _)| id.as_str())
            .collect();

        let rag = self.rag.read().await;
        rag.query_multi(&active_ids, query, top_k).await
    }

    /// Get progress for a specific topic
    pub async fn get_progress(&self, topic_id: &str) -> Option<MasteryProgress> {
        let progress = self.progress.read().await;
        progress.get(topic_id).cloned()
    }

    /// Start the mastery system
    pub async fn start(&self) {
        let mut state = self.state.write().await;
        state.running = true;
    }

    /// Stop the mastery system
    pub async fn stop(&self) {
        let mut state = self.state.write().await;
        state.running = false;
    }
}
