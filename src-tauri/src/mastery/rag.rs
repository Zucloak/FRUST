//! # RAG Pipeline - Retrieval-Augmented Generation
//!
//! Implements knowledge ingestion, embedding, and retrieval.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

/// A chunk of knowledge with embedding
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeChunk {
    /// Unique chunk ID
    pub id: String,
    /// Topic this chunk belongs to
    pub topic_id: String,
    /// The text content
    pub content: String,
    /// Embedding vector
    pub embedding: Vec<f32>,
    /// Source URL (if applicable)
    pub source: Option<String>,
    /// Creation timestamp
    pub created_at: u64,
    /// Last accessed timestamp
    pub accessed_at: u64,
    /// Access count
    pub access_count: u32,
}

impl KnowledgeChunk {
    /// Create a new chunk
    pub fn new(topic_id: impl Into<String>, content: impl Into<String>) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            topic_id: topic_id.into(),
            content: content.into(),
            embedding: Vec::new(),
            source: None,
            created_at: now,
            accessed_at: now,
            access_count: 0,
        }
    }

    /// Set source
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Set embedding
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = embedding;
        self
    }

    /// Mark as accessed
    pub fn touch(&mut self) {
        self.accessed_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.access_count += 1;
    }
}

/// Embedding store for vector similarity search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingStore {
    /// Embedding dimension
    pub dim: usize,
    /// All chunks indexed by ID
    chunks: HashMap<String, KnowledgeChunk>,
    /// Topic -> chunk IDs mapping
    topic_index: HashMap<String, Vec<String>>,
    /// Similarity threshold for deduplication
    similarity_threshold: f32,
}

impl EmbeddingStore {
    /// Create a new embedding store
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            chunks: HashMap::new(),
            topic_index: HashMap::new(),
            similarity_threshold: 0.95,
        }
    }

    /// Set similarity threshold
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.similarity_threshold = threshold;
        self
    }

    /// Add a chunk to the store
    pub fn add(&mut self, chunk: KnowledgeChunk) -> bool {
        // Check for duplicates using cosine similarity
        if !chunk.embedding.is_empty() {
            for existing in self.chunks.values() {
                if existing.topic_id == chunk.topic_id && !existing.embedding.is_empty() {
                    let sim = cosine_similarity(&chunk.embedding, &existing.embedding);
                    if sim > self.similarity_threshold {
                        return false; // Duplicate detected
                    }
                }
            }
        }

        let topic_id = chunk.topic_id.clone();
        let chunk_id = chunk.id.clone();
        
        // Add to chunks
        self.chunks.insert(chunk_id.clone(), chunk);
        
        // Add to topic index
        self.topic_index
            .entry(topic_id)
            .or_insert_with(Vec::new)
            .push(chunk_id);
        
        true
    }

    /// Remove a chunk
    pub fn remove(&mut self, chunk_id: &str) -> Option<KnowledgeChunk> {
        let chunk = self.chunks.remove(chunk_id)?;
        
        // Remove from topic index
        if let Some(ids) = self.topic_index.get_mut(&chunk.topic_id) {
            ids.retain(|id| id != chunk_id);
        }
        
        Some(chunk)
    }

    /// Get a chunk by ID
    pub fn get(&self, chunk_id: &str) -> Option<&KnowledgeChunk> {
        self.chunks.get(chunk_id)
    }

    /// Get all chunks for a topic
    pub fn by_topic(&self, topic_id: &str) -> Vec<&KnowledgeChunk> {
        self.topic_index
            .get(topic_id)
            .map(|ids| ids.iter().filter_map(|id| self.chunks.get(id)).collect())
            .unwrap_or_default()
    }

    /// Search for similar chunks
    pub fn search(&self, query_embedding: &[f32], top_k: usize, topic_ids: Option<&[String]>) -> Vec<(&KnowledgeChunk, f32)> {
        let mut results: Vec<(&KnowledgeChunk, f32)> = self.chunks
            .values()
            .filter(|chunk| {
                // Filter by topic if specified
                if let Some(topics) = topic_ids {
                    topics.contains(&chunk.topic_id)
                } else {
                    true
                }
            })
            .filter(|chunk| !chunk.embedding.is_empty())
            .map(|chunk| {
                let sim = cosine_similarity(query_embedding, &chunk.embedding);
                (chunk, sim)
            })
            .filter(|(_, sim)| *sim > 0.0)
            .collect();

        // Sort by similarity descending
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        results
    }

    /// Get chunk count
    pub fn count(&self) -> usize {
        self.chunks.len()
    }

    /// Get chunk count for a topic
    pub fn count_topic(&self, topic_id: &str) -> usize {
        self.topic_index.get(topic_id).map(|v| v.len()).unwrap_or(0)
    }

    /// Clear all chunks for a topic
    pub fn clear_topic(&mut self, topic_id: &str) {
        if let Some(chunk_ids) = self.topic_index.remove(topic_id) {
            for id in chunk_ids {
                self.chunks.remove(&id);
            }
        }
    }
}

/// RAG Pipeline for knowledge ingestion and retrieval
#[derive(Debug)]
pub struct RagPipeline {
    /// Embedding dimension
    embedding_dim: usize,
    /// Embedding store
    store: Arc<RwLock<EmbeddingStore>>,
    /// Chunk size in characters
    chunk_size: usize,
    /// Chunk overlap in characters
    chunk_overlap: usize,
}

impl RagPipeline {
    /// Create a new RAG pipeline
    pub fn new(embedding_dim: usize) -> Self {
        Self {
            embedding_dim,
            store: Arc::new(RwLock::new(EmbeddingStore::new(embedding_dim))),
            chunk_size: 512,
            chunk_overlap: 64,
        }
    }

    /// Set chunk size
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size;
        self
    }

    /// Set chunk overlap
    pub fn with_chunk_overlap(mut self, overlap: usize) -> Self {
        self.chunk_overlap = overlap;
        self
    }

    /// Ingest content into the pipeline
    pub async fn ingest(&mut self, topic_id: &str, content: &str) -> Result<Vec<KnowledgeChunk>, String> {
        // Split content into chunks
        let text_chunks = self.chunk_text(content);
        
        // Create knowledge chunks with embeddings
        let mut chunks = Vec::new();
        for text in text_chunks {
            let mut chunk = KnowledgeChunk::new(topic_id, text);
            
            // Generate embedding (placeholder - in production, use actual embedding model)
            let embedding = self.generate_embedding(&chunk.content).await;
            chunk.embedding = embedding;
            
            chunks.push(chunk);
        }

        // Add to store
        let mut store = self.store.write().await;
        let added: Vec<_> = chunks.into_iter().filter(|c| store.add(c.clone())).collect();
        
        Ok(added)
    }

    /// Ingest from URL (placeholder for crawler integration)
    pub async fn ingest_url(&mut self, topic_id: &str, url: &str, content: &str) -> Result<KnowledgeChunk, String> {
        let mut chunk = KnowledgeChunk::new(topic_id, content)
            .with_source(url);
        
        let embedding = self.generate_embedding(&chunk.content).await;
        chunk.embedding = embedding;
        
        let mut store = self.store.write().await;
        if store.add(chunk.clone()) {
            Ok(chunk)
        } else {
            Err("Duplicate content detected".to_string())
        }
    }

    /// Query for relevant chunks
    pub async fn query(&self, query: &str, top_k: usize, topic_ids: Option<&[String]>) -> Vec<KnowledgeChunk> {
        let query_embedding = self.generate_embedding(query).await;
        
        let store = self.store.read().await;
        let results = store.search(&query_embedding, top_k, topic_ids);
        
        // Touch accessed chunks
        drop(store);
        let mut store = self.store.write().await;
        
        results.into_iter().map(|(chunk, _sim)| {
            if let Some(c) = store.get_mut(&chunk.id) {
                c.touch();
                c.clone()
            } else {
                chunk.clone()
            }
        }).collect()
    }

    /// Get all chunks for a topic
    pub async fn get_topic_chunks(&self, topic_id: &str) -> Vec<KnowledgeChunk> {
        let store = self.store.read().await;
        store.by_topic(topic_id).into_iter().cloned().collect()
    }

    /// Get chunk count
    pub async fn chunk_count(&self) -> usize {
        self.store.read().await.count()
    }

    /// Get chunk count for a topic
    pub async fn topic_chunk_count(&self, topic_id: &str) -> usize {
        self.store.read().await.count_topic(topic_id)
    }

    /// Clear all chunks for a topic
    pub async fn clear_topic(&self, topic_id: &str) {
        self.store.write().await.clear_topic(topic_id);
    }

    /// Split text into overlapping chunks
    fn chunk_text(&self, text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let len = chars.len();
        
        if len <= self.chunk_size {
            return vec![text.to_string()];
        }
        
        let mut start = 0;
        while start < len {
            let end = (start + self.chunk_size).min(len);
            
            // Try to break at word boundary
            let mut break_point = end;
            if end < len {
                for i in (start..end).rev() {
                    if chars[i].is_whitespace() {
                        break_point = i;
                        break;
                    }
                }
            }
            
            let chunk: String = chars[start..break_point].iter().collect();
            if !chunk.trim().is_empty() {
                chunks.push(chunk.trim().to_string());
            }
            
            start = break_point + self.chunk_overlap;
            if break_point == end {
                start = end.saturating_sub(self.chunk_overlap);
            }
        }
        
        chunks
    }

    /// Generate embedding for text (placeholder)
    /// In production, this would use an actual embedding model
    async fn generate_embedding(&self, text: &str) -> Vec<f32> {
        // Placeholder: simple hash-based pseudo-embedding
        // In production, use a real embedding model like:
        // - all-MiniLM-L6-v2 (384 dim)
        // - bge-small-en (384 dim)
        // - OpenAI text-embedding-ada-002 (1536 dim)
        
        let mut embedding = vec![0.0f32; self.embedding_dim];
        
        // Simple character frequency based pseudo-embedding
        // This is NOT a real embedding - just for demonstration
        let bytes = text.as_bytes();
        for (i, &byte) in bytes.iter().cycle().take(self.embedding_dim * 4).enumerate() {
            let idx = i % self.embedding_dim;
            embedding[idx] += (byte as f32) / 255.0;
        }
        
        // Normalize
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in &mut embedding {
                *val /= norm;
            }
        }
        
        embedding
    }
}

/// Compute cosine similarity between two vectors
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    
    if norm_a > 0.0 && norm_b > 0.0 {
        dot / (norm_a * norm_b)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_creation() {
        let chunk = KnowledgeChunk::new("rust", "Rust is a systems programming language.");
        assert_eq!(chunk.topic_id, "rust");
        assert!(!chunk.content.is_empty());
    }

    #[test]
    fn test_embedding_store() {
        let mut store = EmbeddingStore::new(384);
        
        let chunk1 = KnowledgeChunk::new("rust", "Rust content")
            .with_embedding(vec![0.1; 384]);
        let chunk2 = KnowledgeChunk::new("python", "Python content")
            .with_embedding(vec![0.2; 384]);
        
        assert!(store.add(chunk1));
        assert!(store.add(chunk2));
        assert_eq!(store.count(), 2);
    }

    #[test]
    fn test_chunk_text() {
        let pipeline = RagPipeline::new(384)
            .with_chunk_size(100)
            .with_chunk_overlap(20);
        
        let text = "This is a test. ".repeat(20);
        let chunks = pipeline.chunk_text(&text);
        
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(!chunk.is_empty());
        }
    }

    #[tokio::test]
    async fn test_ingest() {
        let mut pipeline = RagPipeline::new(384);
        let content = "Rust is a systems programming language focused on safety, speed, and concurrency.";
        
        let chunks = pipeline.ingest("rust", content).await.unwrap();
        assert!(!chunks.is_empty());
    }
}
