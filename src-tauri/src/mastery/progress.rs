//! # Progress Tracking - Mastery Progress and Semantic Density
//!
//! Tracks learning progress and measures knowledge density.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Semantic density measurement
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SemanticDensity {
    /// Information density (0.0 - 1.0)
    pub information: f32,
    /// Concept coverage (0.0 - 1.0)
    pub coverage: f32,
    /// Connection strength (0.0 - 1.0)
    pub connectivity: f32,
    /// Overall density score (0.0 - 1.0)
    pub overall: f32,
}

impl Default for SemanticDensity {
    fn default() -> Self {
        Self {
            information: 0.0,
            coverage: 0.0,
            connectivity: 0.0,
            overall: 0.0,
        }
    }
}

impl SemanticDensity {
    /// Create a new semantic density measurement
    pub fn new() -> Self {
        Self::default()
    }

    /// Calculate from chunk statistics
    pub fn from_stats(
        total_chunks: usize,
        unique_sources: usize,
        avg_chunk_size: f32,
        access_ratio: f32,
    ) -> Self {
        // Information density based on chunk count (logarithmic scale)
        let information = if total_chunks > 0 {
            (total_chunks as f32).ln() / 10.0_f32.ln() // log10 scale, capped at ~1.0
        } else {
            0.0
        }.min(1.0);

        // Coverage based on source diversity
        let coverage = if unique_sources > 0 {
            (unique_sources as f32 / 10.0).min(1.0)
        } else {
            0.0
        };

        // Connectivity based on access patterns
        let connectivity = access_ratio.min(1.0);

        // Overall is weighted average
        let overall = information * 0.4 + coverage * 0.3 + connectivity * 0.3;

        Self {
            information,
            coverage,
            connectivity,
            overall,
        }
    }
}

/// Mastery progress for a topic
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteryProgress {
    /// Topic ID
    pub topic_id: String,
    /// Total knowledge chunks
    pub total_chunks: usize,
    /// Unique sources
    pub unique_sources: usize,
    /// Total bytes ingested
    pub total_bytes: u64,
    /// Semantic density
    pub density: SemanticDensity,
    /// Training iterations completed
    pub training_iterations: u32,
    /// Last activity timestamp
    pub last_activity: Option<u64>,
    /// Progress percentage (0-100)
    pub progress_percent: f32,
    /// Mastery level (1-10)
    pub mastery_level: u8,
}

impl Default for MasteryProgress {
    fn default() -> Self {
        Self {
            topic_id: String::new(),
            total_chunks: 0,
            unique_sources: 0,
            total_bytes: 0,
            density: SemanticDensity::default(),
            training_iterations: 0,
            last_activity: None,
            progress_percent: 0.0,
            mastery_level: 1,
        }
    }
}

impl MasteryProgress {
    /// Create new progress for a topic
    pub fn new(topic_id: impl Into<String>) -> Self {
        Self {
            topic_id: topic_id.into(),
            ..Default::default()
        }
    }

    /// Update chunk count
    pub fn update_chunks(&mut self, count: usize) {
        self.total_chunks = count;
        self.recalculate();
    }

    /// Add bytes
    pub fn add_bytes(&mut self, bytes: u64) {
        self.total_bytes += bytes;
        self.touch();
    }

    /// Increment training iterations
    pub fn increment_training(&mut self) {
        self.training_iterations += 1;
        self.recalculate();
    }

    /// Record activity
    pub fn touch(&mut self) {
        self.last_activity = Some(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        );
    }

    /// Recalculate derived metrics
    pub fn recalculate(&mut self) {
        // Calculate mastery level based on chunks and training
        let chunk_score = (self.total_chunks as f32 / 100.0).min(1.0);
        let training_score = (self.training_iterations as f32 / 10.0).min(1.0);
        let combined = (chunk_score + training_score) / 2.0;
        
        self.mastery_level = ((combined * 9.0) + 1.0) as u8; // 1-10 scale
        self.mastery_level = self.mastery_level.min(10);
        
        // Calculate progress percentage
        self.progress_percent = combined * 100.0;
        
        // Update semantic density
        let access_ratio = if self.total_chunks > 0 {
            // Simplified: assume 50% access ratio for now
            0.5
        } else {
            0.0
        };
        
        self.density = SemanticDensity::from_stats(
            self.total_chunks,
            self.unique_sources,
            if self.total_chunks > 0 {
                self.total_bytes as f32 / self.total_chunks as f32
            } else {
                0.0
            },
            access_ratio,
        );
    }
}

/// Progress tracker for all topics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressTracker {
    /// Progress per topic
    progress: HashMap<String, MasteryProgress>,
    /// Source tracking per topic
    sources: HashMap<String, std::collections::HashSet<String>>,
}

impl Default for ProgressTracker {
    fn default() -> Self {
        Self {
            progress: HashMap::new(),
            sources: HashMap::new(),
        }
    }
}

impl ProgressTracker {
    /// Create a new progress tracker
    pub fn new() -> Self {
        Self::default()
    }

    /// Get or create progress for a topic
    pub fn get_or_create(&mut self, topic_id: &str) -> &mut MasteryProgress {
        self.progress.entry(topic_id.to_string())
            .or_insert_with(|| MasteryProgress::new(topic_id))
    }

    /// Get progress for a topic
    pub fn get(&self, topic_id: &str) -> Option<&MasteryProgress> {
        self.progress.get(topic_id)
    }

    /// Update chunk count for a topic
    pub fn update_chunks(&mut self, topic_id: &str, count: usize) {
        let progress = self.get_or_create(topic_id);
        progress.update_chunks(count);
    }

    /// Add a source to a topic
    pub fn add_source(&mut self, topic_id: &str, source: &str) {
        self.sources
            .entry(topic_id.to_string())
            .or_insert_with(std::collections::HashSet::new)
            .insert(source.to_string());
        
        if let Some(progress) = self.progress.get_mut(topic_id) {
            progress.unique_sources = self.sources.get(topic_id).map(|s| s.len()).unwrap_or(0);
            progress.recalculate();
        }
    }

    /// Record ingestion
    pub fn record_ingestion(&mut self, topic_id: &str, bytes: u64, source: Option<&str>) {
        let progress = self.get_or_create(topic_id);
        progress.add_bytes(bytes);
        
        if let Some(src) = source {
            self.add_source(topic_id, src);
        }
    }

    /// Record training iteration
    pub fn record_training(&mut self, topic_id: &str) {
        let progress = self.get_or_create(topic_id);
        progress.increment_training();
    }

    /// Get all progress
    pub fn all(&self) -> &HashMap<String, MasteryProgress> {
        &self.progress
    }

    /// Get total statistics
    pub fn total_stats(&self) -> TotalStats {
        let mut total_chunks = 0;
        let mut total_bytes = 0;
        let mut total_training = 0;
        let mut topic_count = 0;

        for progress in self.progress.values() {
            total_chunks += progress.total_chunks;
            total_bytes += progress.total_bytes;
            total_training += progress.training_iterations;
            if progress.total_chunks > 0 {
                topic_count += 1;
            }
        }

        TotalStats {
            topics_with_data: topic_count,
            total_chunks,
            total_bytes,
            total_training_iterations: total_training,
        }
    }

    /// Clear progress for a topic
    pub fn clear(&mut self, topic_id: &str) {
        self.progress.remove(topic_id);
        self.sources.remove(topic_id);
    }
}

/// Total statistics across all topics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TotalStats {
    /// Topics with data
    pub topics_with_data: usize,
    /// Total chunks
    pub total_chunks: usize,
    /// Total bytes
    pub total_bytes: u64,
    /// Total training iterations
    pub total_training_iterations: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semantic_density() {
        let density = SemanticDensity::from_stats(100, 5, 256.0, 0.5);
        assert!(density.information > 0.0);
        assert!(density.coverage > 0.0);
        assert!(density.connectivity > 0.0);
        assert!(density.overall > 0.0);
    }

    #[test]
    fn test_mastery_progress() {
        let mut progress = MasteryProgress::new("rust");
        progress.update_chunks(50);
        progress.add_bytes(1024 * 1024); // 1MB
        
        assert_eq!(progress.total_chunks, 50);
        assert!(progress.last_activity.is_some());
    }

    #[test]
    fn test_progress_tracker() {
        let mut tracker = ProgressTracker::new();
        
        tracker.update_chunks("rust", 100);
        tracker.add_source("rust", "https://doc.rust-lang.org");
        tracker.record_ingestion("rust", 2048, Some("https://example.com"));
        
        let progress = tracker.get("rust").unwrap();
        assert_eq!(progress.total_chunks, 100);
        assert_eq!(progress.unique_sources, 1);
    }
}
