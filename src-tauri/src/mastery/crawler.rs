//! # Research Crawler - Background Knowledge Acquisition
//!
//! Headless browser-based crawler for research and knowledge ingestion.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Crawl configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlConfig {
    /// User agent string
    pub user_agent: String,
    /// Request timeout in seconds
    pub timeout_secs: u64,
    /// Maximum pages per crawl
    pub max_pages: usize,
    /// Maximum depth from seed URL
    pub max_depth: usize,
    /// Delay between requests (ms)
    pub request_delay_ms: u64,
    /// Respect robots.txt
    pub respect_robots: bool,
    /// Follow redirects
    pub follow_redirects: bool,
    /// Maximum content size (bytes)
    pub max_content_size: usize,
}

impl Default for CrawlConfig {
    fn default() -> Self {
        Self {
            user_agent: "FRUST-MasteryBot/1.0".to_string(),
            timeout_secs: 30,
            max_pages: 100,
            max_depth: 3,
            request_delay_ms: 500,
            respect_robots: true,
            follow_redirects: true,
            max_content_size: 10 * 1024 * 1024, // 10MB
        }
    }
}

/// Result of a crawl operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlResult {
    /// Source URL
    pub url: String,
    /// Extracted text content
    pub content: String,
    /// Title of the page
    pub title: Option<String>,
    /// Links found on the page
    pub links: Vec<String>,
    /// Crawl timestamp
    pub timestamp: u64,
    /// Content hash for deduplication
    pub content_hash: u64,
    /// Whether this was a successful crawl
    pub success: bool,
    /// Error message if failed
    pub error: Option<String>,
}

impl CrawlResult {
    /// Create a successful crawl result
    pub fn success(url: impl Into<String>, content: impl Into<String>, title: Option<String>) -> Self {
        let content = content.into();
        let content_hash = Self::hash_content(&content);
        
        Self {
            url: url.into(),
            content,
            title,
            links: Vec::new(),
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            content_hash,
            success: true,
            error: None,
        }
    }

    /// Create a failed crawl result
    pub fn failure(url: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            content: String::new(),
            title: None,
            links: Vec::new(),
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            content_hash: 0,
            success: false,
            error: Some(error.into()),
        }
    }

    /// Add links to the result
    pub fn with_links(mut self, links: Vec<String>) -> Self {
        self.links = links;
        self
    }

    /// Hash content for deduplication
    fn hash_content(content: &str) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        
        let mut hasher = DefaultHasher::new();
        content.hash(&mut hasher);
        hasher.finish()
    }
}

/// Crawl queue entry
#[derive(Debug, Clone, Serialize, Deserialize)]
struct QueueEntry {
    url: String,
    depth: usize,
    priority: u32,
}

/// Research crawler for knowledge acquisition
#[derive(Debug)]
pub struct ResearchCrawler {
    /// Configuration
    config: CrawlConfig,
    /// Crawl queue
    queue: Arc<RwLock<Vec<QueueEntry>>>,
    /// Visited URLs
    visited: Arc<RwLock<std::collections::HashSet<String>>>,
    /// Content hashes (for deduplication)
    content_hashes: Arc<RwLock<std::collections::HashSet<u64>>>,
    /// Crawl statistics
    stats: Arc<RwLock<CrawlStats>>,
}

/// Crawl statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CrawlStats {
    /// Total pages crawled
    pub pages_crawled: usize,
    /// Successful crawls
    pub successful: usize,
    /// Failed crawls
    pub failed: usize,
    /// Total bytes downloaded
    pub total_bytes: u64,
    /// Unique content items
    pub unique_content: usize,
    /// Duplicates skipped
    pub duplicates_skipped: usize,
}

impl ResearchCrawler {
    /// Create a new crawler
    pub fn new(config: CrawlConfig) -> Self {
        Self {
            config,
            queue: Arc::new(RwLock::new(Vec::new())),
            visited: Arc::new(RwLock::new(std::collections::HashSet::new())),
            content_hashes: Arc::new(RwLock::new(std::collections::HashSet::new())),
            stats: Arc::new(RwLock::new(CrawlStats::default())),
        }
    }

    /// Add a seed URL to the queue
    pub async fn add_seed(&self, url: &str, priority: u32) {
        let mut queue = self.queue.write().await;
        queue.push(QueueEntry {
            url: url.to_string(),
            depth: 0,
            priority,
        });
        // Sort by priority (higher first)
        queue.sort_by(|a, b| b.priority.cmp(&a.priority));
    }

    /// Add multiple seed URLs
    pub async fn add_seeds(&self, urls: &[String]) {
        for (i, url) in urls.iter().enumerate() {
            self.add_seed(url, (urls.len() - i) as u32).await;
        }
    }

    /// Crawl the next URL in the queue
    pub async fn crawl_next(&self) -> Option<CrawlResult> {
        let entry = {
            let mut queue = self.queue.write().await;
            queue.pop()
        }?;

        // Check if already visited
        {
            let visited = self.visited.read().await;
            if visited.contains(&entry.url) {
                return None; // Skip already visited
            }
        }

        // Mark as visited
        {
            let mut visited = self.visited.write().await;
            visited.insert(entry.url.clone());
        }

        // Perform the crawl
        let result = self.fetch_url(&entry.url).await;

        // Update stats
        {
            let mut stats = self.stats.write().await;
            stats.pages_crawled += 1;
            if result.success {
                stats.successful += 1;
                stats.total_bytes += result.content.len() as u64;
                
                // Check for duplicate content
                let mut hashes = self.content_hashes.write().await;
                if hashes.contains(&result.content_hash) {
                    stats.duplicates_skipped += 1;
                    return Some(result); // Return but mark as duplicate
                }
                hashes.insert(result.content_hash);
                stats.unique_content += 1;
            } else {
                stats.failed += 1;
            }
        }

        // Add discovered links to queue if within depth limit
        if entry.depth < self.config.max_depth {
            let mut queue = self.queue.write().await;
            for link in &result.links {
                let visited = self.visited.read().await;
                if !visited.contains(link) {
                    queue.push(QueueEntry {
                        url: link.clone(),
                        depth: entry.depth + 1,
                        priority: entry.priority.saturating_sub(1),
                    });
                }
            }
            // Re-sort by priority
            queue.sort_by(|a, b| b.priority.cmp(&a.priority));
        }

        Some(result)
    }

    /// Crawl all queued URLs up to max_pages
    pub async fn crawl_all(&self) -> Vec<CrawlResult> {
        let mut results = Vec::new();
        let mut pages = 0;

        while pages < self.config.max_pages {
            // Add delay between requests
            if pages > 0 {
                tokio::time::sleep(tokio::time::Duration::from_millis(self.config.request_delay_ms)).await;
            }

            match self.crawl_next().await {
                Some(result) => {
                    results.push(result);
                    pages += 1;
                }
                None => break, // Queue empty
            }
        }

        results
    }

    /// Fetch a single URL
    async fn fetch_url(&self, url: &str) -> CrawlResult {
        // Note: In production, this would use a real HTTP client like reqwest
        // or a headless browser like headless_chrome
        // For now, we'll return a placeholder that indicates the architecture
        
        // Placeholder implementation - in production use:
        // - reqwest for simple HTTP fetching
        // - headless_chrome or fantoccini for JS rendering
        // - scraper or select for HTML parsing
        
        CrawlResult::failure(url, "Crawler not fully implemented - requires HTTP client integration")
    }

    /// Get crawl statistics
    pub async fn get_stats(&self) -> CrawlStats {
        self.stats.read().await.clone()
    }

    /// Clear the queue and visited set
    pub async fn reset(&self) {
        let mut queue = self.queue.write().await;
        queue.clear();
        
        let mut visited = self.visited.write().await;
        visited.clear();
        
        let mut hashes = self.content_hashes.write().await;
        hashes.clear();
        
        let mut stats = self.stats.write().await;
        *stats = CrawlStats::default();
    }

    /// Get queue length
    pub async fn queue_length(&self) -> usize {
        self.queue.read().await.len()
    }

    /// Check if queue is empty
    pub async fn is_empty(&self) -> bool {
        self.queue.read().await.is_empty()
    }
}

/// Content extractor for HTML parsing
pub struct ContentExtractor;

impl ContentExtractor {
    /// Extract text content from HTML
    pub fn extract_text(html: &str) -> String {
        // Simple tag stripping - in production use proper HTML parser
        let mut result = String::new();
        let mut in_tag = false;
        let mut in_script = false;
        
        for c in html.chars() {
            match c {
                '<' => {
                    in_tag = true;
                    if result.ends_with("</script") || result.ends_with("</style") {
                        in_script = false;
                    }
                    if result.ends_with("<script") || result.ends_with("<style") {
                        in_script = true;
                    }
                }
                '>' => {
                    in_tag = false;
                }
                _ if !in_tag && !in_script => {
                    result.push(c);
                }
                _ => {}
            }
        }
        
        // Normalize whitespace
        result.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Extract title from HTML
    pub fn extract_title(html: &str) -> Option<String> {
        let lower = html.to_lowercase();
        let start = lower.find("<title>")?;
        let end = lower.find("</title>")?;
        
        Some(html[start + 7..end].trim().to_string())
    }

    /// Extract links from HTML
    pub fn extract_links(html: &str, base_url: &str) -> Vec<String> {
        let mut links = Vec::new();
        let lower = html.to_lowercase();
        
        // Find all href attributes
        let mut pos = 0;
        while let Some(start) = lower[pos..].find("href=\"") {
            pos += start + 6;
            if let Some(end) = lower[pos..].find('"') {
                let href = &html[pos..pos + end];
                if href.starts_with("http://") || href.starts_with("https://") {
                    links.push(href.to_string());
                } else if href.starts_with('/') {
                    links.push(format!("{}{}", base_url, href));
                }
                pos += end + 1;
            }
        }
        
        links
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crawl_result_success() {
        let result = CrawlResult::success(
            "https://example.com",
            "Hello World",
            Some("Example".to_string()),
        );
        
        assert!(result.success);
        assert!(result.error.is_none());
        assert!(result.content_hash > 0);
    }

    #[test]
    fn test_crawl_result_failure() {
        let result = CrawlResult::failure("https://example.com", "Connection failed");
        
        assert!(!result.success);
        assert!(result.error.is_some());
    }

    #[test]
    fn test_content_extractor() {
        let html = "<html><head><title>Test Page</title></head><body><p>Hello World</p></body></html>";
        
        let title = ContentExtractor::extract_title(html);
        assert_eq!(title, Some("Test Page".to_string()));
        
        let text = ContentExtractor::extract_text(html);
        assert!(text.contains("Hello World"));
    }

    #[tokio::test]
    async fn test_crawler_queue() {
        let crawler = ResearchCrawler::new(CrawlConfig::default());
        
        crawler.add_seed("https://example.com", 1).await;
        crawler.add_seed("https://example.org", 2).await;
        
        assert_eq!(crawler.queue_length().await, 2);
    }
}
