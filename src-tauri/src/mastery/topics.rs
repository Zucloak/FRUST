//! # Mastery Topics - Topic Registry and Management
//!
//! Manages knowledge domains for the mastery system.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Category of mastery topic
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopicCategory {
    /// Programming languages (Rust, Python, etc.)
    Programming,
    /// Frameworks and libraries
    Framework,
    /// System programming (CUDA, Vulkan, etc.)
    Systems,
    /// Machine learning and AI
    MachineLearning,
    /// Tools and utilities
    Tools,
    /// Custom user-defined topics
    Custom,
}

impl Default for TopicCategory {
    fn default() -> Self {
        Self::Custom
    }
}

impl std::fmt::Display for TopicCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TopicCategory::Programming => write!(f, "Programming"),
            TopicCategory::Framework => write!(f, "Framework"),
            TopicCategory::Systems => write!(f, "Systems"),
            TopicCategory::MachineLearning => write!(f, "Machine Learning"),
            TopicCategory::Tools => write!(f, "Tools"),
            TopicCategory::Custom => write!(f, "Custom"),
        }
    }
}

/// A mastery topic representing a knowledge domain
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteryTopic {
    /// Unique identifier
    pub id: String,
    /// Display name
    pub name: String,
    /// Description
    pub description: String,
    /// Category
    pub category: TopicCategory,
    /// Keywords for automatic detection
    pub keywords: Vec<String>,
    /// Source URLs for research
    pub sources: Vec<String>,
    /// Icon identifier
    pub icon: Option<String>,
    /// Whether this is a built-in topic
    pub builtin: bool,
}

impl MasteryTopic {
    /// Create a new topic
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            description: String::new(),
            category: TopicCategory::Custom,
            keywords: Vec::new(),
            sources: Vec::new(),
            icon: None,
            builtin: false,
        }
    }

    /// Set description
    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    /// Set category
    pub fn with_category(mut self, category: TopicCategory) -> Self {
        self.category = category;
        self
    }

    /// Add keywords
    pub fn with_keywords(mut self, keywords: Vec<&str>) -> Self {
        self.keywords = keywords.into_iter().map(String::from).collect();
        self
    }

    /// Add sources
    pub fn with_sources(mut self, sources: Vec<&str>) -> Self {
        self.sources = sources.into_iter().map(String::from).collect();
        self
    }

    /// Set icon
    pub fn with_icon(mut self, icon: impl Into<String>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    /// Mark as built-in
    pub fn builtin(mut self) -> Self {
        self.builtin = true;
        self
    }
}

/// Registry of all mastery topics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopicRegistry {
    /// All registered topics
    topics: HashMap<String, MasteryTopic>,
}

impl Default for TopicRegistry {
    fn default() -> Self {
        let mut registry = Self {
            topics: HashMap::new(),
        };
        registry.register_builtin_topics();
        registry
    }
}

impl TopicRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self::default()
    }

    /// Register built-in topics
    fn register_builtin_topics(&mut self) {
        // Programming Languages
        self.register(
            MasteryTopic::new("rust", "Rust")
                .with_description("The Rust programming language - systems programming with memory safety")
                .with_category(TopicCategory::Programming)
                .with_keywords(vec!["rust", "cargo", "crates", "trait", "impl", "fn", "let", "mut"])
                .with_sources(vec![
                    "https://doc.rust-lang.org/book/",
                    "https://rust-lang-nursery.github.io/rust-cookbook/",
                ])
                .with_icon("rust")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("python", "Python")
                .with_description("Python programming language - versatile scripting and development")
                .with_category(TopicCategory::Programming)
                .with_keywords(vec!["python", "pip", "import", "def", "class", "self"])
                .with_sources(vec![
                    "https://docs.python.org/3/",
                    "https://realpython.com/",
                ])
                .with_icon("python")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("javascript", "JavaScript")
                .with_description("JavaScript - web development and beyond")
                .with_category(TopicCategory::Programming)
                .with_keywords(vec!["javascript", "js", "node", "npm", "const", "let", "function"])
                .with_sources(vec![
                    "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
                ])
                .with_icon("javascript")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("typescript", "TypeScript")
                .with_description("TypeScript - JavaScript with types")
                .with_category(TopicCategory::Programming)
                .with_keywords(vec!["typescript", "ts", "interface", "type", "enum"])
                .with_sources(vec![
                    "https://www.typescriptlang.org/docs/",
                ])
                .with_icon("typescript")
                .builtin(),
        );

        // Systems
        self.register(
            MasteryTopic::new("cuda", "CUDA")
                .with_description("NVIDIA CUDA - GPU computing platform")
                .with_category(TopicCategory::Systems)
                .with_keywords(vec!["cuda", "gpu", "kernel", "thread", "block", "grid", "nvcc"])
                .with_sources(vec![
                    "https://docs.nvidia.com/cuda/",
                    "https://developer.nvidia.com/blog/",
                ])
                .with_icon("cuda")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("vulkan", "Vulkan")
                .with_description("Vulkan - low-level graphics and compute API")
                .with_category(TopicCategory::Systems)
                .with_keywords(vec!["vulkan", "vk", "pipeline", "shader", "descriptor", "command buffer"])
                .with_sources(vec![
                    "https://vulkan.lunarg.com/doc/view/",
                    "https://github.com/KhronosGroup/Vulkan-Guide",
                ])
                .with_icon("vulkan")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("wgpu", "WebGPU/wgpu")
                .with_description("WebGPU and wgpu - modern GPU programming")
                .with_category(TopicCategory::Systems)
                .with_keywords(vec!["wgpu", "webgpu", "wgsl", "shader", "compute", "render pass"])
                .with_sources(vec![
                    "https://wgpu.rs/",
                    "https://gpuweb.github.io/gpuweb/",
                ])
                .with_icon("webgpu")
                .builtin(),
        );

        // Frameworks
        self.register(
            MasteryTopic::new("tauri", "Tauri")
                .with_description("Tauri - build smaller, faster, and more secure desktop apps")
                .with_category(TopicCategory::Framework)
                .with_keywords(vec!["tauri", "invoke", "command", "window", "ipc"])
                .with_sources(vec![
                    "https://tauri.app/v1/guides/",
                ])
                .with_icon("tauri")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("react", "React")
                .with_description("React - a JavaScript library for building user interfaces")
                .with_category(TopicCategory::Framework)
                .with_keywords(vec!["react", "jsx", "tsx", "component", "props", "state", "hooks"])
                .with_sources(vec![
                    "https://react.dev/learn",
                ])
                .with_icon("react")
                .builtin(),
        );

        // Machine Learning
        self.register(
            MasteryTopic::new("machine-learning", "Machine Learning")
                .with_description("Machine learning fundamentals and algorithms")
                .with_category(TopicCategory::MachineLearning)
                .with_keywords(vec!["ml", "neural", "training", "model", "inference", "gradient", "loss"])
                .with_sources(vec![
                    "https://www.deeplearning.ai/",
                    "https://huggingface.co/docs",
                ])
                .with_icon("brain")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("llm", "Large Language Models")
                .with_description("LLM architecture, training, and deployment")
                .with_category(TopicCategory::MachineLearning)
                .with_keywords(vec!["llm", "transformer", "attention", "token", "embedding", "generation"])
                .with_sources(vec![
                    "https://huggingface.co/docs/transformers/",
                    "https://llm.datasette.io/",
                ])
                .with_icon("language")
                .builtin(),
        );

        // Tools
        self.register(
            MasteryTopic::new("git", "Git")
                .with_description("Git version control system")
                .with_category(TopicCategory::Tools)
                .with_keywords(vec!["git", "commit", "branch", "merge", "rebase", "pull", "push"])
                .with_sources(vec![
                    "https://git-scm.com/book/",
                ])
                .with_icon("git")
                .builtin(),
        );

        self.register(
            MasteryTopic::new("docker", "Docker")
                .with_description("Docker containerization platform")
                .with_category(TopicCategory::Tools)
                .with_keywords(vec!["docker", "container", "image", "dockerfile", "compose", "volume"])
                .with_sources(vec![
                    "https://docs.docker.com/",
                ])
                .with_icon("docker")
                .builtin(),
        );
    }

    /// Register a new topic
    pub fn register(&mut self, topic: MasteryTopic) {
        self.topics.insert(topic.id.clone(), topic);
    }

    /// Unregister a topic (only if not built-in)
    pub fn unregister(&mut self, topic_id: &str) -> bool {
        if let Some(topic) = self.topics.get(topic_id) {
            if !topic.builtin {
                self.topics.remove(topic_id);
                return true;
            }
        }
        false
    }

    /// Get a topic by ID
    pub fn get(&self, topic_id: &str) -> Option<&MasteryTopic> {
        self.topics.get(topic_id)
    }

    /// List all topics
    pub fn list(&self) -> Vec<&MasteryTopic> {
        self.topics.values().collect()
    }

    /// List topics by category
    pub fn by_category(&self, category: TopicCategory) -> Vec<&MasteryTopic> {
        self.topics.values().filter(|t| t.category == category).collect()
    }

    /// Check if a topic exists
    pub fn contains(&self, topic_id: &str) -> bool {
        self.topics.contains_key(topic_id)
    }

    /// Get topic count
    pub fn count(&self) -> usize {
        self.topics.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_topics() {
        let registry = TopicRegistry::default();
        assert!(registry.contains("rust"));
        assert!(registry.contains("python"));
        assert!(registry.contains("cuda"));
    }

    #[test]
    fn test_register_custom_topic() {
        let mut registry = TopicRegistry::new();
        let custom = MasteryTopic::new("my-topic", "My Topic")
            .with_description("A custom topic");
        registry.register(custom);
        assert!(registry.contains("my-topic"));
    }

    #[test]
    fn test_cannot_remove_builtin() {
        let mut registry = TopicRegistry::default();
        assert!(!registry.unregister("rust")); // Should fail - builtin
        assert!(registry.contains("rust"));
    }

    #[test]
    fn test_can_remove_custom() {
        let mut registry = TopicRegistry::new();
        registry.register(MasteryTopic::new("custom", "Custom"));
        assert!(registry.unregister("custom"));
        assert!(!registry.contains("custom"));
    }
}
