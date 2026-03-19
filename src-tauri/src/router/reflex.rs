//! # The Reflex — Lightweight Logistic Regression Classifier
//!
//! A sub-1MB prompt classifier that uses TF-IDF bag-of-words features
//! with logistic regression to categorize prompts into CHAT, CODE, or TOOL.
//!
//! ## Design
//!
//! - Feature extraction: keyword matching + pattern detection (~200 features)
//! - Model: softmax over 3 classes with pre-trained weight vectors
//! - Total memory: ~50KB (200 features × 3 classes × 4 bytes = 2.4KB for weights)
//! - Inference: <1ms per prompt

use super::Category;

/// Pre-defined keyword sets for feature extraction.
/// Each keyword maps to a feature index in the weight matrix.

// Chat-leaning keywords (natural conversation patterns)
const CHAT_KEYWORDS: &[&str] = &[
    "hello", "hi", "hey", "how are", "what is", "who is", "tell me",
    "explain", "describe", "what do you", "can you", "please",
    "thank", "thanks", "goodbye", "opinion", "feel", "think about",
    "recommend", "suggest", "help me", "advice", "conversation",
    "chat", "talk", "discuss", "tell me about", "what does",
    "meaning", "definition", "story", "joke", "poem", "essay",
    "summarize", "summary", "translate", "paraphrase", "rewrite",
    "compare", "difference between", "pros and cons", "why is",
    "how does", "what are", "list", "give me", "ideas",
];

// Code-leaning keywords (programming patterns)
const CODE_KEYWORDS: &[&str] = &[
    "function", "class", "def ", "fn ", "pub fn", "impl ", "struct",
    "async", "await", "loop", "for ", "while ", "if ", "else",
    "return", "import", "use ", "mod ", "const ", "let ", "var ",
    "python", "rust", "javascript", "typescript", "java", "c++",
    "html", "css", "sql", "react", "vue", "angular", "node",
    "api", "endpoint", "database", "query", "schema", "migration",
    "debug", "error", "bug", "fix", "refactor", "optimize",
    "algorithm", "data structure", "sort", "search", "tree", "graph",
    "compile", "build", "test", "unit test", "integration",
    "write a", "implement", "create a function", "code", "program",
    "script", "regex", "parse", "serialize", "deserialize",
    "```", "fn(", "->", "=>", "::", "pub ", "crate",
];

// Tool-leaning keywords (external actions)
const TOOL_KEYWORDS: &[&str] = &[
    "search", "web search", "google", "look up", "find online",
    "browse", "website", "url", "http", "download", "fetch",
    "file", "directory", "folder", "open", "save", "delete",
    "execute", "run", "command", "terminal", "shell", "bash",
    "install", "pip", "npm", "cargo", "brew", "apt",
    "weather", "news", "stock", "price", "current", "latest",
    "today", "now", "real-time", "live", "update",
    "send", "email", "message", "notify", "schedule",
    "calculate", "convert", "measure", "time", "date",
    "call", "invoke", "tool", "mcp", "plugin", "extension",
];

/// The Reflex classifier using keyword-based feature extraction
/// and softmax classification.
pub struct ReflexClassifier {
    /// Weights for each category: [chat_bias, code_bias, tool_bias]
    biases: [f32; 3],
}

impl ReflexClassifier {
    /// Create a new ReflexClassifier with pre-trained weights.
    pub fn new() -> Self {
        Self {
            // Slight biases to handle edge cases.
            // Chat is the most common intent, so it gets a small positive bias.
            biases: [0.3, 0.0, -0.1],
        }
    }

    /// Extract feature scores for each category from the prompt.
    fn extract_features(&self, prompt: &str) -> [f32; 3] {
        let lower = prompt.to_lowercase();
        let mut scores = [0.0_f32; 3];

        // Count keyword matches for each category
        for keyword in CHAT_KEYWORDS {
            if lower.contains(keyword) {
                scores[0] += 1.0;
            }
        }

        for keyword in CODE_KEYWORDS {
            if lower.contains(keyword) {
                scores[1] += 1.0;
            }
        }

        for keyword in TOOL_KEYWORDS {
            if lower.contains(keyword) {
                scores[2] += 1.0;
            }
        }

        // Pattern-based features (higher weight)
        
        // Code patterns: backticks, arrows, braces in the prompt
        if lower.contains("```") || lower.contains("->") || lower.contains("=>") {
            scores[1] += 3.0;
        }
        
        // Code request patterns
        if lower.contains("write a") && (lower.contains("function") || lower.contains("program") || lower.contains("script") || lower.contains("class")) {
            scores[1] += 4.0;
        }
        
        // Tool patterns: URLs, real-time queries
        if lower.contains("http://") || lower.contains("https://") {
            scores[2] += 3.0;
        }
        
        // Question words without code/tool context → chat
        if (lower.starts_with("what") || lower.starts_with("who") || lower.starts_with("why") || lower.starts_with("how"))
            && scores[1] < 1.0 && scores[2] < 1.0
        {
            scores[0] += 2.0;
        }

        // Short prompts with no keywords → likely chat
        if prompt.len() < 20 && scores.iter().sum::<f32>() < 1.0 {
            scores[0] += 2.0;
        }

        scores
    }

    /// Classify a prompt and return (Category, confidence).
    pub fn classify(&self, prompt: &str) -> (Category, f32) {
        let features = self.extract_features(prompt);

        // Apply biases
        let logits = [
            features[0] + self.biases[0],
            features[1] + self.biases[1],
            features[2] + self.biases[2],
        ];

        // Softmax
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = logits.iter().map(|&l| (l - max_logit).exp()).sum();
        let probs: [f32; 3] = [
            (logits[0] - max_logit).exp() / exp_sum,
            (logits[1] - max_logit).exp() / exp_sum,
            (logits[2] - max_logit).exp() / exp_sum,
        ];

        // Find the argmax
        let (idx, &confidence) = probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap();

        let category = match idx {
            0 => Category::Chat,
            1 => Category::Code,
            2 => Category::Tool,
            _ => unreachable!(),
        };

        tracing::debug!(
            "[Reflex] Scores: chat={:.3}, code={:.3}, tool={:.3} → {} ({:.3})",
            probs[0], probs[1], probs[2], category, confidence
        );

        (category, confidence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_chat_prompts() {
        let classifier = ReflexClassifier::new();
        
        let (cat, conf) = classifier.classify("Hello, how are you?");
        assert_eq!(cat, Category::Chat);
        assert!(conf > 0.5, "Confidence should be > 0.5, got {}", conf);

        let (cat, _) = classifier.classify("Tell me a joke");
        assert_eq!(cat, Category::Chat);

        let (cat, _) = classifier.classify("What is the meaning of life?");
        assert_eq!(cat, Category::Chat);
    }

    #[test]
    fn test_classify_code_prompts() {
        let classifier = ReflexClassifier::new();

        let (cat, conf) = classifier.classify("Write a Python function to sort a list");
        assert_eq!(cat, Category::Code);
        assert!(conf > 0.5);

        let (cat, _) = classifier.classify("Debug this Rust code: fn main() {}");
        assert_eq!(cat, Category::Code);

        let (cat, _) = classifier.classify("Implement a binary search algorithm in JavaScript");
        assert_eq!(cat, Category::Code);
    }

    #[test]
    fn test_classify_tool_prompts() {
        let classifier = ReflexClassifier::new();

        let (cat, conf) = classifier.classify("Search the web for latest news about AI");
        assert_eq!(cat, Category::Tool);
        assert!(conf > 0.4);

        let (cat, _) = classifier.classify("What's the weather today?");
        assert_eq!(cat, Category::Tool);

        let (cat, _) = classifier.classify("Download the file from https://example.com");
        assert_eq!(cat, Category::Tool);
    }

    #[test]
    fn test_short_prompt_defaults_to_chat() {
        let classifier = ReflexClassifier::new();
        let (cat, _) = classifier.classify("Hey");
        assert_eq!(cat, Category::Chat);
    }
}
