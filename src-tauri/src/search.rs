//! # Web Search Module
//!
//! Provides web search capabilities using DuckDuckGo HTML parsing.
//! This is a lightweight implementation that does not require external search APIs.

use serde::{Deserialize, Serialize};
use anyhow::Result;
use tracing::{info, warn, debug};

/// Search result item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Perform a web search using DuckDuckGo HTML version
pub async fn web_search(query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
    info!("[WebSearch] Starting search for: '{}'", query);
    
    let encoded_query = url_encode(query);
    let url = format!(
        "https://html.duckduckgo.com/html/?q={}",
        encoded_query
    );
    
    info!("[WebSearch] Request URL: {}", url);
    
    // Use a shorter timeout to avoid blocking for too long
    let client = reqwest::Client::builder()
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        .timeout(std::time::Duration::from_secs(5))
        .connect_timeout(std::time::Duration::from_secs(3))
        .build()?;
    
    let response = client
        .get(&url)
        .send()
        .await?;
    
    let status = response.status();
    info!("[WebSearch] Response status: {}", status);
    
    let html = response.text().await?;
    info!("[WebSearch] Response length: {} bytes", html.len());
    
    // Debug: log first 500 chars of response
    debug!("[WebSearch] Response preview: {}", &html.chars().take(500).collect::<String>());
    
    let results = parse_ddg_results(&html, max_results);
    info!("[WebSearch] Parsed {} results", results.len());
    
    Ok(results)
}

/// Parse DuckDuckGo HTML results
fn parse_ddg_results(html: &str, max_results: usize) -> Vec<SearchResult> {
    let mut results = Vec::new();
    
    info!("[WebSearch] Parsing HTML, length: {} bytes", html.len());
    
    // Check if we got a valid response
    if html.contains("If this error persists, please") || html.contains("rate limit") {
        warn!("[WebSearch] Possible rate limit or error page detected");
    }
    
    // Try multiple patterns for DuckDuckGo results (they change their HTML structure)
    // Pattern 1: Classic result__body class
    let result_pattern = "result__body";
    let parts: Vec<&str> = html.split(result_pattern).collect();
    info!("[WebSearch] Found {} 'result__body' sections", parts.len().saturating_sub(1));
    
    // Pattern 2: Try alternative result patterns
    let alt_pattern = "class=\"result";
    let alt_parts: Vec<&str> = html.split(alt_pattern).collect();
    info!("[WebSearch] Found {} 'class=\"result' sections", alt_parts.len().saturating_sub(1));
    
    for part in parts.iter().skip(1).take(max_results) {
        // Extract title - try multiple patterns
        let title = extract_between(part, "class=\"result__a\">", "</a>")
            .or_else(|| extract_between(part, "class='result__a'>", "</a>"))
            .or_else(|| {
                // Try finding any link with result__a class
                if let Some(start) = part.find("result__a") {
                    let remainder = &part[start..];
                    if let Some(href_start) = remainder.find(">") {
                        let after_href = &remainder[href_start + 1..];
                        if let Some(end) = after_href.find("</a>") {
                            Some(after_href[..end].to_string())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .unwrap_or_else(|| "Unknown Title".to_string());
        
        // Extract URL - look for href after result__a
        let url = extract_between(part, "href=\"", "\"")
            .or_else(|| extract_between(part, "href='", "'"))
            .unwrap_or_else(|| String::new());
        
        // Extract snippet - try multiple patterns
        let snippet = extract_between(part, "class=\"result__snippet\"", "</a>")
            .or_else(|| extract_between(part, "class=\"result__snippet", "</span>"))
            .map(|s| {
                if let Some(gt_pos) = s.find('>') {
                    s[gt_pos + 1..].to_string()
                } else {
                    s
                }
            })
            .or_else(|| {
                // Try to find any snippet-like content
                if let Some(snip_start) = part.find("snippet") {
                    let remainder = &part[snip_start..];
                    // Look for content after >
                    if let Some(gt_pos) = remainder.find('>') {
                        let content = &remainder[gt_pos + 1..];
                        if let Some(end_tag) = content.find("</") {
                            Some(content[..end_tag].to_string())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .unwrap_or_default();
        
        // Clean up HTML entities
        let title = clean_html(&title);
        let snippet = clean_html(&snippet);
        let url = url.replace("&", "&");
        
        // DuckDuckGo uses redirect URLs, extract the actual URL
        let url = if url.contains("uddg=") {
            url.split("uddg=")
                .nth(1)
                .and_then(|s| s.split('&').next())
                .map(|s| url_decode(s))
                .unwrap_or(url)
        } else if url.starts_with("//") {
            format!("https:{}", url)
        } else if url.starts_with("/") && !url.contains("duckduckgo.com") {
            // Skip internal DDG links
            String::new()
        } else {
            url
        };
        
        info!("[WebSearch] Parsed result: title='{}', url='{}'", title, &url[..url.len().min(50)]);
        
        if !url.is_empty() && !title.is_empty() && title != "Unknown Title" {
            results.push(SearchResult {
                title,
                url,
                snippet,
            });
        }
    }
    
    // If no results found with primary pattern, try alternative parsing
    if results.is_empty() {
        warn!("[WebSearch] No results with primary pattern, trying alternative parsing");
        
        // Try parsing links directly
        let link_pattern = "<a ";
        let link_parts: Vec<&str> = html.split(link_pattern).collect();
        
        for part in link_parts.iter().take(max_results * 3) {
            // Look for external links (not DDG internal)
            if part.contains("href=\"http") && !part.contains("duckduckgo.com") {
                let url = extract_between(part, "href=\"", "\"")
                    .unwrap_or_else(|| String::new());
                
                // Get the link text
                let title = extract_between(part, ">", "</a>")
                    .or_else(|| {
                        // Try to get text after > until next tag
                        if let Some(gt_pos) = part.find(">") {
                            let after = &part[gt_pos + 1..];
                            let clean = after.split('<').next().unwrap_or("");
                            if !clean.is_empty() {
                                Some(clean.to_string())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| String::new());
                
                let title = clean_html(&title);
                let url = url.replace("&", "&");
                
                // Skip navigation links and empty titles
                if !url.is_empty() && !title.is_empty()
                    && !title.starts_with("<")
                    && title.len() > 2
                    && !url.contains("duckduckgo.com")
                    && !url.contains("javascript:")
                {
                    results.push(SearchResult {
                        title,
                        url,
                        snippet: String::new(),
                    });
                    
                    if results.len() >= max_results {
                        break;
                    }
                }
            }
        }
    }
    
    info!("[WebSearch] Final result count: {}", results.len());
    results
}

/// Extract text between two patterns
fn extract_between(text: &str, start: &str, end: &str) -> Option<String> {
    let start_idx = text.find(start)?;
    let remaining = &text[start_idx + start.len()..];
    let end_idx = remaining.find(end)?;
    Some(remaining[..end_idx].to_string())
}

/// Clean HTML entities and tags from text using proper DOM parsing
fn clean_html(text: &str) -> String {
    use scraper::Html;
    // Decode common entities before parsing
    let decoded = text
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
        
    let document = Html::parse_fragment(&decoded);
    let mut text_parts = Vec::new();
    
    // Extract only pure text from all elements
    for node in document.tree {
        if let scraper::node::Node::Text(text_node) = node {
            let chunk = text_node.text.trim();
            if !chunk.is_empty() {
                text_parts.push(chunk.to_string());
            }
        }
    }
    
    let result = text_parts.join(" ");
    
    // Truncate to maximum characters (e.g. 500) to ensure context doesn't explode
    // if DuckDuckGo sneaks in a massive javascript block.
    if result.len() > 500 {
        format!("{}...", &result[..497])
    } else {
        result
    }
}

/// Format search results as a context string for the model
pub fn format_search_context(results: &[SearchResult], query: &str) -> String {
    let mut context = format!("Web search results for: \"{}\"\n\n", query);
    
    for (i, result) in results.iter().enumerate() {
        context.push_str(&format!(
            "[{}] {}\nURL: {}\n",
            i + 1,
            result.title,
            result.url
        ));
        if !result.snippet.is_empty() {
            context.push_str(&format!("{}\n", result.snippet));
        }
        context.push('\n');
    }
    
    context.push_str("Use the above search results to answer the user's question. Cite sources by number when relevant.\n");
    context
}

/// Fetch actual page content from a URL for richer RAG context.
/// Returns extracted text, truncated to `max_chars`.
pub async fn fetch_page_content(url: &str, max_chars: usize) -> Result<String> {
    use scraper::{Html, Selector};
    
    let client = reqwest::Client::builder()
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        .timeout(std::time::Duration::from_secs(4))
        .connect_timeout(std::time::Duration::from_secs(2))
        .redirect(reqwest::redirect::Policy::limited(3))
        .build()?;
    
    let html = client.get(url).send().await?.text().await?;
    let document = Html::parse_document(&html);
    
    // Extract text from content-bearing elements only
    let selectors = ["article", "main", "p", "h1", "h2", "h3", "li"];
    let mut text_parts: Vec<String> = Vec::new();
    
    for sel_str in selectors {
        if let Ok(selector) = Selector::parse(sel_str) {
            for element in document.select(&selector) {
                let text: String = element.text().collect::<Vec<_>>().join(" ");
                let trimmed = text.trim().to_string();
                if trimmed.len() > 20 && !trimmed.contains("cookie")
                    && !trimmed.contains("subscribe") && !trimmed.contains("javascript")
                {
                    text_parts.push(trimmed);
                }
            }
        }
    }
    
    let full_text = text_parts.join("\n");
    if full_text.len() > max_chars {
        Ok(format!("{}...", &full_text[..max_chars]))
    } else {
        Ok(full_text)
    }
}

/// Enrich search results by fetching actual page content from top URLs.
/// Fetches up to `max_fetch` pages concurrently with timeout protection.
pub async fn enrich_results(results: &mut Vec<SearchResult>, max_fetch: usize) {
    let urls: Vec<(usize, String)> = results.iter().enumerate()
        .take(max_fetch)
        .filter(|(_, r)| !r.url.is_empty() && r.url.starts_with("http"))
        .map(|(i, r)| (i, r.url.clone()))
        .collect();
    
    // Fetch pages concurrently
    let fetches: Vec<_> = urls.into_iter().map(|(idx, url)| {
        let url_clone = url.clone();
        async move {
            match fetch_page_content(&url_clone, 800).await {
                Ok(content) if !content.trim().is_empty() => {
                    info!("[WebSearch] Fetched {} chars from {}", content.len(), &url_clone[..url_clone.len().min(60)]);
                    Some((idx, content))
                }
                Ok(_) => {
                    debug!("[WebSearch] Empty content from {}", &url_clone[..url_clone.len().min(60)]);
                    None
                }
                Err(e) => {
                    debug!("[WebSearch] Failed to fetch {}: {}", &url_clone[..url_clone.len().min(60)], e);
                    None
                }
            }
        }
    }).collect();
    
    let fetched: Vec<Option<(usize, String)>> = futures_util::future::join_all(fetches).await;
    
    for item in fetched.into_iter().flatten() {
        let (idx, content) = item;
        if idx < results.len() {
            // Append fetched content to the snippet
            if results[idx].snippet.is_empty() {
                results[idx].snippet = content;
            } else {
                results[idx].snippet = format!("{}\n{}", results[idx].snippet, content);
            }
        }
    }
}

// Simple URL encoding without external crate
fn url_encode(s: &str) -> String {
    s.chars().map(|c| {
        if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' || c == '~' {
            c.to_string()
        } else {
            format!("%{:02X}", c as u8)
        }
    }).collect()
}

fn url_decode(s: &str) -> String {
    let mut result = String::new();
    let mut chars = s.chars().peekable();
    
    while let Some(c) = chars.next() {
        if c == '%' {
            let hex: String = chars.by_ref().take(2).collect();
            if let Ok(byte) = u8::from_str_radix(&hex, 16) {
                result.push(byte as char);
            } else {
                result.push('%');
                result.push_str(&hex);
            }
        } else if c == '+' {
            result.push(' ');
        } else {
            result.push(c);
        }
    }
    
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_web_search_size() {
        let results = web_search("latest AI news 2026", 5).await.unwrap();
        println!("Found {} results", results.len());
        let mut total_chars = 0;
        for (i, r) in results.iter().enumerate() {
            println!("Result {}: Title: {} chars, Snippet: {} chars", i, r.title.len(), r.snippet.len());
            println!("Snippet text: {}", r.snippet);
            total_chars += r.title.len() + r.snippet.len() + r.url.len();
        }
        println!("Total context size roughly: {} chars", total_chars);
        assert!(total_chars > 0);
    }
}
