//! # IndexedDB Storage Manager
//!
//! Provides persistent storage for conversations using IndexedDB via Rexie.
//! Features:
//! - Automatic checkpoint every 5 tokens for crash recovery
//! - Infinite-scroll chat history without increasing RAM
//! - Conversation persistence across sessions

use rexie::{Rexie, ObjectStore, TransactionMode};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wasm_bindgen::JsValue;
use std::sync::atomic::{AtomicBool, Ordering};

const DB_NAME: &str = "FRUST_CHAT_DB";
const DB_VERSION: u32 = 1;
const MESSAGES_STORE: &str = "messages";
const CONVERSATIONS_STORE: &str = "conversations";
const AGENTIC_PERSONAS_STORE: &str = "agentic_personas";

/// A single chat message
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredMessage {
    pub id: String,
    pub conversation_id: String,
    pub role: String, // "user" or "assistant"
    pub content: String,
    pub timestamp: i64,
    pub token_count: usize,
    /// Whether this is a thinking/reasoning message (hidden from user)
    pub is_thinking: bool,
}

/// Conversation metadata
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredConversation {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub message_count: usize,
    pub total_tokens: usize,
    /// Last checkpoint token count
    pub checkpoint_tokens: usize,
    /// Whether the conversation is pinned in the sidebar
    #[serde(default)]
    pub is_pinned: bool,
}

/// Agentic 5W1H Persona Cache
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredPersona {
    pub id: String,
    pub query: String,
    pub persona_text: String,
    pub timestamp: i64,
}

/// Checkpoint state for crash recovery
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointState {
    pub conversation_id: String,
    pub messages: Vec<StoredMessage>,
    pub token_count: usize,
    pub timestamp: i64,
}

/// Global storage state
static STORAGE_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Initialize the database
pub async fn init_storage() -> Result<(), String> {
    let rexie = Rexie::builder(DB_NAME)
        .version(DB_VERSION)
        .add_object_store(ObjectStore::new(MESSAGES_STORE).key_path("id"))
        .add_object_store(ObjectStore::new(CONVERSATIONS_STORE).key_path("id"))
        .add_object_store(ObjectStore::new(AGENTIC_PERSONAS_STORE).key_path("id"))
        .build()
        .await
        .map_err(|e| format!("Failed to create IndexedDB: {:?}", e))?;

    // Store in a thread-local way (leak it since we need it for the app lifetime)
    std::mem::forget(rexie);
    
    STORAGE_INITIALIZED.store(true, Ordering::Relaxed);
    web_sys::console::log_1(&"IndexedDB storage initialized".into());
    Ok(())
}

/// Check if storage is initialized
pub fn is_storage_initialized() -> bool {
    STORAGE_INITIALIZED.load(Ordering::Relaxed)
}

/// Get database instance (creates new connection each time for thread safety)
async fn get_db() -> Result<Rexie, String> {
    Rexie::builder(DB_NAME)
        .version(DB_VERSION)
        .add_object_store(ObjectStore::new(MESSAGES_STORE).key_path("id"))
        .add_object_store(ObjectStore::new(CONVERSATIONS_STORE).key_path("id"))
        .add_object_store(ObjectStore::new(AGENTIC_PERSONAS_STORE).key_path("id"))
        .build()
        .await
        .map_err(|e| format!("Failed to open IndexedDB: {:?}", e))
}

/// Save a message to IndexedDB
pub async fn save_message(message: &StoredMessage) -> Result<(), String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[MESSAGES_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(MESSAGES_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let json = serde_json::to_string(message)
        .map_err(|e| format!("Failed to serialize message: {:?}", e))?;
    
    let js_value = js_sys::JSON::parse(&json)
        .map_err(|e| format!("Failed to parse JSON: {:?}", e))?;
    
    store
        .put(&js_value, None)
        .await
        .map_err(|e| format!("Failed to put message: {:?}", e))?;
    
    Ok(())
}

/// Load messages for a conversation (with pagination for infinite scroll)
pub async fn load_messages(
    conversation_id: &str,
    offset: usize,
    limit: usize,
) -> Result<Vec<StoredMessage>, String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[MESSAGES_STORE], TransactionMode::ReadOnly)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(MESSAGES_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    // Get all messages
    let all_messages = store
        .get_all(None, None)
        .await
        .map_err(|e| format!("Failed to get messages: {:?}", e))?;
    
    let mut messages: Vec<StoredMessage> = all_messages
        .into_iter()
        .filter_map(|value| {
            let json = js_sys::JSON::stringify(&value).ok()?;
            let json_str = json.as_string()?;
            let msg: StoredMessage = serde_json::from_str(&json_str).ok()?;
            Some(msg)
        })
        .filter(|m| m.conversation_id == conversation_id && !m.is_thinking)
        .collect();
    
    // Sort by timestamp
    messages.sort_by_key(|m| m.timestamp);
    
    // Apply pagination
    let start = offset.min(messages.len());
    let end = (offset + limit).min(messages.len());
    
    Ok(messages[start..end].to_vec())
}

/// Save conversation metadata
pub async fn save_conversation(conversation: &StoredConversation) -> Result<(), String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let json = serde_json::to_string(conversation)
        .map_err(|e| format!("Failed to serialize conversation: {:?}", e))?;
    
    let js_value = js_sys::JSON::parse(&json)
        .map_err(|e| format!("Failed to parse JSON: {:?}", e))?;
    
    store
        .put(&js_value, None)
        .await
        .map_err(|e| format!("Failed to put conversation: {:?}", e))?;
    
    Ok(())
}

/// List all conversations
pub async fn list_conversations() -> Result<Vec<StoredConversation>, String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadOnly)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let all = store
        .get_all(None, None)
        .await
        .map_err(|e| format!("Failed to get conversations: {:?}", e))?;
    
    let mut conversations: Vec<StoredConversation> = all
        .into_iter()
        .filter_map(|value| {
            let json = js_sys::JSON::stringify(&value).ok()?;
            let json_str = json.as_string()?;
            let conv: StoredConversation = serde_json::from_str(&json_str).ok()?;
            Some(conv)
        })
        .collect();
    
    // Sort by pinned status (pinned first), then by updated_at descending
    conversations.sort_by(|a, b| {
        match (a.is_pinned, b.is_pinned) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => b.updated_at.cmp(&a.updated_at),
        }
    });
    
    Ok(conversations)
}

/// Get a specific conversation by ID
pub async fn get_conversation(conversation_id: &str) -> Result<Option<StoredConversation>, String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadOnly)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let key = js_sys::JsString::from(conversation_id).into();
    let value_opt = store
        .get(key)
        .await
        .map_err(|e| format!("Failed to get conversation: {:?}", e))?;
    
    let value = match value_opt {
        Some(v) => v,
        None => return Ok(None),
    };
    
    if value.is_undefined() || value.is_null() {
        return Ok(None);
    }
    
    let json = js_sys::JSON::stringify(&value)
        .map_err(|e| format!("Failed to stringify: {:?}", e))?;
    
    if let Some(json_str) = json.as_string() {
        let conv: StoredConversation = serde_json::from_str(&json_str)
            .map_err(|e| format!("Failed to deserialize: {:?}", e))?;
        Ok(Some(conv))
    } else {
        Ok(None)
    }
}

/// Update a conversation's pinned state
pub async fn set_conversation_pinned(conversation_id: &str, is_pinned: bool) -> Result<(), String> {
    if let Some(mut conv) = get_conversation(conversation_id).await? {
        conv.is_pinned = is_pinned;
        save_conversation(&conv).await?;
    }
    Ok(())
}

/// Increment conversation message count and update updated_at
pub async fn increment_message_count(conversation_id: &str) -> Result<(), String> {
    if let Some(mut conv) = get_conversation(conversation_id).await? {
        conv.message_count += 1;
        conv.updated_at = js_sys::Date::now() as i64;
        save_conversation(&conv).await?;
    }
    Ok(())
}

/// Set conversation title
pub async fn set_conversation_title(conversation_id: &str, title: &str) -> Result<(), String> {
    if let Some(mut conv) = get_conversation(conversation_id).await? {
        conv.title = title.to_string();
        save_conversation(&conv).await?;
    }
    Ok(())
}

/// Delete a conversation and all its messages
pub async fn delete_conversation(conversation_id: &str) -> Result<(), String> {
    let db = get_db().await?;
    
    // Delete messages first
    let msg_transaction = db
        .transaction(&[MESSAGES_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let msg_store = msg_transaction
        .store(MESSAGES_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let all_messages = msg_store
        .get_all(None, None)
        .await
        .map_err(|e| format!("Failed to get messages: {:?}", e))?;
    
    for value in all_messages {
        let json = js_sys::JSON::stringify(&value).ok();
        if let Some(json_str) = json.and_then(|j| j.as_string()) {
            if let Ok(msg) = serde_json::from_str::<StoredMessage>(&json_str) {
                if msg.conversation_id == conversation_id {
                    let key = js_sys::JSON::parse(&serde_json::to_string(&msg.id).unwrap()).unwrap();
                    msg_store.delete(key).await.ok();
                }
            }
        }
    }
    
    // Delete conversation metadata
    let conv_transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let conv_store = conv_transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let key = JsValue::from_str(conversation_id);
    conv_store
        .delete(key)
        .await
        .map_err(|e| format!("Failed to delete conversation: {:?}", e))?;
    
    Ok(())
}

/// Create a checkpoint for crash recovery
pub async fn create_checkpoint(
    conversation_id: &str,
    messages: &[StoredMessage],
    token_count: usize,
) -> Result<(), String> {
    let checkpoint = CheckpointState {
        conversation_id: conversation_id.to_string(),
        messages: messages.to_vec(),
        token_count,
        timestamp: js_sys::Date::now() as i64,
    };
    
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let checkpoint_key = format!("checkpoint_{}", conversation_id);
    let json = serde_json::to_string(&checkpoint)
        .map_err(|e| format!("Failed to serialize checkpoint: {:?}", e))?;
    
    let js_value = js_sys::JSON::parse(&json)
        .map_err(|e| format!("Failed to parse JSON: {:?}", e))?;
    let key = JsValue::from_str(&checkpoint_key);
    
    store
        .put(&js_value, Some(&key))
        .await
        .map_err(|e| format!("Failed to save checkpoint: {:?}", e))?;
    
    Ok(())
}

/// Load checkpoint for crash recovery
pub async fn load_checkpoint(conversation_id: &str) -> Result<Option<CheckpointState>, String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadOnly)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let checkpoint_key = format!("checkpoint_{}", conversation_id);
    let key = JsValue::from_str(&checkpoint_key);
    
    let value = store
        .get(key)
        .await
        .map_err(|e| format!("Failed to get checkpoint: {:?}", e))?;
    
    match value {
        Some(v) => {
            let json = js_sys::JSON::stringify(&v)
                .map_err(|e| format!("Failed to stringify: {:?}", e))?;
            let json_str = json.as_string()
                .ok_or("Failed to convert to string")?;
            
            let checkpoint: CheckpointState = serde_json::from_str(&json_str)
                .map_err(|e| format!("Failed to deserialize checkpoint: {:?}", e))?;
            
            Ok(Some(checkpoint))
        }
        None => Ok(None),
    }
}

/// Clear checkpoint after successful completion
pub async fn clear_checkpoint(conversation_id: &str) -> Result<(), String> {
    let db = get_db().await?;
    
    let transaction = db
        .transaction(&[CONVERSATIONS_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
    
    let store = transaction
        .store(CONVERSATIONS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
    
    let checkpoint_key = format!("checkpoint_{}", conversation_id);
    let key = JsValue::from_str(&checkpoint_key);
    
    store
        .delete(key)
        .await
        .map_err(|e| format!("Failed to delete checkpoint: {:?}", e))?;
    
    Ok(())
}

/// Generate a new conversation ID
pub fn generate_conversation_id() -> String {
    Uuid::new_v4().to_string()
}

/// Generate a new message ID
pub fn generate_message_id() -> String {
    Uuid::new_v4().to_string()
}

// ─── Persona Caching (IndexedDB Warm-Start) ──────────────────────────────────

fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let len_a = a_chars.len();
    let len_b = b_chars.len();
    
    if len_a == 0 { return len_b; }
    if len_b == 0 { return len_a; }
    
    let mut v0: Vec<usize> = (0..=len_b).collect();
    let mut v1: Vec<usize> = vec![0; len_b + 1];
    
    for i in 0..len_a {
        v1[0] = i + 1;
        for j in 0..len_b {
            let cost = if a_chars[i] == b_chars[j] { 0 } else { 1 };
            v1[j + 1] = std::cmp::min(
                std::cmp::min(v1[j] + 1, v0[j + 1] + 1),
                v0[j] + cost
            );
        }
        std::mem::swap(&mut v0, &mut v1);
    }
    v0[len_b]
}

/// Calculate similarity score from 0.0 to 1.0 (1.0 is exact match)
fn similarity_score(a: &str, b: &str) -> f64 {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();
    let l_distance = levenshtein(&a_lower, &b_lower);
    let max_len = std::cmp::max(a_lower.len(), b_lower.len());
    if max_len == 0 {
        1.0
    } else {
        1.0 - (l_distance as f64 / max_len as f64)
    }
}

/// Save a generated 5W1H Persona to IndexedDB
pub async fn save_persona(query: &str, persona_text: &str) -> Result<(), String> {
    let db = get_db().await?;
    let transaction = db
        .transaction(&[AGENTIC_PERSONAS_STORE], TransactionMode::ReadWrite)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
        
    let store = transaction
        .store(AGENTIC_PERSONAS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
        
    let persona = StoredPersona {
        id: Uuid::new_v4().to_string(),
        query: query.to_string(),
        persona_text: persona_text.to_string(),
        timestamp: js_sys::Date::now() as i64,
    };
    
    let json = serde_json::to_string(&persona)
        .map_err(|e| format!("Failed to serialize persona: {:?}", e))?;
    let js_value = js_sys::JSON::parse(&json)
        .map_err(|e| format!("Failed to parse JSON: {:?}", e))?;
        
    store.put(&js_value, None).await
        .map_err(|e| format!("Failed to put persona: {:?}", e))?;
    
    Ok(())
}

/// Find a cached persona using >90% string similarity.
/// This prevents the model from "thinking" again on similar queries.
pub async fn find_similar_persona(query: &str) -> Result<Option<String>, String> {
    let db = get_db().await?;
    let transaction = db
        .transaction(&[AGENTIC_PERSONAS_STORE], TransactionMode::ReadOnly)
        .map_err(|e| format!("Failed to create transaction: {:?}", e))?;
        
    let store = transaction
        .store(AGENTIC_PERSONAS_STORE)
        .map_err(|e| format!("Failed to get store: {:?}", e))?;
        
    let all = store.get_all(None, None).await
        .map_err(|e| format!("Failed to get personas: {:?}", e))?;
        
    let mut best_match = None;
    let mut highest_score = 0.0;
    
    for value in all {
        if let Ok(json_str) = js_sys::JSON::stringify(&value).and_then(|j| j.as_string().ok_or(JsValue::NULL)) {
            if let Ok(persona) = serde_json::from_str::<StoredPersona>(&json_str) {
                let score = similarity_score(query, &persona.query);
                if score > highest_score {
                    highest_score = score;
                    // > 90% match threshold
                    if score >= 0.90 {
                        best_match = Some(persona.persona_text);
                    }
                }
            }
        }
    }
    
    if highest_score >= 0.90 {
        web_sys::console::log_1(&format!("[Agentic Personas] Found cached 5W1H match! Similarity: {:.2}", highest_score).into());
    } else {
        web_sys::console::log_1(&format!("[Agentic Personas] No cache match found. Highest similarity: {:.2}", highest_score).into());
    }
    
    Ok(best_match)
}
