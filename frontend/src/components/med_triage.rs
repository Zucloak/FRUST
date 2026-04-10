//! # Med-Triage Cog — Privacy-First Medical Symptom Self-Check

use leptos::prelude::*;
use serde::{Deserialize, Serialize};
use wasm_bindgen_futures::spawn_local;
use uuid::Uuid;

use crate::tauri_bridge;

// ─── Types ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub enum TriageState {
    Idle,
    GeneratingQuestions,
    Answering,
    Analyzing,
    ResultsReady,
    Error(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TriageQuestion {
    pub id: String,
    pub question: String,
    pub question_type: QuestionType,
    pub options: Vec<String>,
    pub placeholder: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum QuestionType {
    SingleChoice,
    MultipleChoice,
    FreeText,
    YesNo,
    Scale,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TriageAnswer {
    pub question_id: String,
    pub answer: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiagnosisResult {
    pub condition: String,
    pub description: String,
    pub severity: f64,
    pub commonality: f64,
    pub recovery: f64,
    pub confidence: f64,
    pub recommendations: Vec<String>,
    pub warning_signs: Vec<String>,
    pub differential_diagnoses: Vec<DifferentialDiagnosis>,
    #[serde(default)]
    pub home_remedies: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DifferentialDiagnosis {
    pub condition: String,
    pub likelihood: f64,
}

/// Normalize malformed DIAGNOSIS tags from small models.
/// Handles: [D IAGNOSIS], [ DIAGNOSIS], [D I A G N O S I S], [/ DIAGNOSIS], etc.
/// Uses pure string manipulation (no regex) for WASM compatibility.
pub fn normalize_diagnosis_tags(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    let mut result = String::with_capacity(text.len());
    let mut i = 0;

    while i < len {
        if chars[i] == '[' {
            if let Some((is_closing, end_idx)) = try_match_diagnosis_tag(&chars, i, len) {
                if is_closing {
                    result.push_str("[/DIAGNOSIS]");
                } else {
                    result.push_str("[DIAGNOSIS]");
                }
                i = end_idx;
                continue;
            }
        }
        result.push(chars[i]);
        i += 1;
    }

    result
}

/// Try to match a (possibly malformed) DIAGNOSIS tag starting at position `start`.
/// Returns Some((is_closing, end_index)) if matched, None otherwise.
/// Matches patterns like: [DIAGNOSIS], [D IAGNOSIS], [ DIAGNOSIS ], [/ DIAGNOSIS], etc.
fn try_match_diagnosis_tag(chars: &[char], start: usize, len: usize) -> Option<(bool, usize)> {
    let mut pos = start;

    // Must start with '['
    if pos >= len || chars[pos] != '[' { return None; }
    pos += 1;

    // Skip whitespace after '['
    while pos < len && chars[pos].is_whitespace() { pos += 1; }

    // Check for optional '/' (closing tag)
    let is_closing = if pos < len && chars[pos] == '/' {
        pos += 1;
        while pos < len && chars[pos].is_whitespace() { pos += 1; }
        true
    } else {
        false
    };

    // Try to match "DIAGNOSIS" with optional spaces between letters (case-insensitive)
    let expected: &[u8] = b"DIAGNOSIS";
    for &exp_ch in expected {
        while pos < len && chars[pos].is_whitespace() { pos += 1; }
        if pos >= len { return None; }
        if chars[pos].to_ascii_uppercase() != exp_ch as char { return None; }
        pos += 1;
    }

    // Skip whitespace after "DIAGNOSIS"
    while pos < len && chars[pos].is_whitespace() { pos += 1; }

    // Must end with ']'
    if pos >= len || chars[pos] != ']' { return None; }
    pos += 1;

    Some((is_closing, pos))
}

/// Strip the entire [DIAGNOSIS]...[/DIAGNOSIS] block (and any trailing malformed fragments)
/// from display text. Uses robust normalization to handle 0.5B model output.
/// Since the diagnosis block is always at the end of the AI response, we simply
/// strip from the first [DIAGNOSIS] tag to the end of the string.
pub fn strip_diagnosis_block(text: &str) -> String {
    let normalized = normalize_diagnosis_tags(text);

    // Find the first [DIAGNOSIS] tag and strip everything from there to the end.
    // This handles duplicate blocks, junk fragments, and missing closing tags.
    if let Some(start) = normalized.find("[DIAGNOSIS]") {
        return normalized[..start].to_string();
    }

    // No diagnosis tag found — return as-is
    normalized
}

/// Remove trailing commas before `}` or `]` in a JSON string.
/// Handles the common 0.5B model error of producing `", }` or `", ]`.
/// Pure string manipulation — no regex needed.
fn remove_trailing_commas(json: &str) -> String {
    let bytes = json.as_bytes();
    let len = bytes.len();
    let mut result = Vec::with_capacity(len);
    let mut in_string = false;
    let mut escape_next = false;
    let mut i = 0;

    while i < len {
        let ch = bytes[i];

        if escape_next {
            result.push(ch);
            escape_next = false;
            i += 1;
            continue;
        }

        if ch == b'\\' && in_string {
            result.push(ch);
            escape_next = true;
            i += 1;
            continue;
        }

        if ch == b'"' {
            in_string = !in_string;
            result.push(ch);
            i += 1;
            continue;
        }

        if in_string {
            result.push(ch);
            i += 1;
            continue;
        }

        // Outside strings: if we see ',' followed by whitespace then '}' or ']', skip the comma
        if ch == b',' {
            // Look ahead: skip whitespace, check if next non-ws char is } or ]
            let mut j = i + 1;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < len && (bytes[j] == b'}' || bytes[j] == b']') {
                // Skip the comma (don't push it), but keep the whitespace
                i += 1;
                continue;
            }
        }

        result.push(ch);
        i += 1;
    }

    String::from_utf8(result).unwrap_or_else(|_| json.to_string())
}

/// Extract the first complete JSON object `{...}` from text starting at the given position.
/// Uses brace-matching to handle nested objects.
fn extract_json_object(text: &str, start_from: usize) -> Option<String> {
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape_next = false;
    let mut json_start = None;
    
    for i in start_from..bytes.len() {
        let ch = bytes[i];
        
        if escape_next {
            escape_next = false;
            continue;
        }
        
        if ch == b'\\' && in_string {
            escape_next = true;
            continue;
        }
        
        if ch == b'"' {
            in_string = !in_string;
            continue;
        }
        
        if in_string {
            continue;
        }
        
        if ch == b'{' {
            if depth == 0 {
                json_start = Some(i);
            }
            depth += 1;
        } else if ch == b'}' {
            depth -= 1;
            if depth == 0 {
                if let Some(start) = json_start {
                    return Some(text[start..=i].to_string());
                }
            }
        }
    }
    
    // If we have an unclosed JSON object, try to auto-close it
    if depth > 0 {
        if let Some(start) = json_start {
            let mut json = text[start..].to_string();
            // Add missing closing braces
            for _ in 0..depth {
                json.push('}');
            }
            return Some(json);
        }
    }
    
    None
}

/// Parse diagnosis JSON from AI response text.
/// Robust against malformed tags from 0.5B models: [D IAGNOSIS], [ DIAGNOSIS],
/// duplicate blocks, truncated JSON, etc.
pub fn parse_diagnosis_from_text(text: &str) -> Option<DiagnosisResult> {
    let normalized = normalize_diagnosis_tags(text);
    
    // Find the first [DIAGNOSIS] tag
    let tag = "[DIAGNOSIS]";
    let tag_start = normalized.find(tag)?;
    let search_from = tag_start + tag.len();
    
    // Extract JSON using brace-matching (doesn't rely on [/DIAGNOSIS] tag)
    let json_str = extract_json_object(&normalized, search_from)?;
    
    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct ExtendedDiagnosis {
        condition: String,
        severity: f64,
        commonality: f64,
        recovery: f64,
        #[serde(default)]
        recommendations: Vec<String>,
        #[serde(default)]
        warning_signs: Vec<String>,
        #[serde(default)]
        differentials: Vec<DifferentialDiagnosis>,
    }
    
    // Try to parse the extracted JSON; if it fails, attempt repairs
    let ext: ExtendedDiagnosis = serde_json::from_str(&json_str)
        .or_else(|_| {
            // Attempt repair: remove trailing commas before } or ]
            let repaired = remove_trailing_commas(&json_str);
            serde_json::from_str(&repaired)
        })
        .ok()?;
    
    // Validate that we got meaningful data
    if ext.condition.is_empty() {
        return None;
    }
    
    // Deduplicate and truncate recommendations (max 3, no duplicates)
    let mut recommendations: Vec<String> = ext.recommendations;
    recommendations.dedup_by(|a, b| a.trim().eq_ignore_ascii_case(b.trim()));
    recommendations.retain(|r| !r.trim().is_empty());
    recommendations.truncate(3);
    if recommendations.is_empty() {
        recommendations = vec!["Consult a healthcare professional for proper diagnosis".to_string()];
    }
    
    // Deduplicate and truncate warning_signs (max 2, no duplicates)
    let mut warning_signs = ext.warning_signs;
    warning_signs.dedup_by(|a, b| a.trim().eq_ignore_ascii_case(b.trim()));
    warning_signs.retain(|r| !r.trim().is_empty());
    warning_signs.truncate(2);
    if warning_signs.is_empty() {
        warning_signs = vec!["Symptoms worsen significantly".to_string(), "High fever develops".to_string()];
    }
    
    // Build differentials with fallback (max 2)
    let mut differential_diagnoses = ext.differentials;
    differential_diagnoses.truncate(2);
    
    // Generate description programmatically from condition and severity
    let description = generate_description(&ext.condition, ext.severity);
    
    // Generate home remedies programmatically based on condition and severity
    let home_remedies = generate_home_remedies(&ext.condition, ext.severity);
    
    Some(DiagnosisResult {
        condition: ext.condition,
        description,
        severity: ext.severity,
        commonality: ext.commonality,
        recovery: ext.recovery,
        confidence: 70.0,
        recommendations,
        warning_signs,
        differential_diagnoses,
        home_remedies,
    })
}

/// Generate home remedies programmatically based on condition keywords and severity.
/// Only returns remedies for non-serious conditions (severity < 40).
fn generate_home_remedies(condition: &str, severity: f64) -> Vec<String> {
    if severity >= 40.0 {
        return vec![];
    }
    
    let cond_lower = condition.to_lowercase();
    let mut remedies: Vec<String> = vec![];
    
    // Match common condition keywords to appropriate home remedies
    if cond_lower.contains("headache") || cond_lower.contains("migraine") || cond_lower.contains("tension") {
        remedies.push("Rest in a quiet, dark room".to_string());
        remedies.push("Apply a cold or warm compress to the forehead".to_string());
        remedies.push("Stay hydrated and limit caffeine".to_string());
    } else if cond_lower.contains("cold") || cond_lower.contains("flu") || cond_lower.contains("cough") || cond_lower.contains("bronchitis") {
        remedies.push("Drink warm fluids like honey and lemon tea".to_string());
        remedies.push("Use a humidifier or steam inhalation".to_string());
        remedies.push("Get plenty of rest and stay hydrated".to_string());
    } else if cond_lower.contains("sprain") || cond_lower.contains("strain") || cond_lower.contains("foot") || cond_lower.contains("ankle") || cond_lower.contains("fasciitis") || cond_lower.contains("tendinitis") || cond_lower.contains("muscle") {
        remedies.push("Apply ice for 15-20 minutes every few hours".to_string());
        remedies.push("Rest and elevate the affected area".to_string());
        remedies.push("Use over-the-counter pain relief like ibuprofen".to_string());
    } else if cond_lower.contains("stomach") || cond_lower.contains("nausea") || cond_lower.contains("indigestion") || cond_lower.contains("gastritis") {
        remedies.push("Sip ginger or peppermint tea".to_string());
        remedies.push("Eat small, bland meals (BRAT diet)".to_string());
        remedies.push("Avoid spicy, fatty, or acidic foods".to_string());
    } else if cond_lower.contains("back") || cond_lower.contains("sciatica") || cond_lower.contains("spine") {
        remedies.push("Apply heat or ice to the affected area".to_string());
        remedies.push("Gentle stretching and walking".to_string());
        remedies.push("Maintain good posture and avoid heavy lifting".to_string());
    } else if cond_lower.contains("skin") || cond_lower.contains("rash") || cond_lower.contains("eczema") || cond_lower.contains("dermatitis") {
        remedies.push("Apply moisturizer regularly".to_string());
        remedies.push("Avoid harsh soaps and hot water".to_string());
        remedies.push("Use over-the-counter hydrocortisone cream".to_string());
    } else if cond_lower.contains("throat") || cond_lower.contains("pharyngitis") || cond_lower.contains("tonsil") {
        remedies.push("Gargle with warm salt water".to_string());
        remedies.push("Drink warm liquids with honey".to_string());
        remedies.push("Use throat lozenges for relief".to_string());
    } else if cond_lower.contains("allergy") || cond_lower.contains("rhinitis") || cond_lower.contains("sinus") {
        remedies.push("Use a saline nasal rinse".to_string());
        remedies.push("Try over-the-counter antihistamines".to_string());
        remedies.push("Avoid known allergens and triggers".to_string());
    } else {
        // Generic remedies for any non-serious condition
        remedies.push("Get plenty of rest and stay hydrated".to_string());
        remedies.push("Use over-the-counter pain relief as directed".to_string());
        remedies.push("Monitor symptoms and seek care if they worsen".to_string());
    }
    
    remedies.truncate(3);
    remedies
}

/// Generate a brief description programmatically based on condition and severity.
fn generate_description(condition: &str, severity: f64) -> String {
    let severity_desc = if severity >= 70.0 {
        "a serious"
    } else if severity >= 40.0 {
        "a moderate"
    } else {
        "a mild"
    };
    
    format!(
        "Based on the assessment, {} appears to be {} condition that may require medical attention. Consult a healthcare professional for proper diagnosis and treatment.",
        condition, severity_desc
    )
}

// ─── Health Facts for Loading ─────────────────────────────────────────────────

const HEALTH_FACTS: &[&str] = &[
    "Drinking water can improve brain function by 30%",
    "Your brain uses 20% of your body's total energy",
    "The human heart beats about 100,000 times per day",
    "Adults need 7-9 hours of sleep for optimal health",
    "Walking 10,000 steps a day can reduce heart disease risk by 40%",
    "Just 30 minutes of exercise boosts mood for 12 hours",
    "Dark chocolate (70%+) is good for heart health",
    "Laughing for 15 minutes burns about 40 calories",
    "Your nose can remember over 50,000 different scents",
    "The average person takes about 20,000 breaths per day",
    "Honey never spoils — edible honey has been found in ancient Egyptian tombs",
    "Your stomach lining replaces itself every 3-4 days to avoid self-digestion",
    "Bones are about 5x stronger than steel by weight",
    "The human body contains enough iron to make a 3-inch nail",
    "Sneezes travel at up to 100 mph — faster than a cheetah",
    "Your eyes can distinguish about 10 million different colors",
    "The liver can regenerate from just 25% of its tissue",
    "Fingernails grow about 3.5mm per month — faster than toenails",
    "Red blood cells take about 20 seconds to circle your entire body",
    "The average adult has about 2,000 taste buds",
    "Your brain generates about 12-25 watts of electricity — enough to power a low-wattage LED bulb",
    "Muscles make up about 40% of your body weight",
    "The smallest bone in your body is in your ear — the stapes, only 3mm long",
    "Your skin is your largest organ and weighs about 8 pounds",
    "The average human heart pumps about 2,000 gallons of blood per day",
    "Crying releases stress hormones — it's literally good for you",
    "Your body produces about 25 million new cells per second",
    "Coffee is the #1 source of antioxidants in the Western diet",
];

/// Get a random health fact (public — used by chat.rs for loading state)
pub fn get_random_health_fact() -> &'static str {
    HEALTH_FACTS[uuid::Uuid::new_v4().as_u128() as usize % HEALTH_FACTS.len()]
}

// ─── Triage Questionnaire Session ─────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct TriageSession {
    pub id: String,
    pub initial_symptom: String,
    pub questions: Vec<TriageQuestion>,
    pub answers: Vec<(String, String)>,
    pub current_index: usize,
    pub state: TriageState,
    pub result: Option<DiagnosisResult>,
    pub loading_fact: String,
}

impl Default for TriageSession {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            initial_symptom: String::new(),
            questions: Vec::new(),
            answers: Vec::new(),
            current_index: 0,
            state: TriageState::Idle,
            result: None,
            loading_fact: get_random_health_fact().to_string(),
        }
    }
}

// ─── CSS Styles ───────────────────────────────────────────────────────────────

pub fn get_triage_styles() -> &'static str {
    r#"
.triage-questionnaire {
    background: linear-gradient(135deg, rgba(30, 40, 50, 0.95), rgba(20, 30, 40, 0.98));
    border: 1px solid rgba(0, 200, 150, 0.3);
    border-radius: 16px;
    padding: 24px;
    margin: 16px 0;
    max-width: 500px;
}
.triage-header { text-align: center; margin-bottom: 20px; }
.triage-icon { font-size: 48px; margin-bottom: 8px; }
.triage-title { font-size: 18px; font-weight: 600; color: #00c896; margin-bottom: 4px; }
.triage-symptom { font-size: 14px; color: rgba(255, 255, 255, 0.7); font-style: italic; }
.triage-dots { display: flex; justify-content: center; gap: 8px; margin-bottom: 20px; }
.triage-dot {
    width: 28px; height: 28px; border-radius: 50%;
    border: 2px solid rgba(255, 255, 255, 0.3);
    background: rgba(255, 255, 255, 0.05);
    color: transparent; font-size: 12px; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
}
.triage-dot.current { border-color: #00c896; background: rgba(0, 200, 150, 0.2); color: #00c896; transform: scale(1.1); }
.triage-dot.answered { border-color: #4ecdc4; background: rgba(78, 205, 196, 0.2); color: #4ecdc4; }
.triage-question-card { background: rgba(255, 255, 255, 0.05); border-radius: 12px; padding: 20px; margin-bottom: 20px; }
.question-number { font-size: 12px; color: rgba(255, 255, 255, 0.5); margin-bottom: 8px; }
.question-text { font-size: 16px; color: #fff; margin-bottom: 16px; line-height: 1.5; }
.answer-section { margin-top: 12px; }
.triage-textarea {
    width: 100%; min-height: 80px; background: rgba(0, 0, 0, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 8px;
    padding: 12px; color: #fff; font-size: 14px; resize: vertical;
}
.triage-textarea:focus { outline: none; border-color: #00c896; }
.triage-options { display: flex; flex-wrap: wrap; gap: 10px; }
.option-btn {
    padding: 10px 20px; background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 8px;
    color: #fff; font-size: 14px; cursor: pointer;
}
.option-btn:hover { background: rgba(255, 255, 255, 0.15); }
.option-btn.selected { background: rgba(0, 200, 150, 0.3); border-color: #00c896; color: #00c896; }
.triage-scale { padding: 10px 0; }
.scale-slider { width: 100%; height: 8px; -webkit-appearance: none; background: rgba(255, 255, 255, 0.1); border-radius: 4px; }
.scale-slider::-webkit-slider-thumb { -webkit-appearance: none; width: 24px; height: 24px; background: #00c896; border-radius: 50%; cursor: pointer; }
.scale-labels { display: flex; justify-content: space-between; margin-top: 8px; font-size: 12px; color: rgba(255, 255, 255, 0.6); }
.scale-value { font-size: 18px; font-weight: 600; color: #00c896; }
.triage-nav { display: flex; justify-content: space-between; gap: 12px; }
.nav-btn { flex: 1; padding: 12px 20px; border-radius: 8px; font-size: 14px; font-weight: 500; cursor: pointer; }
.nav-btn.prev { background: rgba(255, 255, 255, 0.1); border: 1px solid rgba(255, 255, 255, 0.2); color: #fff; }
.nav-btn.next { background: rgba(0, 200, 150, 0.2); border: 1px solid #00c896; color: #00c896; }
.nav-btn.done { background: linear-gradient(135deg, #00c896, #00a080); border: none; color: #fff; font-weight: 600; }
.nav-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.triage-loading { text-align: center; padding: 40px 20px; }
.loading-spinner { position: relative; width: 80px; height: 80px; margin: 0 auto 20px; }
.spinner-ring { position: absolute; width: 100%; height: 100%; border: 3px solid transparent; border-top-color: #00c896; border-radius: 50%; animation: spin 1.5s linear infinite; }
.spinner-ring:nth-child(2) { width: 70%; height: 70%; top: 15%; left: 15%; border-top-color: #4ecdc4; animation-duration: 1.2s; animation-direction: reverse; }
.spinner-ring:nth-child(3) { width: 40%; height: 40%; top: 30%; left: 30%; border-top-color: #45b7d1; animation-duration: 0.9s; }
@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
.loading-text { font-size: 16px; color: #fff; margin-bottom: 12px; }
.loading-fact { font-size: 14px; color: rgba(255, 255, 255, 0.6); font-style: italic; max-width: 300px; margin: 0 auto; }
.triage-results { background: linear-gradient(135deg, rgba(30, 40, 50, 0.95), rgba(20, 30, 40, 0.98)); border: 1px solid rgba(0, 200, 150, 0.3); border-radius: 16px; padding: 24px; margin: 16px 0; max-width: 500px; }
.results-header { text-align: center; margin-bottom: 20px; }
.results-icon { font-size: 48px; margin-bottom: 8px; }
.results-title { font-size: 18px; font-weight: 600; color: #00c896; }
.condition-name { text-align: center; font-size: 22px; font-weight: 600; color: #fff; margin-bottom: 20px; padding: 12px; background: rgba(0, 200, 150, 0.1); border-radius: 8px; }
.metrics-grid { display: flex; justify-content: space-around; margin-bottom: 20px; }
.circular-metric { text-align: center; }
.metric-ring { position: relative; width: 80px; height: 80px; margin: 0 auto 8px; }
.progress-svg { width: 100%; height: 100%; }
.metric-value { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); font-size: 20px; font-weight: 600; color: #fff; }
.metric-label { font-size: 12px; color: rgba(255, 255, 255, 0.7); }
.results-description { font-size: 14px; color: rgba(255, 255, 255, 0.85); line-height: 1.6; margin-bottom: 16px; padding: 12px; background: rgba(255, 255, 255, 0.05); border-radius: 8px; }
.results-disclaimer { font-size: 12px; color: rgba(255, 200, 100, 0.9); text-align: center; padding: 12px; background: rgba(255, 200, 100, 0.1); border-radius: 8px; border: 1px solid rgba(255, 200, 100, 0.2); }
"#
}

// ─── Helper Functions ──────────────────────────────────────────────────────────

pub async fn generate_triage_questions(symptom: &str) -> Result<Vec<TriageQuestion>, String> {
    let prompt = format!(
        "Generate 4 medical triage questions for someone with this symptom: \"{}\"\n\n\
        CRITICAL: Every question MUST mention the specific body part and symptom from above.\n\
        - If symptom is \"foot pain\", ask about the FOOT (which part, walking, swelling, etc.) NOT about stomach or other body parts.\n\
        - If symptom is \"headache\", ask about the HEAD (location, light, throbbing) NOT about other body parts.\n\
        - If symptom is \"cough\", ask about the THROAT/LUNGS (phlegm, breathing, etc.) NOT about other body parts.\n\
        Do NOT use generic questions. Each question must be specific to the body part and symptom described.\n\n\
        Return a JSON array with this format:\n\
        [{{\"question\":\"...\",\"question_type\":\"FreeText|YesNo|Scale|SingleChoice\",\"options\":[...],\"placeholder\":\"...\"}}]\n\n\
        Cover these areas with symptom-specific questions:\n\
        1. When/how THIS specific symptom started\n\
        2. Severity or intensity (use Scale type)\n\
        3. What triggers or worsens THIS specific symptom in THIS body part\n\
        4. Related symptoms specific to THIS condition and body part\n\n\
        Output ONLY the JSON array.",
        symptom
    );
    
    let request = serde_json::json!({
        "request": {
            "prompt": prompt,
            "max_new_tokens": 256,
            "sampling": { "temperature": 0.7, "top_p": 0.9, "top_k": 40 },
            "sparsity": { "sparsity": 0.0 },
            "thinking_enabled": false,
        }
    });
    
    match tauri_bridge::invoke::<serde_json::Value, serde_json::Value>("generate", &request).await {
        Ok(response) => {
            if let Some(text) = response.get("text").and_then(|t| t.as_str()) {
                parse_questions_from_response(text)
            } else {
                Err("No text in response".to_string())
            }
        }
        Err(e) => Err(format!("Failed to generate questions: {}", e)),
    }
}

fn parse_questions_from_response(text: &str) -> Result<Vec<TriageQuestion>, String> {
    let start = text.find('[').ok_or("No JSON array found")?;
    let end = text.rfind(']').ok_or("No closing bracket found")?;
    let json_str = &text[start..=end];
    
    #[derive(Deserialize)]
    struct RawQuestion {
        question: String,
        #[serde(rename = "question_type")]
        question_type: String,
        #[serde(default)]
        options: Vec<String>,
        #[serde(default)]
        placeholder: String,
    }
    
    let raw: Vec<RawQuestion> = serde_json::from_str(json_str)
        .map_err(|e| format!("Failed to parse JSON: {}", e))?;
    
    Ok(raw.into_iter().map(|rq| {
        let q_type = match rq.question_type.as_str() {
            "YesNo" => QuestionType::YesNo,
            "Scale" => QuestionType::Scale,
            "SingleChoice" => QuestionType::SingleChoice,
            "MultipleChoice" => QuestionType::MultipleChoice,
            _ => QuestionType::FreeText,
        };
        
        TriageQuestion {
            id: Uuid::new_v4().to_string(),
            question: rq.question,
            question_type: q_type,
            options: rq.options,
            placeholder: rq.placeholder,
        }
    }).collect())
}

pub async fn analyze_triage_answers(
    symptom: &str,
    answers: &[(String, String)],
    questions: &[TriageQuestion],
) -> Result<DiagnosisResult, String> {
    let qa_text = answers.iter()
        .filter_map(|(qid, ans)| {
            questions.iter()
                .find(|q| &q.id == qid)
                .map(|q| format!("Q: {}\nA: {}", q.question, ans))
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    
    let prompt = format!(
        "Based on this symptom assessment, provide a brief medical assessment.\n\n\
        Initial Symptom: {}\n\n\
        Assessment Responses:\n{}\n\n\
        CRITICAL RULE - BODY PART MATCHING:\n\
        The condition you diagnose MUST affect the SAME body part mentioned in the symptom.\n\
        - If symptom is \"foot pain\" → diagnose a FOOT condition (Plantar Fasciitis, Sprain) NOT a stomach condition.\n\
        - If symptom is \"headache\" → diagnose a HEAD condition (Migraine, Tension Headache) NOT a foot condition.\n\
        The condition MUST be anatomically related to the body part described.\n\n\
        OTHER RULES:\n\
        - Do NOT repeat the symptom as the condition. Identify a SPECIFIC medical condition.\n\
        - Each array item MUST be unique. DO NOT repeat items.\n\
        - Keep all text SHORT.\n\n\
        Output ONLY this JSON. No other text. STOP after [/DIAGNOSIS]:\n\
        [DIAGNOSIS]{{\"condition\":\"Specific Condition\",\"severity\":50,\"commonality\":50,\"recovery\":50,\"recommendations\":[\"rec1\",\"rec2\",\"rec3\"],\"warning_signs\":[\"sign1\",\"sign2\"],\"differentials\":[{{\"condition\":\"Alt Condition\",\"likelihood\":30}}]}}[/DIAGNOSIS]\n\n\
        Rules:\n\
        - severity, commonality, recovery: 0-100\n\
        - recommendations: 3 items max, all different\n\
        - warning_signs: 2 items max, all different\n\
        - differentials: 1-2 items\n\
        - NO repeated items. STOP after [/DIAGNOSIS].",
        symptom, qa_text
    );
    
    let request = serde_json::json!({
        "request": {
            "prompt": prompt,
            "max_new_tokens": 180,
            "sampling": { "temperature": 0.6, "top_p": 0.9, "top_k": 40 },
            "sparsity": { "sparsity": 0.0 },
            "thinking_enabled": false,
        }
    });
    
    match tauri_bridge::invoke::<serde_json::Value, serde_json::Value>("generate", &request).await {
        Ok(response) => {
            if let Some(text) = response.get("text").and_then(|t| t.as_str()) {
                parse_diagnosis_from_text(text)
                    .ok_or_else(|| "Failed to parse diagnosis from response".to_string())
            } else {
                Err("No text in response".to_string())
            }
        }
        Err(e) => Err(format!("Failed to analyze: {}", e)),
    }
}

// ─── Legacy Component (kept for compatibility) ─────────────────────────────────

#[component]
pub fn MedTriage(
    visible: RwSignal<bool>,
    #[prop(optional)] initial_symptom: Option<RwSignal<String>>,
) -> impl IntoView {
    let session = RwSignal::new(TriageSession::default());
    
    // Watch for initial symptom
    Effect::new(move |_| {
        if let Some(ref initial_sig) = initial_symptom {
            let symptom = initial_sig.get_untracked();
            if !symptom.is_empty() {
                session.update(|s| {
                    s.initial_symptom = symptom.clone();
                    s.state = TriageState::GeneratingQuestions;
                });
                initial_sig.set(String::new());
            }
        }
    });
    
    view! {
        <style>{get_triage_styles()}</style>
        <Show when=move || visible.get()>
            <div class="triage-modal-overlay" style="position: fixed; top: 0; left: 0; right: 0; bottom: 0; background: rgba(0,0,0,0.8); display: flex; align-items: center; justify-content: center; z-index: 1000;">
                <div class="triage-modal" style="max-width: 500px; width: 90%;">
                    <div class="triage-questionnaire">
                        <div class="triage-header">
                            <div class="triage-icon">"🏥"</div>
                            <div class="triage-title">"Medical Symptom Assessment"</div>
                            <div class="triage-symptom">
                                {move || session.get().initial_symptom.clone()}
                            </div>
                        </div>
                        <div style="text-align: center; padding: 20px; color: rgba(255,255,255,0.7);">
                            "This feature is being redesigned. Please use the chat-based triage for now."
                        </div>
                    </div>
                </div>
            </div>
        </Show>
    }
}
