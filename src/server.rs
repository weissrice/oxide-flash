use crate::engine::{LoadedEngine, RunParams, StreamGenReport};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const INDEX_HTML: &str = include_str!("../assets/chat.html");
const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

struct ServerState {
    engine: Arc<Mutex<LoadedEngine>>,
    model_name: String,
    chat_template: ChatTemplateKind,
}

/// Automatically detected chat prompt format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    ChatMlThinking,
    ChatMl,
    Llama3,
    DeepSeek,
    DeepSeekThinking,
    Mistral,
    Gemma,
}

impl ChatTemplateKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ChatTemplateKind::ChatMlThinking => "chatml-thinking",
            ChatTemplateKind::ChatMl => "chatml",
            ChatTemplateKind::Llama3 => "llama3",
            ChatTemplateKind::DeepSeek => "deepseek",
            ChatTemplateKind::DeepSeekThinking => "deepseek-thinking",
            ChatTemplateKind::Mistral => "mistral",
            ChatTemplateKind::Gemma => "gemma",
        }
    }
}

/// Detect the chat template from the model's GGUF `tokenizer.chat_template`
/// metadata, falling back to the architecture name when it is absent or
/// unrecognized.
pub fn detect_chat_template(raw_template: Option<&str>, arch: &str) -> ChatTemplateKind {
    if let Some(raw) = raw_template {
        if raw.contains("<|start_header_id|>") {
            return ChatTemplateKind::Llama3;
        }
        if raw.contains("<｜User｜>") || raw.contains("<|User|>") {
            return if raw.contains("<think>") {
                ChatTemplateKind::DeepSeekThinking
            } else {
                ChatTemplateKind::DeepSeek
            };
        }
        if raw.contains("<start_of_turn>") {
            return ChatTemplateKind::Gemma;
        }
        if raw.contains("[INST]") {
            return ChatTemplateKind::Mistral;
        }
        if raw.contains("<|im_start|>") {
            return if raw.contains("<think>") || raw.contains("enable_thinking") {
                ChatTemplateKind::ChatMlThinking
            } else {
                ChatTemplateKind::ChatMl
            };
        }
    }
    let lower = arch.to_ascii_lowercase();
    if lower.contains("qwen3") || lower.contains("qwen4") {
        ChatTemplateKind::ChatMlThinking
    } else if lower.contains("llama") {
        ChatTemplateKind::Llama3
    } else if lower.contains("gemma") {
        ChatTemplateKind::Gemma
    } else if lower.contains("deepseek") {
        ChatTemplateKind::DeepSeek
    } else if lower.contains("mistral") || lower.contains("mixtral") {
        ChatTemplateKind::Mistral
    } else {
        ChatTemplateKind::ChatMl
    }
}

/// Format chat messages for the detected template, returning the prompt and
/// an optional opening stream prefix (e.g. `<think>\n`) that the model expects
/// to be part of the emitted assistant content.
pub fn format_chat_prompt(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> (String, Option<&'static str>) {
    match kind {
        ChatTemplateKind::ChatMlThinking => (
            format_chatml_with_thinking(messages, Some(enable_thinking)),
            if enable_thinking {
                Some("<think>\n")
            } else {
                None
            },
        ),
        ChatTemplateKind::ChatMl => (format_chatml(messages), None),
        ChatTemplateKind::Llama3 => {
            let mut prompt = String::from("<|begin_of_text|>");
            for message in messages {
                prompt.push_str("<|start_header_id|>");
                prompt.push_str(&message.role);
                prompt.push_str("<|end_header_id|>\n\n");
                prompt.push_str(&message.content);
                prompt.push_str("<|eot_id|>");
            }
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            (prompt, None)
        }
        ChatTemplateKind::DeepSeek | ChatTemplateKind::DeepSeekThinking => {
            let mut prompt = String::new();
            for message in messages {
                if message.role == "system" {
                    prompt.push_str(&message.content);
                }
            }
            for message in messages {
                match message.role.as_str() {
                    "system" => {}
                    "assistant" => {
                        prompt.push_str("<｜Assistant｜>");
                        prompt.push_str(&message.content);
                        prompt.push_str("<｜end▁of▁sentence｜>");
                    }
                    _ => {
                        prompt.push_str("<｜User｜>");
                        prompt.push_str(&message.content);
                    }
                }
            }
            if kind == ChatTemplateKind::DeepSeekThinking {
                if enable_thinking {
                    prompt.push_str("<｜Assistant｜><think>\n");
                    (prompt, Some("<think>\n"))
                } else {
                    prompt.push_str("<｜Assistant｜><think>\n</think>\n");
                    (prompt, None)
                }
            } else {
                prompt.push_str("<｜Assistant｜>");
                (prompt, None)
            }
        }
        ChatTemplateKind::Mistral => {
            let mut prompt = String::new();
            let mut system_prompt = String::new();
            for message in messages {
                if message.role == "system" {
                    if !system_prompt.is_empty() {
                        system_prompt.push('\n');
                    }
                    system_prompt.push_str(&message.content);
                }
            }
            let mut folded_system = !system_prompt.is_empty();
            for message in messages {
                match message.role.as_str() {
                    "system" => {}
                    "assistant" => {
                        prompt.push_str(&message.content);
                        prompt.push_str("</s>");
                    }
                    _ => {
                        prompt.push_str("[INST] ");
                        if folded_system {
                            prompt.push_str(&system_prompt);
                            prompt.push_str("\n\n");
                            folded_system = false;
                        }
                        prompt.push_str(&message.content);
                        prompt.push_str(" [/INST]");
                    }
                }
            }
            if folded_system {
                prompt.push_str("[INST] ");
                prompt.push_str(&system_prompt);
                prompt.push_str(" [/INST]");
            }
            (prompt, None)
        }
        ChatTemplateKind::Gemma => {
            let mut prompt = String::new();
            let mut system_prompt = String::new();
            for message in messages {
                if message.role == "system" {
                    if !system_prompt.is_empty() {
                        system_prompt.push('\n');
                    }
                    system_prompt.push_str(&message.content);
                }
            }
            let mut folded_system = !system_prompt.is_empty();
            for message in messages {
                match message.role.as_str() {
                    "system" => {}
                    "assistant" => {
                        prompt.push_str("<start_of_turn>model\n");
                        prompt.push_str(&message.content);
                        prompt.push_str("<end_of_turn>\n");
                    }
                    _ => {
                        prompt.push_str("<start_of_turn>user\n");
                        if folded_system {
                            prompt.push_str(&system_prompt);
                            prompt.push_str("\n\n");
                            folded_system = false;
                        }
                        prompt.push_str(&message.content);
                        prompt.push_str("<end_of_turn>\n");
                    }
                }
            }
            if folded_system {
                prompt.push_str("<start_of_turn>user\n");
                prompt.push_str(&system_prompt);
                prompt.push_str("<end_of_turn>\n");
            }
            prompt.push_str("<start_of_turn>model\n");
            (prompt, None)
        }
    }
}

/// Start the OpenAI-compatible HTTP server with an already-loaded model.
pub fn serve(model: &Path, run: &RunParams, host: &str, port: u16) -> Result<()> {
    let listener = TcpListener::bind((host, port))
        .with_context(|| format!("failed to bind {host}:{port}"))?;
    let loaded = LoadedEngine::load(model, run)?;
    let model_name = loaded.model_name.clone();
    let chat_template = detect_chat_template(loaded.chat_template.as_deref(), &loaded.arch);
    let engine = Arc::new(Mutex::new(loaded));
    let state = Arc::new(ServerState {
        engine,
        model_name,
        chat_template,
    });

    println!("oxide-flash serve");
    println!("  model: {}", model.display());
    println!("  model name: {}", state.model_name);
    println!("  chat template: {}", state.chat_template.as_str());
    println!("  listening: http://{}:{}/", host, port);

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let state = Arc::clone(&state);
                std::thread::spawn(move || {
                    if let Err(err) = handle_connection(stream, &state) {
                        match err.kind() {
                            io::ErrorKind::BrokenPipe
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::UnexpectedEof => {}
                            _ => eprintln!("oxide-flash serve: connection error: {err}"),
                        }
                    }
                });
            }
            Err(err) => eprintln!("oxide-flash serve: accept error: {err}"),
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> io::Result<()> {
    let _ = stream.set_nodelay(true);
    let Some(req) = read_http_request(&mut stream)? else {
        return Ok(());
    };
    route(&mut stream, &req, state)
}

fn route(stream: &mut TcpStream, req: &HttpRequest, state: &ServerState) -> io::Result<()> {
    let path = req.path.split('?').next().unwrap_or("/");
    match (req.method.as_str(), path) {
        ("OPTIONS", _) => send_empty(stream, 204, "No Content"),
        ("GET", "/") => send_html(stream, INDEX_HTML),
        ("GET", "/health") => {
            let body = json!({
                "status": "ok",
                "model": state.model_name,
                "chat_template": state.chat_template.as_str()
            });
            send_json(stream, 200, "OK", &body.to_string())
        }
        ("GET", "/v1/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": state.model_name,
                    "object": "model",
                    "owned_by": "oxide-flash"
                }]
            });
            send_json(stream, 200, "OK", &body.to_string())
        }
        ("POST", "/v1/chat/completions") => handle_chat(stream, req, state),
        ("GET", "/favicon.ico") => send_empty(stream, 204, "No Content"),
        _ => {
            let body = json!({
                "error": {
                    "message": format!("no route for {} {}", req.method, req.path),
                    "type": "invalid_request_error"
                }
            });
            send_json(stream, 404, "Not Found", &body.to_string())
        }
    }
}

fn send_empty(stream: &mut TcpStream, status: u16, reason: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n{CORS_HEADERS}\r\n"
    )?;
    stream.flush()
}

fn send_json(stream: &mut TcpStream, status: u16, reason: &str, body: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n{CORS_HEADERS}\r\n",
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn send_html(stream: &mut TcpStream, body: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n{CORS_HEADERS}\r\n",
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

#[derive(Debug, PartialEq, Eq)]
pub struct ParsedHead {
    pub method: String,
    pub path: String,
    pub content_length: usize,
}

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

pub fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|window| window == b"\r\n\r\n")
}

pub fn parse_http_head(head: &str) -> std::result::Result<ParsedHead, String> {
    let mut lines = head.split("\r\n");
    let request_line = lines.next().ok_or_else(|| "empty request".to_string())?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "missing request method".to_string())?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| "missing request path".to_string())?
        .to_string();
    if parts.next().is_none() {
        return Err("missing HTTP version".to_string());
    }
    if parts.next().is_some() {
        return Err("malformed request line".to_string());
    }

    let mut content_length = 0usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(format!("malformed header: {line}"));
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            content_length = value
                .trim()
                .parse::<usize>()
                .map_err(|_| "invalid Content-Length".to_string())?;
        }
    }
    Ok(ParsedHead {
        method,
        path,
        content_length,
    })
}

/// Read one HTTP/1.1 request from `reader`, handling headers and body arriving
/// across multiple reads (separate TCP packets).
pub fn read_http_request<R: Read>(reader: &mut R) -> io::Result<Option<HttpRequest>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let head_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request headers too large",
            ));
        }
        let n = reader.read(&mut tmp)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete request headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_str = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 in headers"))?;
    let parsed = parse_http_head(head_str)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;

    let body_start = head_end + 4;
    let mut body = Vec::with_capacity(parsed.content_length);
    let already = &buf[body_start..];
    let take = already.len().min(parsed.content_length);
    body.extend_from_slice(&already[..take]);
    while body.len() < parsed.content_length {
        let remaining = parsed.content_length - body.len();
        let want = remaining.min(tmp.len());
        let n = reader.read(&mut tmp[..want])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete request body",
            ));
        }
        body.extend_from_slice(&tmp[..n]);
    }

    Ok(Some(HttpRequest {
        method: parsed.method,
        path: parsed.path,
        body,
    }))
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

fn default_max_tokens() -> i32 {
    512
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.95
}
fn default_top_k() -> i32 {
    40
}
fn default_repeat_penalty() -> f32 {
    1.05
}

fn default_enable_thinking() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: i32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "default_enable_thinking")]
    pub enable_thinking: bool,
}

/// Format OpenAI chat messages as a ChatML prompt ending in the assistant turn.
pub fn format_chatml(messages: &[ChatMessage]) -> String {
    format_chatml_with_thinking(messages, None)
}

pub fn format_chatml_with_thinking(messages: &[ChatMessage], enable_thinking: Option<bool>) -> String {
    let mut prompt = String::new();
    for message in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&message.role);
        prompt.push('\n');
        prompt.push_str(&message.content);
        prompt.push_str("<|im_end|>\n");
    }
    match enable_thinking {
        Some(true) => prompt.push_str("<|im_start|>assistant\n<think>\n"),
        Some(false) => prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        None => prompt.push_str("<|im_start|>assistant\n"),
    }
    prompt
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static COMPLETION_COUNTER: AtomicU64 = AtomicU64::new(0);

fn completion_id() -> String {
    let n = COMPLETION_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{}-{}", unix_now(), n)
}

fn pp_tps(report: &StreamGenReport) -> f64 {
    if report.pp_ms > 0.0 {
        report.n_prompt as f64 / (report.pp_ms / 1000.0)
    } else {
        0.0
    }
}

fn tg_tps(report: &StreamGenReport) -> f64 {
    if report.tg_ms > 0.0 {
        report.n_gen as f64 / (report.tg_ms / 1000.0)
    } else {
        0.0
    }
}

fn oxide_telemetry(report: &StreamGenReport) -> serde_json::Value {
    json!({
        "pp_tps": pp_tps(report),
        "tg_tps": tg_tps(report),
        "vram_hit_pct": report.vram_hit_pct,
        "io_ms": report.io_ms,
        "rss_mib": report.rss_mib,
    })
}

fn handle_chat(stream: &mut TcpStream, req: &HttpRequest, state: &ServerState) -> io::Result<()> {
    let chat: ChatRequest = match serde_json::from_slice(&req.body) {
        Ok(chat) => chat,
        Err(err) => {
            let body = json!({
                "error": {
                    "message": format!("invalid JSON request: {err}"),
                    "type": "invalid_request_error"
                }
            });
            return send_json(stream, 400, "Bad Request", &body.to_string());
        }
    };
    if chat.messages.is_empty() {
        let body = json!({
            "error": {
                "message": "messages must be a non-empty array",
                "type": "invalid_request_error"
            }
        });
        return send_json(stream, 400, "Bad Request", &body.to_string());
    }

    let (prompt, opening_prefix) = format_chat_prompt(
        state.chat_template,
        &chat.messages,
        chat.enable_thinking,
    );
    if chat.stream {
        handle_chat_stream(stream, &chat, &prompt, opening_prefix, state)
    } else {
        handle_chat_complete(stream, &chat, &prompt, opening_prefix, state)
    }
}

fn handle_chat_complete(
    stream: &mut TcpStream,
    chat: &ChatRequest,
    prompt: &str,
    opening_prefix: Option<&'static str>,
    state: &ServerState,
) -> io::Result<()> {
    let id = completion_id();
    let created = unix_now();
    let mut output = String::from(opening_prefix.unwrap_or(""));
    let report = {
        let mut engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.generate_stream(
            prompt,
            chat.max_tokens,
            chat.temperature,
            chat.top_p,
            chat.top_k,
            chat.repeat_penalty,
            |chunk| {
                output.push_str(chunk);
                true
            },
        )
    };

    match report {
        Ok(report) => {
            let body = json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": state.model_name,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": output
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": report.n_prompt,
                    "completion_tokens": report.n_gen,
                    "total_tokens": report.n_prompt + report.n_gen
                },
                "x_oxide": oxide_telemetry(&report)
            });
            send_json(stream, 200, "OK", &body.to_string())
        }
        Err(err) => {
            let body = json!({
                "error": {
                    "message": format!("{err:#}"),
                    "type": "server_error"
                }
            });
            send_json(stream, 500, "Internal Server Error", &body.to_string())
        }
    }
}

fn write_sse_chunk(stream: &mut TcpStream, payload: &str) -> io::Result<()> {
    write!(stream, "{:x}\r\n", payload.len())?;
    stream.write_all(payload.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn sse_content_chunk(id: &str, created: u64, model: &str, piece: &str) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": piece},
            "finish_reason": null
        }]
    });
    format!("data: {}\n\n", payload)
}

fn sse_final_chunk(id: &str, created: u64, model: &str, report: &StreamGenReport) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }],
        "x_oxide": oxide_telemetry(report)
    });
    format!("data: {}\n\n", payload)
}

fn handle_chat_stream(
    stream: &mut TcpStream,
    chat: &ChatRequest,
    prompt: &str,
    opening_prefix: Option<&'static str>,
    state: &ServerState,
) -> io::Result<()> {
    let id = completion_id();
    let created = unix_now();
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n{CORS_HEADERS}\r\n"
    )?;
    stream.flush()?;

    if let Some(prefix) = opening_prefix {
        let open_chunk = sse_content_chunk(&id, created, &state.model_name, prefix);
        let _ = write_sse_chunk(stream, &open_chunk);
    }

    let mut write_failed = false;
    let report = {
        let mut engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.generate_stream(
            prompt,
            chat.max_tokens,
            chat.temperature,
            chat.top_p,
            chat.top_k,
            chat.repeat_penalty,
            |piece| {
                let chunk = sse_content_chunk(&id, created, &state.model_name, piece);
                if write_sse_chunk(stream, &chunk).is_err() {
                    write_failed = true;
                    return false;
                }
                true
            },
        )
    };

    if write_failed {
        // Client disconnected: generation was canceled via the callback flag.
        return Ok(());
    }

    match report {
        Ok(report) => {
            let final_chunk = sse_final_chunk(&id, created, &state.model_name, &report);
            if write_sse_chunk(stream, &final_chunk).is_err() {
                return Ok(());
            }
            if write_sse_chunk(stream, "data: [DONE]\n\n").is_err() {
                return Ok(());
            }
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        }
        Err(err) => {
            let body = json!({
                "error": {
                    "message": format!("{err:#}"),
                    "type": "server_error"
                }
            });
            let event = format!("data: {}\n\n", body);
            let _ = write_sse_chunk(stream, &event);
            let _ = write_sse_chunk(stream, "data: [DONE]\n\n");
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn formats_chatml_messages() {
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are concise.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
            },
        ];
        assert_eq!(
            format_chatml(&messages),
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn detects_chat_templates_from_metadata_and_arch() {
        let cases: &[(Option<&str>, &str, ChatTemplateKind)] = &[
            (
                Some("{{ <|start_header_id|>user<|end_header_id|> }}"),
                "",
                ChatTemplateKind::Llama3,
            ),
            (
                Some("{{ <|User|>user <think> }}"),
                "",
                ChatTemplateKind::DeepSeekThinking,
            ),
            (
                Some("<｜User｜>{{ user }}"),
                "",
                ChatTemplateKind::DeepSeek,
            ),
            (
                Some("<start_of_turn>user"),
                "",
                ChatTemplateKind::Gemma,
            ),
            (Some("[INST] {{ user }} [/INST]"), "", ChatTemplateKind::Mistral),
            (
                Some("<|im_start|>user<think>"),
                "",
                ChatTemplateKind::ChatMlThinking,
            ),
            (
                Some("<|im_start|>user {% if enable_thinking %}"),
                "",
                ChatTemplateKind::ChatMlThinking,
            ),
            (
                Some("<|im_start|>user\n{{ content }}<|im_end|>"),
                "",
                ChatTemplateKind::ChatMl,
            ),
            (None, "qwen3moe", ChatTemplateKind::ChatMlThinking),
            (None, "Qwen4Moe", ChatTemplateKind::ChatMlThinking),
            (None, "llama", ChatTemplateKind::Llama3),
            (None, "gemma3", ChatTemplateKind::Gemma),
            (None, "deepseek2", ChatTemplateKind::DeepSeek),
            (None, "mistral", ChatTemplateKind::Mistral),
            (None, "mixtral", ChatTemplateKind::Mistral),
            (None, "unknown", ChatTemplateKind::ChatMl),
            (Some("unrecognized"), "unknown", ChatTemplateKind::ChatMl),
        ];
        for (raw, arch, expected) in cases {
            assert_eq!(detect_chat_template(*raw, arch), *expected, "raw={raw:?} arch={arch}");
        }
    }

    fn demo_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are concise.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "Hello!".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Bye".to_string(),
            },
        ]
    }

    #[test]
    fn formats_all_chat_templates() {
        let messages = demo_messages();

        // ChatML without thinking
        let (prompt, prefix) = format_chat_prompt(ChatTemplateKind::ChatMl, &messages, true);
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(prefix, None);

        // ChatML thinking on
        let (prompt, prefix) = format_chat_prompt(ChatTemplateKind::ChatMlThinking, &messages, true);
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(prefix, Some("<think>\n"));

        // ChatML thinking off
        let (prompt, prefix) =
            format_chat_prompt(ChatTemplateKind::ChatMlThinking, &messages, false);
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(prefix, None);

        // Llama3
        let (prompt, prefix) = format_chat_prompt(ChatTemplateKind::Llama3, &messages, true);
        assert_eq!(
            prompt,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are concise.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(prefix, None);

        // DeepSeek
        let (prompt, prefix) = format_chat_prompt(ChatTemplateKind::DeepSeek, &messages, true);
        assert_eq!(
            prompt,
            "You are concise.<｜User｜>Hi<｜Assistant｜>Hello!<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜>"
        );
        assert_eq!(prefix, None);

        // DeepSeek thinking on
        let (prompt, prefix) =
            format_chat_prompt(ChatTemplateKind::DeepSeekThinking, &messages, true);
        assert_eq!(
            prompt,
            "You are concise.<｜User｜>Hi<｜Assistant｜>Hello!<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>\n"
        );
        assert_eq!(prefix, Some("<think>\n"));

        // DeepSeek thinking off
        let (prompt, prefix) =
            format_chat_prompt(ChatTemplateKind::DeepSeekThinking, &messages, false);
        assert_eq!(
            prompt,
            "You are concise.<｜User｜>Hi<｜Assistant｜>Hello!<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>\n</think>\n"
        );
        assert_eq!(prefix, None);

        // Mistral
        let (prompt, prefix) = format_chat_prompt(ChatTemplateKind::Mistral, &messages, true);
        assert_eq!(
            prompt,
            "[INST] You are concise.\n\nHi [/INST]Hello!</s>[INST] Bye [/INST]"
        );
        assert_eq!(prefix, None);

        // Gemma
        let (prompt, prefix) = format_chat_prompt(ChatTemplateKind::Gemma, &messages, true);
        assert_eq!(
            prompt,
            "<start_of_turn>user\nYou are concise.\n\nHi<end_of_turn>\n<start_of_turn>model\nHello!<end_of_turn>\n<start_of_turn>user\nBye<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(prefix, None);
    }

    struct Trickle<'a> {
        data: &'a [u8],
        pos: usize,
        max_step: usize,
    }

    impl Read for Trickle<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = buf
                .len()
                .min(self.max_step)
                .min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn parses_http_request_with_split_packets() {
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let raw = format!(
            "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut reader = Trickle {
            data: raw.as_bytes(),
            pos: 0,
            max_step: 1,
        };
        let req = read_http_request(&mut reader)
            .expect("request should parse")
            .expect("request should be present");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions?x=1");
        assert_eq!(String::from_utf8(req.body).unwrap(), body);

        let head = parse_http_head("OPTIONS * HTTP/1.1\r\nHost: x\r\n").unwrap();
        assert_eq!(
            head,
            ParsedHead {
                method: "OPTIONS".to_string(),
                path: "*".to_string(),
                content_length: 0,
            }
        );

        let mut empty = Cursor::new(Vec::<u8>::new());
        assert!(read_http_request(&mut empty).unwrap().is_none());

        let mut head_only = Cursor::new(b"GET / HTTP/1.1\r\nContent-Length: 5\r\n\r\n".to_vec());
        let err = read_http_request(&mut head_only).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn buffers_multibyte_utf8_across_chunks() {
        let text = "héllo 🌍 — 日本語";
        let mut buf = crate::engine::Utf8StreamBuffer::new();
        let mut out = String::new();
        for byte in text.as_bytes() {
            for piece in buf.push(std::slice::from_ref(byte)) {
                out.push_str(&piece);
            }
        }
        if let Some(rest) = buf.finish() {
            out.push_str(&rest);
        }
        assert_eq!(out, text);

        // An incomplete 3-byte sequence is held until its final byte arrives.
        let mut buf = crate::engine::Utf8StreamBuffer::new();
        let euro = "€".as_bytes();
        assert!(buf.push(&euro[..2]).is_empty());
        assert_eq!(buf.push(&euro[2..]), vec!["€".to_string()]);
        assert!(buf.finish().is_none());

        // Invalid bytes are replaced lossily instead of panicking.
        let mut buf = crate::engine::Utf8StreamBuffer::new();
        let mut out = String::new();
        for piece in buf.push(&[b'a', 0xff, b'b']) {
            out.push_str(&piece);
        }
        if let Some(rest) = buf.finish() {
            out.push_str(&rest);
        }
        assert_eq!(out, "a\u{FFFD}b");
    }
}
