use crate::engine::{KernelTelemetry, LoadedEngine, RunParams, StreamGenReport};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const INDEX_HTML: &str = include_str!("../assets/chat.html");
const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";

#[derive(Default)]
struct ServerMetrics {
    requests_total: u64,
    prompt_tokens_total: u64,
    cached_prompt_tokens_total: u64,
    generated_tokens_total: u64,
    last_pp_tps: f64,
    last_tg_tps: f64,
    last_vram_hit_pct: f64,
    last_io_ms: f64,
    last_io_service_ms: f64,
    last_io_overlap_ms: f64,
}

struct ServerState {
    engine: Arc<Mutex<LoadedEngine>>,
    model_name: String,
    chat_template: ChatTemplateKind,
    metrics: Mutex<ServerMetrics>,
    session_dir: Option<PathBuf>,
}

impl ServerState {
    fn record_report(&self, report: &StreamGenReport) {
        let mut m = self
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        m.requests_total += 1;
        m.prompt_tokens_total += report.n_prompt.max(0) as u64;
        m.cached_prompt_tokens_total += report.n_cached.max(0) as u64;
        m.generated_tokens_total += report.n_gen.max(0) as u64;
        m.last_pp_tps = pp_tps(report);
        m.last_tg_tps = tg_tps(report);
        m.last_vram_hit_pct = report.vram_hit_pct;
        m.last_io_ms = report.io_ms;
        m.last_io_service_ms = report.io_service_ms;
        m.last_io_overlap_ms = report.io_overlap_ms;
    }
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
#[allow(dead_code)]
pub fn format_chat_prompt(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> (String, Option<&'static str>) {
    format_chat_prompt_with_tools(kind, messages, enable_thinking, None)
}

pub fn format_chat_prompt_with_tools(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
    tools: Option<&[serde_json::Value]>,
) -> (String, Option<&'static str>) {
    let messages = prepare_messages_for_prompt(messages, tools);
    match kind {
        ChatTemplateKind::ChatMlThinking => {
            let mut prompt = String::new();
            for message in &messages {
                prompt.push_str("<|im_start|>");
                prompt.push_str(&message.role);
                prompt.push('\n');
                prompt.push_str(&message.content);
                prompt.push_str("<|im_end|>\n");
            }
            if enable_thinking {
                prompt.push_str("<|im_start|>assistant\n<think>\n");
            } else {
                prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
            }
            (
                prompt,
                if enable_thinking {
                    Some("<think>\n")
                } else {
                    None
                },
            )
        }
        ChatTemplateKind::ChatMl => {
            let mut prompt = String::new();
            for message in &messages {
                prompt.push_str("<|im_start|>");
                prompt.push_str(&message.role);
                prompt.push('\n');
                prompt.push_str(&message.content);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
            (prompt, None)
        }
        ChatTemplateKind::Llama3 => {
            let mut prompt = String::from("<|begin_of_text|>");
            for message in &messages {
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
            for message in &messages {
                if message.role == "system" {
                    prompt.push_str(&message.content);
                }
            }
            for message in &messages {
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
            for message in &messages {
                if message.role == "system" {
                    if !system_prompt.is_empty() {
                        system_prompt.push('\n');
                    }
                    system_prompt.push_str(&message.content);
                }
            }
            let mut folded_system = !system_prompt.is_empty();
            for message in &messages {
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
            for message in &messages {
                if message.role == "system" {
                    if !system_prompt.is_empty() {
                        system_prompt.push('\n');
                    }
                    system_prompt.push_str(&message.content);
                }
            }
            let mut folded_system = !system_prompt.is_empty();
            for message in &messages {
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

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_signal: libc::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::Relaxed);
}

fn install_shutdown_signal_handlers() {
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
    }
}

fn save_live_profile(state: &ServerState, path: &Path) {
    let result = {
        let engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.save_live_profile(path)
    };
    match result {
        Ok(0) => {}
        Ok(experts) => println!(
            "oxide-flash serve: saved live profile to {} ({} experts)",
            path.display(),
            experts
        ),
        Err(err) => eprintln!(
            "oxide-flash serve: failed to save live profile {}: {err:#}",
            path.display()
        ),
    }
}

/// Start the OpenAI-compatible HTTP server with an already-loaded model.
pub fn serve(
    model: &Path,
    run: &RunParams,
    host: &str,
    port: u16,
    session_dir: Option<PathBuf>,
) -> Result<()> {
    let listener = TcpListener::bind((host, port))
        .with_context(|| format!("failed to bind {host}:{port}"))?;
    listener
        .set_nonblocking(true)
        .context("failed to set listener non-blocking")?;
    SHUTDOWN_REQUESTED.store(false, Ordering::Relaxed);
    install_shutdown_signal_handlers();

    if let Some(ref dir) = session_dir {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("failed to create session directory {}", dir.display()))?;
    }

    let loaded = LoadedEngine::load(model, run)?;
    let model_name = loaded.model_name.clone();
    let chat_template = detect_chat_template(loaded.chat_template.as_deref(), &loaded.arch);
    let engine = Arc::new(Mutex::new(loaded));
    let state = Arc::new(ServerState {
        engine,
        model_name,
        chat_template,
        metrics: Mutex::new(ServerMetrics::default()),
        session_dir,
    });

    println!("oxide-flash serve");
    println!("  model: {}", model.display());
    println!("  model name: {}", state.model_name);
    println!("  chat template: {}", state.chat_template.as_str());
    println!("  listening: http://{}:{}/", host, port);

    let save_path = run.save_profile.as_deref();
    let mut last_periodic_save = 0u64;
    while !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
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
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                eprintln!("oxide-flash serve: accept error: {err}");
                std::thread::sleep(Duration::from_millis(100));
            }
        }

        if let Some(path) = save_path {
            let completed = state
                .metrics
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .requests_total;
            if completed >= last_periodic_save + 25 {
                save_live_profile(&state, path);
                last_periodic_save = completed;
            }
        }
    }

    if let Some(path) = save_path {
        save_live_profile(&state, path);
    }
    println!("oxide-flash serve: shutting down");
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> io::Result<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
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
        ("GET", "/metrics") => {
            let m = state
                .metrics
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let rss_mib = KernelTelemetry::read().vm_rss_kb as f64 / 1024.0;
            let body = json!({
                "model": state.model_name,
                "chat_template": state.chat_template.as_str(),
                "requests_total": m.requests_total,
                "prompt_tokens_total": m.prompt_tokens_total,
                "cached_prompt_tokens_total": m.cached_prompt_tokens_total,
                "generated_tokens_total": m.generated_tokens_total,
                "last_pp_tps": m.last_pp_tps,
                "last_tg_tps": m.last_tg_tps,
                "last_vram_hit_pct": m.last_vram_hit_pct,
                "last_io_ms": m.last_io_ms,
                "last_io_service_ms": m.last_io_service_ms,
                "last_io_overlap_ms": m.last_io_overlap_ms,
                "rss_mib": rss_mib,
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
        ("POST", "/v1/completions") => handle_completions(stream, req, state),
        ("GET", "/v1/sessions") => handle_sessions_list(stream, state),
        ("POST", "/v1/sessions/save") => handle_session_save(stream, req, state),
        ("POST", "/v1/sessions/load") => handle_session_load(stream, req, state),
        ("DELETE", p) if p.starts_with("/v1/sessions/") => {
            handle_session_delete(stream, &p["/v1/sessions/".len()..], state)
        }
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
            const MAX_CONTENT_LENGTH: usize = 32 * 1024 * 1024;
            content_length = value
                .trim()
                .parse::<usize>()
                .map_err(|_| "invalid Content-Length".to_string())?;
            if content_length > MAX_CONTENT_LENGTH {
                return Err(format!(
                    "Content-Length {content_length} exceeds {MAX_CONTENT_LENGTH} byte limit"
                ));
            }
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

fn deserialize_content<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ContentRepr {
        Text(String),
        Parts(Vec<ContentPart>),
        Other(serde_json::Value),
    }

    #[derive(Deserialize)]
    struct ContentPart {
        #[serde(default)]
        text: Option<String>,
        #[serde(rename = "type", default)]
        _kind: Option<String>,
    }

    let v = Option::<ContentRepr>::deserialize(deserializer)?;
    match v {
        None => Ok(String::new()),
        Some(ContentRepr::Text(s)) => Ok(s),
        Some(ContentRepr::Parts(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.text {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&t);
                }
            }
            Ok(out)
        }
        Some(ContentRepr::Other(v)) => {
            if v.is_null() {
                Ok(String::new())
            } else if let Some(s) = v.as_str() {
                Ok(s.to_string())
            } else {
                Ok(String::new())
            }
        }
    }
}

fn deserialize_stop<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StopRepr {
        One(String),
        Many(Vec<serde_json::Value>),
    }

    let repr = Option::<StopRepr>::deserialize(deserializer)?;
    let mut stops = Vec::new();
    match repr {
        None => {}
        Some(StopRepr::One(s)) => {
            if !s.is_empty() {
                stops.push(s);
            }
        }
        Some(StopRepr::Many(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        stops.push(s.to_string());
                    }
                }
            }
        }
    }
    stops.truncate(8);
    Ok(stops)
}

fn deserialize_prompt<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum PromptRepr {
        Text(String),
        Parts(Vec<serde_json::Value>),
    }

    let repr = Option::<PromptRepr>::deserialize(deserializer)?;
    Ok(match repr {
        None => String::new(),
        Some(PromptRepr::Text(s)) => s,
        Some(PromptRepr::Parts(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                }
            }
            out
        }
    })
}

#[derive(Debug, Deserialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_content")]
    pub content: String,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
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
    pub seed: Option<i64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, deserialize_with = "deserialize_stop")]
    pub stop: Vec<String>,
    #[serde(default = "default_enable_thinking")]
    pub enable_thinking: bool,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[allow(dead_code)]
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    #[allow(dead_code)]
    pub model: Option<String>,
    #[serde(default, deserialize_with = "deserialize_prompt")]
    pub prompt: String,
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
    pub seed: Option<i64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, deserialize_with = "deserialize_stop")]
    pub stop: Vec<String>,
    #[serde(default)]
    pub n: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

pub fn tool_definitions_block(tools: &[serde_json::Value]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        out.push_str(&serde_json::to_string(tool).unwrap_or_else(|_| "{}".to_string()));
        out.push('\n');
    }
    out.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    out
}

fn normalize_tool_arguments(value: Option<&serde_json::Value>) -> String {
    match value {
        Some(serde_json::Value::String(s)) => {
            // If it's already a JSON string payload, keep it if it parses as JSON; otherwise wrap as string.
            if serde_json::from_str::<serde_json::Value>(s).is_ok() {
                s.clone()
            } else {
                serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
            }
        }
        Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()),
        None => "{}".to_string(),
    }
}

fn render_tool_call_block(tc: &serde_json::Value) -> Option<String> {
    let function = tc.get("function");
    let name = function
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .or_else(|| tc.get("name").and_then(|v| v.as_str()))?;
    let arguments = function
        .and_then(|f| f.get("arguments"))
        .or_else(|| tc.get("arguments"));
    let args_str = normalize_tool_arguments(arguments);
    let args_json =
        serde_json::from_str::<serde_json::Value>(&args_str).unwrap_or_else(|_| json!({}));
    let obj = json!({"name": name, "arguments": args_json});
    Some(format!("<tool_call>\n{}\n</tool_call>", obj))
}

fn render_message_for_prompt(msg: &ChatMessage) -> (String, String) {
    if msg.role == "tool" {
        let mut content = String::from("<tool_response>\n");
        content.push_str(&msg.content);
        content.push_str("\n</tool_response>");
        return ("user".to_string(), content);
    }

    let mut content = msg.content.clone();
    if msg.role == "assistant" {
        if let Some(tool_calls) = &msg.tool_calls {
            for tc in tool_calls {
                if let Some(block) = render_tool_call_block(tc) {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&block);
                }
            }
        }
    }
    (msg.role.clone(), content)
}

fn inject_tools_into_messages(messages: &[ChatMessage], tools: &[serde_json::Value]) -> Vec<ChatMessage> {
    let block = tool_definitions_block(tools);
    let mut out: Vec<ChatMessage> = messages.to_vec();
    if let Some(first_system) = out.iter_mut().find(|m| m.role == "system") {
        if first_system.content.is_empty() {
            first_system.content = block;
        } else {
            first_system.content.push_str("\n\n");
            first_system.content.push_str(&block);
        }
    } else {
        out.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: block,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        );
    }
    out
}

fn prepare_messages_for_prompt(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
) -> Vec<ChatMessage> {
    let base = match tools {
        Some(t) if !t.is_empty() => inject_tools_into_messages(messages, t),
        _ => messages.to_vec(),
    };
    base.into_iter()
        .map(|m| {
            let (role, content) = render_message_for_prompt(&m);
            ChatMessage {
                role,
                content,
                tool_calls: None,
                tool_call_id: m.tool_call_id,
                name: m.name,
            }
        })
        .collect()
}

pub fn parse_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut cleaned = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    let open_tag = "<tool_call>";
    let close_tag = "</tool_call>";
    let think_open = "<think>";
    let think_close = "</think>";

    while cursor < text.len() {
        let rest = &text[cursor..];
        let next_tool = rest.find(open_tag);
        let next_think = rest.find(think_open);

        // Preserve <think>...</think> blocks verbatim without parsing tool calls inside them.
        if let Some(rel_think) = next_think {
            if next_tool.map_or(true, |rel_tool| rel_think < rel_tool) {
                let think_start = cursor + rel_think;
                let think_body = think_start + think_open.len();
                if let Some(rel_end) = text[think_body..].find(think_close) {
                    let think_end = think_body + rel_end + think_close.len();
                    cleaned.push_str(&text[cursor..think_end]);
                    cursor = think_end;
                } else {
                    cleaned.push_str(&text[cursor..]);
                    cursor = text.len();
                }
                continue;
            }
        }

        let Some(rel_start) = next_tool else {
            cleaned.push_str(rest);
            break;
        };
        let start = cursor + rel_start;
        cleaned.push_str(&text[cursor..start]);
        let content_start = start + open_tag.len();
        if let Some(rel_end) = text[content_start..].find(close_tag) {
            let end = content_start + rel_end;
            let raw = text[content_start..end].trim();
            if let Some(call) = parse_single_tool_call(raw, calls.len()) {
                calls.push(call);
            }
            cursor = end + close_tag.len();
        } else {
            // No closing tag: leave remainder as-is (likely partial / malformed).
            cleaned.push_str(&text[start..]);
            break;
        }
    }

    let cleaned = cleaned.trim().to_string();
    (cleaned, calls)
}

fn parse_single_tool_call(raw: &str, index: usize) -> Option<ParsedToolCall> {
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    let obj = value.as_object()?;
    let name = obj.get("name").and_then(|v| v.as_str())?.to_string();
    let arguments = match obj.get("arguments") {
        Some(serde_json::Value::String(s)) => {
            // Could be JSON-encoded args string; preserve as JSON string content.
            if serde_json::from_str::<serde_json::Value>(s).is_ok() {
                s.clone()
            } else {
                serde_json::to_string(s).ok()?
            }
        }
        Some(v) => serde_json::to_string(v).ok()?,
        None => "{}".to_string(),
    };
    Some(ParsedToolCall {
        id: format!("call_{}", index),
        name,
        arguments,
    })
}

/// Format OpenAI chat messages as a ChatML prompt ending in the assistant turn.
#[allow(dead_code)]
pub fn format_chatml(messages: &[ChatMessage]) -> String {
    format_chatml_with_thinking(messages, None)
}

#[allow(dead_code)]
pub fn format_chatml_with_thinking(messages: &[ChatMessage], enable_thinking: Option<bool>) -> String {
    format_chatml_with_thinking_and_tools(messages, enable_thinking, None)
}

#[allow(dead_code)]
pub fn format_chatml_with_thinking_and_tools(
    messages: &[ChatMessage],
    enable_thinking: Option<bool>,
    tools: Option<&[serde_json::Value]>,
) -> String {
    let messages = prepare_messages_for_prompt(messages, tools);
    let mut prompt = String::new();
    for message in &messages {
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
        "cached_prompt_tokens": report.n_cached,
        "vram_hit_pct": report.vram_hit_pct,
        "io_ms": report.io_ms,
        "rss_mib": report.rss_mib,
    })
}

/// Streaming stop-sequence filter.
///
/// Text is buffered just long enough to ensure a partial stop prefix never
/// leaks to the client. When a stop sequence is observed, everything strictly
/// before its earliest occurrence is returned and the filter enters a stopped
/// state so the generation callback can cancel decoding.
#[derive(Debug, Clone, Default)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    buf: String,
    stopped: bool,
}

impl StopSequenceFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            buf: String::new(),
            stopped: false,
        }
    }

    fn find_stop(&self, text: &str) -> Option<usize> {
        self.stops
            .iter()
            .filter_map(|stop| text.find(stop.as_str()))
            .min()
    }

    /// Longest suffix of `text` that is a proper prefix of any stop sequence.
    fn holdback_len(&self, text: &str) -> usize {
        let bytes = text.as_bytes();
        let mut holdback = 0;
        for stop in &self.stops {
            let stop_bytes = stop.as_bytes();
            let limit = stop_bytes.len().min(bytes.len());
            for len in 1..=limit {
                if len == stop_bytes.len() {
                    // A complete stop would already have been found by `find_stop`.
                    continue;
                }
                let start = bytes.len() - len;
                if !text.is_char_boundary(start) {
                    continue;
                }
                if stop_bytes.starts_with(&bytes[start..]) && len > holdback {
                    holdback = len;
                }
            }
        }
        holdback
    }

    /// Feed a chunk. Returns `(text_to_emit, stop_hit)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (chunk.to_string(), false);
        }

        self.buf.push_str(chunk);
        if let Some(pos) = self.find_stop(&self.buf) {
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            return (emit, true);
        }

        let holdback = self.holdback_len(&self.buf);
        let cut = self.buf.len() - holdback;
        let emit = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        (emit, false)
    }

    /// Flush any text still buffered because it looked like a stop prefix.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            String::new()
        } else {
            std::mem::take(&mut self.buf)
        }
    }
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

    let tools = chat.tools.as_deref();
    let (prompt, opening_prefix) = format_chat_prompt_with_tools(
        state.chat_template,
        &chat.messages,
        chat.enable_thinking,
        tools,
    );
    let tools_active = tools.map(|t| !t.is_empty()).unwrap_or(false);
    if chat.stream {
        handle_chat_stream(stream, &chat, &prompt, opening_prefix, state, tools_active)
    } else {
        handle_chat_complete(stream, &chat, &prompt, opening_prefix, state, tools_active)
    }
}

fn chat_stop_sequences(template: ChatTemplateKind, user_stops: &[String]) -> Vec<String> {
    let defaults: &[&str] = match template {
        ChatTemplateKind::ChatMl | ChatTemplateKind::ChatMlThinking => &["<|im_start|>", "<|im_end|>"],
        ChatTemplateKind::Llama3 => &["<|eot_id|>", "<|start_header_id|>"],
        ChatTemplateKind::Gemma => &["<end_of_turn>", "<start_of_turn>"],
        ChatTemplateKind::DeepSeek | ChatTemplateKind::DeepSeekThinking => &["<｜User｜>"],
        ChatTemplateKind::Mistral => &["[INST]"],
    };
    let mut stops = user_stops.to_vec();
    for &seq in defaults {
        if !stops.iter().any(|s| s == seq) {
            stops.push(seq.to_string());
        }
    }
    stops
}

fn handle_chat_complete(
    stream: &mut TcpStream,
    chat: &ChatRequest,
    prompt: &str,
    opening_prefix: Option<&'static str>,
    state: &ServerState,
    tools_active: bool,
) -> io::Result<()> {
    let id = completion_id();
    let created = unix_now();
    let mut output = String::from(opening_prefix.unwrap_or(""));
    let mut stop_filter = StopSequenceFilter::new(chat_stop_sequences(state.chat_template, &chat.stop));
    let mut stopped = false;
    let clamped_max_tokens = chat.max_tokens.clamp(0, 262_144);
    let report = {
        let mut engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.generate_stream(
            prompt,
            clamped_max_tokens,
            chat.temperature,
            chat.top_p,
            chat.top_k,
            chat.repeat_penalty,
            chat.seed,
            |chunk| {
                let (emit, hit) = stop_filter.push(chunk);
                output.push_str(&emit);
                if hit {
                    stopped = true;
                    return false;
                }
                true
            },
        )
    };

    match report {
        Ok(report) => {
            state.record_report(&report);
            if !stopped {
                output.push_str(&stop_filter.finish());
            }
            let (cleaned, tool_calls) = if !stopped && tools_active {
                parse_tool_calls(&output)
            } else {
                (output.clone(), Vec::new())
            };
            let (message, finish_reason) = if stopped {
                (
                    json!({
                        "role": "assistant",
                        "content": output
                    }),
                    "stop",
                )
            } else if tools_active && !tool_calls.is_empty() {
                let tool_calls_json: Vec<serde_json::Value> = tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments
                            }
                        })
                    })
                    .collect();
                let content = if cleaned.is_empty() {
                    serde_json::Value::Null
                } else {
                    serde_json::Value::String(cleaned)
                };
                (
                    json!({
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls_json
                    }),
                    "tool_calls",
                )
            } else {
                (
                    json!({
                        "role": "assistant",
                        "content": output
                    }),
                    "stop",
                )
            };
            let body = json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": state.model_name,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason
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

fn sse_final_chunk(
    id: &str,
    created: u64,
    model: &str,
    report: &StreamGenReport,
    finish_reason: &str,
) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish_reason
        }],
        "x_oxide": oxide_telemetry(report)
    });
    format!("data: {}\n\n", payload)
}

fn sse_tool_call_chunks(id: &str, created: u64, model: &str, tool_calls: &[ParsedToolCall]) -> String {
    let mut out = String::new();
    for (index, tc) in tool_calls.iter().enumerate() {
        let payload = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": index,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments
                        }
                    }]
                },
                "finish_reason": null
            }]
        });
        out.push_str(&format!("data: {}\n\n", payload));
    }
    out
}

fn safe_content_flush_len(buf: &str) -> usize {
    const TAG: &str = "<tool_call>";
    if let Some(pos) = buf.find(TAG) {
        return pos;
    }
    if let Some(pos) = buf.rfind('<') {
        let suffix = &buf[pos..];
        if !suffix.is_empty() && suffix.len() < TAG.len() && TAG.starts_with(suffix) {
            return pos;
        }
    }
    buf.len()
}

fn handle_chat_stream(
    stream: &mut TcpStream,
    chat: &ChatRequest,
    prompt: &str,
    opening_prefix: Option<&'static str>,
    state: &ServerState,
    tools_active: bool,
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
        write_sse_chunk(stream, &open_chunk)?;
    }

    let mut write_failed = false;
    let mut full_output = String::from(opening_prefix.unwrap_or(""));
    let mut pending = String::new();
    let mut stop_filter = StopSequenceFilter::new(chat_stop_sequences(state.chat_template, &chat.stop));
    let mut stopped = false;
    let clamped_max_tokens = chat.max_tokens.clamp(0, 262_144);

    let report = {
        let mut engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.generate_stream(
            prompt,
            clamped_max_tokens,
            chat.temperature,
            chat.top_p,
            chat.top_k,
            chat.repeat_penalty,
            chat.seed,
            |piece| {
                let (emit, hit) = stop_filter.push(piece);
                if hit {
                    stopped = true;
                }
                if !emit.is_empty() {
                    full_output.push_str(&emit);
                    if tools_active {
                        pending.push_str(&emit);
                        let flush_len = safe_content_flush_len(&pending);
                        if flush_len > 0 {
                            let safe: String = pending.drain(..flush_len).collect();
                            if !safe.is_empty() {
                                let chunk =
                                    sse_content_chunk(&id, created, &state.model_name, &safe);
                                if write_sse_chunk(stream, &chunk).is_err() {
                                    write_failed = true;
                                    return false;
                                }
                            }
                        }
                    } else {
                        let chunk = sse_content_chunk(&id, created, &state.model_name, &emit);
                        if write_sse_chunk(stream, &chunk).is_err() {
                            write_failed = true;
                            return false;
                        }
                    }
                }
                !hit
            },
        )
    };

    if write_failed {
        // Client disconnected: generation was canceled via the callback flag.
        return Ok(());
    }

    match report {
        Ok(report) => {
            state.record_report(&report);
            if stopped {
                if tools_active && !pending.is_empty() {
                    let chunk = sse_content_chunk(&id, created, &state.model_name, &pending);
                    pending.clear();
                    if write_sse_chunk(stream, &chunk).is_err() {
                        return Ok(());
                    }
                }
                let final_chunk = sse_final_chunk(&id, created, &state.model_name, &report, "stop");
                if write_sse_chunk(stream, &final_chunk).is_err() {
                    return Ok(());
                }
                if write_sse_chunk(stream, "data: [DONE]\n\n").is_err() {
                    return Ok(());
                }
                let _ = stream.write_all(b"0\r\n\r\n");
                let _ = stream.flush();
                return Ok(());
            }

            // No stop sequence was hit: flush any text held back as a potential
            // stop prefix before finalizing the response.
            let tail = stop_filter.finish();
            if !tail.is_empty() {
                full_output.push_str(&tail);
                if tools_active {
                    pending.push_str(&tail);
                } else {
                    let chunk = sse_content_chunk(&id, created, &state.model_name, &tail);
                    if write_sse_chunk(stream, &chunk).is_err() {
                        return Ok(());
                    }
                }
            }

            if tools_active {
                let (cleaned, tool_calls) = parse_tool_calls(&full_output);
                // Emit any content before tool calls that wasn't flushed yet.
                // We flushed safe prefixes during streaming; remaining pending may be content
                // that turned out not to be a tool call, or a partial tag at EOF.
                if tool_calls.is_empty() {
                    if !pending.is_empty() {
                        let chunk = sse_content_chunk(&id, created, &state.model_name, &pending);
                        if write_sse_chunk(stream, &chunk).is_err() {
                            return Ok(());
                        }
                    }
                    let final_chunk = sse_final_chunk(&id, created, &state.model_name, &report, "stop");
                    if write_sse_chunk(stream, &final_chunk).is_err() {
                        return Ok(());
                    }
                } else {
                    // If there was cleaned content and we held some back conservatively,
                    // we already streamed the safe prefix. Emit any remaining non-tool-call
                    // content that is before the first <tool_call> but was held back.
                    // Compute what was already streamed: full_output minus pending minus tool_call blocks.
                    // Simpler: if cleaned content is non-empty, ensure the prefix before tool calls
                    // is fully emitted. We can detect unflushed prefix by comparing.
                    let first_tool_pos = full_output.find("<tool_call>").unwrap_or(full_output.len());
                    let already_streamed_len = full_output.len().saturating_sub(pending.len());
                    if already_streamed_len < first_tool_pos {
                        let remainder = &full_output[already_streamed_len..first_tool_pos];
                        if !remainder.is_empty() {
                            let chunk = sse_content_chunk(&id, created, &state.model_name, remainder);
                            if write_sse_chunk(stream, &chunk).is_err() {
                                return Ok(());
                            }
                        }
                    }
                    let _ = cleaned;
                    let tc_chunks = sse_tool_call_chunks(&id, created, &state.model_name, &tool_calls);
                    if write_sse_chunk(stream, &tc_chunks).is_err() {
                        return Ok(());
                    }
                    let final_chunk = sse_final_chunk(&id, created, &state.model_name, &report, "tool_calls");
                    if write_sse_chunk(stream, &final_chunk).is_err() {
                        return Ok(());
                    }
                }
            } else {
                let final_chunk = sse_final_chunk(&id, created, &state.model_name, &report, "stop");
                if write_sse_chunk(stream, &final_chunk).is_err() {
                    return Ok(());
                }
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

fn legacy_completion_id() -> String {
    let n = COMPLETION_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("cmpl-{}-{}", unix_now(), n)
}

fn completion_count(n: Option<i32>) -> usize {
    n.unwrap_or(1).clamp(1, 8) as usize
}

fn sse_completion_chunk(id: &str, created: u64, model: &str, index: usize, piece: &str) -> String {
    let payload = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": index,
            "text": piece,
            "logprobs": null,
            "finish_reason": null
        }]
    });
    format!("data: {}\n\n", payload)
}

fn sse_completion_final_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    report: &StreamGenReport,
    finish_reason: &str,
) -> String {
    let payload = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": index,
            "text": "",
            "logprobs": null,
            "finish_reason": finish_reason
        }],
        "x_oxide": oxide_telemetry(report)
    });
    format!("data: {}\n\n", payload)
}

fn handle_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let comp: CompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(comp) => comp,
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
    if comp.prompt.is_empty() {
        let body = json!({
            "error": {
                "message": "prompt must be a non-empty string",
                "type": "invalid_request_error"
            }
        });
        return send_json(stream, 400, "Bad Request", &body.to_string());
    }

    if comp.stream {
        handle_completions_stream(stream, &comp, state)
    } else {
        handle_completions_complete(stream, &comp, state)
    }
}

fn handle_completions_complete(
    stream: &mut TcpStream,
    comp: &CompletionRequest,
    state: &ServerState,
) -> io::Result<()> {
    let id = legacy_completion_id();
    let created = unix_now();
    let mut choices = Vec::new();
    let mut last_report = StreamGenReport::default();
    let mut prompt_tokens = 0;
    let mut completion_tokens = 0;

    for index in 0..completion_count(comp.n) {
        let mut stop_filter = StopSequenceFilter::new(comp.stop.clone());
        let mut text = String::new();
        let mut stopped = false;
        let report = {
            let mut engine = state
                .engine
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            engine.generate_stream(
                &comp.prompt,
                comp.max_tokens,
                comp.temperature,
                comp.top_p,
                comp.top_k,
                comp.repeat_penalty,
                comp.seed,
                |chunk| {
                    let (emit, hit) = stop_filter.push(chunk);
                    text.push_str(&emit);
                    if hit {
                        stopped = true;
                        return false;
                    }
                    true
                },
            )
        };

        match report {
            Ok(report) => {
                if !stopped {
                    text.push_str(&stop_filter.finish());
                }
                state.record_report(&report);
                prompt_tokens = report.n_prompt;
                completion_tokens += report.n_gen;
                last_report = report;
                choices.push(json!({
                    "index": index,
                    "text": text,
                    "logprobs": null,
                    "finish_reason": "stop"
                }));
            }
            Err(err) => {
                let body = json!({
                    "error": {
                        "message": format!("{err:#}"),
                        "type": "server_error"
                    }
                });
                return send_json(stream, 500, "Internal Server Error", &body.to_string());
            }
        }
    }

    let body = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": state.model_name,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        },
        "x_oxide": oxide_telemetry(&last_report)
    });
    send_json(stream, 200, "OK", &body.to_string())
}

fn handle_completions_stream(
    stream: &mut TcpStream,
    comp: &CompletionRequest,
    state: &ServerState,
) -> io::Result<()> {
    let id = legacy_completion_id();
    let created = unix_now();
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n{CORS_HEADERS}\r\n"
    )?;
    stream.flush()?;

    for index in 0..completion_count(comp.n) {
        let mut stop_filter = StopSequenceFilter::new(comp.stop.clone());
        let mut stopped = false;
        let mut write_failed = false;
        let report = {
            let mut engine = state
                .engine
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            engine.generate_stream(
                &comp.prompt,
                comp.max_tokens,
                comp.temperature,
                comp.top_p,
                comp.top_k,
                comp.repeat_penalty,
                comp.seed,
                |piece| {
                    let (emit, hit) = stop_filter.push(piece);
                    if hit {
                        stopped = true;
                    }
                    if !emit.is_empty() {
                        let chunk =
                            sse_completion_chunk(&id, created, &state.model_name, index, &emit);
                        if write_sse_chunk(stream, &chunk).is_err() {
                            write_failed = true;
                            return false;
                        }
                    }
                    !hit
                },
            )
        };

        if write_failed {
            return Ok(());
        }

        match report {
            Ok(report) => {
                state.record_report(&report);
                if !stopped {
                    let tail = stop_filter.finish();
                    if !tail.is_empty() {
                        let chunk =
                            sse_completion_chunk(&id, created, &state.model_name, index, &tail);
                        if write_sse_chunk(stream, &chunk).is_err() {
                            return Ok(());
                        }
                    }
                }
                let final_chunk = sse_completion_final_chunk(
                    &id,
                    created,
                    &state.model_name,
                    index,
                    &report,
                    "stop",
                );
                if write_sse_chunk(stream, &final_chunk).is_err() {
                    return Ok(());
                }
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
                return Ok(());
            }
        }
    }

    if write_sse_chunk(stream, "data: [DONE]\n\n").is_err() {
        return Ok(());
    }
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    #[test]
    fn formats_chatml_messages() {
        let messages = vec![msg("system", "You are concise."), msg("user", "Hi")];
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
            msg("system", "You are concise."),
            msg("user", "Hi"),
            msg("assistant", "Hello!"),
            msg("user", "Bye"),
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

    #[test]
    fn deserializes_openai_chat_messages() {
        let req: ChatRequest = serde_json::from_str(
            r#"{
                "messages": [
                    {"role": "user", "content": "plain"},
                    {"role": "user", "content": null},
                    {"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]},
                    {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "name": "f", "content": "done"}
                ],
                "tools": [{"type": "function", "function": {"name": "f"}}],
                "tool_choice": "auto"
            }"#,
        )
        .expect("request should deserialize");
        assert_eq!(req.messages.len(), 5);
        assert_eq!(req.messages[0].content, "plain");
        assert_eq!(req.messages[1].content, "");
        assert_eq!(req.messages[2].content, "part one\npart two");
        assert!(req.messages[3].tool_calls.is_some());
        assert_eq!(req.messages[4].role, "tool");
        assert_eq!(req.messages[4].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(req.messages[4].name.as_deref(), Some("f"));
        assert!(req.tools.is_some());
        assert!(req.tool_choice.is_some());
    }

    #[test]
    fn formats_tool_prompt_block() {
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        })];
        let messages = vec![msg("user", "weather?")];
        let (prompt, _) = format_chat_prompt_with_tools(
            ChatTemplateKind::ChatMl,
            &messages,
            false,
            Some(&tools),
        );
        assert!(prompt.contains("# Tools"));
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("<tool_call>"));
        assert!(prompt.contains("<|im_start|>system\n"));

        let mut with_calls = vec![msg("user", "weather?")];
        with_calls.push(ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
            tool_calls: Some(vec![json!({
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
            })]),
            tool_call_id: None,
            name: None,
        });
        with_calls.push(ChatMessage {
            role: "tool".to_string(),
            content: "sunny".to_string(),
            tool_calls: None,
            tool_call_id: Some("call_1".to_string()),
            name: Some("get_weather".to_string()),
        });
        let (prompt, _) = format_chat_prompt_with_tools(
            ChatTemplateKind::ChatMl,
            &with_calls,
            false,
            Some(&tools),
        );
        assert!(prompt.contains("\"name\":\"get_weather\""));
        assert!(prompt.contains("<tool_response>\nsunny\n</tool_response>"));
    }

    #[test]
    fn parses_zero_one_and_multiple_tool_calls() {
        let (clean, calls) = parse_tool_calls("just text");
        assert_eq!(clean, "just text");
        assert!(calls.is_empty());

        let (clean, calls) = parse_tool_calls(
            "thinking<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>",
        );
        assert_eq!(clean, "thinking");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, "{\"x\":1}");

        let (clean, calls) = parse_tool_calls(
            "a<tool_call>{\"name\": \"f1\", \"arguments\": \"{}\"}</tool_call>b<tool_call>{\"name\": \"f2\", \"arguments\": {\"y\": [1, 2]}}</tool_call>c",
        );
        assert_eq!(clean, "abc");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "f1");
        assert_eq!(calls[1].name, "f2");
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[1].id, "call_1");
    }

    #[test]
    fn parses_nested_tool_call_json() {
        let (clean, calls) = parse_tool_calls(
            "<tool_call>{\"name\":\"f\",\"arguments\":{\"obj\":{\"nested\":[1,2]},\"s\":\"a>b\"}}</tool_call>tail",
        );
        assert_eq!(clean, "tail");
        assert_eq!(calls.len(), 1);
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["obj"]["nested"][1], 2);
        assert_eq!(args["s"], "a>b");
    }

    #[test]
    fn parses_think_then_tool_call() {
        let (clean, calls) = parse_tool_calls(
            "<think>\nI should check the tool.\n</think>\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>\nDone.",
        );
        assert!(clean.contains("<think>"));
        assert!(clean.contains("Done."));
        assert!(!clean.contains("<tool_call>"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
    }

    #[test]
    fn deserializes_stop_sequences() {
        let single: ChatRequest = serde_json::from_str(r#"{"messages":[],"stop":"END"}"#).unwrap();
        assert_eq!(single.stop, vec!["END"]);

        let many: ChatRequest =
            serde_json::from_str(r#"{"messages":[],"stop":["a","","b"]}"#).unwrap();
        assert_eq!(many.stop, vec!["a", "b"]);

        let null: ChatRequest = serde_json::from_str(r#"{"messages":[],"stop":null}"#).unwrap();
        assert!(null.stop.is_empty());

        let missing: ChatRequest = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        assert!(missing.stop.is_empty());

        let capped: ChatRequest = serde_json::from_str(
            r#"{"messages":[],"stop":["1","2","3","4","5","6","7","8","9","10"]}"#,
        )
        .unwrap();
        assert_eq!(capped.stop.len(), 8);
    }

    #[test]
    fn splits_stop_sequences_across_chunks() {
        // A partial stop prefix is held back and never leaks.
        let mut filter = StopSequenceFilter::new(vec!["END".to_string(), "STOP".to_string()]);
        let (out, hit) = filter.push("hello EN");
        assert_eq!(out, "hello ");
        assert!(!hit);
        let (out, hit) = filter.push("D world");
        assert_eq!(out, "");
        assert!(hit);
        assert_eq!(filter.finish(), "");

        // A buffer that is entirely a stop prefix is held, not leaked.
        let mut filter = StopSequenceFilter::new(vec!["END".to_string()]);
        let (out, hit) = filter.push("EN");
        assert_eq!(out, "");
        assert!(!hit);
        let (out, hit) = filter.push("D");
        assert_eq!(out, "");
        assert!(hit);

        // Once stopped, further chunks are swallowed and generation stays canceled.
        let (out, hit) = filter.push("more");
        assert_eq!(out, "");
        assert!(hit);

        // The earliest stop wins when several appear in one buffer.
        let mut filter = StopSequenceFilter::new(vec!["bc".to_string(), "ab".to_string()]);
        let (out, hit) = filter.push("zabxbc");
        assert_eq!(out, "z");
        assert!(hit);

        // Held-back text is flushed when no stop arrives.
        let mut filter = StopSequenceFilter::new(vec!["END".to_string()]);
        let (out, hit) = filter.push("tail EN");
        assert_eq!(out, "tail ");
        assert!(!hit);
        assert_eq!(filter.finish(), "EN");
        assert_eq!(filter.finish(), "");

        // Multi-byte characters are never split by the holdback.
        let mut filter = StopSequenceFilter::new(vec!["日本".to_string()]);
        let (out, hit) = filter.push("こんにちは日");
        assert_eq!(out, "こんにちは");
        assert!(!hit);
        let (out, hit) = filter.push("本");
        assert_eq!(out, "");
        assert!(hit);

        // Non-prefix multi-byte text passes through intact.
        let mut filter = StopSequenceFilter::new(vec!["END".to_string()]);
        let (out, hit) = filter.push("héllo 🌍");
        assert_eq!(out, "héllo 🌍");
        assert!(!hit);
    }

    #[test]
    fn deserializes_legacy_completions_request() {
        let req: CompletionRequest = serde_json::from_str(
            r#"{
                "model": "m",
                "prompt": "Hello",
                "max_tokens": 16,
                "temperature": 0.2,
                "top_p": 0.9,
                "stop": ["\n"],
                "stream": true,
                "n": 2
            }"#,
        )
        .expect("completion request should deserialize");
        assert_eq!(req.model.as_deref(), Some("m"));
        assert_eq!(req.prompt, "Hello");
        assert_eq!(req.max_tokens, 16);
        assert_eq!(req.stop, vec!["\n"]);
        assert!(req.stream);
        assert_eq!(req.n, Some(2));

        let array_prompt: CompletionRequest =
            serde_json::from_str(r#"{"prompt":["a","b"],"stop":"x"}"#).unwrap();
        assert_eq!(array_prompt.prompt, "a\nb");
        assert_eq!(array_prompt.stop, vec!["x"]);
        assert_eq!(array_prompt.max_tokens, 512);

        let empty: CompletionRequest = serde_json::from_str(r#"{"prompt":null}"#).unwrap();
        assert_eq!(empty.prompt, "");
        assert!(empty.stop.is_empty());
    }

    #[test]
    fn sanitizes_session_names_strictly() {
        assert_eq!(sanitize_session_name("chat-123_abc.v1").as_deref(), Some("chat-123_abc.v1"));
        assert_eq!(sanitize_session_name(""), None);
        assert_eq!(sanitize_session_name("."), None);
        assert_eq!(sanitize_session_name(".."), None);
        assert_eq!(sanitize_session_name(".hidden"), None);
        assert_eq!(sanitize_session_name("../etc/passwd"), None);
        assert_eq!(sanitize_session_name("a/b"), None);
        assert_eq!(sanitize_session_name("a\\b"), None);
        assert_eq!(sanitize_session_name("space name"), None);
        let long = "a".repeat(65);
        assert_eq!(sanitize_session_name(&long), None);
    }

    #[test]
    fn safe_content_flush_len_holds_complete_tool_call() {
        assert_eq!(safe_content_flush_len("hello <tool_call>\n{\"name\":\"x\"}"), 6);
        assert_eq!(safe_content_flush_len("hello <tool_ca"), 6);
        assert_eq!(safe_content_flush_len("hello world"), 11);
    }

    #[test]
    fn parse_tool_calls_ignores_think_blocks() {
        let input = "<think>example <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\n<tool_call>{\"name\":\"real\",\"arguments\":{\"a\":1}}</tool_call>\nDone.";
        let (clean, calls) = parse_tool_calls(input);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "real");
        assert!(clean.contains("example <tool_call>"));
        assert!(clean.ends_with("Done."));
    }

    #[test]
    fn parse_http_head_rejects_oversized_content_length() {
        let head = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 999999999\r\n";
        let err = parse_http_head(head).unwrap_err();
        assert!(err.contains("exceeds"));
    }
}

#[derive(Deserialize)]
struct SessionNameRequest {
    name: String,
}

fn sanitize_session_name(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.len() > 64 || raw.starts_with('.') {
        return None;
    }
    if raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        Some(raw.to_string())
    } else {
        None
    }
}

fn session_file_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.oxs"))
}

fn send_sessions_disabled(stream: &mut TcpStream) -> io::Result<()> {
    let body = json!({
        "error": {
            "message": "session checkpointing is disabled; start oxide-flash serve with --session-dir <DIR>",
            "type": "invalid_request_error"
        }
    });
    send_json(stream, 400, "Bad Request", &body.to_string())
}

fn handle_sessions_list(stream: &mut TcpStream, state: &ServerState) -> io::Result<()> {
    let Some(ref dir) = state.session_dir else {
        return send_sessions_disabled(stream);
    };
    let mut items = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("oxs") {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    items.push(json!({ "name": stem, "bytes": bytes }));
                }
            }
        }
    }
    let cached_tokens = state
        .engine
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .cached_token_count();
    let body = json!({
        "sessions": items,
        "cached_tokens": cached_tokens,
    });
    send_json(stream, 200, "OK", &body.to_string())
}

fn handle_session_save(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let Some(ref dir) = state.session_dir else {
        return send_sessions_disabled(stream);
    };
    let parsed: SessionNameRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(err) => {
            let body = json!({ "error": { "message": format!("invalid JSON: {err}"), "type": "invalid_request_error" } });
            return send_json(stream, 400, "Bad Request", &body.to_string());
        }
    };
    let Some(name) = sanitize_session_name(&parsed.name) else {
        let body = json!({ "error": { "message": "invalid session name (use 1..64 ASCII [A-Za-z0-9._-], no leading '.')", "type": "invalid_request_error" } });
        return send_json(stream, 400, "Bad Request", &body.to_string());
    };
    let path = session_file_path(dir, &name);
    let t0 = Instant::now();
    let res = {
        let mut engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.save_session(&path)
    };
    match res {
        Ok((bytes, tokens)) => {
            let body = json!({
                "ok": true,
                "name": name,
                "bytes": bytes,
                "tokens": tokens,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
            });
            send_json(stream, 200, "OK", &body.to_string())
        }
        Err(err) => {
            let body = json!({ "error": { "message": format!("{err:#}"), "type": "server_error" } });
            send_json(stream, 400, "Bad Request", &body.to_string())
        }
    }
}

fn handle_session_load(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let Some(ref dir) = state.session_dir else {
        return send_sessions_disabled(stream);
    };
    let parsed: SessionNameRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(err) => {
            let body = json!({ "error": { "message": format!("invalid JSON: {err}"), "type": "invalid_request_error" } });
            return send_json(stream, 400, "Bad Request", &body.to_string());
        }
    };
    let Some(name) = sanitize_session_name(&parsed.name) else {
        let body = json!({ "error": { "message": "invalid session name", "type": "invalid_request_error" } });
        return send_json(stream, 400, "Bad Request", &body.to_string());
    };
    let path = session_file_path(dir, &name);
    if !path.is_file() {
        let body = json!({ "error": { "message": format!("session '{name}' not found"), "type": "not_found" } });
        return send_json(stream, 404, "Not Found", &body.to_string());
    }
    let t0 = Instant::now();
    let res = {
        let mut engine = state
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.load_session(&path)
    };
    match res {
        Ok((bytes, tokens)) => {
            let body = json!({
                "ok": true,
                "name": name,
                "bytes": bytes,
                "tokens": tokens,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
            });
            send_json(stream, 200, "OK", &body.to_string())
        }
        Err(err) => {
            let body = json!({ "error": { "message": format!("{err:#}"), "type": "server_error" } });
            send_json(stream, 500, "Internal Server Error", &body.to_string())
        }
    }
}

fn handle_session_delete(
    stream: &mut TcpStream,
    raw_name: &str,
    state: &ServerState,
) -> io::Result<()> {
    let Some(ref dir) = state.session_dir else {
        return send_sessions_disabled(stream);
    };
    let Some(name) = sanitize_session_name(raw_name) else {
        let body = json!({ "error": { "message": "invalid session name", "type": "invalid_request_error" } });
        return send_json(stream, 400, "Bad Request", &body.to_string());
    };
    let path = session_file_path(dir, &name);
    if !path.is_file() {
        let body = json!({ "error": { "message": format!("session '{name}' not found"), "type": "not_found" } });
        return send_json(stream, 404, "Not Found", &body.to_string());
    }
    match std::fs::remove_file(&path) {
        Ok(()) => send_json(stream, 200, "OK", &json!({ "ok": true, "name": name }).to_string()),
        Err(err) => {
            let body = json!({ "error": { "message": format!("failed to delete session: {err}"), "type": "server_error" } });
            send_json(stream, 500, "Internal Server Error", &body.to_string())
        }
    }
}
