//! OpenAI-compatible HTTP + SSE server (`/v1/models`, `/v1/chat/completions`, `/v1/reset_cache`, `/health`).

use crate::encoding::{
    parse_assistant_response_ids, AssistantStreamParser, EncodeOptions, ParsedToolCall,
    Qwen4ChatEncoder, ReasoningEffort,
};
use crate::engine::{EngineClient, Event};
use crate::protocol::{Done, DoneReason, Submit, FLAG_PREFIX_CACHE, MTP_ENGINE_DEFAULT};
use crate::pyjson;
use crate::tokenizer::Qwen4Tokenizer;
use crate::vision::prepare_images_and_expand_tokens;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
pub struct AppState {
    pub tok: Arc<Qwen4Tokenizer>,
    pub engine: EngineClient,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/reset_cache", post(reset_cache))
        .with_state(state)
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err_response(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": msg.into(),
            "type": "invalid_request_error",
        }
    });
    (status, Json(body)).into_response()
}

async fn health(State(st): State<AppState>) -> Response {
    match st.engine.info() {
        Some(h) => (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "model": h.name,
                "max_context": h.max_context,
                "vocab_size": h.vocab_size,
                "has_mtp": h.has_mtp,
                "has_vision": h.has_vision,
            })),
        )
            .into_response(),
        None => err_response(StatusCode::SERVICE_UNAVAILABLE, "qwengb10 backend not connected"),
    }
}

async fn list_models(State(st): State<AppState>) -> Response {
    let model_id = st
        .engine
        .info()
        .map(|h| h.name)
        .unwrap_or_else(|| "Qwen/Qwen4-35B-A3B".to_string());
    Json(json!({
        "object": "list",
        "data": [{
            "id": model_id,
            "object": "model",
            "created": 1764800000u64,
            "owned_by": "qwengb10",
        }]
    }))
    .into_response()
}

async fn reset_cache(State(st): State<AppState>) -> Response {
    match st.engine.reset_cache().await {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => err_response(StatusCode::SERVICE_UNAVAILABLE, e),
    }
}

#[derive(Default, Deserialize)]
struct ChatTemplateKwargs {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
}

#[derive(Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    mtp_drafts: Option<u32>,
    cache_prefix: Option<bool>,
}

fn format_openai_tool_call(idx: usize, req_id: u64, tc: &ParsedToolCall) -> Value {
    let args_str = pyjson::dumps(&Value::Object(tc.arguments.clone()));
    json!({
        "id": format!("call_{req_id}_{idx}"),
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": args_str,
        }
    })
}

fn build_stats_json(d: &Done) -> Value {
    let prefill_s = d.prefill_us as f64 * 1e-6;
    let decode_s = d.decode_us as f64 * 1e-6;
    let dec_toks = d.completion_tokens.saturating_sub(1);
    json!({
        "cached_tokens": d.cached_tokens,
        "decode_steps": d.decode_steps,
        "drafts_proposed": d.drafts_proposed,
        "drafts_accepted": d.drafts_accepted,
        "queue_ms": d.queue_us as f64 * 1e-3,
        "prefill_ms": d.prefill_us as f64 * 1e-3,
        "decode_ms": d.decode_us as f64 * 1e-3,
        "prefill_tok_per_s": if prefill_s > 0.0 { d.prompt_tokens as f64 / prefill_s } else { 0.0 },
        "decode_tok_per_s": if decode_s > 0.0 { dec_toks as f64 / decode_s } else { 0.0 },
    })
}

async fn chat_completions(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let Some(hello) = st.engine.info() else {
        return err_response(StatusCode::SERVICE_UNAVAILABLE, "qwengb10 backend not connected");
    };

    let enable_thinking = req
        .enable_thinking
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking));
    let reasoning_effort_str = req
        .reasoning_effort
        .as_deref()
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.reasoning_effort.as_deref())
        });
    let preserve_thinking = req
        .preserve_thinking
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.preserve_thinking))
        .or(Some(true));

    let eff = match Qwen4ChatEncoder::normalize_thinking_controls(enable_thinking, reasoning_effort_str) {
        Ok(e) => e,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };
    let thinking_off = eff == ReasoningEffort::Off;

    let enc = Qwen4ChatEncoder::new(&st.tok);
    let norm_msgs = match enc.normalize_messages(&req.messages, preserve_thinking) {
        Ok(m) => m,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };
    let opts = EncodeOptions {
        add_generation_prompt: true,
        enable_thinking,
        reasoning_effort: reasoning_effort_str,
        preserve_thinking,
    };
    let mut prompt_ids = match enc.render_tokens(&req.messages, req.tools.as_deref(), opts) {
        Ok(ids) => ids,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };

    let mm_opt = match prepare_images_and_expand_tokens(
        &norm_msgs,
        &mut prompt_ids,
        st.tok.image_pad_id,
        hello.vision_merge_size.max(2),
    ) {
        Ok(mm) => mm,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };

    if mm_opt.is_some() && !hello.has_vision {
        return err_response(StatusCode::BAD_REQUEST, "loaded model does not include vision weights");
    }

    let max_new = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(2048);
    if prompt_ids.len() + (max_new as usize) > hello.max_context as usize {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt ({}) + max_tokens ({max_new}) exceeds engine max_context ({})",
                prompt_ids.len(),
                hello.max_context
            ),
        );
    }

    // Default generation_config.json stop tokens: <|im_end|> (248046) and <|endoftext|> (248044)
    let mut stop_ids = vec![st.tok.im_end_id, st.tok.endoftext_id];
    let mut stop_strings: Vec<String> = Vec::new();
    if let Some(sv) = &req.stop {
        match sv {
            Value::String(s) if !s.is_empty() => stop_strings.push(s.clone()),
            Value::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() {
                            stop_strings.push(s.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for ss in &stop_strings {
        if let Some(sp_id) = st.tok.special_id(ss) {
            if !stop_ids.contains(&sp_id) {
                stop_ids.push(sp_id);
            }
        }
    }

    // Default Qwen4 generation_config sampling defaults when temperature is unspecified:
    // Use greedy (0.0) if temperature==Some(0.0), or 1.0 if omitted? Wait: standard OpenAI API
    // defaults temperature=1.0, top_p=0.95, top_k=20 (matching Qwen4 generation_config.json!),
    // while benchmark/eval callers pass temperature=0.0 explicitly.
    let temperature = req.temperature.unwrap_or(1.0);
    let top_p = req.top_p.unwrap_or(0.95);
    let top_k = req.top_k.unwrap_or(20);
    let min_p = req.min_p.unwrap_or(0.0);
    let presence_penalty = req.presence_penalty.unwrap_or(0.0);
    let repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    let seed = req.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(12345)
    });
    let mtp_drafts = req.mtp_drafts.unwrap_or(MTP_ENGINE_DEFAULT);
    let flags = if req.cache_prefix.unwrap_or(true) {
        FLAG_PREFIX_CACHE
    } else {
        0
    };

    let (grid_thw, mm_token_types, patches_bf16) = match mm_opt {
        Some(m) => (m.grid_thw, m.mm_token_types, m.patches_bf16),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };

    let submit = Submit {
        req_id: 0,
        seed,
        temperature,
        top_p,
        min_p,
        presence_penalty,
        repetition_penalty,
        top_k,
        max_new_tokens: max_new,
        mtp_drafts,
        flags,
        stop_ids,
        prompt: prompt_ids,
        grid_thw,
        mm_token_types,
        patches_bf16,
    };

    let mut req_stream = match st.engine.submit(submit) {
        Ok(s) => s,
        Err(e) => return err_response(StatusCode::SERVICE_UNAVAILABLE, e),
    };

    let req_id = req_stream.req_id;
    let model_name = req.model.unwrap_or(hello.name);
    let created = unix_ts();
    let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(true);

    if req.stream {
        let tok = st.tok.clone();
        let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(128);
        tokio::spawn(async move {
            let id_str = format!("chatcmpl-{req_id}");
            // Initial role chunk
            let role_chunk = json!({
                "id": id_str,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": Value::Null,
                }]
            });
            if sse_tx
                .send(Ok(SseEvent::default().data(role_chunk.to_string())))
                .await
                .is_err()
            {
                return;
            }

            let mut parser = AssistantStreamParser::new(&tok, thinking_off);
            let mut tc_index = 0usize;

            while let Some(ev) = req_stream.next_event().await {
                match ev {
                    Event::Tokens(t) => {
                        for &tid in &t.ids {
                            let delta = parser.push_token(tid);
                            if let Some(rc) = delta.reasoning_delta {
                                let ch = json!({
                                    "id": id_str,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "reasoning_content": rc },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                if sse_tx.send(Ok(SseEvent::default().data(ch.to_string()))).await.is_err() {
                                    return;
                                }
                            }
                            if let Some(cd) = delta.content_delta {
                                let ch = json!({
                                    "id": id_str,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "content": cd },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                if sse_tx.send(Ok(SseEvent::default().data(ch.to_string()))).await.is_err() {
                                    return;
                                }
                            }
                            for tc in &delta.completed_tool_calls {
                                let args_str = pyjson::dumps(&Value::Object(tc.arguments.clone()));
                                let ch = json!({
                                    "id": id_str,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": tc_index,
                                                "id": format!("call_{req_id}_{tc_index}"),
                                                "type": "function",
                                                "function": {
                                                    "name": tc.name,
                                                    "arguments": args_str,
                                                }
                                            }]
                                        },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                tc_index += 1;
                                if sse_tx.send(Ok(SseEvent::default().data(ch.to_string()))).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    Event::Done(d) => {
                        // Flush any remaining UTF-8 bytes
                        let tail = parser.push_token(tok.im_end_id);
                        if let Some(cd) = tail.content_delta {
                            let ch = json!({
                                "id": id_str,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": cd },
                                    "finish_reason": Value::Null,
                                }]
                            });
                            let _ = sse_tx.send(Ok(SseEvent::default().data(ch.to_string()))).await;
                        }

                        let finish_reason = if parser.saw_tool_calls {
                            "tool_calls"
                        } else {
                            match d.reason {
                                DoneReason::Length => "length",
                                _ => "stop",
                            }
                        };
                        let mut final_chunk = json!({
                            "id": id_str,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason,
                            }],
                            "qwengb10_stats": build_stats_json(&d),
                        });
                        if include_usage {
                            final_chunk["usage"] = json!({
                                "prompt_tokens": d.prompt_tokens,
                                "completion_tokens": d.completion_tokens,
                                "total_tokens": d.prompt_tokens + d.completion_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": d.cached_tokens,
                                }
                            });
                        }
                        let _ = sse_tx.send(Ok(SseEvent::default().data(final_chunk.to_string()))).await;
                        let _ = sse_tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
                        break;
                    }
                }
            }
        });

        return Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // ---- Non-streaming response ----------------------------------------------------------------
    let mut raw_ids: Vec<u32> = Vec::with_capacity(256);
    raw_ids.push(st.tok.think_open_id);
    if thinking_off {
        raw_ids.push(st.tok.think_close_id);
    }
    let mut done_opt: Option<Done> = None;

    while let Some(ev) = req_stream.next_event().await {
        match ev {
            Event::Tokens(t) => raw_ids.extend_from_slice(&t.ids),
            Event::Done(d) => {
                done_opt = Some(d);
                break;
            }
        }
    }

    let Some(done) = done_opt else {
        return err_response(StatusCode::INTERNAL_SERVER_ERROR, "engine stream ended without Done");
    };
    if done.reason == DoneReason::Error {
        return err_response(StatusCode::INTERNAL_SERVER_ERROR, done.error);
    }

    // Parse structured assistant output (falling back gracefully if truncated mid-block by max_tokens!)
    let (reasoning_content, content, tool_calls_json) = match parse_assistant_response_ids(&raw_ids, &st.tok) {
        Ok(parsed) => {
            let tcs: Vec<Value> = parsed
                .tool_calls
                .iter()
                .enumerate()
                .map(|(i, tc)| format_openai_tool_call(i, req_id, tc))
                .collect();
            (parsed.reasoning_content, parsed.content, tcs)
        }
        Err(_) => {
            // Length truncation before </think> or </tool_call>: surface decoded text cleanly!
            let start = if raw_ids.first().copied() == Some(st.tok.think_open_id) {
                1
            } else {
                0
            };
            if let Some(close_rel) = raw_ids[start..].iter().position(|&id| id == st.tok.think_close_id) {
                let close = start + close_rel;
                let r = st.tok.decode(&raw_ids[start..close]);
                let c = st.tok.decode(&raw_ids[close + 1..]);
                (Some(r), if c.is_empty() { None } else { Some(c) }, Vec::new())
            } else {
                let r = st.tok.decode(&raw_ids[start..]);
                (Some(r), None, Vec::new())
            }
        }
    };

    let finish_reason = if !tool_calls_json.is_empty() {
        "tool_calls"
    } else if done.reason == DoneReason::Length {
        "length"
    } else {
        "stop"
    };

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".to_string(), Value::String("assistant".to_string()));
    msg_obj.insert(
        "content".to_string(),
        content.map(Value::String).unwrap_or(Value::Null),
    );
    if let Some(rc) = reasoning_content {
        msg_obj.insert("reasoning_content".to_string(), Value::String(rc));
    }
    if !tool_calls_json.is_empty() {
        msg_obj.insert("tool_calls".to_string(), Value::Array(tool_calls_json));
    }

    Json(json!({
        "id": format!("chatcmpl-{req_id}"),
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg_obj),
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": done.prompt_tokens,
            "completion_tokens": done.completion_tokens,
            "total_tokens": done.prompt_tokens + done.completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": done.cached_tokens,
            }
        },
        "qwengb10_stats": build_stats_json(&done),
    }))
    .into_response()
}
