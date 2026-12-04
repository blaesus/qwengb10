//! Exact Rust port of Qwen4's `encoding_qwen4.py`:
//! - `Qwen4ChatEncoder` (segment IR with anti-injection `allow_special`, thinking controls,
//!   `preserve_thinking`, `_reorder_tool_results`, `<tools>` schema block, XML `<tool_call>` formatting,
//!   and outer data-text boundary whitespace canonicalization)
//! - `parse_assistant_response_ids` (non-streaming control-token-delimited parser)
//! - `AssistantStreamParser` (real-time streaming delta parser for `<think>...</think>` -> `reasoning_content`
//!   and `<tool_call>...</tool_call>` -> OpenAI `tool_calls` deltas)

use crate::pyjson;
use crate::tokenizer::{Qwen4Tokenizer, Utf8StreamDecoder};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            other => Err(format!("unsupported reasoning_effort value: {other:?}")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn instruction(&self) -> String {
        format!("Reasoning effort is set to {}.", self.as_str())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions<'a> {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub preserve_thinking: Option<bool>,
}

impl<'a> Default for EncodeOptions<'a> {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: Some(true),
        }
    }
}

#[inline]
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c' | '\x1d' | '\x1e' | '\x1f')
}

fn py_lstrip(s: &str) -> &str {
    s.trim_start_matches(is_py_space)
}

fn py_rstrip(s: &str) -> &str {
    s.trim_end_matches(is_py_space)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

pub struct Qwen4ChatEncoder<'t> {
    pub tok: &'t Qwen4Tokenizer,
    pub strict_arguments: bool,
    pub reorder_tool_results: bool,
}

impl<'t> Qwen4ChatEncoder<'t> {
    pub fn new(tok: &'t Qwen4Tokenizer) -> Self {
        Self {
            tok,
            strict_arguments: true,
            reorder_tool_results: true,
        }
    }

    pub fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<ReasoningEffort, String> {
        let eff = match reasoning_effort {
            Some(s) => Some(ReasoningEffort::parse(s)?),
            None => None,
        };
        match (enable_thinking, eff) {
            (None, None) => Ok(ReasoningEffort::High),
            (None, Some(e)) => Ok(e),
            (Some(false), None) | (Some(false), Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
            (Some(false), Some(e)) => Err(format!(
                "conflict thinking settings: enable_thinking=False reasoning_effort={:?}",
                e.as_str()
            )),
            (Some(true), None) => Ok(ReasoningEffort::High),
            (Some(true), Some(ReasoningEffort::Off)) => Err(
                "conflict thinking settings: enable_thinking=True reasoning_effort='off'".to_string(),
            ),
            (Some(true), Some(e)) => Ok(e),
        }
    }

    pub fn normalize_messages(
        &self,
        messages: &[Value],
        preserve_thinking: Option<bool>,
    ) -> Result<Vec<Map<String, Value>>, String> {
        let preserve = preserve_thinking.unwrap_or(true);
        let mut msgs: Vec<Map<String, Value>> = Vec::with_capacity(messages.len());
        for m in messages {
            let mut obj = m
                .as_object()
                .ok_or_else(|| "each message must be a JSON object".to_string())?
                .clone();
            if obj.get("role").and_then(|v| v.as_str()) == Some("developer") {
                obj.insert("role".to_string(), Value::String("system".to_string()));
            }
            let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if !matches!(role, "system" | "user" | "assistant" | "tool") {
                return Err(format!("unsupported message role: {role:?}"));
            }
            if !obj.contains_key("reasoning_content") {
                if let Some(r) = obj.remove("reasoning") {
                    obj.insert("reasoning_content".to_string(), r);
                }
            }
            msgs.push(obj);
        }

        if !preserve {
            let last_user = msgs
                .iter()
                .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
            if let Some(lu) = last_user {
                for m in &mut msgs[..lu] {
                    if m.get("role").and_then(|v| v.as_str()) == Some("assistant") {
                        m.insert("reasoning_content".to_string(), Value::Array(Vec::new()));
                    }
                }
            }
        }

        if self.reorder_tool_results {
            msgs = Self::reorder_tool_results_impl(msgs);
        }
        Ok(msgs)
    }

    pub fn encode(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: EncodeOptions<'_>,
    ) -> Result<Vec<EncodeSegment>, String> {
        let effort = Self::normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort)?;
        let mut msgs = self.normalize_messages(messages, opts.preserve_thinking)?;
        let tools_norm = Self::normalize_tools(tools)?;

        // Always insert reasoning effort instruction at index 0
        let mut sys_effort = Map::new();
        sys_effort.insert("role".to_string(), Value::String("system".to_string()));
        sys_effort.insert("content".to_string(), Value::String(effort.instruction()));
        msgs.insert(0, sys_effort);

        let mut tools_target = None;
        if !tools_norm.is_empty() {
            if msgs.first().and_then(|m| m.get("role")).and_then(|v| v.as_str()) == Some("system") {
                tools_target = Some(0usize);
            } else {
                let mut empty_sys = Map::new();
                empty_sys.insert("role".to_string(), Value::String("system".to_string()));
                empty_sys.insert("content".to_string(), Value::String(String::new()));
                msgs.insert(0, empty_sys);
                tools_target = Some(0usize);
            }
        }

        let mut segs: Vec<EncodeSegment> = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            match role {
                "system" => {
                    let t_arg = if tools_target == Some(i) {
                        Some(tools_norm.as_slice())
                    } else {
                        None
                    };
                    self.render_system(&mut segs, m, t_arg)?;
                }
                "user" => self.render_user(&mut segs, m)?,
                "assistant" => self.render_assistant(&mut segs, m, effort == ReasoningEffort::Off)?,
                "tool" => self.render_tool(&mut segs, m)?,
                other => return Err(format!("unsupported message role: {other:?}")),
            }
        }

        if opts.add_generation_prompt {
            Self::push_sp(&mut segs, format!("{IM_START}assistant\n"), "gen", false);
            Self::push_sp(&mut segs, THINK_O.to_string(), "gen", false);
            if effort == ReasoningEffort::Off {
                Self::push_sp(&mut segs, THINK_C.to_string(), "gen", false);
            }
        }
        Ok(segs)
    }

    pub fn render_string(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: EncodeOptions<'_>,
    ) -> Result<String, String> {
        let segs = self.encode(messages, tools, opts)?;
        let mut out = String::new();
        for s in segs {
            out.push_str(&s.text);
        }
        Ok(out)
    }

    pub fn render_tokens(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: EncodeOptions<'_>,
    ) -> Result<Vec<u32>, String> {
        let segs = self.encode(messages, tools, opts)?;
        Ok(self.to_tokens(&segs))
    }

    pub fn to_tokens(&self, segs: &[EncodeSegment]) -> Vec<u32> {
        let mut ids = Vec::new();
        for s in segs {
            self.tok
                .tokenize_segment_into(&s.text, s.allow_special, &mut ids);
        }
        ids
    }

    fn push_sp(segs: &mut Vec<EncodeSegment>, text: String, tag: &'static str, trainable: bool) {
        if !text.is_empty() {
            segs.push(EncodeSegment {
                text,
                allow_special: true,
                trainable,
                tag,
            });
        }
    }

    fn push_dt(segs: &mut Vec<EncodeSegment>, text: String, tag: &'static str, trainable: bool) {
        if !text.is_empty() {
            segs.push(EncodeSegment {
                text,
                allow_special: false,
                trainable,
                tag,
            });
        }
    }

    fn render_system(
        &self,
        segs: &mut Vec<EncodeSegment>,
        m: &Map<String, Value>,
        tools_norm: Option<&[Value]>,
    ) -> Result<(), String> {
        Self::push_sp(segs, format!("{IM_START}system\n"), "sys/role", false);
        let mut content_segs = Vec::new();
        self.render_content(&mut content_segs, m.get("content"), "sys/content", false)?;
        let has_nonempty = content_segs.iter().any(|s| !s.text.is_empty());
        segs.extend(content_segs);
        if let Some(tn) = tools_norm {
            if !tn.is_empty() {
                if has_nonempty {
                    Self::push_sp(segs, "\n\n".to_string(), "sys/sep", false);
                }
                Self::render_tools_block(segs, tn);
            }
        }
        Self::push_sp(segs, format!("{IM_END}\n"), "sys/role", false);
        Ok(())
    }

    fn render_user(&self, segs: &mut Vec<EncodeSegment>, m: &Map<String, Value>) -> Result<(), String> {
        Self::push_sp(segs, format!("{IM_START}user\n"), "user/role", false);
        self.render_content(segs, m.get("content"), "user/content", false)?;
        Self::push_sp(segs, format!("{IM_END}\n"), "user/role", false);
        Ok(())
    }

    fn render_tool(&self, segs: &mut Vec<EncodeSegment>, m: &Map<String, Value>) -> Result<(), String> {
        Self::push_sp(segs, format!("{IM_START}tool\n"), "tool/role", false);
        self.render_content(segs, m.get("content"), "tool/content", false)?;
        Self::push_sp(segs, format!("\n{IM_END}\n"), "tool/role", false);
        Ok(())
    }

    fn render_assistant(
        &self,
        segs: &mut Vec<EncodeSegment>,
        m: &Map<String, Value>,
        thinking_off: bool,
    ) -> Result<(), String> {
        Self::push_sp(segs, format!("{IM_START}assistant\n"), "asst/role", false);
        let mut content_block = Vec::new();
        self.render_content(&mut content_block, m.get("content"), "asst/content", true)?;

        for seg in &mut content_block {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = py_lstrip(&seg.text).to_string();
            if !seg.text.is_empty() {
                break;
            }
        }
        for seg in content_block.iter_mut().rev() {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = py_rstrip(&seg.text).to_string();
            if !seg.text.is_empty() {
                break;
            }
        }

        let reasoning_raw = Self::reasoning_to_text(m.get("reasoning_content"));
        let reasoning_text = py_strip(&reasoning_raw);
        Self::push_sp(segs, THINK_O.to_string(), "asst/think", false);
        Self::push_dt(segs, reasoning_text.to_string(), "asst/think", true);
        Self::push_sp(
            segs,
            THINK_C.to_string(),
            "asst/think",
            !(thinking_off && reasoning_text.is_empty()),
        );

        for seg in content_block {
            if !seg.text.is_empty() {
                segs.push(seg);
            }
        }

        if let Some(Value::Array(tcs)) = m.get("tool_calls") {
            for tc in tcs {
                segs.extend(self.tool_call_segments(tc, true)?);
            }
        }

        Self::push_sp(segs, IM_END.to_string(), "asst/role", true);
        Self::push_sp(segs, "\n".to_string(), "asst/role", false);
        Ok(())
    }

    fn tool_call_segments(&self, tc: &Value, trainable: bool) -> Result<Vec<EncodeSegment>, String> {
        let obj = tc
            .as_object()
            .ok_or_else(|| "tool_call must be an object".to_string())?;
        let (name, args_opt) = if let Some(fn_obj) = obj.get("function").and_then(|v| v.as_object()) {
            (
                fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                fn_obj.get("arguments"),
            )
        } else {
            (
                obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                obj.get("arguments"),
            )
        };
        let pairs = self.normalize_arguments(args_opt)?;
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(name);
        body.push_str(">\n");
        for (k, v) in pairs {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            body.push_str(&Self::as_text(&v));
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");

        Ok(vec![
            EncodeSegment {
                text: format!("{TOOL_CALL_O}\n"),
                allow_special: true,
                trainable,
                tag: "tc/open",
            },
            EncodeSegment {
                text: body,
                allow_special: false,
                trainable,
                tag: "tc/body",
            },
            EncodeSegment {
                text: TOOL_CALL_C.to_string(),
                allow_special: true,
                trainable,
                tag: "tc/close",
            },
        ])
    }

    fn normalize_arguments(&self, arguments: Option<&Value>) -> Result<Vec<(String, Value)>, String> {
        let Some(arg_v) = arguments else {
            return Ok(Vec::new());
        };
        let parsed_owned: Value;
        let target = match arg_v {
            Value::Null => return Ok(Vec::new()),
            Value::String(s) => {
                let st = py_strip(s);
                if st.is_empty() {
                    return Ok(Vec::new());
                }
                match pyjson::loads(st) {
                    Some(v) => {
                        parsed_owned = v;
                        &parsed_owned
                    }
                    None => {
                        if self.strict_arguments {
                            return Err(format!("tool arguments not valid JSON: {s:?}"));
                        }
                        return Ok(vec![(String::new(), Value::String(s.clone()))]);
                    }
                }
            }
            other => other,
        };

        match target {
            Value::Object(m) => Ok(m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            Value::Array(arr) => {
                let mut pairs = Vec::new();
                for item in arr {
                    if let Some(m) = item.as_object() {
                        for (k, v) in m {
                            pairs.push((k.clone(), v.clone()));
                        }
                    } else if self.strict_arguments {
                        return Err(format!("list argument element must be dict, got {item}"));
                    }
                }
                Ok(pairs)
            }
            other => {
                if self.strict_arguments {
                    Err(format!("unsupported arguments type: {other}"))
                } else {
                    Ok(vec![(String::new(), other.clone())])
                }
            }
        }
    }

    fn as_text(v: &Value) -> String {
        match v {
            Value::String(s) => s.clone(),
            other => pyjson::dumps(other),
        }
    }

    fn reasoning_to_text(r: Option<&Value>) -> String {
        match r {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => {
                let mut out = String::new();
                for part in arr {
                    match part {
                        Value::String(s) => out.push_str(s),
                        Value::Object(m) => {
                            let ty = m.get("type").and_then(|v| v.as_str());
                            if ty.is_none() || ty == Some("text") {
                                if let Some(t) = m.get("text").and_then(|v| v.as_str()) {
                                    out.push_str(t);
                                }
                            } else {
                                out.push_str(&Self::as_text(part));
                            }
                        }
                        other => out.push_str(&Self::as_text(other)),
                    }
                }
                out
            }
            Some(other) => Self::as_text(other),
        }
    }

    fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
        Self::push_sp(
            segs,
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n"
                .to_string(),
            "tools/prose",
            false,
        );
        for t in tools_norm {
            Self::push_dt(segs, pyjson::dumps(t), "tools/schema", false);
            Self::push_sp(segs, "\n".to_string(), "tools/sep", false);
        }
        Self::push_sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n".to_string(),
            "tools/prose2",
            false,
        );
        Self::push_sp(segs, format!("{TOOL_CALL_O}\n"), "tools/ex", false);
        Self::push_dt(
            segs,
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n"
                .to_string(),
            "tools/ex",
            false,
        );
        Self::push_sp(segs, TOOL_CALL_C.to_string(), "tools/ex", false);
    }

    fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, String> {
        let Some(ts) = tools else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(ts.len());
        for t in ts {
            let obj = t
                .as_object()
                .ok_or_else(|| format!("unsupported tool spec: {t}"))?;
            if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
                out.push(t.clone());
            } else if let Some(fn_v) = obj.get("function") {
                let mut m = Map::new();
                m.insert("type".to_string(), Value::String("function".to_string()));
                m.insert("function".to_string(), fn_v.clone());
                out.push(Value::Object(m));
            } else {
                let mut m = Map::new();
                m.insert("type".to_string(), Value::String("function".to_string()));
                m.insert("function".to_string(), t.clone());
                out.push(Value::Object(m));
            }
        }
        Ok(out)
    }

    fn render_content(
        &self,
        segs: &mut Vec<EncodeSegment>,
        content: Option<&Value>,
        tag: &'static str,
        trainable: bool,
    ) -> Result<(), String> {
        let Some(c) = content else {
            return Ok(());
        };
        match c {
            Value::Null => Ok(()),
            Value::String(s) => {
                Self::push_dt(segs, s.clone(), tag, trainable);
                Ok(())
            }
            Value::Array(parts) => {
                for part in parts {
                    match part {
                        Value::String(s) => Self::push_dt(segs, s.clone(), tag, trainable),
                        Value::Object(m) => {
                            let ptype = m.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            match ptype {
                                "text" => {
                                    let txt = m.get("text").and_then(|v| v.as_str()).unwrap_or("");
                                    Self::push_dt(segs, txt.to_string(), tag, trainable);
                                }
                                "image" | "image_url" => {
                                    Self::push_sp(
                                        segs,
                                        format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                                        "content/image",
                                        false,
                                    );
                                }
                                "video" | "video_url" => {
                                    Self::push_sp(
                                        segs,
                                        format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                                        "content/video",
                                        false,
                                    );
                                }
                                "audio" | "audio_url" => {
                                    Self::push_sp(
                                        segs,
                                        format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                                        "content/audio",
                                        false,
                                    );
                                }
                                other => return Err(format!("unsupported content part type: {other:?}")),
                            }
                        }
                        other => return Err(format!("unsupported content part: {other}")),
                    }
                }
                Ok(())
            }
            other => {
                Self::push_dt(segs, Self::as_text(other), tag, trainable);
                Ok(())
            }
        }
    }

    fn val_id_str(v: &Value) -> Option<String> {
        match v {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(pyjson::number_repr(n)),
            Value::Bool(b) => Some(if *b { "True" } else { "False" }.to_string()),
            other => Some(pyjson::dumps(other)),
        }
    }

    fn tool_call_id_index(tool_calls: Option<&Value>) -> HashMap<String, (usize, Option<Value>)> {
        let mut index = HashMap::new();
        let Some(Value::Array(arr)) = tool_calls else {
            return index;
        };
        for (pos0, tc) in arr.iter().enumerate() {
            let Some(obj) = tc.as_object() else {
                continue;
            };
            let Some(cid_v) = obj.get("id") else {
                continue;
            };
            let Some(key) = Self::val_id_str(cid_v) else {
                continue;
            };
            if index.contains_key(&key) {
                continue;
            }
            let name = if let Some(fn_obj) = obj.get("function").and_then(|v| v.as_object()) {
                fn_obj.get("name").cloned()
            } else {
                obj.get("name").cloned()
            };
            index.insert(key, (pos0 + 1, name));
        }
        index
    }

    fn reorder_tool_results_impl(messages: Vec<Map<String, Value>>) -> Vec<Map<String, Value>> {
        let mut out = Vec::with_capacity(messages.len());
        let mut id_index: HashMap<String, (usize, Option<Value>)> = HashMap::new();
        let mut i = 0usize;
        let n = messages.len();
        while i < n {
            let role = messages[i].get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "assistant" {
                id_index = Self::tool_call_id_index(messages[i].get("tool_calls"));
                out.push(messages[i].clone());
                i += 1;
                continue;
            }
            if role != "tool" {
                out.push(messages[i].clone());
                i += 1;
                continue;
            }
            let mut run: Vec<(Option<usize>, usize, Map<String, Value>, Option<Value>)> = Vec::new();
            let mut off = 0usize;
            let mut unresolved = false;
            while i < n && messages[i].get("role").and_then(|v| v.as_str()) == Some("tool") {
                let tm = &messages[i];
                let cid_v = tm.get("tool_call_id").or_else(|| tm.get("id"));
                let matched = cid_v
                    .and_then(Self::val_id_str)
                    .and_then(|k| id_index.get(&k).cloned());
                match matched {
                    None => {
                        unresolved = true;
                        run.push((None, off, tm.clone(), None));
                    }
                    Some((pos, name)) => {
                        run.push((Some(pos), off, tm.clone(), name));
                    }
                }
                off += 1;
                i += 1;
            }
            if unresolved {
                for (_, _, tm, _) in run {
                    out.push(tm);
                }
            } else {
                run.sort_by_key(|t| (t.0.unwrap(), t.1));
                for (_, _, mut resolved, name) in run {
                    if let Some(nm) = name {
                        if !nm.is_null() {
                            resolved.insert("tool".to_string(), nm.clone());
                            if resolved.contains_key("name") {
                                resolved.insert("name".to_string(), nm);
                            }
                        }
                    }
                    out.push(resolved);
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

fn strip_opt_crlf_prefix(s: &str) -> Option<&str> {
    if let Some(r) = s.strip_prefix("\r\n") {
        Some(r)
    } else {
        s.strip_prefix('\n')
    }
}

pub fn parse_tool_call_inner(inner: &str) -> Result<ParsedToolCall, String> {
    // Matches _TOOLCALL_RE on TOOL_CALL_O + inner + TOOL_CALL_C:
    // inner must be `\r?\n<function=NAME>\r?\nBODY</function>\r?\n`
    let after_open = strip_opt_crlf_prefix(inner)
        .ok_or_else(|| "invalid tool-call markup: missing newline after <tool_call>".to_string())?;
    let after_fn = after_open
        .strip_prefix("<function=")
        .ok_or_else(|| "invalid tool-call markup: missing <function=".to_string())?;
    let gt_pos = after_fn
        .find('>')
        .ok_or_else(|| "invalid tool-call markup: unclosed <function=>".to_string())?;
    let name = after_fn[..gt_pos].to_string();
    let after_gt = strip_opt_crlf_prefix(&after_fn[gt_pos + 1..])
        .ok_or_else(|| "invalid tool-call markup: missing newline after <function=...>".to_string())?;
    let body = if let Some(b) = after_gt.strip_suffix("</function>\n") {
        b
    } else if let Some(b) = after_gt.strip_suffix("</function>\r\n") {
        b
    } else {
        return Err("invalid tool-call markup: missing </function>\\n".to_string());
    };

    let mut args = Map::new();
    let mut scan = 0usize;
    while scan < body.len() {
        let slice = &body[scan..];
        // Find `<parameter=` at start of body (`scan == 0`) or right after `\n`!
        let param_rel = if scan == 0 && slice.starts_with("<parameter=") {
            Some((0usize, 11usize))
        } else {
            slice.find("\n<parameter=").map(|idx| (idx + 1, 11usize))
        };
        let Some((p_off, p_tag_len)) = param_rel else {
            break;
        };
        let key_start = scan + p_off + p_tag_len;
        let rem_k = &body[key_start..];
        let Some(k_gt) = rem_k.find('>') else {
            break;
        };
        let key = &rem_k[..k_gt];
        let after_k = &rem_k[k_gt + 1..];
        let Some(val_slice) = strip_opt_crlf_prefix(after_k) else {
            scan = key_start + k_gt + 1;
            continue;
        };
        // Find earliest `\r?\n</parameter>` (non-greedy `.*?`)
        let mut close_found = None;
        let mut search_from = 0usize;
        while let Some(rel_end) = val_slice[search_from..].find("</parameter>") {
            let end_idx = search_from + rel_end;
            if end_idx >= 1 && val_slice.as_bytes()[end_idx - 1] == b'\n' {
                let val_end = if end_idx >= 2 && val_slice.as_bytes()[end_idx - 2] == b'\r' {
                    end_idx - 2
                } else {
                    end_idx - 1
                };
                close_found = Some((val_end, end_idx + "</parameter>".len()));
                break;
            }
            search_from = end_idx + 1;
        }
        let Some((val_end, consumed_in_val)) = close_found else {
            break;
        };
        let raw_val = &val_slice[..val_end];
        let parsed_v = pyjson::loads(raw_val).unwrap_or_else(|| Value::String(raw_val.to_string()));
        args.insert(key.to_string(), parsed_v);
        let val_base = body.len() - val_slice.len();
        scan = val_base + consumed_in_val;
    }

    Ok(ParsedToolCall {
        name,
        arguments: args,
    })
}

/// Exact port of `encoding_qwen4.parse_assistant_response_ids(token_ids, tokenizer)`.
/// Expects `token_ids` to include the prefilled `<think>` (and `</think>` when `thinking_off`).
pub fn parse_assistant_response_ids(
    token_ids: &[u32],
    tok: &Qwen4Tokenizer,
) -> Result<ParsedAssistantResponse, String> {
    let end_idx = token_ids
        .iter()
        .position(|&id| id == tok.im_end_id)
        .unwrap_or(token_ids.len());
    let ids = &token_ids[..end_idx];

    let mut reasoning = None;
    let mut start = 0usize;
    if ids.first().copied() == Some(tok.think_open_id) {
        let close_rel = ids[1..]
            .iter()
            .position(|&id| id == tok.think_close_id)
            .ok_or_else(|| "incomplete assistant block: missing </think> control ID".to_string())?;
        let close = 1 + close_rel;
        reasoning = Some(tok.decode(&ids[1..close]));
        start = close + 1;
    }

    let first_tc = ids[start..]
        .iter()
        .position(|&id| id == tok.tool_call_open_id)
        .map(|r| start + r)
        .unwrap_or(ids.len());
    let prefix = tok.decode(&ids[start..first_tc]);
    let content = if prefix.is_empty() { None } else { Some(prefix) };

    let mut tool_calls = Vec::new();
    let mut pos = first_tc;
    while pos < ids.len() {
        let close_rel = ids[pos + 1..]
            .iter()
            .position(|&id| id == tok.tool_call_close_id)
            .ok_or_else(|| "incomplete assistant block: missing </tool_call> control ID".to_string())?;
        let close = pos + 1 + close_rel;
        let inner = tok.decode(&ids[pos + 1..close]);
        tool_calls.push(parse_tool_call_inner(&inner)?);
        pos = ids[close + 1..]
            .iter()
            .position(|&id| id == tok.tool_call_open_id)
            .map(|r| close + 1 + r)
            .unwrap_or(ids.len());
    }

    Ok(ParsedAssistantResponse {
        reasoning_content: reasoning,
        content,
        tool_calls,
    })
}

/// Real-time incremental assistant token stream parser for SSE `/v1/chat/completions`.
/// Initialized knowing whether `<think>` was already closed in the prompt (`thinking_off = true`).
pub struct AssistantStreamParser<'t> {
    tok: &'t Qwen4Tokenizer,
    state: StreamState,
    utf8: Utf8StreamDecoder,
    tc_buf: Vec<u32>,
    pub saw_tool_calls: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamState {
    InThink,
    InContent,
    InToolCall,
    Finished,
}

#[derive(Default, Debug)]
pub struct StreamDelta {
    pub reasoning_delta: Option<String>,
    pub content_delta: Option<String>,
    pub completed_tool_calls: Vec<ParsedToolCall>,
}

impl<'t> AssistantStreamParser<'t> {
    pub fn new(tok: &'t Qwen4Tokenizer, thinking_off: bool) -> Self {
        Self {
            tok,
            state: if thinking_off {
                StreamState::InContent
            } else {
                StreamState::InThink
            },
            utf8: Utf8StreamDecoder::default(),
            tc_buf: Vec::new(),
            saw_tool_calls: false,
        }
    }

    pub fn push_token(&mut self, id: u32) -> StreamDelta {
        let mut out = StreamDelta::default();
        if self.state == StreamState::Finished {
            return out;
        }
        if id == self.tok.im_end_id || id == self.tok.endoftext_id {
            let tail = self.utf8.flush();
            if !tail.is_empty() {
                match self.state {
                    StreamState::InThink => out.reasoning_delta = Some(tail),
                    StreamState::InContent if !self.saw_tool_calls => out.content_delta = Some(tail),
                    _ => {}
                }
            }
            self.state = StreamState::Finished;
            return out;
        }

        match self.state {
            StreamState::InThink => {
                if id == self.tok.think_close_id {
                    let tail = self.utf8.flush();
                    if !tail.is_empty() {
                        out.reasoning_delta = Some(tail);
                    }
                    self.state = StreamState::InContent;
                } else {
                    let s = self.utf8.push_bytes(self.tok.token_bytes(id));
                    if !s.is_empty() {
                        out.reasoning_delta = Some(s);
                    }
                }
            }
            StreamState::InContent => {
                if id == self.tok.tool_call_open_id {
                    let tail = self.utf8.flush();
                    if !tail.is_empty() && !self.saw_tool_calls {
                        out.content_delta = Some(tail);
                    }
                    self.tc_buf.clear();
                    self.state = StreamState::InToolCall;
                } else if !self.saw_tool_calls {
                    // Matches parse_assistant_response_ids: text after first <tool_call> is ignored
                    let s = self.utf8.push_bytes(self.tok.token_bytes(id));
                    if !s.is_empty() {
                        out.content_delta = Some(s);
                    }
                }
            }
            StreamState::InToolCall => {
                if id == self.tok.tool_call_close_id {
                    let inner = self.tok.decode(&self.tc_buf);
                    self.tc_buf.clear();
                    if let Ok(tc) = parse_tool_call_inner(&inner) {
                        self.saw_tool_calls = true;
                        out.completed_tool_calls.push(tc);
                    }
                    self.state = StreamState::InContent;
                } else {
                    self.tc_buf.push(id);
                }
            }
            StreamState::Finished => {}
        }
        out
    }
}
