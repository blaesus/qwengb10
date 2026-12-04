//! `qwenfront` CLI entry point:
//! - `qwenfront serve --ckpt <ckpt-dir> [--socket /tmp/qwengb10.sock] [--listen 0.0.0.0:8000]`
//! - `qwenfront enccheck --ckpt <ckpt-dir> --cases <enccheck_cases.json>`

use qwenfront::encoding::{
    parse_assistant_response_ids, EncodeOptions, ParsedAssistantResponse, Qwen4ChatEncoder,
};
use qwenfront::engine::EngineClient;
use qwenfront::protocol::DEFAULT_SOCKET;
use qwenfront::server::{router, AppState};
use qwenfront::tokenizer::Qwen4Tokenizer;
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Deserialize)]
struct TokenizeCase {
    text: String,
    ids_plain: Vec<u32>,
    ids_special: Vec<u32>,
    decoded_plain: String,
    decoded_special: String,
}

#[derive(Deserialize)]
struct ChatCase {
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
    expected_ids: Vec<u32>,
    expected_str: String,
}

#[derive(Deserialize)]
struct ParseCase {
    token_ids: Vec<u32>,
    expected: ParsedAssistantResponse,
}

#[derive(Deserialize)]
struct EncCheckSuite {
    tokenize_cases: Vec<TokenizeCase>,
    chat_cases: Vec<ChatCase>,
    parse_cases: Vec<ParseCase>,
}

fn run_enccheck(args: &[String]) -> Result<(), String> {
    let mut ckpt = PathBuf::from("./Qwen4-35B-A3B");
    let mut cases_path = PathBuf::from("./enccheck_cases.json");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" if i + 1 < args.len() => {
                ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cases" if i + 1 < args.len() => {
                cases_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => return Err(format!("unknown enccheck arg: {other}")),
        }
    }

    let t0 = Instant::now();
    let tok = Qwen4Tokenizer::from_dir(&ckpt)?;
    println!(
        "[enccheck] Loaded Qwen4Tokenizer from {} (vocab={}) in {:.2?}",
        ckpt.display(),
        tok.vocab_size,
        t0.elapsed()
    );

    let suite_str = std::fs::read_to_string(&cases_path)
        .map_err(|e| format!("cannot read {}: {e}", cases_path.display()))?;
    let suite: EncCheckSuite =
        serde_json::from_str(&suite_str).map_err(|e| format!("invalid suite JSON: {e}"))?;

    let t_check = Instant::now();
    for (idx, tc) in suite.tokenize_cases.iter().enumerate() {
        let got_plain = tok.tokenize_segment(&tc.text, false);
        if got_plain != tc.ids_plain {
            return Err(format!(
                "tokenize_cases[{idx}] plain mismatch for {:?}:\n  got={got_plain:?}\n  exp={:?}",
                tc.text, tc.ids_plain
            ));
        }
        let got_spec = tok.tokenize_segment(&tc.text, true);
        if got_spec != tc.ids_special {
            return Err(format!(
                "tokenize_cases[{idx}] special mismatch for {:?}:\n  got={got_spec:?}\n  exp={:?}",
                tc.text, tc.ids_special
            ));
        }
        let dec_plain = tok.decode(&got_plain);
        if dec_plain != tc.decoded_plain {
            return Err(format!(
                "tokenize_cases[{idx}] decode_plain mismatch:\n  got={dec_plain:?}\n  exp={:?}",
                tc.decoded_plain
            ));
        }
        let dec_spec = tok.decode(&got_spec);
        if dec_spec != tc.decoded_special {
            return Err(format!(
                "tokenize_cases[{idx}] decode_special mismatch:\n  got={dec_spec:?}\n  exp={:?}",
                tc.decoded_special
            ));
        }
    }

    let enc = Qwen4ChatEncoder::new(&tok);
    for (idx, cc) in suite.chat_cases.iter().enumerate() {
        let opts = EncodeOptions {
            add_generation_prompt: cc.add_generation_prompt,
            enable_thinking: cc.enable_thinking,
            reasoning_effort: cc.reasoning_effort.as_deref(),
            preserve_thinking: cc.preserve_thinking,
        };
        let got_str = enc
            .render_string(&cc.messages, cc.tools.as_deref(), opts)
            .map_err(|e| format!("chat_cases[{idx}] render_string error: {e}"))?;
        if got_str != cc.expected_str {
            return Err(format!(
                "chat_cases[{idx}] rendered string mismatch:\n--- GOT ---\n{got_str}\n--- EXP ---\n{}",
                cc.expected_str
            ));
        }
        let got_ids = enc
            .render_tokens(&cc.messages, cc.tools.as_deref(), opts)
            .map_err(|e| format!("chat_cases[{idx}] render_tokens error: {e}"))?;
        if got_ids != cc.expected_ids {
            return Err(format!(
                "chat_cases[{idx}] token IDs mismatch:\n  got={got_ids:?}\n  exp={:?}",
                cc.expected_ids
            ));
        }
    }

    for (idx, pc) in suite.parse_cases.iter().enumerate() {
        let got = parse_assistant_response_ids(&pc.token_ids, &tok)
            .map_err(|e| format!("parse_cases[{idx}] error: {e}"))?;
        if got != pc.expected {
            return Err(format!(
                "parse_cases[{idx}] mismatch:\n  got={got:?}\n  exp={:?}",
                pc.expected
            ));
        }
    }

    let total = suite.tokenize_cases.len() + suite.chat_cases.len() + suite.parse_cases.len();
    println!(
        "PASSED enccheck: {}/{} cases ({} tokenize + {} chat + {} parse) matched Python reference 100% bit-exact in {:.2?}!",
        total,
        total,
        suite.tokenize_cases.len(),
        suite.chat_cases.len(),
        suite.parse_cases.len(),
        t_check.elapsed()
    );
    Ok(())
}

async fn run_serve(args: &[String]) -> Result<(), String> {
    let mut ckpt = PathBuf::from("./Qwen4-35B-A3B");
    let mut socket = PathBuf::from(DEFAULT_SOCKET);
    let mut listen = "0.0.0.0:8000".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" if i + 1 < args.len() => {
                ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--socket" if i + 1 < args.len() => {
                socket = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--listen" if i + 1 < args.len() => {
                listen = args[i + 1].clone();
                i += 2;
            }
            other => return Err(format!("unknown serve arg: {other}")),
        }
    }

    let t0 = Instant::now();
    let tok = Arc::new(Qwen4Tokenizer::from_dir(&ckpt)?);
    eprintln!(
        "[qwenfront] Loaded tokenizer from {} ({} vocab) in {:.2?}",
        ckpt.display(),
        tok.vocab_size,
        t0.elapsed()
    );

    let engine = EngineClient::start(socket);
    let _ = engine.wait_connected(Duration::from_secs(2)).await;

    let app = router(AppState { tok, engine });
    let listener = tokio::net::TcpListener::bind(&listen)
        .await
        .map_err(|e| format!("cannot bind {listen}: {e}"))?;
    eprintln!("[qwenfront] Listening on http://{listen}");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| format!("server error: {e}"))
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: qwenfront <serve|enccheck> [options]");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "enccheck" => run_enccheck(&args[2..]),
        "serve" => run_serve(&args[2..]).await,
        other => Err(format!("unknown subcommand '{other}' (expected 'serve' or 'enccheck')")),
    };
    if let Err(e) = res {
        eprintln!("[qwenfront FATAL] {e}");
        std::process::exit(1);
    }
}
