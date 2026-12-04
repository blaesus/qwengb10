//! Exact `Qwen4Tokenizer` implementation loading `tiktoken.model` + `tokenizer_config.json`.
//! Implements exact `tiktoken` `byte_pair_merge`, `tokenize_segment(text, allow_special)`,
//! lossless `decode(&[u32])`, and streaming UTF-8 byte-buffer decoding.

mod pretok;
mod unicode_tables;

pub use pretok::pretokenize;

use base64::Engine;
use serde_json::Value;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(buf) ^ ((rest.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(FX_SEED);
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuild>;

/// Byte trie for leftmost-longest special-token matching when `allow_special = true`.
struct SpecialTrie {
    nodes: Vec<(Vec<(u8, u32)>, Option<u32>)>,
    first: [bool; 256],
}

impl SpecialTrie {
    fn new() -> Self {
        Self {
            nodes: vec![(Vec::new(), None)],
            first: [false; 256],
        }
    }

    fn insert(&mut self, s: &[u8], id: u32) {
        if s.is_empty() {
            return;
        }
        self.first[s[0] as usize] = true;
        let mut n = 0usize;
        for &b in s {
            let next = match self.nodes[n].0.binary_search_by_key(&b, |&(k, _)| k) {
                Ok(i) => self.nodes[n].0[i].1 as usize,
                Err(i) => {
                    let new_idx = self.nodes.len();
                    self.nodes.push((Vec::new(), None));
                    self.nodes[n].0.insert(i, (b, new_idx as u32));
                    new_idx
                }
            };
            n = next;
        }
        self.nodes[n].1 = Some(id);
    }

    fn longest_at(&self, b: &[u8], pos: usize) -> Option<(usize, u32)> {
        let mut n = 0usize;
        let mut best = None;
        let mut i = pos;
        while i < b.len() {
            match self.nodes[n].0.binary_search_by_key(&b[i], |&(k, _)| k) {
                Ok(j) => n = self.nodes[n].0[j].1 as usize,
                Err(_) => break,
            }
            i += 1;
            if let Some(id) = self.nodes[n].1 {
                best = Some((i, id));
            }
        }
        best
    }

    fn split<'a>(&self, s: &'a str, mut emit: impl FnMut(Result<u32, &'a str>)) {
        let b = s.as_bytes();
        let (mut i, mut last) = (0usize, 0usize);
        while i < b.len() {
            if self.first[b[i] as usize] {
                if let Some((end, id)) = self.longest_at(b, i) {
                    if i > last {
                        emit(Err(&s[last..i]));
                    }
                    emit(Ok(id));
                    i = end;
                    last = end;
                    continue;
                }
            }
            i += 1;
        }
        if last < b.len() {
            emit(Err(&s[last..]));
        }
    }
}

pub struct Qwen4Tokenizer {
    ranks: FxHashMap<Box<[u8]>, u32>,
    id_bytes: Vec<Box<[u8]>>,
    special_trie: SpecialTrie,
    special_map: HashMap<String, u32>,
    pub vocab_size: usize,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub endoftext_id: u32,
    pub think_open_id: u32,
    pub think_close_id: u32,
    pub tool_call_open_id: u32,
    pub tool_call_close_id: u32,
    pub vision_start_id: u32,
    pub vision_end_id: u32,
    pub image_pad_id: u32,
    pub video_pad_id: u32,
}

const NUM_RESERVED_SPECIAL: usize = 276;

impl Qwen4Tokenizer {
    pub fn from_dir(ckpt_dir: &Path) -> Result<Self, String> {
        let tiktoken_path = ckpt_dir.join("tiktoken.model");
        let cfg_path = ckpt_dir.join("tokenizer_config.json");
        Self::from_files(&tiktoken_path, &cfg_path)
    }

    pub fn from_files(tiktoken_path: &Path, tokenizer_cfg_path: &Path) -> Result<Self, String> {
        let raw_bpe = std::fs::read_to_string(tiktoken_path)
            .map_err(|e| format!("cannot read {}: {e}", tiktoken_path.display()))?;
        let cfg_str = std::fs::read_to_string(tokenizer_cfg_path)
            .map_err(|e| format!("cannot read {}: {e}", tokenizer_cfg_path.display()))?;
        let cfg_val: Value = serde_json::from_str(&cfg_str)
            .map_err(|e| format!("invalid {}: {e}", tokenizer_cfg_path.display()))?;

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut ranks: FxHashMap<Box<[u8]>, u32> = FxHashMap::default();
        ranks.reserve(260_000);
        let mut max_base_rank = 0u32;
        let mut count_base = 0usize;

        for (line_no, line) in raw_bpe.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (tok_b64, rank_s) = line
                .split_once(' ')
                .ok_or_else(|| format!("malformed tiktoken.model line {}", line_no + 1))?;
            let bytes = b64
                .decode(tok_b64)
                .map_err(|e| format!("base64 error at line {}: {e}", line_no + 1))?;
            let rank: u32 = rank_s
                .trim()
                .parse()
                .map_err(|e| format!("rank error at line {}: {e}", line_no + 1))?;
            max_base_rank = max_base_rank.max(rank);
            ranks.insert(bytes.into_boxed_slice(), rank);
            count_base += 1;
        }
        let first_special = count_base;
        let final_vocab_size = first_special + NUM_RESERVED_SPECIAL;
        if final_vocab_size != 248320 {
            return Err(format!("unexpected Qwen4 vocabulary size: {final_vocab_size}"));
        }

        let mut id_bytes: Vec<Box<[u8]>> = vec![Box::new([]); final_vocab_size];
        for (bytes, &rank) in &ranks {
            id_bytes[rank as usize] = bytes.clone();
        }

        let mut known_specials: HashMap<usize, String> = HashMap::new();
        if let Some(atd) = cfg_val.get("added_tokens_decoder").and_then(|v| v.as_object()) {
            for (k, v) in atd {
                if let Ok(tid) = k.parse::<usize>() {
                    if let Some(content) = v.get("content").and_then(|c| c.as_str()) {
                        known_specials.insert(tid, content.to_string());
                    }
                }
            }
        }

        let mut special_trie = SpecialTrie::new();
        let mut special_map = HashMap::new();
        for tid in first_special..final_vocab_size {
            let text = known_specials
                .remove(&tid)
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            id_bytes[tid] = text.as_bytes().to_vec().into_boxed_slice();
            special_trie.insert(text.as_bytes(), tid as u32);
            special_map.insert(text, tid as u32);
        }

        let req_sp = |name: &str| -> Result<u32, String> {
            special_map
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing special token {name}"))
        };

        Ok(Self {
            ranks,
            id_bytes,
            special_trie,
            im_start_id: req_sp("<|im_start|>")?,
            im_end_id: req_sp("<|im_end|>")?,
            endoftext_id: req_sp("<|endoftext|>")?,
            think_open_id: req_sp("<think>")?,
            think_close_id: req_sp("</think>")?,
            tool_call_open_id: req_sp("<tool_call>")?,
            tool_call_close_id: req_sp("</tool_call>")?,
            vision_start_id: req_sp("<|vision_start|>")?,
            vision_end_id: req_sp("<|vision_end|>")?,
            image_pad_id: req_sp("<|image_pad|>")?,
            video_pad_id: req_sp("<|video_pad|>")?,
            special_map,
            vocab_size: final_vocab_size,
        })
    }

    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.special_map.get(token).copied()
    }

    /// Exact `tiktoken` `byte_pair_encode` on one pre-tokenized piece.
    fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.ranks.get(piece) {
            out.push(id);
            return;
        }
        if piece.len() == 1 {
            out.push(self.ranks[piece]);
            return;
        }

        let get_rank = |parts: &[(usize, u32)], idx: usize| -> u32 {
            if idx + 2 < parts.len() {
                self.ranks
                    .get(&piece[parts[idx].0..parts[idx + 2].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let r = self.ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX);
            if r < min_rank.0 {
                min_rank = (r, i);
            }
            parts.push((i, r));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            parts.remove(i + 1);
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1);
            }
            parts[i].1 = get_rank(&parts, i);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, idx);
                }
            }
        }

        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            out.push(self.ranks[slice]);
        }
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        self.tokenize_segment_into(text, allow_special, &mut out);
        out
    }

    pub fn tokenize_segment_into(&self, text: &str, allow_special: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if allow_special {
            self.special_trie.split(text, |part| match part {
                Err(gap) => pretokenize(gap, &mut |piece| self.encode_piece(piece.as_bytes(), out)),
                Ok(sp_id) => out.push(sp_id),
            });
        } else {
            pretokenize(text, &mut |piece| self.encode_piece(piece.as_bytes(), out));
        }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_bytes
            .get(id as usize)
            .map(|b| b.as_ref())
            .unwrap_or(&[])
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            buf.extend_from_slice(self.token_bytes(id));
        }
        buf
    }

    /// Matches `tiktoken.Encoding.decode(ids)` (UTF-8 lossy replacement on invalid byte sequences).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

/// Incremental UTF-8 byte decoder for SSE token streaming (holds incomplete multi-byte UTF-8 tails
/// until the remaining continuation token arrives, so emojis/CJK never split into U+FFFD!).
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap());
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        None => break, // incomplete UTF-8 sequence at end: wait for next token!
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
