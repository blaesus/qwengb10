//! Exact hand-written pre-tokenizer for `Qwen4Tokenizer.pat_str`:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)
//! |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! |\p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//! |\s*[\r\n]+
//! |\s+(?!\S)
//! |\s+
//! ```
//!
//! Uses Unicode character-class tables extracted directly from `tiktoken._core_bpe`.

use super::unicode_tables::CLASS_RANGES;
use std::sync::OnceLock;

pub const L: u8 = 1;
pub const M: u8 = 2;
pub const N: u8 = 4;
pub const WS: u8 = 8;

fn class_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = vec![0u8; 0x110000];
        for &(a, b, f) in CLASS_RANGES {
            for cp in a..=b {
                t[cp as usize] = f;
            }
        }
        t
    })
}

#[inline]
pub fn class_of(c: char) -> u8 {
    class_table()[c as usize]
}

#[inline]
fn char_at(s: &str, pos: usize) -> char {
    s[pos..].chars().next().unwrap()
}

#[inline]
fn run_any(s: &str, mut pos: usize, mask: u8) -> usize {
    let b = s.as_bytes();
    while pos < b.len() {
        let x = b[pos];
        if x < 0x80 {
            if class_of(x as char) & mask == 0 {
                break;
            }
            pos += 1;
        } else {
            let c = char_at(s, pos);
            if class_of(c) & mask == 0 {
                break;
            }
            pos += c.len_utf8();
        }
    }
    pos
}

#[inline]
fn run_none(s: &str, mut pos: usize, forbid: u8) -> usize {
    let b = s.as_bytes();
    while pos < b.len() {
        let x = b[pos];
        if x < 0x80 {
            if class_of(x as char) & forbid != 0 {
                break;
            }
            pos += 1;
        } else {
            let c = char_at(s, pos);
            if class_of(c) & forbid != 0 {
                break;
            }
            pos += c.len_utf8();
        }
    }
    pos
}

/// Match `Qwen4Tokenizer.pat_str` starting at `pos` (leftmost-first across the 7 alternatives).
fn match_at(s: &str, pos: usize) -> usize {
    let b = s.as_bytes();
    let c0 = char_at(s, pos);
    let f0 = class_of(c0);
    let p1 = pos + c0.len_utf8();

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if b[pos] == b'\'' && p1 < b.len() {
        let b1 = b[p1].to_ascii_lowercase();
        match b1 {
            b's' | b't' | b'm' | b'd' => return p1 + 1,
            b'r' if p1 + 1 < b.len() && b[p1 + 1].to_ascii_lowercase() == b'e' => return p1 + 2,
            b'v' if p1 + 1 < b.len() && b[p1 + 1].to_ascii_lowercase() == b'e' => return p1 + 2,
            b'l' if p1 + 1 < b.len() && b[p1 + 1].to_ascii_lowercase() == b'l' => return p1 + 2,
            _ => {}
        }
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if f0 & (L | M) != 0 {
        return run_any(s, pos, L | M);
    }
    if c0 != '\r' && c0 != '\n' && (f0 & (L | N)) == 0 && p1 < b.len() {
        let c1 = char_at(s, p1);
        if class_of(c1) & (L | M) != 0 {
            return run_any(s, p1, L | M);
        }
    }

    // 3. \p{N}
    if f0 & N != 0 {
        return p1;
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    let forbid = WS | L | M | N;
    let sym_start = if (f0 & forbid) == 0 {
        Some(pos)
    } else if c0 == ' ' && p1 < b.len() && (class_of(char_at(s, p1)) & forbid) == 0 {
        Some(p1)
    } else {
        None
    };
    if let Some(st) = sym_start {
        let mut e = run_none(s, st, forbid);
        while e < b.len() && (b[e] == b'\r' || b[e] == b'\n') {
            e += 1;
        }
        return e;
    }

    // 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
    if f0 & WS != 0 {
        let j = run_any(s, pos, WS);
        if let Some(k) = b[pos..j].iter().rposition(|&x| x == b'\r' || x == b'\n') {
            return pos + k + 1;
        }
        if j == b.len() {
            return j;
        }
        let mut last = j - 1;
        while !s.is_char_boundary(last) {
            last -= 1;
        }
        if last > pos {
            return last;
        }
        return j;
    }

    p1
}

pub fn pretokenize<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    let mut pos = 0usize;
    while pos < s.len() {
        let end = match_at(s, pos);
        emit(&s[pos..end]);
        pos = end;
    }
}
