//! Byte-level BPE (GPT-2 style) as stored in a GGUF file: `tokenizer.ggml.tokens`, `.merges`, `.token_type`, with
//! the pre-tokenisers of the model families this crate supports (Qwen2/Qwen3 and SmolLM/GPT-2), written by hand from
//! their regular expressions so no regex engine is needed. Integer work only: the same everywhere.

use std::collections::HashMap;

use crate::gguf::Gguf;
use crate::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pre {
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    Qwen2,
    /// Digits split one by one, then GPT-2's `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    SmolLm,
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    /// Control and user-defined tokens matched literally in the text, longest first.
    specials: Vec<(String, u32)>,
    pre: Pre,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn byte_map() -> [char; 256] {
    let mut m = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        m[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    m
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, Error> {
        let model = g.s("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(Error::Unsupported(format!("tokenizer model {model} (byte-level BPE only)")));
        }
        let pre = match g.s("tokenizer.ggml.pre").unwrap_or("default") {
            "qwen2" => Pre::Qwen2,
            "smollm" | "gpt-2" | "default" => Pre::SmolLm,
            other => return Err(Error::Unsupported(format!("pre-tokeniser {other}"))),
        };
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| Error::Format("no tokens".into()))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_default();
        let mut ranks = HashMap::new();
        for (i, m) in g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()).ok_or_else(|| Error::Format("no merges".into()))?.iter().enumerate() {
            let s = m.as_str().unwrap_or("");
            if let Some((a, b)) = s.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), i as u32);
            }
        }
        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, &t)| t == 3 || t == 4)
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .filter(|(s, _)| !s.is_empty())
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let byte_to_char = byte_map();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer { tokens, ids, ranks, specials, pre, byte_to_char, char_to_byte })
    }

    pub fn id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    /// Encodes text, recognising special tokens (`<|im_start|>` ...) written literally.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The earliest special token (longest at a tie).
            let mut best: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.map_or(true, |(bp, bs, _)| p < bp || (p == bp && s.len() > bs.len())) {
                        best = Some((p, s, *id));
                    }
                }
            }
            match best {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    rest = "";
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = text.chars().collect();
        for (a, b) in pieces(&chars, self.pre) {
            let piece: String = chars[a..b].iter().collect();
            self.bpe(&piece, out);
        }
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = piece.bytes().map(|b| self.byte_to_char[b as usize].to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
        for s in syms {
            match self.ids.get(&s) {
                Some(&id) => out.push(id),
                None => {
                    // Not in the vocabulary: fall back to single bytes (every byte is a token in byte-level BPE).
                    for c in s.chars() {
                        if let Some(&id) = self.ids.get(&c.to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// The bytes a token stands for (special tokens give their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.specials.iter().any(|(_, i)| *i == id) {
            return t.as_bytes().to_vec();
        }
        t.chars().map(|c| self.char_to_byte.get(&c).copied().unwrap_or(b'?')).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            b.extend(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

fn is_l(c: char) -> bool {
    c.is_alphabetic()
}
fn is_n(c: char) -> bool {
    c.is_numeric()
}
fn is_s(c: char) -> bool {
    c.is_whitespace()
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Length of a contraction (`'s`, `'re`, ...) at `i`, or 0.
fn contraction(c: &[char], i: usize, ignore_case: bool) -> usize {
    if c[i] != '\'' || i + 1 >= c.len() {
        return 0;
    }
    let low = |k: usize| if ignore_case { c[k].to_ascii_lowercase() } else { c[k] };
    let a = low(i + 1);
    if matches!(a, 's' | 't' | 'm' | 'd') {
        return 2;
    }
    if i + 2 < c.len() {
        let b = low(i + 2);
        if (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') {
            return 3;
        }
    }
    0
}

fn run(c: &[char], mut i: usize, f: impl Fn(char) -> bool) -> usize {
    while i < c.len() && f(c[i]) {
        i += 1;
    }
    i
}

/// The `\s*[\r\n]+ | \s+(?!\S) | \s+` tail shared by both pre-tokenisers (the first only for Qwen2). Returns the end.
fn whitespace(c: &[char], i: usize, with_newline_rule: bool) -> usize {
    let j = run(c, i, is_s);
    if with_newline_rule {
        if let Some(last_nl) = (i..j).rev().find(|&k| is_nl(c[k])) {
            return last_nl + 1;
        }
    }
    if j == c.len() || j - i == 1 {
        j
    } else {
        j - 1
    }
}

/// Splits text into pre-tokens (start, end) in chars.
pub fn pieces(c: &[char], pre: Pre) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    match pre {
        Pre::Qwen2 => {
            let mut i = 0;
            while i < c.len() {
                let e = qwen2_one(c, i);
                v.push((i, e));
                i = e;
            }
        }
        Pre::SmolLm => {
            // Digits first, each alone; then GPT-2 on the stretches between.
            let mut i = 0;
            while i < c.len() {
                if is_n(c[i]) {
                    v.push((i, i + 1));
                    i += 1;
                    continue;
                }
                let end = run(c, i, |ch| !is_n(ch));
                let seg = &c[..end];
                let mut k = i;
                while k < end {
                    let e = gpt2_one(seg, k);
                    v.push((k, e));
                    k = e;
                }
                i = end;
            }
        }
    }
    v
}

fn qwen2_one(c: &[char], i: usize) -> usize {
    let n = contraction(c, i, true);
    if n > 0 {
        return i + n;
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    let ch = c[i];
    if !is_nl(ch) && !is_l(ch) && !is_n(ch) && i + 1 < c.len() && is_l(c[i + 1]) {
        return run(c, i + 1, is_l);
    }
    if is_l(ch) {
        return run(c, i, is_l);
    }
    // \p{N}
    if is_n(ch) {
        return i + 1;
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    let punct = |x: char| !is_s(x) && !is_l(x) && !is_n(x);
    let k = if ch == ' ' { i + 1 } else { i };
    if k < c.len() && punct(c[k]) {
        let e = run(c, k, punct);
        return run(c, e, is_nl);
    }
    if is_s(ch) {
        return whitespace(c, i, true);
    }
    i + 1
}

fn gpt2_one(c: &[char], i: usize) -> usize {
    let n = contraction(c, i, false);
    if n > 0 {
        return i + n;
    }
    let ch = c[i];
    let k = if ch == ' ' { i + 1 } else { i };
    if k < c.len() {
        if is_l(c[k]) {
            return run(c, k, is_l);
        }
        if is_n(c[k]) {
            return run(c, k, is_n);
        }
        let punct = |x: char| !is_s(x) && !is_l(x) && !is_n(x);
        if punct(c[k]) {
            return run(c, k, punct);
        }
    }
    if is_s(ch) {
        return whitespace(c, i, false);
    }
    i + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str, p: Pre) -> Vec<String> {
        let c: Vec<char> = s.chars().collect();
        pieces(&c, p).into_iter().map(|(a, b)| c[a..b].iter().collect()).collect()
    }

    #[test]
    fn qwen2_pieces() {
        assert_eq!(split("Hello world, it's 42!\n\n  ok  ", Pre::Qwen2), [
            "Hello", " world", ",", " it", "'s", " ", "4", "2", "!\n\n", " ", " ok", "  "
        ]);
        assert_eq!(split("a  b\n c", Pre::Qwen2), ["a", " ", " b", "\n", " c"]);
    }

    #[test]
    fn smollm_pieces() {
        assert_eq!(split("Hello world, it's 42!\n\n  ok", Pre::SmolLm), [
            "Hello", " world", ",", " it", "'s", " ", "4", "2", "!", "\n\n ", " ok"
        ]);
    }
}
