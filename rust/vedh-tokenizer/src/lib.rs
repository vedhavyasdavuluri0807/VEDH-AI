//! Byte-level BPE tokenizer compatible with VEDH-AI `vedh-bpe-v1` JSON files.

use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use vedh_core::{Result, TokenizerConfig, VedhError};

const PRETOKEN_REGEX_STR: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+";

#[derive(Debug, Deserialize)]
struct SerializedTokenizer {
    format: String,
    #[serde(default)]
    trained: bool,
    config: TokenizerConfig,
    vocab: HashMap<String, u32>,
    merges: Vec<[String; 2]>,
}

/// Reversible 256-byte to printable Unicode char mapping matching Python `bytes_to_unicode()`.
pub fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    is_direct[33..=126].fill(true);
    is_direct[161..=172].fill(true);
    is_direct[174..=255].fill(true);

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut n = 0u32;

    for (b, flag) in is_direct.iter().enumerate() {
        let ch = if *flag {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

pub struct ByteLevelBpeTokenizer {
    pub config: TokenizerConfig,
    pub trained: bool,
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pretoken_regex: Regex,
    bpe_cache: Mutex<HashMap<String, Vec<String>>>,
}

impl ByteLevelBpeTokenizer {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let payload: SerializedTokenizer = serde_json::from_str(&raw)?;
        if payload.format != "vedh-bpe-v1" {
            return Err(VedhError::Tokenizer(format!(
                "Unsupported tokenizer format: '{}'",
                payload.format
            )));
        }

        let max_id = payload.vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &payload.vocab {
            id_to_token[id as usize] = tok.clone();
        }

        let mut merge_ranks = HashMap::with_capacity(payload.merges.len());
        for (idx, [a, b]) in payload.merges.into_iter().enumerate() {
            merge_ranks.insert((a, b), idx);
        }

        let (byte_encoder, byte_decoder) = bytes_to_unicode();
        let pretoken_regex = Regex::new(PRETOKEN_REGEX_STR)
            .map_err(|e| VedhError::Tokenizer(format!("Regex compile failed: {e}")))?;

        Ok(Self {
            config: payload.config,
            trained: payload.trained,
            token_to_id: payload.vocab,
            id_to_token,
            merge_ranks,
            byte_encoder,
            byte_decoder,
            pretoken_regex,
            bpe_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.token_to_id.len()
    }

    pub fn pad_id(&self) -> u32 {
        self.token_to_id[&self.config.pad_token]
    }
    pub fn bos_id(&self) -> u32 {
        self.token_to_id[&self.config.bos_token]
    }
    pub fn eos_id(&self) -> u32 {
        self.token_to_id[&self.config.eos_token]
    }
    pub fn unk_id(&self) -> u32 {
        self.token_to_id[&self.config.unk_token]
    }

    fn merge_word(word: &[String], pair: (&str, &str), merged: &str) -> Vec<String> {
        let mut out = Vec::with_capacity(word.len());
        let mut i = 0;
        let n = word.len();
        while i < n {
            if i + 1 < n && word[i] == pair.0 && word[i + 1] == pair.1 {
                out.push(merged.to_string());
                i += 2;
            } else {
                out.push(word[i].clone());
                i += 1;
            }
        }
        out
    }

    fn bpe(&self, byte_token: &str) -> Vec<String> {
        if let Ok(cache) = self.bpe_cache.lock() {
            if let Some(hit) = cache.get(byte_token) {
                return hit.clone();
            }
        }

        let mut word: Vec<String> = byte_token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 || self.merge_ranks.is_empty() {
            if let Ok(mut cache) = self.bpe_cache.lock() {
                cache.insert(byte_token.to_string(), word.clone());
            }
            return word;
        }

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(word.len() - 1) {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((a, b)) = best_pair else {
                break;
            };
            let merged = format!("{a}{b}");
            word = Self::merge_word(&word, (&a, &b), &merged);
        }

        if let Ok(mut cache) = self.bpe_cache.lock() {
            cache.insert(byte_token.to_string(), word.clone());
        }
        word
    }

    fn split_special_segments<'a>(&self, text: &'a str) -> Vec<(&'a str, bool)> {
        let specials = self.config.special_tokens();
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut earliest: Option<(usize, &str)> = None;
            for &sp in &specials {
                if let Some(rel) = rest.find(sp) {
                    if earliest.is_none_or(|(best_rel, _)| rel < best_rel) {
                        earliest = Some((rel, sp));
                    }
                }
            }
            match earliest {
                Some((rel, sp)) => {
                    if rel > 0 {
                        out.push((&rest[..rel], false));
                    }
                    out.push((&rest[rel..rel + sp.len()], true));
                    pos += rel + sp.len();
                }
                None => {
                    out.push((rest, false));
                    break;
                }
            }
        }
        out
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id());
        }

        let unk = self.unk_id();
        for (seg, is_special) in self.split_special_segments(text) {
            if is_special {
                ids.push(*self.token_to_id.get(seg).unwrap_or(&unk));
                continue;
            }
            for mat in self.pretoken_regex.find_iter(seg) {
                let m = mat.map_err(|e| VedhError::Tokenizer(format!("Regex match error: {e}")))?;
                let mut byte_token = String::with_capacity(m.as_str().len());
                for b in m.as_str().as_bytes() {
                    byte_token.push(self.byte_encoder[*b as usize]);
                }
                for piece in self.bpe(&byte_token) {
                    ids.push(*self.token_to_id.get(&piece).unwrap_or(&unk));
                }
            }
        }

        if add_eos {
            ids.push(self.eos_id());
        }
        Ok(ids)
    }

    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let special_ids: HashSet<u32> =
            [self.pad_id(), self.bos_id(), self.eos_id(), self.unk_id()]
                .into_iter()
                .collect();

        let mut byte_buf: Vec<u8> = Vec::new();
        let mut out = String::new();

        let flush_bytes = |buf: &mut Vec<u8>, target: &mut String| {
            if !buf.is_empty() {
                target.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &tid in token_ids {
            if special_ids.contains(&tid) {
                if skip_special_tokens {
                    continue;
                }
                flush_bytes(&mut byte_buf, &mut out);
                if let Some(tok) = self.id_to_token.get(tid as usize) {
                    out.push_str(tok);
                }
                continue;
            }
            let Some(tok) = self.id_to_token.get(tid as usize) else {
                if !skip_special_tokens {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str(&self.config.unk_token);
                }
                continue;
            };
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    byte_buf.push(b);
                } else {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push(ch);
                }
            }
        }

        flush_bytes(&mut byte_buf, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_to_unicode_is_bijective_over_256_bytes() {
        let (enc, dec) = bytes_to_unicode();
        assert_eq!(dec.len(), 256);
        for b in 0..=255u8 {
            assert_eq!(dec.get(&enc[b as usize]), Some(&b));
        }
    }

    #[test]
    fn bpe_tokenizer_round_trips_unicode_and_underscores() {
        let tok_path = Path::new("../../checkpoints/production/tokenizer_4096.json");
        if !tok_path.exists() {
            return;
        }
        let tok = ByteLevelBpeTokenizer::from_json_file(tok_path).unwrap();
        assert_eq!(tok.vocab_size(), 4096);
        let samples = [
            "The sun is bright.",
            "snake_case_and_dunder__init__",
            "café naïve नमस्ते αβγ 🚀",
            "Line1\nLine2\tTabbed",
        ];
        for s in samples {
            let ids = tok.encode(s, true, true).unwrap();
            assert_eq!(ids[0], tok.bos_id());
            assert_eq!(*ids.last().unwrap(), tok.eos_id());
            assert_eq!(tok.decode(&ids, true), s);
        }
    }
}
