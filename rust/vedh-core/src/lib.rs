//! Core configuration, action vocabulary, runtime limits, and error types for VEDH-AI.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Unified error type across the VEDH Rust runtime.
#[derive(Debug, Error)]
pub enum VedhError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid configuration: {0}")]
    Config(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    #[error("Tensor/backend error: {0}")]
    Tensor(String),
    #[error("Quantization error: {0}")]
    Quant(String),
    #[error("Runtime limit exceeded: {0}")]
    LimitExceeded(String),
}

pub type Result<T> = std::result::Result<T, VedhError>;

pub const DEFAULT_INFERENCE_PRECISION: &str = "int8";

pub const DEFAULT_ACTIONS: [&str; 7] = [
    "OBSERVE", "ANALYZE", "PLAN", "RESPOND", "ASK", "WAIT", "STOP",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub context_length: usize,
    pub ffn_dim: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f32,
    #[serde(default = "default_activation")]
    pub activation: String,
    #[serde(default = "default_true")]
    pub tie_weights: bool,
    #[serde(default)]
    pub bias: bool,
}

fn default_dropout() -> f32 {
    0.1
}
fn default_activation() -> String {
    "gelu".to_string()
}
fn default_true() -> bool {
    true
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size <= 4 {
            return Err(VedhError::Config(format!(
                "vocab_size must be > 4, got {}",
                self.vocab_size
            )));
        }
        if self.embed_dim == 0 || self.num_layers == 0 || self.num_heads == 0 {
            return Err(VedhError::Config(
                "embed_dim, num_layers, and num_heads must be positive".to_string(),
            ));
        }
        if !self.embed_dim.is_multiple_of(self.num_heads) {
            return Err(VedhError::Config(format!(
                "embed_dim ({}) must be divisible by num_heads ({})",
                self.embed_dim, self.num_heads
            )));
        }
        if self.context_length == 0 || self.ffn_dim == 0 {
            return Err(VedhError::Config(
                "context_length and ffn_dim must be positive".to_string(),
            ));
        }
        if self.activation.to_lowercase() != "gelu" {
            return Err(VedhError::Config(format!(
                "Only 'gelu' activation is currently supported in Rust inference, got '{}'",
                self.activation
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerConfig {
    pub vocab_size: usize,
    #[serde(default = "default_pad")]
    pub pad_token: String,
    #[serde(default = "default_bos")]
    pub bos_token: String,
    #[serde(default = "default_eos")]
    pub eos_token: String,
    #[serde(default = "default_unk")]
    pub unk_token: String,
    #[serde(default = "default_min_freq")]
    pub min_frequency: usize,
}

fn default_pad() -> String {
    "<|pad|>".to_string()
}
fn default_bos() -> String {
    "<|bos|>".to_string()
}
fn default_eos() -> String {
    "<|eos|>".to_string()
}
fn default_unk() -> String {
    "<|unk|>".to_string()
}
fn default_min_freq() -> usize {
    2
}

impl TokenizerConfig {
    pub fn special_tokens(&self) -> [&str; 4] {
        [
            &self.pad_token,
            &self.bos_token,
            &self.eos_token,
            &self.unk_token,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionConfig {
    #[serde(default = "default_actions")]
    pub actions: Vec<String>,
    #[serde(default = "default_hidden")]
    pub hidden_dim: usize,
    #[serde(default = "default_max_steps")]
    pub max_steps_per_episode: usize,
}

fn default_actions() -> Vec<String> {
    DEFAULT_ACTIONS.iter().map(|s| (*s).to_string()).collect()
}
fn default_hidden() -> usize {
    256
}
fn default_max_steps() -> usize {
    12
}

impl Default for DecisionConfig {
    fn default() -> Self {
        Self {
            actions: default_actions(),
            hidden_dim: 256,
            max_steps_per_episode: 12,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VedhConfig {
    #[serde(default = "default_model_name")]
    pub model_name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub model: ModelConfig,
    pub tokenizer: TokenizerConfig,
    #[serde(default)]
    pub decision: DecisionConfig,
}

fn default_model_name() -> String {
    "VEDH-7.5M".to_string()
}
fn default_version() -> String {
    "0.3.0".to_string()
}
fn default_seed() -> u64 {
    42
}

impl VedhConfig {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        if self.model.vocab_size != self.tokenizer.vocab_size {
            return Err(VedhError::Config(format!(
                "model.vocab_size ({}) != tokenizer.vocab_size ({})",
                self.model.vocab_size, self.tokenizer.vocab_size
            )));
        }
        if self.decision.actions.len() < 2 {
            return Err(VedhError::Config(
                "decision.actions must have at least 2 actions".to_string(),
            ));
        }
        Ok(())
    }
}

/// Configurable inference memory and context limits for resource-constrained hardware.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeLimits {
    pub max_context_length: usize,
    pub max_memory_mb: Option<usize>,
}

impl RuntimeLimits {
    pub fn from_model(model: &ModelConfig) -> Self {
        Self {
            max_context_length: model.context_length,
            max_memory_mb: None,
        }
    }

    pub fn estimate_kv_bytes(model: &ModelConfig, effective_ctx: usize) -> usize {
        model.num_layers * 2 * effective_ctx * model.embed_dim * std::mem::size_of::<f32>()
    }

    pub fn validate_against(&self, model: &ModelConfig) -> Result<usize> {
        if self.max_context_length == 0 {
            return Err(VedhError::LimitExceeded(
                "max_context_length must be >= 1".to_string(),
            ));
        }
        let effective_ctx = self.max_context_length.min(model.context_length);
        if let Some(limit_mb) = self.max_memory_mb {
            let estimated_kv_bytes = Self::estimate_kv_bytes(model, effective_ctx);
            let limit_bytes = limit_mb.saturating_mul(1024 * 1024);
            if estimated_kv_bytes > limit_bytes {
                let estimated_kv_mb = (estimated_kv_bytes as f64) / (1024.0 * 1024.0);
                return Err(VedhError::LimitExceeded(format!(
                    "KV cache estimate ({estimated_kv_mb:.2} MB) exceeds max_memory_mb ({limit_mb} MB)"
                )));
            }
        }
        Ok(effective_ctx)
    }

    /// Enforce both context bounds and full runtime memory budget (weights + KV cache + scratch).
    pub fn validate_with_footprint(
        &self,
        model: &ModelConfig,
        weight_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<usize> {
        let effective_ctx = self.validate_against(model)?;
        if let Some(limit_mb) = self.max_memory_mb {
            let kv_bytes = Self::estimate_kv_bytes(model, effective_ctx);
            let total_bytes = weight_bytes
                .saturating_add(kv_bytes)
                .saturating_add(scratch_bytes);
            let limit_bytes = limit_mb.saturating_mul(1024 * 1024);
            if total_bytes > limit_bytes {
                let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);
                let w_mb = (weight_bytes as f64) / (1024.0 * 1024.0);
                let kv_mb = (kv_bytes as f64) / (1024.0 * 1024.0);
                return Err(VedhError::LimitExceeded(format!(
                    "Runtime footprint {total_mb:.2} MB (weights {w_mb:.2} MB + KV {kv_mb:.2} MB + scratch) exceeds max_memory_mb ({limit_mb} MB)"
                )));
            }
        }
        Ok(effective_ctx)
    }
}

/// Build an action validity mask aligned with `actions`, mirroring Python `build_action_mask`.
pub fn build_action_mask(
    actions: &[String],
    available_actions: Option<&[String]>,
    step: usize,
    max_steps: usize,
) -> Result<Vec<bool>> {
    if step >= max_steps && actions.iter().any(|a| a == "STOP") {
        return Ok(actions.iter().map(|a| a == "STOP").collect());
    }
    match available_actions {
        None | Some([]) => Ok(vec![true; actions.len()]),
        Some(allowed) => {
            let mask: Vec<bool> = actions.iter().map(|a| allowed.contains(a)).collect();
            if !mask.iter().any(|&v| v) {
                return Err(VedhError::Config(format!(
                    "None of available_actions {allowed:?} match action vocabulary {actions:?}"
                )));
            }
            Ok(mask)
        }
    }
}

/// Query current and peak process RSS memory in MiB (Windows Win32 PSAPI).
pub fn process_memory_mb() -> (f64, f64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut pmc as *mut ProcessMemoryCounters,
                pmc.cb,
            )
        };
        if ok != 0 {
            let cur = (pmc.working_set_size as f64) / (1024.0 * 1024.0);
            let peak = (pmc.peak_working_set_size as f64) / (1024.0 * 1024.0);
            return (cur, peak);
        }
    }
    (0.0, 0.0)
}

pub fn current_process_rss_mb() -> f64 {
    process_memory_mb().0
}

pub fn peak_process_rss_mb() -> f64 {
    process_memory_mb().1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_mask_enforces_allowed_and_stop_at_max_steps() {
        let actions: Vec<String> = DEFAULT_ACTIONS.iter().map(|s| (*s).to_string()).collect();
        let allowed = vec!["OBSERVE".to_string(), "WAIT".to_string()];
        let mask = build_action_mask(&actions, Some(&allowed), 0, 10).unwrap();
        assert_eq!(mask, vec![true, false, false, false, false, true, false]);

        let stop_mask = build_action_mask(&actions, Some(&allowed), 10, 10).unwrap();
        assert_eq!(
            stop_mask,
            vec![false, false, false, false, false, false, true]
        );
    }

    #[test]
    fn runtime_limits_reject_excess_memory() {
        let m = ModelConfig {
            vocab_size: 4096,
            embed_dim: 256,
            num_layers: 8,
            num_heads: 8,
            context_length: 512,
            ffn_dim: 1024,
            dropout: 0.1,
            activation: "gelu".to_string(),
            tie_weights: true,
            bias: false,
        };
        let ok_limits = RuntimeLimits {
            max_context_length: 256,
            max_memory_mb: Some(64),
        };
        assert_eq!(ok_limits.validate_against(&m).unwrap(), 256);

        let tight_limits = RuntimeLimits {
            max_context_length: 512,
            max_memory_mb: Some(4),
        };
        assert!(tight_limits.validate_against(&m).is_err());

        // 30 MB weights + 8 MB KV cache exceeds 32 MB, whereas 8 MB INT8 weights + 8 MB KV fits
        let mb32 = RuntimeLimits {
            max_context_length: 512,
            max_memory_mb: Some(32),
        };
        assert!(mb32
            .validate_with_footprint(&m, 30 * 1024 * 1024, 64 * 1024)
            .is_err());
        assert_eq!(
            mb32.validate_with_footprint(&m, 8 * 1024 * 1024, 64 * 1024)
                .unwrap(),
            512
        );
    }
}
