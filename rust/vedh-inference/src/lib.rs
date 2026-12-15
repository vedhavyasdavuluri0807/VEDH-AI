//! VEDH decoder-only Transformer inference with KV caching, reusable buffers,
//! Candle F32 backend parity, and quantized INT8/INT4 execution.

use candle_core::{Tensor, D};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use vedh_core::{build_action_mask, Result, RuntimeLimits, VedhConfig, VedhError};
use vedh_quant::{
    write_quantized_archive, MmapQuantizedArchive, QuantFormat, QuantizedMatrixI4,
    QuantizedMatrixI8,
};
use vedh_tensor::{tensor_to_f32_vec, BackendDevice, MmapSafetensors};
use vedh_tokenizer::ByteLevelBpeTokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    F32,
    Int8,
    Int4,
}

#[derive(Debug, Clone)]
pub struct F32Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl F32Matrix {
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let cols = self.cols;
        if self.rows >= 64 {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &self.data[r * cols..(r + 1) * cols];
                *dst = dot_f32(row, x);
            });
        } else {
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &self.data[r * cols..(r + 1) * cols];
                *dst = dot_f32(row, x);
            }
        }
    }

    pub fn row_into(&self, row_idx: usize, out: &mut [f32]) {
        let start = row_idx * self.cols;
        out.copy_from_slice(&self.data[start..start + self.cols]);
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    let a4 = &a[..chunks * 4];
    let b4 = &b[..chunks * 4];
    for i in 0..chunks {
        let base = i * 4;
        s0 += a4[base] * b4[base];
        s1 += a4[base + 1] * b4[base + 1];
        s2 += a4[base + 2] * b4[base + 2];
        s3 += a4[base + 3] * b4[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[derive(Debug, Clone)]
pub enum WeightMatrix {
    F32(F32Matrix),
    I8(QuantizedMatrixI8),
    I4(QuantizedMatrixI4),
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32(m) => m.rows,
            Self::I8(m) => m.rows,
            Self::I4(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32(m) => m.cols,
            Self::I8(m) => m.cols,
            Self::I4(m) => m.cols,
        }
    }

    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::F32(m) => m.matvec_into(x, out),
            Self::I8(m) => m.matvec_into(x, out),
            Self::I4(m) => m.matvec_into(x, out),
        }
    }

    pub fn row_into(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::F32(m) => m.row_into(row, out),
            Self::I8(m) => m.dequantize_row_into(row, out),
            Self::I4(m) => m.dequantize_row_into(row, out),
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::F32(m) => m.data.len() * 4,
            Self::I8(m) => m.byte_size(),
            Self::I4(m) => m.byte_size(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNormWeights {
    pub fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let inv_std = 1.0f32 / (var + 1e-5f32).sqrt();
        for i in 0..x.len() {
            out[i] = ((x[i] - mean) * inv_std) * self.weight[i] + self.bias[i];
        }
    }
}

#[derive(Debug, Clone)]
pub struct TransformerBlockWeights {
    pub ln1: LayerNormWeights,
    pub qkv_proj: WeightMatrix,
    pub out_proj: WeightMatrix,
    pub ln2: LayerNormWeights,
    pub fc1: WeightMatrix,
    pub fc2: WeightMatrix,
}

#[derive(Debug, Clone)]
pub struct DecisionHeadWeights {
    pub norm: LayerNormWeights,
    pub fc1: WeightMatrix,
    pub fc1_bias: Vec<f32>,
    pub fc2: WeightMatrix,
    pub fc2_bias: Vec<f32>,
}

/// Pre-allocated key-value cache reused across autoregressive tokens.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub num_layers: usize,
    pub max_seq_len: usize,
    pub embed_dim: usize,
    pub current_len: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(num_layers: usize, max_seq_len: usize, embed_dim: usize) -> Self {
        let cap = max_seq_len * embed_dim;
        Self {
            num_layers,
            max_seq_len,
            embed_dim,
            current_len: 0,
            keys: (0..num_layers).map(|_| vec![0.0f32; cap]).collect(),
            values: (0..num_layers).map(|_| vec![0.0f32; cap]).collect(),
        }
    }

    pub fn clear(&mut self) {
        self.current_len = 0;
    }

    pub fn estimate_bytes(config: &VedhConfig, max_ctx: usize) -> usize {
        let d = config.model.embed_dim;
        (8 * d
            + max_ctx
            + config.model.ffn_dim
            + config.model.vocab_size
            + config.decision.hidden_dim)
            * std::mem::size_of::<f32>()
    }

    pub fn memory_bytes(&self) -> usize {
        self.num_layers * 2 * self.max_seq_len * self.embed_dim * std::mem::size_of::<f32>()
    }

    #[inline]
    fn write_kv(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let off = pos * self.embed_dim;
        self.keys[layer][off..off + self.embed_dim].copy_from_slice(k);
        self.values[layer][off..off + self.embed_dim].copy_from_slice(v);
    }

    #[inline]
    fn layer_kv(&self, layer: usize) -> (&[f32], &[f32]) {
        (&self.keys[layer], &self.values[layer])
    }
}

/// Reusable scratch buffers eliminating per-token heap allocations during decoding.
#[derive(Debug, Clone)]
pub struct ScratchBuffers {
    pub x: Vec<f32>,
    pub pos_vec: Vec<f32>,
    pub normed: Vec<f32>,
    pub qkv: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub scores: Vec<f32>,
    pub ffn_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub dec_hidden: Vec<f32>,
}

impl ScratchBuffers {
    pub fn new(config: &VedhConfig, max_ctx: usize) -> Self {
        let d = config.model.embed_dim;
        Self {
            x: vec![0.0f32; d],
            pos_vec: vec![0.0f32; d],
            normed: vec![0.0f32; d],
            qkv: vec![0.0f32; 3 * d],
            attn_out: vec![0.0f32; d],
            proj_out: vec![0.0f32; d],
            scores: vec![0.0f32; max_ctx],
            ffn_hidden: vec![0.0f32; config.model.ffn_dim],
            logits: vec![0.0f32; config.model.vocab_size],
            dec_hidden: vec![0.0f32; config.decision.hidden_dim],
        }
    }

    pub fn estimate_bytes(config: &VedhConfig, max_ctx: usize) -> usize {
        let d = config.model.embed_dim;
        (8 * d
            + max_ctx
            + config.model.ffn_dim
            + config.model.vocab_size
            + config.decision.hidden_dim)
            * std::mem::size_of::<f32>()
    }

    pub fn memory_bytes(&self) -> usize {
        (self.x.len()
            + self.pos_vec.len()
            + self.normed.len()
            + self.qkv.len()
            + self.attn_out.len()
            + self.proj_out.len()
            + self.scores.len()
            + self.ffn_hidden.len()
            + self.logits.len()
            + self.dec_hidden.len())
            * std::mem::size_of::<f32>()
    }
}

/// Fast high-precision Gaussian error function (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
#[inline]
fn erff_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * ax);
    let y = 1.0f32
        - (((((1.0614054f32 * t - 1.453152f32) * t) + 1.4214137f32) * t - 0.28449674f32) * t
            + 0.2548296f32)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5f32 * x * (1.0f32 + erff_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn softmax_in_place(slice: &mut [f32]) {
    let max_val = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in slice.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in slice.iter_mut() {
            *v *= inv;
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub prompt: String,
    pub generated_text: String,
    pub full_text: String,
    pub generated_token_ids: Vec<u32>,
    pub stopped_on_eos: bool,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tokens_per_sec: f64,
}

#[derive(Debug, Clone)]
pub struct DecisionPrediction {
    pub action: String,
    pub action_index: usize,
    pub confidence: f32,
    pub probabilities: Vec<(String, f32)>,
    pub logits: Vec<f32>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

pub struct VedhInferenceModel {
    pub config: VedhConfig,
    pub precision: PrecisionMode,
    pub effective_ctx: usize,
    pub token_embedding: WeightMatrix,
    pub position_embedding: F32Matrix,
    pub blocks: Vec<TransformerBlockWeights>,
    pub ln_f: LayerNormWeights,
    pub lm_head: Option<WeightMatrix>,
    pub decision_head: DecisionHeadWeights,
}

impl VedhInferenceModel {
    /// Load F32/F16 Safetensors using zero-copy mmap + Candle validation.
    pub fn from_safetensors(
        model_dir: impl AsRef<Path>,
        limits: Option<RuntimeLimits>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = VedhConfig::from_json_file(dir.join("config.json"))?;
        let active_limits = limits.unwrap_or_else(|| RuntimeLimits::from_model(&config.model));
        let st_path = dir.join("model.safetensors");
        let st_file_bytes = std::fs::metadata(&st_path)?.len() as usize;
        let prelim_ctx = active_limits.validate_against(&config.model)?;
        let scratch_bytes = ScratchBuffers::estimate_bytes(&config, prelim_ctx);
        let effective_ctx =
            active_limits.validate_with_footprint(&config.model, st_file_bytes, scratch_bytes)?;

        let mmap = MmapSafetensors::open(&st_path)?;
        let dev = BackendDevice::cpu();

        let load_mat = |name: &str| -> Result<WeightMatrix> {
            // Load via Candle CPU backend for verified tensor shape + dtype handling
            let t = mmap.load_candle_tensor(name, &dev)?;
            let dims = t.dims().to_vec();
            if dims.len() != 2 {
                return Err(VedhError::Tensor(format!(
                    "Expected 2D weight '{name}', got {dims:?}"
                )));
            }
            let data = tensor_to_f32_vec(&t)?;
            Ok(WeightMatrix::F32(F32Matrix {
                rows: dims[0],
                cols: dims[1],
                data,
            }))
        };

        let load_vec = |name: &str| -> Result<Vec<f32>> {
            let t = mmap.load_candle_tensor(name, &dev)?;
            tensor_to_f32_vec(&t)
        };

        let token_embedding = load_mat("token_embedding.weight")?;
        let pos_t = mmap.load_candle_tensor("position_embedding.weight", &dev)?;
        let pos_dims = pos_t.dims().to_vec();
        let position_embedding = F32Matrix {
            rows: pos_dims[0],
            cols: pos_dims[1],
            data: tensor_to_f32_vec(&pos_t)?,
        };

        let mut blocks = Vec::with_capacity(config.model.num_layers);
        for i in 0..config.model.num_layers {
            blocks.push(TransformerBlockWeights {
                ln1: LayerNormWeights {
                    weight: load_vec(&format!("blocks.{i}.ln1.weight"))?,
                    bias: load_vec(&format!("blocks.{i}.ln1.bias"))?,
                },
                qkv_proj: load_mat(&format!("blocks.{i}.attn.qkv_proj.weight"))?,
                out_proj: load_mat(&format!("blocks.{i}.attn.out_proj.weight"))?,
                ln2: LayerNormWeights {
                    weight: load_vec(&format!("blocks.{i}.ln2.weight"))?,
                    bias: load_vec(&format!("blocks.{i}.ln2.bias"))?,
                },
                fc1: load_mat(&format!("blocks.{i}.ffn.fc1.weight"))?,
                fc2: load_mat(&format!("blocks.{i}.ffn.fc2.weight"))?,
            });
        }

        let ln_f = LayerNormWeights {
            weight: load_vec("ln_f.weight")?,
            bias: load_vec("ln_f.bias")?,
        };
        let lm_head = if config.model.tie_weights {
            None
        } else {
            Some(load_mat("lm_head.weight")?)
        };

        let decision_head = DecisionHeadWeights {
            norm: LayerNormWeights {
                weight: load_vec("decision_head.norm.weight")?,
                bias: load_vec("decision_head.norm.bias")?,
            },
            fc1: load_mat("decision_head.net.0.weight")?,
            fc1_bias: load_vec("decision_head.net.0.bias")?,
            fc2: load_mat("decision_head.net.3.weight")?,
            fc2_bias: load_vec("decision_head.net.3.bias")?,
        };

        let model = Self {
            config,
            precision: PrecisionMode::F32,
            effective_ctx,
            token_embedding,
            position_embedding,
            blocks,
            ln_f,
            lm_head,
            decision_head,
        };
        active_limits.validate_with_footprint(
            &model.config.model,
            model.weight_bytes(),
            ScratchBuffers::estimate_bytes(&model.config, model.effective_ctx),
        )?;
        Ok(model)
    }

    /// Quantize all 2D weight matrices to INT8 or INT4 in memory and optionally save `.vedhq` archive.
    pub fn quantize_and_save(
        &self,
        format: QuantFormat,
        out_dir: impl AsRef<Path>,
    ) -> Result<(Self, usize)> {
        let dir = out_dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let cfg_raw = serde_json::to_string_pretty(&self.config)?;
        std::fs::write(dir.join("config.json"), cfg_raw)?;

        let mut f32_map = HashMap::new();
        let mut i8_map = HashMap::new();
        let mut i4_map = HashMap::new();

        let extract_f32 = |w: &WeightMatrix| -> Result<(usize, usize, Vec<f32>)> {
            match w {
                WeightMatrix::F32(m) => Ok((m.rows, m.cols, m.data.clone())),
                _ => Err(VedhError::Quant(
                    "Source model must be F32 to quantize".to_string(),
                )),
            }
        };

        let mut add_matrix = |name: String, w: &WeightMatrix| -> Result<WeightMatrix> {
            let (rows, cols, data) = extract_f32(w)?;
            match format {
                QuantFormat::Int8 => {
                    let q = QuantizedMatrixI8::quantize_f32(&data, rows, cols)?;
                    i8_map.insert(name, q.clone());
                    Ok(WeightMatrix::I8(q))
                }
                QuantFormat::Int4 => {
                    let q = QuantizedMatrixI4::quantize_f32(&data, rows, cols)?;
                    i4_map.insert(name, q.clone());
                    Ok(WeightMatrix::I4(q))
                }
            }
        };

        let mut add_vec = |name: String, v: &[f32]| {
            f32_map.insert(name, (vec![v.len()], v.to_vec()));
        };

        let token_embedding =
            add_matrix("token_embedding.weight".to_string(), &self.token_embedding)?;

        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (i, b) in self.blocks.iter().enumerate() {
            add_vec(format!("blocks.{i}.ln1.weight"), &b.ln1.weight);
            add_vec(format!("blocks.{i}.ln1.bias"), &b.ln1.bias);
            let qkv_proj = add_matrix(format!("blocks.{i}.attn.qkv_proj.weight"), &b.qkv_proj)?;
            let out_proj = add_matrix(format!("blocks.{i}.attn.out_proj.weight"), &b.out_proj)?;
            add_vec(format!("blocks.{i}.ln2.weight"), &b.ln2.weight);
            add_vec(format!("blocks.{i}.ln2.bias"), &b.ln2.bias);
            let fc1 = add_matrix(format!("blocks.{i}.ffn.fc1.weight"), &b.fc1)?;
            let fc2 = add_matrix(format!("blocks.{i}.ffn.fc2.weight"), &b.fc2)?;
            blocks.push(TransformerBlockWeights {
                ln1: b.ln1.clone(),
                qkv_proj,
                out_proj,
                ln2: b.ln2.clone(),
                fc1,
                fc2,
            });
        }

        add_vec("ln_f.weight".to_string(), &self.ln_f.weight);
        add_vec("ln_f.bias".to_string(), &self.ln_f.bias);
        let lm_head = match &self.lm_head {
            Some(m) => Some(add_matrix("lm_head.weight".to_string(), m)?),
            None => None,
        };

        add_vec(
            "decision_head.norm.weight".to_string(),
            &self.decision_head.norm.weight,
        );
        add_vec(
            "decision_head.norm.bias".to_string(),
            &self.decision_head.norm.bias,
        );
        let dec_fc1 = add_matrix(
            "decision_head.net.0.weight".to_string(),
            &self.decision_head.fc1,
        )?;
        add_vec(
            "decision_head.net.0.bias".to_string(),
            &self.decision_head.fc1_bias,
        );
        let dec_fc2 = add_matrix(
            "decision_head.net.3.weight".to_string(),
            &self.decision_head.fc2,
        )?;
        add_vec(
            "decision_head.net.3.bias".to_string(),
            &self.decision_head.fc2_bias,
        );

        f32_map.insert(
            "position_embedding.weight".to_string(),
            (
                vec![self.position_embedding.rows, self.position_embedding.cols],
                self.position_embedding.data.clone(),
            ),
        );

        let archive_name = match format {
            QuantFormat::Int8 => "model.vedhq",
            QuantFormat::Int4 => "model.vedhq4",
        };
        let archive_path = dir.join(archive_name);
        write_quantized_archive(&archive_path, format, &f32_map, &i8_map, &i4_map)?;
        let bytes = std::fs::metadata(&archive_path)?.len() as usize;

        let q_model = Self {
            config: self.config.clone(),
            precision: match format {
                QuantFormat::Int8 => PrecisionMode::Int8,
                QuantFormat::Int4 => PrecisionMode::Int4,
            },
            effective_ctx: self.effective_ctx,
            token_embedding,
            position_embedding: self.position_embedding.clone(),
            blocks,
            ln_f: self.ln_f.clone(),
            lm_head,
            decision_head: DecisionHeadWeights {
                norm: self.decision_head.norm.clone(),
                fc1: dec_fc1,
                fc1_bias: self.decision_head.fc1_bias.clone(),
                fc2: dec_fc2,
                fc2_bias: self.decision_head.fc2_bias.clone(),
            },
        };
        Ok((q_model, bytes))
    }

    /// Load a memory-mapped INT8 (`.vedhq`) or INT4 (`.vedhq4`) model directory.
    pub fn from_quantized_dir(
        model_dir: impl AsRef<Path>,
        limits: Option<RuntimeLimits>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = VedhConfig::from_json_file(dir.join("config.json"))?;
        let active_limits = limits.unwrap_or_else(|| RuntimeLimits::from_model(&config.model));

        let archive_path = if dir.join("model.vedhq").exists() {
            dir.join("model.vedhq")
        } else {
            dir.join("model.vedhq4")
        };
        let archive_bytes = std::fs::metadata(&archive_path)?.len() as usize;
        let prelim_ctx = active_limits.validate_against(&config.model)?;
        let scratch_bytes = ScratchBuffers::estimate_bytes(&config, prelim_ctx);
        let effective_ctx =
            active_limits.validate_with_footprint(&config.model, archive_bytes, scratch_bytes)?;

        let archive = MmapQuantizedArchive::open(archive_path)?;
        let load_q = |name: &str| -> Result<WeightMatrix> {
            match archive.format {
                QuantFormat::Int8 => Ok(WeightMatrix::I8(archive.read_i8(name)?)),
                QuantFormat::Int4 => Ok(WeightMatrix::I4(archive.read_i4(name)?)),
            }
        };

        let token_embedding = load_q("token_embedding.weight")?;
        let pos_entry = archive.entry("position_embedding.weight")?;
        let position_embedding = F32Matrix {
            rows: pos_entry.shape[0],
            cols: pos_entry.shape[1],
            data: archive.read_f32("position_embedding.weight")?,
        };

        let mut blocks = Vec::with_capacity(config.model.num_layers);
        for i in 0..config.model.num_layers {
            blocks.push(TransformerBlockWeights {
                ln1: LayerNormWeights {
                    weight: archive.read_f32(&format!("blocks.{i}.ln1.weight"))?,
                    bias: archive.read_f32(&format!("blocks.{i}.ln1.bias"))?,
                },
                qkv_proj: load_q(&format!("blocks.{i}.attn.qkv_proj.weight"))?,
                out_proj: load_q(&format!("blocks.{i}.attn.out_proj.weight"))?,
                ln2: LayerNormWeights {
                    weight: archive.read_f32(&format!("blocks.{i}.ln2.weight"))?,
                    bias: archive.read_f32(&format!("blocks.{i}.ln2.bias"))?,
                },
                fc1: load_q(&format!("blocks.{i}.ffn.fc1.weight"))?,
                fc2: load_q(&format!("blocks.{i}.ffn.fc2.weight"))?,
            });
        }

        let ln_f = LayerNormWeights {
            weight: archive.read_f32("ln_f.weight")?,
            bias: archive.read_f32("ln_f.bias")?,
        };
        let lm_head = if config.model.tie_weights {
            None
        } else {
            Some(load_q("lm_head.weight")?)
        };
        let decision_head = DecisionHeadWeights {
            norm: LayerNormWeights {
                weight: archive.read_f32("decision_head.norm.weight")?,
                bias: archive.read_f32("decision_head.norm.bias")?,
            },
            fc1: load_q("decision_head.net.0.weight")?,
            fc1_bias: archive.read_f32("decision_head.net.0.bias")?,
            fc2: load_q("decision_head.net.3.weight")?,
            fc2_bias: archive.read_f32("decision_head.net.3.bias")?,
        };

        let model = Self {
            config,
            precision: match archive.format {
                QuantFormat::Int8 => PrecisionMode::Int8,
                QuantFormat::Int4 => PrecisionMode::Int4,
            },
            effective_ctx,
            token_embedding,
            position_embedding,
            blocks,
            ln_f,
            lm_head,
            decision_head,
        };
        active_limits.validate_with_footprint(
            &model.config.model,
            model.weight_bytes(),
            ScratchBuffers::estimate_bytes(&model.config, model.effective_ctx),
        )?;
        Ok(model)
    }

    /// Reference F32 forward pass executed via Candle tensors (used for Candle parity checks).
    pub fn forward_candle_f32(&self, input_ids: &[u32]) -> Result<Vec<f32>> {
        if self.precision != PrecisionMode::F32 {
            return Err(VedhError::Tensor(
                "forward_candle_f32 requires PrecisionMode::F32".to_string(),
            ));
        }
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.effective_ctx {
            return Err(VedhError::LimitExceeded(format!(
                "Sequence length {seq_len} outside 1..={}",
                self.effective_ctx
            )));
        }

        let dev = BackendDevice::cpu();
        let d = self.config.model.embed_dim;
        let h = self.config.model.num_heads;
        let hd = self.config.model.head_dim();

        let to_tensor = |m: &WeightMatrix| -> Result<Tensor> {
            match m {
                WeightMatrix::F32(mat) => {
                    Tensor::from_slice(&mat.data, (mat.rows, mat.cols), dev.inner())
                        .map_err(|e| VedhError::Tensor(e.to_string()))
                }
                _ => unreachable!(),
            }
        };

        let tok_w = to_tensor(&self.token_embedding)?;
        let pos_w = Tensor::from_slice(
            &self.position_embedding.data,
            (self.position_embedding.rows, self.position_embedding.cols),
            dev.inner(),
        )
        .map_err(|e| VedhError::Tensor(e.to_string()))?;

        let idx_t = Tensor::from_slice(input_ids, (seq_len,), dev.inner())
            .map_err(|e| VedhError::Tensor(e.to_string()))?;
        let pos_idx: Vec<u32> = (0..seq_len as u32).collect();
        let pos_idx_t = Tensor::from_slice(&pos_idx, (seq_len,), dev.inner())
            .map_err(|e| VedhError::Tensor(e.to_string()))?;

        let mut x = tok_w
            .index_select(&idx_t, 0)
            .and_then(|te| pos_w.index_select(&pos_idx_t, 0).and_then(|pe| te + pe))
            .map_err(|e| VedhError::Tensor(e.to_string()))?;

        // Build causal mask: [1, 1, seq_len, seq_len]
        let mut mask_vals = vec![0.0f32; seq_len * seq_len];
        for r in 0..seq_len {
            for c in (r + 1)..seq_len {
                mask_vals[r * seq_len + c] = f32::NEG_INFINITY;
            }
        }
        let causal_mask = Tensor::from_slice(&mask_vals, (1, 1, seq_len, seq_len), dev.inner())
            .map_err(|e| VedhError::Tensor(e.to_string()))?;

        let layer_norm = |t: &Tensor, ln: &LayerNormWeights| -> Result<Tensor> {
            let w = Tensor::from_slice(&ln.weight, (d,), dev.inner())
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let b = Tensor::from_slice(&ln.bias, (d,), dev.inner())
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let mean = t
                .mean_keepdim(1)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let diff = t
                .broadcast_sub(&mean)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let var = diff
                .sqr()
                .and_then(|s| s.mean_keepdim(1))
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let inv = (var + 1e-5)
                .and_then(|v| v.sqrt())
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            diff.broadcast_div(&inv)
                .and_then(|n| n.broadcast_mul(&w))
                .and_then(|n| n.broadcast_add(&b))
                .map_err(|e| VedhError::Tensor(e.to_string()))
        };

        let scale = 1.0f64 / (hd as f64).sqrt();

        for blk in &self.blocks {
            let n1 = layer_norm(&x, &blk.ln1)?;
            let qkv_w = to_tensor(&blk.qkv_proj)?
                .t()
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let qkv = n1
                .matmul(&qkv_w)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let q = qkv
                .narrow(1, 0, d)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let k = qkv
                .narrow(1, d, d)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let v = qkv
                .narrow(1, 2 * d, d)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;

            let reshape_heads = |t: Tensor| -> Result<Tensor> {
                t.reshape((1, seq_len, h, hd))
                    .and_then(|r| r.transpose(1, 2))
                    .and_then(|r| r.contiguous())
                    .map_err(|e| VedhError::Tensor(e.to_string()))
            };
            let qh = reshape_heads(q)?;
            let kh = reshape_heads(k)?;
            let vh = reshape_heads(v)?;

            let kt = kh
                .transpose(2, 3)
                .and_then(|t| t.contiguous())
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let scores = (qh
                .matmul(&kt)
                .map_err(|e| VedhError::Tensor(e.to_string()))?
                * scale)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let masked = scores
                .broadcast_add(&causal_mask)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let max_m = masked
                .max_keepdim(D::Minus1)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let exp_m = masked
                .broadcast_sub(&max_m)
                .and_then(|d| d.exp())
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let sum_m = exp_m
                .sum_keepdim(D::Minus1)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let probs = exp_m
                .broadcast_div(&sum_m)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let ctx = probs
                .matmul(&vh)
                .and_then(|c| c.transpose(1, 2))
                .and_then(|c| c.contiguous())
                .and_then(|c| c.reshape((seq_len, d)))
                .map_err(|e| VedhError::Tensor(e.to_string()))?;

            let out_w = to_tensor(&blk.out_proj)?
                .t()
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let attn_res = ctx
                .matmul(&out_w)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            x = x
                .add(&attn_res)
                .map_err(|e| VedhError::Tensor(e.to_string()))?;

            let n2 = layer_norm(&x, &blk.ln2)?;
            let fc1_w = to_tensor(&blk.fc1)?
                .t()
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let fc2_w = to_tensor(&blk.fc2)?
                .t()
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            let ffn = n2
                .matmul(&fc1_w)
                .and_then(|u| u.gelu_erf())
                .and_then(|u| u.matmul(&fc2_w))
                .map_err(|e| VedhError::Tensor(e.to_string()))?;
            x = x.add(&ffn).map_err(|e| VedhError::Tensor(e.to_string()))?;
        }

        let x_final = layer_norm(&x, &self.ln_f)?;
        let last_hidden = x_final
            .narrow(0, seq_len - 1, 1)
            .map_err(|e| VedhError::Tensor(e.to_string()))?;
        let head_w = match &self.lm_head {
            Some(m) => to_tensor(m)?,
            None => tok_w,
        }
        .t()
        .map_err(|e| VedhError::Tensor(e.to_string()))?;

        let logits = last_hidden
            .matmul(&head_w)
            .map_err(|e| VedhError::Tensor(e.to_string()))?;
        tensor_to_f32_vec(&logits)
    }

    /// Zero-allocation incremental hidden-state forward step using KvCache + ScratchBuffers.
    pub fn forward_hidden_step(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        buf: &mut ScratchBuffers,
    ) -> Result<()> {
        if pos >= self.effective_ctx {
            return Err(VedhError::LimitExceeded(format!(
                "Position {pos} exceeds effective_ctx {}",
                self.effective_ctx
            )));
        }
        let d = self.config.model.embed_dim;
        let num_heads = self.config.model.num_heads;
        let head_dim = self.config.model.head_dim();
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        self.token_embedding.row_into(token_id as usize, &mut buf.x);
        self.position_embedding.row_into(pos, &mut buf.pos_vec);
        for i in 0..d {
            buf.x[i] += buf.pos_vec[i];
        }

        let valid_len = pos + 1;
        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            blk.ln1.forward_into(&buf.x, &mut buf.normed);
            blk.qkv_proj.matvec_into(&buf.normed, &mut buf.qkv);

            let (q, kv_tail) = buf.qkv.split_at(d);
            let (k_cur, v_cur) = kv_tail.split_at(d);
            kv.write_kv(layer_idx, pos, k_cur, v_cur);

            let (k_all, v_all) = kv.layer_kv(layer_idx);
            buf.attn_out.fill(0.0);

            for h in 0..num_heads {
                let h_off = h * head_dim;
                let q_h = &q[h_off..h_off + head_dim];
                let scores_h = &mut buf.scores[..valid_len];
                for (t, score) in scores_h.iter_mut().enumerate().take(valid_len) {
                    let k_off = t * d + h_off;
                    *score = dot_f32(q_h, &k_all[k_off..k_off + head_dim]) * scale;
                }
                softmax_in_place(scores_h);

                let out_h = &mut buf.attn_out[h_off..h_off + head_dim];
                for (t, &w) in scores_h.iter().enumerate() {
                    let v_off = t * d + h_off;
                    let v_t = &v_all[v_off..v_off + head_dim];
                    for j in 0..head_dim {
                        out_h[j] += w * v_t[j];
                    }
                }
            }

            blk.out_proj.matvec_into(&buf.attn_out, &mut buf.proj_out);
            for i in 0..d {
                buf.x[i] += buf.proj_out[i];
            }

            blk.ln2.forward_into(&buf.x, &mut buf.normed);
            blk.fc1.matvec_into(&buf.normed, &mut buf.ffn_hidden);
            for v in buf.ffn_hidden.iter_mut() {
                *v = gelu_exact(*v);
            }
            blk.fc2.matvec_into(&buf.ffn_hidden, &mut buf.proj_out);
            for i in 0..d {
                buf.x[i] += buf.proj_out[i];
            }
        }

        kv.current_len = valid_len;
        self.ln_f.forward_into(&buf.x, &mut buf.normed);
        Ok(())
    }

    /// Run KV-cached forward pass across a token sequence and compute logits for the final token.
    pub fn forward_last_logits_kv(
        &self,
        input_ids: &[u32],
        kv: &mut KvCache,
        buf: &mut ScratchBuffers,
    ) -> Result<()> {
        if input_ids.is_empty() || input_ids.len() > self.effective_ctx {
            return Err(VedhError::LimitExceeded(format!(
                "Sequence length {} outside 1..={}",
                input_ids.len(),
                self.effective_ctx
            )));
        }
        kv.clear();
        for (pos, &tid) in input_ids.iter().enumerate() {
            self.forward_hidden_step(tid, pos, kv, buf)?;
        }
        match &self.lm_head {
            Some(head) => head.matvec_into(&buf.normed, &mut buf.logits),
            None => self
                .token_embedding
                .matvec_into(&buf.normed, &mut buf.logits),
        }
        Ok(())
    }

    /// Predict decision action probabilities and logits matching Python `forward_decision`.
    pub fn forward_decision(
        &self,
        input_ids: &[u32],
        available_actions: Option<&[String]>,
        step: usize,
        max_steps: usize,
    ) -> Result<DecisionPrediction> {
        let mut kv = KvCache::new(
            self.config.model.num_layers,
            self.effective_ctx,
            self.config.model.embed_dim,
        );
        let mut buf = ScratchBuffers::new(&self.config, self.effective_ctx);
        kv.clear();

        let clamped_len = input_ids.len().min(self.effective_ctx);
        for (pos, &tid) in input_ids[..clamped_len].iter().enumerate() {
            self.forward_hidden_step(tid, pos, &mut kv, &mut buf)?;
        }

        // DecisionProjectionHead: LayerNorm -> Linear -> GELU -> Linear
        self.decision_head
            .norm
            .forward_into(&buf.normed, &mut buf.x);
        self.decision_head
            .fc1
            .matvec_into(&buf.x, &mut buf.dec_hidden);
        for i in 0..buf.dec_hidden.len() {
            buf.dec_hidden[i] = gelu_exact(buf.dec_hidden[i] + self.decision_head.fc1_bias[i]);
        }

        let num_actions = self.config.decision.actions.len();
        let mut raw_logits = vec![0.0f32; num_actions];
        self.decision_head
            .fc2
            .matvec_into(&buf.dec_hidden, &mut raw_logits);
        for (logit, &bias) in raw_logits
            .iter_mut()
            .zip(self.decision_head.fc2_bias.iter())
            .take(num_actions)
        {
            *logit += bias;
        }

        let mask = build_action_mask(
            &self.config.decision.actions,
            available_actions,
            step,
            max_steps,
        )?;
        let mut masked_logits = raw_logits.clone();
        for (i, &allowed) in mask.iter().enumerate() {
            if !allowed {
                masked_logits[i] = f32::NEG_INFINITY;
            }
        }
        let mut probs = masked_logits.clone();
        softmax_in_place(&mut probs);

        let (best_idx, &best_prob) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();

        let prob_pairs = self
            .config
            .decision
            .actions
            .iter()
            .cloned()
            .zip(probs)
            .collect();

        Ok(DecisionPrediction {
            action: self.config.decision.actions[best_idx].clone(),
            action_index: best_idx,
            confidence: best_prob,
            probabilities: prob_pairs,
            logits: raw_logits,
        })
    }

    pub fn generate(
        &self,
        tokenizer: &ByteLevelBpeTokenizer,
        prompt: &str,
        gen_cfg: &GenerationConfig,
    ) -> Result<GenerationOutput> {
        let t_start = std::time::Instant::now();
        let mut prompt_ids = tokenizer.encode(prompt, true, false)?;
        if prompt_ids.is_empty() {
            prompt_ids.push(tokenizer.bos_id());
        }
        if prompt_ids.len() > self.effective_ctx {
            prompt_ids = prompt_ids[prompt_ids.len() - self.effective_ctx..].to_vec();
        }

        let mut kv = KvCache::new(
            self.config.model.num_layers,
            self.effective_ctx,
            self.config.model.embed_dim,
        );
        let mut buf = ScratchBuffers::new(&self.config, self.effective_ctx);
        let mut rng = SplitMix64(gen_cfg.seed);

        // Prefill prompt into KV cache
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            self.forward_hidden_step(tid, pos, &mut kv, &mut buf)?;
        }

        let mut generated_ids = Vec::with_capacity(gen_cfg.max_new_tokens);
        let mut stopped_on_eos = false;
        let eos_id = tokenizer.eos_id();
        let mut ttft_ms = 0.0;
        let mut decode_start = std::time::Instant::now();

        for step_idx in 0..gen_cfg.max_new_tokens {
            match &self.lm_head {
                Some(head) => head.matvec_into(&buf.normed, &mut buf.logits),
                None => self
                    .token_embedding
                    .matvec_into(&buf.normed, &mut buf.logits),
            }

            let next_id = sample_from_logits(
                &mut buf.logits,
                gen_cfg.temperature,
                gen_cfg.top_k,
                gen_cfg.top_p,
                &mut rng,
            );
            if step_idx == 0 {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                decode_start = std::time::Instant::now();
            }

            if next_id == eos_id {
                stopped_on_eos = true;
                break;
            }
            generated_ids.push(next_id);

            let next_pos = kv.current_len;
            if next_pos >= self.effective_ctx {
                // Re-anchor window at effective_ctx - 1 if context limit reached
                let mut window = prompt_ids.clone();
                window.extend_from_slice(&generated_ids);
                let tail_start = window.len().saturating_sub(self.effective_ctx);
                let tail = &window[tail_start..];
                kv.clear();
                for (p, &tid) in tail.iter().enumerate() {
                    self.forward_hidden_step(tid, p, &mut kv, &mut buf)?;
                }
            } else {
                self.forward_hidden_step(next_id, next_pos, &mut kv, &mut buf)?;
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_sec = decode_start.elapsed().as_secs_f64();
        let decode_tps = if generated_ids.len() > 1 && decode_sec > 0.0 {
            (generated_ids.len() - 1) as f64 / decode_sec
        } else if !generated_ids.is_empty() && total_ms > 0.0 {
            generated_ids.len() as f64 / (total_ms / 1000.0)
        } else {
            0.0
        };

        let generated_text = tokenizer.decode(&generated_ids, true);
        let full_text = format!("{prompt}{generated_text}");

        Ok(GenerationOutput {
            prompt: prompt.to_string(),
            generated_text,
            full_text,
            generated_token_ids: generated_ids,
            stopped_on_eos,
            ttft_ms,
            total_ms,
            decode_tokens_per_sec: decode_tps,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = self.token_embedding.byte_size() + self.position_embedding.data.len() * 4;
        for b in &self.blocks {
            total +=
                (b.ln1.weight.len() + b.ln1.bias.len() + b.ln2.weight.len() + b.ln2.bias.len()) * 4;
            total += b.qkv_proj.byte_size()
                + b.out_proj.byte_size()
                + b.fc1.byte_size()
                + b.fc2.byte_size();
        }
        total += (self.ln_f.weight.len() + self.ln_f.bias.len()) * 4;
        if let Some(head) = &self.lm_head {
            total += head.byte_size();
        }
        total += (self.decision_head.norm.weight.len()
            + self.decision_head.norm.bias.len()
            + self.decision_head.fc1_bias.len()
            + self.decision_head.fc2_bias.len())
            * 4;
        total += self.decision_head.fc1.byte_size() + self.decision_head.fc2.byte_size();
        total
    }
}

fn sample_from_logits(
    logits: &mut [f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
) -> u32 {
    if temperature <= 0.0 {
        let (idx, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        return idx as u32;
    }

    let inv_t = 1.0 / temperature;
    for v in logits.iter_mut() {
        *v *= inv_t;
    }

    let mut candidates: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    if top_k > 0 && top_k < candidates.len() {
        candidates.truncate(top_k);
    }

    let max_l = candidates[0].1;
    let mut sum = 0.0f32;
    for (_, val) in candidates.iter_mut() {
        let p = (*val - max_l).exp();
        *val = p;
        sum += p;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for (_, val) in candidates.iter_mut() {
            *val *= inv;
        }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0;
        for (_, p) in &candidates {
            cum += *p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        let re_sum: f32 = candidates.iter().map(|(_, p)| *p).sum();
        if re_sum > 0.0 {
            let inv = 1.0 / re_sum;
            for (_, p) in candidates.iter_mut() {
                *p *= inv;
            }
        }
    }

    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for (idx, p) in &candidates {
        acc += *p;
        if r <= acc {
            return *idx as u32;
        }
    }
    candidates.last().map(|(i, _)| *i as u32).unwrap_or(0)
}
