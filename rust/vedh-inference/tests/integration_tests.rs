//! Integration tests verifying KV-cache vs Candle F32 parity, INT8/INT4 quantization,
//! decision head masking, RuntimeLimits enforcement (synthetic CI fixture + local pilot model).

use std::collections::BTreeMap;
use std::path::Path;
use vedh_core::{RuntimeLimits, VedhError};
use vedh_inference::{
    GenerationConfig, KvCache, PrecisionMode, ScratchBuffers, VedhInferenceModel,
};
use vedh_quant::QuantFormat;
use vedh_tokenizer::{bytes_to_unicode, ByteLevelBpeTokenizer};

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u64 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn write_synthetic_fixture(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let vocab_size = 260usize;
    let d = 128usize;
    let layers = 4usize;
    let heads = 4usize;
    let ctx = 64usize;
    let ffn = 512usize;
    let dec_hidden = 128usize;
    let num_actions = 7usize;

    let cfg = serde_json::json!({
        "model_name": "VEDH-SYNTH-CI",
        "version": "0.4.0",
        "seed": 42,
        "model": {
            "vocab_size": vocab_size,
            "embed_dim": d,
            "num_layers": layers,
            "num_heads": heads,
            "context_length": ctx,
            "ffn_dim": ffn,
            "dropout": 0.0,
            "activation": "gelu",
            "tie_weights": true,
            "bias": false
        },
        "tokenizer": {
            "vocab_size": vocab_size,
            "pad_token": "<|pad|>",
            "bos_token": "<|bos|>",
            "eos_token": "<|eos|>",
            "unk_token": "<|unk|>",
            "min_frequency": 2
        },
        "decision": {
            "actions": ["OBSERVE", "ANALYZE", "PLAN", "RESPOND", "ASK", "WAIT", "STOP"],
            "hidden_dim": dec_hidden,
            "max_steps_per_episode": 12
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // Synthetic vedh-bpe-v1 tokenizer (4 specials + 256 byte tokens)
    let (byte_chars, _) = bytes_to_unicode();
    let mut vocab = BTreeMap::new();
    vocab.insert("<|pad|>".to_string(), 0u32);
    vocab.insert("<|bos|>".to_string(), 1u32);
    vocab.insert("<|eos|>".to_string(), 2u32);
    vocab.insert("<|unk|>".to_string(), 3u32);
    for (b, ch) in byte_chars.iter().enumerate() {
        vocab.insert(ch.to_string(), (4 + b) as u32);
    }
    let tok_json = serde_json::json!({
        "format": "vedh-bpe-v1",
        "trained": true,
        "config": {
            "vocab_size": vocab_size,
            "pad_token": "<|pad|>",
            "bos_token": "<|bos|>",
            "eos_token": "<|eos|>",
            "unk_token": "<|unk|>",
            "min_frequency": 2
        },
        "vocab": vocab,
        "merges": []
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string(&tok_json).unwrap(),
    )
    .unwrap();

    // Build deterministic safetensors file (~3.4 MB F32)
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "token_embedding.weight".to_string(),
            vec![vocab_size, d],
            deterministic_vec(vocab_size * d, 1, 0.05),
        ),
        (
            "position_embedding.weight".to_string(),
            vec![ctx, d],
            deterministic_vec(ctx * d, 2, 0.05),
        ),
    ];
    for i in 0..layers {
        let base = (i as u64 + 1) * 100;
        tensors.push((format!("blocks.{i}.ln1.weight"), vec![d], vec![1.0; d]));
        tensors.push((format!("blocks.{i}.ln1.bias"), vec![d], vec![0.0; d]));
        tensors.push((
            format!("blocks.{i}.attn.qkv_proj.weight"),
            vec![3 * d, d],
            deterministic_vec(3 * d * d, base + 1, 0.05),
        ));
        tensors.push((
            format!("blocks.{i}.attn.out_proj.weight"),
            vec![d, d],
            deterministic_vec(d * d, base + 2, 0.05),
        ));
        tensors.push((format!("blocks.{i}.ln2.weight"), vec![d], vec![1.0; d]));
        tensors.push((format!("blocks.{i}.ln2.bias"), vec![d], vec![0.0; d]));
        tensors.push((
            format!("blocks.{i}.ffn.fc1.weight"),
            vec![ffn, d],
            deterministic_vec(ffn * d, base + 3, 0.05),
        ));
        tensors.push((
            format!("blocks.{i}.ffn.fc2.weight"),
            vec![d, ffn],
            deterministic_vec(d * ffn, base + 4, 0.05),
        ));
    }
    tensors.push(("ln_f.weight".to_string(), vec![d], vec![1.0; d]));
    tensors.push(("ln_f.bias".to_string(), vec![d], vec![0.0; d]));
    tensors.push((
        "decision_head.norm.weight".to_string(),
        vec![d],
        vec![1.0; d],
    ));
    tensors.push(("decision_head.norm.bias".to_string(), vec![d], vec![0.0; d]));
    tensors.push((
        "decision_head.net.0.weight".to_string(),
        vec![dec_hidden, d],
        deterministic_vec(dec_hidden * d, 901, 0.05),
    ));
    tensors.push((
        "decision_head.net.0.bias".to_string(),
        vec![dec_hidden],
        vec![0.0; dec_hidden],
    ));
    tensors.push((
        "decision_head.net.3.weight".to_string(),
        vec![num_actions, dec_hidden],
        deterministic_vec(num_actions * dec_hidden, 902, 0.05),
    ));
    tensors.push((
        "decision_head.net.3.bias".to_string(),
        vec![num_actions],
        vec![0.0; num_actions],
    ));

    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let byte_len = data.len() * 4;
        for v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, offset + byte_len],
            }),
        );
        offset += byte_len;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), out).unwrap();
}

#[test]
fn synthetic_ci_parity_quantization_decision_and_runtime_limits() {
    let base_dir = std::env::temp_dir().join("vedh_synthetic_ci_fixture");
    let _ = std::fs::remove_dir_all(&base_dir);
    let f32_dir = base_dir.join("f32");
    let q8_dir = base_dir.join("q8");
    let q4_dir = base_dir.join("q4");
    write_synthetic_fixture(&f32_dir);

    let tok = ByteLevelBpeTokenizer::from_json_file(f32_dir.join("tokenizer.json")).unwrap();
    let f32_model = VedhInferenceModel::from_safetensors(&f32_dir, None).unwrap();
    let ids = tok.encode("The sun is", true, false).unwrap();

    // 1. Candle F32 vs KV-Cache F32 parity
    let candle_logits = f32_model.forward_candle_f32(&ids).unwrap();
    let mut kv = KvCache::new(
        f32_model.config.model.num_layers,
        f32_model.effective_ctx,
        f32_model.config.model.embed_dim,
    );
    let mut buf = ScratchBuffers::new(&f32_model.config, f32_model.effective_ctx);
    f32_model
        .forward_last_logits_kv(&ids, &mut kv, &mut buf)
        .unwrap();

    let max_diff = candle_logits
        .iter()
        .zip(buf.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "KV-cache F32 diverged from Candle F32 by {max_diff}"
    );

    // 2. Decision head + action masking
    let allowed = vec!["OBSERVE".to_string(), "WAIT".to_string()];
    let pred = f32_model
        .forward_decision(&ids, Some(&allowed), 0, 10)
        .unwrap();
    assert!(allowed.contains(&pred.action));

    // 3. INT8 and INT4 quantization + reload + greedy generation
    let (q8_model, _) = f32_model
        .quantize_and_save(QuantFormat::Int8, &q8_dir)
        .unwrap();
    assert_eq!(q8_model.precision, PrecisionMode::Int8);
    let q8_loaded = VedhInferenceModel::from_quantized_dir(&q8_dir, None).unwrap();

    let (q4_model, _) = f32_model
        .quantize_and_save(QuantFormat::Int4, &q4_dir)
        .unwrap();
    assert_eq!(q4_model.precision, PrecisionMode::Int4);
    let q4_loaded = VedhInferenceModel::from_quantized_dir(&q4_dir, None).unwrap();

    let mut qbuf = ScratchBuffers::new(&q8_loaded.config, q8_loaded.effective_ctx);
    let mut qkv = KvCache::new(
        q8_loaded.config.model.num_layers,
        q8_loaded.effective_ctx,
        q8_loaded.config.model.embed_dim,
    );
    q8_loaded
        .forward_last_logits_kv(&ids, &mut qkv, &mut qbuf)
        .unwrap();
    let cos8: f64 = {
        let dot: f64 = buf
            .logits
            .iter()
            .zip(qbuf.logits.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let nr: f64 = buf
            .logits
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nq: f64 = qbuf
            .logits
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        dot / (nr * nq)
    };
    assert!(cos8 > 0.995, "INT8 cosine similarity too low: {cos8}");

    let gen = q8_loaded
        .generate(
            &tok,
            "The sun is",
            &GenerationConfig {
                max_new_tokens: 6,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 42,
            },
        )
        .unwrap();
    assert!(!gen.generated_token_ids.is_empty());

    let gen4 = q4_loaded
        .generate(
            &tok,
            "The sun is",
            &GenerationConfig {
                max_new_tokens: 6,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 42,
            },
        )
        .unwrap();
    assert!(!gen4.generated_token_ids.is_empty());

    // 4. RuntimeLimits context AND footprint enforcement
    // Synthetic F32 is ~3.5 MB + KV (0.25 MB @ ctx=64); INT8 is ~0.9 MB + KV (0.25 MB)
    let tight_ctx = VedhInferenceModel::from_quantized_dir(
        &q8_dir,
        Some(RuntimeLimits {
            max_context_length: 4,
            max_memory_mb: Some(8),
        }),
    )
    .unwrap();
    assert_eq!(tight_ctx.effective_ctx, 4);
    assert!(matches!(
        tight_ctx.forward_last_logits_kv(&[1, 2, 3, 4, 5], &mut qkv, &mut qbuf),
        Err(VedhError::LimitExceeded(_))
    ));

    // At max_memory_mb = 2 MB: F32 (~3.7 MB total) MUST fail LimitExceeded, while INT8 (~1.15 MB) MUST pass!
    let f32_over = VedhInferenceModel::from_safetensors(
        &f32_dir,
        Some(RuntimeLimits {
            max_context_length: 64,
            max_memory_mb: Some(2),
        }),
    );
    assert!(matches!(f32_over, Err(VedhError::LimitExceeded(_))));

    let q8_fits = VedhInferenceModel::from_quantized_dir(
        &q8_dir,
        Some(RuntimeLimits {
            max_context_length: 64,
            max_memory_mb: Some(2),
        }),
    );
    assert!(q8_fits.is_ok());

    let _ = std::fs::remove_dir_all(&base_dir);
}

#[test]
fn kv_cache_matches_candle_f32_and_int8_quantization_on_pilot_model() {
    let model_dir = Path::new("../../checkpoints/production/safetensors_f32");
    let tok_path = Path::new("../../checkpoints/production/tokenizer_4096.json");
    if !model_dir.exists() || !tok_path.exists() {
        return;
    }

    let tok = ByteLevelBpeTokenizer::from_json_file(tok_path).unwrap();
    let f32_model = VedhInferenceModel::from_safetensors(model_dir, None).unwrap();
    let ids = tok.encode("The sun is", true, false).unwrap();

    let candle_logits = f32_model.forward_candle_f32(&ids).unwrap();
    let mut kv = KvCache::new(
        f32_model.config.model.num_layers,
        f32_model.effective_ctx,
        f32_model.config.model.embed_dim,
    );
    let mut buf = ScratchBuffers::new(&f32_model.config, f32_model.effective_ctx);
    f32_model
        .forward_last_logits_kv(&ids, &mut kv, &mut buf)
        .unwrap();

    let max_diff = candle_logits
        .iter()
        .zip(buf.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "KV-cache F32 diverged from Candle F32 by {max_diff}"
    );

    // Decision head action masking
    let allowed = vec!["OBSERVE".to_string(), "WAIT".to_string()];
    let pred = f32_model
        .forward_decision(&ids, Some(&allowed), 0, 10)
        .unwrap();
    assert!(allowed.contains(&pred.action));

    // Context limit enforcement
    let limited = VedhInferenceModel::from_safetensors(
        model_dir,
        Some(RuntimeLimits {
            max_context_length: 4,
            max_memory_mb: Some(32),
        }),
    )
    .unwrap();
    assert_eq!(limited.effective_ctx, 4);
    assert!(limited.forward_candle_f32(&[1, 2, 3, 4, 5]).is_err());

    // Memory limit rejection on F32 (~28.8 MiB weights) when max_memory_mb=12
    assert!(matches!(
        VedhInferenceModel::from_safetensors(
            model_dir,
            Some(RuntimeLimits {
                max_context_length: 512,
                max_memory_mb: Some(12),
            }),
        ),
        Err(VedhError::LimitExceeded(_))
    ));

    // INT8 quantization parity & mmap load
    let q_dir = std::env::temp_dir().join("vedh_int_test_q8");
    let (q8_model, _) = f32_model
        .quantize_and_save(QuantFormat::Int8, &q_dir)
        .unwrap();
    assert_eq!(q8_model.precision, PrecisionMode::Int8);
    let q8_loaded = VedhInferenceModel::from_quantized_dir(
        &q_dir,
        Some(RuntimeLimits {
            max_context_length: 256,
            max_memory_mb: Some(16),
        }),
    )
    .unwrap();

    let mut qkv = KvCache::new(
        q8_loaded.config.model.num_layers,
        q8_loaded.effective_ctx,
        q8_loaded.config.model.embed_dim,
    );
    let mut qbuf = ScratchBuffers::new(&q8_loaded.config, q8_loaded.effective_ctx);
    q8_loaded
        .forward_last_logits_kv(&ids, &mut qkv, &mut qbuf)
        .unwrap();

    let dot: f64 = buf
        .logits
        .iter()
        .zip(qbuf.logits.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let nr: f64 = buf
        .logits
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let nq: f64 = qbuf
        .logits
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (nr * nq);
    assert!(cos > 0.995, "INT8 cosine similarity too low: {cos}");

    let gen = q8_loaded
        .generate(
            &tok,
            "The sun is",
            &GenerationConfig {
                max_new_tokens: 8,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 42,
            },
        )
        .unwrap();
    assert!(!gen.generated_token_ids.is_empty());
    let _ = std::fs::remove_dir_all(q_dir);
}
