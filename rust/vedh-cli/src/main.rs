//! VEDH-AI offline Rust inference, quantization, parity, and benchmark CLI.

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;
use vedh_core::{
    current_process_rss_mb, peak_process_rss_mb, Result, RuntimeLimits, VedhConfig, VedhError,
};
use vedh_inference::{GenerationConfig, KvCache, ScratchBuffers, VedhInferenceModel};
use vedh_quant::QuantFormat;
use vedh_tokenizer::ByteLevelBpeTokenizer;

#[derive(Parser)]
#[command(
    name = "vedh-cli",
    version,
    about = "VEDH-AI Rust inference & quantization runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect exported VEDH Safetensors or quantized model metadata and memory footprint.
    Info {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        max_context: Option<usize>,
        #[arg(long)]
        max_memory_mb: Option<usize>,
    },
    /// Tokenize text using the Rust vedh-bpe-v1 tokenizer.
    Tokenize {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        text: String,
        #[arg(long, default_value_t = false)]
        add_bos: bool,
        #[arg(long, default_value_t = false)]
        add_eos: bool,
    },
    /// Run offline autoregressive generation with KV caching and reusable buffers.
    Generate {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        max_context: Option<usize>,
        #[arg(long)]
        max_memory_mb: Option<usize>,
    },
    /// Predict a decision action from goal, observation, and context.
    Decide {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        goal: String,
        #[arg(long)]
        observation: String,
        #[arg(long, default_value = "")]
        context: String,
        #[arg(long)]
        available: Option<String>,
        #[arg(long, default_value_t = 0)]
        step: usize,
        #[arg(long, default_value_t = 12)]
        max_steps: usize,
        #[arg(long)]
        max_context: Option<usize>,
        #[arg(long)]
        max_memory_mb: Option<usize>,
    },
    /// Quantize an exported F32 Safetensors model directory (default: INT8 .vedhq; optional: INT4 .vedhq4).
    Quantize {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, default_value = "int8")]
        format: String,
    },
    /// Verify Rust tokenizer, Candle F32, KV-cache, decision head, and quantized parity against Python.
    VerifyParity {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        fixture: PathBuf,
        #[arg(long)]
        quant_dir: Option<PathBuf>,
    },
    /// Benchmark model load time, RSS memory, TTFT, tokens/sec, and quantization degradation.
    Benchmark {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        quant_dir: Option<PathBuf>,
        #[arg(long)]
        quant4_dir: Option<PathBuf>,
        #[arg(long, default_value = "The sun is")]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        tokens: usize,
        #[arg(long, default_value_t = 5)]
        runs: usize,
        #[arg(long)]
        val_bin: Option<PathBuf>,
        #[arg(long, default_value_t = 10240)]
        val_tokens: usize,
    },
}

#[derive(Debug, Deserialize)]
struct ParityFixture {
    tokenizer_cases: Vec<TokCase>,
    forward_parity: ForwardParity,
    decision_parity: DecisionParity,
}

#[derive(Debug, Deserialize)]
struct TokCase {
    text: String,
    ids_bos: Vec<u32>,
    decoded: String,
}

#[derive(Debug, Deserialize)]
struct ForwardParity {
    input_ids: Vec<u32>,
    last_token_logits: Vec<f32>,
    greedy_16_tokens: Vec<u32>,
    greedy_16_text: String,
}

#[derive(Debug, Deserialize)]
struct DecisionParity {
    input_ids: Vec<u32>,
    unmasked_logits: Vec<f32>,
}

fn build_limits(
    dir: &Path,
    max_context: Option<usize>,
    max_memory_mb: Option<usize>,
) -> Result<Option<RuntimeLimits>> {
    if max_context.is_none() && max_memory_mb.is_none() {
        return Ok(None);
    }
    let cfg = VedhConfig::from_json_file(dir.join("config.json"))?;
    Ok(Some(RuntimeLimits {
        max_context_length: max_context.unwrap_or(cfg.model.context_length),
        max_memory_mb,
    }))
}

fn load_any_model(dir: &Path, limits: Option<RuntimeLimits>) -> Result<VedhInferenceModel> {
    if dir.join("model.vedhq").exists() || dir.join("model.vedhq4").exists() {
        VedhInferenceModel::from_quantized_dir(dir, limits)
    } else {
        VedhInferenceModel::from_safetensors(dir, limits)
    }
}

fn model_file_size(dir: &Path) -> usize {
    for name in ["model.safetensors", "model.vedhq", "model.vedhq4"] {
        let p = dir.join(name);
        if p.exists() {
            return std::fs::metadata(p).map(|m| m.len() as usize).unwrap_or(0);
        }
    }
    0
}

#[derive(Debug, Serialize)]
struct DiffMetrics {
    max_abs_diff: f32,
    mean_abs_diff: f32,
    cosine_similarity: f64,
    argmax_match: bool,
    ref_argmax: usize,
    test_argmax: usize,
}

fn compare_logits(reference: &[f32], test: &[f32]) -> DiffMetrics {
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut norm_t = 0.0f64;
    for (&r, &t) in reference.iter().zip(test.iter()) {
        let d = (r - t).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        dot += (r as f64) * (t as f64);
        norm_r += (r as f64) * (r as f64);
        norm_t += (t as f64) * (t as f64);
    }
    let cos = if norm_r > 0.0 && norm_t > 0.0 {
        dot / (norm_r.sqrt() * norm_t.sqrt())
    } else {
        0.0
    };
    let ref_argmax = reference
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let test_argmax = test
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);

    DiffMetrics {
        max_abs_diff: max_abs,
        mean_abs_diff: (sum_abs / reference.len().max(1) as f64) as f32,
        cosine_similarity: (cos * 1_000_000.0).round() / 1_000_000.0,
        argmax_match: ref_argmax == test_argmax,
        ref_argmax,
        test_argmax,
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info {
            model_dir,
            max_context,
            max_memory_mb,
        } => {
            let limits = build_limits(&model_dir, max_context, max_memory_mb)?;
            let model = load_any_model(&model_dir, limits)?;
            let kv = KvCache::new(
                model.config.model.num_layers,
                model.effective_ctx,
                model.config.model.embed_dim,
            );
            let scratch = ScratchBuffers::new(&model.config, model.effective_ctx);
            let runtime_footprint_bytes =
                model.weight_bytes() + kv.memory_bytes() + scratch.memory_bytes();
            let payload = serde_json::json!({
                "model_name": model.config.model_name,
                "precision": format!("{:?}", model.precision),
                "vocab_size": model.config.model.vocab_size,
                "embed_dim": model.config.model.embed_dim,
                "num_layers": model.config.model.num_layers,
                "num_heads": model.config.model.num_heads,
                "effective_ctx": model.effective_ctx,
                "file_bytes": model_file_size(&model_dir),
                "in_memory_weight_bytes": model.weight_bytes(),
                "kv_cache_bytes": kv.memory_bytes(),
                "scratch_buffer_bytes": scratch.memory_bytes(),
                "runtime_footprint_bytes": runtime_footprint_bytes,
                "process_rss_mb": (current_process_rss_mb() * 100.0).round() / 100.0,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        }
        Commands::Tokenize {
            tokenizer,
            text,
            add_bos,
            add_eos,
        } => {
            let tok = ByteLevelBpeTokenizer::from_json_file(tokenizer)?;
            let ids = tok.encode(&text, add_bos, add_eos)?;
            let decoded = tok.decode(&ids, true);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ids": ids,
                    "token_count": ids.len(),
                    "decoded": decoded,
                }))?
            );
        }
        Commands::Generate {
            model_dir,
            tokenizer,
            prompt,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed,
            max_context,
            max_memory_mb,
        } => {
            let tok = ByteLevelBpeTokenizer::from_json_file(tokenizer)?;
            let limits = build_limits(&model_dir, max_context, max_memory_mb)?;
            let model = load_any_model(&model_dir, limits)?;
            let out = model.generate(
                &tok,
                &prompt,
                &GenerationConfig {
                    max_new_tokens,
                    temperature,
                    top_k,
                    top_p,
                    seed,
                },
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "precision": format!("{:?}", model.precision),
                    "prompt": out.prompt,
                    "generated_text": out.generated_text,
                    "full_text": out.full_text,
                    "generated_token_ids": out.generated_token_ids,
                    "stopped_on_eos": out.stopped_on_eos,
                    "ttft_ms": (out.ttft_ms * 100.0).round() / 100.0,
                    "total_ms": (out.total_ms * 100.0).round() / 100.0,
                    "decode_tokens_per_sec": (out.decode_tokens_per_sec * 100.0).round() / 100.0,
                    "process_rss_mb": (current_process_rss_mb() * 100.0).round() / 100.0,
                }))?
            );
        }
        Commands::Decide {
            model_dir,
            tokenizer,
            goal,
            observation,
            context,
            available,
            step,
            max_steps,
            max_context,
            max_memory_mb,
        } => {
            let tok = ByteLevelBpeTokenizer::from_json_file(tokenizer)?;
            let limits = build_limits(&model_dir, max_context, max_memory_mb)?;
            let model = load_any_model(&model_dir, limits)?;
            let mut prompt = format!(
                "[GOAL] {}\n[OBS] {}\n[STEP] {}/{}",
                goal.trim(),
                observation.trim(),
                step,
                max_steps
            );
            if !context.trim().is_empty() {
                prompt.push_str(&format!("\n[CTX] {}", context.trim()));
            }
            let ids = tok.encode(&prompt, true, false)?;
            let avail_vec: Option<Vec<String>> = available.map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect()
            });
            let pred = model.forward_decision(&ids, avail_vec.as_deref(), step, max_steps)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "action": pred.action,
                    "action_index": pred.action_index,
                    "confidence": pred.confidence,
                    "probabilities": pred.probabilities,
                }))?
            );
        }
        Commands::Quantize {
            model_dir,
            output_dir,
            format,
        } => {
            let fmt = match format.to_lowercase().as_str() {
                "int8" | "i8" => QuantFormat::Int8,
                "int4" | "i4" => QuantFormat::Int4,
                other => {
                    return Err(Box::new(VedhError::Quant(format!(
                        "Unknown format '{other}'"
                    ))))
                }
            };
            let t0 = Instant::now();
            let f32_model = VedhInferenceModel::from_safetensors(&model_dir, None)?;
            let (q_model, bytes) = f32_model.quantize_and_save(fmt, &output_dir)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "format": format!("{:?}", fmt),
                    "source_bytes": model_file_size(&model_dir),
                    "quantized_bytes": bytes,
                    "in_memory_weight_bytes": q_model.weight_bytes(),
                    "compression_ratio": ((model_file_size(&model_dir) as f64 / bytes as f64) * 100.0).round() / 100.0,
                    "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
                    "output_dir": output_dir,
                }))?
            );
        }
        Commands::VerifyParity {
            model_dir,
            tokenizer,
            fixture,
            quant_dir,
        } => {
            let fix: ParityFixture = serde_json::from_str(&std::fs::read_to_string(&fixture)?)?;
            let tok = ByteLevelBpeTokenizer::from_json_file(tokenizer)?;
            let mut tok_matches = 0usize;
            for case in &fix.tokenizer_cases {
                let ids = tok.encode(&case.text, true, false)?;
                let dec = tok.decode(&ids, true);
                if ids == case.ids_bos && dec == case.decoded {
                    tok_matches += 1;
                } else {
                    return Err(Box::new(VedhError::Tokenizer(format!(
                        "Tokenizer parity mismatch for '{}': rust={ids:?} vs python={:?}",
                        case.text, case.ids_bos
                    ))));
                }
            }

            let model = VedhInferenceModel::from_safetensors(&model_dir, None)?;
            let candle_logits = model.forward_candle_f32(&fix.forward_parity.input_ids)?;
            let candle_vs_py =
                compare_logits(&fix.forward_parity.last_token_logits, &candle_logits);

            let mut kv = KvCache::new(
                model.config.model.num_layers,
                model.effective_ctx,
                model.config.model.embed_dim,
            );
            let mut buf = ScratchBuffers::new(&model.config, model.effective_ctx);
            model.forward_last_logits_kv(&fix.forward_parity.input_ids, &mut kv, &mut buf)?;
            let kv_vs_py = compare_logits(&fix.forward_parity.last_token_logits, &buf.logits);

            let greedy_out = model.generate(
                &tok,
                "The sun is",
                &GenerationConfig {
                    max_new_tokens: 16,
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 42,
                },
            )?;

            let dec_pred = model.forward_decision(&fix.decision_parity.input_ids, None, 0, 10)?;
            let decision_vs_py =
                compare_logits(&fix.decision_parity.unmasked_logits, &dec_pred.logits);

            let quant_vs_py = if let Some(qdir) = quant_dir {
                let qmodel = load_any_model(&qdir, None)?;
                let mut qkv = KvCache::new(
                    qmodel.config.model.num_layers,
                    qmodel.effective_ctx,
                    qmodel.config.model.embed_dim,
                );
                let mut qbuf = ScratchBuffers::new(&qmodel.config, qmodel.effective_ctx);
                qmodel.forward_last_logits_kv(
                    &fix.forward_parity.input_ids,
                    &mut qkv,
                    &mut qbuf,
                )?;
                Some(compare_logits(
                    &fix.forward_parity.last_token_logits,
                    &qbuf.logits,
                ))
            } else {
                None
            };

            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "tokenizer_cases_matched": format!("{tok_matches}/{}", fix.tokenizer_cases.len()),
                    "candle_f32_vs_python": candle_vs_py,
                    "kv_cache_f32_vs_python": kv_vs_py,
                    "greedy_16_tokens_exact_match": greedy_out.generated_token_ids == fix.forward_parity.greedy_16_tokens,
                    "greedy_16_text_exact_match": greedy_out.generated_text == fix.forward_parity.greedy_16_text,
                    "decision_f32_vs_python": decision_vs_py,
                    "quantized_vs_python": quant_vs_py,
                }))?
            );
        }
        Commands::Benchmark {
            model_dir,
            tokenizer,
            quant_dir,
            quant4_dir,
            prompt,
            tokens,
            runs,
            val_bin,
            val_tokens,
        } => {
            let tok = ByteLevelBpeTokenizer::from_json_file(tokenizer)?;
            let gen_cfg = GenerationConfig {
                max_new_tokens: tokens,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 42,
            };

            let eval_val_ids: Option<Vec<u32>> = if let Some(vb) = val_bin {
                use std::io::Read;
                let max_bytes = (val_tokens + 1).saturating_mul(2) as u64;
                let file = std::fs::File::open(&vb)?;
                let mut buf = Vec::new();
                file.take(max_bytes).read_to_end(&mut buf)?;
                let ids: Vec<u32> = buf
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(val_tokens + 1)
                    .map(|c| u16::from_le_bytes(*c) as u32)
                    .collect();
                Some(ids)
            } else {
                None
            };

            let bench_one = |dir: &Path,
                             ref_logits: Option<&[f32]>|
             -> Result<(serde_json::Value, Vec<f32>)> {
                let t_load = Instant::now();
                let model = load_any_model(dir, None)?;
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

                // Warmup + timed runs
                let _ = model.generate(&tok, &prompt, &gen_cfg)?;
                let mut ttfts = Vec::with_capacity(runs);
                let mut tpss = Vec::with_capacity(runs);
                let mut sample_text = String::new();
                for _ in 0..runs {
                    let out = model.generate(&tok, &prompt, &gen_cfg)?;
                    ttfts.push(out.ttft_ms);
                    tpss.push(out.decode_tokens_per_sec);
                    sample_text = out.generated_text;
                }

                let prompt_ids = tok.encode(&prompt, true, false)?;
                let mut kv = KvCache::new(
                    model.config.model.num_layers,
                    model.effective_ctx,
                    model.config.model.embed_dim,
                );
                let mut buf = ScratchBuffers::new(&model.config, model.effective_ctx);
                model.forward_last_logits_kv(&prompt_ids, &mut kv, &mut buf)?;
                let logits_out = buf.logits.clone();

                let mut val_loss_opt: Option<f64> = None;
                let mut val_ppl_opt: Option<f64> = None;
                let mut val_count_opt: Option<usize> = None;
                if let Some(ref vids) = eval_val_ids {
                    let mut nll_sum = 0.0f64;
                    let mut count = 0usize;
                    let chunk_sz = model.effective_ctx.min(256);
                    let mut start = 0usize;
                    while start + 1 < vids.len() {
                        let end = (start + chunk_sz + 1).min(vids.len());
                        let seq = &vids[start..end];
                        kv.clear();
                        for pos in 0..(seq.len() - 1) {
                            model.forward_hidden_step(seq[pos], pos, &mut kv, &mut buf)?;
                            match &model.lm_head {
                                Some(head) => head.matvec_into(&buf.normed, &mut buf.logits),
                                None => model
                                    .token_embedding
                                    .matvec_into(&buf.normed, &mut buf.logits),
                            }
                            let target = seq[pos + 1] as usize;
                            let max_l =
                                buf.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                            let sum_exp: f64 =
                                buf.logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
                            let log_prob = ((buf.logits[target] as f64) - max_l) - sum_exp.ln();
                            nll_sum -= log_prob;
                            count += 1;
                        }
                        start += chunk_sz;
                    }
                    if count > 0 {
                        let mean_loss = nll_sum / count as f64;
                        val_loss_opt = Some((mean_loss * 1_000_000.0).round() / 1_000_000.0);
                        val_ppl_opt = Some((mean_loss.min(20.0).exp() * 100.0).round() / 100.0);
                        val_count_opt = Some(count);
                    }
                }

                let drift = ref_logits.map(|r| compare_logits(r, &logits_out));
                let mean_ttft = ttfts.iter().sum::<f64>() / runs as f64;
                let mean_tps = tpss.iter().sum::<f64>() / runs as f64;
                let runtime_footprint_bytes =
                    model.weight_bytes() + kv.memory_bytes() + buf.memory_bytes();

                let entry = serde_json::json!({
                    "precision": format!("{:?}", model.precision),
                    "file_bytes": model_file_size(dir),
                    "in_memory_weight_bytes": model.weight_bytes(),
                    "runtime_footprint_bytes": runtime_footprint_bytes,
                    "load_time_ms": (load_ms * 100.0).round() / 100.0,
                    "mean_ttft_ms": (mean_ttft * 100.0).round() / 100.0,
                    "mean_decode_tokens_per_sec": (mean_tps * 100.0).round() / 100.0,
                    "current_rss_mb": (current_process_rss_mb() * 100.0).round() / 100.0,
                    "peak_rss_mb": (peak_process_rss_mb() * 100.0).round() / 100.0,
                    "val_tokens_evaluated": val_count_opt,
                    "val_loss": val_loss_opt,
                    "val_perplexity": val_ppl_opt,
                    "quantization_vs_f32": drift,
                    "greedy_preview": sample_text,
                });
                Ok((entry, logits_out))
            };

            let (f32_entry, f32_logits) = bench_one(&model_dir, None)?;
            let mut results = vec![f32_entry];
            if let Some(q8) = quant_dir {
                let (e8, _) = bench_one(&q8, Some(&f32_logits))?;
                results.push(e8);
            }
            if let Some(q4) = quant4_dir {
                let (e4, _) = bench_one(&q4, Some(&f32_logits))?;
                results.push(e4);
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({ "benchmarks": results }))?
            );
        }
    }
    Ok(())
}
