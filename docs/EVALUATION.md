# Held-Out & Pilot Model Evaluation (16 December 2026)

## 1. Trusted Pilot Checkpoint Provenance

Evaluated local pilot artifacts produced during Phase 3B (`1,015,552` Simple English Wikipedia training tokens, `62` optimizer steps, `7,547,911` trainable parameters, recorded in `logs/production/language_metrics.json`):

| Artifact | Bytes | Verified SHA-256 |
| --- | ---: | --- |
| `checkpoints/production/pilot_final.pt` | `92,235,017` | `d49ef93350cbf9cc5524115315f187f49c36d3386f5a5008dc2773d08ca1d897` |
| `checkpoints/production/tokenizer_4096.json` | `239,376` | `1e53ae9f2e6d1cc4a977990ab5587f3cb1e226049ee2a67c5c0d3ee02dc18150` |
| `checkpoints/production/safetensors_f32/model.safetensors` | `30,198,668` | `2a3d66aaad21d32f077a5844ca7a56c5e913524eca37b03aa4d10399cc24661d` |
| `checkpoints/production/quant_i8/model.vedhq` | `8,070,872` | `754dcaf9e5651f01e2e13717c0659bd9e30b6baea0e64b0d8b0e4501c5127911` |
| `checkpoints/production/quant_i4/model.vedhq4` | `5,201,952` | `8cf3faf815b9a10a39f222f12de1c9fcb1e299a339a1ccc5db92ea680d5e1af3` |

## 2. Diagnostic Prompt & Perplexity Evaluation (`FP32` vs `INT8` vs `INT4`)

Settings: `max_new_tokens=32`, `temperature=0.7`, `top_k=40`, `top_p=0.9`, `seed=42`; validation perplexity evaluated on the first **10,240 identical tokens** of `data/processed/simplewiki/val.bin`:

| Metric / Category | `FP32` (`safetensors`) | `INT8` (`.vedhq`, default) | `INT4` (`.vedhq4`) |
| --- | --- | --- | --- |
| `10,240`-token Val Loss / PPL | `6.763844` / `865.96` | `6.763767` / `865.90` | `6.763395` / `865.58` |
| Logit Cosine Similarity vs Python F32 | `1.0` | `0.999998` | `0.999632` |
| Overall Distinct-1 / Repeated 3-gram Rate | `0.0417` / `0.8684` | `0.0417` / `0.8684` | `0.0469` / `0.8421` |
| English completion (`"The sun rises in the"`) | `" the the the ... in the ... .S in the and"` | Identical to FP32 (`distinct_1=0.1562`) | `" ... in the ... . In. of the"` |
| Coherence (`"A child planted a seed. The next day"`) | `" and the ... , the the and"` | `" and the ... in the the and"` | `" and the ... , and. The"` |
| Repetition (`"Describe a quiet garden."`) | `32` newlines (`max_repeat=32`) | `32` newlines (`max_repeat=32`) | `32` newlines (`max_repeat=32`) |
| Basic facts (`"What is the capital of France?"`) | `" (\n\n..."` (no answer) | `" (\n\n..."` (no answer) | `" and the..."` (no answer) |
| Elementary arithmetic (`"What is 3 + 4?"`) | `" and the ... in the ..."` (no answer) | `" and the ... in the ..."` (no answer) | `" and the ... , and the and"` (no answer) |
| Instruction (`"Reply with only the word blue."`) | `32` newlines (`max_repeat=32`) | `32` newlines (`max_repeat=32`) | `32` newlines (`max_repeat=32`) |

### Decision-Head Evaluation

- On **`pilot_final.pt`** (language-only pretraining checkpoint, `decision_trained=False`), the randomly initialized decision head predicts `"STOP"` (`conf ~0.255`) with `0/12` initial-step matches on `HELD_OUT_SCENARIOS` identically across `FP32`, `INT8`, and `INT4`, confirming numerical invariance without decision fine-tuning.
- For reference on decision head capability when trained on synthetic decision scenarios (`checkpoints/decision_frozen.pt` / `decision_joint.pt` / `decision_reduced_lr.pt`), Phase 2 measured `75.00%` held-out accuracy / `50.0%` sim success (`frozen`, `0.0000` LM loss delta) and `90.62%` / `66.67%` (`joint`).

### Honest Capability Assessment & Limitations

At `1.01M` training tokens (`813.84` full-val PPL), `pilot_final.pt` confirms pipeline convergence and Rust/Python/INT8 parity, **not** language competence: outputs exhibit strong unigram/newline repetition (`repeated_3gram_rate >= 0.84`), zero factual recall, zero arithmetic accuracy, and zero instruction compliance. Longer pretraining (`10M`/`50M` tokens) and subsequent decision tuning are required before expecting coherent text generation.
