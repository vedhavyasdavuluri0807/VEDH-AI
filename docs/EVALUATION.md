# Held-out evaluation protocol

Reserve evaluation content before corpus and tokenizer preparation. Never train BPE on validation/test text. Keep prompt IDs, expected results, tokenizer SHA-256, model SHA-256 and generation settings with each report.

| Area | Metric | Fixed example |
|---|---|---|
| English completion | blind grammaticality review | The sun rises in the |
| Coherence | complete sentence fraction | A child planted a seed. The next day |
| Repetition | repeated 3-gram fraction over generated tokens | Describe a quiet garden. |
| Facts | normalized exact match | What is the capital of France? |
| Arithmetic | normalized exact match | What is 3 + 4? |
| Instructions | format compliance | Reply with only the word blue. |
| Decisions | held-out action accuracy | Existing HELD_OUT_SCENARIOS |
| Language | mean token-weighted NLL and exp(NLL) | validation split |

These prompts are a small diagnostic suite, not a broad capability benchmark. Use identical prompts, maximum new tokens and seeds across checkpoints. Report raw completions. A synthetic random-weight runtime fixture verified numerical parity but is not a meaningful pilot evaluation. No trusted pilot checkpoint baseline was established in this turn. The existing training.language_eval suite remains available for approved trusted checkpoints.

Tokenizer controls should compare 4096, 8192 and 16384 on the same training-only corpus, seed and token budget, recording vocabulary size actually reached, SHA-256, compression and held-out token counts. 8192/16384 experiments are proposals requiring approval because model embedding sizes change. No baseline vocabulary was changed.
