# CUDA synthetic measurements

All cases use the unchanged 7.55M model on RTX 3050. Four timed updates after warmup. Values are brief smoke measurements and vary between runs.

|Context|Batch|Precision|Accumulation|Checkpointing|Tokens/s|Peak reserved MiB|Process peak RAM MiB|
|---:|---:|---|---:|---|---:|---:|---:|
|128|1|fp32|1|False|6634|188|1234.4|
|128|1|fp16|1|False|5096|192|1516.4|
|128|1|bf16|1|False|5256|192|1741.4|
|256|2|fp16|1|False|15163|264|1769.8|
|512|4|fp16|1|False|29240|854|1774.3|
|512|8|fp16|1|False|24671|1600|1784.4|
|512|16|fp16|1|False|25513|3068|1794.6|
|512|4|fp16|2|False|30620|878|1795.1|
|512|4|fp16|1|True|21929|342|1795.1|

All rows had finite loss and gradients. No OOM occurred. CPU information and available system memory queries through CIM were denied. CUDA total memory was 6441926656 bytes. The current training process RAM peak is measured independently of available system RAM.

Runtime parity used freshly generated trusted random weights. FP32 max error 1.073e-6, KV-cache 9.537e-7, decision logits 7.451e-8. INT8 cosine 0.999869. Greedy 16 tokens and four tokenizer cases matched exactly. INT4 export and existing Rust INT4 tests passed. A full Python/INT4 upgrade comparison is pending because Candle was not upgraded.
