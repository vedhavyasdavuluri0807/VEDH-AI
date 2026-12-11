# Run VEDH-AI Phase 1 automated pytest suite and end-to-end CLI smoke test
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

Write-Host "=== Running pytest suite ==="
& $py -m pytest -v

Write-Host "=== Running CLI smoke test ==="
& $py main.py info --config configs/smoke_test.json
& $py main.py train-tokenizer --config configs/smoke_test.json --dataset data/examples/corpus.txt --output checkpoints/smoke_tokenizer.json
& $py main.py train-language --config configs/smoke_test.json --dataset data/examples/corpus.txt --tokenizer checkpoints/smoke_tokenizer.json --output checkpoints/smoke_lang.pt
& $py main.py train-decision --config configs/smoke_test.json --tokenizer checkpoints/smoke_tokenizer.json --checkpoint checkpoints/smoke_lang.pt --output checkpoints/smoke_decision.pt
& $py main.py generate --config configs/smoke_test.json --tokenizer checkpoints/smoke_tokenizer.json --checkpoint checkpoints/smoke_decision.pt --prompt "VEDH-AI" --max-new-tokens 20
& $py main.py simulate --config configs/smoke_test.json --tokenizer checkpoints/smoke_tokenizer.json --checkpoint checkpoints/smoke_decision.pt --memory-db logs/smoke_cli_memory.sqlite
& $py main.py evaluate --config configs/smoke_test.json --tokenizer checkpoints/smoke_tokenizer.json --checkpoint checkpoints/smoke_decision.pt --dataset data/examples/corpus.txt

