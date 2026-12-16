# Preparing VEDH data on Windows

Run from the checkout in PowerShell. The existing Python 3.12 environment, Rust and cached crates are sufficient for the offline synthetic run. The engine embeds its standard-library Python adapter and starts a Rust worker. Set VEDH_PYTHON to a trusted interpreter. No GPU, Python packages or network are needed for ingestion.

```powershell
Set-Location C:\Users\davul\VEDH-AI
$env:VEDH_PYTHON = (Resolve-Path .venv\Scripts\python.exe).Path
cargo build --locked --offline --release -p vedh-data
$demo = Join-Path $env:TEMP ("vedh-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $demo | Out-Null
$src = Join-Path $demo 'demo.jsonl'
1..1200 | ForEach-Object { @{text="Synthetic article $_ about learning words.";id=$_} | ConvertTo-Json -Compress } | Set-Content -Encoding utf8 $src
$out = Join-Path $demo 'prepared'
$opts = @($src,'--out',$out,'--source','synthetic-demo','--license','synthetic-only','--attribution','VEDH','--workers','2','--memory-mb','128','--min-chars','10','--max-chars','100000','--seed','42')
& .\target\release\vedh-data.exe @opts
Get-Content (Join-Path $out 'manifest.json')
& $env:VEDH_PYTHON scripts\benchmark_data.py 500000
```

For a recovery exercise, use a fresh demo directory and add `--stop-after 512` to the first engine invocation. Exit 75 means a batch was saved. Repeat the command without that flag. For approved local files replace the first argument with one or more paths and supply accurate rights information for the entire invocation. Combine all overlapping sources under a single compatible provenance policy before splitting. Never use the collection directory for output.

## Data contract

- UTF-8 TXT and Markdown use blank-line paragraphs. JSON supports an array or one record. JSONL accepts strings or objects with text or content. CSV uses headers and supports quoted multiline fields. Other fields remain metadata. BZ2 streams are decoded according to the inner extension. A bare .bz2 defaults to XML.
- Use current-revision MediaWiki exports. Expat skips non-articles and redirects and rejects DTDs. Page title, namespace, page and revision IDs and timestamp are retained when supplied. Multiple historical revisions in a page are not supported. Rust removes common links, tags, comments, templates and references. Complex nesting and full MediaWiki rendering remain out of scope.
- NFC normalization and whitespace folding precede content SHA-256. Rayon processes one ordered batch at a time with up to 512 records. The default quality rule requires 10–100000 characters, at least 10% alphabetic content and no NUL. Individual malformed JSONL lines and overlong paragraphs are counted. Broken XML, invalid JSON framing, corrupt compressed streams and oversized CSV/JSON records fail the run.
- SQLite enforces uniqueness across all input files. First occurrence wins. Only unique hashes contribute to output. The first 32 bits of SHA-256 over UTF-8 seed:hex_digest determine the bucket, matching training.prepare_dataset. Boundaries are 0.90 and 0.95. These are probabilities. Small sets may have empty splits. Check counts before encoding. Near-duplicates and different revisions can still cross splits.
- SQLite commits the cursor, counters and staged document bodies together. Resume replays the source to that boundary, including BZ2 decompression. Source order, fingerprints and processing settings must match. Workers can change. Use immutable sources, one writer and a dedicated private output directory. A crash before final publication can leave partial split files. The next run streams rows from SQLite again, writing JSONL incrementally, replacing each completed file and publishing manifest.json last. Completed runs validate split checksums and retain any binary metadata. Use a new directory for changed inputs.
- The v1 manifest includes paths, counts, SHA-256, provenance, license, statistics and references to assignments in each split JSONL. Each row includes source_id (zero-based index into source_files), record (one-based), split, metadata, text and sha256. This avoids an unbounded in-memory assignment array. Paths are absolute.
- The existing verify_prepared_dataset helper builds sets of hashes in RAM. Reserve it for small checks. The processor itself uses a disk-backed index. Train the custom BPE on training text only. Use write_binary_splits_from_manifest and MemoryMappedTokenDataset for binary conversion and training. The integration test below demonstrates those calls without saving model weights.

## Verification

```powershell
cargo build --locked --offline -p vedh-data
cargo fmt --all --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace
cargo build --offline --locked --release --workspace
& $env:VEDH_PYTHON -m pytest -q
& $env:VEDH_PYTHON -m pytest -qs tests/test_vedh_data.py::test_recovery_and_training
& $env:VEDH_PYTHON scripts/check_repository.py
```

On 16 December 2026 (`vedh-data` Milestone 3 verification), all dataset unit/integration tests in `tests/test_vedh_data.py` passed (`test_formats`, `test_corruption` x5 malformed/DTD/BZ2 cases, `test_recovery_and_training` covering `--stop-after 510` exit 75 resume parity, worker count invariance, split hash isolation, BPE training, `.bin` memmap loading, and CPU training loss verification, plus `test_limits_and_integrity`), and `scripts/benchmark_data.py 100000` measured `20,174.8 docs/s` (`4.96 s` wall time, `worker_peak_mib = 6.09`, `adapter_peak_mib = 31.51`, `launcher_peak_mib = 4.29`). See [dependency audit](DEPENDENCY_AUDIT.md) for resolved CVEs and remaining upstream gate items.

## Wikipedia readiness update

Official source https://dumps.wikimedia.org/simplewiki/20260301/ lists simplewiki-20260301-pages-articles.xml.bz2 at 328.8 MB. Its official SHA1 is 9c97bad1a3c0862e21b94f3d355a8e700d837c45 in simplewiki-20260301-sha1sums.txt. No dump was downloaded. Verify with Get-FileHash -Algorithm SHA1 before ingestion and preserve the local SHA256 manifest. Nested templates and tables now have balanced removal. This remains a conservative cleaner, not a MediaWiki renderer. Current-revision dumps only.
