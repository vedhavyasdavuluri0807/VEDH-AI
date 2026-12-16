"""Generate a synthetic corpus on disk and measure the release engine."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

root = Path(__file__).resolve().parents[1]
engine = root / "target/release" / ("vedh-data.exe" if os.name == "nt" else "vedh-data")
count = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "fixture.jsonl"
    with src.open("wb") as f:
        for i in range(count):
            f.write(json.dumps({"text": f"Synthetic record {i} " +
                "A CPU reads a stream of records and checks each document. " * 5}).encode() + b"\n")
    start = time.perf_counter()
    result = subprocess.run([engine, src, "--out", Path(tmp) / "out", "--license", "synthetic",
        "--source", "benchmark", "--attribution", "VEDH", "--memory-mb", "128", "--workers", "2"],
        env=dict(os.environ, VEDH_PYTHON=sys.executable), check=True, capture_output=True)
    elapsed = time.perf_counter() - start
    stats = json.loads(result.stdout)
    assert stats["retained_documents"] == count
    print(json.dumps(dict(stats, wall_seconds=elapsed, docs_per_second=count/elapsed,
        source_bytes=src.stat().st_size, launcher=result.stderr.decode().strip())))
