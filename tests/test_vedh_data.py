import bz2
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from training.binary_dataset import MemoryMappedTokenDataset, write_binary_splits_from_manifest
from training.prepare_dataset import verify_prepared_dataset, PreparationConfig, _deterministic_hash_split
from vedh.config import VEDHConfig
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer

ENGINE = Path("target/debug").resolve() / ("vedh-data.exe" if os.name == "nt" else "vedh-data")


def run(out, *paths, flags=(), status=0):
    if not ENGINE.exists():
        subprocess.run(["cargo", "build", "-p", "vedh-data", "--locked"], check=True)
    proc = subprocess.run([ENGINE, *paths, "--out", out, "--license", "synthetic",
        "--source", "fixture", "--attribution", "test", *flags],
        env=dict(os.environ, VEDH_PYTHON=sys.executable), capture_output=True, timeout=90)
    assert proc.returncode == status, proc.stderr
    if not status:
        return json.loads((out / "manifest.json").read_text())


def test_formats(tmp_path):
    xml = b'<mediawiki xmlns="urn:wiki"><page><title>Test</title><ns>0</ns><revision><id>7</id><text>Useful [[page|words]] {{skip}} for articles.</text></revision></page><page><ns>1</ns></page></mediawiki>'
    files = {"a.xml": xml, "b.xml.bz2": bz2.compress(xml),
             "c.txt": "Cafe\u0301 is delicious\n\nA second paragraph\n".encode(),
             "d.md": "Café is delicious".encode(),
             "e.csv": b'text,tag\n"CSV, multiline\ncontent",abc\n',
             "f.json": b'[{"text":"JSON with [a,b]","extra":{"a":[1,2]}},"Another example"]',
             "g.jsonl": b'bad\n{"text":""}\n{"text":42}\n{"text":"123456789012"}\n'}
    paths = []
    for name, data in files.items():
        file = tmp_path / name
        file.write_bytes(data)
        paths.append(file)
    m = run(tmp_path / "out", *paths)
    stats = m["statistics"]
    assert stats["exact_duplicates_removed"] == stats["non_article"] == stats["malformed"] == 2
    assert stats["empty"] == stats["quality"] == 1
    assert stats["retained_documents"] == 6
    docs = [json.loads(line) for info in m["splits"].values()
            for line in Path(info["path"]).read_text(encoding="utf8").splitlines()]
    assert any(d["text"] == "Useful words for articles." and
               d["metadata"]["revision_id"] == "7" for d in docs)
    assert any(d["metadata"].get("tag") == "abc" for d in docs)
    assert any(d["text"] == "Café is delicious" for d in docs)


@pytest.mark.parametrize("name,data", [("bad.xml", b"<page>"), ("bad.xml.bz2", b"bad"),
    ("short.xml.bz2", bz2.compress(b"<mediawiki/>")[:-8]), ("bad.json", b'[{"text":"text"}'),
    ("dtd.xml", b'<!DOCTYPE page><page/>')])
def test_corruption(tmp_path, name, data):
    src = tmp_path / name
    src.write_bytes(data)
    run(tmp_path / "out", src, status=1)
    assert not (tmp_path / "out/manifest.json").exists()


def test_recovery_and_training(tmp_path):
    path = tmp_path / "sample.jsonl"
    out = tmp_path / "resume"
    with path.open("w") as f:
        for i in range(1600):
            print(json.dumps({"text": f"Document {i % 1200} teaches a small model about words."}), file=f)
    run(out, path, flags=["--stop-after", "510"], status=75)
    resumed = run(out, path, flags=["--workers", "3"])
    fresh = run(tmp_path / "new", path, flags=["--workers", "1"])
    assert resumed["statistics"]["exact_duplicates_removed"] == 400
    for split, info in resumed["splits"].items():
        assert info["sha256"] == fresh["splits"][split]["sha256"]
        assert info["documents"] > 0
        with open(info["path"]) as f:
            for line in f:
                assert _deterministic_hash_split(json.loads(line)["sha256"],
                    PreparationConfig(train_split=.9, val_split=.05, test_split=.05)) == split
    manifest = out / "manifest.json"
    assert verify_prepared_dataset(manifest)["verified"]
    cfg = VEDHConfig.from_json("configs/default.json")
    tok = ByteLevelBPETokenizer(cfg.tokenizer)
    with (out / "train.jsonl").open() as f:
        tok.train([json.loads(next(f))["text"] for _ in range(32)])
    bins = write_binary_splits_from_manifest(manifest, tok)
    ds = {s: MemoryMappedTokenDataset(b["bin_path"], context_length=32, pad_id=tok.pad_id)
          for s, b in bins.items()}
    assert ds["train"].bin_path != ds["val"].bin_path
    torch.manual_seed(42)
    model = VEDHModel(cfg.model, cfg.decision)
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    def loss(split):
        x, y, _ = ds[split][0]
        return model(x[None], targets=y[None], pad_id=tok.pad_id)[1]
    train = loss("train")
    train.backward()
    opt.step()
    model.eval()
    with torch.no_grad():
        val = loss("val")
    assert torch.isfinite(train) and torch.isfinite(val)
    print("parameters", sum(p.numel() for p in model.parameters()), "loss", train.item(), val.item())
    assert "binary_splits" in run(out, path)
    path.write_text("changed")
    run(out, path, status=1)


def test_limits_and_integrity(tmp_path):
    src = tmp_path / "paragraphs.txt"
    src.write_text("short\n\nvalid example\n\n" + "x" * 10000 + "\n\n" + "y" * 31)
    out = tmp_path / "prepared"
    opts = ["--min-chars", "8", "--max-chars", "30", "--memory-mb", "64"]
    stats = run(out, src, flags=opts)["statistics"]
    assert stats["oversize"] == stats["retained_documents"] == 1
    assert stats["length"] == 2
    (out / "train.jsonl").write_text("changed")
    run(out, src, flags=opts, status=1)
