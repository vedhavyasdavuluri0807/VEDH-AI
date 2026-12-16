import json
import pytest
import subprocess
from pathlib import Path
from vedh.tokenizer import ByteLevelBPETokenizer
from vedh.config import TokenizerConfig

def test_tokenizer_unicode_and_integrity(tmp_path):
    tok = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=4096))
    samples = ["తెలుగు café 🙂", "未知文字\n\t", "\x00", "e\u0301", ""]
    for s in samples:
        assert tok.decode(tok.encode(s, add_bos=True, add_eos=True)) == s
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = ByteLevelBPETokenizer.load(path)
    for s in samples:
        assert loaded.encode(s) == tok.encode(s)
    engine = Path("target/release/vedh-cli.exe")
    if engine.exists():
        for s in samples[:3]:
            if "\x00" in s:
                continue
            result = json.loads(subprocess.check_output([str(engine), "tokenize",
                "--tokenizer", str(path), "--text", s], encoding="utf-8"))
            assert result["ids"] == tok.encode(s)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["vocab"]["<|pad|>"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ByteLevelBPETokenizer.load(path)
