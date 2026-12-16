"""Generate trusted synthetic weights and verify the existing Rust runtime."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from vedh.config import VEDHConfig
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer
from training.export_safetensors import export_checkpoint_to_safetensors, generate_parity_fixture

torch.manual_seed(42)
cfg=VEDHConfig.from_json("configs/default.json")
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    ckpt=root/"synthetic.pt"
    torch.save(dict(config=cfg.to_dict(),model_state_dict=VEDHModel(cfg.model,cfg.decision).state_dict()),ckpt)
    tok=root/"tokenizer.json"
    ByteLevelBPETokenizer(cfg.tokenizer).save(tok)
    export_checkpoint_to_safetensors(ckpt,root/"model")
    generate_parity_fixture(ckpt,tok,root/"fixture.json")
    cli=Path("target/release/vedh-cli.exe").resolve()
    for fmt in ("int8","int4"):
        subprocess.run([cli,"quantize","--model-dir",root/"model","--output-dir",root/fmt,"--format",fmt],check=True)
    subprocess.run([cli,"verify-parity","--model-dir",root/"model","--tokenizer",tok,
                    "--fixture",root/"fixture.json","--quant-dir",root/"int8"],check=True)
