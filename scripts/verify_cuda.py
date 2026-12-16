"""Verify actual CUDA execution and report supported precision."""
import argparse
import json
import subprocess
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
report = dict(torch=torch.__version__, cuda_build=torch.version.cuda,
              cuda_available=torch.cuda.is_available(), precisions={})
if report["cuda_available"]:
    report.update(device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  free_total_bytes=torch.cuda.mem_get_info())
    for name, dtype in [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        if name == "bf16" and not torch.cuda.is_bf16_supported():
            continue
        x = torch.randn(64,64,device="cuda",dtype=dtype,requires_grad=True)
        (x @ x).float().square().mean().backward()
        torch.cuda.synchronize()
        report["precisions"][name] = bool(torch.isfinite(x.grad).all())
    report["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(report,indent=2))
print(json.dumps(report))
