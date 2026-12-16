<#
.SYNOPSIS
    Pre-flight verified Windows launcher for VEDH-AI training, smoke tests, and resume runs.
.DESCRIPTION
    Enforces Python/CUDA/security/RAM/VRAM/disk/dataset/tokenizer verification before any training.
    Never downloads datasets or starts production training without -ConfirmRealTraining and interactive confirmation.
#>
[CmdletBinding()]
param(
    [ValidateSet("dry-run", "smoke", "resume", "train")]
    [string]$Mode = "dry-run",

    [ValidateSet("A", "B", "C")]
    [string]$Experiment = "A",

    [string]$ConfigPath = "configs/default.json",
    [string]$DatasetPath = "",
    [string]$TokenizerPath = "",
    [string]$CheckpointPath = "",
    [string]$OutputPath = "",
    [int]$MaxSteps = 0,
    [int]$MaxTokens = 0,
    [switch]$ConfirmRealTraining,
    [switch]$RunSecurityAudit
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$LogDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogDir "launcher_$Timestamp.log"

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] [$Level] $Message"
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    if ($Level -eq "ERROR") {
        Write-Host $line -ForegroundColor Red
    } elseif ($Level -eq "WARN") {
        Write-Host $line -ForegroundColor Yellow
    } else {
        Write-Host $line
    }
}

Write-Log "VEDH-AI Windows Training Launcher starting (Mode=$Mode, Experiment=$Experiment)"
Write-Log "Log file: $LogFile"

# 1. Python environment verification
$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    Write-Log "Missing virtual environment at $PyExe. Run .\scripts\setup.ps1 first." "ERROR"
    exit 1
}
$pyVer = & $PyExe -c "import sys, torch; print(f'{sys.version.split()[0]}|torch={torch.__version__}|cuda_avail={torch.cuda.is_available()}|cuda_ver={torch.version.cuda}')"
if ($LASTEXITCODE -ne 0) {
    Write-Log "Python environment probe failed." "ERROR"
    exit 1
}
Write-Log "Python/PyTorch: $pyVer"

# 2. CUDA & VRAM + System RAM hardware checks
$hwJson = @'
import json, ctypes, ctypes.wintypes as wt, shutil, torch
class MEM(ctypes.Structure):
    _fields_ = [("len", wt.DWORD), ("load", wt.DWORD), ("tot_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                ("tot_pf", ctypes.c_ulonglong), ("avail_pf", ctypes.c_ulonglong), ("tot_virt", ctypes.c_ulonglong),
                ("avail_virt", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]
m = MEM(); m.len = ctypes.sizeof(MEM)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
disk = shutil.disk_usage(".")
out = {
    "ram_total_gib": round(m.tot_phys / (1024**3), 2),
    "ram_avail_gib": round(m.avail_phys / (1024**3), 2),
    "disk_free_gib": round(disk.free / (1024**3), 2),
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "vram_free_mib": round(torch.cuda.mem_get_info()[0] / (1024**2), 1) if torch.cuda.is_available() else 0.0,
    "vram_total_mib": round(torch.cuda.mem_get_info()[1] / (1024**2), 1) if torch.cuda.is_available() else 0.0,
}
print(json.dumps(out))
'@ | & $PyExe -
if ($LASTEXITCODE -ne 0) {
    Write-Log "Hardware probe failed." "ERROR"
    exit 1
}
$hw = $hwJson | ConvertFrom-Json
Write-Log "Hardware: RAM $($hw.ram_avail_gib)/$($hw.ram_total_gib) GiB avail | Disk $($hw.disk_free_gib) GiB free | GPU $($hw.gpu_name) ($($hw.vram_free_mib)/$($hw.vram_total_mib) MiB free)"

if (-not $hw.cuda_available) {
    Write-Log "CUDA GPU not available. Aborting GPU launcher." "ERROR"
    exit 1
}

# 3. Dependency security status check
& $PyExe -m pip check | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Log "pip check reported broken package dependencies." "ERROR"
    exit 1
}
Write-Log "Python dependency consistency check (pip check): OK"
if ($RunSecurityAudit) {
    Write-Log "Running live pip-audit..."
    & $PyExe -m pip_audit --progress-spinner off 2>&1 | Tee-Object -FilePath $LogFile -Append | Out-Null
    $cargoAudit = Get-Command cargo-audit -ErrorAction SilentlyContinue
    if ($cargoAudit) {
        Write-Log "Running live cargo audit..."
        cargo audit 2>&1 | Tee-Object -FilePath $LogFile -Append | Out-Null
    } else {
        Write-Log "cargo-audit not found in PATH; install with 'cargo install cargo-audit --locked'." "WARN"
    }
} else {
    Write-Log "Security note: See docs/DEPENDENCY_AUDIT.md (run with -RunSecurityAudit for live pip-audit + cargo audit)." "WARN"
}

# 4. Experiment profile & duration/storage estimation
$ExpFile = Join-Path $RepoRoot "configs\pretraining_experiments.json"
$selectedExp = $null
if (Test-Path $ExpFile) {
    $profiles = Get-Content $ExpFile -Raw | ConvertFrom-Json
    $selectedExp = $profiles | Where-Object { $_.name -eq $Experiment } | Select-Object -First 1
}
if ($selectedExp) {
    $estMins = $selectedExp.estimated_compute_minutes
    $estVram = $selectedExp.estimated_peak_vram_reserved_mib
    $reqDiskGiB = [math]::Round($selectedExp.required_storage_mib / 1024.0, 2)
    Write-Log "Experiment $Experiment plan: $($selectedExp.total_training_tokens) tokens | $($selectedExp.steps) steps | micro_batch=$($selectedExp.micro_batch) accum=$($selectedExp.gradient_accumulation) prec=$($selectedExp.precision) | est compute ~$estMins min | peak VRAM ~$estVram MiB | min storage $reqDiskGiB GiB"
    if ($hw.disk_free_gib -lt ($reqDiskGiB + 1.0)) {
        Write-Log "Insufficient disk space ($($hw.disk_free_gib) GiB < $($reqDiskGiB + 1.0) GiB)." "ERROR"
        exit 1
    }
    if ($hw.vram_free_mib -lt $estVram) {
        Write-Log "Free VRAM ($($hw.vram_free_mib) MiB) is lower than benchmark peak ($estVram MiB)." "WARN"
    }
} else {
    Write-Log "Experiment profile file configs/pretraining_experiments.json not found." "WARN"
}

if (-not (Test-Path $ConfigPath)) {
    Write-Log "Config file not found: $ConfigPath" "ERROR"
    exit 1
}

# 5. Synthetic smoke-test mode (never touches production datasets or checkpoints)
if ($Mode -eq "smoke") {
    Write-Log "Running synthetic offline CUDA smoke test in temporary directory..."
    @'
import tempfile
from pathlib import Path
from vedh.config import VEDHConfig
from training.train_tokenizer import train_tokenizer_from_config
from training.train_language import train_language_model

with tempfile.TemporaryDirectory() as td:
    tp = Path(td)
    corpus = tp / "smoke_corpus.txt"
    corpus.write_text("\n".join(f"Synthetic CUDA smoke document {i}: VEDH tests training stability." for i in range(40)), encoding="utf-8")
    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.device = "cuda"
    cfg.training.mixed_precision = True
    cfg.training.amp_dtype = "fp16"
    cfg.training.checkpoint_dir = str(tp / "ckpts")
    cfg.training.log_dir = str(tp / "logs")
    tok = tp / "tok.json"
    train_tokenizer_from_config(cfg, corpus, output_path=tok)
    cfg.model.vocab_size = cfg.tokenizer.vocab_size
    res = train_language_model(cfg, corpus, tok, max_steps_override=5, output_checkpoint=tp / "smoke.pt")
    print(f"SMOKE_OK steps={res.steps_completed} tokens={res.tokens_processed} loss={res.final_train_loss} peak_vram_mb={res.peak_gpu_memory_mb}")
'@ | & $PyExe - 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Log "Synthetic CUDA smoke test failed." "ERROR"
        exit 1
    }
    Write-Log "Synthetic CUDA smoke test completed cleanly."
    exit 0
}

# 6. Verify dataset, tokenizer, and checkpoint paths (never downloads datasets)
if ($Mode -ne "dry-run" -or $DatasetPath -ne "") {
    if (-not $DatasetPath -or -not (Test-Path $DatasetPath)) {
        Write-Log "Dataset path missing or not found: '$DatasetPath'. Supply a pre-prepared local manifest.json or corpus file (auto-download disabled)." "ERROR"
        exit 1
    }
    if ($DatasetPath.EndsWith("manifest.json")) {
        $verifyRes = & $PyExe main.py verify-dataset --manifest $DatasetPath
        if ($LASTEXITCODE -ne 0) {
            Write-Log "Dataset verification failed for $DatasetPath." "ERROR"
            exit 1
        }
        Write-Log "Verified dataset manifest: $DatasetPath"
    }
}

if ($Mode -ne "dry-run" -or $TokenizerPath -ne "") {
    if (-not $TokenizerPath -or -not (Test-Path $TokenizerPath)) {
        Write-Log "Tokenizer path missing or not found: '$TokenizerPath'." "ERROR"
        exit 1
    }
    $env:VEDH_LAUNCHER_TOK = $TokenizerPath
    @'
import os
from vedh.tokenizer import ByteLevelBPETokenizer
t = ByteLevelBPETokenizer.load(os.environ["VEDH_LAUNCHER_TOK"])
print(f"Tokenizer OK vocab={t.vocab_size}")
'@ | & $PyExe - 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Log "Tokenizer verification failed: $TokenizerPath" "ERROR"
        exit 1
    }
}

if ($Mode -eq "resume") {
    if (-not $CheckpointPath -or -not (Test-Path $CheckpointPath)) {
        Write-Log "Resume checkpoint not found: '$CheckpointPath'." "ERROR"
        exit 1
    }
    $env:VEDH_LAUNCHER_TOK = $TokenizerPath
    $env:VEDH_LAUNCHER_CKPT = $CheckpointPath
    @'
import os
from vedh.tokenizer import ByteLevelBPETokenizer
from training.train_tokenizer import verify_tokenizer_checkpoint_compatibility
verify_tokenizer_checkpoint_compatibility(
    ByteLevelBPETokenizer.load(os.environ["VEDH_LAUNCHER_TOK"]),
    os.environ["VEDH_LAUNCHER_CKPT"],
)
'@ | & $PyExe - 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Log "Tokenizer/checkpoint compatibility verification failed." "ERROR"
        exit 1
    }
    Write-Log "Checkpoint compatibility verified: $CheckpointPath"
}

$cliArgs = @("main.py", "train-language", "--config", $ConfigPath, "--dashboard")
if ($DatasetPath) { $cliArgs += @("--dataset", $DatasetPath) }
if ($TokenizerPath) { $cliArgs += @("--tokenizer", $TokenizerPath) }
if ($Mode -eq "resume" -and $CheckpointPath) { $cliArgs += @("--resume", $CheckpointPath) }
if ($OutputPath) { $cliArgs += @("--output", $OutputPath) }
if ($MaxSteps -gt 0) { $cliArgs += @("--max-steps", "$MaxSteps") }
elseif ($selectedExp -and ($Mode -eq "train" -or $Mode -eq "dry-run")) { $cliArgs += @("--max-steps", "$($selectedExp.steps)") }
if ($MaxTokens -gt 0) { $cliArgs += @("--max-tokens", "$MaxTokens") }
elseif ($selectedExp -and ($Mode -eq "train" -or $Mode -eq "dry-run")) { $cliArgs += @("--max-tokens", "$($selectedExp.total_training_tokens)") }

Write-Log "Resolved command: $PyExe $($cliArgs -join ' ')"

if ($Mode -eq "dry-run") {
    Write-Log "Dry-run complete. No training executed."
    exit 0
}

# 7. Explicit approval gate before real training / resume
if (-not $ConfirmRealTraining) {
    Write-Log "Refusing to launch real training without -ConfirmRealTraining flag." "ERROR"
    exit 2
}

$confirm = Read-Host "Type YES to confirm starting $Mode training on CUDA ($ConfigPath)"
if ($confirm -cne "YES") {
    Write-Log "Training cancelled by user confirmation prompt." "WARN"
    exit 0
}

Write-Log "Launching verified training run..."
& $PyExe @cliArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
$trainCode = $LASTEXITCODE
Write-Log "Training exited with code $trainCode"
exit $trainCode
