"""Check tracked files without printing potential credentials."""
import os
from pathlib import Path
import re
import subprocess

ROOTS = ("data/raw/", "data/processed/", "checkpoints/", "logs/")
SUFFIXES = (".pt", ".pth", ".safetensors", ".vedhq", ".vedhq4", ".bin",
            ".xml.bz2", ".sqlite", ".sqlite3", ".db")
SECRET = re.compile(
    rb"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    rb"sk-[A-Za-z0-9]{20,}|-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"
)
LIMIT = 5 * 1024 * 1024


def violation(name: str, path: Path):
    if path.is_symlink() or not path.is_file():
        return "Expected regular file"
    if path.stat().st_size > LIMIT:
        return "Over 5 MiB"
    if name in {root + ".gitkeep" for root in ROOTS}:
        return None if path.read_bytes() in (b"", b"\n", b"\r\n") else "Invalid placeholder"
    lower = name.lower()
    if (lower.startswith(ROOTS + (".venv/",)) or lower.endswith(SUFFIXES)
            or any(part == ".env" or part.startswith(".env.") for part in lower.split("/"))):
        return "Forbidden artifact"
    if SECRET.search(path.read_bytes()):
        return "Potential credential"
    return None


def main():
    failed = False
    for raw in subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0"):
        if raw:
            name = os.fsdecode(raw)
            reason = violation(name, Path(name))
            if reason:
                print(f"{reason} in {name!r}")
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
