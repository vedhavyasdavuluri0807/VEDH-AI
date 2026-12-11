"""Configurable dataset source registry, gated acquisition, caching, and storage auditing."""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import socket
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class DatasetSource:
    """Metadata describing an offline or explicitly approved remote dataset source."""

    source_id: str
    name: str
    category: str
    urls: List[str] = field(default_factory=list)
    local_path: Optional[str] = None
    license: str = "Unknown"
    attribution: str = ""
    expected_download_mb: float = 0.0
    expected_extracted_mb: float = 0.0
    expected_processed_mb: float = 0.0
    estimated_tokens_millions: float = 0.0
    format: str = "txt"
    language: str = "en"
    approved: bool = False
    sha256: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class DatasetManager:
    """Manages local dataset registry, acquisition planning, caching, and offline imports."""

    def __init__(
        self,
        registry_path: str | Path = "configs/dataset_sources.json",
        cache_dir: str | Path = "data/raw/cache",
    ) -> None:
        self.registry_path = Path(registry_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sources: Dict[str, DatasetSource] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        if not self.registry_path.exists():
            raise FileNotFoundError(f"Dataset registry not found: {self.registry_path}")
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        for item in payload.get("sources", []):
            src = DatasetSource(**item)
            self.sources[src.source_id] = src

    def list_sources(self) -> List[DatasetSource]:
        return list(self.sources.values())

    def get_source(self, source_id: str) -> DatasetSource:
        if source_id not in self.sources:
            raise KeyError(
                f"Unknown dataset source '{source_id}'. Available: {sorted(self.sources.keys())}"
            )
        return self.sources[source_id]

    def plan_acquisition(self, source_ids: Sequence[str]) -> Dict[str, Any]:
        """Verify licenses, attribution, download sizes, and disk space before acquisition."""
        disk = shutil.disk_usage(self.cache_dir)
        free_mb = round(disk.free / (1024 ** 2), 2)

        items: List[Dict[str, Any]] = []
        total_download_mb = 0.0
        total_storage_mb = 0.0

        for sid in source_ids:
            src = self.get_source(sid)
            if not src.license or src.license.lower() == "unknown":
                raise ValueError(f"Source '{sid}' lacks verified license metadata.")
            total_download_mb += src.expected_download_mb
            total_storage_mb += src.expected_download_mb + src.expected_extracted_mb + src.expected_processed_mb
            items.append(
                {
                    "source_id": src.source_id,
                    "name": src.name,
                    "category": src.category,
                    "urls": src.urls,
                    "local_path": src.local_path,
                    "license": src.license,
                    "attribution": src.attribution,
                    "expected_download_mb": src.expected_download_mb,
                    "expected_extracted_mb": src.expected_extracted_mb,
                    "expected_processed_mb": src.expected_processed_mb,
                    "estimated_tokens_millions": src.estimated_tokens_millions,
                    "approved_for_network": src.approved,
                    "notes": src.notes,
                }
            )

        sufficient_disk = free_mb > (total_storage_mb * 1.2)
        return {
            "disk_free_mb": free_mb,
            "total_expected_download_mb": round(total_download_mb, 2),
            "total_expected_storage_mb": round(total_storage_mb, 2),
            "sufficient_disk_space": sufficient_disk,
            "sources": items,
        }

    def download_source(
        self,
        source_id: str,
        approved: bool = False,
        expected_sha256: Optional[str] = None,
        expected_sha1: Optional[str] = None,
        timeout_sec: int = 30,
    ) -> Dict[str, Any]:
        """Download an approved remote dataset with resumable HTTP Range support and SHA-256 verification."""
        src = self.get_source(source_id)
        if not approved and not src.approved:
            raise PermissionError(
                f"Network download for '{source_id}' is blocked until explicitly approved "
                "(pass approved=True or set approved=true in registry)."
            )
        if not src.urls:
            raise ValueError(
                f"Source '{source_id}' has no remote URLs configured; use import_local_source() for offline data."
            )

        plan = self.plan_acquisition([source_id])
        if not plan["sufficient_disk_space"]:
            raise RuntimeError(
                f"Insufficient disk space for '{source_id}': free={plan['disk_free_mb']} MB, "
                f"required~={plan['total_expected_storage_mb']} MB."
            )

        target_dir = self.cache_dir / source_id
        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded_files: List[Dict[str, Any]] = []

        for url in src.urls:
            filename = Path(url.split("?")[0]).name or f"{source_id}.{src.format}"
            dest = target_dir / filename
            part = target_dir / f"{filename}.part"

            if dest.exists():
                sha = _sha256_file(dest)
                downloaded_files.append(
                    {
                        "url": url,
                        "path": str(dest),
                        "bytes": dest.stat().st_size,
                        "sha256": sha,
                        "cached": True,
                    }
                )
                continue

            max_retries = 8
            for attempt in range(max_retries):
                existing_bytes = part.stat().st_size if part.exists() else 0
                headers = {"User-Agent": "VEDH-AI-DatasetManager/0.3"}
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                req = urllib.request.Request(url, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        status = getattr(resp, "status", 200)
                        mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
                        with part.open(mode) as out_f:
                            while chunk := resp.read(1024 * 256):
                                out_f.write(chunk)
                                out_f.flush()
                    break
                except (
                    TimeoutError,
                    socket.timeout,
                    urllib.error.URLError,
                    http.client.IncompleteRead,
                    ConnectionResetError,
                ) as exc:
                    if attempt == max_retries - 1:
                        raise RuntimeError(
                            f"Download failed after {max_retries} resumable attempts for '{url}': {exc}"
                        ) from exc
                    continue

            part.replace(dest)
            sha = _sha256_file(dest)
            sha1 = _sha1_file(dest)
            check_hash = expected_sha256 or src.sha256
            if check_hash and len(src.urls) == 1 and sha.lower() != check_hash.lower():
                raise ValueError(
                    f"SHA-256 mismatch for '{dest}': expected {check_hash}, got {sha}"
                )
            if expected_sha1 and len(src.urls) == 1 and sha1.lower() != expected_sha1.lower():
                raise ValueError(
                    f"SHA-1 mismatch for '{dest}': expected {expected_sha1}, got {sha1}"
                )

            downloaded_files.append(
                {
                    "url": url,
                    "path": str(dest),
                    "bytes": dest.stat().st_size,
                    "sha256": sha,
                    "sha1": sha1,
                    "cached": False,
                }
            )

        provenance = {
            "source_id": src.source_id,
            "license": src.license,
            "attribution": src.attribution,
            "acquired_at": datetime.now(timezone.utc).isoformat(),
            "files": downloaded_files,
        }
        (target_dir / "provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        return provenance

    def import_local_source(
        self,
        source_id: str,
        local_path: str | Path,
        copy_to_cache: bool = True,
    ) -> Dict[str, Any]:
        """Import an offline local file or directory into the dataset cache with provenance."""
        src = self.get_source(source_id)
        src_path = Path(local_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Offline dataset path does not exist: {src_path}")

        target_dir = self.cache_dir / source_id
        target_dir.mkdir(parents=True, exist_ok=True)
        imported: List[Dict[str, Any]] = []

        if src_path.is_dir():
            files = sorted([p for p in src_path.rglob("*") if p.is_file()])
        else:
            files = [src_path]

        for fp in files:
            sha = _sha256_file(fp)
            if copy_to_cache:
                dest = target_dir / fp.name
                shutil.copy2(fp, dest)
                final_path = dest
            else:
                final_path = fp
            imported.append(
                {
                    "original_path": str(fp),
                    "cached_path": str(final_path),
                    "bytes": final_path.stat().st_size,
                    "sha256": sha,
                }
            )

        provenance = {
            "source_id": src.source_id,
            "license": src.license,
            "attribution": src.attribution,
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "offline_import": True,
            "files": imported,
        }
        (target_dir / "provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        return provenance

    def storage_report(self) -> Dict[str, Any]:
        """Report local cache usage and available workspace disk capacity."""
        total_bytes = 0
        per_source: Dict[str, float] = {}
        for child in sorted(self.cache_dir.iterdir()):
            if child.is_dir():
                size = sum(p.stat().st_size for p in child.rglob("*") if p.is_file())
                total_bytes += size
                per_source[child.name] = round(size / (1024 ** 2), 3)

        disk = shutil.disk_usage(self.cache_dir)
        return {
            "cache_dir": str(self.cache_dir),
            "cache_total_mb": round(total_bytes / (1024 ** 2), 3),
            "per_source_mb": per_source,
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        }

