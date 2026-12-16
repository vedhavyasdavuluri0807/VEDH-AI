"""Standard-library streaming codecs and transactional storage for vedh-data."""
import argparse
import bz2
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import unicodedata
from collections import Counter
from contextlib import closing
from xml.parsers import expat


def peak_mib():
    if os.name != "nt":
        import resource
        import sys
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)
    import ctypes as c
    class Counters(c.Structure):
        _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32), ("values", c.c_size_t * 8)]
    info = Counters()
    info.size = c.sizeof(info)
    query = c.WinDLL("psapi").GetProcessMemoryInfo
    query.argtypes = [c.c_void_p, c.POINTER(Counters), c.c_uint32]
    if not query(c.c_void_p(-1), c.byref(info), info.size):
        raise c.WinError()
    return info.values[0] / 1048576


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wiki(stream, limit):
    parser = expat.ParserCreate(namespace_separator="}")
    stack, ready = [], []
    page = None
    size = 0

    def start(tag, attrs):
        nonlocal page, size
        name = tag.split("}")[-1]
        stack.append(name)
        if len(stack) > 128:
            raise ValueError("XML nesting too deep")
        if name == "page":
            page, size = {}, 0
        if page is not None and name == "redirect":
            page["redirect"] = True

    def data(value):
        nonlocal size
        if page is None:
            return
        key = stack[-1]
        if key == "id" and stack[-2] == "revision":
            key = "revision_id"
        if key in ("title", "ns", "text", "revision_id", "timestamp") or (
                key == "id" and stack[-2] == "page"):
            size += len(value)
            if size <= limit:
                page.setdefault(key, io.StringIO()).write(value)

    def end(tag):
        nonlocal page
        if stack.pop() == "page":
            redirect = page.pop("redirect", False)
            row = {k: v.getvalue() for k, v in page.items()}
            if size > limit:
                ready.append((None, "oversize"))
            elif redirect or row.get("ns", "0").strip() != "0":
                ready.append((None, "non_article"))
            else:
                ready.append((row, None))
            page = None

    def reject(*args):
        raise ValueError("DTD is not supported")

    parser.StartDoctypeDeclHandler = reject
    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = data
    while True:
        chunk = stream.read(32768)
        parser.Parse(chunk, not chunk)
        yield from ready
        ready.clear()
        if not chunk:
            break


def json_items(f, limit):
    """Frame individual array elements without buffering the whole array."""
    buf = io.StringIO()
    array = quoted = escaped = False
    depth = 0
    started = ended = comma = False
    while chunk := f.read(32768):
        for c in chunk:
            if ended:
                if not c.isspace():
                    raise ValueError("Trailing JSON")
                continue
            if not started:
                if c.isspace():
                    continue
                started = True
                if c == "[":
                    array = True
                    continue
            if not quoted and not depth and array and c in ",]":
                item = buf.getvalue().strip()
                if item:
                    yield json.loads(item)
                elif comma or c == ",":
                    raise ValueError("Missing JSON element")
                comma, ended = c == ",", c == "]"
                buf = io.StringIO()
                continue
            if quoted:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c in "[{":
                depth += 1
            elif c in "]}":
                depth -= 1
            buf.write(c)
            if buf.tell() > limit:
                raise ValueError("JSON record too large")
    if not array:
        yield json.loads(buf.getvalue())
    elif not ended:
        raise ValueError("Incomplete JSON array")


def records(path, limit):
    suffixes = [s.lower() for s in path.suffixes]
    compressed = suffixes[-1:] == [".bz2"]
    if compressed:
        suffixes.pop()
    ext = suffixes[-1] if suffixes else ".xml"
    with (bz2.open if compressed else open)(path, "rb") as stream:
        if ext == ".xml":
            yield from wiki(stream, limit)
            return
        f = io.TextIOWrapper(stream, encoding="utf-8-sig")
        if ext == ".json":
            for row in json_items(f, limit):
                yield row, None
        elif ext == ".csv":
            csv.field_size_limit(limit)
            def lines():
                nonlocal used
                while line := f.readline(limit + 1):
                    used += len(line)
                    if used > limit:
                        raise ValueError("CSV record too large")
                    yield line
            used = 0
            reader = csv.DictReader(lines(), strict=True)
            _ = reader.fieldnames
            used = 0
            for row in reader:
                used = 0
                yield row, None
        elif ext in (".txt", ".md", ".markdown", ".jsonl"):
            parts, length = [], 0
            while line := f.readline(limit + 1):
                if len(line) > limit:
                    while line and not line.endswith("\n"):
                        line = f.readline(limit + 1)
                    if ext == ".jsonl":
                        yield None, "oversize"
                    else:
                        length = limit + 1
                    continue
                if ext == ".jsonl":
                    try:
                        yield json.loads(line), None
                    except json.JSONDecodeError:
                        yield None, "malformed"
                elif line.strip():
                    length += len(line)
                    if length <= limit:
                        parts.append(line)
                elif length:
                    yield ("".join(parts), None) if length <= limit else (None, "oversize")
                    parts, length = [], 0
            if length:
                yield ("".join(parts), None) if length <= limit else (None, "oversize")
        else:
            raise ValueError(f"Unsupported input {path}")


def batches(paths, cap, limit):
    items, weight = [], 0
    for source, path in enumerate(paths):
        wiki_input = path.name.lower().endswith((".xml", ".xml.bz2", ".bz2")) and (
            ".xml" in path.name.lower() or len(path.suffixes) == 1)
        for index, (row, error) in enumerate(records(path, limit), 1):
            meta = row if isinstance(row, dict) else {}
            text = meta.pop("text", meta.get("content")) if meta else row
            if not isinstance(text, str):
                error, text = error or "malformed", ""
            try:
                text = unicodedata.normalize("NFC", text)
                payload = json.dumps([text, wiki_input], ensure_ascii=False).encode()
                cost = len(payload) + len(json.dumps(meta, ensure_ascii=False, allow_nan=False).encode()) + 128
            except ValueError:
                error, meta, payload, cost = "malformed", {}, b'["",false]', 128
            if cost > cap:
                error, meta, payload, cost = "oversize", {}, b'["",false]', 128
            if items and (weight + cost > cap or len(items) >= 512):
                yield items
                items, weight = [], 0
            items.append((payload, source, index, meta, error))
            weight += cost
    if items:
        yield items


def process(db, args, paths, config):
    db.execute("CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, config, cursor, stats)")
    db.execute("CREATE TABLE IF NOT EXISTS docs(seq INTEGER PRIMARY KEY, hash TEXT UNIQUE, split, body)")
    db.execute("INSERT OR IGNORE INTO state VALUES(1,?,0,'{}')", (config,))
    old, cursor, raw = db.execute("SELECT config,cursor,stats FROM state").fetchone()
    db.commit()
    if old != config:
        raise ValueError("Source or settings changed. Use a fresh output directory.")
    stats = Counter(json.loads(raw))
    seen = 0
    cap = min(8 << 20, args.memory_mb * 1024 * 1024 // 32)
    cmd = [args.engine, "--worker", str(args.workers), str(args.min_chars),
           str(args.max_chars), str(cap)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            for batch in batches(paths, cap, min(cap // 2, args.max_chars * 8 + 4096)):
                seen += len(batch)
                if seen <= cursor:
                    continue
                if seen - len(batch) < cursor:
                    raise ValueError("Checkpoint boundary changed")
                child.stdin.write(b"[" + b",".join(x[0] for x in batch) + b"]\n")
                child.stdin.flush()
                rows, peak = json.loads(child.stdout.readline())
                stats["worker_peak_mib"] = max(stats["worker_peak_mib"], peak)
                with db:
                    for offset, ((_, source, index, meta, error), row) in enumerate(
                            zip(batch, rows, strict=True), seen - len(batch) + 1):
                        reason = error or row.get("reject")
                        if reason:
                            stats[reason] += 1
                            continue
                        text = unicodedata.normalize("NFC", row["text"])
                        digest = hashlib.sha256(text.encode()).hexdigest()
                        bucket = int.from_bytes(hashlib.sha256(
                            f"{args.seed}:{digest}".encode()).digest()[:4], "big") / 2**32
                        split = "train" if bucket < .90 else "val" if bucket < .95 else "test"
                        body = json.dumps(dict(text=text, sha256=digest, source_id=source,
                            record=index, metadata=meta, split=split), ensure_ascii=False)
                        added = db.execute("INSERT INTO docs VALUES(?,?,?,?) ON CONFLICT(hash) DO NOTHING",
                                           (offset, digest, split, body)).rowcount
                        stats["retained_documents" if added else "exact_duplicates_removed"] += 1
                        stats[split] += added
                    stats["raw_documents"] = seen
                    db.execute("UPDATE state SET cursor=?,stats=?", (seen, json.dumps(stats)))
                if args.stop_after and seen >= args.stop_after:
                    raise SystemExit(75)
        finally:
            child.stdin.close()
        if child.wait():
            raise RuntimeError("Rust worker failed")
    if seen < cursor:
        raise ValueError("Checkpoint exceeds input")
    return stats


def main():
    p = argparse.ArgumentParser(prog="vedh-data")
    p.add_argument("engine", help=argparse.SUPPRESS)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    for name in ("license", "source", "attribution"):
        p.add_argument("--" + name, required=True, type=str.strip)
    for flag, default in [("workers", 2), ("memory-mb", 256), ("min-chars", 10),
                          ("max-chars", 100000), ("seed", 42), ("stop-after", 0)]:
        p.add_argument("--" + flag, type=int, default=default)
    a = p.parse_args()
    if not (1 <= a.workers <= 32 and 64 <= a.memory_mb <= 4096 and
            1 <= a.min_chars <= a.max_chars and a.license and a.source and a.attribution):
        p.error("Invalid limits or empty provenance")
    start = time.perf_counter()
    paths = [x.resolve(strict=True) for x in a.inputs]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out in path.parents for path in paths):
        p.error("Separate input and output directories are required")
    state = out / "checkpoint.sqlite"
    if not state.exists() and any(out.iterdir()):
        p.error("Use an empty output directory")
    if any(entry.is_symlink() for entry in out.iterdir()):
        p.error("Symlinks are not allowed in the output directory")
    files = [dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size) for path in paths]
    manifest = dict(format="vedh-dataset-manifest-v1", dataset_tier="local",
        licensing=dict(license=a.license, attribution=a.attribution),
        provenance=dict(source=a.source, source_files=files),
        preparation_config=dict(seed=a.seed, train_split=.90, val_split=.05, test_split=.05,
            min_chars=a.min_chars, max_chars=a.max_chars, memory_mb=a.memory_mb, revision=1))
    with closing(sqlite3.connect(state, timeout=0)) as db:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute(f"PRAGMA cache_size=-{a.memory_mb * 64}")
        completed = out / "manifest.json"
        if completed.exists():
            previous = json.loads(completed.read_text(encoding="utf-8"))
            if any(previous.get(k) != v for k, v in manifest.items()):
                raise ValueError("Source or settings changed. Use a fresh output directory.")
            for name in ("train", "val", "test"):
                dest = out / (name + ".jsonl")
                info = previous["splits"][name]
                if str(dest) != info["path"] or sha(dest) != info["sha256"]:
                    raise ValueError("Split mismatch. Use a fresh output directory.")
            print(json.dumps(previous["statistics"]))
            return
        stats = process(db, a, paths, json.dumps(manifest))
        if any(sha(path) != file["sha256"] for path, file in zip(paths, files)):
            with db:
                db.execute("UPDATE state SET config='invalid'")
            raise ValueError("Input changed during processing. Discard this output.")
        splits = {}
        for name in ("train", "val", "test"):
            dest = out / (name + ".jsonl")
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                for body, in db.execute("SELECT body FROM docs WHERE split=? ORDER BY seq", (name,)):
                    f.write(body.encode() + b"\n")
            tmp.replace(dest)
            splits[name] = dict(path=str(dest), documents=stats[name], sha256=sha(dest))
        stats["adapter_peak_mib"] = peak_mib()
        stats["elapsed_seconds"] = round(time.perf_counter() - start, 4)
        manifest.update(statistics=stats, splits=splits,
                        assignments="Each JSONL record carries sha256, split, source_id and record")
        tmp = out / "manifest.part"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(out / "manifest.json")
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
