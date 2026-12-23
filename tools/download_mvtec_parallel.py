"""Parallel HTTP Range downloader for MVTec AD category archives.

The official mvtec-datasets.com server supports byte ranges; in this environment a
single connection was slow, so we fetch 4 MB chunks with multiple threads, write at
offsets, verify final size, and atomically replace the output file.  Requires requests.
Usage: python tools/download_mvtec_parallel.py --categories metal_nut pill leather wood --connections 24
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{category}.tar.xz"


def _head(session: requests.Session, url: str) -> dict:
    for attempt in range(5):
        try:
            response = session.head(url, allow_redirects=True, timeout=40)
            response.raise_for_status()
            length = int(response.headers["Content-Length"])
            if length <= 0:
                raise ValueError("Content-Length missing or zero")
            return {"total_bytes": length, "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified")}
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 + attempt * 2)
    raise RuntimeError("unreachable")


def _fetch_range(url: str, start: int, end: int, file_path: Path, max_retries: int = 5) -> int:
    expected = end - start + 1
    last_error: Exception | None = None
    for attempt in range(max_retries):
        session = requests.Session()
        response = None
        try:
            response = session.get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, stream=True, timeout=(30, 120))
            if response.status_code != 206:
                raise RuntimeError(f"HTTP {response.status_code} for range {start}-{end}")
            received = 0
            # Each thread has its own file handle and writes only its disjoint range.
            with open(file_path, "r+b") as handle:
                handle.seek(start)
                for chunk in response.iter_content(chunk_size=131072):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    received += len(chunk)
            if received != expected:
                raise IOError(f"short range {start}-{end}: got {received}, expected {expected}")
            return received
        except Exception as exc:
            last_error = exc
            time.sleep(1.0 + attempt * 1.5)
        finally:
            try:
                if response is not None:
                    response.close()
            except Exception:
                pass
            session.close()
    raise RuntimeError(f"Range {start}-{end} failed: {last_error}")


def download(category: str, out_dir: Path, connections: int = 24, chunk_mb: int = 4) -> dict:
    url = BASE.format(category=category)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{category}.tar.xz"
    session = requests.Session()
    info = _head(session, url)
    session.close()
    total = int(info["total_bytes"])
    if final.is_file() and final.stat().st_size == total:
        print(f"[{category}] already complete: {total} bytes")
        digest = hashlib.sha256(final.read_bytes()).hexdigest()
        return {"url": url, "file": str(final), "bytes": total, "sha256": digest, **info, "status": "already_complete"}
    tmp = out_dir / f"{category}.tar.xz.part"
    print(f"[{category}] total={total / 1048576:.1f} MB; connections={connections}; chunk={chunk_mb} MB", flush=True)
    started = time.perf_counter()
    with open(tmp, "wb") as handle:
        handle.truncate(total)
    chunk = int(chunk_mb) * 1024 * 1024
    ranges = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
    done_bytes = 0
    last_report = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(connections)) as pool:
        futures = {pool.submit(_fetch_range, url, s, e, tmp): (s, e) for s, e in ranges}
        for future in concurrent.futures.as_completed(futures):
            done_bytes += future.result()
            now = time.perf_counter()
            if now - last_report >= 15 or done_bytes == total:
                elapsed = now - started
                print(f"[{category}] {done_bytes / 1048576:.1f}/{total / 1048576:.1f} MB ({done_bytes / total * 100:.1f}%), {done_bytes / elapsed / 1048576:.2f} MB/s", flush=True)
                last_report = now
    if tmp.stat().st_size != total:
        raise IOError(f"Size mismatch for {category}: {tmp.stat().st_size} != {total}")
    os.replace(tmp, final)
    elapsed = time.perf_counter() - started
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    print(f"[{category}] done in {elapsed:.1f}s, sha256={digest}", flush=True)
    return {"url": url, "file": str(final), "bytes": total, "sha256": digest, **info, "download_s": round(elapsed, 1), "status": "downloaded"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel byte-range downloader for MVTec AD archives")
    parser.add_argument("--categories", nargs="+", default=["metal_nut", "pill", "leather", "wood"])
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "downloads" / "mvtec"))
    parser.add_argument("--connections", type=int, default=24)
    parser.add_argument("--chunk-mb", type=int, default=4)
    args = parser.parse_args()
    out_dir = Path(args.out).resolve()
    manifest = []
    try:
        for category in args.categories:
            manifest.append(download(category, out_dir, args.connections, args.chunk_mb))
            (out_dir / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"DOWNLOAD FAILED: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
